"""Stage 1 Takeout Ingestion, Sidecar Matching, Timezone Resolution & Chaptering.

Implements read-only Google Takeout scanning, resilient `.supplemental-metadata.json`
and legacy `.json` sidecar matching, Live/Motion Photo pairing, strict photo vs. video
timestamp parsing, full timezone precedence (`exif_offset > gps > nearest_gps > trip
> exif_local > home_fallback > undated`), burst deduplication, deterministic Trip/Month
chaptering, 512px/480p CFR proxy generation, Silero VAD speech detection, and batched
fail-closed `archive.db` deduplication per BUILD_BRIEF.md (v2.3 Final), Sections 2–4.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import subprocess
import tempfile
import unicodedata
import wave
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pillow_heif
import yaml
from PIL import Image, ImageOps
from timezonefinder import TimezoneFinder

from src.db import _atomic, connect_db, init_db, upsert_asset_with_path

pillow_heif.register_heif_opener()

logger = logging.getLogger(__name__)

PHOTO_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".heic", ".heif", ".png", ".webp", ".gif"}
)
STANDARD_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mov", ".m4v", ".3gp", ".avi", ".mkv", ".webm", ".mts", ".m2ts"}
)
_PIXEL_MP_EXT_RE = re.compile(r"^\.mp(?:~\d+)?$", re.IGNORECASE)

FOLDER_METADATA_JSON_NAMES: frozenset[str] = frozenset(
    {
        "metadata.json",
        "shared_album_comments.json",
        "print-subscriptions.json",
        "user-generated-memory-titles.json",
        "user-generated-memory-titles(1).json",
    }
)

_YEAR_FOLDER_RE = re.compile(r"^(?:photos from \d{4}|\d{4})$", re.IGNORECASE)
_COUNTER_SUFFIX_RE = re.compile(r"^(?P<base>.+?)(?P<counter>\(\d+\))$")
_EDITED_SUFFIX_RE = re.compile(
    r"^(?P<base>.+?)-(?:edited|effects|smile|pop)$",
    re.IGNORECASE,
)
_PIXEL_MP_STEM_RE = re.compile(r"^(?P<base>.+)\.mp$", re.IGNORECASE)
_MVIMG_PREFIX_RE = re.compile(r"^mvimg[_-]", re.IGNORECASE)
_SCREENSHOT_NAME_RE = re.compile(
    r"^(?:screen[ _-]?shot|screen[ _-]?recording|scr[_-])",
    re.IGNORECASE,
)
_WHATSAPP_MEDIA_RE = re.compile(
    r"^(?:img|vid)-\d{8}-wa\d+",
    re.IGNORECASE,
)
_ISO6709_RE = re.compile(r"^([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)")
_OFFSET_STR_RE = re.compile(r"^([+-])(\d{2}):?(\d{2})$")

# Filename timestamp patterns (checked only as fallback when metadata timestamps are missing).
_PXL_UTC_FILENAME_RE = re.compile(
    r"(?:^|[^0-9])PXL_(?P<y>20\d{2})(?P<m>\d{2})(?P<d>\d{2})_"
    r"(?P<H>\d{2})(?P<M>\d{2})(?P<S>\d{2})",
    re.IGNORECASE,
)
_LOCAL_DATETIME_FILENAME_RE = re.compile(
    r"(?:^|[^0-9])(?P<y>(?:199\d|20[0-3]\d))[-_.]?(?P<m>0[1-9]|1[0-2])[-_.]?(?P<d>0[1-9]|[12]\d|3[01])"
    r"[-_ T.](?P<H>[01]\d|2[0-3])[._-]?(?P<M>[0-5]\d)[._-]?(?P<S>[0-5]\d)(?:[^0-9]|$)"
)
_WA_DATE_FILENAME_RE = re.compile(
    r"(?:^|[^0-9])(?:IMG|VID)-(?P<y>(?:199\d|20[0-3]\d))(?P<m>0[1-9]|1[0-2])(?P<d>0[1-9]|[12]\d|3[01])-WA\d+",
    re.IGNORECASE,
)

# EXIF tag IDs (Note: 0x9010 OffsetTime is intentionally excluded because photo editors
# write post-capture local edit offsets into 0x9010, which must never override GPS/trip).
_EXIF_IFD_TAG = 0x8769
_GPS_IFD_TAG = 0x8825
_TAG_MAKE = 0x010F
_TAG_MODEL = 0x0110
_TAG_SOFTWARE = 0x0131
_TAG_DATETIME_ORIGINAL = 0x9003
_TAG_DATETIME_DIGITIZED = 0x9004
_TAG_OFFSET_TIME_ORIGINAL = 0x9011
_TAG_OFFSET_TIME_DIGITIZED = 0x9012
_TAG_USER_COMMENT = 0x9286

NEAREST_GPS_WINDOW_SEC = 12 * 3600  # ±12 hours
TIME_CONFLICT_THRESHOLD_SEC = 24 * 3600  # > 24 hours
MAX_LIVE_PHOTO_DURATION_SEC = 6.0
BURST_WINDOW_SEC = 10.0
BURST_MAX_HAMMING_DIST = 6
MIN_VALID_YEAR = 1990
MAX_VALID_YEAR = 2100
DB_UPSERT_BATCH_SIZE = 500
SIDECAR_PREFIX_BUCKET_LEN = 16
SIDECAR_SHORT_BUCKET_LEN = 4
WINDOWS_EXTENDED_PATH_THRESHOLD = 240

_IMAGE_FTYP_BRANDS: frozenset[bytes] = frozenset(
    {b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1", b"avif", b"avis"}
)
_HDR_TRANSFERS: frozenset[str] = frozenset(
    {"smpte2084", "arib-std-b67", "smpte428", "bt2020-10", "bt2020-12"}
)
_SDR_TRANSFERS: frozenset[str] = frozenset(
    {"bt709", "smpte170m", "iec61966-2-1", "bt470bg", "bt470m", "gamma22", "gamma28"}
)

FfprobeRunner = Callable[[Path], Mapping[str, Any]]
GpsTimezoneResolver = Callable[[float, float], str | None]
VadDetector = Callable[[Path], Sequence[tuple[int, int]] | None]
VideoProxyGenerator = Callable[[Path, Path], None]


class FfprobeError(RuntimeError):
    """Raised when `ffprobe` fails or is unavailable while probing a video container."""


@dataclass(frozen=True)
class HomeLocation:
    """Dated home location from `config/profile.yaml`."""

    label: str
    start_date: date
    end_date: date | None
    lat: float
    lon: float
    timezone: str


@dataclass(frozen=True)
class TripConfig:
    """Explicit or GPS-inferred away-from-home trip span."""

    label: str
    start_date: date
    end_date: date
    timezone: str
    lat: float | None = None
    lon: float | None = None
    chapter_id: str | None = None


@dataclass(frozen=True)
class ProfileConfig:
    """Parsed `config/profile.yaml` fields needed for Stage 1 timezone & trip resolution."""

    trip_radius_km: float = 50.0
    home_locations: tuple[HomeLocation, ...] = ()
    trips: tuple[TripConfig, ...] = ()


@dataclass(frozen=True)
class SidecarMetadata:
    """Normalized metadata parsed from a Google Takeout JSON sidecar."""

    title: str | None = None
    photo_taken_ts: int | None = None
    lat: float | None = None
    lon: float | None = None
    favorited: bool = False
    people: tuple[str, ...] = ()


@dataclass(frozen=True)
class PhotoExifMetadata:
    """Extracted EXIF, GPS, perceptual hash, sharpness, and Motion Photo flags for an image."""

    datetime_original: datetime | None = None  # Naive local wall-clock time
    offset_original: timezone | None = None
    offset_str: str | None = None
    lat: float | None = None
    lon: float | None = None
    has_camera_exif: bool = False
    is_screenshot_exif: bool = False
    has_embedded_motion: bool = False
    phash: str | None = None
    sharpness_score: float | None = None


@dataclass(frozen=True)
class VideoProbeMetadata:
    """Container & stream metadata parsed from `ffprobe` JSON output."""

    duration_sec: float | None = None
    is_vfr: bool = False
    is_hdr: bool = False
    quicktime_creationdate_local: datetime | None = None  # Naive local wall time when offset present
    quicktime_offset: timezone | None = None
    quicktime_offset_str: str | None = None
    quicktime_creationdate_utc_ts: float | None = None
    container_create_date_utc_ts: float | None = None
    lat: float | None = None
    lon: float | None = None
    has_camera_tags: bool = False


@dataclass(frozen=True)
class ResolvedTimestamp:
    """Canonical resolved timestamp & timezone result for an asset."""

    taken_local_iso: str | None
    timezone_name: str | None
    tz_source: str
    time_conflict: int
    year: int | None
    utc_epoch: float | None


@dataclass(frozen=True)
class IngestSummary:
    """Aggregate statistics returned by `ingest_takeout`."""

    scanned_files: int
    unique_assets: int
    recorded_paths: int
    photos: int
    videos: int
    motion_photos: int
    matched_sidecars: int
    undated_assets: int
    time_conflicts: int


# ---------------------------------------------------------------------------
# Windows Long-Path (`\\?\`), NFC Normalization, TimezoneFinder & GeoNames
# ---------------------------------------------------------------------------


def normalize_nfc(text: str) -> str:
    """Normalize Unicode text to canonical NFC composition."""
    return unicodedata.normalize("NFC", text)


def strip_extended_length_prefix(path: str | Path) -> Path:
    """Strip Windows `\\\\?\\` or `\\\\?\\UNC\\` prefix before `rel_path` or `as_uri()`."""
    raw = str(path)
    if raw.startswith(("\\\\?\\UNC\\", "//?/UNC/")):
        return Path("\\\\" + raw[8:])
    if raw.startswith(("\\\\?\\", "//?/")):
        return Path(raw[4:])
    return Path(raw)


def to_extended_os_path(
    path: str | Path,
    *,
    os_name: str | None = None,
    force_extended: bool = False,
) -> Path:
    """Return an OS-safe path, adding Windows `\\\\?\\` prefix for `>= 240`-char file I/O."""
    active_os = os.name if os_name is None else os_name
    stripped = strip_extended_length_prefix(path)
    abs_str = os.path.abspath(str(stripped))
    if active_os == "nt":
        win_str = abs_str.replace("/", "\\")
        if not win_str.startswith("\\\\?\\") and (
            force_extended or len(win_str) >= WINDOWS_EXTENDED_PATH_THRESHOLD
        ):
            if win_str.startswith("\\\\"):
                return Path("\\\\?\\UNC\\" + win_str[2:])
            return Path("\\\\?\\" + win_str)
        return Path(win_str)
    return Path(abs_str)


def clean_rel_path(path: str | Path, root: str | Path) -> str:
    """Compute a clean POSIX `rel_path` after stripping any Windows `\\\\?\\` prefixes."""
    p_clean = Path(os.path.abspath(str(strip_extended_length_prefix(path))))
    r_clean = Path(os.path.abspath(str(strip_extended_length_prefix(root))))
    return p_clean.relative_to(r_clean).as_posix()


_TZ_FINDER: TimezoneFinder | None = None


def default_gps_timezone_resolver(lat: float, lon: float) -> str | None:
    """Resolve `(lat, lon)` offline to an IANA timezone name via `TimezoneFinder`."""
    global _TZ_FINDER
    if _TZ_FINDER is None:
        _TZ_FINDER = TimezoneFinder()
    tz_name = _TZ_FINDER.timezone_at(lat=lat, lng=lon)
    if not tz_name:
        return None
    try:
        ZoneInfo(tz_name)
    except ZoneInfoNotFoundError:
        return None
    return tz_name


_GEONAMES_INDEX: tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]] | None = None


def _get_geonames_city_index() -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]] | None:
    """Lazily load offline GeoNames city coordinates and populations into NumPy arrays."""
    global _GEONAMES_INDEX
    if _GEONAMES_INDEX is not None:
        return _GEONAMES_INDEX
    try:
        import geonamescache  # type: ignore[import-untyped]

        gc = geonamescache.GeonamesCache()
        records = list(gc.get_cities().values())
        if not records:
            return None
        lats_rad = np.radians(np.array([float(r["latitude"]) for r in records], dtype=np.float64))
        lons_rad = np.radians(np.array([float(r["longitude"]) for r in records], dtype=np.float64))
        pops = np.array([int(r.get("population") or 0) for r in records], dtype=np.int64)
        names = tuple(normalize_nfc(str(r["name"])) for r in records)
        _GEONAMES_INDEX = (lats_rad, lons_rad, pops, names)
        return _GEONAMES_INDEX
    except Exception:
        return None


def reverse_geocode_city_offline(
    lat: float,
    lon: float,
    *,
    fallback_timezone: str | None = None,
) -> str:
    """Resolve `(lat, lon)` offline to the nearest GeoNames city name (preferring major metro <= 15 km)."""
    idx = _get_geonames_city_index()
    if idx is not None:
        lats_rad, lons_rad, pops, names = idx
        phi = math.radians(lat)
        lam = math.radians(lon)
        dphi = lats_rad - phi
        dlam = lons_rad - lam
        a = (
            np.sin(dphi / 2.0) ** 2
            + math.cos(phi) * np.cos(lats_rad) * np.sin(dlam / 2.0) ** 2
        )
        dists_km = 2.0 * 6371.0088 * np.arctan2(
            np.sqrt(a),
            np.sqrt(np.maximum(0.0, 1.0 - a)),
        )
        within_metro = np.where(dists_km <= 15.0)[0]
        if len(within_metro) > 0:
            best_idx = int(within_metro[int(np.argmax(pops[within_metro]))])
        else:
            best_idx = int(np.argmin(dists_km))
        return names[best_idx]

    if fallback_timezone:
        return fallback_timezone.split("/")[-1].replace("_", " ")
    return "Trip"


def _slugify(text: str) -> str:
    folded = (
        text.replace("đ", "d")
        .replace("Đ", "D")
        .replace("ð", "d")
        .replace("Ð", "D")
    )
    decomposed = unicodedata.normalize("NFKD", folded)
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_text.lower()).strip("_")
    return slug or "trip"


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two WGS84 coordinates."""
    r_km = 6371.0088
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * r_km * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _normalize_gps_pair(lat: Any, lon: Any) -> tuple[float, float] | tuple[None, None]:
    """Validate `(lat, lon)` and reject Google Takeout's `(0.0, 0.0)` Null Island sentinel."""
    if lat is None or lon is None or isinstance(lat, bool) or isinstance(lon, bool):
        return None, None
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return None, None
    if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
        return None, None
    if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
        return None, None
    if abs(lat_f) < 1e-6 and abs(lon_f) < 1e-6:
        return None, None
    return lat_f, lon_f


def compute_file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Stream-compute hex SHA-256 of a file without loading entire videos into memory."""
    digest = hashlib.sha256()
    io_path = to_extended_os_path(path)
    with io_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Profile YAML Loader (`home_locations` + optional `trips`)
# ---------------------------------------------------------------------------


def _parse_iso_date(value: Any, field_name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a YYYY-MM-DD date string, got {value!r}")
    text = value.strip()
    if "T" in text:
        return datetime.fromisoformat(text).date()
    return date.fromisoformat(text)


def load_profile_config(profile_path: str | Path | None) -> ProfileConfig:
    """Load and validate `home_locations` and optional `trips` from `config/profile.yaml`."""
    if profile_path is None:
        return ProfileConfig()
    io_path = to_extended_os_path(profile_path)
    raw = yaml.safe_load(io_path.read_text(encoding="utf-8"))
    if raw is None:
        return ProfileConfig()
    if not isinstance(raw, dict):
        raise ValueError(f"Profile YAML at {profile_path} must decode to a mapping")

    radius_raw = raw.get("trip_radius_km", 50.0)
    if isinstance(radius_raw, bool) or not isinstance(radius_raw, (int, float)):
        raise ValueError(f"trip_radius_km must be a positive number, got {radius_raw!r}")
    trip_radius_km = float(radius_raw)
    if not math.isfinite(trip_radius_km) or trip_radius_km <= 0.0:
        raise ValueError(f"trip_radius_km must be > 0, got {trip_radius_km!r}")

    homes: list[HomeLocation] = []
    for idx, item in enumerate(raw.get("home_locations") or ()):
        if not isinstance(item, dict):
            raise ValueError(f"home_locations[{idx}] must be a mapping")
        label = str(item.get("label") or f"home_{idx}").strip()
        tz_name = str(item.get("timezone") or "").strip()
        if not tz_name:
            raise ValueError(f"home_locations[{idx}] missing timezone")
        ZoneInfo(tz_name)  # Validate IANA timezone eagerly

        start_d = _parse_iso_date(item.get("start_date"), f"home_locations[{idx}].start_date")
        end_raw = item.get("end_date")
        end_d = (
            None
            if end_raw is None
            else _parse_iso_date(end_raw, f"home_locations[{idx}].end_date")
        )
        if end_d is not None and end_d < start_d:
            raise ValueError(
                f"home_locations[{idx}] end_date {end_d} precedes start_date {start_d}"
            )
        lat_f = float(item["lat"])
        lon_f = float(item["lon"])
        if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
            raise ValueError(f"home_locations[{idx}] invalid coordinates ({lat_f}, {lon_f})")
        homes.append(
            HomeLocation(
                label=label,
                start_date=start_d,
                end_date=end_d,
                lat=lat_f,
                lon=lon_f,
                timezone=tz_name,
            )
        )
    homes.sort(key=lambda h: h.start_date)

    trips: list[TripConfig] = []
    for idx, item in enumerate(raw.get("trips") or ()):
        if not isinstance(item, dict):
            raise ValueError(f"trips[{idx}] must be a mapping")
        label = str(
            item.get("label") or item.get("name") or item.get("title") or f"trip_{idx + 1}"
        ).strip()
        tz_name = str(item.get("timezone") or "").strip()
        if not tz_name:
            raise ValueError(f"trips[{idx}] missing timezone")
        ZoneInfo(tz_name)

        start_d = _parse_iso_date(item.get("start_date"), f"trips[{idx}].start_date")
        end_d = _parse_iso_date(item.get("end_date"), f"trips[{idx}].end_date")
        if end_d < start_d:
            raise ValueError(f"trips[{idx}] end_date {end_d} precedes start_date {start_d}")

        lat_val, lon_val = _normalize_gps_pair(item.get("lat"), item.get("lon"))
        chapter_id_raw = item.get("chapter_id")
        chapter_id = (
            str(chapter_id_raw).strip()
            if isinstance(chapter_id_raw, str) and chapter_id_raw.strip()
            else f"trip_{start_d.strftime('%Y%m%d')}_{_slugify(label)}"
        )
        trips.append(
            TripConfig(
                label=label,
                start_date=start_d,
                end_date=end_d,
                timezone=tz_name,
                lat=lat_val,
                lon=lon_val,
                chapter_id=chapter_id,
            )
        )
    trips.sort(key=lambda t: t.start_date)

    return ProfileConfig(
        trip_radius_km=trip_radius_km,
        home_locations=tuple(homes),
        trips=tuple(trips),
    )


def find_active_home_for_date(profile: ProfileConfig, target_date: date) -> HomeLocation | None:
    """Return the active `HomeLocation` covering `target_date`, if any."""
    matched: HomeLocation | None = None
    for home in profile.home_locations:
        if home.start_date <= target_date and (
            home.end_date is None or target_date <= home.end_date
        ):
            matched = home
    return matched


def find_active_home_for_utc(profile: ProfileConfig, utc_epoch: float) -> HomeLocation | None:
    """Return the `HomeLocation` covering `utc_epoch` evaluated in each home's own timezone."""
    utc_dt = datetime.fromtimestamp(utc_epoch, tz=UTC)
    matched: HomeLocation | None = None
    for home in profile.home_locations:
        local_d = utc_dt.astimezone(ZoneInfo(home.timezone)).date()
        if home.start_date <= local_d and (home.end_date is None or local_d <= home.end_date):
            matched = home
    return matched


def find_trip_for_date(trips: Sequence[TripConfig], target_date: date) -> TripConfig | None:
    """Return the first `TripConfig` whose `[start_date, end_date]` covers `target_date`."""
    for trip in trips:
        if trip.start_date <= target_date <= trip.end_date:
            return trip
    return None


def find_trip_for_utc(trips: Sequence[TripConfig], utc_epoch: float) -> TripConfig | None:
    """Return the first `TripConfig` covering `utc_epoch` when converted to `trip.timezone`."""
    utc_dt = datetime.fromtimestamp(utc_epoch, tz=UTC)
    for trip in trips:
        local_d = utc_dt.astimezone(ZoneInfo(trip.timezone)).date()
        if trip.start_date <= local_d <= trip.end_date:
            return trip
    return None


# ---------------------------------------------------------------------------
# Media Classification & Google Takeout Sidecar Matcher (NFC + Bucketed)
# ---------------------------------------------------------------------------


def _is_pixel_mp_extension(ext: str) -> bool:
    return bool(_PIXEL_MP_EXT_RE.match(ext))


def _has_jpeg_magic(path: Path) -> bool:
    try:
        with to_extended_os_path(path).open("rb") as fh:
            head = fh.read(4)
        return len(head) >= 3 and head[:3] == b"\xff\xd8\xff"
    except OSError:
        return False


def classify_file_kind(path: Path) -> str | None:
    """Return `'photo'`, `'video'`, `'sidecar'`, or `None` for non-media files."""
    name_nfc = normalize_nfc(path.name)
    name_lower = name_nfc.lower()
    if name_lower.endswith(".json"):
        if name_lower in FOLDER_METADATA_JSON_NAMES:
            return None
        return "sidecar"

    ext = Path(name_nfc).suffix.lower()
    if ext in PHOTO_EXTENSIONS:
        return "photo"
    if ext in STANDARD_VIDEO_EXTENSIONS:
        return "video"
    if _is_pixel_mp_extension(ext):
        # Pixel Takeout `.mp` / `.mp~2` files are typically MP4 motion streams,
        # but guard against JPEG files exported with `.MP` suffix.
        return "photo" if _has_jpeg_magic(path) else "video"
    return None


def infer_album_from_rel_path(rel_path: str) -> str | None:
    """Infer Google Takeout album name from POSIX `rel_path` (`None` for year/root folders)."""
    parts = [p for p in Path(rel_path).parts[:-1] if p not in (".", "")]
    while parts and parts[0].lower() in ("takeout", "google photos"):
        parts.pop(0)
    if not parts:
        return None
    folder = normalize_nfc(parts[-1])
    if _YEAR_FOLDER_RE.match(folder):
        return None
    return folder


@dataclass(frozen=True)
class _ParsedMediaName:
    filename: str
    stem: str
    ext: str
    counter: str | None
    stem_no_counter: str
    uncounted_filename: str
    is_edited: bool
    unedited_stem_no_counter: str
    unedited_filename: str
    unedited_with_counter_filename: str
    pairing_key: tuple[str, str]
    is_pixel_motion_name: bool


def _parse_media_filename(filename: str) -> _ParsedMediaName:
    norm_filename = normalize_nfc(filename)
    # Handle `.mp~2` style extensions cleanly alongside standard `.jpg`/`.mp4`.
    mp_tilde_match = re.search(r"(\.mp~\d+)$", norm_filename, re.IGNORECASE)
    if mp_tilde_match:
        ext = mp_tilde_match.group(1)
        stem = norm_filename[: -len(ext)]
    else:
        p = Path(norm_filename)
        ext = p.suffix
        stem = norm_filename[: len(norm_filename) - len(ext)] if ext else norm_filename

    counter: str | None = None
    stem_no_counter = stem
    m_cnt = _COUNTER_SUFFIX_RE.match(stem)
    if m_cnt:
        stem_no_counter = m_cnt.group("base")
        counter = m_cnt.group("counter")

    is_edited = False
    unedited_stem = stem_no_counter
    m_ed = _EDITED_SUFFIX_RE.match(stem_no_counter)
    if m_ed:
        is_edited = True
        unedited_stem = m_ed.group("base")
        # Also handle IMG_1234(1)-edited.jpg where counter preceded -edited
        m_cnt2 = _COUNTER_SUFFIX_RE.match(unedited_stem)
        if m_cnt2 and counter is None:
            unedited_stem = m_cnt2.group("base")
            counter = m_cnt2.group("counter")

    # Detect Pixel Motion Photo naming (`PXL_*.MP.jpg`, `*.MP.jpg`, `MVIMG*`)
    is_pixel_mp_stem = False
    pairing_base = unedited_stem if is_edited else stem_no_counter
    m_mp = _PIXEL_MP_STEM_RE.match(pairing_base)
    if m_mp:
        is_pixel_mp_stem = True
        pairing_base = m_mp.group("base")

    is_mvimg = bool(_MVIMG_PREFIX_RE.match(pairing_base))
    is_pixel_motion_name = (is_pixel_mp_stem or is_mvimg) and (
        ext.lower() in PHOTO_EXTENSIONS or _is_pixel_mp_extension(ext)
    )

    uncounted_filename = f"{stem_no_counter}{ext}"
    unedited_filename = f"{unedited_stem}{ext}"
    unedited_with_counter_filename = (
        f"{unedited_stem}{counter}{ext}" if counter else unedited_filename
    )
    pairing_key = (pairing_base.lower(), (counter or "").lower())

    return _ParsedMediaName(
        filename=norm_filename,
        stem=stem,
        ext=ext,
        counter=counter,
        stem_no_counter=stem_no_counter,
        uncounted_filename=uncounted_filename,
        is_edited=is_edited,
        unedited_stem_no_counter=unedited_stem,
        unedited_filename=unedited_filename,
        unedited_with_counter_filename=unedited_with_counter_filename,
        pairing_key=pairing_key,
        is_pixel_motion_name=is_pixel_motion_name,
    )


@dataclass(frozen=True)
class _ParsedSidecarName:
    path: Path
    name_lower: str
    body: str
    body_lower: str
    counter: str | None
    body_no_counter: str
    body_no_counter_lower: str
    utf8_body_len: int


def _parse_sidecar_filename(path: Path) -> _ParsedSidecarName:
    name = normalize_nfc(path.name)
    body = name[:-5] if name.lower().endswith(".json") else normalize_nfc(path.stem)
    counter: str | None = None
    body_no_counter = body
    m_cnt = _COUNTER_SUFFIX_RE.match(body)
    if m_cnt:
        body_no_counter = m_cnt.group("base")
        counter = m_cnt.group("counter")
    return _ParsedSidecarName(
        path=path,
        name_lower=name.lower(),
        body=body,
        body_lower=body.lower(),
        counter=counter,
        body_no_counter=body_no_counter,
        body_no_counter_lower=body_no_counter.lower(),
        utf8_body_len=len(body_no_counter.encode("utf-8")),
    )


def parse_sidecar_json(sidecar_path: Path) -> SidecarMetadata:
    """Parse `photoTakenTime`, `geoDataExif`/`geoData`, `favorited`, and `people` from Takeout JSON."""
    try:
        raw = json.loads(
            to_extended_os_path(sidecar_path).read_text(encoding="utf-8", errors="replace")
        )
    except (OSError, json.JSONDecodeError):
        return SidecarMetadata()
    if not isinstance(raw, dict):
        return SidecarMetadata()

    title_raw = raw.get("title")
    title = (
        normalize_nfc(title_raw.strip())
        if isinstance(title_raw, str) and title_raw.strip()
        else None
    )

    photo_taken_ts: int | None = None
    ptt = raw.get("photoTakenTime")
    if isinstance(ptt, dict) and ptt.get("timestamp") is not None:
        try:
            ts_int = int(str(ptt["timestamp"]).strip())
            if ts_int > 0:
                dt_check = datetime.fromtimestamp(ts_int, tz=UTC)
                if MIN_VALID_YEAR <= dt_check.year <= MAX_VALID_YEAR:
                    photo_taken_ts = ts_int
        except (ValueError, OSError, OverflowError):
            photo_taken_ts = None

    lat: float | None = None
    lon: float | None = None
    for geo_key in ("geoDataExif", "geoData"):
        geo = raw.get(geo_key)
        if isinstance(geo, dict):
            cand_lat, cand_lon = _normalize_gps_pair(
                geo.get("latitude"),
                geo.get("longitude"),
            )
            if cand_lat is not None and cand_lon is not None:
                lat, lon = cand_lat, cand_lon
                break

    favorited = bool(raw.get("favorited") is True)

    people_names: set[str] = set()
    raw_people = raw.get("people")
    if isinstance(raw_people, list):
        for entry in raw_people:
            if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                cleaned = normalize_nfc(entry["name"].strip())
                if cleaned:
                    people_names.add(cleaned)
            elif isinstance(entry, str) and entry.strip():
                people_names.add(normalize_nfc(entry.strip()))

    return SidecarMetadata(
        title=title,
        photo_taken_ts=photo_taken_ts,
        lat=lat,
        lon=lon,
        favorited=favorited,
        people=tuple(sorted(people_names)),
    )


def match_sidecars_in_directory(
    media_paths: Sequence[Path],
    sidecar_paths: Sequence[Path],
) -> dict[Path, Path]:
    """Match media files in a directory to their Google Takeout JSON sidecars.

    Handles:
    1. Standard `*.supplemental-metadata.json` and legacy `*.json` (NFC-normalized)
    2. Shifted duplicate counters (`IMG_3479(1).jpg` -> `IMG_3479.jpg.supplemental-metadata(1).json`
       or `IMG_3479.jpg(1).json`)
    3. Stem-only sidecars (`IMG_3479.supplemental-metadata.json` / `IMG_3479.json`)
    4. Prefix-bucketed (`O(1)` amortized) 46–51 char and UTF-8 multi-byte truncations with strict
       JSON `"title"` stem verification so neighboring burst files never hijack another's sidecar
    5. `-edited` / `-effects` / `-smile` / `-pop` fallback to base photo sidecar
    """
    if not media_paths or not sidecar_paths:
        return {}

    by_lower_name: dict[str, Path] = {}
    buckets_long: dict[str, list[_ParsedSidecarName]] = {}
    buckets_short: dict[str, list[_ParsedSidecarName]] = {}
    very_short_sidecars: list[_ParsedSidecarName] = []

    for sp in sidecar_paths:
        ps = _parse_sidecar_filename(sp)
        by_lower_name[ps.name_lower] = sp
        pfx = ps.body_no_counter_lower
        if len(pfx) >= SIDECAR_PREFIX_BUCKET_LEN:
            buckets_long.setdefault(pfx[:SIDECAR_PREFIX_BUCKET_LEN], []).append(ps)
        elif len(pfx) >= SIDECAR_SHORT_BUCKET_LEN:
            buckets_short.setdefault(pfx[:SIDECAR_SHORT_BUCKET_LEN], []).append(ps)
        elif pfx:
            very_short_sidecars.append(ps)

    title_cache: dict[Path, _ParsedMediaName | None] = {}

    def _get_sidecar_parsed_title(sp: Path) -> _ParsedMediaName | None:
        if sp not in title_cache:
            meta = parse_sidecar_json(sp)
            title_cache[sp] = _parse_media_filename(meta.title) if meta.title else None
        return title_cache[sp]

    def _candidate_sidecars_for(expected_full: str, expected_stem_full: str) -> list[_ParsedSidecarName]:
        seen_paths: set[Path] = set()
        out: list[_ParsedSidecarName] = []
        for probe_str in (expected_full, expected_stem_full):
            if len(probe_str) >= SIDECAR_PREFIX_BUCKET_LEN:
                for item in buckets_long.get(probe_str[:SIDECAR_PREFIX_BUCKET_LEN], ()):
                    if item.path not in seen_paths:
                        seen_paths.add(item.path)
                        out.append(item)
            if len(probe_str) >= SIDECAR_SHORT_BUCKET_LEN:
                for item in buckets_short.get(probe_str[:SIDECAR_SHORT_BUCKET_LEN], ()):
                    if item.path not in seen_paths:
                        seen_paths.add(item.path)
                        out.append(item)
        for item in very_short_sidecars:
            if item.path not in seen_paths:
                seen_paths.add(item.path)
                out.append(item)
        return out

    def _match_target(
        full_name: str,
        uncounted_name: str,
        stem_no_counter: str,
        counter: str | None,
        claimed_by_non_edited: set[Path] | None = None,
    ) -> Path | None:
        full_l = full_name.lower()
        uncounted_l = uncounted_name.lower()
        stem_nc_l = stem_no_counter.lower()
        cnt_l = counter.lower() if counter else None

        # Tier 1: Exact direct match
        for cand in (
            f"{full_l}.supplemental-metadata.json",
            f"{full_l}.json",
        ):
            if cand in by_lower_name:
                return by_lower_name[cand]

        # Tier 2: Shifted counter exact match (`IMG_3479(1).jpg` -> `IMG_3479.jpg.supplemental-metadata(1).json`)
        if cnt_l:
            for cand in (
                f"{uncounted_l}.supplemental-metadata{cnt_l}.json",
                f"{uncounted_l}{cnt_l}.json",
                f"{stem_nc_l}.supplemental-metadata{cnt_l}.json",
                f"{stem_nc_l}{cnt_l}.json",
            ):
                if cand in by_lower_name:
                    return by_lower_name[cand]
        else:
            # Tier 3: Stem-only exact match when uncounted
            for cand in (
                f"{stem_nc_l}.supplemental-metadata.json",
                f"{stem_nc_l}.json",
            ):
                if cand in by_lower_name:
                    return by_lower_name[cand]

        # Tier 4: Prefix-bucketed truncated `.supplemental-metadata` or truncated long filename
        probe_base_a = uncounted_l if cnt_l else full_l
        candidates_pool = _candidate_sidecars_for(
            f"{probe_base_a}.supplemental-metadata",
            f"{stem_nc_l}.supplemental-metadata",
        )
        if cnt_l and full_l != probe_base_a:
            full_stem_l = full_l[: -len(Path(full_l).suffix)] if Path(full_l).suffix else full_l
            extra_pool = _candidate_sidecars_for(
                f"{full_l}.supplemental-metadata",
                f"{full_stem_l}.supplemental-metadata",
            )
            existing_paths = {c.path for c in candidates_pool}
            for item in extra_pool:
                if item.path not in existing_paths:
                    candidates_pool.append(item)

        best_candidates: list[tuple[int, int, Path]] = []
        for ps in candidates_pool:
            if claimed_by_non_edited is not None and ps.path in claimed_by_non_edited:
                continue

            ps_cnt_l = ps.counter.lower() if ps.counter else None
            if cnt_l != ps_cnt_l:
                if not (cnt_l is not None and ps_cnt_l is None and cnt_l in ps.body_lower):
                    continue
                target_base_l = full_l
                target_stem_l = full_l[: -len(Path(full_l).suffix)] if Path(full_l).suffix else full_l
            else:
                target_base_l = uncounted_l if cnt_l else full_l
                target_stem_l = stem_nc_l

            expected_full = f"{target_base_l}.supplemental-metadata"
            expected_stem_full = f"{target_stem_l}.supplemental-metadata"
            prefix = ps.body_no_counter_lower
            if not prefix:
                continue

            is_suffix_trunc = (
                expected_full.startswith(prefix)
                and prefix.startswith(f"{target_base_l}.")
            ) or (
                expected_stem_full.startswith(prefix)
                and prefix.startswith(f"{target_stem_l}.sup")
            )
            is_long_name_trunc = (
                ps.utf8_body_len >= 42 or len(prefix) >= 40
            ) and (
                expected_full.startswith(prefix)
                or target_base_l.startswith(prefix)
            )

            if not (is_suffix_trunc or is_long_name_trunc):
                continue

            sc_parsed = _get_sidecar_parsed_title(ps.path)
            title_bonus = 0
            if sc_parsed is not None:
                sc_full_l = sc_parsed.filename.lower()
                sc_ext = sc_parsed.ext.lower()
                target_ext = Path(target_base_l).suffix.lower()
                if (
                    sc_ext
                    and target_ext
                    and sc_ext != target_ext
                    and (sc_ext in PHOTO_EXTENSIONS) != (target_ext in PHOTO_EXTENSIONS)
                ):
                    continue

                sc_stem_l = sc_parsed.stem_no_counter.lower()
                sc_unedited_l = sc_parsed.unedited_stem_no_counter.lower()
                # Non-hijacking invariant: if the sidecar JSON carries a non-empty `"title"`,
                # its stem MUST match `target_stem_l` (or be the untruncated continuation of a
                # disk-truncated >=42-byte media stem). Rejects `frame_001` hijacking by `frame_002`.
                stem_matches = sc_stem_l in (target_stem_l, stem_nc_l) or sc_unedited_l in (
                    target_stem_l,
                    stem_nc_l,
                )
                disk_stem_was_truncated = (
                    len(target_stem_l.encode("utf-8")) >= 42
                    and sc_stem_l.startswith(target_stem_l)
                )
                if not (stem_matches or disk_stem_was_truncated):
                    continue

                if sc_full_l == full_l:
                    title_bonus = 2
                elif sc_full_l == uncounted_l or sc_stem_l == target_stem_l:
                    title_bonus = 1

            best_candidates.append((title_bonus, len(prefix), ps.path))

        if best_candidates:
            best_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            return best_candidates[0][2]

        return None

    matched: dict[Path, Path] = {}
    claimed_primary_sidecars: set[Path] = set()
    parsed_media = [(mp, _parse_media_filename(mp.name)) for mp in media_paths]

    # Pass A: Non-edited media files claim their primary sidecars first.
    for mp, parsed in parsed_media:
        if parsed.is_edited:
            continue
        hit = _match_target(
            full_name=parsed.filename,
            uncounted_name=parsed.uncounted_filename,
            stem_no_counter=parsed.stem_no_counter,
            counter=parsed.counter,
            claimed_by_non_edited=claimed_primary_sidecars,
        )
        if hit is not None:
            matched[mp] = hit
            claimed_primary_sidecars.add(hit)

    # Pass B: `-edited` variants match dedicated `-edited` sidecars first, then fall back to base photo's sidecar.
    for mp, parsed in parsed_media:
        if not parsed.is_edited:
            continue
        hit = _match_target(
            full_name=parsed.filename,
            uncounted_name=parsed.uncounted_filename,
            stem_no_counter=parsed.stem_no_counter,
            counter=parsed.counter,
            claimed_by_non_edited=claimed_primary_sidecars,
        )
        if hit is None:
            hit = _match_target(
                full_name=parsed.unedited_with_counter_filename,
                uncounted_name=parsed.unedited_filename,
                stem_no_counter=parsed.unedited_stem_no_counter,
                counter=parsed.counter,
                claimed_by_non_edited=None,
            )
        if hit is not None:
            matched[mp] = hit

    return matched


# ---------------------------------------------------------------------------
# Photo EXIF, Perceptual Hash (`phash`), Sharpness & Embedded Motion Extraction
# ---------------------------------------------------------------------------


def _rational_to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, tuple) and len(val) == 2:
        num, den = val
        try:
            den_f = float(den)
            if den_f == 0.0:
                return None
            f = float(num) / den_f
            return f if math.isfinite(f) else None
        except (TypeError, ValueError):
            return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _dms_to_decimal(dms: Any, ref: Any) -> float | None:
    if not isinstance(dms, (tuple, list)) or len(dms) != 3:
        return None
    deg = _rational_to_float(dms[0])
    minutes = _rational_to_float(dms[1])
    seconds = _rational_to_float(dms[2])
    if deg is None or minutes is None or seconds is None:
        return None
    decimal = deg + (minutes / 60.0) + (seconds / 3600.0)
    ref_str = (
        ref.decode("ascii", errors="ignore")
        if isinstance(ref, (bytes, bytearray))
        else str(ref or "")
    ).strip().upper()
    if ref_str in ("S", "W"):
        decimal = -abs(decimal)
    elif ref_str in ("N", "E"):
        decimal = abs(decimal)
    return decimal


def _parse_exif_datetime_naive(raw_val: Any) -> datetime | None:
    if raw_val is None:
        return None
    text = (
        raw_val.decode("utf-8", errors="ignore")
        if isinstance(raw_val, (bytes, bytearray))
        else str(raw_val)
    ).strip("\x00 ").strip()
    if not text or text.startswith("0000:00:00"):
        return None

    text_main = text[:19]
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = datetime.strptime(text_main, fmt)
            if MIN_VALID_YEAR <= dt.year <= MAX_VALID_YEAR:
                return dt
        except ValueError:
            continue
    return None


def _parse_offset_str(raw_val: Any) -> tuple[timezone | None, str | None]:
    if raw_val is None:
        return None, None
    text = (
        raw_val.decode("ascii", errors="ignore")
        if isinstance(raw_val, (bytes, bytearray))
        else str(raw_val)
    ).strip("\x00 ").strip()
    if not text:
        return None, None
    if text.upper() == "Z":
        return UTC, "+00:00"
    m = _OFFSET_STR_RE.match(text)
    if not m:
        return None, None
    sign_char, hh_s, mm_s = m.groups()
    hh, mm = int(hh_s), int(mm_s)
    if hh > 14 or mm >= 60:
        return None, None
    delta = timedelta(hours=hh, minutes=mm)
    if sign_char == "-":
        delta = -delta
    canonical = f"{sign_char}{hh:02d}:{mm:02d}"
    return timezone(delta), canonical


def find_embedded_mp4_offset(data: bytes) -> int | None:
    """Locate the byte offset of an embedded ISO-BMFF (`ftyp`) motion video trailer inside an image."""
    search_pos = 4
    total_len = len(data)
    while True:
        idx = data.find(b"ftyp", search_pos)
        if idx < 0 or idx + 8 > total_len:
            return None
        box_start = idx - 4
        if box_start > 0:
            box_size = int.from_bytes(data[box_start:idx], "big")
            major_brand = data[idx + 4 : idx + 8]
            if (
                16 <= box_size <= 512
                and box_start + box_size <= total_len
                and all(0x20 <= b <= 0x7E for b in major_brand)
                and major_brand.lower() not in _IMAGE_FTYP_BRANDS
            ):
                return box_start
        search_pos = idx + 4


def extract_embedded_motion_mp4(source_image_path: Path, dest_mp4_path: Path) -> bool:
    """Extract an embedded Motion Photo MP4 stream from `source_image_path` into `dest_mp4_path`."""
    try:
        data = to_extended_os_path(source_image_path).read_bytes()
    except OSError:
        return False
    offset = find_embedded_mp4_offset(data)
    if offset is None:
        return False
    try:
        to_extended_os_path(dest_mp4_path.parent).mkdir(parents=True, exist_ok=True)
        to_extended_os_path(dest_mp4_path).write_bytes(data[offset:])
    except OSError:
        return False
    return True


def _detect_embedded_motion_photo_bytes(path: Path) -> bool:
    """Inspect JPEG/HEIC header/XMP and trailer for Pixel/Samsung embedded Motion Photo markers."""
    io_path = to_extended_os_path(path)
    try:
        size = io_path.stat().st_size
        with io_path.open("rb") as fh:
            head = fh.read(min(size, 65536))
            if (
                b"GCamera:MicroVideo" in head
                or b"Camera:MotionPhoto" in head
                or b'MicroVideo="1"' in head
                or b'MotionPhoto="1"' in head
            ):
                return True
            if size > 32:
                window_start = max(0, size - 4 * 1024 * 1024)
                fh.seek(window_start)
                tail = fh.read()
                if window_start == 0:
                    return find_embedded_mp4_offset(tail) is not None
                # `tail` starts past offset 0, so any valid non-image `ftyp` inside `tail` is embedded
                idx = tail.find(b"ftyp", 4)
                while idx >= 4 and idx + 8 <= len(tail):
                    box_size = int.from_bytes(tail[idx - 4 : idx], "big")
                    brand = tail[idx + 4 : idx + 8]
                    if (
                        16 <= box_size <= 512
                        and (idx - 4 + box_size) <= len(tail)
                        and all(0x20 <= b <= 0x7E for b in brand)
                        and brand.lower() not in _IMAGE_FTYP_BRANDS
                    ):
                        return True
                    idx = tail.find(b"ftyp", idx + 4)
    except OSError:
        return False
    return False


# Precomputed 32x32 DCT-II matrix (top 8 frequencies) for fast deterministic 64-bit pHash.
_DCT_N = 32
_DCT_K = 8
_DCT_MATRIX: np.ndarray = np.zeros((_DCT_K, _DCT_N), dtype=np.float64)
for _i in range(_DCT_K):
    _scale = math.sqrt(1.0 / _DCT_N) if _i == 0 else math.sqrt(2.0 / _DCT_N)
    for _j in range(_DCT_N):
        _DCT_MATRIX[_i, _j] = _scale * math.cos(math.pi * (2 * _j + 1) * _i / (2.0 * _DCT_N))


def compute_phash_and_sharpness(img: Image.Image) -> tuple[str, float]:
    """Compute 64-bit DCT perceptual hash (16 hex chars) and Laplacian variance sharpness."""
    oriented = ImageOps.exif_transpose(img)
    gray_small = oriented.convert("L")

    # 1. 64-bit pHash from 32x32 grayscale DCT low-frequency 8x8 block (median of 63 AC terms)
    resized_32 = gray_small.resize((_DCT_N, _DCT_N), Image.Resampling.BILINEAR)
    pixels_32 = np.asarray(resized_32, dtype=np.float64)
    dct_low = _DCT_MATRIX @ pixels_32 @ _DCT_MATRIX.T  # shape (8, 8)
    ac_terms = dct_low.reshape(-1)[1:]
    median_val = float(np.median(ac_terms))
    bits = (dct_low.reshape(-1) > median_val).astype(np.uint8)
    hash_int = 0
    for bit in bits:
        hash_int = (hash_int << 1) | int(bit)
    phash_hex = f"{hash_int:016x}"

    # 2. Sharpness via 2D discrete Laplacian variance on bounded max-512px grayscale array
    w, h = gray_small.size
    max_edge = max(w, h)
    if max_edge > 512:
        scale = 512.0 / max_edge
        gray_sharp = gray_small.resize(
            (max(3, round(w * scale)), max(3, round(h * scale))),
            Image.Resampling.BILINEAR,
        )
    else:
        gray_sharp = gray_small

    arr = np.asarray(gray_sharp, dtype=np.float64)
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        sharpness = float(np.var(arr))
    else:
        laplacian = (
            arr[:-2, 1:-1]
            + arr[2:, 1:-1]
            + arr[1:-1, :-2]
            + arr[1:-1, 2:]
            - 4.0 * arr[1:-1, 1:-1]
        )
        sharpness = float(np.var(laplacian))

    return phash_hex, round(sharpness, 4)


def phash_hamming_distance(phash_a: str, phash_b: str) -> int:
    """Compute bit-level Hamming distance between two 16-char hex perceptual hashes."""
    return (int(phash_a, 16) ^ int(phash_b, 16)).bit_count()


def extract_photo_metadata(path: Path) -> PhotoExifMetadata:
    """Extract EXIF local timestamp, capture offset, GPS, pHash, sharpness, and Motion Photo flags."""
    has_embedded_motion = _detect_embedded_motion_photo_bytes(path)
    io_path = to_extended_os_path(path)
    try:
        with io_path.open("rb") as fh, Image.open(fh) as img:
            exif = img.getexif()
            exif_ifd: Mapping[int, Any] = {}
            gps_ifd: Mapping[int, Any] = {}
            if exif:
                try:
                    exif_ifd = exif.get_ifd(_EXIF_IFD_TAG) or {}
                except Exception:
                    exif_ifd = {}
                try:
                    gps_ifd = exif.get_ifd(_GPS_IFD_TAG) or {}
                except Exception:
                    gps_ifd = {}

            make_val = exif.get(_TAG_MAKE) if exif else None
            model_val = exif.get(_TAG_MODEL) if exif else None
            software_val = exif.get(_TAG_SOFTWARE) if exif else None
            user_comment = exif_ifd.get(_TAG_USER_COMMENT)

            dt_orig = _parse_exif_datetime_naive(
                exif_ifd.get(_TAG_DATETIME_ORIGINAL)
                or (exif.get(_TAG_DATETIME_ORIGINAL) if exif else None)
            )
            used_digitized = False
            if dt_orig is None:
                dt_orig = _parse_exif_datetime_naive(
                    exif_ifd.get(_TAG_DATETIME_DIGITIZED)
                    or (exif.get(_TAG_DATETIME_DIGITIZED) if exif else None)
                )
                used_digitized = dt_orig is not None

            # Strictly use capture offset (`OffsetTimeOriginal` 0x9011, or `OffsetTimeDigitized`
            # 0x9012 when `DateTimeDigitized` was used). Never fall back to `OffsetTime` (0x9010).
            if used_digitized:
                raw_offset = exif_ifd.get(_TAG_OFFSET_TIME_DIGITIZED)
                if raw_offset is None:
                    raw_offset = exif_ifd.get(_TAG_OFFSET_TIME_ORIGINAL)
            else:
                raw_offset = exif_ifd.get(_TAG_OFFSET_TIME_ORIGINAL)
            offset_tz, offset_str = _parse_offset_str(raw_offset) if dt_orig else (None, None)

            lat: float | None = None
            lon: float | None = None
            if gps_ifd:
                raw_lat = _dms_to_decimal(gps_ifd.get(2), gps_ifd.get(1))
                raw_lon = _dms_to_decimal(gps_ifd.get(4), gps_ifd.get(3))
                lat, lon = _normalize_gps_pair(raw_lat, raw_lon)

            has_camera_exif = bool(
                dt_orig is not None
                or (isinstance(make_val, str) and make_val.strip())
                or (isinstance(model_val, str) and model_val.strip())
            )
            comment_str = (
                user_comment.decode("utf-8", errors="ignore")
                if isinstance(user_comment, (bytes, bytearray))
                else str(user_comment or "")
            )
            software_str = str(software_val or "")
            is_screenshot_exif = (
                "screenshot" in comment_str.lower() or "screenshot" in software_str.lower()
            ) and not (make_val or model_val)

            try:
                phash, sharpness = compute_phash_and_sharpness(img)
            except Exception:
                phash, sharpness = None, None

            return PhotoExifMetadata(
                datetime_original=dt_orig,
                offset_original=offset_tz,
                offset_str=offset_str,
                lat=lat,
                lon=lon,
                has_camera_exif=has_camera_exif,
                is_screenshot_exif=is_screenshot_exif,
                has_embedded_motion=has_embedded_motion,
                phash=phash,
                sharpness_score=sharpness,
            )
    except Exception:
        # Malformed/corrupt image bytes must never crash ingest or drop the asset from archive.db.
        return PhotoExifMetadata(has_embedded_motion=has_embedded_motion)


# ---------------------------------------------------------------------------
# Video Container Probing via `ffprobe`
# ---------------------------------------------------------------------------


def run_ffprobe_json(
    video_path: Path,
    *,
    ffprobe_bin: str = "ffprobe",
    timeout_sec: float = 30.0,
) -> dict[str, Any]:
    """Execute `ffprobe` on `video_path` and return its parsed JSON output."""
    io_target = to_extended_os_path(video_path)
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(io_target),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
        )
    except FileNotFoundError as exc:
        raise FfprobeError(
            f"ffprobe binary {ffprobe_bin!r} not found while probing {video_path}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise FfprobeError(
            f"ffprobe timed out after {timeout_sec}s while probing {video_path}"
        ) from exc

    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        raise FfprobeError(
            f"ffprobe exited with code {proc.returncode} on {video_path}: {stderr}"
        )

    try:
        parsed = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise FfprobeError(f"ffprobe emitted invalid JSON on {video_path}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise FfprobeError(f"ffprobe JSON root must be an object on {video_path}")
    return parsed


def _parse_frame_rate(rate_val: Any) -> float | None:
    if not isinstance(rate_val, str) or not rate_val.strip():
        return None
    text = rate_val.strip()
    if "/" in text:
        num_s, den_s = text.split("/", 1)
        try:
            num = float(num_s)
            den = float(den_s)
        except ValueError:
            return None
        if den <= 0.0 or num <= 0.0:
            return None
        fps = num / den
    else:
        try:
            fps = float(text)
        except ValueError:
            return None
    if not math.isfinite(fps) or fps <= 0.0:
        return None
    return fps


def _parse_duration_tag(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) and f >= 0.0 else None
    if isinstance(val, str):
        text = val.strip()
        if not text:
            return None
        try:
            f = float(text)
            if math.isfinite(f) and f >= 0.0:
                return f
        except ValueError:
            pass
        m = re.match(r"^(\d+):([0-5]\d):([0-5]\d(?:\.\d+)?)$", text)
        if m:
            hh, mm, ss = int(m.group(1)), int(m.group(2)), float(m.group(3))
            return hh * 3600.0 + mm * 60.0 + ss
    return None


def _parse_iso_timestamp_with_optional_offset(
    raw_val: Any,
) -> tuple[datetime | None, timezone | None, str | None, float | None]:
    """Parse an ISO-8601 / QuickTime / FFmpeg timestamp string.

    Returns `(local_naive_dt, explicit_tz, canonical_offset_str, utc_epoch)`.
    Rejects unset camera clock epochs (`1904-01-01`, `1970-01-01`, `< 1990`).
    """
    if not isinstance(raw_val, str) or not raw_val.strip():
        return None, None, None, None
    text = raw_val.strip()

    norm = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", text)
    if norm.endswith(("Z", "z")):
        norm_iso = norm[:-1] + "+00:00"
        had_z = True
    else:
        norm_iso = norm
        had_z = False

    norm_iso_t = norm_iso.replace(" ", "T", 1) if "T" not in norm_iso[:11] else norm_iso
    if re.match(r"^\d{4}:\d{2}:\d{2}[T ]", norm_iso_t):
        norm_iso_t = norm_iso_t[:4] + "-" + norm_iso_t[5:7] + "-" + norm_iso_t[8:]

    try:
        dt = datetime.fromisoformat(norm_iso_t)
    except ValueError:
        return None, None, None, None

    if not (MIN_VALID_YEAR <= dt.year <= MAX_VALID_YEAR):
        return None, None, None, None

    if dt.tzinfo is None:
        utc_dt = dt.replace(tzinfo=UTC)
        return dt.replace(microsecond=0), None, None, utc_dt.timestamp()

    offset_td = dt.utcoffset() or timedelta(0)
    total_min = round(offset_td.total_seconds() / 60)
    sign_char = "+" if total_min >= 0 else "-"
    abs_min = abs(total_min)
    canonical_offset = f"{sign_char}{abs_min // 60:02d}:{abs_min % 60:02d}"
    utc_epoch = dt.astimezone(UTC).timestamp()

    if utc_epoch <= 0.0:
        return None, None, None, None

    if had_z:
        return dt.replace(tzinfo=None, microsecond=0), None, "Z", utc_epoch

    fixed_tz = timezone(offset_td)
    return dt.replace(tzinfo=None, microsecond=0), fixed_tz, canonical_offset, utc_epoch


def _parse_iso6709_location(raw_val: Any) -> tuple[float | None, float | None]:
    if not isinstance(raw_val, str) or not raw_val.strip():
        return None, None
    m = _ISO6709_RE.match(raw_val.strip())
    if not m:
        return None, None
    return _normalize_gps_pair(m.group(1), m.group(2))


def _ci_tag(tags: Mapping[str, Any], *keys: str) -> Any:
    lower_map = {str(k).lower(): v for k, v in tags.items()}
    for key in keys:
        val = lower_map.get(key.lower())
        if val is not None and str(val).strip():
            return val
    return None


def parse_ffprobe_json(payload: Mapping[str, Any]) -> VideoProbeMetadata:
    """Extract `duration_sec`, `is_vfr`, `is_hdr`, QuickTime/MP4 timestamps, and GPS from `ffprobe`."""
    fmt = payload.get("format")
    fmt_dict = fmt if isinstance(fmt, Mapping) else {}
    fmt_tags_raw = fmt_dict.get("tags")
    fmt_tags: Mapping[str, Any] = fmt_tags_raw if isinstance(fmt_tags_raw, Mapping) else {}

    streams_raw = payload.get("streams")
    streams = streams_raw if isinstance(streams_raw, Sequence) else ()

    video_stream: Mapping[str, Any] | None = None
    for s in streams:
        if not isinstance(s, Mapping) or s.get("codec_type") != "video":
            continue
        disp = s.get("disposition")
        if isinstance(disp, Mapping) and disp.get("attached_pic") == 1:
            continue
        video_stream = s
        break

    stream_tags: Mapping[str, Any] = {}
    if video_stream is not None and isinstance(video_stream.get("tags"), Mapping):
        stream_tags = video_stream["tags"]

    duration_sec = _parse_duration_tag(fmt_dict.get("duration"))
    if duration_sec is None and video_stream is not None:
        duration_sec = _parse_duration_tag(video_stream.get("duration"))
    if duration_sec is None:
        duration_sec = _parse_duration_tag(
            _ci_tag(stream_tags, "duration") or _ci_tag(fmt_tags, "duration")
        )

    is_vfr = False
    if video_stream is not None:
        r_fps = _parse_frame_rate(video_stream.get("r_frame_rate"))
        avg_fps = _parse_frame_rate(video_stream.get("avg_frame_rate"))
        if r_fps is not None and avg_fps is not None:
            rel_diff = abs(r_fps - avg_fps) / max(r_fps, avg_fps)
            if r_fps > 240.0 or rel_diff > 0.01:
                is_vfr = True

    is_hdr = False
    if video_stream is not None:
        transfer = str(video_stream.get("color_transfer") or "").strip().lower()
        primaries = str(video_stream.get("color_primaries") or "").strip().lower()
        pix_fmt = str(video_stream.get("pix_fmt") or "").strip().lower()

        if transfer in _HDR_TRANSFERS:
            is_hdr = True
        elif transfer not in _SDR_TRANSFERS:
            side_data = video_stream.get("side_data_list")
            if isinstance(side_data, Sequence):
                for sd in side_data:
                    if not isinstance(sd, Mapping):
                        continue
                    sd_type = str(sd.get("side_data_type") or "").lower()
                    if any(
                        tok in sd_type
                        for tok in (
                            "dovi",
                            "dolby vision",
                            "mastering display",
                            "content light level",
                            "hdr dynamic",
                            "smpte2094",
                        )
                    ):
                        is_hdr = True
                        break
            if not is_hdr and primaries == "bt2020" and (
                "10" in pix_fmt or "12" in pix_fmt or "p010" in pix_fmt
            ):
                is_hdr = True

    qt_raw = _ci_tag(fmt_tags, "com.apple.quicktime.creationdate") or _ci_tag(
        stream_tags, "com.apple.quicktime.creationdate"
    )
    qt_local: datetime | None = None
    qt_tz: timezone | None = None
    qt_offset_str: str | None = None
    qt_utc_ts: float | None = None
    if qt_raw is not None:
        parsed_local, parsed_tz, parsed_off_str, parsed_utc = (
            _parse_iso_timestamp_with_optional_offset(qt_raw)
        )
        if parsed_tz is not None and parsed_off_str not in (None, "Z"):
            qt_local = parsed_local
            qt_tz = parsed_tz
            qt_offset_str = parsed_off_str
            qt_utc_ts = parsed_utc
        elif parsed_utc is not None:
            qt_utc_ts = parsed_utc

    create_raw = (
        _ci_tag(fmt_tags, "creation_time", "createdate", "date")
        or _ci_tag(stream_tags, "creation_time", "createdate")
    )
    container_utc_ts: float | None = None
    if create_raw is not None:
        _, _, _, container_utc_ts = _parse_iso_timestamp_with_optional_offset(create_raw)

    loc_raw = _ci_tag(
        fmt_tags,
        "com.apple.quicktime.location.iso6709",
        "location",
        "location-eng",
    ) or _ci_tag(
        stream_tags,
        "com.apple.quicktime.location.iso6709",
        "location",
    )
    lat, lon = _parse_iso6709_location(loc_raw)

    has_camera_tags = bool(
        qt_raw is not None
        or _ci_tag(
            fmt_tags,
            "com.apple.quicktime.make",
            "com.apple.quicktime.model",
            "com.android.version",
            "make",
            "model",
        )
        is not None
    )

    return VideoProbeMetadata(
        duration_sec=duration_sec,
        is_vfr=is_vfr,
        is_hdr=is_hdr,
        quicktime_creationdate_local=qt_local,
        quicktime_offset=qt_tz,
        quicktime_offset_str=qt_offset_str,
        quicktime_creationdate_utc_ts=qt_utc_ts,
        container_create_date_utc_ts=container_utc_ts,
        lat=lat,
        lon=lon,
        has_camera_tags=has_camera_tags,
    )


# ---------------------------------------------------------------------------
# Filename Fallback Date Parser & Timezone Resolution Precedence Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FilenameTimestamp:
    dt_naive: datetime
    is_utc: bool


def parse_filename_timestamp(filename: str) -> _FilenameTimestamp | None:
    """Parse fallback date/time from well-known camera or messaging filename conventions."""
    stem = Path(normalize_nfc(filename)).stem
    m_pxl = _PXL_UTC_FILENAME_RE.search(stem)
    if m_pxl:
        try:
            dt = datetime(
                int(m_pxl.group("y")),
                int(m_pxl.group("m")),
                int(m_pxl.group("d")),
                int(m_pxl.group("H")),
                int(m_pxl.group("M")),
                int(m_pxl.group("S")),
            )
            if MIN_VALID_YEAR <= dt.year <= MAX_VALID_YEAR:
                return _FilenameTimestamp(dt_naive=dt, is_utc=True)
        except ValueError:
            pass

    m_loc = _LOCAL_DATETIME_FILENAME_RE.search(stem)
    if m_loc:
        try:
            dt = datetime(
                int(m_loc.group("y")),
                int(m_loc.group("m")),
                int(m_loc.group("d")),
                int(m_loc.group("H")),
                int(m_loc.group("M")),
                int(m_loc.group("S")),
            )
            if MIN_VALID_YEAR <= dt.year <= MAX_VALID_YEAR:
                return _FilenameTimestamp(dt_naive=dt, is_utc=False)
        except ValueError:
            pass

    m_wa = _WA_DATE_FILENAME_RE.search(stem)
    if m_wa:
        try:
            dt = datetime(
                int(m_wa.group("y")),
                int(m_wa.group("m")),
                int(m_wa.group("d")),
                0,
                0,
                0,
            )
            if MIN_VALID_YEAR <= dt.year <= MAX_VALID_YEAR:
                return _FilenameTimestamp(dt_naive=dt, is_utc=False)
        except ValueError:
            pass

    return None


@dataclass(frozen=True)
class GpsAnchor:
    """Timestamped GPS observation used for `nearest_gps` (±12h) and GPS Trip inference."""

    utc_epoch: float
    lat: float
    lon: float
    timezone_name: str
    local_date: date


class NearestGpsIndex:
    """Sorted index of GPS-tagged assets supporting `O(log N)` ±12h timezone borrowing."""

    def __init__(
        self,
        anchors: Sequence[GpsAnchor],
        window_sec: float = NEAREST_GPS_WINDOW_SEC,
    ) -> None:
        sorted_anchors = sorted(anchors, key=lambda a: a.utc_epoch)
        self._anchors: tuple[GpsAnchor, ...] = tuple(sorted_anchors)
        self._epochs: tuple[float, ...] = tuple(a.utc_epoch for a in sorted_anchors)
        self._window_sec = window_sec

    def __len__(self) -> int:
        return len(self._anchors)

    def find_nearest_for_utc(self, utc_epoch: float) -> GpsAnchor | None:
        if not self._anchors:
            return None
        pos = bisect.bisect_left(self._epochs, utc_epoch)
        best: GpsAnchor | None = None
        best_diff = self._window_sec + 1.0
        for idx in (pos - 1, pos):
            if 0 <= idx < len(self._anchors):
                cand = self._anchors[idx]
                diff = abs(cand.utc_epoch - utc_epoch)
                if diff <= self._window_sec and diff < best_diff:
                    best = cand
                    best_diff = diff
        return best

    def find_nearest_for_local_wall_time(self, local_naive: datetime) -> GpsAnchor | None:
        """Find nearest GPS anchor within ±12h for an unshifted EXIF local wall-clock time."""
        if not self._anchors:
            return None
        approx_utc = local_naive.replace(tzinfo=UTC).timestamp()
        search_radius = self._window_sec + 15 * 3600.0
        lo = bisect.bisect_left(self._epochs, approx_utc - search_radius)
        hi = bisect.bisect_right(self._epochs, approx_utc + search_radius)

        best: GpsAnchor | None = None
        best_diff = self._window_sec + 1.0
        tz_epoch_cache: dict[str, float] = {}
        for idx in range(lo, hi):
            cand = self._anchors[idx]
            cand_tz = cand.timezone_name
            if cand_tz not in tz_epoch_cache:
                try:
                    tz_epoch_cache[cand_tz] = local_naive.replace(
                        tzinfo=ZoneInfo(cand_tz)
                    ).timestamp()
                except ZoneInfoNotFoundError:
                    continue
            diff = abs(cand.utc_epoch - tz_epoch_cache[cand_tz])
            if diff <= self._window_sec and diff < best_diff:
                best = cand
                best_diff = diff
        return best


def infer_gps_trips(
    anchors: Sequence[GpsAnchor],
    profile: ProfileConfig,
    *,
    max_gap_sec: float = 36 * 3600.0,
    max_uninterrupted_dslr_gap_sec: float = 14 * 86400.0,
    max_dslr_bridge_radius_km: float = 800.0,
) -> tuple[TripConfig, ...]:
    """Infer deterministic Trip spans (>= 1 night spent > `trip_radius_km` from active home).

    - Splits immediately whenever an at-home GPS anchor (`<= trip_radius_km`) intervenes.
    - Bridges `> 36h` DSLR-only gaps (up to `max_uninterrupted_dslr_gap_sec` within the same
      timezone or `<= max_dslr_bridge_radius_km`) when NO at-home GPS anchor intervenes.
    - Names trips via offline GeoNames reverse geocoding (`reverse_geocode_city_offline`).
    """
    if not anchors or not profile.home_locations:
        return ()

    clusters: list[list[GpsAnchor]] = []
    current_cluster: list[GpsAnchor] = []

    for anchor in sorted(anchors, key=lambda a: a.utc_epoch):
        home = find_active_home_for_date(profile, anchor.local_date)
        if home is None:
            continue
        dist_km = _haversine_km(anchor.lat, anchor.lon, home.lat, home.lon)
        is_away = dist_km > profile.trip_radius_km

        if not is_away:
            # Returning home immediately closes any active away-from-home trip cluster.
            if current_cluster:
                clusters.append(current_cluster)
                current_cluster = []
            continue

        if not current_cluster:
            current_cluster = [anchor]
            continue

        prev = current_cluster[-1]
        gap_sec = anchor.utc_epoch - prev.utc_epoch
        same_trip_region = (
            anchor.timezone_name == prev.timezone_name
            or _haversine_km(anchor.lat, anchor.lon, prev.lat, prev.lon)
            <= max_dslr_bridge_radius_km
        )
        if gap_sec <= max_gap_sec or (
            gap_sec <= max_uninterrupted_dslr_gap_sec and same_trip_region
        ):
            current_cluster.append(anchor)
        else:
            clusters.append(current_cluster)
            current_cluster = [anchor]

    if current_cluster:
        clusters.append(current_cluster)

    inferred: list[TripConfig] = []
    for cluster in clusters:
        start_d = min(a.local_date for a in cluster)
        end_d = max(a.local_date for a in cluster)
        if (end_d - start_d).days < 1:
            continue
        tz_counts: dict[str, int] = {}
        for a in cluster:
            tz_counts[a.timezone_name] = tz_counts.get(a.timezone_name, 0) + 1
        dominant_tz = max(tz_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        avg_lat = sum(a.lat for a in cluster) / len(cluster)
        avg_lon = sum(a.lon for a in cluster) / len(cluster)
        city_name = reverse_geocode_city_offline(
            avg_lat,
            avg_lon,
            fallback_timezone=dominant_tz,
        )
        city_slug = _slugify(city_name)
        chapter_id = f"trip_{start_d.strftime('%Y%m%d')}_{city_slug}"
        inferred.append(
            TripConfig(
                label=city_name,
                start_date=start_d,
                end_date=end_d,
                timezone=dominant_tz,
                lat=avg_lat,
                lon=avg_lon,
                chapter_id=chapter_id,
            )
        )
    return tuple(inferred)


def _match_iana_for_fixed_offset(
    local_naive: datetime,
    fixed_tz: timezone,
    fixed_offset_str: str,
    *,
    gps_tz: str | None,
    nearest_index: NearestGpsIndex,
    trips: Sequence[TripConfig],
    profile: ProfileConfig,
) -> str:
    """Select an IANA timezone matching `fixed_tz` at `local_naive`, or `'UTC±HH:MM'`."""
    target_offset = fixed_tz.utcoffset(local_naive)
    utc_epoch = local_naive.replace(tzinfo=fixed_tz).timestamp()
    utc_dt = datetime.fromtimestamp(utc_epoch, tz=UTC)

    candidate_names: list[str] = []
    if gps_tz:
        candidate_names.append(gps_tz)
    near = nearest_index.find_nearest_for_utc(utc_epoch)
    if near:
        candidate_names.append(near.timezone_name)
    trip = find_trip_for_utc(trips, utc_epoch)
    if trip:
        candidate_names.append(trip.timezone)
    home = find_active_home_for_utc(profile, utc_epoch)
    if home:
        candidate_names.append(home.timezone)

    for tz_name in candidate_names:
        try:
            zi = ZoneInfo(tz_name)
        except ZoneInfoNotFoundError:
            continue
        if utc_dt.astimezone(zi).utcoffset() == target_offset:
            return tz_name

    if fixed_offset_str in ("+00:00", "-00:00", "Z"):
        return "UTC"
    return f"UTC{fixed_offset_str}"


def _nearest_home_for_date(profile: ProfileConfig, target_date: date) -> HomeLocation | None:
    """Return active `HomeLocation` or nearest chronological fallback when date falls in a gap."""
    active = find_active_home_for_date(profile, target_date)
    if active is not None or not profile.home_locations:
        return active
    best_home: HomeLocation | None = None
    best_gap_days: int | None = None
    for home in profile.home_locations:
        if target_date < home.start_date:
            gap = (home.start_date - target_date).days
        elif home.end_date is not None and target_date > home.end_date:
            gap = (target_date - home.end_date).days
        else:
            gap = 0
        if best_gap_days is None or gap <= best_gap_days:
            best_gap_days = gap
            best_home = home
    return best_home


def _resolve_utc_to_local_chain(
    utc_epoch: float,
    *,
    gps_tz: str | None,
    nearest_index: NearestGpsIndex,
    trips: Sequence[TripConfig],
    profile: ProfileConfig,
) -> tuple[datetime, str, str] | None:
    """Convert `utc_epoch` ONCE to `(local_naive_dt, timezone_name, tz_source)`.

    Precedence: `gps > nearest_gps > trip > home_fallback`.
    """
    chosen_tz: str | None = None
    chosen_source: str | None = None

    if gps_tz:
        chosen_tz = gps_tz
        chosen_source = "gps"
    else:
        near = nearest_index.find_nearest_for_utc(utc_epoch)
        if near is not None:
            chosen_tz = near.timezone_name
            chosen_source = "nearest_gps"
        else:
            trip = find_trip_for_utc(trips, utc_epoch)
            if trip is not None:
                chosen_tz = trip.timezone
                chosen_source = "trip"
            else:
                home = find_active_home_for_utc(profile, utc_epoch)
                if home is None and profile.home_locations:
                    utc_d = datetime.fromtimestamp(utc_epoch, tz=UTC).date()
                    home = _nearest_home_for_date(profile, utc_d)
                if home is not None:
                    chosen_tz = home.timezone
                    chosen_source = "home_fallback"

    if chosen_tz is None or chosen_source is None:
        return None

    local_dt = (
        datetime.fromtimestamp(utc_epoch, tz=UTC)
        .astimezone(ZoneInfo(chosen_tz))
        .replace(tzinfo=None, microsecond=0)
    )
    return local_dt, chosen_tz, chosen_source


def _resolve_local_wall_timezone_chain(
    local_naive: datetime,
    *,
    gps_tz: str | None,
    nearest_index: NearestGpsIndex,
    trips: Sequence[TripConfig],
    profile: ProfileConfig,
    is_exif_local: bool,
) -> tuple[str | None, str, float | None]:
    """Attach `(timezone_name, tz_source, utc_epoch)` to an unshifted local wall-clock time.

    NEVER alters `local_naive`.
    Precedence: `gps > nearest_gps > trip > exif_local (or home_fallback)`.
    """
    chosen_tz: str | None = None
    chosen_source: str

    if gps_tz:
        chosen_tz = gps_tz
        chosen_source = "gps"
    else:
        near = nearest_index.find_nearest_for_local_wall_time(local_naive)
        if near is not None:
            chosen_tz = near.timezone_name
            chosen_source = "nearest_gps"
        else:
            trip = find_trip_for_date(trips, local_naive.date())
            if trip is not None:
                chosen_tz = trip.timezone
                chosen_source = "trip"
            else:
                home = find_active_home_for_date(profile, local_naive.date())
                if is_exif_local:
                    chosen_tz = home.timezone if home is not None else None
                    chosen_source = "exif_local"
                else:
                    if home is None:
                        home = _nearest_home_for_date(profile, local_naive.date())
                    if home is not None:
                        chosen_tz = home.timezone
                        chosen_source = "home_fallback"
                    else:
                        chosen_tz = "UTC"
                        chosen_source = "home_fallback"

    utc_epoch: float | None = None
    if chosen_tz is not None:
        try:
            utc_epoch = local_naive.replace(tzinfo=ZoneInfo(chosen_tz)).timestamp()
        except ZoneInfoNotFoundError:
            utc_epoch = None
    return chosen_tz, chosen_source, utc_epoch


def resolve_photo_timestamp(
    *,
    exif_meta: PhotoExifMetadata,
    sidecar_meta: SidecarMetadata,
    filename: str,
    gps_tz: str | None,
    nearest_index: NearestGpsIndex,
    trips: Sequence[TripConfig],
    profile: ProfileConfig,
) -> ResolvedTimestamp:
    """Resolve photo timestamp & timezone per BUILD_BRIEF.md Section 4 strict photo rules."""
    fn_ts = parse_filename_timestamp(filename)
    taken_local: datetime | None = None
    tz_name: str | None = None
    tz_source = "undated"
    primary_utc: float | None = None

    if exif_meta.datetime_original is not None:
        taken_local = exif_meta.datetime_original.replace(microsecond=0)
        if exif_meta.offset_original is not None and exif_meta.offset_str is not None:
            tz_source = "exif_offset"
            primary_utc = taken_local.replace(tzinfo=exif_meta.offset_original).timestamp()
            tz_name = _match_iana_for_fixed_offset(
                taken_local,
                exif_meta.offset_original,
                exif_meta.offset_str,
                gps_tz=gps_tz,
                nearest_index=nearest_index,
                trips=trips,
                profile=profile,
            )
        else:
            tz_name, tz_source, primary_utc = _resolve_local_wall_timezone_chain(
                taken_local,
                gps_tz=gps_tz,
                nearest_index=nearest_index,
                trips=trips,
                profile=profile,
                is_exif_local=True,
            )
    elif sidecar_meta.photo_taken_ts is not None:
        primary_utc = float(sidecar_meta.photo_taken_ts)
        converted = _resolve_utc_to_local_chain(
            primary_utc,
            gps_tz=gps_tz,
            nearest_index=nearest_index,
            trips=trips,
            profile=profile,
        )
        if converted is not None:
            taken_local, tz_name, tz_source = converted
        else:
            taken_local = datetime.fromtimestamp(primary_utc, tz=UTC).replace(
                tzinfo=None, microsecond=0
            )
            tz_name = "UTC"
            tz_source = "home_fallback"
    elif fn_ts is not None:
        if fn_ts.is_utc:
            primary_utc = fn_ts.dt_naive.replace(tzinfo=UTC).timestamp()
            converted = _resolve_utc_to_local_chain(
                primary_utc,
                gps_tz=gps_tz,
                nearest_index=nearest_index,
                trips=trips,
                profile=profile,
            )
            if converted is not None:
                taken_local, tz_name, tz_source = converted
            else:
                taken_local = fn_ts.dt_naive.replace(microsecond=0)
                tz_name = "UTC"
                tz_source = "home_fallback"
        else:
            taken_local = fn_ts.dt_naive.replace(microsecond=0)
            tz_name, tz_source, primary_utc = _resolve_local_wall_timezone_chain(
                taken_local,
                gps_tz=gps_tz,
                nearest_index=nearest_index,
                trips=trips,
                profile=profile,
                is_exif_local=False,
            )

    if taken_local is None:
        return ResolvedTimestamp(
            taken_local_iso=None,
            timezone_name=None,
            tz_source="undated",
            time_conflict=0,
            year=None,
            utc_epoch=None,
        )

    candidate_utcs: list[float] = []
    if primary_utc is not None:
        candidate_utcs.append(primary_utc)
    else:
        fallback_home = _nearest_home_for_date(profile, taken_local.date())
        if fallback_home is not None:
            candidate_utcs.append(
                taken_local.replace(tzinfo=ZoneInfo(fallback_home.timezone)).timestamp()
            )
        else:
            candidate_utcs.append(taken_local.replace(tzinfo=UTC).timestamp())
    if sidecar_meta.photo_taken_ts is not None:
        candidate_utcs.append(float(sidecar_meta.photo_taken_ts))
    if fn_ts is not None:
        if fn_ts.is_utc:
            candidate_utcs.append(fn_ts.dt_naive.replace(tzinfo=UTC).timestamp())
        elif exif_meta.offset_original is not None:
            candidate_utcs.append(
                fn_ts.dt_naive.replace(tzinfo=exif_meta.offset_original).timestamp()
            )
        elif tz_name and not tz_name.startswith(("UTC+", "UTC-")):
            try:
                candidate_utcs.append(fn_ts.dt_naive.replace(tzinfo=ZoneInfo(tz_name)).timestamp())
            except ZoneInfoNotFoundError:
                pass

    time_conflict = (
        1
        if len(candidate_utcs) >= 2
        and (max(candidate_utcs) - min(candidate_utcs)) > TIME_CONFLICT_THRESHOLD_SEC
        else 0
    )

    return ResolvedTimestamp(
        taken_local_iso=taken_local.strftime("%Y-%m-%dT%H:%M:%S"),
        timezone_name=tz_name,
        tz_source=tz_source,
        time_conflict=time_conflict,
        year=taken_local.year,
        utc_epoch=primary_utc,
    )


def resolve_video_timestamp(
    *,
    video_meta: VideoProbeMetadata,
    sidecar_meta: SidecarMetadata,
    filename: str,
    gps_tz: str | None,
    nearest_index: NearestGpsIndex,
    trips: Sequence[TripConfig],
    profile: ProfileConfig,
) -> ResolvedTimestamp:
    """Resolve video timestamp & timezone per BUILD_BRIEF.md Section 4 strict video rules."""
    fn_ts = parse_filename_timestamp(filename)
    taken_local: datetime | None = None
    tz_name: str | None = None
    tz_source = "undated"
    primary_utc: float | None = None

    if (
        video_meta.quicktime_creationdate_local is not None
        and video_meta.quicktime_offset is not None
        and video_meta.quicktime_offset_str is not None
    ):
        taken_local = video_meta.quicktime_creationdate_local.replace(microsecond=0)
        tz_source = "exif_offset"
        primary_utc = video_meta.quicktime_creationdate_utc_ts
        tz_name = _match_iana_for_fixed_offset(
            taken_local,
            video_meta.quicktime_offset,
            video_meta.quicktime_offset_str,
            gps_tz=gps_tz,
            nearest_index=nearest_index,
            trips=trips,
            profile=profile,
        )
    else:
        utc_candidates_ordered: list[float] = []
        if video_meta.quicktime_creationdate_utc_ts is not None:
            utc_candidates_ordered.append(video_meta.quicktime_creationdate_utc_ts)
        if sidecar_meta.photo_taken_ts is not None:
            utc_candidates_ordered.append(float(sidecar_meta.photo_taken_ts))
        if video_meta.container_create_date_utc_ts is not None:
            utc_candidates_ordered.append(video_meta.container_create_date_utc_ts)

        if utc_candidates_ordered:
            primary_utc = utc_candidates_ordered[0]
            converted = _resolve_utc_to_local_chain(
                primary_utc,
                gps_tz=gps_tz,
                nearest_index=nearest_index,
                trips=trips,
                profile=profile,
            )
            if converted is not None:
                taken_local, tz_name, tz_source = converted
            else:
                taken_local = datetime.fromtimestamp(primary_utc, tz=UTC).replace(
                    tzinfo=None, microsecond=0
                )
                tz_name = "UTC"
                tz_source = "home_fallback"
        elif fn_ts is not None:
            if fn_ts.is_utc:
                primary_utc = fn_ts.dt_naive.replace(tzinfo=UTC).timestamp()
                converted = _resolve_utc_to_local_chain(
                    primary_utc,
                    gps_tz=gps_tz,
                    nearest_index=nearest_index,
                    trips=trips,
                    profile=profile,
                )
                if converted is not None:
                    taken_local, tz_name, tz_source = converted
                else:
                    taken_local = fn_ts.dt_naive.replace(microsecond=0)
                    tz_name = "UTC"
                    tz_source = "home_fallback"
            else:
                taken_local = fn_ts.dt_naive.replace(microsecond=0)
                tz_name, tz_source, primary_utc = _resolve_local_wall_timezone_chain(
                    taken_local,
                    gps_tz=gps_tz,
                    nearest_index=nearest_index,
                    trips=trips,
                    profile=profile,
                    is_exif_local=False,
                )

    if taken_local is None:
        return ResolvedTimestamp(
            taken_local_iso=None,
            timezone_name=None,
            tz_source="undated",
            time_conflict=0,
            year=None,
            utc_epoch=None,
        )

    # Check > 24h conflict across all valid metadata AND filename timestamps on this video
    metadata_utcs: list[float] = []
    if primary_utc is not None:
        metadata_utcs.append(primary_utc)
    if video_meta.quicktime_creationdate_utc_ts is not None:
        metadata_utcs.append(video_meta.quicktime_creationdate_utc_ts)
    if sidecar_meta.photo_taken_ts is not None:
        metadata_utcs.append(float(sidecar_meta.photo_taken_ts))
    if video_meta.container_create_date_utc_ts is not None:
        metadata_utcs.append(video_meta.container_create_date_utc_ts)
    if fn_ts is not None:
        if fn_ts.is_utc:
            metadata_utcs.append(fn_ts.dt_naive.replace(tzinfo=UTC).timestamp())
        elif video_meta.quicktime_offset is not None:
            metadata_utcs.append(
                fn_ts.dt_naive.replace(tzinfo=video_meta.quicktime_offset).timestamp()
            )
        elif tz_name and not tz_name.startswith(("UTC+", "UTC-")):
            try:
                metadata_utcs.append(
                    fn_ts.dt_naive.replace(tzinfo=ZoneInfo(tz_name)).timestamp()
                )
            except ZoneInfoNotFoundError:
                pass

    time_conflict = (
        1
        if len(metadata_utcs) >= 2
        and (max(metadata_utcs) - min(metadata_utcs)) > TIME_CONFLICT_THRESHOLD_SEC
        else 0
    )

    return ResolvedTimestamp(
        taken_local_iso=taken_local.strftime("%Y-%m-%dT%H:%M:%S"),
        timezone_name=tz_name,
        tz_source=tz_source,
        time_conflict=time_conflict,
        year=taken_local.year,
        utc_epoch=primary_utc,
    )


# ---------------------------------------------------------------------------
# Chapter Assignment, Source Classification, Burst Deduplication, Proxies & VAD
# ---------------------------------------------------------------------------


def assign_raw_chapter_id(
    resolved: ResolvedTimestamp,
    *,
    lat: float | None,
    lon: float | None,
    trips: Sequence[TripConfig],
    profile: ProfileConfig,
) -> str:
    """Assign deterministic Trip (`trip_YYYYMMDD_*`) or Calendar Month (`month_YYYY_MM`) ID."""
    if resolved.tz_source == "undated" or not resolved.taken_local_iso:
        return "undated_review"

    local_dt = datetime.fromisoformat(resolved.taken_local_iso)
    local_d = local_dt.date()

    if lat is not None and lon is not None:
        home = find_active_home_for_date(profile, local_d)
        if home is not None and _haversine_km(lat, lon, home.lat, home.lon) <= profile.trip_radius_km:
            return f"month_{local_d.year:04d}_{local_d.month:02d}"

    trip = (
        find_trip_for_utc(trips, resolved.utc_epoch)
        if resolved.utc_epoch is not None
        else find_trip_for_date(trips, local_d)
    )
    if trip is None:
        trip = find_trip_for_date(trips, local_d)
    if trip is not None:
        return trip.chapter_id or f"trip_{trip.start_date.strftime('%Y%m%d')}_{_slugify(trip.label)}"

    return f"month_{local_d.year:04d}_{local_d.month:02d}"


def classify_source_type(
    filename: str,
    *,
    media_type: str,
    photo_exif: PhotoExifMetadata | None = None,
    video_probe: VideoProbeMetadata | None = None,
) -> str:
    """Classify asset into `'camera'`, `'messaging'`, or `'screenshot'` (never dropping any)."""
    stem = Path(normalize_nfc(filename)).stem
    if _SCREENSHOT_NAME_RE.match(stem):
        return "screenshot"
    if photo_exif is not None and photo_exif.is_screenshot_exif:
        return "screenshot"
    if _WHATSAPP_MEDIA_RE.match(stem):
        return "messaging"

    if media_type in ("photo", "motion_photo"):
        if photo_exif is not None and photo_exif.has_camera_exif:
            return "camera"
        if media_type == "motion_photo":
            return "camera"
        return "messaging"

    if video_probe is not None and (
        video_probe.has_camera_tags or video_probe.container_create_date_utc_ts is not None
    ):
        return "camera"
    return "messaging"


@dataclass
class _StagedUniqueAsset:
    file_sha256: str
    primary_path: Path
    media_type: str  # 'photo' | 'video' | 'motion_photo'
    companion_abs_path: Path | None = None
    companion_rel_path: str | None = None
    paths: list[tuple[str, str | None]] = field(default_factory=list)
    sidecar: SidecarMetadata = field(default_factory=SidecarMetadata)
    photo_exif: PhotoExifMetadata | None = None
    video_probe: VideoProbeMetadata | None = None
    lat: float | None = None
    lon: float | None = None
    gps_tz: str | None = None
    favorited: bool = False
    people: set[str] = field(default_factory=set)
    resolved_time: ResolvedTimestamp | None = None
    chapter_raw_id: str = "undated_review"
    burst_group_id: str | None = None
    is_burst_primary: int = 1
    proxy_path: str | None = None
    vad_speech_json: str | None = None


def _assign_burst_groups(assets: Sequence[_StagedUniqueAsset]) -> None:
    """Group photo bursts within 10s and `pHash` Hamming distance <= 6, electing sharpest frame."""
    candidates: list[tuple[float, _StagedUniqueAsset]] = []
    for asset in assets:
        if asset.media_type not in ("photo", "motion_photo"):
            asset.is_burst_primary = 1
            asset.burst_group_id = None
            continue
        if (
            asset.photo_exif is None
            or asset.photo_exif.phash is None
            or asset.resolved_time is None
            or asset.resolved_time.taken_local_iso is None
        ):
            asset.is_burst_primary = 1
            asset.burst_group_id = None
            continue

        sort_ts = (
            asset.resolved_time.utc_epoch
            if asset.resolved_time.utc_epoch is not None
            else datetime.fromisoformat(asset.resolved_time.taken_local_iso)
            .replace(tzinfo=UTC)
            .timestamp()
        )
        candidates.append((sort_ts, asset))

    candidates.sort(key=lambda pair: (pair[0], pair[1].file_sha256))

    visited: set[str] = set()
    for i, (ts_i, asset_i) in enumerate(candidates):
        if asset_i.file_sha256 in visited:
            continue
        group: list[_StagedUniqueAsset] = [asset_i]
        visited.add(asset_i.file_sha256)
        assert asset_i.photo_exif is not None and asset_i.photo_exif.phash is not None

        j = i + 1
        while j < len(candidates):
            ts_j, asset_j = candidates[j]
            if ts_j - ts_i > BURST_WINDOW_SEC:
                break
            if asset_j.file_sha256 not in visited:
                assert asset_j.photo_exif is not None and asset_j.photo_exif.phash is not None
                if any(
                    phash_hamming_distance(
                        member.photo_exif.phash,  # type: ignore[union-attr, arg-type]
                        asset_j.photo_exif.phash,
                    )
                    <= BURST_MAX_HAMMING_DIST
                    for member in group
                ):
                    group.append(asset_j)
                    visited.add(asset_j.file_sha256)
            j += 1

        if len(group) == 1:
            asset_i.burst_group_id = None
            asset_i.is_burst_primary = 1
        else:
            group_hashes = sorted(m.file_sha256 for m in group)
            burst_id = f"burst_{group_hashes[0][:12]}"
            primary = max(
                group,
                key=lambda m: (
                    m.photo_exif.sharpness_score
                    if (m.photo_exif and m.photo_exif.sharpness_score is not None)
                    else -1.0,
                    1 if m.favorited else 0,
                    m.file_sha256,
                ),
            )
            for member in group:
                member.burst_group_id = burst_id
                member.is_burst_primary = 1 if member.file_sha256 == primary.file_sha256 else 0


def generate_photo_proxy(source_path: Path, dest_path: Path, max_edge: int = 512) -> None:
    """Write an EXIF-oriented 512px max-edge JPEG proxy (decoding HEIC via `pillow-heif`)."""
    to_extended_os_path(dest_path.parent).mkdir(parents=True, exist_ok=True)
    with to_extended_os_path(source_path).open("rb") as src_fh, Image.open(src_fh) as img:
        oriented = ImageOps.exif_transpose(img).convert("RGB")
        oriented.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        with to_extended_os_path(dest_path).open("wb") as dst_fh:
            oriented.save(dst_fh, format="JPEG", quality=85)


def generate_video_proxy(
    source_path: Path,
    dest_path: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    timeout_sec: float = 300.0,
) -> None:
    """Transcode a video into a 480p 30 fps CFR H.264 + AAC `.mp4` proxy per BUILD_BRIEF.md."""
    to_extended_os_path(dest_path.parent).mkdir(parents=True, exist_ok=True)
    src_io = to_extended_os_path(source_path)
    dst_io = to_extended_os_path(dest_path)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-v",
        "error",
        "-i",
        str(src_io),
        "-vf",
        "scale=-2:480",
        "-fps_mode",
        "cfr",
        "-r",
        "30",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ac",
        "2",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(dst_io),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg 480p proxy encode exited with code {proc.returncode} on {source_path}: "
            f"{(proc.stderr or '').strip()}"
        )


class DefaultSileroVadDetector:
    """Lazy-loaded local Silero VAD speech detector (`[start_ms, end_ms]` spans at 16 kHz).

    Logs a single clear warning and returns `None` (leaving `vad_speech_json` unset) when
    optional ML dependencies (`silero-vad`, `torch`) or `ffmpeg` are not installed.
    """

    SAMPLE_RATE_HZ = 16000

    def __init__(self, *, ffmpeg_bin: str = "ffmpeg") -> None:
        self._ffmpeg_bin = ffmpeg_bin
        self._bundle: tuple[Any, Any, Any] | None = None
        self._unavailable_reason: str | None = None

    def _ensure_loaded(self) -> tuple[Any, Any, Any] | None:
        if self._unavailable_reason is not None:
            return None
        if self._bundle is not None:
            return self._bundle
        try:
            import torch  # type: ignore[import-not-found]
            from silero_vad import (  # type: ignore[import-not-found]
                get_speech_timestamps,
                load_silero_vad,
            )

            model = load_silero_vad()
            self._bundle = (torch, model, get_speech_timestamps)
            return self._bundle
        except Exception as exc:
            self._unavailable_reason = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "Silero VAD unavailable (%s); install optional `.[safety]` extras to persist "
                "local VAD speech intervals.",
                self._unavailable_reason,
            )
            return None

    def _decode_16k_mono_float32(self, media_path: Path) -> np.ndarray | None:
        with tempfile.TemporaryDirectory(prefix="vad_pcm_") as tmp_s:
            wav_path = Path(tmp_s) / "audio_16k.wav"
            cmd = [
                self._ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(to_extended_os_path(media_path)),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(self.SAMPLE_RATE_HZ),
                "-f",
                "wav",
                str(wav_path),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=120.0,
                    check=False,
                )
            except FileNotFoundError as exc:
                self._unavailable_reason = f"ffmpeg binary not found ({exc})"
                logger.warning(
                    "Silero VAD audio extraction skipped (%s); ensure `ffmpeg` is on PATH.",
                    self._unavailable_reason,
                )
                return None

            if proc.returncode != 0 or not wav_path.is_file():
                # Video container has no audio stream (silent clip) -> valid 0 speech intervals
                stderr_l = (proc.stderr or "").lower()
                if "does not contain any stream" in stderr_l or "output file is empty" in stderr_l:
                    return np.zeros(0, dtype=np.float32)
                raise RuntimeError(
                    f"ffmpeg WAV extraction failed on {media_path}: {(proc.stderr or '').strip()}"
                )

            with wave.open(str(wav_path), "rb") as wf:
                n_frames = wf.getnframes()
                if n_frames <= 0:
                    return np.zeros(0, dtype=np.float32)
                pcm_bytes = wf.readframes(n_frames)
            samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            return samples

    def __call__(self, media_path: Path) -> list[tuple[int, int]] | None:
        bundle = self._ensure_loaded()
        if bundle is None:
            return None
        torch, model, get_speech_timestamps = bundle
        samples = self._decode_16k_mono_float32(media_path)
        if samples is None:
            return None
        if samples.size == 0:
            return []

        wav_tensor = torch.from_numpy(samples)
        timestamps = get_speech_timestamps(
            wav_tensor,
            model,
            sampling_rate=self.SAMPLE_RATE_HZ,
            return_seconds=True,
        )
        spans: list[tuple[int, int]] = []
        for seg in timestamps or ():
            start_ms = round(float(seg["start"]) * 1000.0)
            end_ms = round(float(seg["end"]) * 1000.0)
            if end_ms > start_ms >= 0:
                spans.append((start_ms, end_ms))
        return spans


# ---------------------------------------------------------------------------
# Main Stage 1 Takeout Ingest Orchestrator
# ---------------------------------------------------------------------------


def _merge_sidecar_meta(a: SidecarMetadata, b: SidecarMetadata) -> SidecarMetadata:
    return SidecarMetadata(
        title=a.title or b.title,
        photo_taken_ts=a.photo_taken_ts if a.photo_taken_ts is not None else b.photo_taken_ts,
        lat=a.lat if a.lat is not None else b.lat,
        lon=a.lon if a.lon is not None else b.lon,
        favorited=a.favorited or b.favorited,
        people=tuple(sorted(set(a.people) | set(b.people))),
    )


def _load_existing_db_gps_anchors(conn: sqlite3.Connection) -> list[GpsAnchor]:
    rows = conn.execute(
        """
        SELECT taken_local_iso, timezone_name, lat, lon
        FROM assets
        WHERE lat IS NOT NULL
          AND lon IS NOT NULL
          AND taken_local_iso IS NOT NULL
          AND timezone_name IS NOT NULL
          AND tz_source != 'undated'
        """
    ).fetchall()
    anchors: list[GpsAnchor] = []
    for row in rows:
        tz_name = str(row["timezone_name"])
        try:
            zi = ZoneInfo(tz_name)
            local_dt = datetime.fromisoformat(str(row["taken_local_iso"]))
            utc_ep = local_dt.replace(tzinfo=zi).timestamp()
            anchors.append(
                GpsAnchor(
                    utc_epoch=utc_ep,
                    lat=float(row["lat"]),
                    lon=float(row["lon"]),
                    timezone_name=tz_name,
                    local_date=local_dt.date(),
                )
            )
        except (ValueError, ZoneInfoNotFoundError):
            continue
    return anchors


def ingest_takeout(
    conn: sqlite3.Connection,
    *,
    takeout_root: str | Path,
    profile_path: str | Path | None = None,
    profile: ProfileConfig | None = None,
    ffprobe_runner: FfprobeRunner | None = None,
    gps_tz_resolver: GpsTimezoneResolver | None = None,
    proxies_dir: str | Path | None = None,
    video_proxy_generator: VideoProxyGenerator | None = None,
    ffmpeg_bin: str = "ffmpeg",
    vad_detector: VadDetector | Literal["auto"] | None = "auto",
    safety_scanner: Callable[[Any], Any] | None = None,
) -> IngestSummary:
    """Scan `takeout_root` read-only and deduplicate all assets into `archive.db`.

    - Strictly read-only on `takeout_root` (never modifies, renames, moves, or deletes originals).
    - Supports Windows `>260`-char paths via `\\\\?\\` I/O while keeping stored `rel_path` and
      `proxy_path` clean and POSIX-formatted.
    - Deduplicates `ffprobe` calls and database rows by `file_sha256`, surviving corrupt/timed-out
      videos and VAD errors non-fatally while keeping safety fail-closed (`cloud_blocked = 1`).
    """
    root_clean = Path(os.path.abspath(str(strip_extended_length_prefix(takeout_root))))
    root_io = to_extended_os_path(root_clean, force_extended=True)
    if not root_io.is_dir():
        raise FileNotFoundError(f"Takeout root directory does not exist: {root_clean}")

    init_db(conn)
    active_profile = profile if profile is not None else load_profile_config(profile_path)
    probe_fn: FfprobeRunner = ffprobe_runner if ffprobe_runner is not None else run_ffprobe_json
    tz_resolver: GpsTimezoneResolver = (
        gps_tz_resolver if gps_tz_resolver is not None else default_gps_timezone_resolver
    )
    proxies_root = (
        Path(os.path.abspath(str(strip_extended_length_prefix(proxies_dir))))
        if proxies_dir is not None
        else None
    )
    active_video_proxy_gen: VideoProxyGenerator = (
        video_proxy_generator
        if video_proxy_generator is not None
        else lambda src, dst: generate_video_proxy(src, dst, ffmpeg_bin=ffmpeg_bin)
    )
    active_vad_detector: VadDetector | None
    if vad_detector == "auto":
        active_vad_detector = DefaultSileroVadDetector(ffmpeg_bin=ffmpeg_bin)
    else:
        active_vad_detector = vad_detector

    # Cache SHA-256 per file path and VideoProbeMetadata per unique video `file_sha256`
    # so duplicate videos across year + album folders are hashed once and probed once.
    sha_by_path: dict[Path, str] = {}
    video_probe_by_sha: dict[str, VideoProbeMetadata] = {}

    def _get_sha(p: Path) -> str:
        cached = sha_by_path.get(p)
        if cached is None:
            cached = compute_file_sha256(p)
            sha_by_path[p] = cached
        return cached

    def _probe_video_once(vpath: Path) -> VideoProbeMetadata:
        v_sha = _get_sha(vpath)
        cached_probe = video_probe_by_sha.get(v_sha)
        if cached_probe is not None:
            return cached_probe
        try:
            raw_payload = probe_fn(vpath)
            parsed = parse_ffprobe_json(raw_payload)
        except (FfprobeError, subprocess.TimeoutExpired, OSError, ValueError, TypeError) as exc:
            logger.warning(
                "Video container probe failed for %s (%s); recording asset fail-closed with "
                "empty container metadata.",
                strip_extended_length_prefix(vpath),
                exc,
            )
            parsed = VideoProbeMetadata()
        video_probe_by_sha[v_sha] = parsed
        return parsed

    @dataclass
    class _DiscoveredMediaItem:
        abs_path: Path
        file_sha256: str
        rel_path: str
        album: str | None
        media_type: str  # 'photo' | 'video' | 'motion_photo'
        companion_abs_path: Path | None
        companion_rel_path: str | None
        sidecar_meta: SidecarMetadata
        preprobed_video: VideoProbeMetadata | None = None

    discovered_items: list[_DiscoveredMediaItem] = []
    matched_sidecar_count = 0
    scanned_media_files = 0

    photo_ext_priority = {
        ".heic": 0,
        ".heif": 1,
        ".jpg": 2,
        ".jpeg": 3,
        ".png": 4,
        ".webp": 5,
        ".gif": 6,
    }

    # 1. Walk directory tree deterministically (read-only, long-path safe).
    for dirpath_str, dirnames, filenames in os.walk(str(root_io)):
        dirnames.sort()
        filenames.sort()
        dirpath = Path(dirpath_str)

        dir_photos: list[Path] = []
        dir_videos: list[Path] = []
        dir_sidecars: list[Path] = []

        for fname in filenames:
            fpath = to_extended_os_path(dirpath / fname)
            kind = classify_file_kind(fpath)
            if kind == "photo":
                dir_photos.append(fpath)
            elif kind == "video":
                dir_videos.append(fpath)
            elif kind == "sidecar":
                dir_sidecars.append(fpath)

        dir_media = dir_photos + dir_videos
        if not dir_media:
            continue

        scanned_media_files += len(dir_media)
        sidecar_map = match_sidecars_in_directory(dir_media, dir_sidecars)
        parsed_sidecar_cache: dict[Path, SidecarMetadata] = {
            sp: parse_sidecar_json(sp) for sp in set(sidecar_map.values())
        }

        def _meta_for(mpath: Path) -> SidecarMetadata:
            sp = sidecar_map.get(mpath)
            return parsed_sidecar_cache[sp] if sp is not None else SidecarMetadata()

        photos_by_key: dict[tuple[str, str], list[Path]] = {}
        parsed_names: dict[Path, _ParsedMediaName] = {}
        for ppath in dir_photos:
            pn = _parse_media_filename(ppath.name)
            parsed_names[ppath] = pn
            photos_by_key.setdefault(pn.pairing_key, []).append(ppath)

        for key_list in photos_by_key.values():
            key_list.sort(
                key=lambda p: (
                    photo_ext_priority.get(Path(normalize_nfc(p.name)).suffix.lower(), 99),
                    normalize_nfc(p.name).lower(),
                )
            )

        paired_video_to_photo: dict[Path, Path] = {}
        paired_photo_to_video: dict[Path, Path] = {}
        probed_videos: dict[Path, VideoProbeMetadata] = {}

        for vpath in dir_videos:
            vn = _parse_media_filename(vpath.name)
            parsed_names[vpath] = vn
            v_probe = _probe_video_once(vpath)
            probed_videos[vpath] = v_probe

            candidate_photos = photos_by_key.get(vn.pairing_key)
            is_short_companion = _is_pixel_mp_extension(vn.ext) or (
                v_probe.duration_sec is not None
                and v_probe.duration_sec <= MAX_LIVE_PHOTO_DURATION_SEC
            )
            if candidate_photos and is_short_companion:
                v_sc_ts = _meta_for(vpath).photo_taken_ts
                chosen_photo: Path | None = None
                for cp in candidate_photos:
                    if cp in paired_photo_to_video:
                        continue
                    p_sc_ts = _meta_for(cp).photo_taken_ts
                    if (
                        v_sc_ts is not None
                        and p_sc_ts is not None
                        and abs(v_sc_ts - p_sc_ts) > 120
                    ):
                        continue
                    chosen_photo = cp
                    break
                if chosen_photo is not None:
                    paired_photo_to_video[chosen_photo] = vpath
                    paired_video_to_photo[vpath] = chosen_photo

        for ppath in dir_photos:
            rel_p = clean_rel_path(ppath, root_clean)
            album = infer_album_from_rel_path(rel_p)
            p_sidecar = _meta_for(ppath)
            if ppath in sidecar_map:
                matched_sidecar_count += 1

            comp_v = paired_photo_to_video.get(ppath)
            if comp_v is not None:
                if comp_v in sidecar_map:
                    matched_sidecar_count += 1
                comp_rel = clean_rel_path(comp_v, root_clean)
                merged_sc = _merge_sidecar_meta(p_sidecar, _meta_for(comp_v))
                discovered_items.append(
                    _DiscoveredMediaItem(
                        abs_path=ppath,
                        file_sha256=_get_sha(ppath),
                        rel_path=rel_p,
                        album=album,
                        media_type="motion_photo",
                        companion_abs_path=comp_v,
                        companion_rel_path=comp_rel,
                        sidecar_meta=merged_sc,
                        preprobed_video=probed_videos[comp_v],
                    )
                )
            else:
                pn = parsed_names[ppath]
                initial_type = "motion_photo" if pn.is_pixel_motion_name else "photo"
                discovered_items.append(
                    _DiscoveredMediaItem(
                        abs_path=ppath,
                        file_sha256=_get_sha(ppath),
                        rel_path=rel_p,
                        album=album,
                        media_type=initial_type,
                        companion_abs_path=None,
                        companion_rel_path=None,
                        sidecar_meta=p_sidecar,
                        preprobed_video=None,
                    )
                )

        for vpath in dir_videos:
            if vpath in paired_video_to_photo:
                continue
            rel_v = clean_rel_path(vpath, root_clean)
            album = infer_album_from_rel_path(rel_v)
            if vpath in sidecar_map:
                matched_sidecar_count += 1
            discovered_items.append(
                _DiscoveredMediaItem(
                    abs_path=vpath,
                    file_sha256=_get_sha(vpath),
                    rel_path=rel_v,
                    album=album,
                    media_type="video",
                    companion_abs_path=None,
                    companion_rel_path=None,
                    sidecar_meta=_meta_for(vpath),
                    preprobed_video=probed_videos[vpath],
                )
            )

    # 2. Deduplicate in-memory by `file_sha256` so each unique binary is decoded ONCE.
    staged_by_sha: dict[str, _StagedUniqueAsset] = {}
    ordered_unique: list[_StagedUniqueAsset] = []

    for item in discovered_items:
        sha = item.file_sha256
        existing = staged_by_sha.get(sha)
        if existing is None:
            photo_exif: PhotoExifMetadata | None = None
            video_probe: VideoProbeMetadata | None = item.preprobed_video
            media_type = item.media_type

            if media_type in ("photo", "motion_photo"):
                photo_exif = extract_photo_metadata(item.abs_path)
                if photo_exif.has_embedded_motion and media_type == "photo":
                    media_type = "motion_photo"

            lat: float | None = None
            lon: float | None = None
            if photo_exif is not None and photo_exif.lat is not None and photo_exif.lon is not None:
                lat, lon = photo_exif.lat, photo_exif.lon
            elif video_probe is not None and video_probe.lat is not None and video_probe.lon is not None:
                lat, lon = video_probe.lat, video_probe.lon
            elif item.sidecar_meta.lat is not None and item.sidecar_meta.lon is not None:
                lat, lon = item.sidecar_meta.lat, item.sidecar_meta.lon

            gps_tz = tz_resolver(lat, lon) if (lat is not None and lon is not None) else None

            staged = _StagedUniqueAsset(
                file_sha256=sha,
                primary_path=item.abs_path,
                media_type=media_type,
                companion_abs_path=item.companion_abs_path,
                companion_rel_path=item.companion_rel_path,
                paths=[(item.rel_path, item.album)],
                sidecar=item.sidecar_meta,
                photo_exif=photo_exif,
                video_probe=video_probe,
                lat=lat,
                lon=lon,
                gps_tz=gps_tz,
                favorited=item.sidecar_meta.favorited,
                people=set(item.sidecar_meta.people),
            )
            staged_by_sha[sha] = staged
            ordered_unique.append(staged)
        else:
            existing.paths.append((item.rel_path, item.album))
            existing.sidecar = _merge_sidecar_meta(existing.sidecar, item.sidecar_meta)
            existing.favorited = existing.favorited or item.sidecar_meta.favorited
            existing.people.update(item.sidecar_meta.people)
            if item.media_type == "motion_photo" and existing.media_type == "photo":
                existing.media_type = "motion_photo"
            if existing.companion_rel_path is None and item.companion_rel_path is not None:
                existing.companion_rel_path = item.companion_rel_path
                existing.companion_abs_path = item.companion_abs_path
            if existing.video_probe is None and item.preprobed_video is not None:
                existing.video_probe = item.preprobed_video
            if existing.lat is None and existing.lon is None:
                if item.sidecar_meta.lat is not None and item.sidecar_meta.lon is not None:
                    cand_lat, cand_lon = item.sidecar_meta.lat, item.sidecar_meta.lon
                elif (
                    item.preprobed_video is not None
                    and item.preprobed_video.lat is not None
                    and item.preprobed_video.lon is not None
                ):
                    cand_lat, cand_lon = item.preprobed_video.lat, item.preprobed_video.lon
                else:
                    cand_lat, cand_lon = None, None
                if cand_lat is not None and cand_lon is not None:
                    existing.lat, existing.lon = cand_lat, cand_lon
                    existing.gps_tz = tz_resolver(cand_lat, cand_lon)

    # 3. Build GPS Anchor index and combine explicit `profile.trips` with offline-geocoded GPS trips.
    gps_anchors: list[GpsAnchor] = _load_existing_db_gps_anchors(conn)
    empty_index = NearestGpsIndex(())

    for asset in ordered_unique:
        if asset.lat is None or asset.lon is None or not asset.gps_tz:
            continue
        if asset.media_type in ("photo", "motion_photo"):
            assert asset.photo_exif is not None
            prelim = resolve_photo_timestamp(
                exif_meta=asset.photo_exif,
                sidecar_meta=asset.sidecar,
                filename=asset.primary_path.name,
                gps_tz=asset.gps_tz,
                nearest_index=empty_index,
                trips=active_profile.trips,
                profile=active_profile,
            )
        else:
            assert asset.video_probe is not None
            prelim = resolve_video_timestamp(
                video_meta=asset.video_probe,
                sidecar_meta=asset.sidecar,
                filename=asset.primary_path.name,
                gps_tz=asset.gps_tz,
                nearest_index=empty_index,
                trips=active_profile.trips,
                profile=active_profile,
            )
        if prelim.utc_epoch is not None and prelim.taken_local_iso is not None:
            gps_anchors.append(
                GpsAnchor(
                    utc_epoch=prelim.utc_epoch,
                    lat=asset.lat,
                    lon=asset.lon,
                    timezone_name=asset.gps_tz,
                    local_date=datetime.fromisoformat(prelim.taken_local_iso).date(),
                )
            )

    nearest_index = NearestGpsIndex(gps_anchors, window_sec=NEAREST_GPS_WINDOW_SEC)
    inferred_trips = infer_gps_trips(gps_anchors, active_profile)
    combined_trips: tuple[TripConfig, ...] = tuple(active_profile.trips) + tuple(
        it
        for it in inferred_trips
        if not any(
            not (it.end_date < et.start_date or it.start_date > et.end_date)
            for et in active_profile.trips
        )
    )

    # 4. Resolve final timestamps, timezones, chapters, proxies (512px JPEG + 480p CFR MP4), and VAD.
    undated_count = 0
    conflict_count = 0
    for asset in ordered_unique:
        if asset.media_type in ("photo", "motion_photo"):
            assert asset.photo_exif is not None
            resolved = resolve_photo_timestamp(
                exif_meta=asset.photo_exif,
                sidecar_meta=asset.sidecar,
                filename=asset.primary_path.name,
                gps_tz=asset.gps_tz,
                nearest_index=nearest_index,
                trips=combined_trips,
                profile=active_profile,
            )
        else:
            assert asset.video_probe is not None
            resolved = resolve_video_timestamp(
                video_meta=asset.video_probe,
                sidecar_meta=asset.sidecar,
                filename=asset.primary_path.name,
                gps_tz=asset.gps_tz,
                nearest_index=nearest_index,
                trips=combined_trips,
                profile=active_profile,
            )

        asset.resolved_time = resolved
        if resolved.tz_source == "undated":
            undated_count += 1
        if resolved.time_conflict == 1:
            conflict_count += 1

        asset.chapter_raw_id = assign_raw_chapter_id(
            resolved,
            lat=asset.lat,
            lon=asset.lon,
            trips=combined_trips,
            profile=active_profile,
        )

        motion_proxy_file: Path | None = None
        if proxies_root is not None:
            year_dir = str(resolved.year) if resolved.year is not None else "undated"
            if asset.media_type in ("photo", "motion_photo"):
                proxy_jpg = proxies_root / year_dir / f"{asset.file_sha256}.jpg"
                try:
                    if not to_extended_os_path(proxy_jpg).exists():
                        generate_photo_proxy(asset.primary_path, proxy_jpg)
                    asset.proxy_path = strip_extended_length_prefix(proxy_jpg).as_posix()
                except Exception as exc:
                    logger.warning(
                        "Photo proxy generation failed for %s: %s",
                        strip_extended_length_prefix(asset.primary_path),
                        exc,
                    )
                    asset.proxy_path = None

                if asset.media_type == "motion_photo":
                    cand_motion_proxy = (
                        proxies_root / year_dir / f"{asset.file_sha256}_motion.mp4"
                    )
                    try:
                        if to_extended_os_path(cand_motion_proxy).exists():
                            motion_proxy_file = cand_motion_proxy
                        elif asset.companion_abs_path is not None:
                            active_video_proxy_gen(asset.companion_abs_path, cand_motion_proxy)
                            motion_proxy_file = cand_motion_proxy
                        elif (
                            asset.photo_exif is not None
                            and asset.photo_exif.has_embedded_motion
                        ):
                            with tempfile.TemporaryDirectory(prefix="embedded_mp_") as tmp_s:
                                extracted = Path(tmp_s) / "embedded.mp4"
                                if extract_embedded_motion_mp4(asset.primary_path, extracted):
                                    active_video_proxy_gen(extracted, cand_motion_proxy)
                                    motion_proxy_file = cand_motion_proxy
                    except Exception as exc:
                        logger.warning(
                            "Motion Photo 480p proxy generation failed for %s: %s",
                            strip_extended_length_prefix(asset.primary_path),
                            exc,
                        )
                        motion_proxy_file = None
            else:
                proxy_mp4 = proxies_root / year_dir / f"{asset.file_sha256}.mp4"
                try:
                    if not to_extended_os_path(proxy_mp4).exists():
                        active_video_proxy_gen(asset.primary_path, proxy_mp4)
                    asset.proxy_path = strip_extended_length_prefix(proxy_mp4).as_posix()
                except Exception as exc:
                    logger.warning(
                        "Video 480p proxy generation failed for %s: %s",
                        strip_extended_length_prefix(asset.primary_path),
                        exc,
                    )
                    asset.proxy_path = None

        if active_vad_detector is not None and asset.media_type in ("video", "motion_photo"):
            try:
                if asset.media_type == "video":
                    vad_target: Path | None = (
                        Path(asset.proxy_path)
                        if asset.proxy_path and to_extended_os_path(asset.proxy_path).is_file()
                        else asset.primary_path
                    )
                    spans = active_vad_detector(vad_target) if vad_target is not None else None
                elif motion_proxy_file is not None and to_extended_os_path(motion_proxy_file).is_file():
                    spans = active_vad_detector(motion_proxy_file)
                elif asset.companion_abs_path is not None:
                    spans = active_vad_detector(asset.companion_abs_path)
                elif asset.photo_exif is not None and asset.photo_exif.has_embedded_motion:
                    with tempfile.TemporaryDirectory(prefix="vad_embedded_") as tmp_s:
                        extracted = Path(tmp_s) / "embedded.mp4"
                        spans = (
                            active_vad_detector(extracted)
                            if extract_embedded_motion_mp4(asset.primary_path, extracted)
                            else None
                        )
                else:
                    spans = None

                if spans is not None:
                    asset.vad_speech_json = json.dumps(
                        [[int(s), int(e)] for s, e in spans],
                        separators=(",", ":"),
                    )
            except Exception as exc:
                logger.warning(
                    "VAD speech detection failed for %s: %s",
                    strip_extended_length_prefix(asset.primary_path),
                    exc,
                )
                asset.vad_speech_json = None

    # 5. Burst grouping & primary frame election across unique stills.
    _assign_burst_groups(ordered_unique)

    # 6. Persist every asset and Takeout `(rel_path, album)` in chunked SQLite transactions.
    total_paths = 0
    photo_count = 0
    video_count = 0
    motion_count = 0

    upsert_ops: list[tuple[_StagedUniqueAsset, str, float | None, int, int, str | None, float | None, str, str | None]] = []
    for asset in ordered_unique:
        assert asset.resolved_time is not None
        if asset.media_type == "photo":
            photo_count += 1
        elif asset.media_type == "video":
            video_count += 1
        else:
            motion_count += 1

        source_type = classify_source_type(
            asset.primary_path.name,
            media_type=asset.media_type,
            photo_exif=asset.photo_exif,
            video_probe=asset.video_probe,
        )
        duration_sec = (
            asset.video_probe.duration_sec if asset.video_probe is not None else None
        )
        is_vfr = 1 if (asset.video_probe is not None and asset.video_probe.is_vfr) else 0
        is_hdr = 1 if (asset.video_probe is not None and asset.video_probe.is_hdr) else 0
        phash = asset.photo_exif.phash if asset.photo_exif is not None else None
        sharpness = (
            asset.photo_exif.sharpness_score if asset.photo_exif is not None else None
        )

        for rel_p, album in asset.paths:
            total_paths += 1
            upsert_ops.append(
                (
                    asset,
                    source_type,
                    duration_sec,
                    is_vfr,
                    is_hdr,
                    phash,
                    sharpness,
                    rel_p,
                    album,
                )
            )

    for batch_start in range(0, len(upsert_ops), DB_UPSERT_BATCH_SIZE):
        batch = upsert_ops[batch_start : batch_start + DB_UPSERT_BATCH_SIZE]
        with _atomic(conn):
            for (
                asset,
                source_type,
                duration_sec,
                is_vfr,
                is_hdr,
                phash,
                sharpness,
                rel_p,
                album,
            ) in batch:
                assert asset.resolved_time is not None
                upsert_asset_with_path(
                    conn,
                    file_sha256=asset.file_sha256,
                    rel_path=rel_p,
                    album=album,
                    year=asset.resolved_time.year,
                    media_type=asset.media_type,
                    companion_video_path=asset.companion_rel_path,
                    duration_sec=duration_sec,
                    source_type=source_type,
                    taken_local_iso=asset.resolved_time.taken_local_iso,
                    timezone_name=asset.resolved_time.timezone_name,
                    tz_source=asset.resolved_time.tz_source,
                    time_conflict=asset.resolved_time.time_conflict,
                    lat=asset.lat,
                    lon=asset.lon,
                    favorited=asset.favorited,
                    people=sorted(asset.people),
                    phash=phash,
                    burst_group_id=asset.burst_group_id,
                    is_burst_primary=asset.is_burst_primary,
                    sharpness_score=sharpness,
                    chapter_raw_id=asset.chapter_raw_id,
                    proxy_path=asset.proxy_path,
                    vad_speech_json=asset.vad_speech_json,
                    is_vfr=is_vfr,
                    is_hdr=is_hdr,
                )

    if safety_scanner is not None:
        from src.stage1_safety import run_safety_gate

        run_safety_gate(
            conn,
            takeout_root=root_clean,
            scanner=safety_scanner,
            asset_hashes=[a.file_sha256 for a in ordered_unique],
        )

    return IngestSummary(
        scanned_files=scanned_media_files,
        unique_assets=len(ordered_unique),
        recorded_paths=total_paths,
        photos=photo_count,
        videos=video_count,
        motion_photos=motion_count,
        matched_sidecars=matched_sidecar_count,
        undated_assets=undated_count,
        time_conflicts=conflict_count,
    )


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 1: Read-only Google Takeout ingestion, timezone resolution & chaptering."
    )
    parser.add_argument(
        "--takeout-root",
        required=True,
        type=Path,
        help="Read-only Google Takeout root directory.",
    )
    parser.add_argument(
        "--db",
        required=True,
        type=Path,
        help="Path to SQLite archive.db file.",
    )
    parser.add_argument(
        "--profile",
        required=True,
        type=Path,
        help="Path to config/profile.yaml file.",
    )
    parser.add_argument(
        "--proxies-dir",
        default=None,
        type=Path,
        help="Optional output directory for 512px JPEG and 480p 30 fps CFR MP4 proxies.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)
    conn = connect_db(args.db)
    try:
        summary = ingest_takeout(
            conn,
            takeout_root=args.takeout_root,
            profile_path=args.profile,
            proxies_dir=args.proxies_dir,
        )
    finally:
        conn.close()
    print(json.dumps(summary.__dict__, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
