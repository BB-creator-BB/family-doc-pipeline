"""SQLite persistence layer, fail-closed safety gating, and composite AI cache.

Implements the canonical `archive.db` schema (`assets`, `asset_paths`, `ai_cache`)
and helper functions defined in BUILD_BRIEF.md (v2.3 Final), Sections 2–4.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import sqlite3
from collections.abc import Iterable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SAFETY_STATUSES: tuple[str, ...] = ("pending", "clear", "borderline", "blocked")
SCAN_RESULT_STATUSES: tuple[str, ...] = ("clear", "borderline", "blocked")
MEDIA_TYPES: tuple[str, ...] = ("photo", "video", "motion_photo")
SOURCE_TYPES: tuple[str, ...] = ("camera", "messaging", "screenshot")
TZ_SOURCES: tuple[str, ...] = (
    "exif_offset",
    "gps",
    "nearest_gps",
    "trip",
    "exif_local",
    "home_fallback",
    "undated",
)
# Strict descending precedence for atomic (taken_local_iso, timezone_name, tz_source) merges
# per BUILD_BRIEF.md Sections 3–4:
# exif_offset > gps > nearest_gps > trip > exif_local > home_fallback > undated
_TZ_SOURCE_RANK: dict[str, int] = {
    source: len(TZ_SOURCES) - idx for idx, source in enumerate(TZ_SOURCES)
}


class AssetNotFoundError(LookupError):
    """Raised when an operation references a `file_sha256` missing from `assets`."""


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS assets (
    file_sha256 TEXT PRIMARY KEY CHECK (length(file_sha256) > 0),
    year INTEGER,
    media_type TEXT CHECK (
        media_type IS NULL OR media_type IN ('photo', 'video', 'motion_photo')
    ),
    companion_video_path TEXT,
    duration_sec REAL CHECK (duration_sec IS NULL OR duration_sec >= 0.0),
    source_type TEXT CHECK (
        source_type IS NULL OR source_type IN ('camera', 'messaging', 'screenshot')
    ),
    taken_local_iso TEXT,
    timezone_name TEXT,
    tz_source TEXT CHECK (
        tz_source IS NULL OR tz_source IN (
            'exif_offset',
            'gps',
            'nearest_gps',
            'trip',
            'exif_local',
            'home_fallback',
            'undated'
        )
    ),
    time_conflict INTEGER NOT NULL DEFAULT 0 CHECK (time_conflict IN (0, 1)),
    lat REAL CHECK (lat IS NULL OR (lat >= -90.0 AND lat <= 90.0)),
    lon REAL CHECK (lon IS NULL OR (lon >= -180.0 AND lon <= 180.0)),
    favorited INTEGER NOT NULL DEFAULT 0 CHECK (favorited IN (0, 1)),
    people_json TEXT NOT NULL DEFAULT '[]',
    phash TEXT,
    burst_group_id TEXT,
    is_burst_primary INTEGER NOT NULL DEFAULT 0 CHECK (is_burst_primary IN (0, 1)),
    sharpness_score REAL,
    chapter_raw_id TEXT,
    cloud_blocked INTEGER NOT NULL DEFAULT 1 CHECK (cloud_blocked IN (0, 1)),
    safety_status TEXT NOT NULL DEFAULT 'pending' CHECK (
        safety_status IN ('pending', 'clear', 'borderline', 'blocked')
    ),
    safety_override_by_human INTEGER NOT NULL DEFAULT 0 CHECK (
        safety_override_by_human IN (0, 1)
    ),
    youtube_review INTEGER NOT NULL DEFAULT 0 CHECK (youtube_review IN (0, 1)),
    youtube_approved INTEGER NOT NULL DEFAULT 0 CHECK (youtube_approved IN (0, 1)),
    proxy_path TEXT,
    vad_speech_json TEXT,
    laughter_json TEXT,
    is_vfr INTEGER NOT NULL DEFAULT 0 CHECK (is_vfr IN (0, 1)),
    is_hdr INTEGER NOT NULL DEFAULT 0 CHECK (is_hdr IN (0, 1)),
    CHECK ((lat IS NULL) = (lon IS NULL)),
    CHECK (NOT (cloud_blocked = 1 AND safety_override_by_human = 1)),
    CHECK (NOT (safety_status IN ('pending', 'borderline', 'blocked') AND cloud_blocked = 0)),
    CHECK (NOT (cloud_blocked = 1 AND youtube_approved = 1))
);

CREATE TABLE IF NOT EXISTS asset_paths (
    file_sha256 TEXT NOT NULL REFERENCES assets(file_sha256) ON DELETE CASCADE,
    rel_path TEXT NOT NULL UNIQUE CHECK (length(rel_path) > 0),
    album TEXT
);

CREATE TABLE IF NOT EXISTS ai_cache (
    cache_key TEXT PRIMARY KEY CHECK (length(cache_key) > 0),
    stage_name TEXT NOT NULL CHECK (length(stage_name) > 0),
    model_version TEXT NOT NULL CHECK (length(model_version) > 0),
    input_hashes_json TEXT NOT NULL,
    response_json TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0 CHECK (input_tokens >= 0),
    output_tokens INTEGER NOT NULL DEFAULT 0 CHECK (output_tokens >= 0),
    cost_usd REAL NOT NULL DEFAULT 0.0 CHECK (cost_usd >= 0.0),
    created_at TEXT NOT NULL CHECK (length(created_at) > 0)
);

CREATE INDEX IF NOT EXISTS idx_asset_paths_sha256 ON asset_paths(file_sha256);
CREATE INDEX IF NOT EXISTS idx_assets_year ON assets(year);
CREATE INDEX IF NOT EXISTS idx_assets_chapter_raw_id ON assets(chapter_raw_id);
CREATE INDEX IF NOT EXISTS idx_assets_safety ON assets(safety_status, cloud_blocked);
CREATE INDEX IF NOT EXISTS idx_ai_cache_stage ON ai_cache(stage_name, model_version);
"""


@contextlib.contextmanager
def _atomic(conn: sqlite3.Connection) -> Iterator[None]:
    """Execute a block atomically using BEGIN IMMEDIATE (or SAVEPOINT if nested)."""
    if conn.in_transaction:
        conn.execute("SAVEPOINT _family_doc_db_op")
        try:
            yield
        except BaseException:
            conn.execute("ROLLBACK TO SAVEPOINT _family_doc_db_op")
            conn.execute("RELEASE SAVEPOINT _family_doc_db_op")
            raise
        else:
            conn.execute("RELEASE SAVEPOINT _family_doc_db_op")
    else:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            if conn.in_transaction:
                conn.rollback()
            raise
        else:
            if conn.in_transaction:
                conn.commit()


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _to_flag(value: bool | int, name: str) -> int:
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, int) and value in (0, 1):
        return value
    raise ValueError(f"{name} must be a bool or 0/1, got {value!r}")


def _to_optional_flag(value: bool | int | None, name: str) -> int | None:
    if value is None:
        return None
    return _to_flag(value, name)


def _validate_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _validate_optional_finite_float(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    return _validate_finite_float(value, name)


def _validate_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    return value


def _validate_optional_int(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    return _validate_int(value, name)


def _is_valid_dated_time_group(
    taken_local_iso: str | None,
    timezone_name: str | None,
    tz_source: str | None,
) -> bool:
    if not taken_local_iso or tz_source is None or tz_source == "undated":
        return False
    if tz_source == "exif_local":
        return True
    return bool(timezone_name)


def _merge_time_metadata(
    existing_iso: str | None,
    existing_tz: str | None,
    existing_source: str | None,
    new_iso: str | None,
    new_tz: str | None,
    new_source: str | None,
) -> tuple[str | None, str | None, str | None, bool]:
    """Merge `(taken_local_iso, timezone_name, tz_source)` atomically by `tz_source` precedence.

    Returns `(taken_local_iso, timezone_name, tz_source, upgraded)` where `upgraded` is True
    when the incoming group replaced an existing missing/`undated` or lower-precedence group.
    """
    if new_iso is None and new_tz is None and new_source is None:
        return existing_iso, existing_tz, existing_source, False

    existing_is_empty = (
        existing_iso is None and existing_tz is None and existing_source is None
    )
    if existing_is_empty:
        return new_iso, new_tz, new_source, True

    existing_is_undated = existing_source == "undated" or (
        existing_iso is None and existing_source is None
    )

    if new_source == "undated":
        return existing_iso, existing_tz, existing_source, False

    if new_source is None or not _is_valid_dated_time_group(new_iso, new_tz, new_source):
        if existing_is_undated and new_iso is not None and new_source is None:
            return new_iso, new_tz or existing_tz, existing_source, True
        return existing_iso, existing_tz, existing_source, False

    existing_rank = _TZ_SOURCE_RANK.get(existing_source, 0) if existing_source else 0
    new_rank = _TZ_SOURCE_RANK[new_source]

    if existing_is_undated or new_rank > existing_rank:
        return new_iso, new_tz, new_source, True
    return existing_iso, existing_tz, existing_source, False


def _normalize_people(
    people: Iterable[str] | None = None,
    people_json: str | None = None,
) -> set[str]:
    """Normalize `people` or `people_json` into a clean set of non-empty names."""
    if people is not None and people_json is not None:
        raise ValueError("Provide either `people` or `people_json`, not both")

    raw_items: Iterable[Any]
    if people_json is not None:
        if not isinstance(people_json, str):
            raise TypeError("people_json must be a JSON array string")
        parsed = json.loads(people_json)
        if not isinstance(parsed, list):
            raise ValueError("people_json must decode to a JSON list of strings")
        raw_items = parsed
    elif people is not None:
        if isinstance(people, (str, bytes)):
            raise TypeError("people must be an iterable of strings, not a bare string/bytes")
        raw_items = people
    else:
        return set()

    normalized: set[str] = set()
    for item in raw_items:
        if not isinstance(item, str):
            raise TypeError(f"people entries must be strings, got {item!r}")
        cleaned = item.strip()
        if cleaned:
            normalized.add(cleaned)
    return normalized


def connect_db(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection configured with WAL mode, foreign keys, and sqlite3.Row."""
    path_str = str(db_path)
    is_uri = path_str.startswith("file:")
    if path_str != ":memory:" and not is_uri:
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(path_str, uri=is_uri)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Initialize `assets`, `asset_paths`, and `ai_cache` tables and indexes idempotently."""
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.executescript(_SCHEMA_SQL)
    conn.commit()


def get_asset(conn: sqlite3.Connection, file_sha256: str) -> dict[str, Any] | None:
    """Return a single asset row as a dict, or None if not found."""
    if not isinstance(file_sha256, str) or not file_sha256:
        return None
    row = conn.execute(
        "SELECT * FROM assets WHERE file_sha256 = ?",
        (file_sha256,),
    ).fetchone()
    return dict(row) if row is not None else None


def get_asset_paths(conn: sqlite3.Connection, file_sha256: str) -> list[dict[str, Any]]:
    """Return all recorded Takeout paths for an asset ordered by `rel_path`."""
    if not isinstance(file_sha256, str) or not file_sha256:
        return []
    rows = conn.execute(
        "SELECT file_sha256, rel_path, album FROM asset_paths "
        "WHERE file_sha256 = ? ORDER BY rel_path",
        (file_sha256,),
    ).fetchall()
    return [dict(r) for r in rows]


def upsert_asset_with_path(
    conn: sqlite3.Connection,
    *,
    file_sha256: str,
    rel_path: str,
    album: str | None = None,
    year: int | None = None,
    media_type: str | None = None,
    companion_video_path: str | None = None,
    duration_sec: float | None = None,
    source_type: str | None = None,
    taken_local_iso: str | None = None,
    timezone_name: str | None = None,
    tz_source: str | None = None,
    time_conflict: bool | int | None = None,
    lat: float | None = None,
    lon: float | None = None,
    favorited: bool | int = 0,
    people: Iterable[str] | None = None,
    people_json: str | None = None,
    phash: str | None = None,
    burst_group_id: str | None = None,
    is_burst_primary: bool | int | None = None,
    sharpness_score: float | None = None,
    chapter_raw_id: str | None = None,
    proxy_path: str | None = None,
    vad_speech_json: str | None = None,
    laughter_json: str | None = None,
    is_vfr: bool | int | None = None,
    is_hdr: bool | int | None = None,
) -> None:
    """Insert or deduplicate an asset by `file_sha256` and record its `(rel_path, album)`.

    When re-ingesting an already-known `file_sha256`:
    - Merges `favorited`, `time_conflict`, `is_vfr`, `is_hdr`, and `is_burst_primary`
      monotonically via logical OR (never downgrades `1` to `0`).
    - Merges `people_json` as a deduplicated, sorted JSON list union.
    - Preserves existing non-null captured metadata (backfilling only `NULL` fields).
    - Updates `(taken_local_iso, timezone_name, tz_source)` atomically by strict
      `tz_source` precedence (`exif_offset > gps > nearest_gps > trip > exif_local
      > home_fallback > undated`), and backfills `(lat, lon)` only as a complete pair
      when existing GPS is `NULL`.
    - NEVER resets or loosens `cloud_blocked`, `safety_status`,
      `safety_override_by_human`, `youtube_review`, or `youtube_approved`.
    """
    _require_non_empty_str(file_sha256, "file_sha256")
    _require_non_empty_str(rel_path, "rel_path")

    year_val = _validate_optional_int(year, "year")
    dur_val = _validate_optional_finite_float(duration_sec, "duration_sec")
    lat_val = _validate_optional_finite_float(lat, "lat")
    lon_val = _validate_optional_finite_float(lon, "lon")
    if (lat_val is None) != (lon_val is None):
        raise ValueError("lat and lon must either both be provided or both be None")
    if tz_source is not None and tz_source not in _TZ_SOURCE_RANK:
        raise ValueError(f"tz_source must be one of {TZ_SOURCES}, got {tz_source!r}")
    sharp_val = _validate_optional_finite_float(sharpness_score, "sharpness_score")

    fav_val = _to_flag(favorited, "favorited")
    tc_val = _to_optional_flag(time_conflict, "time_conflict")
    burst_primary_val = _to_optional_flag(is_burst_primary, "is_burst_primary")
    vfr_val = _to_optional_flag(is_vfr, "is_vfr")
    hdr_val = _to_optional_flag(is_hdr, "is_hdr")
    new_people = _normalize_people(people=people, people_json=people_json)

    with _atomic(conn):
        existing_path = conn.execute(
            "SELECT file_sha256, album FROM asset_paths WHERE rel_path = ?",
            (rel_path,),
        ).fetchone()
        if existing_path is not None and existing_path["file_sha256"] != file_sha256:
            raise ValueError(
                f"rel_path {rel_path!r} is already bound to file_sha256 "
                f"{existing_path['file_sha256']!r}, cannot rebind to {file_sha256!r}"
            )

        existing = conn.execute(
            """
            SELECT taken_local_iso, timezone_name, tz_source, time_conflict,
                   lat, lon, favorited, people_json, is_burst_primary,
                   chapter_raw_id, is_vfr, is_hdr
            FROM assets
            WHERE file_sha256 = ?
            """,
            (file_sha256,),
        ).fetchone()

        if existing is None:
            merged_people_json = json.dumps(sorted(new_people), ensure_ascii=False)
            conn.execute(
                """
                INSERT INTO assets (
                    file_sha256,
                    year,
                    media_type,
                    companion_video_path,
                    duration_sec,
                    source_type,
                    taken_local_iso,
                    timezone_name,
                    tz_source,
                    time_conflict,
                    lat,
                    lon,
                    favorited,
                    people_json,
                    phash,
                    burst_group_id,
                    is_burst_primary,
                    sharpness_score,
                    chapter_raw_id,
                    proxy_path,
                    vad_speech_json,
                    laughter_json,
                    is_vfr,
                    is_hdr
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    file_sha256,
                    year_val,
                    media_type,
                    companion_video_path,
                    dur_val,
                    source_type,
                    taken_local_iso,
                    timezone_name,
                    tz_source,
                    0 if tc_val is None else tc_val,
                    lat_val,
                    lon_val,
                    fav_val,
                    merged_people_json,
                    phash,
                    burst_group_id,
                    0 if burst_primary_val is None else burst_primary_val,
                    sharp_val,
                    chapter_raw_id,
                    proxy_path,
                    vad_speech_json,
                    laughter_json,
                    0 if vfr_val is None else vfr_val,
                    0 if hdr_val is None else hdr_val,
                ),
            )
        else:
            existing_people = _normalize_people(people_json=existing["people_json"])
            merged_people_json = json.dumps(
                sorted(existing_people | new_people),
                ensure_ascii=False,
            )
            merged_favorited = 1 if (existing["favorited"] or fav_val) else 0
            merged_time_conflict = (
                existing["time_conflict"]
                if tc_val is None
                else (1 if (existing["time_conflict"] or tc_val) else 0)
            )
            merged_vfr = (
                existing["is_vfr"]
                if vfr_val is None
                else (1 if (existing["is_vfr"] or vfr_val) else 0)
            )
            merged_hdr = (
                existing["is_hdr"]
                if hdr_val is None
                else (1 if (existing["is_hdr"] or hdr_val) else 0)
            )
            merged_burst_primary = (
                existing["is_burst_primary"]
                if burst_primary_val is None
                else (1 if (existing["is_burst_primary"] or burst_primary_val) else 0)
            )
            merged_iso, merged_tz, merged_tz_source, time_upgraded = _merge_time_metadata(
                existing["taken_local_iso"],
                existing["timezone_name"],
                existing["tz_source"],
                taken_local_iso,
                timezone_name,
                tz_source,
            )
            if existing["lat"] is None and existing["lon"] is None:
                merged_lat, merged_lon = lat_val, lon_val
            else:
                merged_lat, merged_lon = existing["lat"], existing["lon"]

            if existing["chapter_raw_id"] is None or (
                existing["chapter_raw_id"] == "undated_review"
                and time_upgraded
                and chapter_raw_id is not None
                and chapter_raw_id != "undated_review"
            ):
                merged_chapter_raw_id = chapter_raw_id
            else:
                merged_chapter_raw_id = existing["chapter_raw_id"]

            # Intentionally omits cloud_blocked, safety_status,
            # safety_override_by_human, youtube_review, and youtube_approved so
            # duplicate path ingestion can NEVER reset or loosen safety state.
            conn.execute(
                """
                UPDATE assets SET
                    year = COALESCE(year, ?),
                    media_type = COALESCE(media_type, ?),
                    companion_video_path = COALESCE(companion_video_path, ?),
                    duration_sec = COALESCE(duration_sec, ?),
                    source_type = COALESCE(source_type, ?),
                    taken_local_iso = ?,
                    timezone_name = ?,
                    tz_source = ?,
                    time_conflict = ?,
                    lat = ?,
                    lon = ?,
                    favorited = ?,
                    people_json = ?,
                    phash = COALESCE(phash, ?),
                    burst_group_id = COALESCE(burst_group_id, ?),
                    is_burst_primary = ?,
                    sharpness_score = COALESCE(sharpness_score, ?),
                    chapter_raw_id = ?,
                    proxy_path = COALESCE(proxy_path, ?),
                    vad_speech_json = COALESCE(vad_speech_json, ?),
                    laughter_json = COALESCE(laughter_json, ?),
                    is_vfr = ?,
                    is_hdr = ?
                WHERE file_sha256 = ?
                """,
                (
                    year_val,
                    media_type,
                    companion_video_path,
                    dur_val,
                    source_type,
                    merged_iso,
                    merged_tz,
                    merged_tz_source,
                    merged_time_conflict,
                    merged_lat,
                    merged_lon,
                    merged_favorited,
                    merged_people_json,
                    phash,
                    burst_group_id,
                    merged_burst_primary,
                    sharp_val,
                    merged_chapter_raw_id,
                    proxy_path,
                    vad_speech_json,
                    laughter_json,
                    merged_vfr,
                    merged_hdr,
                    file_sha256,
                ),
            )

        conn.execute(
            """
            INSERT INTO asset_paths (file_sha256, rel_path, album)
            VALUES (?, ?, ?)
            ON CONFLICT(rel_path) DO UPDATE SET
                album = COALESCE(asset_paths.album, excluded.album)
            """,
            (file_sha256, rel_path, album),
        )


def record_safety_scan(
    conn: sqlite3.Connection,
    file_sha256: str,
    *,
    safety_status: str,
    youtube_review: bool | int = False,
) -> None:
    """Atomically record the two-stage local safety gate outcome (monotonic fail-closed).

    Transitions:
    - Never downgrades ``'blocked'`` to ``'clear'`` or ``'borderline'`` via re-scan.
    - Never downgrades ``'borderline'`` to ``'clear'`` via automated re-scan
      (only ``set_safety_override`` clears borderline items).
    - Preserves ``safety_override_by_human = 1`` (and ``safety_status = 'clear'``,
      ``cloud_blocked = 0``) when a re-scan returns ``'clear'`` or ``'borderline'``;
      escalates to ``'blocked'`` (``cloud_blocked = 1``, ``safety_override_by_human = 0``,
      ``youtube_approved = 0``) if a re-scan returns ``'blocked'``.
    - Keeps ``youtube_review`` monotonic (``existing OR new``). Resets
      ``youtube_approved = 0`` whenever ``cloud_blocked == 1`` or ``youtube_review``
      newly flips from ``0`` to ``1``; otherwise preserves existing ``youtube_approved``.
    """
    _require_non_empty_str(file_sha256, "file_sha256")
    if safety_status not in SCAN_RESULT_STATUSES:
        raise ValueError(
            f"safety_status for a completed scan must be one of {SCAN_RESULT_STATUSES}, "
            f"got {safety_status!r}"
        )
    yt_review_val = _to_flag(youtube_review, "youtube_review")

    with _atomic(conn):
        row = conn.execute(
            """
            SELECT safety_status, cloud_blocked, safety_override_by_human,
                   youtube_review, youtube_approved
            FROM assets
            WHERE file_sha256 = ?
            """,
            (file_sha256,),
        ).fetchone()
        if row is None:
            raise AssetNotFoundError(f"Asset not found for file_sha256={file_sha256!r}")

        existing_status: str = row["safety_status"]
        existing_override: int = row["safety_override_by_human"]
        existing_yt_review: int = row["youtube_review"]
        existing_yt_approved: int = row["youtube_approved"]

        if existing_status == "blocked":
            next_status = "blocked"
            next_cloud_blocked = 1
            next_override = 0
        elif existing_override == 1:
            if safety_status == "blocked":
                next_status = "blocked"
                next_cloud_blocked = 1
                next_override = 0
            else:
                next_status = "clear"
                next_cloud_blocked = 0
                next_override = 1
        elif existing_status == "borderline":
            if safety_status == "blocked":
                next_status = "blocked"
            else:
                next_status = "borderline"
            next_cloud_blocked = 1
            next_override = 0
        elif existing_status == "clear" and row["cloud_blocked"] == 1:
            next_status = safety_status
            next_cloud_blocked = 1
            next_override = 0
        else:
            next_status = safety_status
            next_cloud_blocked = 0 if safety_status == "clear" else 1
            next_override = 0

        next_yt_review = 1 if (existing_yt_review or yt_review_val) else 0
        yt_review_newly_enabled = existing_yt_review == 0 and next_yt_review == 1
        if next_cloud_blocked == 1 or yt_review_newly_enabled:
            next_yt_approved = 0
        else:
            next_yt_approved = existing_yt_approved

        conn.execute(
            """
            UPDATE assets
            SET safety_status = ?,
                cloud_blocked = ?,
                safety_override_by_human = ?,
                youtube_review = ?,
                youtube_approved = ?
            WHERE file_sha256 = ?
            """,
            (
                next_status,
                next_cloud_blocked,
                next_override,
                next_yt_review,
                next_yt_approved,
                file_sha256,
            ),
        )


def set_safety_override(
    conn: sqlite3.Connection,
    file_sha256: str,
    *,
    approved: bool | int = True,
    youtube_review: bool | int | None = None,
) -> None:
    """Atomically record a human safety review decision for an asset.

    - ``approved=True`` is permitted only for ``'borderline'`` items (or
      idempotently for an item already cleared by human override). It sets
      ``safety_override_by_human = 1``, ``cloud_blocked = 0``, and
      ``safety_status = 'clear'`` (and explicitly resets ``youtube_approved = 0``
      when transitioning from ``'borderline'``). Attempting to approve a missing,
      ``pending``, or high-confidence ``blocked`` row raises an error.
    - ``approved=False`` fails closed: sets ``safety_override_by_human = 0``,
      ``cloud_blocked = 1``, ``safety_status = 'blocked'``, and
      ``youtube_approved = 0``.
    """
    _require_non_empty_str(file_sha256, "file_sha256")
    approved_val = _to_flag(approved, "approved")
    yt_review_opt = _to_optional_flag(youtube_review, "youtube_review")

    with _atomic(conn):
        row = conn.execute(
            """
            SELECT safety_status, cloud_blocked, safety_override_by_human,
                   youtube_review, youtube_approved
            FROM assets
            WHERE file_sha256 = ?
            """,
            (file_sha256,),
        ).fetchone()
        if row is None:
            raise AssetNotFoundError(f"Asset not found for file_sha256={file_sha256!r}")

        if approved_val == 1:
            is_borderline = row["safety_status"] == "borderline"
            is_already_overridden = (
                row["safety_status"] == "clear" and row["safety_override_by_human"] == 1
            )
            if not (is_borderline or is_already_overridden):
                raise ValueError(
                    f"Cannot apply human safety override to asset with "
                    f"safety_status={row['safety_status']!r} "
                    f"(only 'borderline' items may be approved via override)"
                )

            next_yt_review = row["youtube_review"] if yt_review_opt is None else yt_review_opt
            if is_borderline or (next_yt_review == 1 and row["youtube_review"] == 0):
                next_yt_approved = 0
            else:
                next_yt_approved = row["youtube_approved"]
            conn.execute(
                """
                UPDATE assets
                SET safety_override_by_human = 1,
                    cloud_blocked = 0,
                    safety_status = 'clear',
                    youtube_review = ?,
                    youtube_approved = ?
                WHERE file_sha256 = ?
                """,
                (next_yt_review, next_yt_approved, file_sha256),
            )
        else:
            next_yt_review = row["youtube_review"] if yt_review_opt is None else yt_review_opt
            conn.execute(
                """
                UPDATE assets
                SET safety_override_by_human = 0,
                    cloud_blocked = 1,
                    safety_status = 'blocked',
                    youtube_review = ?,
                    youtube_approved = 0
                WHERE file_sha256 = ?
                """,
                (next_yt_review, file_sha256),
            )


def set_youtube_approved(
    conn: sqlite3.Connection,
    file_sha256: str,
    approved: bool | int = True,
) -> None:
    """Atomically set or revoke `youtube_approved` for an asset.

    Approving (`approved=True`) requires the asset to be cloud-cleared
    (`cloud_blocked == 0` and `safety_status == 'clear'`). Missing rows raise
    `AssetNotFoundError`.
    """
    _require_non_empty_str(file_sha256, "file_sha256")
    approved_val = _to_flag(approved, "approved")

    with _atomic(conn):
        row = conn.execute(
            "SELECT cloud_blocked, safety_status FROM assets WHERE file_sha256 = ?",
            (file_sha256,),
        ).fetchone()
        if row is None:
            raise AssetNotFoundError(f"Asset not found for file_sha256={file_sha256!r}")

        if approved_val == 1:
            if row["cloud_blocked"] != 0 or row["safety_status"] != "clear":
                raise ValueError(
                    f"Cannot set youtube_approved=1 when cloud_blocked={row['cloud_blocked']} "
                    f"and safety_status={row['safety_status']!r}"
                )
            cur = conn.execute(
                """
                UPDATE assets
                SET youtube_approved = 1
                WHERE file_sha256 = ?
                  AND cloud_blocked = 0
                  AND safety_status = 'clear'
                """,
                (file_sha256,),
            )
            if cur.rowcount != 1:
                raise ValueError(
                    f"Cannot set youtube_approved=1 for file_sha256={file_sha256!r}: "
                    "asset is no longer cloud-cleared"
                )
        else:
            conn.execute(
                "UPDATE assets SET youtube_approved = 0 WHERE file_sha256 = ?",
                (file_sha256,),
            )


def is_cloud_upload_allowed(conn: sqlite3.Connection, file_sha256: str) -> bool:
    """Authoritative fail-closed cloud upload gate.

    Returns True ONLY if the asset exists in `archive.db` AND
    `cloud_blocked == 0` AND `safety_status == 'clear'`. Missing rows,
    `pending`, `borderline`, and `blocked` all return False.
    Uses positional row indexing so raw `sqlite3.connect` handles work safely.
    """
    if not isinstance(file_sha256, str) or not file_sha256:
        return False
    row = conn.execute(
        "SELECT cloud_blocked, safety_status FROM assets WHERE file_sha256 = ?",
        (file_sha256,),
    ).fetchone()
    if row is None:
        return False
    return bool(row[0] == 0 and row[1] == "clear")


def is_youtube_safe_allowed(conn: sqlite3.Connection, file_sha256: str) -> bool:
    """Authoritative fail-closed YouTube-safe cut gate.

    Returns True ONLY if `is_cloud_upload_allowed` holds AND
    (`youtube_review == 0` OR `youtube_approved == 1`).
    Uses positional row indexing so raw `sqlite3.connect` handles work safely.
    """
    if not isinstance(file_sha256, str) or not file_sha256:
        return False
    row = conn.execute(
        """
        SELECT cloud_blocked, safety_status, youtube_review, youtube_approved
        FROM assets
        WHERE file_sha256 = ?
        """,
        (file_sha256,),
    ).fetchone()
    if row is None:
        return False
    if row[0] != 0 or row[1] != "clear":
        return False
    return bool(row[2] == 0 or row[3] == 1)


def compute_input_set_hash(input_hashes: Sequence[str]) -> str:
    """Compute SHA-256 of the canonical JSON array of ordered `input_hashes`.

    Preserves exact ordering and unambiguous element boundaries. Rejects empty
    sequences, bare strings/bytes, and empty/non-string items.

    All callers (including single-file steps) MUST pass ``[file_sha256]`` through
    ``compute_input_set_hash`` rather than substituting a raw ``file_sha256`` so
    single-item and multi-item cache keys share one canonical format.
    """
    if isinstance(input_hashes, (str, bytes)):
        raise TypeError("input_hashes must be a sequence of strings, not a bare string/bytes")
    items = list(input_hashes)
    if not items:
        raise ValueError("input_hashes must be non-empty")
    for idx, item in enumerate(items):
        if not isinstance(item, str) or not item:
            raise ValueError(f"input_hashes[{idx}] must be a non-empty string, got {item!r}")

    canonical = json.dumps(items, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_cache_key(
    input_set_hash: str,
    stage_name: str,
    prompt_hash: str,
    model_version: str,
    params_hash: str,
) -> str:
    """Compute composite `ai_cache` primary key SHA-256 digest.

    Key formula from BUILD_BRIEF.md Section 3:
    ``SHA-256(f"{input_set_hash}|{stage_name}|{prompt_hash}|{model_version}|{params_hash}")``
    """
    parts = {
        "input_set_hash": input_set_hash,
        "stage_name": stage_name,
        "prompt_hash": prompt_hash,
        "model_version": model_version,
        "params_hash": params_hash,
    }
    for name, value in parts.items():
        _require_non_empty_str(value, name)
        if "|" in value:
            raise ValueError(f"{name} must not contain the '|' key delimiter")

    payload = f"{input_set_hash}|{stage_name}|{prompt_hash}|{model_version}|{params_hash}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get_cached_response(conn: sqlite3.Connection, cache_key: str) -> dict[str, Any] | None:
    """Fetch a cached AI response row by `cache_key`, or return None on cache miss."""
    if not isinstance(cache_key, str) or not cache_key:
        return None
    row = conn.execute(
        """
        SELECT cache_key, stage_name, model_version, input_hashes_json,
               response_json, input_tokens, output_tokens, cost_usd, created_at
        FROM ai_cache
        WHERE cache_key = ?
        """,
        (cache_key,),
    ).fetchone()
    return dict(row) if row is not None else None


def put_cached_response(
    conn: sqlite3.Connection,
    *,
    cache_key: str,
    stage_name: str,
    model_version: str,
    input_hashes: Sequence[str],
    response_json: str | dict[str, Any] | list[Any],
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost_usd: float = 0.0,
    created_at: str | None = None,
) -> None:
    """Checkpoint an AI response into `ai_cache` atomically."""
    _require_non_empty_str(cache_key, "cache_key")
    _require_non_empty_str(stage_name, "stage_name")
    _require_non_empty_str(model_version, "model_version")

    # Reuse compute_input_set_hash's strict validation for input_hashes.
    compute_input_set_hash(input_hashes)
    input_hashes_serialized = json.dumps(
        list(input_hashes),
        separators=(",", ":"),
        ensure_ascii=False,
    )

    if isinstance(response_json, str):
        # Validate that caller-provided JSON text is strict, well-formed JSON.
        def _reject_constant(token: str) -> Any:
            raise ValueError(f"Non-standard JSON constant {token!r} is not allowed")

        json.loads(response_json, parse_constant=_reject_constant)
        response_serialized = response_json
    elif isinstance(response_json, (dict, list)):
        response_serialized = json.dumps(response_json, ensure_ascii=False, allow_nan=False)
    else:
        raise TypeError("response_json must be a JSON string, dict, or list")

    in_tok = _validate_int(input_tokens, "input_tokens")
    out_tok = _validate_int(output_tokens, "output_tokens")
    if in_tok < 0:
        raise ValueError(f"input_tokens must be >= 0, got {in_tok}")
    if out_tok < 0:
        raise ValueError(f"output_tokens must be >= 0, got {out_tok}")

    cost_val = _validate_finite_float(cost_usd, "cost_usd")
    if cost_val < 0.0:
        raise ValueError(f"cost_usd must be >= 0.0, got {cost_val}")

    timestamp = (
        datetime.now(UTC).isoformat()
        if created_at is None
        else _require_non_empty_str(created_at, "created_at")
    )

    with _atomic(conn):
        conn.execute(
            """
            INSERT INTO ai_cache (
                cache_key,
                stage_name,
                model_version,
                input_hashes_json,
                response_json,
                input_tokens,
                output_tokens,
                cost_usd,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                stage_name = excluded.stage_name,
                model_version = excluded.model_version,
                input_hashes_json = excluded.input_hashes_json,
                response_json = excluded.response_json,
                input_tokens = excluded.input_tokens,
                output_tokens = excluded.output_tokens,
                cost_usd = excluded.cost_usd,
                created_at = excluded.created_at
            """,
            (
                cache_key,
                stage_name,
                model_version,
                input_hashes_serialized,
                response_serialized,
                in_tok,
                out_tok,
                cost_val,
                timestamp,
            ),
        )
