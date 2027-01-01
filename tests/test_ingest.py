"""Unit and integration tests for Stage 1 Takeout Ingest, Timezones, and Local Safety Gate.

All media fixtures (`.jpg`, `.jpeg`, `.heic`, `.heif`, `.png`, `.webp`, `.gif`, `.mp4`,
`.mov`, `.mp`, `.mp~2`) are generated synthetically inside `tmp_path` so zero personal or
binary media files are ever committed to Git.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pillow_heif
import pytest
import yaml
from PIL import Image, ImageFilter, TiffImagePlugin

from src.db import (
    connect_db,
    get_asset,
    get_asset_paths,
    init_db,
    is_cloud_upload_allowed,
    is_youtube_safe_allowed,
    set_youtube_approved,
)
from src.stage1_ingest import (
    FfprobeError,
    compute_file_sha256,
    ingest_takeout,
    load_profile_config,
    main as ingest_cli_main,
    match_sidecars_in_directory,
    parse_ffprobe_json,
    parse_sidecar_json,
    run_ffprobe_json,
)
from src.stage1_safety import (
    SafetyDecision,
    SafetyScanInput,
    SafetySignals,
    apply_safety_review_decisions,
    classify_safety_signals,
    generate_safety_review_html,
    main as safety_cli_main,
    merge_frame_decisions,
    run_safety_gate,
)

pillow_heif.register_heif_opener()


# ---------------------------------------------------------------------------
# Synthetic Fixture Builders
# ---------------------------------------------------------------------------


def _decimal_to_exif_dms(
    coord: float,
) -> tuple[
    TiffImagePlugin.IFDRational,
    TiffImagePlugin.IFDRational,
    TiffImagePlugin.IFDRational,
]:
    abs_val = abs(coord)
    deg = int(abs_val)
    rem_min = (abs_val - deg) * 60.0
    minutes = int(rem_min)
    sec_hundredths = round((rem_min - minutes) * 60.0 * 100)
    return (
        TiffImagePlugin.IFDRational(deg, 1),
        TiffImagePlugin.IFDRational(minutes, 1),
        TiffImagePlugin.IFDRational(sec_hundredths, 100),
    )


def _build_exif_bytes(
    *,
    datetime_original: str | None = None,
    offset_original: str | None = None,
    lat: float | None = None,
    lon: float | None = None,
    make: str | None = None,
    model: str | None = None,
    software: str | None = None,
) -> bytes | None:
    if all(
        v is None
        for v in (datetime_original, offset_original, lat, lon, make, model, software)
    ):
        return None

    exif = Image.Exif()
    if make is not None:
        exif[0x010F] = make
    if model is not None:
        exif[0x0110] = model
    if software is not None:
        exif[0x0131] = software

    exif_ifd = exif.get_ifd(0x8769)
    if datetime_original is not None:
        exif_ifd[0x9003] = datetime_original
    if offset_original is not None:
        exif_ifd[0x9011] = offset_original

    if lat is not None and lon is not None:
        gps_ifd = exif.get_ifd(0x8825)
        gps_ifd[1] = "N" if lat >= 0 else "S"
        gps_ifd[2] = _decimal_to_exif_dms(lat)
        gps_ifd[3] = "E" if lon >= 0 else "W"
        gps_ifd[4] = _decimal_to_exif_dms(lon)

    return exif.tobytes()


def _write_synthetic_image(
    path: Path,
    *,
    fmt: str = "JPEG",
    seed_color: tuple[int, int, int] = (64, 128, 192),
    size: tuple[int, int] = (64, 64),
    checkerboard: bool = False,
    blur_radius: float = 0.0,
    datetime_original: str | None = None,
    offset_original: str | None = None,
    lat: float | None = None,
    lon: float | None = None,
    make: str | None = None,
    model: str | None = None,
    software: str | None = None,
    append_bytes: bytes = b"",
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if checkerboard:
        # Macro scene composition (large subject + horizon) so low-frequency pHash
        # stays invariant across focus blur while sharp edges drive Laplacian variance.
        arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        arr[: size[1] // 2, :] = seed_color
        arr[size[1] // 2 :, :] = (
            255 - seed_color[0],
            255 - seed_color[1],
            255 - seed_color[2],
        )
        q_y, q_x = size[1] // 4, size[0] // 4
        arr[q_y : 3 * q_y, q_x : 3 * q_x] = (240, 240, 240)
        arr[q_y + 4 : 3 * q_y - 4 : 2, q_x + 4 : 3 * q_x - 4] = (20, 20, 20)
        img = Image.fromarray(arr, mode="RGB")
    else:
        img = Image.new("RGB", size, seed_color)

    if blur_radius > 0.0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    exif_bytes = _build_exif_bytes(
        datetime_original=datetime_original,
        offset_original=offset_original,
        lat=lat,
        lon=lon,
        make=make,
        model=model,
        software=software,
    )
    save_kwargs: dict[str, Any] = {}
    if exif_bytes is not None and fmt.upper() in ("JPEG", "HEIF", "WEBP", "PNG"):
        save_kwargs["exif"] = exif_bytes
    img.save(path, format=fmt, **save_kwargs)

    if append_bytes:
        with path.open("ab") as fh:
            fh.write(append_bytes)

    return compute_file_sha256(path)


def _write_synthetic_video(path: Path, payload_tag: str) -> str:
    """Write a minimal synthetic ISO-BMFF (`ftypisom`) placeholder file with unique SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ftyp_box = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2mp41"
    data = ftyp_box + payload_tag.encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _write_sidecar(
    path: Path,
    *,
    title: str,
    timestamp: int | str | None = None,
    lat: float = 0.0,
    lon: float = 0.0,
    favorited: bool = False,
    people: list[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {
        "title": title,
        "favorited": favorited,
        "geoData": {
            "latitude": lat,
            "longitude": lon,
            "altitude": 0.0,
            "latitudeSpan": 0.0,
            "longitudeSpan": 0.0,
        },
        "geoDataExif": {
            "latitude": lat,
            "longitude": lon,
            "altitude": 0.0,
            "latitudeSpan": 0.0,
            "longitudeSpan": 0.0,
        },
    }
    if timestamp is not None:
        doc["photoTakenTime"] = {
            "timestamp": str(timestamp),
            "formatted": "Synthetic formatted time",
        }
    if people:
        doc["people"] = [{"name": p} for p in people]
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_test_profile(
    path: Path,
    *,
    include_slovenia_trip: bool = False,
) -> Path:
    data: dict[str, Any] = {
        "family_name": "Synthetic Test Family",
        "trip_radius_km": 50,
        "home_locations": [
            {
                "label": "Saigon",
                "start_date": "2014-07-01",
                "end_date": "2018-10-31",
                "lat": 10.7769,
                "lon": 106.7009,
                "timezone": "Asia/Ho_Chi_Minh",
            },
            {
                "label": "Vancouver",
                "start_date": "2018-11-01",
                "end_date": None,
                "lat": 49.2827,
                "lon": -123.1207,
                "timezone": "America/Vancouver",
            },
        ],
    }
    if include_slovenia_trip:
        data["trips"] = [
            {
                "label": "Slovenia Summer",
                "start_date": "2016-07-10",
                "end_date": "2016-07-24",
                "timezone": "Europe/Ljubljana",
                "lat": 46.0569,
                "lon": 14.5058,
            }
        ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _snapshot_tree(root: Path) -> dict[str, tuple[int, str]]:
    """Snapshot `(size, sha256)` of every file under `root` to verify read-only guarantee."""
    snap: dict[str, tuple[int, str]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            snap[rel] = (p.stat().st_size, compute_file_sha256(p))
    return snap


@pytest.fixture
def db_conn(tmp_path: Path) -> sqlite3.Connection:
    conn = connect_db(tmp_path / "archive.db")
    init_db(conn)
    yield conn
    conn.close()


# ---------------------------------------------------------------------------
# 1. Resilient Google Takeout Sidecar Matching
# ---------------------------------------------------------------------------


class TestSidecarMatcher:
    def test_matches_newer_supplemental_legacy_truncated_counters_utf8_and_edited(
        self, tmp_path: Path
    ) -> None:
        folder = tmp_path / "Photos from 2016"
        folder.mkdir(parents=True)

        # Folder-level metadata files that must NEVER match media files
        (folder / "metadata.json").write_text('{"title": "Photos from 2016"}', encoding="utf-8")
        (folder / "shared_album_comments.json").write_text("{}", encoding="utf-8")

        # 1. Standard newer `.supplemental-metadata.json`
        m_std = folder / "IMG_1001.jpg"
        m_std.write_bytes(b"m1")
        s_std = folder / "IMG_1001.jpg.supplemental-metadata.json"
        _write_sidecar(s_std, title="IMG_1001.jpg", timestamp=1460000000)

        # 2. Legacy `.jpg.json` and stem-only `.json`
        m_leg = folder / "IMG_1002.jpg"
        m_leg.write_bytes(b"m2")
        s_leg = folder / "IMG_1002.jpg.json"
        _write_sidecar(s_leg, title="IMG_1002.jpg", timestamp=1460000100)

        m_stem = folder / "IMG_1003.png"
        m_stem.write_bytes(b"m3")
        s_stem = folder / "IMG_1003.json"
        _write_sidecar(s_stem, title="IMG_1003.png", timestamp=1460000200)

        # 3. Shifted duplicate counters (`IMG_3479.jpg` vs `IMG_3479(1).jpg` vs `IMG_3479(2).jpg`)
        m_base = folder / "IMG_3479.jpg"
        m_dup1 = folder / "IMG_3479(1).jpg"
        m_dup2 = folder / "IMG_3479(2).jpg"
        m_base.write_bytes(b"b0")
        m_dup1.write_bytes(b"b1")
        m_dup2.write_bytes(b"b2")
        s_base = folder / "IMG_3479.jpg.supplemental-metadata.json"
        s_dup1 = folder / "IMG_3479.jpg.supplemental-metadata(1).json"
        s_dup2 = folder / "IMG_3479.jpg(2).json"
        _write_sidecar(s_base, title="IMG_3479.jpg", favorited=False)
        _write_sidecar(s_dup1, title="IMG_3479(1).jpg", favorited=True)
        _write_sidecar(s_dup2, title="IMG_3479(2).jpg", people=["Alex"])

        # 4. 46-char suffix truncation (`...jpg.suppl.json`)
        m_trunc_suf = folder / "2016_07_15_slovenia_lake_bled_boat_ride.jpg"
        m_trunc_suf.write_bytes(b"ts")
        full_suf = f"{m_trunc_suf.name}.supplemental-metadata"
        s_trunc_suf = folder / f"{full_suf[:46]}.json"
        _write_sidecar(s_trunc_suf, title=m_trunc_suf.name, timestamp=1468580000)

        # 5. Two >50-char filenames sharing the same 46-char prefix, disambiguated by JSON `title`
        m_burst_a = folder / "PXL_20220815_142233_family_portrait_sequence_frame_001.jpg"
        m_burst_b = folder / "PXL_20220815_142233_family_portrait_sequence_frame_002.jpg"
        m_burst_a.write_bytes(b"ba")
        m_burst_b.write_bytes(b"bb")
        s_burst_a = folder / f"{m_burst_a.name[:46]}.json"
        s_burst_b = folder / f"{m_burst_b.name[:47]}.json"
        _write_sidecar(s_burst_a, title=m_burst_a.name, people=["Sam"])
        _write_sidecar(s_burst_b, title=m_burst_b.name, people=["Riley"])

        # 6. Long filename WITH shifted counter `(1)` truncated at 46 chars before `(1).json`
        m_long_cnt = folder / "2016_08_20_saigon_birthday_dinner_celebration(1).jpg"
        m_long_cnt.write_bytes(b"lc")
        uncounted_long = "2016_08_20_saigon_birthday_dinner_celebration.jpg.supplemental-metadata"
        s_long_cnt = folder / f"{uncounted_long[:46]}(1).json"
        _write_sidecar(s_long_cnt, title=m_long_cnt.name, favorited=True)

        # 7. Multi-byte UTF-8 Vietnamese filename truncated by UTF-8 byte budget (~45 bytes < 40 chars)
        m_utf8 = folder / "Chuyến_đi_Đà_Nẵng_Hội_An_mùa_hè_gia_đình_2016.jpg"
        m_utf8.write_bytes(b"vn")
        utf8_prefix = m_utf8.name.encode("utf-8")[:44].decode("utf-8", errors="ignore")
        s_utf8 = folder / f"{utf8_prefix}.json"
        _write_sidecar(s_utf8, title=m_utf8.name, timestamp=1469000000)

        # 8. `-edited` variant falling back to base photo's sidecar
        m_edited = folder / "IMG_1001-edited.jpg"
        m_edited.write_bytes(b"m1_ed")

        media_files = [
            m_std,
            m_leg,
            m_stem,
            m_base,
            m_dup1,
            m_dup2,
            m_trunc_suf,
            m_burst_a,
            m_burst_b,
            m_long_cnt,
            m_utf8,
            m_edited,
        ]
        sidecar_files = [
            s_std,
            s_leg,
            s_stem,
            s_base,
            s_dup1,
            s_dup2,
            s_trunc_suf,
            s_burst_a,
            s_burst_b,
            s_long_cnt,
            s_utf8,
        ]

        matched = match_sidecars_in_directory(media_files, sidecar_files)
        assert matched[m_std] == s_std
        assert matched[m_leg] == s_leg
        assert matched[m_stem] == s_stem
        assert matched[m_base] == s_base
        assert matched[m_dup1] == s_dup1
        assert matched[m_dup2] == s_dup2
        assert matched[m_trunc_suf] == s_trunc_suf
        assert matched[m_burst_a] == s_burst_a
        assert matched[m_burst_b] == s_burst_b
        assert matched[m_long_cnt] == s_long_cnt
        assert matched[m_utf8] == s_utf8
        assert matched[m_edited] == s_std

    def test_null_island_zero_gps_rejected_while_equatorial_nonzero_lon_kept(
        self, tmp_path: Path
    ) -> None:
        sc_null = tmp_path / "null_island.json"
        _write_sidecar(sc_null, title="a.jpg", lat=0.0, lon=0.0)
        parsed_null = parse_sidecar_json(sc_null)
        assert parsed_null.lat is None and parsed_null.lon is None

        sc_eq = tmp_path / "equator.json"
        _write_sidecar(sc_eq, title="b.jpg", lat=0.0, lon=109.3425)
        parsed_eq = parse_sidecar_json(sc_eq)
        assert parsed_eq.lat == pytest.approx(0.0)
        assert parsed_eq.lon == pytest.approx(109.3425)


# ---------------------------------------------------------------------------
# 2. Media Mix, Live/Motion Photos & `ffprobe` Video Flag Parsing
# ---------------------------------------------------------------------------


class TestMediaTypesAndFfprobe:
    def test_parse_ffprobe_json_vfr_hdr_sdr_and_attached_pic_filtering(self) -> None:
        # 1. iPhone VFR 10-bit HLG HDR `.MOV` with embedded MJPEG cover pic stream first
        hdr_vfr_payload = {
            "format": {
                "duration": "14.250000",
                "tags": {
                    "creation_time": "2021-05-10T02:00:00.000000Z",
                    "com.apple.quicktime.creationdate": "2021-05-09T19:00:00-0700",
                    "com.apple.quicktime.location.ISO6709": "+49.2827-123.1207+015.000/",
                    "com.apple.quicktime.make": "Apple",
                },
            },
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "mjpeg",
                    "r_frame_rate": "90000/1",
                    "avg_frame_rate": "0/0",
                    "disposition": {"attached_pic": 1},
                },
                {
                    "codec_type": "video",
                    "codec_name": "hevc",
                    "pix_fmt": "yuv420p10le",
                    "color_primaries": "bt2020",
                    "color_transfer": "arib-std-b67",
                    "r_frame_rate": "30/1",
                    "avg_frame_rate": "2731/100",
                    "disposition": {"attached_pic": 0},
                },
            ],
        }
        meta_hdr = parse_ffprobe_json(hdr_vfr_payload)
        assert meta_hdr.duration_sec == pytest.approx(14.25)
        assert meta_hdr.is_vfr is True
        assert meta_hdr.is_hdr is True
        assert meta_hdr.lat == pytest.approx(49.2827)
        assert meta_hdr.lon == pytest.approx(-123.1207)
        assert meta_hdr.quicktime_creationdate_local == datetime(2021, 5, 9, 19, 0, 0)
        assert meta_hdr.quicktime_offset_str == "-07:00"

        # 2. NTSC 29.97 CFR 8-bit Rec.709 SDR `.MP4` (must NOT falsely trigger VFR or HDR)
        sdr_cfr_payload = {
            "format": {
                "duration": "8.008000",
                "tags": {"creation_time": "2016-04-12T02:15:30.000000Z"},
            },
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "pix_fmt": "yuv420p",
                    "color_primaries": "bt709",
                    "color_transfer": "bt709",
                    "r_frame_rate": "30000/1001",
                    "avg_frame_rate": "2997/100",
                }
            ],
        }
        meta_sdr = parse_ffprobe_json(sdr_cfr_payload)
        assert meta_sdr.duration_sec == pytest.approx(8.008)
        assert meta_sdr.is_vfr is False
        assert meta_sdr.is_hdr is False

        # 3. Dolby Vision / PQ HDR via side_data_list and unset 1904 epoch rejected
        dovi_payload = {
            "format": {
                "duration": "5.0",
                "tags": {"creation_time": "1904-01-01T00:00:00.000000Z"},
            },
            "streams": [
                {
                    "codec_type": "video",
                    "pix_fmt": "yuv420p10le",
                    "r_frame_rate": "30/1",
                    "avg_frame_rate": "30/1",
                    "side_data_list": [{"side_data_type": "DOVI configuration record"}],
                }
            ],
        }
        meta_dovi = parse_ffprobe_json(dovi_payload)
        assert meta_dovi.is_hdr is True
        assert meta_dovi.is_vfr is False
        assert meta_dovi.container_create_date_utc_ts is None

    def test_run_ffprobe_json_subprocess_contract_and_error_paths(
        self, tmp_path: Path
    ) -> None:
        clip = tmp_path / "clip.mp4"
        _write_synthetic_video(clip, "probe_contract")

        with patch("src.stage1_ingest.subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout='{"format": {"duration": "3.5"}, "streams": []}',
                stderr="",
            )
            out = run_ffprobe_json(clip, ffprobe_bin="custom_ffprobe")
            assert out["format"]["duration"] == "3.5"
            called_cmd = mock_run.call_args.args[0]
            assert called_cmd[:7] == [
                "custom_ffprobe",
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
            ]

        with patch("src.stage1_ingest.subprocess.run", side_effect=FileNotFoundError):
            with pytest.raises(FfprobeError, match="not found"):
                run_ffprobe_json(clip)

        with patch("src.stage1_ingest.subprocess.run") as mock_fail:
            mock_fail.return_value = subprocess.CompletedProcess(
                args=[], returncode=1, stdout="", stderr="moov atom not found"
            )
            with pytest.raises(FfprobeError, match="moov atom not found"):
                run_ffprobe_json(clip)

    def test_ingests_all_image_formats_iphone_live_photos_and_pixel_motion_variants(
        self, tmp_path: Path, db_conn: sqlite3.Connection
    ) -> None:
        takeout = tmp_path / "Takeout" / "Google Photos" / "Photos from 2020"
        profile_path = _write_test_profile(tmp_path / "profile.yaml")

        # Standard photo formats: .jpg, .jpeg, .heic, .heif, .png, .webp, .gif
        sha_jpg = _write_synthetic_image(
            takeout / "IMG_0001.jpg",
            fmt="JPEG",
            seed_color=(10, 20, 30),
            datetime_original="2020:03:01 10:00:00",
        )
        sha_jpeg = _write_synthetic_image(
            takeout / "IMG_0002.jpeg",
            fmt="JPEG",
            seed_color=(20, 30, 40),
            datetime_original="2020:03:01 10:05:00",
        )
        sha_heic = _write_synthetic_image(
            takeout / "IMG_0003.heic",
            fmt="HEIF",
            seed_color=(30, 40, 50),
            datetime_original="2020:03:01 10:10:00",
            offset_original="-08:00",
        )
        sha_heif = _write_synthetic_image(
            takeout / "IMG_0004.heif",
            fmt="HEIF",
            seed_color=(40, 50, 60),
            datetime_original="2020:03:01 10:15:00",
        )
        sha_png = _write_synthetic_image(
            takeout / "Screenshot_20200301-110000.png",
            fmt="PNG",
            seed_color=(50, 60, 70),
        )
        sha_webp = _write_synthetic_image(
            takeout / "sticker.webp",
            fmt="WEBP",
            seed_color=(60, 70, 80),
        )
        sha_gif = _write_synthetic_image(
            takeout / "anim.gif",
            fmt="GIF",
            seed_color=(70, 80, 90),
        )

        # iPhone Live Photo pair: IMG_2001.HEIC + short 2.2s IMG_2001.MOV
        sha_live = _write_synthetic_image(
            takeout / "IMG_2001.HEIC",
            fmt="HEIF",
            seed_color=(90, 100, 110),
            datetime_original="2020:06:15 16:30:00",
            offset_original="-07:00",
        )
        _write_synthetic_video(takeout / "IMG_2001.MOV", "iphone_live_mov")
        _write_sidecar(
            takeout / "IMG_2001.HEIC.supplemental-metadata.json",
            title="IMG_2001.HEIC",
            people=["Alex"],
        )
        _write_sidecar(
            takeout / "IMG_2001.MOV.supplemental-metadata.json",
            title="IMG_2001.MOV",
            favorited=True,
            people=["Sam"],
        )

        # Long video sharing stem with a photo (42.0s > 6.0s): MUST NOT pair as Live Photo!
        sha_same_stem_photo = _write_synthetic_image(
            takeout / "IMG_3000.JPG",
            fmt="JPEG",
            seed_color=(110, 120, 130),
            datetime_original="2020:06:16 12:00:00",
        )
        sha_long_vid = _write_synthetic_video(takeout / "IMG_3000.MOV", "standalone_42s_movie")

        # Pixel Motion Photo variants:
        # (a) PXL_*.MP.jpg paired with .mp
        sha_pxl_mp = _write_synthetic_image(
            takeout / "PXL_20200701_180000123.MP.jpg",
            fmt="JPEG",
            seed_color=(130, 140, 150),
            datetime_original="2020:07:01 11:00:00",
        )
        _write_synthetic_video(takeout / "PXL_20200701_180000123.mp", "pixel_mp_stream")

        # (b) PXL_*.MP.jpg paired with .mp~2
        sha_pxl_mp2 = _write_synthetic_image(
            takeout / "PXL_20200702_180000123.MP.jpg",
            fmt="JPEG",
            seed_color=(140, 150, 160),
            datetime_original="2020:07:02 11:00:00",
        )
        _write_synthetic_video(takeout / "PXL_20200702_180000123.mp~2", "pixel_mp_tilde2")

        # (c) MVIMG*.jpg with embedded ftypmp42 trailer and no external companion
        sha_mvimg = _write_synthetic_image(
            takeout / "MVIMG_20200703_120000.jpg",
            fmt="JPEG",
            seed_color=(150, 160, 170),
            datetime_original="2020:07:03 12:00:00",
            append_bytes=b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom",
        )

        def fake_ffprobe(vpath: Path) -> dict[str, Any]:
            if vpath.name == "IMG_3000.MOV":
                return {
                    "format": {
                        "duration": "42.0",
                        "tags": {"creation_time": "2020-06-16T19:00:00.000000Z"},
                    },
                    "streams": [
                        {
                            "codec_type": "video",
                            "r_frame_rate": "30/1",
                            "avg_frame_rate": "30/1",
                            "color_transfer": "bt709",
                            "pix_fmt": "yuv420p",
                        }
                    ],
                }
            return {
                "format": {
                    "duration": "2.2",
                    "tags": {"creation_time": "2020-06-15T23:30:00.000000Z"},
                },
                "streams": [
                    {
                        "codec_type": "video",
                        "r_frame_rate": "30/1",
                        "avg_frame_rate": "2650/100",
                        "color_transfer": "arib-std-b67",
                        "color_primaries": "bt2020",
                        "pix_fmt": "yuv420p10le",
                    }
                ],
            }

        summary = ingest_takeout(
            db_conn,
            takeout_root=tmp_path / "Takeout",
            profile_path=profile_path,
            ffprobe_runner=fake_ffprobe,
        )

        assert summary.photos == 8
        assert summary.videos == 1
        assert summary.motion_photos == 4
        assert summary.unique_assets == 13

        for sha in (sha_jpg, sha_jpeg, sha_heic, sha_heif, sha_png, sha_webp, sha_gif):
            row = get_asset(db_conn, sha)
            assert row is not None and row["media_type"] == "photo"

        assert get_asset(db_conn, sha_png)["source_type"] == "screenshot"  # type: ignore[index]

        live_row = get_asset(db_conn, sha_live)
        assert live_row is not None
        assert live_row["media_type"] == "motion_photo"
        assert (
            live_row["companion_video_path"]
            == "Google Photos/Photos from 2020/IMG_2001.MOV"
        )
        assert live_row["duration_sec"] == pytest.approx(2.2)
        assert live_row["is_vfr"] == 1
        assert live_row["is_hdr"] == 1
        assert live_row["favorited"] == 1
        assert json.loads(live_row["people_json"]) == ["Alex", "Sam"]

        # Long video and its same-stem photo both preserved separately
        assert get_asset(db_conn, sha_same_stem_photo)["media_type"] == "photo"  # type: ignore[index]
        long_vid_row = get_asset(db_conn, sha_long_vid)
        assert long_vid_row is not None
        assert long_vid_row["media_type"] == "video"
        assert long_vid_row["duration_sec"] == pytest.approx(42.0)
        assert long_vid_row["is_vfr"] == 0
        assert long_vid_row["is_hdr"] == 0

        # Pixel Motion Photos
        pxl1 = get_asset(db_conn, sha_pxl_mp)
        assert pxl1 is not None and pxl1["media_type"] == "motion_photo"
        assert (
            pxl1["companion_video_path"]
            == "Google Photos/Photos from 2020/PXL_20200701_180000123.mp"
        )

        pxl2 = get_asset(db_conn, sha_pxl_mp2)
        assert pxl2 is not None and pxl2["media_type"] == "motion_photo"
        assert (
            pxl2["companion_video_path"]
            == "Google Photos/Photos from 2020/PXL_20200702_180000123.mp~2"
        )

        mvimg_row = get_asset(db_conn, sha_mvimg)
        assert mvimg_row is not None
        assert mvimg_row["media_type"] == "motion_photo"
        assert mvimg_row["companion_video_path"] is None


# ---------------------------------------------------------------------------
# 3. Strict Photo vs. Video Timestamps & Full Timezone Precedence Ladder
# ---------------------------------------------------------------------------


class TestTimezonePrecedence:
    def test_coshot_photo_local_exif_and_video_utc_createdate_align_within_seconds(
        self, tmp_path: Path, db_conn: sqlite3.Connection
    ) -> None:
        """Photo EXIF DateTimeOriginal stays unshifted while MP4 CreateDate UTC converts once."""
        takeout = tmp_path / "Photos from 2016"
        profile_path = _write_test_profile(tmp_path / "profile.yaml")

        # Photo shot in Saigon (UTC+7) at 09:15:00 local wall time
        sha_photo = _write_synthetic_image(
            takeout / "IMG_0100.jpg",
            seed_color=(12, 34, 56),
            datetime_original="2016:04:12 09:15:00",
            make="Canon",
        )

        # Co-shot MP4 video 25 seconds later: MP4 container stores UTC `02:15:25Z`!
        sha_mp4 = _write_synthetic_video(takeout / "VID_0101.mp4", "coshot_saigon_mp4")

        # Co-shot iPhone MOV 40 seconds later: QuickTime `creationdate` carries `+0700`
        sha_mov = _write_synthetic_video(takeout / "IMG_0102.MOV", "coshot_saigon_mov")

        def probe(vpath: Path) -> dict[str, Any]:
            if vpath.name == "VID_0101.mp4":
                return {
                    "format": {
                        "duration": "6.0",
                        "tags": {"creation_time": "2016-04-12T02:15:25.000000Z"},
                    },
                    "streams": [
                        {
                            "codec_type": "video",
                            "r_frame_rate": "30/1",
                            "avg_frame_rate": "30/1",
                        }
                    ],
                }
            return {
                "format": {
                    "duration": "5.0",
                    "tags": {
                        "com.apple.quicktime.creationdate": "2016-04-12T09:15:40+0700",
                        "creation_time": "2016-04-12T02:15:40.000000Z",
                    },
                },
                "streams": [
                    {
                        "codec_type": "video",
                        "r_frame_rate": "30/1",
                        "avg_frame_rate": "30/1",
                    }
                ],
            }

        ingest_takeout(
            db_conn,
            takeout_root=tmp_path,
            profile_path=profile_path,
            ffprobe_runner=probe,
        )

        p_row = get_asset(db_conn, sha_photo)
        v_mp4_row = get_asset(db_conn, sha_mp4)
        v_mov_row = get_asset(db_conn, sha_mov)
        assert p_row is not None and v_mp4_row is not None and v_mov_row is not None

        assert p_row["taken_local_iso"] == "2016-04-12T09:15:00"
        assert p_row["timezone_name"] == "Asia/Ho_Chi_Minh"
        assert p_row["tz_source"] == "exif_local"

        assert v_mp4_row["taken_local_iso"] == "2016-04-12T09:15:25"
        assert v_mp4_row["timezone_name"] == "Asia/Ho_Chi_Minh"
        assert v_mp4_row["tz_source"] == "home_fallback"

        assert v_mov_row["taken_local_iso"] == "2016-04-12T09:15:40"
        assert v_mov_row["timezone_name"] == "Asia/Ho_Chi_Minh"
        assert v_mov_row["tz_source"] == "exif_offset"

    def test_full_precedence_ladder_exif_offset_gps_nearest_gps_trip_exif_local_home_undated(
        self, tmp_path: Path, db_conn: sqlite3.Connection
    ) -> None:
        """Verify all 7 `tz_source` rungs, >24h `time_conflict`, and WhatsApp preservation."""
        takeout = tmp_path / "Photos from 2016"
        profile_path = _write_test_profile(
            tmp_path / "profile.yaml",
            include_slovenia_trip=True,
        )

        # 1. `exif_offset`: EXIF DateTimeOriginal + OffsetTimeOriginal (+09:00 Tokyo layover)
        sha_exif_offset = _write_synthetic_image(
            takeout / "01_tokyo_layover.jpg",
            seed_color=(11, 22, 33),
            datetime_original="2016:07:09 18:30:00",
            offset_original="+09:00",
        )

        # 2. `gps`: Phone photo in Ljubljana (46.0569, 14.5058) on 2016-07-12 14:00 local (12:00Z)
        sha_gps = _write_synthetic_image(
            takeout / "02_ljubljana_phone_gps.jpg",
            seed_color=(22, 33, 44),
            datetime_original="2016:07:12 14:00:00",
            lat=46.0569,
            lon=14.5058,
        )

        # 3. `nearest_gps`: GPS-less DSLR photo 2 hours after `sha_gps` (within ±12h!)
        sha_nearest_photo = _write_synthetic_image(
            takeout / "03_ljubljana_dslr_no_gps.jpg",
            seed_color=(33, 44, 55),
            datetime_original="2016:07:12 16:00:00",
            make="Nikon",
        )

        # 3b. `nearest_gps` on a GPS-less MP4 video 1 hour after `sha_gps` (13:00Z -> 15:00 CEST)
        sha_nearest_video = _write_synthetic_video(
            takeout / "03b_ljubljana_clip.mp4",
            "slovenia_nearest_gps_video",
        )

        # 4. `trip`: GPS-less photo on 2016-07-20 (8 days = 192h away from GPS anchor > 12h,
        #    so `nearest_gps` misses and configured `Slovenia Summer` trip matches!)
        sha_trip = _write_synthetic_image(
            takeout / "04_bled_trip_day10.jpg",
            seed_color=(44, 55, 66),
            datetime_original="2016:07:20 11:20:00",
            make="Nikon",
        )

        # 5. `exif_local`: Home photo in Saigon in May 2016 with DateTimeOriginal (no offset, no GPS)
        sha_exif_local = _write_synthetic_image(
            takeout / "05_saigon_home_dslr.jpg",
            seed_color=(55, 66, 77),
            datetime_original="2016:05:05 08:45:00",
            make="Nikon",
        )

        # 6. `home_fallback`: Missing-EXIF WhatsApp photo in Saigon with Takeout `photoTakenTime` UTC
        #    2016-05-10 03:00:00Z -> 2016-05-10T10:00:00 Asia/Ho_Chi_Minh, source_type='messaging'
        sha_whatsapp = _write_synthetic_image(
            takeout / "IMG-20160510-WA0007.jpg",
            seed_color=(66, 77, 88),
        )
        _write_sidecar(
            takeout / "IMG-20160510-WA0007.jpg.supplemental-metadata.json",
            title="IMG-20160510-WA0007.jpg",
            timestamp=int(datetime(2016, 5, 10, 3, 0, 0, tzinfo=UTC).timestamp()),
        )

        # 7. `undated`: No EXIF, no sidecar, non-date filename, even with fake OS mtime in 2022!
        undated_file = takeout / "DSC_0042.jpg"
        sha_undated = _write_synthetic_image(undated_file, seed_color=(77, 88, 99))
        fake_mtime = datetime(2022, 1, 1, 0, 0, 0, tzinfo=UTC).timestamp()
        os.utime(undated_file, (fake_mtime, fake_mtime))

        # 8. `time_conflict = 1`: EXIF says 2014-01-01 while Takeout sidecar says 2016-06-01 (>24h)
        sha_conflict = _write_synthetic_image(
            takeout / "08_wrong_camera_clock.jpg",
            seed_color=(88, 99, 110),
            datetime_original="2014:01:01 12:00:00",
        )
        _write_sidecar(
            takeout / "08_wrong_camera_clock.jpg.supplemental-metadata.json",
            title="08_wrong_camera_clock.jpg",
            timestamp=int(datetime(2016, 6, 1, 5, 0, 0, tzinfo=UTC).timestamp()),
        )

        def probe(vpath: Path) -> dict[str, Any]:
            return {
                "format": {
                    "duration": "9.5",
                    "tags": {"creation_time": "2016-07-12T13:00:00.000000Z"},
                },
                "streams": [
                    {"codec_type": "video", "r_frame_rate": "30/1", "avg_frame_rate": "30/1"}
                ],
            }

        summary = ingest_takeout(
            db_conn,
            takeout_root=tmp_path,
            profile_path=profile_path,
            ffprobe_runner=probe,
        )
        assert summary.undated_assets == 1
        assert summary.time_conflicts == 1

        r_off = get_asset(db_conn, sha_exif_offset)
        assert r_off is not None
        assert r_off["tz_source"] == "exif_offset"
        assert r_off["taken_local_iso"] == "2016-07-09T18:30:00"
        assert r_off["timezone_name"] == "UTC+09:00"

        r_gps = get_asset(db_conn, sha_gps)
        assert r_gps is not None
        assert r_gps["tz_source"] == "gps"
        assert r_gps["timezone_name"] == "Europe/Ljubljana"
        assert r_gps["taken_local_iso"] == "2016-07-12T14:00:00"
        assert r_gps["chapter_raw_id"] == "trip_20160710_slovenia_summer"

        r_near_p = get_asset(db_conn, sha_nearest_photo)
        assert r_near_p is not None
        assert r_near_p["tz_source"] == "nearest_gps"
        assert r_near_p["timezone_name"] == "Europe/Ljubljana"
        assert r_near_p["taken_local_iso"] == "2016-07-12T16:00:00"
        assert r_near_p["chapter_raw_id"] == "trip_20160710_slovenia_summer"

        r_near_v = get_asset(db_conn, sha_nearest_video)
        assert r_near_v is not None
        assert r_near_v["tz_source"] == "nearest_gps"
        assert r_near_v["timezone_name"] == "Europe/Ljubljana"
        assert r_near_v["taken_local_iso"] == "2016-07-12T15:00:00"

        r_trip = get_asset(db_conn, sha_trip)
        assert r_trip is not None
        assert r_trip["tz_source"] == "trip"
        assert r_trip["timezone_name"] == "Europe/Ljubljana"
        assert r_trip["taken_local_iso"] == "2016-07-20T11:20:00"
        assert r_trip["chapter_raw_id"] == "trip_20160710_slovenia_summer"

        r_exif_loc = get_asset(db_conn, sha_exif_local)
        assert r_exif_loc is not None
        assert r_exif_loc["tz_source"] == "exif_local"
        assert r_exif_loc["timezone_name"] == "Asia/Ho_Chi_Minh"
        assert r_exif_loc["taken_local_iso"] == "2016-05-05T08:45:00"
        assert r_exif_loc["chapter_raw_id"] == "month_2016_05"

        r_wa = get_asset(db_conn, sha_whatsapp)
        assert r_wa is not None
        assert r_wa["tz_source"] == "home_fallback"
        assert r_wa["timezone_name"] == "Asia/Ho_Chi_Minh"
        assert r_wa["taken_local_iso"] == "2016-05-10T10:00:00"
        assert r_wa["source_type"] == "messaging"
        assert r_wa["chapter_raw_id"] == "month_2016_05"

        r_und = get_asset(db_conn, sha_undated)
        assert r_und is not None
        assert r_und["tz_source"] == "undated"
        assert r_und["taken_local_iso"] is None
        assert r_und["timezone_name"] is None
        assert r_und["chapter_raw_id"] == "undated_review"

        r_conf = get_asset(db_conn, sha_conflict)
        assert r_conf is not None
        assert r_conf["time_conflict"] == 1

    def test_auto_infers_gps_trip_when_away_from_home_overnight_without_explicit_trips(
        self, tmp_path: Path, db_conn: sqlite3.Connection
    ) -> None:
        """Without `trips:` in profile.yaml, >= 1 night > 50 km from home auto-creates a Trip."""
        takeout = tmp_path / "Photos from 2019"
        profile_path = _write_test_profile(
            tmp_path / "profile.yaml",
            include_slovenia_trip=False,
        )
        # Active home in 2019 is Vancouver (49.2827, -123.1207).
        # Two GPS photos in Tokyo (35.6762, 139.6503) across 3 nights (2019-04-10 .. 2019-04-13),
        # plus one GPS-less DSLR photo on 2019-04-11 > 12h away from both GPS anchors!
        _write_synthetic_image(
            takeout / "day1_gps.jpg",
            seed_color=(10, 40, 90),
            datetime_original="2019:04:10 08:00:00",
            lat=35.6762,
            lon=139.6503,
        )
        sha_mid_trip_no_gps = _write_synthetic_image(
            takeout / "day2_dslr.jpg",
            seed_color=(20, 50, 100),
            datetime_original="2019:04:11 21:00:00",  # > 36h after day1, > 24h before day4
            make="Sony",
        )
        _write_synthetic_image(
            takeout / "day4_gps.jpg",
            seed_color=(30, 60, 110),
            datetime_original="2019:04:13 06:00:00",
            lat=35.6762,
            lon=139.6503,
        )

        # wait: max_gap_sec in infer_gps_trips is 36h; let's add an intermediate GPS anchor on day 2 morning
        # while keeping `day3_dslr` > 12h away from both day 2 morning and day 4 evening!
        _write_synthetic_image(
            takeout / "day2_morning_gps.jpg",
            seed_color=(25, 55, 105),
            datetime_original="2019:04:11 08:00:00",
            lat=35.6762,
            lon=139.6503,
        )
        sha_day2_night_dslr = _write_synthetic_image(
            takeout / "day2_night_dslr.jpg",
            seed_color=(35, 65, 115),
            datetime_original="2019:04:11 22:30:00",  # 14.5h after day2_morning_gps, 31.5h before day4_gps
            make="Sony",
        )

        ingest_takeout(db_conn, takeout_root=tmp_path, profile_path=profile_path)

        mid_row = get_asset(db_conn, sha_day2_night_dslr)
        assert mid_row is not None
        assert mid_row["tz_source"] == "trip"
        assert mid_row["timezone_name"] == "Asia/Tokyo"
        assert mid_row["taken_local_iso"] == "2019-04-11T22:30:00"
        assert str(mid_row["chapter_raw_id"]).startswith("trip_20190410_tokyo")
        _ = sha_mid_trip_no_gps


# ---------------------------------------------------------------------------
# 4. SHA-256 Deduplication, Idempotency, Burst Election, CLI & Read-Only Tree
# ---------------------------------------------------------------------------


class TestDeduplicationBurstsAndReadOnly:
    def test_deduplicates_across_year_and_album_folders_merges_tags_and_elects_sharpest_burst(
        self, tmp_path: Path, db_conn: sqlite3.Connection
    ) -> None:
        takeout = tmp_path / "Takeout" / "Google Photos"
        year_dir = takeout / "Photos from 2016"
        album_dir = takeout / "Spring in Saigon"
        profile_path = _write_test_profile(tmp_path / "profile.yaml")

        # Duplicate binary exported in year folder AND album folder with different people/favorited
        sha_dup = _write_synthetic_image(
            year_dir / "IMG_5001.jpg",
            seed_color=(100, 150, 200),
            datetime_original="2016:04:01 09:00:00",
        )
        album_dir.mkdir(parents=True, exist_ok=True)
        (album_dir / "IMG_5001.jpg").write_bytes((year_dir / "IMG_5001.jpg").read_bytes())

        _write_sidecar(
            year_dir / "IMG_5001.jpg.supplemental-metadata.json",
            title="IMG_5001.jpg",
            favorited=False,
            people=["Alex"],
        )
        _write_sidecar(
            album_dir / "IMG_5001.jpg.supplemental-metadata.json",
            title="IMG_5001.jpg",
            favorited=True,
            people=["Sam", "Riley"],
        )

        # 3-frame burst within 4 seconds: sharp checkerboard vs 2 blurry siblings
        sha_blur1 = _write_synthetic_image(
            year_dir / "BURST_001.jpg",
            seed_color=(30, 180, 90),
            checkerboard=True,
            blur_radius=2.5,
            datetime_original="2016:04:02 10:00:01",
        )
        sha_sharp = _write_synthetic_image(
            year_dir / "BURST_002.jpg",
            seed_color=(30, 180, 90),
            checkerboard=True,
            blur_radius=0.0,
            datetime_original="2016:04:02 10:00:02",
        )
        sha_blur2 = _write_synthetic_image(
            year_dir / "BURST_003.jpg",
            seed_color=(30, 180, 90),
            checkerboard=True,
            blur_radius=3.0,
            datetime_original="2016:04:02 10:00:04",
        )

        before_snap = _snapshot_tree(takeout)

        summary = ingest_takeout(
            db_conn,
            takeout_root=takeout,
            profile_path=profile_path,
        )
        assert summary.scanned_files == 5
        assert summary.unique_assets == 4
        assert summary.recorded_paths == 5

        dup_row = get_asset(db_conn, sha_dup)
        assert dup_row is not None
        assert dup_row["favorited"] == 1
        assert json.loads(dup_row["people_json"]) == ["Alex", "Riley", "Sam"]
        # Album duplicate MUST NOT form a fake burst with itself
        assert dup_row["burst_group_id"] is None
        assert dup_row["is_burst_primary"] == 1

        dup_paths = get_asset_paths(db_conn, sha_dup)
        assert [(p["rel_path"], p["album"]) for p in dup_paths] == [
            ("Photos from 2016/IMG_5001.jpg", None),
            ("Spring in Saigon/IMG_5001.jpg", "Spring in Saigon"),
        ]

        # Burst election: sharp frame wins `is_burst_primary == 1`
        r_b1 = get_asset(db_conn, sha_blur1)
        r_sh = get_asset(db_conn, sha_sharp)
        r_b2 = get_asset(db_conn, sha_blur2)
        assert r_b1 is not None and r_sh is not None and r_b2 is not None
        assert r_sh["burst_group_id"] is not None
        assert r_b1["burst_group_id"] == r_sh["burst_group_id"] == r_b2["burst_group_id"]
        assert r_sh["is_burst_primary"] == 1
        assert r_b1["is_burst_primary"] == 0
        assert r_b2["is_burst_primary"] == 0
        assert r_sh["sharpness_score"] > r_b1["sharpness_score"]

        # Read-only guarantee on takeout tree
        assert _snapshot_tree(takeout) == before_snap

    def test_idempotent_reingest_never_loosens_safety_or_youtube_flags_and_cli_creates_proxies(
        self, tmp_path: Path
    ) -> None:
        takeout = tmp_path / "takeout_sample" / "Photos from 2020"
        db_path = tmp_path / "state" / "archive.db"
        profile_path = _write_test_profile(tmp_path / "cfg" / "profile.yaml")
        proxies_dir = tmp_path / "proxies"

        sha_blocked = _write_synthetic_image(
            takeout / "bath.heic",
            fmt="HEIF",
            size=(800, 600),
            seed_color=(200, 120, 100),
            datetime_original="2020:08:01 18:00:00",
        )
        sha_swim = _write_synthetic_image(
            takeout / "beach.jpg",
            fmt="JPEG",
            size=(1024, 768),
            seed_color=(40, 140, 220),
            datetime_original="2020:08:02 14:00:00",
        )

        # Run via CLI entry point (verifying zero hardcoded paths)
        rc = ingest_cli_main(
            [
                "--takeout-root",
                str(tmp_path / "takeout_sample"),
                "--db",
                str(db_path),
                "--profile",
                str(profile_path),
                "--proxies-dir",
                str(proxies_dir),
            ]
        )
        assert rc == 0

        conn = connect_db(db_path)
        try:
            # Verify 512px max-edge proxies created (including from HEIC)
            for sha in (sha_blocked, sha_swim):
                row = get_asset(conn, sha)
                assert row is not None
                assert row["safety_status"] == "pending"
                assert row["cloud_blocked"] == 1
                proxy_p = Path(row["proxy_path"])
                assert proxy_p.is_file()
                with Image.open(proxy_p) as pimg:
                    assert max(pimg.size) == 512

            # Apply safety states & YouTube approval
            def scanner(item: SafetyScanInput) -> SafetySignals:
                if item.file_sha256 == sha_blocked:
                    return SafetySignals(bath_diaper_medical_score=0.95)
                return SafetySignals(swimwear_shirtless_score=0.85, nudity_score=0.01)

            run_safety_gate(conn, takeout_root=tmp_path / "takeout_sample", scanner=scanner)
            set_youtube_approved(conn, sha_swim, approved=True)

            # Re-ingest after adding an album copy with favorited=1 & people tags
            album = tmp_path / "takeout_sample" / "Summer Favorites"
            album.mkdir(parents=True)
            (album / "bath.heic").write_bytes((takeout / "bath.heic").read_bytes())
            _write_sidecar(
                album / "bath.heic.supplemental-metadata.json",
                title="bath.heic",
                favorited=True,
                people=["Riley"],
            )

            ingest_takeout(
                conn,
                takeout_root=tmp_path / "takeout_sample",
                profile_path=profile_path,
                proxies_dir=proxies_dir,
            )

            r_blk = get_asset(conn, sha_blocked)
            assert r_blk is not None
            assert r_blk["favorited"] == 1
            assert json.loads(r_blk["people_json"]) == ["Riley"]
            assert r_blk["safety_status"] == "blocked"
            assert r_blk["cloud_blocked"] == 1
            assert not is_cloud_upload_allowed(conn, sha_blocked)

            r_sw = get_asset(conn, sha_swim)
            assert r_sw is not None
            assert r_sw["safety_status"] == "clear"
            assert r_sw["cloud_blocked"] == 0
            assert r_sw["youtube_review"] == 1
            assert r_sw["youtube_approved"] == 1
            assert is_youtube_safe_allowed(conn, sha_swim)
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# 5. Fail-Closed Local Safety Gate & Static `safety_review.html` Human Override
# ---------------------------------------------------------------------------


class TestLocalSafetyGateAndReviewHtml:
    def test_swimwear_and_shirtless_kid_flags_route_to_borderline_not_permanent_autoblock(
        self,
    ) -> None:
        # 1. Explicit swimwear / shirtless_kid flags route to `borderline` (with youtube_review=True)
        for flag in ("swimwear", "shirtless_kid", "shirtless_child"):
            dec = classify_safety_signals(SafetySignals(flags=(flag,)))
            assert dec.safety_status == "borderline"
            assert dec.youtube_review is True

        # 2. High NudeNet exposure score (0.88) on a shirtless kid / swimwear photo (swimwear_score=0.80,
        #    explicit_nudity=False) routes to `borderline` instead of permanent `blocked` auto-block!
        dec_mitigated = classify_safety_signals(
            SafetySignals(
                nudity_score=0.88,
                explicit_nudity=False,
                swimwear_shirtless_score=0.80,
            )
        )
        assert dec_mitigated.safety_status == "borderline"
        assert dec_mitigated.youtube_review is True

        # 3. Same high NudeNet score WITHOUT swimwear context permanently auto-blocks
        dec_blocked = classify_safety_signals(
            SafetySignals(
                nudity_score=0.88,
                explicit_nudity=False,
                swimwear_shirtless_score=0.05,
            )
        )
        assert dec_blocked.safety_status == "blocked"

        # 4. Explicit nudity or bath/diaper/medical ALWAYS blocks even if swimwear_score is high
        dec_explicit = classify_safety_signals(
            SafetySignals(
                nudity_score=0.90,
                explicit_nudity=True,
                swimwear_shirtless_score=0.90,
            )
        )
        assert dec_explicit.safety_status == "blocked"

        # 5. Video frame aggregation: worst frame wins monotonically
        merged = merge_frame_decisions(
            [
                SafetyDecision(safety_status="clear", youtube_review=False),
                SafetyDecision(safety_status="borderline", youtube_review=True, reason="shirtless_kid"),
                SafetyDecision(safety_status="clear", youtube_review=False),
            ]
        )
        assert merged.safety_status == "borderline"
        assert merged.youtube_review is True

    def test_w2_t1_safety_matrix_fail_closed_errors_and_safety_review_html_override_flow(
        self, tmp_path: Path, db_conn: sqlite3.Connection
    ) -> None:
        """Full end-to-end W2-T1 safety matrix + static HTML review + human override test."""
        takeout = tmp_path / "Takeout" / "Photos from 2016"
        profile_path = _write_test_profile(tmp_path / "profile.yaml")

        # 5 bath/diaper/nudity/medical items (2 favorited with people tags)
        blocked_shas: list[str] = []
        for i in range(5):
            p = takeout / f"bath_{i}.jpg"
            sha = _write_synthetic_image(
                p,
                seed_color=(200 + i, 50, 50),
                datetime_original=f"2016:06:01 10:0{i}:00",
            )
            if i < 2:
                _write_sidecar(
                    takeout / f"bath_{i}.jpg.supplemental-metadata.json",
                    title=p.name,
                    favorited=True,
                    people=["Riley", 'Sam <script>alert("xss")</script>'],
                )
            blocked_shas.append(sha)

        # 3 unscanned / scanner-failure items (must fail closed as `pending`, `cloud_blocked=1`)
        pending_shas: list[str] = []
        for i in range(3):
            sha = _write_synthetic_image(
                takeout / f"pending_{i}.jpg",
                seed_color=(50, 200 + i, 50),
                datetime_original=f"2016:06:02 11:0{i}:00",
            )
            pending_shas.append(sha)

        # 3 borderline items (shirtless-kid flag + swimwear exposure + uncertain nudity, with XSS test name)
        borderline_shas: list[str] = []
        for i in range(3):
            p = takeout / f"shirtless_kid_{i}.jpg"
            sha = _write_synthetic_image(
                p,
                seed_color=(50, 50, 200 + i),
                datetime_original=f"2016:06:03 12:0{i}:00",
            )
            _write_sidecar(
                takeout / f"shirtless_kid_{i}.jpg.supplemental-metadata.json",
                title=p.name,
                favorited=(i == 0),
                people=['Kim "Pool" <img src=x onerror=alert(1)>'],
            )
            borderline_shas.append(sha)

        # 5 ordinary beach scenes with zero nudity signal (`clear`, `cloud_blocked=0`, `youtube_review=1`)
        beach_shas: list[str] = []
        for i in range(5):
            sha = _write_synthetic_image(
                takeout / f"ordinary_beach_{i}.jpg",
                seed_color=(100, 180, 220 + i),
                datetime_original=f"2016:06:04 15:0{i}:00",
            )
            beach_shas.append(sha)

        ingest_takeout(db_conn, takeout_root=tmp_path / "Takeout", profile_path=profile_path)

        # Right after ingest, EVERY asset must be fail-closed (`pending`, `cloud_blocked=1`)
        for sha in blocked_shas + pending_shas + borderline_shas + beach_shas:
            assert not is_cloud_upload_allowed(db_conn, sha)
            assert not is_youtube_safe_allowed(db_conn, sha)

        def mock_scanner(item: SafetyScanInput) -> SafetySignals | None:
            if item.file_sha256 in blocked_shas:
                return SafetySignals(bath_diaper_medical_score=0.92, explicit_nudity=True)
            if item.file_sha256 == pending_shas[0]:
                raise RuntimeError("Simulated detector crash -> must fail closed")
            if item.file_sha256 in pending_shas[1:]:
                return None  # Unscanned -> must fail closed
            if item.file_sha256 == borderline_shas[0]:
                return SafetySignals(flags=("shirtless_kid",))
            if item.file_sha256 == borderline_shas[1]:
                return SafetySignals(nudity_score=0.84, swimwear_shirtless_score=0.78)
            if item.file_sha256 == borderline_shas[2]:
                return SafetySignals(nudity_score=0.45)
            return SafetySignals(nudity_score=0.03, swimwear_shirtless_score=0.88)

        gate_summary = run_safety_gate(
            db_conn,
            takeout_root=tmp_path / "Takeout",
            scanner=mock_scanner,
        )
        assert gate_summary.blocked == 5
        assert gate_summary.borderline == 3
        assert gate_summary.cleared == 5
        assert gate_summary.failed_closed == 3

        # Verify W2-T1 cloud & YouTube upload guards prior to human review
        for sha in blocked_shas:
            row = get_asset(db_conn, sha)
            assert row is not None
            assert row["safety_status"] == "blocked"
            assert row["cloud_blocked"] == 1
            assert not is_cloud_upload_allowed(db_conn, sha)

        for sha in pending_shas:
            row = get_asset(db_conn, sha)
            assert row is not None
            assert row["safety_status"] == "pending"
            assert row["cloud_blocked"] == 1
            assert not is_cloud_upload_allowed(db_conn, sha)

        for sha in borderline_shas:
            row = get_asset(db_conn, sha)
            assert row is not None
            assert row["safety_status"] == "borderline"
            assert row["cloud_blocked"] == 1
            assert not is_cloud_upload_allowed(db_conn, sha)

        assert not is_cloud_upload_allowed(db_conn, "missing_sha256_not_in_db")

        for sha in beach_shas:
            row = get_asset(db_conn, sha)
            assert row is not None
            assert row["safety_status"] == "clear"
            assert row["cloud_blocked"] == 0
            assert row["youtube_review"] == 1
            assert row["youtube_approved"] == 0
            assert is_cloud_upload_allowed(db_conn, sha)
            assert not is_youtube_safe_allowed(db_conn, sha)

        # Render static `safety_review.html` via CLI and verify CSP, borderline cards & XSS escaping
        review_html_path = tmp_path / "safety_review.html"
        rc_html = safety_cli_main(
            [
                "render-html",
                "--db",
                str(tmp_path / "archive.db"),
                "--output",
                str(review_html_path),
                "--takeout-root",
                str(tmp_path / "Takeout"),
            ]
        )
        assert rc_html == 0
        html_text = review_html_path.read_text(encoding="utf-8")
        assert "default-src 'none'" in html_text
        for sha in borderline_shas:
            assert f'data-sha256="{sha}"' in html_text
        for sha in blocked_shas + pending_shas + beach_shas:
            assert f'data-sha256="{sha}"' not in html_text
        # XSS payload must be HTML-escaped, never raw executable tag
        assert "<img src=x onerror=alert(1)>" not in html_text
        assert "&lt;img src=x onerror=alert(1)&gt;" in html_text

        # Attempt to approve a permanently `blocked` asset in a batch MUST fail atomically
        bad_decisions = {
            "decisions": [
                {"file_sha256": borderline_shas[0], "approved": True, "youtube_review": True},
                {"file_sha256": blocked_shas[0], "approved": True},
            ]
        }
        with pytest.raises(ValueError, match="only 'borderline' items"):
            apply_safety_review_decisions(db_conn, bad_decisions)
        # Atomic rollback: borderline_shas[0] must still be unapproved borderline!
        assert get_asset(db_conn, borderline_shas[0])["cloud_blocked"] == 1  # type: ignore[index]

        # Approve 2 borderline items and permanently block 1 borderline item via CLI `apply-decisions`
        decisions_file = tmp_path / "safety_decisions.json"
        decisions_file.write_text(
            json.dumps(
                {
                    "decisions": [
                        {
                            "file_sha256": borderline_shas[0],
                            "approved": True,
                            "youtube_review": True,
                        },
                        {
                            "file_sha256": borderline_shas[1],
                            "approved": True,
                            "youtube_review": True,
                        },
                        {
                            "file_sha256": borderline_shas[2],
                            "approved": False,
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        rc_apply = safety_cli_main(
            [
                "apply-decisions",
                "--db",
                str(tmp_path / "archive.db"),
                "--decisions",
                str(decisions_file),
            ]
        )
        assert rc_apply == 0

        for sha in borderline_shas[:2]:
            row = get_asset(db_conn, sha)
            assert row is not None
            assert row["safety_status"] == "clear"
            assert row["safety_override_by_human"] == 1
            assert row["cloud_blocked"] == 0
            assert row["youtube_review"] == 1
            assert row["youtube_approved"] == 0
            assert is_cloud_upload_allowed(db_conn, sha)
            assert not is_youtube_safe_allowed(db_conn, sha)

        rejected_row = get_asset(db_conn, borderline_shas[2])
        assert rejected_row is not None
        assert rejected_row["safety_status"] == "blocked"
        assert rejected_row["safety_override_by_human"] == 0
        assert rejected_row["cloud_blocked"] == 1
        assert not is_cloud_upload_allowed(db_conn, borderline_shas[2])


def test_profile_config_validation_rejects_invalid_dates_and_unknown_timezones(
    tmp_path: Path,
) -> None:
    bad_tz = tmp_path / "bad_tz.yaml"
    bad_tz.write_text(
        yaml.safe_dump(
            {
                "home_locations": [
                    {
                        "label": "Mars",
                        "start_date": "2020-01-01",
                        "end_date": None,
                        "lat": 10.0,
                        "lon": 20.0,
                        "timezone": "Mars/Olympus_Mons",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(Exception):
        load_profile_config(bad_tz)

    inverted_trip = tmp_path / "inverted_trip.yaml"
    inverted_trip.write_text(
        yaml.safe_dump(
            {
                "home_locations": [],
                "trips": [
                    {
                        "label": "Backwards",
                        "start_date": "2020-05-10",
                        "end_date": "2020-05-01",
                        "timezone": "Europe/Ljubljana",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="precedes start_date"):
        load_profile_config(inverted_trip)


def test_counter_wrap_short_video_not_swallowed_and_album_live_photo_merges_and_vad_runs(
    tmp_path: Path, db_conn: sqlite3.Connection
) -> None:
    """Verify zero data loss on counter-wrapped IMG_0042, cross-folder Live Photo merge,
    dated home_locations transition (Saigon -> Vancouver), and VAD speech persistence.
    """
    takeout = tmp_path / "Takeout" / "Google Photos"
    album = takeout / "A_Kids_Album"  # Alphabetically precedes 'Photos from 2020'!
    year_2020 = takeout / "Photos from 2020"
    profile_path = _write_test_profile(tmp_path / "profile.yaml")

    # 1. Counter-wrapped same-stem collision inside one album:
    #    IMG_0042.JPG (from 2016 Saigon) and a 3.5s IMG_0042.MOV (from 2020 Vancouver)
    sha_2016_jpg = _write_synthetic_image(
        album / "IMG_0042.JPG",
        seed_color=(12, 88, 144),
    )
    _write_sidecar(
        album / "IMG_0042.JPG.supplemental-metadata.json",
        title="IMG_0042.JPG",
        timestamp=int(datetime(2016, 3, 15, 2, 0, 0, tzinfo=UTC).timestamp()),  # 09:00 Saigon
    )
    sha_2020_short_mov = _write_synthetic_video(album / "IMG_0042.MOV", "unrelated_2020_clip")
    _write_sidecar(
        album / "IMG_0042.MOV.supplemental-metadata.json",
        title="IMG_0042.MOV",
        timestamp=int(datetime(2020, 8, 10, 20, 0, 0, tzinfo=UTC).timestamp()),  # 13:00 Vancouver PDT
    )

    # 2. Live Photo exported WITHOUT `.MOV` in `A_Kids_Album` (visited first!) and WITH `.MOV`
    #    in `Photos from 2020` (visited second!)
    sha_live_dup = _write_synthetic_image(
        album / "IMG_7777.HEIC",
        fmt="HEIF",
        seed_color=(210, 90, 45),
        datetime_original="2020:09:01 15:00:00",
        offset_original="-07:00",
    )
    year_2020.mkdir(parents=True, exist_ok=True)
    (year_2020 / "IMG_7777.HEIC").write_bytes((album / "IMG_7777.HEIC").read_bytes())
    _write_synthetic_video(year_2020 / "IMG_7777.MOV", "live_7777_companion")

    # 3. Unpaired video sharing a 46-char prefix with a photo whose truncated sidecar names `.jpg`
    long_stem = "2020_09_15_vancouver_stanley_park_seawall_family_walk"
    sha_long_jpg = _write_synthetic_image(
        year_2020 / f"{long_stem}.jpg",
        seed_color=(40, 120, 60),
    )
    _write_sidecar(
        year_2020 / f"{long_stem[:46]}.json",
        title=f"{long_stem}.jpg",
        timestamp=int(datetime(2020, 9, 15, 18, 0, 0, tzinfo=UTC).timestamp()),
    )
    sha_long_mp4 = _write_synthetic_video(year_2020 / f"{long_stem}.mp4", "unpaired_seawall_mp4")

    def probe(vpath: Path) -> dict[str, Any]:
        if vpath.name == f"{long_stem}.mp4":
            return {
                "format": {
                    "duration": "12.0",
                    "tags": {"creation_time": "2020-09-16T01:00:00.000000Z"},
                },
                "streams": [
                    {"codec_type": "video", "r_frame_rate": "30/1", "avg_frame_rate": "30/1"}
                ],
            }
        return {
            "format": {"duration": "3.2", "tags": {}},
            "streams": [
                {"codec_type": "video", "r_frame_rate": "30/1", "avg_frame_rate": "30/1"}
            ],
        }

    summary = ingest_takeout(
        db_conn,
        takeout_root=takeout,
        profile_path=profile_path,
        ffprobe_runner=probe,
        vad_detector=lambda _p: [(250, 1800), (2100, 2950)],
    )
    assert summary.unique_assets == 5

    # Both IMG_0042 memories preserved independently with their respective home timezones!
    r_2016 = get_asset(db_conn, sha_2016_jpg)
    r_2020 = get_asset(db_conn, sha_2020_short_mov)
    assert r_2016 is not None and r_2020 is not None
    assert r_2016["media_type"] == "photo"
    assert r_2016["timezone_name"] == "Asia/Ho_Chi_Minh"
    assert r_2016["taken_local_iso"] == "2016-03-15T09:00:00"
    assert r_2020["media_type"] == "video"
    assert r_2020["timezone_name"] == "America/Vancouver"
    assert r_2020["taken_local_iso"] == "2020-08-10T13:00:00"
    assert json.loads(r_2020["vad_speech_json"]) == [[250, 1800], [2100, 2950]]

    # Cross-folder Live Photo upgraded to motion_photo with companion_video_path & both paths
    r_live = get_asset(db_conn, sha_live_dup)
    assert r_live is not None
    assert r_live["media_type"] == "motion_photo"
    assert r_live["companion_video_path"] == "Photos from 2020/IMG_7777.MOV"
    assert len(get_asset_paths(db_conn, sha_live_dup)) == 2
    assert json.loads(r_live["vad_speech_json"]) == [[250, 1800], [2100, 2950]]

    # Unpaired `.mp4` kept its own container timestamp (2020-09-15 18:00 PDT) rather than `.jpg` sidecar (11:00 PDT)
    assert get_asset(db_conn, sha_long_jpg)["taken_local_iso"] == "2020-09-15T11:00:00"  # type: ignore[index]
    assert get_asset(db_conn, sha_long_mp4)["taken_local_iso"] == "2020-09-15T18:00:00"  # type: ignore[index]


def test_safety_gate_blocks_path_traversal_outside_takeout_root(
    tmp_path: Path, db_conn: sqlite3.Connection
) -> None:
    takeout = tmp_path / "takeout"
    takeout.mkdir()
    outside = tmp_path / "outside_secret.jpg"
    _write_synthetic_image(outside, seed_color=(1, 2, 3))

    from src.db import upsert_asset_with_path

    upsert_asset_with_path(
        db_conn,
        file_sha256="sha_traversal",
        rel_path="../outside_secret.jpg",
        media_type="photo",
    )

    called = False

    def should_never_run(_item: SafetyScanInput) -> SafetySignals:
        nonlocal called
        called = True
        return SafetySignals()

    res = run_safety_gate(db_conn, takeout_root=takeout, scanner=should_never_run)
    assert not called
    assert res.failed_closed == 1
    row = get_asset(db_conn, "sha_traversal")
    assert row is not None
    assert row["safety_status"] == "pending"
    assert row["cloud_blocked"] == 1

