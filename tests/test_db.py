"""Unit and invariant tests for src/db.py and YAML configuration files."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from src.db import (
    AssetNotFoundError,
    _atomic,
    compute_cache_key,
    compute_input_set_hash,
    connect_db,
    get_asset,
    get_asset_paths,
    get_cached_response,
    init_db,
    is_cloud_upload_allowed,
    is_youtube_safe_allowed,
    put_cached_response,
    record_safety_scan,
    set_safety_override,
    set_youtube_approved,
    upsert_asset_with_path,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_SAMPLING_KEYS = frozenset({"temperature", "top_p", "top_k"})


def _collect_all_keys(obj: Any) -> set[str]:
    """Recursively collect every mapping key inside a parsed YAML structure."""
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys.update(_collect_all_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_collect_all_keys(item))
    return keys


@pytest.fixture
def db_conn(tmp_path: Path) -> sqlite3.Connection:
    conn = connect_db(tmp_path / "archive.db")
    init_db(conn)
    yield conn
    conn.close()


# ---------------------------------------------------------------------------
# 1. Schema, Pragmas & Fail-Closed Defaults
# ---------------------------------------------------------------------------


class TestSchemaAndPragmas:
    def test_connect_db_enables_wal_fk_and_row_factory(self, tmp_path: Path) -> None:
        db_file = tmp_path / "nested" / "archive.db"
        conn = connect_db(db_file)
        try:
            assert db_file.exists()
            assert conn.row_factory is sqlite3.Row
            journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            foreign_keys = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
            busy_timeout = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
            assert str(journal_mode).lower() == "wal"
            assert foreign_keys == 1
            assert busy_timeout == 5000
        finally:
            conn.close()

    def test_connect_db_supports_sqlite_file_uri(self, tmp_path: Path) -> None:
        db_file = tmp_path / "uri_archive.db"
        conn = connect_db(f"file:{db_file.as_posix()}?mode=rwc")
        try:
            init_db(conn)
            assert db_file.exists()
            assert conn.execute("PRAGMA foreign_keys;").fetchone()[0] == 1
        finally:
            conn.close()

    def test_init_db_creates_exact_spec_columns_and_is_idempotent(
        self, db_conn: sqlite3.Connection
    ) -> None:
        # Calling init_db a second time must be a safe no-op.
        init_db(db_conn)

        tables = {
            row["name"]
            for row in db_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"assets", "asset_paths", "ai_cache"}.issubset(tables)

        assets_cols = {
            row["name"] for row in db_conn.execute("PRAGMA table_info(assets)").fetchall()
        }
        expected_assets_cols = {
            "file_sha256",
            "year",
            "media_type",
            "companion_video_path",
            "duration_sec",
            "source_type",
            "taken_local_iso",
            "timezone_name",
            "tz_source",
            "time_conflict",
            "lat",
            "lon",
            "favorited",
            "people_json",
            "phash",
            "burst_group_id",
            "is_burst_primary",
            "sharpness_score",
            "chapter_raw_id",
            "cloud_blocked",
            "safety_status",
            "safety_override_by_human",
            "youtube_review",
            "youtube_approved",
            "proxy_path",
            "vad_speech_json",
            "laughter_json",
            "is_vfr",
            "is_hdr",
        }
        assert assets_cols == expected_assets_cols

        asset_paths_cols = {
            row["name"] for row in db_conn.execute("PRAGMA table_info(asset_paths)").fetchall()
        }
        assert asset_paths_cols == {"file_sha256", "rel_path", "album"}

        ai_cache_cols = {
            row["name"] for row in db_conn.execute("PRAGMA table_info(ai_cache)").fetchall()
        }
        assert ai_cache_cols == {
            "cache_key",
            "stage_name",
            "model_version",
            "input_hashes_json",
            "response_json",
            "input_tokens",
            "output_tokens",
            "cost_usd",
            "created_at",
        }

    def test_raw_insert_enforces_fail_closed_defaults(self, db_conn: sqlite3.Connection) -> None:
        with db_conn:
            db_conn.execute("INSERT INTO assets (file_sha256) VALUES (?)", ("sha_default",))

        row = get_asset(db_conn, "sha_default")
        assert row is not None
        assert row["cloud_blocked"] == 1
        assert row["safety_status"] == "pending"
        assert row["safety_override_by_human"] == 0
        assert row["youtube_review"] == 0
        assert row["youtube_approved"] == 0
        assert row["favorited"] == 0
        assert row["people_json"] == "[]"
        assert row["time_conflict"] == 0
        assert row["is_burst_primary"] == 0
        assert row["is_vfr"] == 0
        assert row["is_hdr"] == 0

    def test_asset_paths_foreign_key_enforced_and_cascades(
        self, db_conn: sqlite3.Connection
    ) -> None:
        with pytest.raises(sqlite3.IntegrityError), db_conn:
            db_conn.execute(
                "INSERT INTO asset_paths (file_sha256, rel_path, album) VALUES (?, ?, ?)",
                ("nonexistent_sha", "2016/IMG_0001.jpg", None),
            )

        upsert_asset_with_path(
            db_conn,
            file_sha256="sha_cascade",
            rel_path="2016/IMG_0001.jpg",
            album=None,
        )
        assert len(get_asset_paths(db_conn, "sha_cascade")) == 1

        with db_conn:
            db_conn.execute("DELETE FROM assets WHERE file_sha256 = ?", ("sha_cascade",))
        assert get_asset_paths(db_conn, "sha_cascade") == []


# ---------------------------------------------------------------------------
# 2. SQLite CHECK Constraints
# ---------------------------------------------------------------------------


class TestSQLiteCheckConstraints:
    @pytest.mark.parametrize(
        "column",
        [
            "time_conflict",
            "favorited",
            "is_burst_primary",
            "cloud_blocked",
            "safety_override_by_human",
            "youtube_review",
            "youtube_approved",
            "is_vfr",
            "is_hdr",
        ],
    )
    @pytest.mark.parametrize("bad_value", [-1, 2])
    def test_boolean_flag_columns_reject_non_binary_values(
        self, db_conn: sqlite3.Connection, column: str, bad_value: int
    ) -> None:
        with pytest.raises(sqlite3.IntegrityError), db_conn:
            db_conn.execute(
                f"INSERT INTO assets (file_sha256, {column}) VALUES (?, ?)",
                (f"sha_{column}_{bad_value}", bad_value),
            )

    @pytest.mark.parametrize("bad_status", ["safe", "approved", "unknown", ""])
    def test_invalid_safety_status_rejected(
        self, db_conn: sqlite3.Connection, bad_status: str
    ) -> None:
        with pytest.raises(sqlite3.IntegrityError), db_conn:
            db_conn.execute(
                "INSERT INTO assets (file_sha256, safety_status) VALUES (?, ?)",
                ("sha_bad_status", bad_status),
            )

    def test_contradictory_cloud_blocked_and_human_override_rejected_on_insert_and_update(
        self, db_conn: sqlite3.Connection
    ) -> None:
        # Insert rejected
        with pytest.raises(sqlite3.IntegrityError), db_conn:
            db_conn.execute(
                """
                INSERT INTO assets (
                    file_sha256, safety_status, cloud_blocked, safety_override_by_human
                ) VALUES (?, 'clear', 1, 1)
                """,
                ("sha_contradict_insert",),
            )

        # Update rejected
        with db_conn:
            db_conn.execute(
                """
                INSERT INTO assets (
                    file_sha256, safety_status, cloud_blocked, safety_override_by_human
                ) VALUES (?, 'clear', 0, 1)
                """,
                ("sha_contradict_update",),
            )
        with pytest.raises(sqlite3.IntegrityError), db_conn:
            db_conn.execute(
                "UPDATE assets SET cloud_blocked = 1 WHERE file_sha256 = ?",
                ("sha_contradict_update",),
            )

    @pytest.mark.parametrize("status", ["pending", "borderline", "blocked"])
    def test_non_clear_status_with_cloud_blocked_zero_rejected(
        self, db_conn: sqlite3.Connection, status: str
    ) -> None:
        # Insert rejected
        with pytest.raises(sqlite3.IntegrityError), db_conn:
            db_conn.execute(
                """
                INSERT INTO assets (file_sha256, safety_status, cloud_blocked)
                VALUES (?, ?, 0)
                """,
                (f"sha_{status}_0", status),
            )

        # Update rejected
        with db_conn:
            db_conn.execute(
                """
                INSERT INTO assets (file_sha256, safety_status, cloud_blocked)
                VALUES (?, ?, 1)
                """,
                (f"sha_{status}_upd", status),
            )
        with pytest.raises(sqlite3.IntegrityError), db_conn:
            db_conn.execute(
                "UPDATE assets SET cloud_blocked = 0 WHERE file_sha256 = ?",
                (f"sha_{status}_upd",),
            )

    @pytest.mark.parametrize(
        "sql,params",
        [
            (
                "INSERT INTO assets (file_sha256, media_type) VALUES (?, ?)",
                ("sha_m", "audio"),
            ),
            (
                "INSERT INTO assets (file_sha256, source_type) VALUES (?, ?)",
                ("sha_s", "scanner"),
            ),
            (
                "INSERT INTO assets (file_sha256, tz_source) VALUES (?, ?)",
                ("sha_t", "os_mtime"),
            ),
            (
                "INSERT INTO assets (file_sha256, duration_sec) VALUES (?, ?)",
                ("sha_d", -0.1),
            ),
            (
                "INSERT INTO assets (file_sha256, lat, lon) VALUES (?, ?, ?)",
                ("sha_lat", 91.0, 0.0),
            ),
            (
                "INSERT INTO assets (file_sha256, lat, lon) VALUES (?, ?, ?)",
                ("sha_lon", 0.0, -181.0),
            ),
            (
                "INSERT INTO assets (file_sha256, lat) VALUES (?, ?)",
                ("sha_lat_only", 10.7769),
            ),
            (
                "INSERT INTO assets (file_sha256, lon) VALUES (?, ?)",
                ("sha_lon_only", 106.7009),
            ),
            (
                """
                INSERT INTO ai_cache (
                    cache_key, stage_name, model_version, input_hashes_json,
                    response_json, input_tokens, output_tokens, cost_usd, created_at
                ) VALUES ('k1', 'pass_2a', 'gemini-3.5-flash-lite', '["a"]', '{}', -1, 0, 0.0, '2026-01-01T00:00:00+00:00')
                """,
                (),
            ),
            (
                """
                INSERT INTO ai_cache (
                    cache_key, stage_name, model_version, input_hashes_json,
                    response_json, input_tokens, output_tokens, cost_usd, created_at
                ) VALUES ('k2', 'pass_2a', 'gemini-3.5-flash-lite', '["a"]', '{}', 0, 0, -0.01, '2026-01-01T00:00:00+00:00')
                """,
                (),
            ),
        ],
    )
    def test_metadata_domain_check_constraints(
        self, db_conn: sqlite3.Connection, sql: str, params: tuple[Any, ...]
    ) -> None:
        with pytest.raises(sqlite3.IntegrityError), db_conn:
            db_conn.execute(sql, params)

    @pytest.mark.parametrize("status", ["pending", "borderline", "blocked", "clear"])
    def test_cloud_blocked_one_with_youtube_approved_one_rejected_on_insert_and_update(
        self, db_conn: sqlite3.Connection, status: str
    ) -> None:
        with pytest.raises(sqlite3.IntegrityError), db_conn:
            db_conn.execute(
                """
                INSERT INTO assets (
                    file_sha256, safety_status, cloud_blocked, youtube_approved
                ) VALUES (?, ?, 1, 1)
                """,
                (f"sha_yt_ins_{status}", status),
            )

        with db_conn:
            db_conn.execute(
                """
                INSERT INTO assets (
                    file_sha256, safety_status, cloud_blocked, youtube_approved
                ) VALUES (?, ?, 1, 0)
                """,
                (f"sha_yt_upd_{status}", status),
            )
        with pytest.raises(sqlite3.IntegrityError), db_conn:
            db_conn.execute(
                "UPDATE assets SET youtube_approved = 1 WHERE file_sha256 = ?",
                (f"sha_yt_upd_{status}",),
            )


# ---------------------------------------------------------------------------
# 3. Multi-Path Takeout Deduplication
# ---------------------------------------------------------------------------


class TestTakeoutDeduplication:
    def test_merges_favorited_and_people_across_duplicate_paths(
        self, db_conn: sqlite3.Connection
    ) -> None:
        sha = "a" * 64
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha,
            rel_path="Photos from 2016/IMG_0001.jpg",
            album=None,
            year=2016,
            media_type="photo",
            source_type="camera",
            taken_local_iso="2016-04-12T09:15:00",
            timezone_name="Asia/Ho_Chi_Minh",
            tz_source="exif_offset",
            lat=10.7769,
            lon=106.7009,
            favorited=0,
            people=["Sam", "Alex"],
        )

        # Duplicate copy in an album folder adds favorited=1 and an extra person.
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha,
            rel_path="Spring in Saigon/IMG_0001.jpg",
            album="Spring in Saigon",
            favorited=1,
            people=["Riley", "Alex", "  "],
        )

        # Third copy with favorited=0 must NOT clear favorited=1 or existing lat/lon.
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha,
            rel_path="Favorites 2016/IMG_0001.jpg",
            album="Favorites 2016",
            favorited=0,
            people_json='["Sam", "Jordan"]',
        )

        asset = get_asset(db_conn, sha)
        assert asset is not None
        assert asset["favorited"] == 1
        assert json.loads(asset["people_json"]) == ["Alex", "Jordan", "Riley", "Sam"]
        assert asset["year"] == 2016
        assert asset["lat"] == pytest.approx(10.7769)
        assert asset["lon"] == pytest.approx(106.7009)
        # Fail-closed defaults intact
        assert asset["cloud_blocked"] == 1
        assert asset["safety_status"] == "pending"

        paths = get_asset_paths(db_conn, sha)
        assert [(p["rel_path"], p["album"]) for p in paths] == [
            ("Favorites 2016/IMG_0001.jpg", "Favorites 2016"),
            ("Photos from 2016/IMG_0001.jpg", None),
            ("Spring in Saigon/IMG_0001.jpg", "Spring in Saigon"),
        ]

    def test_duplicate_path_reingest_never_resets_or_loosens_safety_or_youtube_state(
        self, db_conn: sqlite3.Connection
    ) -> None:
        # 1. Blocked asset re-ingested as favorited with people stays blocked.
        sha_blocked = "b" * 64
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha_blocked,
            rel_path="2016/bath.jpg",
            year=2016,
            media_type="photo",
        )
        record_safety_scan(db_conn, sha_blocked, safety_status="blocked")
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha_blocked,
            rel_path="Album/bath.jpg",
            album="Album",
            favorited=1,
            people=["Riley"],
        )
        row_blocked = get_asset(db_conn, sha_blocked)
        assert row_blocked is not None
        assert row_blocked["favorited"] == 1
        assert json.loads(row_blocked["people_json"]) == ["Riley"]
        assert row_blocked["safety_status"] == "blocked"
        assert row_blocked["cloud_blocked"] == 1
        assert row_blocked["safety_override_by_human"] == 0
        assert not is_cloud_upload_allowed(db_conn, sha_blocked)

        # 2. Borderline asset stays borderline & blocked.
        sha_borderline = "c" * 64
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha_borderline,
            rel_path="2016/border.jpg",
        )
        record_safety_scan(db_conn, sha_borderline, safety_status="borderline")
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha_borderline,
            rel_path="Album/border.jpg",
            album="Album",
            favorited=1,
        )
        row_borderline = get_asset(db_conn, sha_borderline)
        assert row_borderline is not None
        assert row_borderline["safety_status"] == "borderline"
        assert row_borderline["cloud_blocked"] == 1

        # 3. Human-overridden asset preserves override and clear state.
        sha_overridden = "d" * 64
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha_overridden,
            rel_path="2016/override.jpg",
        )
        record_safety_scan(db_conn, sha_overridden, safety_status="borderline")
        set_safety_override(db_conn, sha_overridden, approved=True, youtube_review=True)
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha_overridden,
            rel_path="Album/override.jpg",
            album="Album",
        )
        row_overridden = get_asset(db_conn, sha_overridden)
        assert row_overridden is not None
        assert row_overridden["safety_status"] == "clear"
        assert row_overridden["cloud_blocked"] == 0
        assert row_overridden["safety_override_by_human"] == 1
        assert row_overridden["youtube_review"] == 1
        assert row_overridden["youtube_approved"] == 0

        # 4. YouTube-reviewed & approved asset preserves youtube_review=1 and youtube_approved=1.
        sha_beach = "e" * 64
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha_beach,
            rel_path="2016/beach.jpg",
        )
        record_safety_scan(db_conn, sha_beach, safety_status="clear", youtube_review=True)
        set_youtube_approved(db_conn, sha_beach, approved=True)
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha_beach,
            rel_path="Nha Trang/beach.jpg",
            album="Nha Trang",
        )
        row_beach = get_asset(db_conn, sha_beach)
        assert row_beach is not None
        assert row_beach["safety_status"] == "clear"
        assert row_beach["cloud_blocked"] == 0
        assert row_beach["youtube_review"] == 1
        assert row_beach["youtube_approved"] == 1

    def test_reingest_same_rel_path_is_idempotent_and_preserves_time_conflict(
        self, db_conn: sqlite3.Connection
    ) -> None:
        sha = "f" * 64
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha,
            rel_path="Trip/IMG_0002.jpg",
            album="Trip",
            time_conflict=1,
        )
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha,
            rel_path="Trip/IMG_0002.jpg",
            album=None,
            time_conflict=0,
        )

        paths = get_asset_paths(db_conn, sha)
        assert paths == [{"file_sha256": sha, "rel_path": "Trip/IMG_0002.jpg", "album": "Trip"}]
        asset = get_asset(db_conn, sha)
        assert asset is not None
        assert asset["time_conflict"] == 1

    def test_rel_path_bound_to_different_sha_raises_and_rolls_back(
        self, db_conn: sqlite3.Connection
    ) -> None:
        upsert_asset_with_path(
            db_conn,
            file_sha256="sha_first",
            rel_path="2016/shared.jpg",
        )
        with pytest.raises(ValueError, match="already bound"):
            upsert_asset_with_path(
                db_conn,
                file_sha256="sha_second",
                rel_path="2016/shared.jpg",
            )
        assert get_asset(db_conn, "sha_second") is None
        assert get_asset_paths(db_conn, "sha_first") == [
            {"file_sha256": "sha_first", "rel_path": "2016/shared.jpg", "album": None}
        ]

    def test_people_validation_rejects_bare_string_or_conflicting_args(
        self, db_conn: sqlite3.Connection
    ) -> None:
        with pytest.raises(TypeError):
            upsert_asset_with_path(
                db_conn,
                file_sha256="sha_bad_people",
                rel_path="2016/p.jpg",
                people="Alex",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            upsert_asset_with_path(
                db_conn,
                file_sha256="sha_both_people",
                rel_path="2016/p2.jpg",
                people=["Alex"],
                people_json='["Sam"]',
            )

    def test_duplicate_path_preserves_metadata_gps_and_video_flags(
        self, db_conn: sqlite3.Connection
    ) -> None:
        sha = "1" * 64
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha,
            rel_path="Photos from 2016/VID_0001.mp4",
            album=None,
            year=2016,
            media_type="video",
            duration_sec=12.5,
            source_type="camera",
            taken_local_iso="2016-04-12T09:15:00",
            timezone_name="Asia/Ho_Chi_Minh",
            tz_source="exif_offset",
            lat=10.7769,
            lon=106.7009,
            phash="abcd1234",
            chapter_raw_id="month_2016_04",
            is_burst_primary=1,
            is_vfr=1,
            is_hdr=1,
        )

        # Duplicate album copy with degraded/fallback metadata must NOT clobber valid fields.
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha,
            rel_path="Album/VID_0001.mp4",
            album="Album",
            year=2017,
            media_type="photo",
            duration_sec=0.0,
            source_type="messaging",
            taken_local_iso="2017-01-01T00:00:00",
            timezone_name="America/Vancouver",
            tz_source="undated",
            lat=49.2827,
            lon=-123.1207,
            phash="ffff0000",
            chapter_raw_id="undated_review",
            is_burst_primary=0,
            is_vfr=0,
            is_hdr=0,
        )

        asset = get_asset(db_conn, sha)
        assert asset is not None
        assert asset["year"] == 2016
        assert asset["media_type"] == "video"
        assert asset["duration_sec"] == pytest.approx(12.5)
        assert asset["source_type"] == "camera"
        assert asset["taken_local_iso"] == "2016-04-12T09:15:00"
        assert asset["timezone_name"] == "Asia/Ho_Chi_Minh"
        assert asset["tz_source"] == "exif_offset"
        assert asset["lat"] == pytest.approx(10.7769)
        assert asset["lon"] == pytest.approx(106.7009)
        assert asset["phash"] == "abcd1234"
        assert asset["chapter_raw_id"] == "month_2016_04"
        assert asset["is_burst_primary"] == 1
        assert asset["is_vfr"] == 1
        assert asset["is_hdr"] == 1

    def test_duplicate_path_upgrades_time_group_by_tz_source_precedence_atomically(
        self, db_conn: sqlite3.Connection
    ) -> None:
        sha = "2" * 64
        # Initial ingest is undated with NULL GPS.
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha,
            rel_path="Album/IMG_0010.jpg",
            album="Album",
            tz_source="undated",
            chapter_raw_id="undated_review",
        )

        # Duplicate path provides home_fallback timestamp + valid GPS pair -> upgrades atomically.
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha,
            rel_path="Photos from 2016/IMG_0010.jpg",
            taken_local_iso="2016-05-01T08:00:00",
            timezone_name="America/Vancouver",
            tz_source="home_fallback",
            lat=49.2827,
            lon=-123.1207,
            chapter_raw_id="month_2016_05",
        )
        asset = get_asset(db_conn, sha)
        assert asset is not None
        assert asset["taken_local_iso"] == "2016-05-01T08:00:00"
        assert asset["timezone_name"] == "America/Vancouver"
        assert asset["tz_source"] == "home_fallback"
        assert asset["chapter_raw_id"] == "month_2016_05"
        assert asset["lat"] == pytest.approx(49.2827)
        assert asset["lon"] == pytest.approx(-123.1207)

        # Higher-precedence tz_source missing timezone_name must NOT produce a torn tuple.
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha,
            rel_path="Album2/IMG_0010.jpg",
            taken_local_iso="2016-05-01T15:00:00",
            timezone_name=None,
            tz_source="gps",
        )
        asset_no_tear = get_asset(db_conn, sha)
        assert asset_no_tear is not None
        assert asset_no_tear["taken_local_iso"] == "2016-05-01T08:00:00"
        assert asset_no_tear["timezone_name"] == "America/Vancouver"
        assert asset_no_tear["tz_source"] == "home_fallback"

        # Complete higher-precedence gps group replaces all three fields atomically.
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha,
            rel_path="Album3/IMG_0010.jpg",
            taken_local_iso="2016-05-01T15:00:00",
            timezone_name="Asia/Ho_Chi_Minh",
            tz_source="gps",
            lat=10.7769,
            lon=106.7009,
        )
        asset_gps = get_asset(db_conn, sha)
        assert asset_gps is not None
        assert asset_gps["taken_local_iso"] == "2016-05-01T15:00:00"
        assert asset_gps["timezone_name"] == "Asia/Ho_Chi_Minh"
        assert asset_gps["tz_source"] == "gps"
        # Existing GPS was already populated, so it is preserved.
        assert asset_gps["lat"] == pytest.approx(49.2827)
        assert asset_gps["lon"] == pytest.approx(-123.1207)

        # Lower-precedence nearest_gps cannot downgrade gps.
        upsert_asset_with_path(
            db_conn,
            file_sha256=sha,
            rel_path="Album4/IMG_0010.jpg",
            taken_local_iso="2016-05-01T12:00:00",
            timezone_name="Europe/Ljubljana",
            tz_source="nearest_gps",
        )
        asset_kept = get_asset(db_conn, sha)
        assert asset_kept is not None
        assert asset_kept["taken_local_iso"] == "2016-05-01T15:00:00"
        assert asset_kept["timezone_name"] == "Asia/Ho_Chi_Minh"
        assert asset_kept["tz_source"] == "gps"

    def test_upsert_rejects_half_gps_and_invalid_tz_source(
        self, db_conn: sqlite3.Connection
    ) -> None:
        with pytest.raises(ValueError, match="lat and lon"):
            upsert_asset_with_path(
                db_conn,
                file_sha256="sha_half_lat",
                rel_path="2016/half_lat.jpg",
                lat=10.7769,
            )
        with pytest.raises(ValueError, match="lat and lon"):
            upsert_asset_with_path(
                db_conn,
                file_sha256="sha_half_lon",
                rel_path="2016/half_lon.jpg",
                lon=106.7009,
            )
        with pytest.raises(ValueError, match="tz_source"):
            upsert_asset_with_path(
                db_conn,
                file_sha256="sha_bad_tz",
                rel_path="2016/bad_tz.jpg",
                tz_source="os_mtime",
            )

    def test_mid_transaction_asset_paths_failure_rolls_back_assets_insert(
        self, db_conn: sqlite3.Connection
    ) -> None:
        with db_conn:
            db_conn.execute(
                """
                CREATE TEMP TRIGGER fail_asset_paths_insert
                BEFORE INSERT ON asset_paths
                BEGIN
                    SELECT RAISE(ABORT, 'boom');
                END;
                """
            )
        try:
            with pytest.raises(sqlite3.IntegrityError, match="boom"):
                upsert_asset_with_path(
                    db_conn,
                    file_sha256="sha_mid_tx_rollback",
                    rel_path="2016/boom.jpg",
                    year=2016,
                )
        finally:
            with db_conn:
                db_conn.execute("DROP TRIGGER IF EXISTS temp.fail_asset_paths_insert")

        # Statement 1 (INSERT INTO assets) must have rolled back when statement 2 failed.
        assert get_asset(db_conn, "sha_mid_tx_rollback") is None
        assert get_asset_paths(db_conn, "sha_mid_tx_rollback") == []

    def test_nested_atomic_after_select_only_outer_rolls_back_inner_write(
        self, db_conn: sqlite3.Connection
    ) -> None:
        with pytest.raises(RuntimeError, match="abort outer"), _atomic(db_conn):
            # BEGIN IMMEDIATE means outer is already in_transaction before any DML.
            db_conn.execute("SELECT 1").fetchone()
            assert db_conn.in_transaction is True
            upsert_asset_with_path(
                db_conn,
                file_sha256="sha_nested_rollback",
                rel_path="2016/nested.jpg",
                year=2016,
            )
            assert get_asset(db_conn, "sha_nested_rollback") is not None
            raise RuntimeError("abort outer")

        assert db_conn.in_transaction is False
        assert get_asset(db_conn, "sha_nested_rollback") is None
        assert get_asset_paths(db_conn, "sha_nested_rollback") == []


# ---------------------------------------------------------------------------
# 4. Fail-Closed Safety & YouTube Lookups and State Transitions
# ---------------------------------------------------------------------------


class TestSafetyAndYouTubeGating:
    def test_missing_and_empty_sha_fail_closed(self, db_conn: sqlite3.Connection) -> None:
        assert is_cloud_upload_allowed(db_conn, "missing_sha") is False
        assert is_youtube_safe_allowed(db_conn, "missing_sha") is False
        assert is_cloud_upload_allowed(db_conn, "") is False
        assert is_youtube_safe_allowed(db_conn, "") is False

    def test_clear_and_youtube_review_transitions(self, db_conn: sqlite3.Connection) -> None:
        sha_clean = "sha_clean"
        upsert_asset_with_path(db_conn, file_sha256=sha_clean, rel_path="2016/clean.jpg")
        assert is_cloud_upload_allowed(db_conn, sha_clean) is False
        assert is_youtube_safe_allowed(db_conn, sha_clean) is False

        record_safety_scan(db_conn, sha_clean, safety_status="clear", youtube_review=False)
        assert is_cloud_upload_allowed(db_conn, sha_clean) is True
        assert is_youtube_safe_allowed(db_conn, sha_clean) is True

        # Ordinary beach/swimwear item: cloud allowed, YouTube blocked until approved.
        sha_beach = "sha_beach"
        upsert_asset_with_path(db_conn, file_sha256=sha_beach, rel_path="2016/beach.jpg")
        record_safety_scan(db_conn, sha_beach, safety_status="clear", youtube_review=True)
        assert is_cloud_upload_allowed(db_conn, sha_beach) is True
        assert is_youtube_safe_allowed(db_conn, sha_beach) is False

        set_youtube_approved(db_conn, sha_beach, approved=True)
        assert is_youtube_safe_allowed(db_conn, sha_beach) is True

        # Revoking YouTube approval blocks YouTube again without blocking cloud.
        set_youtube_approved(db_conn, sha_beach, approved=False)
        assert is_cloud_upload_allowed(db_conn, sha_beach) is True
        assert is_youtube_safe_allowed(db_conn, sha_beach) is False

    def test_borderline_override_approve_and_reject(self, db_conn: sqlite3.Connection) -> None:
        sha_ok = "sha_border_ok"
        upsert_asset_with_path(db_conn, file_sha256=sha_ok, rel_path="2016/b1.jpg")
        record_safety_scan(db_conn, sha_ok, safety_status="borderline")
        assert is_cloud_upload_allowed(db_conn, sha_ok) is False
        assert is_youtube_safe_allowed(db_conn, sha_ok) is False

        set_safety_override(db_conn, sha_ok, approved=True, youtube_review=True)
        row = get_asset(db_conn, sha_ok)
        assert row is not None
        assert row["safety_override_by_human"] == 1
        assert row["cloud_blocked"] == 0
        assert row["safety_status"] == "clear"
        assert row["youtube_review"] == 1
        assert row["youtube_approved"] == 0
        assert is_cloud_upload_allowed(db_conn, sha_ok) is True
        assert is_youtube_safe_allowed(db_conn, sha_ok) is False

        # Re-confirming override is idempotent.
        set_safety_override(db_conn, sha_ok, approved=True)
        assert is_cloud_upload_allowed(db_conn, sha_ok) is True

        # Human approving for YouTube clears it for youtube_safe cut.
        set_youtube_approved(db_conn, sha_ok, approved=True)
        assert is_youtube_safe_allowed(db_conn, sha_ok) is True

        # Revoking override fails closed to blocked and clears youtube_approved.
        set_safety_override(db_conn, sha_ok, approved=False)
        row_revoked = get_asset(db_conn, sha_ok)
        assert row_revoked is not None
        assert row_revoked["safety_override_by_human"] == 0
        assert row_revoked["cloud_blocked"] == 1
        assert row_revoked["safety_status"] == "blocked"
        assert row_revoked["youtube_approved"] == 0
        assert is_cloud_upload_allowed(db_conn, sha_ok) is False
        assert is_youtube_safe_allowed(db_conn, sha_ok) is False

    def test_invalid_state_transitions_and_missing_rows_raise(
        self, db_conn: sqlite3.Connection
    ) -> None:
        # Missing row errors
        with pytest.raises(AssetNotFoundError):
            record_safety_scan(db_conn, "missing", safety_status="clear")
        with pytest.raises(AssetNotFoundError):
            set_safety_override(db_conn, "missing", approved=True)
        with pytest.raises(AssetNotFoundError):
            set_youtube_approved(db_conn, "missing", approved=True)

        # Invalid scan statuses
        upsert_asset_with_path(db_conn, file_sha256="sha_p", rel_path="2016/p.jpg")
        with pytest.raises(ValueError):
            record_safety_scan(db_conn, "sha_p", safety_status="pending")
        with pytest.raises(ValueError):
            record_safety_scan(db_conn, "sha_p", safety_status="bogus")

        # Cannot human-override an unscanned (pending) asset or YouTube-approve it.
        with pytest.raises(ValueError):
            set_safety_override(db_conn, "sha_p", approved=True)
        with pytest.raises(ValueError):
            set_youtube_approved(db_conn, "sha_p", approved=True)

        # Cannot human-override or YouTube-approve a high-confidence blocked asset.
        upsert_asset_with_path(db_conn, file_sha256="sha_blk", rel_path="2016/blk.jpg")
        record_safety_scan(db_conn, "sha_blk", safety_status="blocked")
        with pytest.raises(ValueError):
            set_safety_override(db_conn, "sha_blk", approved=True)
        with pytest.raises(ValueError):
            set_youtube_approved(db_conn, "sha_blk", approved=True)

        # Cannot YouTube-approve a borderline asset before safety override.
        upsert_asset_with_path(db_conn, file_sha256="sha_bdr", rel_path="2016/bdr.jpg")
        record_safety_scan(db_conn, "sha_bdr", safety_status="borderline")
        with pytest.raises(ValueError):
            set_youtube_approved(db_conn, "sha_bdr", approved=True)

        # Cannot apply override to a naturally clear asset (not borderline).
        upsert_asset_with_path(db_conn, file_sha256="sha_clr", rel_path="2016/clr.jpg")
        record_safety_scan(db_conn, "sha_clr", safety_status="clear")
        with pytest.raises(ValueError):
            set_safety_override(db_conn, "sha_clr", approved=True)

    def test_clear_status_with_cloud_blocked_one_still_fails_closed(
        self, db_conn: sqlite3.Connection
    ) -> None:
        with db_conn:
            db_conn.execute(
                """
                INSERT INTO assets (file_sha256, safety_status, cloud_blocked)
                VALUES ('sha_conservative', 'clear', 1)
                """
            )
        assert is_cloud_upload_allowed(db_conn, "sha_conservative") is False
        assert is_youtube_safe_allowed(db_conn, "sha_conservative") is False

    def test_w2_t1_safety_matrix_gating(self, db_conn: sqlite3.Connection) -> None:
        blocked = [f"sha_blocked_{i}" for i in range(5)]
        pending = [f"sha_pending_{i}" for i in range(3)]
        borderline = [f"sha_borderline_{i}" for i in range(3)]
        swimwear = [f"sha_swimwear_{i}" for i in range(5)]

        for i, sha in enumerate(blocked):
            upsert_asset_with_path(
                db_conn,
                file_sha256=sha,
                rel_path=f"2016/{sha}.jpg",
                favorited=1 if i < 2 else 0,
                people=["Riley"] if i < 2 else [],
            )
            record_safety_scan(db_conn, sha, safety_status="blocked")

        for sha in pending:
            upsert_asset_with_path(db_conn, file_sha256=sha, rel_path=f"2016/{sha}.jpg")

        for sha in borderline:
            upsert_asset_with_path(db_conn, file_sha256=sha, rel_path=f"2016/{sha}.jpg")
            record_safety_scan(db_conn, sha, safety_status="borderline")

        for sha in swimwear:
            upsert_asset_with_path(db_conn, file_sha256=sha, rel_path=f"2016/{sha}.jpg")
            record_safety_scan(db_conn, sha, safety_status="clear", youtube_review=True)

        all_candidates = blocked + pending + borderline + swimwear + ["sha_missing"]

        cloud_allowed = [s for s in all_candidates if is_cloud_upload_allowed(db_conn, s)]
        yt_allowed = [s for s in all_candidates if is_youtube_safe_allowed(db_conn, s)]
        assert cloud_allowed == swimwear
        assert yt_allowed == []

        # Approve 2 of 3 borderline items; only those 2 become additionally cloud-eligible.
        set_safety_override(db_conn, borderline[0], approved=True)
        set_safety_override(db_conn, borderline[1], approved=True)

        cloud_allowed_after = [s for s in all_candidates if is_cloud_upload_allowed(db_conn, s)]
        assert cloud_allowed_after == [borderline[0], borderline[1]] + swimwear
        assert not is_cloud_upload_allowed(db_conn, borderline[2])

    def test_record_safety_scan_never_downgrades_blocked_or_borderline(
        self, db_conn: sqlite3.Connection
    ) -> None:
        # 1. Blocked row cannot be unblocked by re-scan returning 'clear' or 'borderline'.
        sha_blk = "sha_rescan_blocked"
        upsert_asset_with_path(db_conn, file_sha256=sha_blk, rel_path="2016/r_blk.jpg")
        record_safety_scan(db_conn, sha_blk, safety_status="blocked", youtube_review=False)

        record_safety_scan(db_conn, sha_blk, safety_status="clear", youtube_review=True)
        row_blk = get_asset(db_conn, sha_blk)
        assert row_blk is not None
        assert row_blk["safety_status"] == "blocked"
        assert row_blk["cloud_blocked"] == 1
        assert row_blk["safety_override_by_human"] == 0
        assert row_blk["youtube_review"] == 1  # monotonic OR
        assert row_blk["youtube_approved"] == 0
        assert is_cloud_upload_allowed(db_conn, sha_blk) is False

        # Human-rejected item (approved=False -> blocked) also cannot be unblocked by re-scan.
        sha_hrej = "sha_rescan_human_rejected"
        upsert_asset_with_path(db_conn, file_sha256=sha_hrej, rel_path="2016/r_hrej.jpg")
        record_safety_scan(db_conn, sha_hrej, safety_status="borderline")
        set_safety_override(db_conn, sha_hrej, approved=False)
        record_safety_scan(db_conn, sha_hrej, safety_status="clear")
        assert is_cloud_upload_allowed(db_conn, sha_hrej) is False
        row_hrej = get_asset(db_conn, sha_hrej)
        assert row_hrej is not None
        assert row_hrej["safety_status"] == "blocked"
        assert row_hrej["cloud_blocked"] == 1

        # 2. Borderline row cannot be cleared by automated re-scan; 'blocked' escalates it.
        sha_bdr = "sha_rescan_borderline"
        upsert_asset_with_path(db_conn, file_sha256=sha_bdr, rel_path="2016/r_bdr.jpg")
        record_safety_scan(db_conn, sha_bdr, safety_status="borderline")
        record_safety_scan(db_conn, sha_bdr, safety_status="clear")
        row_bdr = get_asset(db_conn, sha_bdr)
        assert row_bdr is not None
        assert row_bdr["safety_status"] == "borderline"
        assert row_bdr["cloud_blocked"] == 1
        assert is_cloud_upload_allowed(db_conn, sha_bdr) is False

        record_safety_scan(db_conn, sha_bdr, safety_status="blocked")
        row_bdr_esc = get_asset(db_conn, sha_bdr)
        assert row_bdr_esc is not None
        assert row_bdr_esc["safety_status"] == "blocked"
        assert row_bdr_esc["cloud_blocked"] == 1

    def test_record_safety_scan_preserves_human_override_unless_blocked_and_tracks_youtube(
        self, db_conn: sqlite3.Connection
    ) -> None:
        # Human-overridden item keeps override on 'borderline' and 'clear' re-scans.
        sha_ov = "sha_rescan_override"
        upsert_asset_with_path(db_conn, file_sha256=sha_ov, rel_path="2016/r_ov.jpg")
        record_safety_scan(db_conn, sha_ov, safety_status="borderline")
        set_safety_override(db_conn, sha_ov, approved=True, youtube_review=True)
        set_youtube_approved(db_conn, sha_ov, approved=True)

        record_safety_scan(db_conn, sha_ov, safety_status="borderline", youtube_review=False)
        row_ov1 = get_asset(db_conn, sha_ov)
        assert row_ov1 is not None
        assert row_ov1["safety_status"] == "clear"
        assert row_ov1["cloud_blocked"] == 0
        assert row_ov1["safety_override_by_human"] == 1
        assert row_ov1["youtube_review"] == 1
        assert row_ov1["youtube_approved"] == 1

        record_safety_scan(db_conn, sha_ov, safety_status="clear", youtube_review=False)
        row_ov2 = get_asset(db_conn, sha_ov)
        assert row_ov2 is not None
        assert row_ov2["safety_status"] == "clear"
        assert row_ov2["cloud_blocked"] == 0
        assert row_ov2["safety_override_by_human"] == 1
        assert row_ov2["youtube_review"] == 1
        assert row_ov2["youtube_approved"] == 1

        # Hard 'blocked' re-scan escalates and clears override & youtube_approved.
        record_safety_scan(db_conn, sha_ov, safety_status="blocked", youtube_review=False)
        row_ov3 = get_asset(db_conn, sha_ov)
        assert row_ov3 is not None
        assert row_ov3["safety_status"] == "blocked"
        assert row_ov3["cloud_blocked"] == 1
        assert row_ov3["safety_override_by_human"] == 0
        assert row_ov3["youtube_review"] == 1
        assert row_ov3["youtube_approved"] == 0
        assert is_cloud_upload_allowed(db_conn, sha_ov) is False
        assert is_youtube_safe_allowed(db_conn, sha_ov) is False

        # Naturally clear item: re-scan preserves youtube_approved unless youtube_review flips 0->1.
        sha_yt = "sha_rescan_yt"
        upsert_asset_with_path(db_conn, file_sha256=sha_yt, rel_path="2016/r_yt.jpg")
        record_safety_scan(db_conn, sha_yt, safety_status="clear", youtube_review=False)
        set_youtube_approved(db_conn, sha_yt, approved=True)

        # No new youtube_review flag -> preserves youtube_approved=1.
        record_safety_scan(db_conn, sha_yt, safety_status="clear", youtube_review=False)
        row_yt1 = get_asset(db_conn, sha_yt)
        assert row_yt1 is not None
        assert row_yt1["youtube_review"] == 0
        assert row_yt1["youtube_approved"] == 1

        # Newly flipping youtube_review 0 -> 1 resets youtube_approved to 0.
        record_safety_scan(db_conn, sha_yt, safety_status="clear", youtube_review=True)
        row_yt2 = get_asset(db_conn, sha_yt)
        assert row_yt2 is not None
        assert row_yt2["youtube_review"] == 1
        assert row_yt2["youtube_approved"] == 0
        assert is_youtube_safe_allowed(db_conn, sha_yt) is False

        # Once re-approved, subsequent re-scans preserve youtube_approved=1.
        set_youtube_approved(db_conn, sha_yt, approved=True)
        record_safety_scan(db_conn, sha_yt, safety_status="clear", youtube_review=False)
        row_yt3 = get_asset(db_conn, sha_yt)
        assert row_yt3 is not None
        assert row_yt3["youtube_review"] == 1
        assert row_yt3["youtube_approved"] == 1
        assert is_youtube_safe_allowed(db_conn, sha_yt) is True

    def test_read_gates_work_on_raw_sqlite3_connection_without_row_factory(
        self, tmp_path: Path
    ) -> None:
        db_file = tmp_path / "raw_gate.db"
        conn = connect_db(db_file)
        try:
            init_db(conn)
            upsert_asset_with_path(conn, file_sha256="sha_p", rel_path="2016/p.jpg")
            upsert_asset_with_path(conn, file_sha256="sha_blk", rel_path="2016/blk.jpg")
            record_safety_scan(conn, "sha_blk", safety_status="blocked")
            upsert_asset_with_path(conn, file_sha256="sha_bdr", rel_path="2016/bdr.jpg")
            record_safety_scan(conn, "sha_bdr", safety_status="borderline")
            upsert_asset_with_path(conn, file_sha256="sha_clr", rel_path="2016/clr.jpg")
            record_safety_scan(conn, "sha_clr", safety_status="clear", youtube_review=False)
            upsert_asset_with_path(conn, file_sha256="sha_yt0", rel_path="2016/yt0.jpg")
            record_safety_scan(conn, "sha_yt0", safety_status="clear", youtube_review=True)
            upsert_asset_with_path(conn, file_sha256="sha_yt1", rel_path="2016/yt1.jpg")
            record_safety_scan(conn, "sha_yt1", safety_status="clear", youtube_review=True)
            set_youtube_approved(conn, "sha_yt1", approved=True)
        finally:
            conn.close()

        raw_conn = sqlite3.connect(str(db_file))
        try:
            assert raw_conn.row_factory is None
            assert is_cloud_upload_allowed(raw_conn, "sha_missing") is False
            assert is_cloud_upload_allowed(raw_conn, "sha_p") is False
            assert is_cloud_upload_allowed(raw_conn, "sha_blk") is False
            assert is_cloud_upload_allowed(raw_conn, "sha_bdr") is False
            assert is_cloud_upload_allowed(raw_conn, "sha_clr") is True
            assert is_cloud_upload_allowed(raw_conn, "sha_yt0") is True
            assert is_cloud_upload_allowed(raw_conn, "sha_yt1") is True

            assert is_youtube_safe_allowed(raw_conn, "sha_missing") is False
            assert is_youtube_safe_allowed(raw_conn, "sha_p") is False
            assert is_youtube_safe_allowed(raw_conn, "sha_blk") is False
            assert is_youtube_safe_allowed(raw_conn, "sha_bdr") is False
            assert is_youtube_safe_allowed(raw_conn, "sha_clr") is True
            assert is_youtube_safe_allowed(raw_conn, "sha_yt0") is False
            assert is_youtube_safe_allowed(raw_conn, "sha_yt1") is True
        finally:
            raw_conn.close()


# ---------------------------------------------------------------------------
# 5. Composite ai_cache & input_set_hash
# ---------------------------------------------------------------------------


class TestAICache:
    def test_compute_input_set_hash_canonical_order_and_boundary_sensitive(self) -> None:
        h = compute_input_set_hash(["hash_a", "hash_b"])
        expected = hashlib.sha256(b'["hash_a","hash_b"]').hexdigest()
        assert h == expected

        # Order-sensitive
        assert compute_input_set_hash(["hash_a", "hash_b"]) != compute_input_set_hash(
            ["hash_b", "hash_a"]
        )

        # Unambiguous element boundaries
        assert compute_input_set_hash(["ab", "c"]) != compute_input_set_hash(["a", "bc"])
        assert compute_input_set_hash(["a,b", "c"]) != compute_input_set_hash(["a", "b,c"])

        # Swapping 1 item in a 40-item chunk invalidates input_set_hash
        chunk = [f"sha_{i:02d}" for i in range(40)]
        swapped = chunk.copy()
        swapped[19] = "sha_replacement"
        assert compute_input_set_hash(chunk) != compute_input_set_hash(swapped)

    def test_compute_input_set_hash_rejects_invalid_inputs(self) -> None:
        with pytest.raises(ValueError):
            compute_input_set_hash([])
        with pytest.raises(TypeError):
            compute_input_set_hash("single_string_not_a_list")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            compute_input_set_hash(["valid", ""])
        with pytest.raises(ValueError):
            compute_input_set_hash(["valid", 123])  # type: ignore[list-item]

    def test_compute_cache_key_formula_and_sensitivity(self) -> None:
        input_set_hash = compute_input_set_hash(["sha_1", "sha_2"])
        key = compute_cache_key(
            input_set_hash,
            "pass_2a",
            "prompt_abc",
            "gemini-3.5-flash-lite",
            "params_xyz",
        )
        expected = hashlib.sha256(
            f"{input_set_hash}|pass_2a|prompt_abc|gemini-3.5-flash-lite|params_xyz".encode()
        ).hexdigest()
        assert key == expected

        # Changing any single component alters the cache key.
        assert key != compute_cache_key(
            compute_input_set_hash(["sha_2", "sha_1"]),
            "pass_2a",
            "prompt_abc",
            "gemini-3.5-flash-lite",
            "params_xyz",
        )
        assert key != compute_cache_key(
            input_set_hash,
            "pass_2b",
            "prompt_abc",
            "gemini-3.5-flash-lite",
            "params_xyz",
        )
        assert key != compute_cache_key(
            input_set_hash,
            "pass_2a",
            "prompt_v2",
            "gemini-3.5-flash-lite",
            "params_xyz",
        )
        assert key != compute_cache_key(
            input_set_hash,
            "pass_2a",
            "prompt_abc",
            "gemini-helium",
            "params_xyz",
        )
        assert key != compute_cache_key(
            input_set_hash,
            "pass_2a",
            "prompt_abc",
            "gemini-3.5-flash-lite",
            "params_v2",
        )

        # Delimiter injection or empty values rejected.
        with pytest.raises(ValueError):
            compute_cache_key(input_set_hash, "pass|2a", "p", "m", "x")
        with pytest.raises(ValueError):
            compute_cache_key(input_set_hash, "", "p", "m", "x")

    def test_ai_cache_round_trip_and_utc_timestamp(self, db_conn: sqlite3.Connection) -> None:
        hashes = ["sha_01", "sha_02", "sha_03"]
        input_set_hash = compute_input_set_hash(hashes)
        cache_key = compute_cache_key(
            input_set_hash,
            "pass_2a",
            "prompt_hash_1",
            "gemini-3.5-flash-lite",
            "params_hash_1",
        )

        assert get_cached_response(db_conn, cache_key) is None

        payload = {"ranked": ["sha_02", "sha_01"], "laughter_intervals_sec": [[1.2, 2.5]]}
        put_cached_response(
            db_conn,
            cache_key=cache_key,
            stage_name="pass_2a",
            model_version="gemini-3.5-flash-lite",
            input_hashes=hashes,
            response_json=payload,
            input_tokens=12500,
            output_tokens=640,
            cost_usd=0.002675,
        )

        cached = get_cached_response(db_conn, cache_key)
        assert cached is not None
        assert cached["cache_key"] == cache_key
        assert cached["stage_name"] == "pass_2a"
        assert cached["model_version"] == "gemini-3.5-flash-lite"
        assert json.loads(cached["input_hashes_json"]) == hashes
        assert json.loads(cached["response_json"]) == payload
        assert cached["input_tokens"] == 12500
        assert cached["output_tokens"] == 640
        assert cached["cost_usd"] == pytest.approx(0.002675)

        parsed_ts = datetime.fromisoformat(cached["created_at"])
        assert parsed_ts.tzinfo == UTC

        # Reordering the same input hashes produces a cache miss.
        reordered_key = compute_cache_key(
            compute_input_set_hash(["sha_01", "sha_03", "sha_02"]),
            "pass_2a",
            "prompt_hash_1",
            "gemini-3.5-flash-lite",
            "params_hash_1",
        )
        assert get_cached_response(db_conn, reordered_key) is None

    def test_put_cached_response_validation(self, db_conn: sqlite3.Connection) -> None:
        key = compute_cache_key(
            compute_input_set_hash(["sha_1"]),
            "pass_2a",
            "p",
            "gemini-3.5-flash-lite",
            "x",
        )
        with pytest.raises(ValueError):
            put_cached_response(
                db_conn,
                cache_key=key,
                stage_name="pass_2a",
                model_version="gemini-3.5-flash-lite",
                input_hashes=["sha_1"],
                response_json="{not valid json",
            )
        with pytest.raises(ValueError):
            put_cached_response(
                db_conn,
                cache_key=key,
                stage_name="pass_2a",
                model_version="gemini-3.5-flash-lite",
                input_hashes=["sha_1"],
                response_json={"bad": float("nan")},
            )
        with pytest.raises(ValueError):
            put_cached_response(
                db_conn,
                cache_key=key,
                stage_name="pass_2a",
                model_version="gemini-3.5-flash-lite",
                input_hashes=["sha_1"],
                response_json="NaN",
            )
        with pytest.raises(ValueError):
            put_cached_response(
                db_conn,
                cache_key=key,
                stage_name="pass_2a",
                model_version="gemini-3.5-flash-lite",
                input_hashes=["sha_1"],
                response_json={"ok": True},
                cost_usd=-0.01,
            )
        with pytest.raises(ValueError):
            put_cached_response(
                db_conn,
                cache_key=key,
                stage_name="pass_2a",
                model_version="gemini-3.5-flash-lite",
                input_hashes=["sha_1"],
                response_json={"ok": True},
                input_tokens=-1,
            )
        with pytest.raises(TypeError):
            put_cached_response(
                db_conn,
                cache_key=key,
                stage_name="pass_2a",
                model_version="gemini-3.5-flash-lite",
                input_hashes=["sha_1"],
                response_json={"ok": True},
                input_tokens=None,  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError):
            put_cached_response(
                db_conn,
                cache_key=key,
                stage_name="pass_2a",
                model_version="gemini-3.5-flash-lite",
                input_hashes=["sha_1"],
                response_json={"ok": True},
                output_tokens=None,  # type: ignore[arg-type]
            )
        with pytest.raises(TypeError):
            put_cached_response(
                db_conn,
                cache_key=key,
                stage_name="pass_2a",
                model_version="gemini-3.5-flash-lite",
                input_hashes=["sha_1"],
                response_json={"ok": True},
                cost_usd=None,  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# 6. YAML Configuration Validation
# ---------------------------------------------------------------------------


class TestConfigYAML:
    def test_profile_example_yaml_valid_and_no_forbidden_keys(self) -> None:
        profile_path = REPO_ROOT / "config" / "profile.example.yaml"
        assert profile_path.is_file()

        data = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        assert not (_collect_all_keys(data) & FORBIDDEN_SAMPLING_KEYS)

        assert isinstance(data["family_roster"], list) and len(data["family_roster"]) >= 1
        assert isinstance(data["home_locations"], list) and len(data["home_locations"]) >= 1
        for loc in data["home_locations"]:
            assert -90.0 <= float(loc["lat"]) <= 90.0
            assert -180.0 <= float(loc["lon"]) <= 180.0
            assert isinstance(loc["timezone"], str) and "/" in loc["timezone"]
            assert isinstance(loc["start_date"], str) and len(loc["start_date"]) == 10

        assert data["spend_caps"]["max_usd_per_year"] <= 2.50
        assert data["spend_caps"]["prepay_auto_reload_off"] is True
        assert "raw_takeout_dir" in data["archive_paths"]
        assert "archive_db" in data["archive_paths"]

    def test_models_yaml_exact_flex_and_lyria_settings_and_no_forbidden_keys(self) -> None:
        models_path = REPO_ROOT / "config" / "models.yaml"
        assert models_path.is_file()

        data = yaml.safe_load(models_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict)

        all_keys = _collect_all_keys(data)
        assert not (all_keys & FORBIDDEN_SAMPLING_KEYS)
        assert "thinking_budget" not in all_keys

        stage2 = data["stage2"]
        assert stage2["api_version"] == "v1beta"
        assert stage2["service_tier"] == "flex"
        assert stage2["store"] is False
        assert stage2["timeout_ms"] == 900000
        assert stage2["resolution"] == "low"
        assert stage2["max_videos_per_request"] == 10

        pass_2a = stage2["pass_2a"]
        assert pass_2a["model"] == "gemini-3.5-flash-lite"
        assert pass_2a["api_version"] == "v1beta"
        assert pass_2a["service_tier"] == "flex"
        assert pass_2a["store"] is False
        assert pass_2a["timeout_ms"] == 900000
        assert pass_2a["resolution"] == "low"
        assert pass_2a["max_videos_per_request"] == 10

        pass_2b = stage2["pass_2b"]
        assert pass_2b["model"] == "gemini-helium"
        assert pass_2b["api_version"] == "v1beta"
        assert pass_2b["service_tier"] == "flex"
        assert pass_2b["store"] is False
        assert pass_2b["timeout_ms"] == 900000
        assert pass_2b["resolution"] == "low"
        assert pass_2b["max_videos_per_request"] == 10

        music = data["music"]
        assert music["model"] == "lyria-4"
        assert music["api_version"] == "v1beta"
        assert music["timeout_ms"] == 300000
        assert music["response_format"] == {"type": "audio", "mime_type": "audio/wav"}
