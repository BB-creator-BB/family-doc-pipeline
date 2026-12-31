"""Tests for Stage 4 Timeline Compiler (`src/timeline_compiler.py`) and Test W1-T2.

Verifies dual-cut 30 fps frame math, authoritative `archive.db` fail-closed safety gating,
zero-overlap `fade_to_black`/`cut` handling, `native_motion` play-then-hold bounds,
audio/video alignment (<= 1 ms), `local_master`-only compilation, and YouTube chapters export.
"""

from __future__ import annotations

import copy
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from src.db import (
    connect_db,
    init_db,
    record_safety_scan,
    set_youtube_approved,
    upsert_asset_with_path,
)
from src.schemas import (
    ClipCandidate,
    CutName,
    Resolution,
    Storyboard,
    TimelineManifest,
)
from src.timeline_compiler import (
    ResolvedAssetMedia,
    SafetyGateError,
    chapters_txt_filename,
    compile_all_cuts,
    compile_cut,
    format_timestamp_sec,
    format_youtube_chapters_txt,
    write_youtube_chapters_txt,
)

FIXTURE_15_PATH = Path(__file__).parent / "fixtures" / "sample_storyboard_15.json"


def _load_fixture_15_dict() -> dict[str, Any]:
    return json.loads(FIXTURE_15_PATH.read_text(encoding="utf-8"))


def _seed_db_for_storyboard(
    conn: sqlite3.Connection,
    storyboard: Storyboard,
    *,
    motion_duration_sec: float = 2.2,
) -> None:
    """Seed `archive.db` with safety states matching every asset in `storyboard`."""
    seen: set[str] = set()

    def _insert_candidate(candidate: ClipCandidate) -> None:
        if candidate.asset_id in seen:
            return
        seen.add(candidate.asset_id)

        duration_sec: float | None = None
        if candidate.media_type == "video":
            duration_sec = (candidate.end_sec or candidate.duration_sec) + 2.0
        elif candidate.media_type == "motion_photo":
            duration_sec = motion_duration_sec

        upsert_asset_with_path(
            conn,
            file_sha256=candidate.asset_id,
            rel_path=f"2016/{candidate.asset_id}.dat",
            year=storyboard.year,
            media_type=candidate.media_type,
            duration_sec=duration_sec,
        )

        if candidate.cloud_blocked:
            record_safety_scan(
                conn,
                candidate.asset_id,
                safety_status="blocked",
                youtube_review=candidate.youtube_review,
            )
        else:
            record_safety_scan(
                conn,
                candidate.asset_id,
                safety_status="clear",
                youtube_review=candidate.youtube_review,
            )
            if candidate.youtube_approved:
                set_youtube_approved(conn, candidate.asset_id, approved=True)

    for chapter in storyboard.chapters:
        for clip in chapter.clips:
            _insert_candidate(clip)
            if clip.youtube_safe_substitute is not None:
                _insert_candidate(clip.youtube_safe_substitute)
            for alt in clip.alternates:
                _insert_candidate(alt)


@pytest.fixture
def fixture_15_storyboard() -> Storyboard:
    return Storyboard.model_validate(_load_fixture_15_dict())


@pytest.fixture
def seeded_db(fixture_15_storyboard: Storyboard) -> sqlite3.Connection:
    conn = connect_db(":memory:")
    init_db(conn)
    _seed_db_for_storyboard(conn, fixture_15_storyboard)
    yield conn
    conn.close()


# ---------------------------------------------------------------------------
# Fixture Sanity
# ---------------------------------------------------------------------------


def test_sample_storyboard_15_fixture_validates_directly() -> None:
    raw = _load_fixture_15_dict()
    sb = Storyboard.model_validate(raw)

    assert sb.schema_version == "2.3"
    assert sb.fps == 30
    assert sb.cuts == ["local_master", "youtube_safe"]
    assert len(sb.chapters) == 3

    all_clips = [clip for ch in sb.chapters for clip in ch.clips]
    assert len(all_clips) == 15

    local_only_clips = [c for c in all_clips if c.export_scope == "local_only"]
    assert len(local_only_clips) == 1
    assert local_only_clips[0].slot_id == "ch01_004"
    assert local_only_clips[0].duration_sec == 4.0
    assert local_only_clips[0].youtube_safe_substitute is not None
    assert local_only_clips[0].youtube_safe_substitute.duration_sec == 6.5

    assert any(
        c.transition_out is not None and c.transition_out.type == "cross_dissolve"
        for c in all_clips
    )
    assert any(
        c.transition_out is not None and c.transition_out.type == "fade_to_black"
        for c in all_clips
    )
    assert any(c.treatment == "native_motion" for c in all_clips)
    assert sum(len(ch.voiceovers) for ch in sb.chapters) == 3
    assert len(sb.soundtrack) == 2


# ---------------------------------------------------------------------------
# Test W1-T2: Dual-Cut Frame Math, Downstream Shifts & <= 1 ms A/V Alignment
# ---------------------------------------------------------------------------


def test_w1_t2_dual_cut_frame_shift_chapter_shift_and_av_alignment(
    fixture_15_storyboard: Storyboard,
    seeded_db: sqlite3.Connection,
) -> None:
    manifests = compile_all_cuts(fixture_15_storyboard, seeded_db)

    assert set(manifests.keys()) == {"local_master", "youtube_safe"}
    lm = manifests["local_master"]
    yt = manifests["youtube_safe"]

    # Both manifests independently round-trip through Schema 2 Pydantic validation.
    TimelineManifest.model_validate(lm.model_dump(mode="python"))
    TimelineManifest.model_validate(yt.model_dump(mode="python"))

    assert lm.cut_name == "local_master"
    assert yt.cut_name == "youtube_safe"
    assert lm.master_audio_path == "generated/2016/audio/2016_local_master.wav"
    assert yt.master_audio_path == "generated/2016/audio/2016_youtube_safe.wav"

    # Exact +75 frame (+2.5s) total difference (4.0s -> 6.5s substitution at 30 fps).
    assert lm.total_frames == 2085
    assert yt.total_frames == 2160
    assert yt.total_frames - lm.total_frames == 75
    assert yt.total_duration_sec - lm.total_duration_sec == pytest.approx(2.5, abs=1e-6)

    # Zero leakage of local_only asset into youtube_safe; substitute appears in youtube_safe.
    lm_clip_map = {t.item_id: t for t in lm.visual_tracks if t.kind == "clip"}
    yt_clip_map = {t.item_id: t for t in yt.visual_tracks if t.kind == "clip"}
    assert lm_clip_map["ch01_004"].asset_id == "sha256_ch01_004_local_only_photo"
    assert lm_clip_map["ch01_004"].duration_frames == 120
    assert yt_clip_map["ch01_004"].asset_id == "sha256_ch01_004_yt_sub_video"
    assert yt_clip_map["ch01_004"].duration_frames == 195
    assert "sha256_ch01_004_local_only_photo" not in {
        t.asset_id for t in yt.visual_tracks if t.kind == "clip"
    }

    # Verify per-item frame alignment before, at, and after the substituted slot.
    assert len(lm.visual_tracks) == len(yt.visual_tracks) == 18  # 3 title cards + 15 clips
    seen_swap = False
    for lm_item, yt_item in zip(lm.visual_tracks, yt.visual_tracks, strict=True):
        assert lm_item.item_id == yt_item.item_id
        if lm_item.item_id == "ch01_004":
            assert yt_item.timeline_start_frame == lm_item.timeline_start_frame == 435
            assert yt_item.timeline_end_frame - lm_item.timeline_end_frame == 75
            seen_swap = True
        elif not seen_swap:
            assert yt_item.timeline_start_frame == lm_item.timeline_start_frame
            assert yt_item.timeline_end_frame == lm_item.timeline_end_frame
        else:
            assert yt_item.timeline_start_frame - lm_item.timeline_start_frame == 75
            assert yt_item.timeline_end_frame - lm_item.timeline_end_frame == 75

    # Verify downstream YouTube chapters shift by exact +75 frames (+2.5s) and floor-format.
    assert len(lm.youtube_chapters) == len(yt.youtube_chapters) == 3
    assert lm.youtube_chapters[0].start_frame == 0
    assert lm.youtube_chapters[0].timestamp_str == "00:00"
    assert yt.youtube_chapters[0].start_frame == 0
    assert yt.youtube_chapters[0].timestamp_str == "00:00"

    assert lm.youtube_chapters[1].start_frame == 690
    assert lm.youtube_chapters[1].timestamp_str == "00:23"
    assert yt.youtube_chapters[1].start_frame == 765
    assert yt.youtube_chapters[1].timestamp_str == "00:25"
    assert (yt.youtube_chapters[1].start_frame - lm.youtube_chapters[1].start_frame) / 30 == 2.5

    assert lm.youtube_chapters[2].start_frame == 1365
    assert lm.youtube_chapters[2].timestamp_str == "00:45"
    assert yt.youtube_chapters[2].start_frame == 1440
    assert yt.youtube_chapters[2].timestamp_str == "00:48"
    assert (yt.youtube_chapters[2].start_frame - lm.youtube_chapters[2].start_frame) / 30 == 2.5

    # Verify <= 1 ms audio/video alignment on EVERY clip_audio_event, including final clip
    # across cross-dissolves, plus muted_in_remotion=True and video source-span accuracy.
    for manifest in (lm, yt):
        visual_by_id = {t.item_id: t for t in manifest.visual_tracks}
        for track in manifest.visual_tracks:
            if track.kind == "clip":
                assert track.muted_in_remotion is True
                if track.media_type == "video":
                    assert track.source_in_sec is not None and track.source_out_sec is not None
                    span_frames = (track.source_out_sec - track.source_in_sec) * manifest.fps
                    assert abs(span_frames - track.duration_frames) <= 1.0

        audio_by_id = {ev.item_id: ev for ev in manifest.audio_plan.clip_audio_events}
        assert "ch03_005" in audio_by_id  # Final video clip across cross-dissolves
        for ev in manifest.audio_plan.clip_audio_events:
            visual = visual_by_id[ev.item_id]
            assert visual.kind == "clip"
            assert visual.media_type != "photo"
            assert ev.timeline_start_frame == visual.timeline_start_frame
            assert ev.timeline_end_frame == visual.timeline_end_frame
            assert abs(ev.timeline_start_sec - (visual.timeline_start_frame / manifest.fps)) <= 0.001
            assert abs(ev.timeline_end_sec - (visual.timeline_end_frame / manifest.fps)) <= 0.001

        # Final clip aligns cleanly with manifest end.
        final_visual = visual_by_id["ch03_005"]
        final_audio = audio_by_id["ch03_005"]
        assert final_visual.timeline_end_frame == manifest.total_frames
        assert final_audio.timeline_end_frame == manifest.total_frames
        assert abs(final_audio.timeline_end_sec - manifest.total_duration_sec) <= 0.001

    # Substituted ch01_004 is a photo in local_master (no clip audio) and a video in youtube_safe.
    lm_audio_ids = {ev.item_id for ev in lm.audio_plan.clip_audio_events}
    yt_audio_ids = {ev.item_id for ev in yt.audio_plan.clip_audio_events}
    assert "ch01_004" not in lm_audio_ids
    assert "ch01_004" in yt_audio_ids
    yt_sub_audio = next(
        ev for ev in yt.audio_plan.clip_audio_events if ev.item_id == "ch01_004"
    )
    assert yt_sub_audio.timeline_start_frame == 435
    assert yt_sub_audio.timeline_end_frame == 630
    assert yt_sub_audio.speech_or_laughter_timeline_sec == [(15.5, 18.7)]

    # Downstream clip ducking intervals shift by +2.5s in youtube_safe.
    lm_final_audio = next(
        ev for ev in lm.audio_plan.clip_audio_events if ev.item_id == "ch03_005"
    )
    yt_final_audio = next(
        ev for ev in yt.audio_plan.clip_audio_events if ev.item_id == "ch03_005"
    )
    assert lm_final_audio.speech_or_laughter_timeline_sec == [(64.5, 68.0)]
    assert yt_final_audio.speech_or_laughter_timeline_sec == [(67.0, 70.5)]

    # Downstream voiceover_events and music_events shift by exact +75 frames (+2.5s).
    lm_vos = {vo.vo_id: vo for vo in lm.audio_plan.voiceover_events}
    yt_vos = {vo.vo_id: vo for vo in yt.audio_plan.voiceover_events}
    assert lm_vos["vo_ch01_01"].timeline_start_frame == yt_vos["vo_ch01_01"].timeline_start_frame == 105
    assert yt_vos["vo_ch02_01"].timeline_start_frame - lm_vos["vo_ch02_01"].timeline_start_frame == 75
    assert yt_vos["vo_ch02_01"].timeline_end_frame - lm_vos["vo_ch02_01"].timeline_end_frame == 75
    assert yt_vos["vo_ch03_01"].timeline_start_frame - lm_vos["vo_ch03_01"].timeline_start_frame == 75
    assert yt_vos["vo_ch03_01"].timeline_end_frame - lm_vos["vo_ch03_01"].timeline_end_frame == 75

    lm_music = {m.track_id: m for m in lm.audio_plan.music_events}
    yt_music = {m.track_id: m for m in yt.audio_plan.music_events}
    assert lm_music["score_01"].timeline_start_frame == 0
    assert yt_music["score_01"].timeline_start_frame == 0
    assert yt_music["score_01"].timeline_end_frame - lm_music["score_01"].timeline_end_frame == 75
    assert yt_music["score_02"].timeline_start_frame - lm_music["score_02"].timeline_start_frame == 75
    assert yt_music["score_02"].timeline_end_frame - lm_music["score_02"].timeline_end_frame == 75
    assert yt_music["score_02"].timeline_end_frame == yt.total_frames


# ---------------------------------------------------------------------------
# Authoritative archive.db Safety Gate (Fail-Closed Hard Aborts)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mutation_name", "target_asset_id", "sql_statement"),
    [
        (
            "cloud_blocked_primary",
            "sha256_ch01_003_video",
            (
                "UPDATE assets SET cloud_blocked = 1, safety_status = 'blocked', "
                "youtube_approved = 0 WHERE file_sha256 = ?"
            ),
        ),
        (
            "pending_primary",
            "sha256_ch02_002_video",
            (
                "UPDATE assets SET cloud_blocked = 1, safety_status = 'pending', "
                "youtube_approved = 0 WHERE file_sha256 = ?"
            ),
        ),
        (
            "borderline_primary",
            "sha256_ch03_001_photo",
            (
                "UPDATE assets SET cloud_blocked = 1, safety_status = 'borderline', "
                "youtube_approved = 0 WHERE file_sha256 = ?"
            ),
        ),
        (
            "unapproved_youtube_review_primary",
            "sha256_ch02_001_beach_photo",
            (
                "UPDATE assets SET cloud_blocked = 0, safety_status = 'clear', "
                "youtube_review = 1, youtube_approved = 0 WHERE file_sha256 = ?"
            ),
        ),
        (
            "missing_row_primary",
            "sha256_ch03_005_video",
            "DELETE FROM assets WHERE file_sha256 = ?",
        ),
        (
            "cloud_blocked_substitute",
            "sha256_ch01_004_yt_sub_video",
            (
                "UPDATE assets SET cloud_blocked = 1, safety_status = 'blocked', "
                "youtube_approved = 0 WHERE file_sha256 = ?"
            ),
        ),
        (
            "unapproved_youtube_review_substitute",
            "sha256_ch01_004_yt_sub_video",
            (
                "UPDATE assets SET cloud_blocked = 0, safety_status = 'clear', "
                "youtube_review = 1, youtube_approved = 0 WHERE file_sha256 = ?"
            ),
        ),
        (
            "missing_row_substitute",
            "sha256_ch01_004_yt_sub_video",
            "DELETE FROM assets WHERE file_sha256 = ?",
        ),
    ],
)
def test_youtube_safe_aborts_on_archive_db_mismatch_while_local_master_succeeds(
    fixture_15_storyboard: Storyboard,
    seeded_db: sqlite3.Connection,
    mutation_name: str,
    target_asset_id: str,
    sql_statement: str,
) -> None:
    del mutation_name
    seeded_db.execute(sql_statement, (target_asset_id,))
    seeded_db.commit()

    # local_master never leaves the PC so it ignores archive.db safety state.
    local_manifest = compile_cut(fixture_15_storyboard, seeded_db, "local_master")
    assert local_manifest.total_frames == 2085

    # youtube_safe MUST abort hard with SafetyGateError naming the offending asset.
    with pytest.raises(SafetyGateError) as exc_info:
        compile_cut(fixture_15_storyboard, seeded_db, "youtube_safe")
    assert target_asset_id in str(exc_info.value)
    assert exc_info.value.asset_id == target_asset_id

    # compile_all_cuts also aborts hard when youtube_safe is in cuts.
    with pytest.raises(SafetyGateError):
        compile_all_cuts(fixture_15_storyboard, seeded_db)


def test_youtube_safe_requires_db_connection_and_works_with_raw_sqlite_conn(
    fixture_15_storyboard: Storyboard,
) -> None:
    # local_master compiles even when conn is None.
    local_manifest = compile_cut(fixture_15_storyboard, None, "local_master")
    assert local_manifest.total_frames == 2085

    # youtube_safe fails closed if conn is None.
    with pytest.raises(SafetyGateError, match="archive.db"):
        compile_cut(fixture_15_storyboard, None, "youtube_safe")

    # Raw sqlite3.connect (without row_factory = sqlite3.Row) works cleanly for both allow & block.
    raw_conn = sqlite3.connect(":memory:")
    try:
        init_db(raw_conn)
        # Seed via a Row-enabled helper would fail on raw_conn, so insert rows directly.
        all_candidates: list[ClipCandidate] = []
        for ch in fixture_15_storyboard.chapters:
            for clip in ch.clips:
                all_candidates.append(clip)
                if clip.youtube_safe_substitute is not None:
                    all_candidates.append(clip.youtube_safe_substitute)
        for cand in all_candidates:
            raw_conn.execute(
                """
                INSERT OR IGNORE INTO assets (
                    file_sha256, year, media_type, cloud_blocked, safety_status,
                    youtube_review, youtube_approved
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cand.asset_id,
                    2016,
                    cand.media_type,
                    1 if cand.cloud_blocked else 0,
                    "blocked" if cand.cloud_blocked else "clear",
                    1 if cand.youtube_review else 0,
                    1 if cand.youtube_approved else 0,
                ),
            )
        raw_conn.commit()

        yt_manifest = compile_cut(fixture_15_storyboard, raw_conn, "youtube_safe")
        assert yt_manifest.total_frames == 2160

        # Mutate to blocked and ensure diagnostic SafetyGateError still works without Row factory.
        raw_conn.execute(
            "UPDATE assets SET cloud_blocked = 1, safety_status = 'blocked', youtube_approved = 0 "
            "WHERE file_sha256 = ?",
            ("sha256_ch01_001_photo",),
        )
        raw_conn.commit()
        with pytest.raises(SafetyGateError, match="cloud_blocked=1"):
            compile_cut(fixture_15_storyboard, raw_conn, "youtube_safe")
    finally:
        raw_conn.close()


def test_youtube_safe_aborts_if_local_only_slot_has_no_substitute(
    seeded_db: sqlite3.Connection,
) -> None:
    raw = _load_fixture_15_dict()
    raw["cuts"] = ["local_master"]
    raw["chapters"][0]["clips"][3]["youtube_safe_substitute"] = None
    sb = Storyboard.model_validate(raw)

    # local_master compiles cleanly.
    lm = compile_cut(sb, seeded_db, "local_master")
    assert lm.total_frames == 2085

    # Explicit youtube_safe compile aborts hard with SafetyGateError.
    with pytest.raises(SafetyGateError, match="youtube_safe_substitute"):
        compile_cut(sb, seeded_db, "youtube_safe")


# ---------------------------------------------------------------------------
# Transition Overlap Math (`fade_to_black`, `cut`, `cross_dissolve`)
# ---------------------------------------------------------------------------


def test_fade_to_black_and_cut_have_zero_overlap(
    fixture_15_storyboard: Storyboard,
    seeded_db: sqlite3.Connection,
) -> None:
    manifest = compile_cut(fixture_15_storyboard, seeded_db, "local_master")
    tracks_by_id = {t.item_id: t for t in manifest.visual_tracks}

    # Chapter-boundary fade_to_black: ch01_005 -> ch_02_title has 0 overlap.
    ch01_005 = tracks_by_id["ch01_005"]
    ch02_title = tracks_by_id["ch_02_title"]
    assert ch01_005.transition_out is not None
    assert ch01_005.transition_out.type == "fade_to_black"
    assert ch01_005.transition_out.frames == 15
    assert ch02_title.timeline_start_frame == ch01_005.timeline_end_frame == 690
    assert ch02_title.transition_in is None

    # Mid-chapter fade_to_black: ch03_003 -> ch03_004 has 0 overlap.
    ch03_003 = tracks_by_id["ch03_003"]
    ch03_004 = tracks_by_id["ch03_004"]
    assert ch03_003.transition_out is not None
    assert ch03_003.transition_out.type == "fade_to_black"
    assert ch03_003.transition_out.frames == 15
    assert ch03_004.timeline_start_frame == ch03_003.timeline_end_frame == 1785
    assert ch03_004.transition_in is None

    # Cut transition: ch02_003 -> ch02_004 has 0 overlap and frames == 0.
    ch02_003 = tracks_by_id["ch02_003"]
    ch02_004 = tracks_by_id["ch02_004"]
    assert ch02_003.transition_out is not None
    assert ch02_003.transition_out.type == "cut"
    assert ch02_003.transition_out.frames == 0
    assert ch02_004.timeline_start_frame == ch02_003.timeline_end_frame == 1125
    assert ch02_004.transition_in is None

    # Cross-dissolve across chapter boundary: ch02_005 -> ch_03_title overlaps 15 frames.
    ch02_005 = tracks_by_id["ch02_005"]
    ch03_title = tracks_by_id["ch_03_title"]
    assert ch02_005.transition_out is not None
    assert ch02_005.transition_out.type == "cross_dissolve"
    assert ch02_005.transition_out.frames == 15
    assert ch03_title.timeline_start_frame == ch02_005.timeline_end_frame - 15 == 1365
    assert ch03_title.transition_in is not None
    assert ch03_title.transition_in.type == "cross_dissolve"
    assert ch03_title.transition_in.frames == 15


def test_fade_to_black_does_not_count_toward_three_way_overlap() -> None:
    """A 1.0s clip with incoming 0.6s cross_dissolve + outgoing 0.6s fade_to_black compiles."""
    sb = Storyboard.model_validate(
        {
            "schema_version": "2.3",
            "year": 2016,
            "status": "locked",
            "cuts": ["local_master"],
            "fps": 30,
            "target_duration_sec": 10.0,
            "chapters": [
                {
                    "chapter_id": "ch_01",
                    "title": "Test",
                    "title_card_sec": 0.0,
                    "approved": True,
                    "clips": [
                        {
                            "slot_id": "s1",
                            "asset_id": "a1",
                            "media_type": "photo",
                            "treatment": "ken_burns",
                            "duration_sec": 2.0,
                            "transition_out": {"type": "cross_dissolve", "duration_sec": 0.6},
                            "cloud_blocked": False,
                            "export_scope": "both",
                        },
                        {
                            "slot_id": "s2",
                            "asset_id": "a2",
                            "media_type": "photo",
                            "treatment": "ken_burns",
                            "duration_sec": 1.0,
                            "transition_out": {"type": "fade_to_black", "duration_sec": 0.6},
                            "cloud_blocked": False,
                            "export_scope": "both",
                        },
                        {
                            "slot_id": "s3",
                            "asset_id": "a3",
                            "media_type": "photo",
                            "treatment": "ken_burns",
                            "duration_sec": 2.0,
                            "transition_out": None,
                            "cloud_blocked": False,
                            "export_scope": "both",
                        },
                    ],
                }
            ],
        }
    )

    manifest = compile_cut(sb, None, "local_master")
    s1, s2, s3 = manifest.visual_tracks
    assert (s1.timeline_start_frame, s1.timeline_end_frame) == (0, 60)
    assert (s2.timeline_start_frame, s2.timeline_end_frame) == (42, 72)
    assert (s3.timeline_start_frame, s3.timeline_end_frame) == (72, 132)
    assert manifest.total_frames == 132
    assert manifest.youtube_chapters[0].start_frame == 0
    assert manifest.youtube_chapters[0].timestamp_str == "00:00"


# ---------------------------------------------------------------------------
# Native Motion Play-Then-Hold, Static Photo Exclusion & Video Trim Alignment
# ---------------------------------------------------------------------------


def test_native_motion_play_then_hold_bounds_and_clamping(
    fixture_15_storyboard: Storyboard,
    seeded_db: sqlite3.Connection,
) -> None:
    # Default resolver uses archive.db duration_sec (2.2s -> 66 frames < 120 slot frames).
    manifest = compile_cut(fixture_15_storyboard, seeded_db, "local_master")
    motion_item = next(t for t in manifest.visual_tracks if t.item_id == "ch01_002")
    assert motion_item.kind == "clip"
    assert motion_item.treatment == "native_motion"
    assert motion_item.motion_clip_path == (
        "generated/2016/normalized/sha256_ch01_002_motion_motion_30fps_sdr.mp4"
    )
    assert motion_item.motion_duration_frames == 66
    assert 1 <= motion_item.motion_duration_frames <= motion_item.duration_frames

    # motion_photo with treatment='ken_burns' must NOT populate motion_clip_path/frames.
    still_motion = next(t for t in manifest.visual_tracks if t.item_id == "ch02_003")
    assert still_motion.kind == "clip"
    assert still_motion.media_type == "motion_photo"
    assert still_motion.treatment == "ken_burns"
    assert still_motion.motion_clip_path is None
    assert still_motion.motion_duration_frames is None

    # Companion motion clip longer than slot clamps cleanly to duration_frames (120).
    def long_motion_resolver(
        candidate: ClipCandidate,
        year: int,
        cut_name: CutName,
    ) -> ResolvedAssetMedia:
        del cut_name
        if candidate.treatment == "native_motion":
            return ResolvedAssetMedia(
                asset_path=f"generated/{year}/stills/{candidate.asset_id}.jpg",
                layout="vertical_ambient_blur",
                motion_clip_path=f"generated/{year}/normalized/{candidate.asset_id}_motion.mp4",
                motion_duration_frames=240,  # Exceeds 120-frame slot
                has_audio=True,
            )
        return ResolvedAssetMedia(
            asset_path=f"generated/{year}/media/{candidate.asset_id}",
            layout="fullscreen",
        )

    clamped_manifest = compile_cut(
        fixture_15_storyboard,
        seeded_db,
        "local_master",
        asset_media_resolver=long_motion_resolver,
    )
    clamped_item = next(t for t in clamped_manifest.visual_tracks if t.item_id == "ch01_002")
    assert clamped_item.kind == "clip"
    assert clamped_item.layout == "vertical_ambient_blur"
    assert clamped_item.motion_duration_frames == clamped_item.duration_frames == 120

    # With has_audio=True on native_motion, a matching clip_audio_event is emitted.
    motion_audio = next(
        ev for ev in clamped_manifest.audio_plan.clip_audio_events if ev.item_id == "ch01_002"
    )
    assert motion_audio.timeline_start_frame == clamped_item.timeline_start_frame
    assert motion_audio.timeline_end_frame == clamped_item.timeline_end_frame
    assert motion_audio.audio_path == clamped_item.motion_clip_path

    # Explicit invalid motion_duration_frames <= 0 raises ValueError.
    def bad_motion_resolver(
        candidate: ClipCandidate,
        year: int,
        cut_name: CutName,
    ) -> ResolvedAssetMedia:
        del cut_name
        if candidate.treatment == "native_motion":
            return ResolvedAssetMedia(
                asset_path=f"generated/{year}/stills/{candidate.asset_id}.jpg",
                motion_clip_path=f"generated/{year}/normalized/{candidate.asset_id}_motion.mp4",
                motion_duration_frames=0,
            )
        return ResolvedAssetMedia(asset_path=f"generated/{year}/media/{candidate.asset_id}")

    with pytest.raises(ValueError, match="motion_duration_frames"):
        compile_cut(
            fixture_15_storyboard,
            seeded_db,
            "local_master",
            asset_media_resolver=bad_motion_resolver,
        )


def test_static_photos_are_always_omitted_from_clip_audio_events(
    fixture_15_storyboard: Storyboard,
    seeded_db: sqlite3.Connection,
) -> None:
    def noisy_resolver(
        candidate: ClipCandidate,
        year: int,
        cut_name: CutName,
    ) -> dict[str, Any]:
        del cut_name
        return {
            "asset_path": f"generated/{year}/media/{candidate.asset_id}",
            "motion_clip_path": (
                f"generated/{year}/normalized/{candidate.asset_id}_motion.mp4"
                if candidate.treatment == "native_motion"
                else None
            ),
            "motion_duration_sec": 2.0 if candidate.treatment == "native_motion" else None,
            "has_audio": True,  # Even if resolver claims audio, static photos stay excluded.
        }

    manifests = compile_all_cuts(
        fixture_15_storyboard,
        seeded_db,
        asset_media_resolver=noisy_resolver,
    )
    for manifest in manifests.values():
        photo_ids = {
            t.item_id
            for t in manifest.visual_tracks
            if t.kind == "clip" and t.media_type == "photo"
        }
        audio_ids = {ev.item_id for ev in manifest.audio_plan.clip_audio_events}
        assert photo_ids
        assert photo_ids.isdisjoint(audio_ids)


def test_video_source_span_reconciles_within_one_frame_and_voiceover_clamps() -> None:
    """Tests video end_sec-start_sec quantization, strict VO bounds (+1f rounding), and music path."""
    base_dict: dict[str, Any] = {
        "schema_version": "2.3",
        "year": 2016,
        "status": "locked",
        "cuts": ["local_master"],
        "fps": 30,
        "target_duration_sec": 5.0,
        "soundtrack": [
            {
                "track_id": "score_auto",
                "mood_prompt": "Soft guitar",
                "chapter_ids": ["ch_01"],
                "audio_path": None,
                "base_gain_db": -10.0,
                "crossfade_sec": 0.0,
            }
        ],
        "chapters": [
            {
                "chapter_id": "ch_01",
                "title": "Trim Edge",
                "title_card_sec": 0.0,
                "approved": True,
                "voiceovers": [
                    {
                        "vo_id": "vo_1f_round",
                        "audio_path": "context/exact_memo.m4a",
                        "anchor_slot_id": "v1",
                        "offset_sec": 1.0,
                        # round(4.033 * 30) == 121 -> 30 + 121 == 151 == total_frames + 1
                        "duration_sec": 4.033,
                    }
                ],
                "clips": [
                    {
                        "slot_id": "v1",
                        "asset_id": "sha_vid_edge",
                        "media_type": "video",
                        "treatment": "trim",
                        "start_sec": 10.0,
                        "end_sec": 15.0,
                        # Differs by 0.033s (would round to 151 if derived from duration_sec)
                        "duration_sec": 5.033,
                        "transition_out": None,
                        "cloud_blocked": False,
                        "export_scope": "both",
                        "ducking_intervals_sec": [[0.5, 5.033]],
                    }
                ],
            }
        ],
    }

    # (a) Video duration_frames quantizes directly from end_sec - start_sec (150, not 151)
    # and (d) 1-frame VO quantization rounding at total_frames succeeds cleanly.
    sb = Storyboard.model_validate(base_dict)
    manifest = compile_cut(sb, None, "local_master", resolution=Resolution(width=3840, height=2160))
    assert manifest.resolution == Resolution(width=3840, height=2160)
    clip = manifest.visual_tracks[0]
    assert clip.kind == "clip"
    assert clip.duration_frames == 150
    assert manifest.total_frames == 150
    assert abs((clip.source_out_sec - clip.source_in_sec) * 30 - clip.duration_frames) == 0.0

    vo = manifest.audio_plan.voiceover_events[0]
    assert vo.timeline_start_frame == 30
    assert vo.timeline_end_frame == manifest.total_frames == 150
    assert vo.timeline_end_sec == pytest.approx(5.0, abs=1e-6)

    # Music fallback path generated cleanly when soundtrack.audio_path is None.
    music = manifest.audio_plan.music_events[0]
    assert music.audio_path == "generated/2016/music/score_auto.wav"
    assert music.timeline_start_frame == 0
    assert music.timeline_end_frame == 150
    assert music.fade_in_sec == 0.0
    assert music.fade_out_sec == 0.0

    # (b) VO overrunning total_frames by >1 frame raises ValueError (no silent truncation).
    overrun_2f = copy.deepcopy(base_dict)
    overrun_2f["chapters"][0]["voiceovers"][0]["duration_sec"] = 4.067  # 30 + 122 = 152 > 151
    with pytest.raises(ValueError, match="exceeding total_frames"):
        compile_cut(Storyboard.model_validate(overrun_2f), None, "local_master")

    overrun_long = copy.deepcopy(base_dict)
    overrun_long["chapters"][0]["voiceovers"][0]["duration_sec"] = 20.0
    with pytest.raises(ValueError, match="exceeding total_frames"):
        compile_cut(Storyboard.model_validate(overrun_long), None, "local_master")

    # (c) vo_start_frame >= total_frames raises ValueError.
    vo_at_end = copy.deepcopy(base_dict)
    vo_at_end["chapters"][0]["voiceovers"][0]["offset_sec"] = 5.0  # frame 150 == total_frames
    vo_at_end["chapters"][0]["voiceovers"][0]["duration_sec"] = 1.0
    with pytest.raises(ValueError, match=">= total_frames"):
        compile_cut(Storyboard.model_validate(vo_at_end), None, "local_master")

    vo_past_end = copy.deepcopy(base_dict)
    vo_past_end["chapters"][0]["voiceovers"][0]["offset_sec"] = 6.5  # frame 195 > total_frames
    vo_past_end["chapters"][0]["voiceovers"][0]["duration_sec"] = 1.0
    with pytest.raises(ValueError, match=">= total_frames"):
        compile_cut(Storyboard.model_validate(vo_past_end), None, "local_master")


# ---------------------------------------------------------------------------
# local_master-Only Compilation & YouTube Chapters Export Formatting
# ---------------------------------------------------------------------------


def test_compile_all_cuts_local_master_only() -> None:
    raw = _load_fixture_15_dict()
    raw["cuts"] = ["local_master"]
    raw["chapters"][0]["clips"][3]["youtube_safe_substitute"] = None
    sb = Storyboard.model_validate(raw)

    # Empty DB (all rows missing) is fine because only local_master is compiled.
    conn = connect_db(":memory:")
    try:
        init_db(conn)
        manifests = compile_all_cuts(sb, conn)
        assert list(manifests.keys()) == ["local_master"]
        assert manifests["local_master"].cut_name == "local_master"
        assert manifests["local_master"].total_frames == 2085
    finally:
        conn.close()


def test_youtube_chapters_txt_formatting_and_file_export(
    fixture_15_storyboard: Storyboard,
    seeded_db: sqlite3.Connection,
    tmp_path: Path,
) -> None:
    manifests = compile_all_cuts(fixture_15_storyboard, seeded_db)
    lm = manifests["local_master"]
    yt = manifests["youtube_safe"]

    expected_lm_txt = (
        "00:00 Spring in Saigon\n"
        "00:23 Summer by the Coast\n"
        "00:45 Autumn in Vancouver\n"
    )
    expected_yt_txt = (
        "00:00 Spring in Saigon\n"
        "00:25 Summer by the Coast\n"
        "00:48 Autumn in Vancouver\n"
    )
    assert format_youtube_chapters_txt(lm) == expected_lm_txt
    assert format_youtube_chapters_txt(yt) == expected_yt_txt

    # Writing to a directory resolves canonical YYYY_{cut_name}_chapters.txt filename.
    assert chapters_txt_filename(lm) == "2016_local_master_chapters.txt"
    assert chapters_txt_filename(yt) == "2016_youtube_safe_chapters.txt"
    lm_written = write_youtube_chapters_txt(lm, tmp_path)
    assert lm_written == tmp_path / "2016_local_master_chapters.txt"
    assert lm_written.read_text(encoding="utf-8") == expected_lm_txt
    assert lm_written.read_bytes() == expected_lm_txt.encode("utf-8")

    # Writing to an explicit file path creates parent directories as needed.
    explicit_path = tmp_path / "exports" / "2016_youtube_safe_chapters.txt"
    yt_written = write_youtube_chapters_txt(yt, explicit_path)
    assert yt_written == explicit_path
    assert yt_written.read_text(encoding="utf-8") == expected_yt_txt
    assert yt_written.read_bytes() == expected_yt_txt.encode("utf-8")


def test_youtube_chapters_txt_formats_hour_plus_timestamps(tmp_path: Path) -> None:
    assert format_timestamp_sec(0) == "00:00"
    assert format_timestamp_sec(59) == "00:59"
    assert format_timestamp_sec(3599) == "59:59"
    assert format_timestamp_sec(3600) == "01:00:00"
    assert format_timestamp_sec(3725) == "01:02:05"

    # Build a manifest exceeding 1 hour to test HH:MM:SS chapter formatting end-to-end.
    sb = Storyboard.model_validate(
        {
            "schema_version": "2.3",
            "year": 2016,
            "status": "locked",
            "cuts": ["local_master"],
            "fps": 30,
            "target_duration_sec": 3800.0,
            "chapters": [
                {
                    "chapter_id": "ch_01",
                    "title": "Opening Hour",
                    "title_card_sec": 0.0,
                    "approved": True,
                    "clips": [
                        {
                            "slot_id": "c1",
                            "asset_id": "a1",
                            "media_type": "photo",
                            "treatment": "ken_burns",
                            "duration_sec": 3725.0,
                            "transition_out": None,
                            "cloud_blocked": False,
                            "export_scope": "both",
                        }
                    ],
                },
                {
                    "chapter_id": "ch_02",
                    "title": "Grand Finale",
                    "title_card_sec": 0.0,
                    "approved": True,
                    "clips": [
                        {
                            "slot_id": "c2",
                            "asset_id": "a2",
                            "media_type": "photo",
                            "treatment": "ken_burns",
                            "duration_sec": 10.0,
                            "transition_out": None,
                            "cloud_blocked": False,
                            "export_scope": "both",
                        }
                    ],
                },
            ],
        }
    )

    manifest = compile_cut(sb, None, "local_master")
    expected = "00:00 Opening Hour\n01:02:05 Grand Finale\n"
    assert format_youtube_chapters_txt(manifest) == expected
    out = write_youtube_chapters_txt(manifest, tmp_path / "2016_local_master_chapters.txt")
    assert out.read_text(encoding="utf-8") == expected


def test_compile_cut_rejects_mutated_invalid_storyboard_and_unknown_cut(
    fixture_15_storyboard: Storyboard,
    seeded_db: sqlite3.Connection,
) -> None:
    with pytest.raises(ValueError, match="cut_name"):
        compile_cut(fixture_15_storyboard, seeded_db, "invalid_cut")  # type: ignore[arg-type]

    # Mutating an already-validated Storyboard in place still gets caught on compile.
    mutated = copy.deepcopy(fixture_15_storyboard)
    mutated.chapters[0].clips[0].cloud_blocked = True
    mutated.chapters[0].clips[0].export_scope = "both"
    with pytest.raises(ValueError):
        compile_cut(mutated, seeded_db, "local_master")


# ---------------------------------------------------------------------------
# Review Regression & Edge-Case Coverage
# ---------------------------------------------------------------------------


def test_compile_cut_rejects_youtube_safe_when_absent_from_storyboard_cuts(
    seeded_db: sqlite3.Connection,
) -> None:
    # Case 1: cuts=["local_master"] even when local_only slot still carries a valid substitute.
    raw_with_sub = _load_fixture_15_dict()
    raw_with_sub["cuts"] = ["local_master"]
    sb_with_sub = Storyboard.model_validate(raw_with_sub)

    assert compile_cut(sb_with_sub, seeded_db, "local_master").total_frames == 2085
    with pytest.raises(SafetyGateError, match="storyboard.cuts") as exc_with_sub:
        compile_cut(sb_with_sub, seeded_db, "youtube_safe")
    assert exc_with_sub.value.slot_id == "<storyboard>"
    assert exc_with_sub.value.asset_id is None

    # Case 2: cuts=["local_master"] when every single clip has export_scope="both" and is DB-clean.
    raw_all_clean = _load_fixture_15_dict()
    raw_all_clean["cuts"] = ["local_master"]
    raw_all_clean["chapters"][0]["clips"].pop(3)  # Remove local_only ch01_004
    sb_all_clean = Storyboard.model_validate(raw_all_clean)

    with pytest.raises(SafetyGateError, match="storyboard.cuts") as exc_clean:
        compile_cut(sb_all_clean, seeded_db, "youtube_safe")
    assert len(exc_clean.value.violations) == 1
    assert exc_clean.value.violations[0].slot_id == "<storyboard>"


def test_non_contiguous_soundtrack_chapter_ids_emit_separate_runs(
    seeded_db: sqlite3.Connection,
) -> None:
    raw = _load_fixture_15_dict()
    raw["soundtrack"] = [
        {
            "track_id": "score_reprise",
            "mood_prompt": "Warm acoustic theme reprised in finale",
            "chapter_ids": ["ch_03", "ch_01", "ch_01"],  # Unsorted + duplicate + non-contiguous
            "audio_path": "generated/2016/music/score_01.wav",
            "base_gain_db": -8.0,
            "crossfade_sec": 2.0,
        },
        {
            "track_id": "score_middle",
            "mood_prompt": "Bright coastal piano",
            "chapter_ids": ["ch_02"],
            "audio_path": "generated/2016/music/score_02.wav",
            "base_gain_db": -9.0,
            "crossfade_sec": 2.0,
        },
    ]

    manifest = compile_cut(Storyboard.model_validate(raw), seeded_db, "local_master")
    events = manifest.audio_plan.music_events
    assert len(events) == 3

    reprise_1, reprise_2, middle = events
    assert reprise_1.track_id == "score_reprise"
    assert (reprise_1.timeline_start_frame, reprise_1.timeline_end_frame) == (0, 690)
    assert (reprise_1.fade_in_sec, reprise_1.fade_out_sec) == (1.0, 2.0)

    assert reprise_2.track_id == "score_reprise"
    assert (reprise_2.timeline_start_frame, reprise_2.timeline_end_frame) == (1365, 2085)
    assert (reprise_2.fade_in_sec, reprise_2.fade_out_sec) == (2.0, 1.5)

    assert middle.track_id == "score_middle"
    assert (middle.timeline_start_frame, middle.timeline_end_frame) == (690, 1380)
    assert (middle.fade_in_sec, middle.fade_out_sec) == (2.0, 2.0)

    # Interior of ch_02 (frames 690..1365) is never covered by score_reprise.
    for ev in (reprise_1, reprise_2):
        assert ev.timeline_end_frame <= 690 or ev.timeline_start_frame >= 1365


def test_native_motion_custom_resolver_inherits_db_duration_and_clamps_ducking(
    seeded_db: sqlite3.Connection,
) -> None:
    # Set motion_photo duration_sec in archive.db to 1.4s (42 frames at 30 fps).
    seeded_db.execute(
        "UPDATE assets SET duration_sec = 1.4 WHERE file_sha256 = ?",
        ("sha256_ch01_002_motion",),
    )
    seeded_db.commit()

    raw = _load_fixture_15_dict()
    # ch01_002 is a 4.0s (120-frame) native_motion slot starting at frame 195 (6.5s).
    # Active motion audio runs [6.5s, 7.9s]; [1.4, 3.9] starts at 7.9s (during hold still).
    raw["chapters"][0]["clips"][1]["ducking_intervals_sec"] = [[0.5, 3.8], [1.4, 3.9]]
    sb = Storyboard.model_validate(raw)

    def portrait_layout_resolver(
        candidate: ClipCandidate,
        year: int,
        cut_name: CutName,
    ) -> ResolvedAssetMedia:
        del cut_name
        if candidate.media_type == "motion_photo" and candidate.treatment == "native_motion":
            return ResolvedAssetMedia(
                asset_path=f"generated/{year}/stills/{candidate.asset_id}.jpg",
                layout="vertical_ambient_blur",
                motion_clip_path=f"generated/{year}/normalized/{candidate.asset_id}_motion.mp4",
            )
        return ResolvedAssetMedia(asset_path=f"generated/{year}/media/{candidate.asset_id}")

    manifest = compile_cut(
        sb,
        seeded_db,
        "local_master",
        asset_media_resolver=portrait_layout_resolver,
    )
    visual = next(t for t in manifest.visual_tracks if t.item_id == "ch01_002")
    assert visual.kind == "clip"
    assert visual.layout == "vertical_ambient_blur"
    assert visual.motion_duration_frames == 42

    audio = next(e for e in manifest.audio_plan.clip_audio_events if e.item_id == "ch01_002")
    assert (audio.source_in_sec, audio.source_out_sec) == (0.0, 1.4)
    assert (audio.timeline_start_sec, audio.timeline_end_sec) == (6.5, 10.5)
    assert audio.speech_or_laughter_timeline_sec == [(7.0, 7.9)]

    # Very short motion audio (6 frames == 0.2s) bounds fade_in/out to half of active audio (0.1s).
    def brief_motion_resolver(
        candidate: ClipCandidate,
        year: int,
        cut_name: CutName,
    ) -> ResolvedAssetMedia:
        del cut_name
        if candidate.treatment == "native_motion":
            return ResolvedAssetMedia(
                asset_path=f"generated/{year}/stills/{candidate.asset_id}.jpg",
                motion_clip_path=f"generated/{year}/normalized/{candidate.asset_id}_motion.mp4",
                motion_duration_frames=6,
                has_audio=True,
            )
        return ResolvedAssetMedia(asset_path=f"generated/{year}/media/{candidate.asset_id}")

    brief_manifest = compile_cut(
        sb,
        seeded_db,
        "local_master",
        asset_media_resolver=brief_motion_resolver,
    )
    brief_audio = next(
        e for e in brief_manifest.audio_plan.clip_audio_events if e.item_id == "ch01_002"
    )
    assert brief_audio.fade_in_sec == pytest.approx(0.1, abs=1e-6)
    assert brief_audio.fade_out_sec == pytest.approx(0.1, abs=1e-6)
    assert brief_audio.speech_or_laughter_timeline_sec == []


def test_native_motion_missing_motion_clip_path_raises(
    fixture_15_storyboard: Storyboard,
    seeded_db: sqlite3.Connection,
) -> None:
    def missing_motion_path_resolver(
        candidate: ClipCandidate,
        year: int,
        cut_name: CutName,
    ) -> ResolvedAssetMedia:
        del cut_name
        return ResolvedAssetMedia(
            asset_path=f"generated/{year}/stills/{candidate.asset_id}.jpg",
            motion_clip_path=None,
        )

    with pytest.raises(ValueError, match="motion_clip_path"):
        compile_cut(
            fixture_15_storyboard,
            seeded_db,
            "local_master",
            asset_media_resolver=missing_motion_path_resolver,
        )


def test_cross_chapter_cross_dissolve_into_zero_title_card_chapter() -> None:
    sb = Storyboard.model_validate(
        {
            "schema_version": "2.3",
            "year": 2016,
            "status": "locked",
            "cuts": ["local_master"],
            "fps": 30,
            "target_duration_sec": 10.0,
            "chapters": [
                {
                    "chapter_id": "ch_01",
                    "title": "Part One",
                    "title_card_sec": 0.0,
                    "approved": True,
                    "clips": [
                        {
                            "slot_id": "ch01_001",
                            "asset_id": "asset_1",
                            "media_type": "photo",
                            "treatment": "ken_burns",
                            "duration_sec": 4.0,
                            "transition_out": {"type": "cross_dissolve", "duration_sec": 0.5},
                            "cloud_blocked": False,
                            "export_scope": "both",
                        }
                    ],
                },
                {
                    "chapter_id": "ch_02",
                    "title": "Part Two",
                    "title_card_sec": 0.0,
                    "approved": True,
                    "clips": [
                        {
                            "slot_id": "ch02_001",
                            "asset_id": "asset_2",
                            "media_type": "photo",
                            "treatment": "ken_burns",
                            "duration_sec": 4.0,
                            "transition_out": None,
                            "cloud_blocked": False,
                            "export_scope": "both",
                        }
                    ],
                },
            ],
        }
    )

    manifest = compile_cut(sb, None, "local_master")
    assert [t.item_id for t in manifest.visual_tracks] == ["ch01_001", "ch02_001"]
    first, second = manifest.visual_tracks
    assert (first.timeline_start_frame, first.timeline_end_frame) == (0, 120)
    assert (second.timeline_start_frame, second.timeline_end_frame) == (105, 225)
    assert second.transition_in is not None
    assert second.transition_in.type == "cross_dissolve"
    assert second.transition_in.frames == 15
    assert manifest.total_frames == 225
    assert manifest.youtube_chapters[1].chapter_id == "ch_02"
    assert manifest.youtube_chapters[1].start_frame == 105
    assert manifest.youtube_chapters[1].timestamp_str == "00:03"


def test_youtube_safe_substitute_shorter_than_primary_shifts_downstream_negatively(
    seeded_db: sqlite3.Connection,
) -> None:
    raw = _load_fixture_15_dict()
    sub = raw["chapters"][0]["clips"][3]["youtube_safe_substitute"]
    # Shorten substitute from 6.5s to 2.5s (4.0s primary -> 2.5s substitute == -45 frames / -1.5s).
    sub["start_sec"] = 1.5
    sub["end_sec"] = 4.0
    sub["duration_sec"] = 2.5
    sub["ducking_intervals_sec"] = [[0.5, 2.0]]

    manifests = compile_all_cuts(Storyboard.model_validate(raw), seeded_db)
    lm = manifests["local_master"]
    yt = manifests["youtube_safe"]

    assert lm.total_frames == 2085
    assert yt.total_frames == 2040
    assert yt.total_frames - lm.total_frames == -45

    seen_swap = False
    for lm_item, yt_item in zip(lm.visual_tracks, yt.visual_tracks, strict=True):
        if lm_item.item_id == "ch01_004":
            assert yt_item.timeline_start_frame == lm_item.timeline_start_frame == 435
            assert yt_item.timeline_end_frame - lm_item.timeline_end_frame == -45
            seen_swap = True
        elif not seen_swap:
            assert yt_item.timeline_start_frame == lm_item.timeline_start_frame
        else:
            assert yt_item.timeline_start_frame - lm_item.timeline_start_frame == -45
            assert yt_item.timeline_end_frame - lm_item.timeline_end_frame == -45

    assert yt.youtube_chapters[1].start_frame - lm.youtube_chapters[1].start_frame == -45
    assert yt.youtube_chapters[2].start_frame - lm.youtube_chapters[2].start_frame == -45


def test_dual_cut_storyboard_immutability_and_manifest_independence(
    seeded_db: sqlite3.Connection,
) -> None:
    raw = _load_fixture_15_dict()
    raw_snapshot = copy.deepcopy(raw)
    sb = Storyboard.model_validate(copy.deepcopy(raw))
    sb_snapshot = sb.model_dump(mode="python")
    shared_resolution = Resolution(width=1920, height=1080)

    manifests_from_dict = compile_all_cuts(raw, seeded_db, resolution=shared_resolution)
    manifests_from_model = compile_all_cuts(sb, seeded_db, resolution=shared_resolution)

    assert raw == raw_snapshot
    assert sb.model_dump(mode="python") == sb_snapshot
    assert manifests_from_dict["local_master"] == manifests_from_model["local_master"]
    assert manifests_from_dict["youtube_safe"] == manifests_from_model["youtube_safe"]

    lm = manifests_from_model["local_master"]
    yt = manifests_from_model["youtube_safe"]
    yt_snapshot = yt.model_dump(mode="python")

    assert lm.resolution is not yt.resolution
    assert lm.resolution is not shared_resolution
    assert yt.resolution is not shared_resolution
    assert lm.visual_tracks is not yt.visual_tracks
    assert lm.youtube_chapters is not yt.youtube_chapters
    assert lm.audio_plan is not yt.audio_plan
    assert lm.audio_plan.music_events is not yt.audio_plan.music_events

    # Mutating local_master in place cannot leak into youtube_safe or shared_resolution.
    lm.resolution.width = 1280
    lm.visual_tracks.clear()
    lm.youtube_chapters.clear()
    lm.audio_plan.music_events.clear()
    assert shared_resolution.width == 1920
    assert yt.model_dump(mode="python") == yt_snapshot
