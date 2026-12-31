"""Unit tests for Storyboard and TimelineManifest Pydantic schemas (W1-T1)."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.schemas import ClipCandidate, Storyboard, StoryboardClip, TimelineManifest


def _canonical_storyboard_dict() -> dict[str, Any]:
    """Return the canonical storyboard.json example from BUILD_BRIEF.md (v2.3)."""
    return {
        "schema_version": "2.3",
        "year": 2016,
        "status": "pending_review",
        "cuts": ["local_master", "youtube_safe"],
        "fps": 30,
        "target_duration_sec": 480,
        "year_context_file": "context/2016_facts.yaml",
        "soundtrack": [
            {
                "track_id": "score_01",
                "mood_prompt": "Warm nostalgic acoustic guitar and soft cello, 92 BPM, instrumental only",
                "chapter_ids": ["ch_01"],
                "audio_path": "generated/2016/music/score_01.wav",
                "base_gain_db": -8.0,
                "crossfade_sec": 2.0,
            }
        ],
        "chapters": [
            {
                "chapter_id": "ch_01",
                "title": "Spring in Saigon",
                "date_label": "March – May 2016",
                "location_label": "Ho Chi Minh City, Vietnam",
                "source_cluster_ids": ["month_2016_03", "month_2016_04", "month_2016_05"],
                "title_card_sec": 3.0,
                "approved": True,
                "voiceovers": [
                    {
                        "vo_id": "vo_ch01_01",
                        "audio_path": "context/2016_ch01_memo.m4a",
                        "anchor_slot_id": "ch01_001",
                        "offset_sec": 0.5,
                        "duration_sec": 14.2,
                        "transcript": "That spring was our last stretch before...",
                    }
                ],
                "clips": [
                    {
                        "slot_id": "ch01_001",
                        "asset_id": "sha256_9f8a",
                        "media_type": "photo",
                        "treatment": "ken_burns",
                        "people": ["Alex", "Sam"],
                        "start_sec": None,
                        "end_sec": None,
                        "duration_sec": 4.0,
                        "transition_out": {"type": "cross_dissolve", "duration_sec": 0.5},
                        "lower_third": "Ho Chi Minh City • April 2016",
                        "cloud_blocked": True,
                        "safety_override_by_human": False,
                        "youtube_review": False,
                        "youtube_approved": False,
                        "export_scope": "local_only",
                        "ducking_intervals_sec": [],
                        "isolate_vocals_demucs": False,
                        "approved": True,
                        "youtube_safe_substitute": {
                            "asset_id": "sha256_5e2d",
                            "media_type": "photo",
                            "treatment": "ken_burns",
                            "people": ["Alex", "Sam"],
                            "start_sec": None,
                            "end_sec": None,
                            "duration_sec": 3.5,
                            "cloud_blocked": False,
                            "youtube_review": False,
                            "youtube_approved": True,
                            "export_scope": "both",
                            "ducking_intervals_sec": [],
                            "isolate_vocals_demucs": False,
                        },
                        "alternates": [
                            {
                                "asset_id": "sha256_3c1b",
                                "media_type": "video",
                                "treatment": "trim",
                                "people": ["Alex", "Sam"],
                                "start_sec": 4.2,
                                "end_sec": 9.8,
                                "duration_sec": 5.6,
                                "cloud_blocked": False,
                                "youtube_review": False,
                                "youtube_approved": True,
                                "export_scope": "both",
                                "ducking_intervals_sec": [[0.8, 3.9]],
                                "isolate_vocals_demucs": False,
                            }
                        ],
                    },
                    {
                        "slot_id": "ch01_002",
                        "asset_id": "sha256_4b2c",
                        "media_type": "video",
                        "treatment": "trim",
                        "people": ["Alex"],
                        "start_sec": 12.4,
                        "end_sec": 19.2,
                        "duration_sec": 6.8,
                        "transition_out": None,
                        "lower_third": None,
                        "cloud_blocked": False,
                        "safety_override_by_human": False,
                        "youtube_review": False,
                        "youtube_approved": False,
                        "export_scope": "both",
                        "ducking_intervals_sec": [[1.2, 4.8]],
                        "isolate_vocals_demucs": False,
                        "approved": True,
                        "youtube_safe_substitute": None,
                        "alternates": [],
                    },
                ],
            }
        ],
    }


def _canonical_manifest_dict() -> dict[str, Any]:
    """Return the canonical timeline_manifest.local_master.json example from BUILD_BRIEF.md."""
    return {
        "schema_version": "2.3",
        "year": 2016,
        "cut_name": "local_master",
        "fps": 30,
        "resolution": {"width": 1920, "height": 1080},
        "total_frames": 384,
        "total_duration_sec": 12.8,
        "master_audio_path": "generated/2016/audio/2016_local_master.wav",
        "youtube_chapters": [
            {
                "chapter_id": "ch_01",
                "title": "Spring in Saigon",
                "start_frame": 0,
                "timestamp_str": "00:00",
            }
        ],
        "visual_tracks": [
            {
                "item_id": "ch_01_title",
                "kind": "title_card",
                "chapter_id": "ch_01",
                "title": "Spring in Saigon",
                "subtitle": "March – May 2016 • Ho Chi Minh City, Vietnam",
                "timeline_start_frame": 0,
                "timeline_end_frame": 90,
                "duration_frames": 90,
                "transition_in": None,
                "transition_out": {"type": "cross_dissolve", "frames": 15},
            },
            {
                "item_id": "ch01_001",
                "kind": "clip",
                "chapter_id": "ch_01",
                "asset_id": "sha256_9f8a",
                "asset_path": "generated/2016/stills/sha256_9f8a.jpg",
                "motion_clip_path": "generated/2016/normalized/sha256_9f8a_motion_30fps_sdr.mp4",
                "motion_duration_frames": 66,
                "media_type": "motion_photo",
                "treatment": "native_motion",
                "layout": "fullscreen",
                "timeline_start_frame": 75,
                "timeline_end_frame": 195,
                "duration_frames": 120,
                "source_in_sec": None,
                "source_out_sec": None,
                "transition_in": {"type": "cross_dissolve", "frames": 15},
                "transition_out": {"type": "cross_dissolve", "frames": 15},
                "lower_third": "Ho Chi Minh City • April 2016",
                "muted_in_remotion": True,
            },
            {
                "item_id": "ch01_002",
                "kind": "clip",
                "chapter_id": "ch_01",
                "asset_id": "sha256_4b2c",
                "asset_path": "generated/2016/normalized/sha256_4b2c_30fps_sdr.mp4",
                "motion_clip_path": None,
                "motion_duration_frames": None,
                "media_type": "video",
                "treatment": "trim",
                "layout": "vertical_ambient_blur",
                "timeline_start_frame": 180,
                "timeline_end_frame": 384,
                "duration_frames": 204,
                "source_in_sec": 12.4,
                "source_out_sec": 19.2,
                "transition_in": {"type": "cross_dissolve", "frames": 15},
                "transition_out": None,
                "lower_third": None,
                "muted_in_remotion": True,
            },
        ],
        "audio_plan": {
            "sample_rate_hz": 48000,
            "target_lufs": -14.0,
            "true_peak_db": -1.5,
            "loudness_mode": "static_gain_limiter",
            "ducking_rules": {
                "music_under_voiceover_db": -16.0,
                "music_under_speech_or_laughter_db": -14.0,
                "clip_audio_under_voiceover_db": -14.0,
                "ramp_sec": 0.25,
            },
            "voiceover_events": [
                {
                    "vo_id": "vo_ch01_01",
                    "audio_path": "context/2016_ch01_memo.m4a",
                    "pre_norm_lufs": -16.0,
                    "timeline_start_frame": 90,
                    "timeline_end_frame": 360,
                    "timeline_start_sec": 3.0,
                    "timeline_end_sec": 12.0,
                }
            ],
            "clip_audio_events": [
                {
                    "item_id": "ch01_002",
                    "audio_path": "generated/2016/normalized/sha256_4b2c_30fps_sdr.mp4",
                    "source_in_sec": 12.4,
                    "source_out_sec": 19.2,
                    "timeline_start_frame": 180,
                    "timeline_end_frame": 384,
                    "timeline_start_sec": 6.0,
                    "timeline_end_sec": 12.8,
                    "pre_norm_lufs": -18.0,
                    "fade_in_sec": 0.25,
                    "fade_out_sec": 0.25,
                    "isolate_vocals_demucs": False,
                    "speech_or_laughter_timeline_sec": [[7.2, 10.8]],
                }
            ],
            "music_events": [
                {
                    "track_id": "score_01",
                    "audio_path": "generated/2016/music/score_01.wav",
                    "timeline_start_frame": 0,
                    "timeline_end_frame": 384,
                    "timeline_start_sec": 0.0,
                    "timeline_end_sec": 12.8,
                    "base_gain_db": -8.0,
                    "fade_in_sec": 1.0,
                    "fade_out_sec": 1.5,
                }
            ],
        },
    }


# ---------------------------------------------------------------------------
# Schema 1: Storyboard tests
# ---------------------------------------------------------------------------


class TestStoryboardSchema:
    def test_valid_canonical_storyboard_and_roundtrip(self) -> None:
        sb = Storyboard.model_validate(_canonical_storyboard_dict())
        assert sb.schema_version == "2.3"
        assert sb.cuts == ["local_master", "youtube_safe"]
        reparsed = Storyboard.model_validate_json(sb.model_dump_json())
        assert reparsed == sb

    def test_fail_closed_clip_defaults(self) -> None:
        clip = StoryboardClip(
            slot_id="s1",
            asset_id="sha256_abc",
            media_type="photo",
            treatment="ken_burns",
            duration_sec=3.5,
        )
        assert clip.cloud_blocked is True
        assert clip.safety_override_by_human is False
        assert clip.youtube_review is False
        assert clip.youtube_approved is False
        assert clip.export_scope == "local_only"

    def test_extra_fields_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        data["unexpected_field"] = 123
        with pytest.raises(ValidationError):
            Storyboard.model_validate(data)

    # Invariant 1: cuts
    @pytest.mark.parametrize(
        "cuts",
        [
            [],
            ["invalid_cut"],
            ["local_master", "local_master"],
            ["youtube_safe", "youtube_safe"],
            ["local_master", "youtube_safe", "local_master"],
        ],
    )
    def test_invalid_cuts_rejected(self, cuts: list[str]) -> None:
        data = _canonical_storyboard_dict()
        data["cuts"] = cuts
        with pytest.raises(ValidationError):
            Storyboard.model_validate(data)

    def test_local_master_only_cut_allows_local_only_without_substitute(self) -> None:
        data = _canonical_storyboard_dict()
        data["cuts"] = ["local_master"]
        data["chapters"][0]["clips"][0]["youtube_safe_substitute"] = None
        sb = Storyboard.model_validate(data)
        assert sb.cuts == ["local_master"]

    # Invariant 2: cloud_blocked without override
    def test_cloud_blocked_without_override_and_both_scope_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        clip = data["chapters"][0]["clips"][0]
        clip["cloud_blocked"] = True
        clip["safety_override_by_human"] = False
        clip["export_scope"] = "both"
        with pytest.raises(ValidationError, match="cloud_blocked"):
            Storyboard.model_validate(data)

    @pytest.mark.parametrize("export_scope", ["local_only", "both"])
    def test_cloud_blocked_with_human_override_contradiction_rejected(
        self, export_scope: str
    ) -> None:
        data = _canonical_storyboard_dict()
        clip = data["chapters"][0]["clips"][0]
        clip["cloud_blocked"] = True
        clip["safety_override_by_human"] = True
        clip["export_scope"] = export_scope
        with pytest.raises(ValidationError, match="contradictory"):
            Storyboard.model_validate(data)

    def test_cloud_unblocked_with_human_override_allows_both_scope(self) -> None:
        data = _canonical_storyboard_dict()
        clip = data["chapters"][0]["clips"][0]
        clip["cloud_blocked"] = False
        clip["safety_override_by_human"] = True
        clip["export_scope"] = "both"
        clip["youtube_safe_substitute"] = None
        sb = Storyboard.model_validate(data)
        assert sb.chapters[0].clips[0].cloud_blocked is False
        assert sb.chapters[0].clips[0].safety_override_by_human is True
        assert sb.chapters[0].clips[0].export_scope == "both"

    def test_alternate_cloud_blocked_without_override_cannot_be_both(self) -> None:
        data = _canonical_storyboard_dict()
        alt = data["chapters"][0]["clips"][0]["alternates"][0]
        alt["cloud_blocked"] = True
        alt["safety_override_by_human"] = False
        alt["export_scope"] = "both"
        with pytest.raises(ValidationError, match="cloud_blocked"):
            Storyboard.model_validate(data)

    # Invariant 3: youtube_review without youtube_approved
    def test_youtube_review_unapproved_with_both_scope_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        clip = data["chapters"][0]["clips"][1]
        clip["cloud_blocked"] = False
        clip["youtube_review"] = True
        clip["youtube_approved"] = False
        clip["export_scope"] = "both"
        with pytest.raises(ValidationError, match="youtube_review"):
            Storyboard.model_validate(data)

    def test_youtube_review_approved_allows_both_scope(self) -> None:
        data = _canonical_storyboard_dict()
        clip = data["chapters"][0]["clips"][1]
        clip["cloud_blocked"] = False
        clip["youtube_review"] = True
        clip["youtube_approved"] = True
        clip["export_scope"] = "both"
        sb = Storyboard.model_validate(data)
        assert sb.chapters[0].clips[1].youtube_approved is True

    def test_alternate_youtube_review_unapproved_cannot_be_both(self) -> None:
        data = _canonical_storyboard_dict()
        alt = data["chapters"][0]["clips"][0]["alternates"][0]
        alt["youtube_review"] = True
        alt["youtube_approved"] = False
        alt["export_scope"] = "both"
        with pytest.raises(ValidationError, match="youtube_review"):
            Storyboard.model_validate(data)

    # Invariant 4: youtube_safe_substitute requirements
    def test_local_only_missing_substitute_when_youtube_safe_in_cuts_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        data["chapters"][0]["clips"][0]["youtube_safe_substitute"] = None
        with pytest.raises(ValidationError, match="youtube_safe_substitute"):
            Storyboard.model_validate(data)

    def test_substitute_cloud_blocked_rejected_even_with_override(self) -> None:
        data = _canonical_storyboard_dict()
        sub = data["chapters"][0]["clips"][0]["youtube_safe_substitute"]
        sub["cloud_blocked"] = True
        sub["safety_override_by_human"] = True
        sub["export_scope"] = "both"
        with pytest.raises(ValidationError, match="youtube_safe_substitute"):
            Storyboard.model_validate(data)

    def test_substitute_local_only_scope_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        sub = data["chapters"][0]["clips"][0]["youtube_safe_substitute"]
        sub["export_scope"] = "local_only"
        with pytest.raises(ValidationError, match="youtube_safe_substitute"):
            Storyboard.model_validate(data)

    def test_substitute_unapproved_youtube_review_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        sub = data["chapters"][0]["clips"][0]["youtube_safe_substitute"]
        sub["youtube_review"] = True
        sub["youtube_approved"] = False
        with pytest.raises(ValidationError):
            Storyboard.model_validate(data)

    def test_substitute_approved_youtube_review_accepted(self) -> None:
        data = _canonical_storyboard_dict()
        sub = data["chapters"][0]["clips"][0]["youtube_safe_substitute"]
        sub["youtube_review"] = True
        sub["youtube_approved"] = True
        sb = Storyboard.model_validate(data)
        assert sb.chapters[0].clips[0].youtube_safe_substitute is not None

    # Invariant 5: video treatment, trim bounds, duration tolerance
    def test_video_wrong_treatment_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        data["chapters"][0]["clips"][1]["treatment"] = "ken_burns"
        with pytest.raises(ValidationError, match="treatment='trim'"):
            Storyboard.model_validate(data)

    def test_video_missing_trim_bounds_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        data["chapters"][0]["clips"][1]["start_sec"] = None
        with pytest.raises(ValidationError, match="start_sec"):
            Storyboard.model_validate(data)

    def test_video_inverted_trim_bounds_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        clip = data["chapters"][0]["clips"][1]
        clip["start_sec"] = 10.0
        clip["end_sec"] = 10.0
        with pytest.raises(ValidationError, match="0.0 <= start_sec < end_sec"):
            Storyboard.model_validate(data)

    def test_video_negative_start_sec_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        clip = data["chapters"][0]["clips"][1]
        clip["start_sec"] = -0.5
        clip["end_sec"] = 6.3
        clip["duration_sec"] = 6.8
        with pytest.raises(ValidationError, match="0.0 <= start_sec < end_sec"):
            Storyboard.model_validate(data)

    def test_video_duration_mismatch_beyond_tolerance_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        clip = data["chapters"][0]["clips"][1]
        clip["start_sec"] = 12.4
        clip["end_sec"] = 19.2  # 6.8s
        clip["duration_sec"] = 6.86  # diff = 0.06 > 0.05
        with pytest.raises(ValidationError, match="duration_sec"):
            Storyboard.model_validate(data)

    def test_video_duration_within_tolerance_accepted(self) -> None:
        data = _canonical_storyboard_dict()
        clip = data["chapters"][0]["clips"][1]
        clip["start_sec"] = 12.4
        clip["end_sec"] = 19.2  # 6.8s
        clip["duration_sec"] = 6.84  # diff = 0.04 <= 0.05
        sb = Storyboard.model_validate(data)
        assert sb.chapters[0].clips[1].duration_sec == 6.84

    def test_alternate_video_duration_mismatch_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        alt = data["chapters"][0]["clips"][0]["alternates"][0]
        alt["duration_sec"] = 9.0  # end - start == 5.6
        with pytest.raises(ValidationError, match="duration_sec"):
            Storyboard.model_validate(data)

    def test_substitute_video_duration_mismatch_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        data["chapters"][0]["clips"][0]["youtube_safe_substitute"] = {
            "asset_id": "sha256_subvid",
            "media_type": "video",
            "treatment": "trim",
            "people": [],
            "start_sec": 1.0,
            "end_sec": 4.0,
            "duration_sec": 5.0,  # mismatch
            "cloud_blocked": False,
            "youtube_review": False,
            "youtube_approved": True,
            "export_scope": "both",
            "ducking_intervals_sec": [],
            "isolate_vocals_demucs": False,
        }
        with pytest.raises(ValidationError, match="duration_sec"):
            Storyboard.model_validate(data)

    # Invariant 6: photo and motion_photo treatments
    @pytest.mark.parametrize("bad_treatment", ["trim", "native_motion"])
    def test_photo_invalid_treatment_rejected(self, bad_treatment: str) -> None:
        data = _canonical_storyboard_dict()
        data["chapters"][0]["clips"][0]["treatment"] = bad_treatment
        with pytest.raises(ValidationError, match="ken_burns"):
            Storyboard.model_validate(data)

    def test_photo_with_trim_bounds_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        data["chapters"][0]["clips"][0]["start_sec"] = 0.0
        data["chapters"][0]["clips"][0]["end_sec"] = 4.0
        with pytest.raises(ValidationError, match="start_sec=None"):
            Storyboard.model_validate(data)

    @pytest.mark.parametrize("good_treatment", ["native_motion", "ken_burns"])
    def test_motion_photo_valid_treatments_accepted(self, good_treatment: str) -> None:
        cand = ClipCandidate(
            asset_id="sha256_mp",
            media_type="motion_photo",
            treatment=good_treatment,
            duration_sec=4.0,
            cloud_blocked=False,
            export_scope="both",
        )
        assert cand.treatment == good_treatment

    def test_motion_photo_trim_treatment_rejected(self) -> None:
        with pytest.raises(ValidationError, match="native_motion"):
            ClipCandidate(
                asset_id="sha256_mp",
                media_type="motion_photo",
                treatment="trim",
                duration_sec=4.0,
                cloud_blocked=False,
                export_scope="both",
            )

    # Invariant 7: ducking_intervals_sec
    @pytest.mark.parametrize(
        "bad_intervals",
        [
            [[-0.1, 2.0]],
            [[2.0, 2.0]],
            [[3.0, 2.0]],
            [[1.0, 6.9]],  # duration_sec is 6.8
            [[1.0]],
            [[1.0, 2.0, 3.0]],
        ],
    )
    def test_invalid_ducking_intervals_rejected(self, bad_intervals: list[list[float]]) -> None:
        data = _canonical_storyboard_dict()
        data["chapters"][0]["clips"][1]["ducking_intervals_sec"] = bad_intervals
        with pytest.raises(ValidationError):
            Storyboard.model_validate(data)

    def test_boundary_ducking_interval_accepted(self) -> None:
        data = _canonical_storyboard_dict()
        data["chapters"][0]["clips"][1]["ducking_intervals_sec"] = [[0.0, 6.8]]
        sb = Storyboard.model_validate(data)
        assert sb.chapters[0].clips[1].ducking_intervals_sec == [(0.0, 6.8)]

    # Invariant 8: uniqueness & referential integrity
    def test_duplicate_chapter_id_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        ch2 = copy.deepcopy(data["chapters"][0])
        ch2["voiceovers"] = []
        ch2["clips"][0]["slot_id"] = "ch02_001"
        ch2["clips"][1]["slot_id"] = "ch02_002"
        data["chapters"].append(ch2)  # same chapter_id "ch_01"
        with pytest.raises(ValidationError, match="duplicate chapter_id"):
            Storyboard.model_validate(data)

    def test_duplicate_slot_id_across_chapters_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        ch2 = copy.deepcopy(data["chapters"][0])
        ch2["chapter_id"] = "ch_02"
        ch2["voiceovers"] = []
        # keep duplicate slot_id "ch01_001"
        ch2["clips"][1]["slot_id"] = "ch02_002"
        data["chapters"].append(ch2)
        with pytest.raises(ValidationError, match="duplicate slot_id"):
            Storyboard.model_validate(data)

    def test_voiceover_unknown_anchor_slot_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        data["chapters"][0]["voiceovers"][0]["anchor_slot_id"] = "does_not_exist"
        with pytest.raises(ValidationError, match="anchor_slot_id"):
            Storyboard.model_validate(data)

    def test_soundtrack_unknown_chapter_id_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        data["soundtrack"][0]["chapter_ids"] = ["ch_01", "ch_missing"]
        with pytest.raises(ValidationError, match="chapter_id"):
            Storyboard.model_validate(data)

    # Invariant 9: transition_out duration bounds
    def test_transition_out_ge_own_duration_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        data["chapters"][0]["clips"][0]["transition_out"]["duration_sec"] = 4.0
        with pytest.raises(ValidationError, match="transition_out.duration_sec"):
            Storyboard.model_validate(data)

    def test_transition_out_ge_next_clip_duration_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        data["chapters"][0]["clips"][0]["duration_sec"] = 5.0
        data["chapters"][0]["clips"][0]["transition_out"]["duration_sec"] = 3.0
        data["chapters"][0]["clips"][1]["start_sec"] = 0.0
        data["chapters"][0]["clips"][1]["end_sec"] = 3.0
        data["chapters"][0]["clips"][1]["duration_sec"] = 3.0
        data["chapters"][0]["clips"][1]["ducking_intervals_sec"] = []
        with pytest.raises(ValidationError, match="next slot"):
            Storyboard.model_validate(data)

    def test_transition_out_ge_substitute_duration_in_youtube_cut_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        data["chapters"][0]["clips"][0]["transition_out"]["duration_sec"] = 3.5
        # substitute duration_sec is 3.5
        with pytest.raises(ValidationError, match="youtube_safe_substitute"):
            Storyboard.model_validate(data)

    def test_substitute_same_asset_id_as_primary_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        clip = data["chapters"][0]["clips"][0]
        clip["youtube_safe_substitute"]["asset_id"] = clip["asset_id"]
        with pytest.raises(ValidationError, match="different asset_id"):
            Storyboard.model_validate(data)

    def test_video_exact_float_tolerance_boundary_accepted(self) -> None:
        # 10.3 - 10.0 == 0.3000000000000007 in IEEE-754; |0.3 - 0.25| == 0.05
        cand = ClipCandidate(
            asset_id="sha256_edge",
            media_type="video",
            treatment="trim",
            start_sec=10.0,
            end_sec=10.3,
            duration_sec=0.25,
            cloud_blocked=False,
            export_scope="both",
        )
        assert cand.duration_sec == 0.25

    def test_fade_to_black_zero_duration_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        data["chapters"][0]["clips"][0]["transition_out"] = {
            "type": "fade_to_black",
            "duration_sec": 0.0,
        }
        with pytest.raises(ValidationError, match="fade_to_black"):
            Storyboard.model_validate(data)

    def test_storyboard_three_way_transition_overlap_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        clip3 = copy.deepcopy(data["chapters"][0]["clips"][1])
        clip3["slot_id"] = "ch01_003"
        data["chapters"][0]["clips"].append(clip3)
        # Middle clip is 2.0s; incoming=1.2s + outgoing=1.2s = 2.4s > 2.0s
        data["chapters"][0]["clips"][0]["transition_out"]["duration_sec"] = 1.2
        mid = data["chapters"][0]["clips"][1]
        mid["start_sec"] = 0.0
        mid["end_sec"] = 2.0
        mid["duration_sec"] = 2.0
        mid["ducking_intervals_sec"] = []
        mid["transition_out"] = {"type": "cross_dissolve", "duration_sec": 1.2}
        with pytest.raises(ValidationError, match="incoming \\+ outgoing"):
            Storyboard.model_validate(data)

    def test_storyboard_three_way_overlap_on_youtube_substitute_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        clip3 = copy.deepcopy(data["chapters"][0]["clips"][1])
        clip3["slot_id"] = "ch01_003"
        data["chapters"][0]["clips"].append(clip3)
        # Middle clip is local_only (4.0s) with 2.0s substitute; incoming 1.2 + outgoing 1.2 = 2.4 > 2.0
        data["chapters"][0]["clips"][0]["transition_out"]["duration_sec"] = 1.2
        mid = data["chapters"][0]["clips"][1]
        mid["media_type"] = "photo"
        mid["treatment"] = "ken_burns"
        mid["start_sec"] = None
        mid["end_sec"] = None
        mid["duration_sec"] = 4.0
        mid["ducking_intervals_sec"] = []
        mid["cloud_blocked"] = True
        mid["export_scope"] = "local_only"
        mid["transition_out"] = {"type": "cross_dissolve", "duration_sec": 1.2}
        mid["youtube_safe_substitute"] = {
            "asset_id": "sha256_short_sub",
            "media_type": "photo",
            "treatment": "ken_burns",
            "duration_sec": 2.0,
            "cloud_blocked": False,
            "export_scope": "both",
        }
        with pytest.raises(ValidationError, match="youtube_safe_substitute"):
            Storyboard.model_validate(data)

    def test_duplicate_vo_id_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        vo2 = copy.deepcopy(data["chapters"][0]["voiceovers"][0])
        data["chapters"][0]["voiceovers"].append(vo2)
        with pytest.raises(ValidationError, match="duplicate vo_id"):
            Storyboard.model_validate(data)

    def test_duplicate_track_id_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        tr2 = copy.deepcopy(data["soundtrack"][0])
        data["soundtrack"].append(tr2)
        with pytest.raises(ValidationError, match="duplicate track_id"):
            Storyboard.model_validate(data)

    def test_voiceover_anchoring_slot_from_other_chapter_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        ch2 = copy.deepcopy(data["chapters"][0])
        ch2["chapter_id"] = "ch_02"
        ch2["voiceovers"] = []
        ch2["clips"][0]["slot_id"] = "ch02_001"
        ch2["clips"][1]["slot_id"] = "ch02_002"
        data["chapters"].append(ch2)
        data["chapters"][0]["voiceovers"][0]["anchor_slot_id"] = "ch02_001"
        with pytest.raises(ValidationError, match="anchor_slot_id"):
            Storyboard.model_validate(data)

    def test_cross_chapter_transition_ge_next_title_card_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        ch2 = copy.deepcopy(data["chapters"][0])
        ch2["chapter_id"] = "ch_02"
        ch2["title_card_sec"] = 1.0
        ch2["voiceovers"] = []
        ch2["clips"][0]["slot_id"] = "ch02_001"
        ch2["clips"][1]["slot_id"] = "ch02_002"
        data["chapters"].append(ch2)
        data["chapters"][0]["clips"][1]["transition_out"] = {
            "type": "cross_dissolve",
            "duration_sec": 1.0,
        }
        with pytest.raises(ValidationError, match="title_card_sec"):
            Storyboard.model_validate(data)

    def test_transition_out_ge_next_clip_substitute_duration_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        c0, c1 = data["chapters"][0]["clips"]
        c0["transition_out"]["duration_sec"] = 2.0
        c1["cloud_blocked"] = True
        c1["export_scope"] = "local_only"
        c1["youtube_safe_substitute"] = {
            "asset_id": "sha256_sub_next",
            "media_type": "photo",
            "treatment": "ken_burns",
            "duration_sec": 2.0,
            "cloud_blocked": False,
            "export_scope": "both",
        }
        with pytest.raises(ValidationError, match="youtube_safe_substitute"):
            Storyboard.model_validate(data)

    def test_substitute_transition_guard_applies_even_when_only_local_master_cut(self) -> None:
        data = _canonical_storyboard_dict()
        data["cuts"] = ["local_master"]
        data["chapters"][0]["clips"][0]["transition_out"]["duration_sec"] = 3.5
        # substitute duration_sec is 3.5, so 3.5 >= 3.5 must still be rejected when substitute is present
        with pytest.raises(ValidationError, match="youtube_safe_substitute"):
            Storyboard.model_validate(data)

    def test_duplicate_vo_id_across_chapters_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        ch2 = copy.deepcopy(data["chapters"][0])
        ch2["chapter_id"] = "ch_02"
        ch2["clips"][0]["slot_id"] = "ch02_001"
        ch2["clips"][1]["slot_id"] = "ch02_002"
        ch2["voiceovers"][0]["anchor_slot_id"] = "ch02_001"
        # keeps same vo_id "vo_ch01_01"
        data["chapters"].append(ch2)
        with pytest.raises(ValidationError, match="duplicate vo_id"):
            Storyboard.model_validate(data)

    def test_cross_chapter_transition_ge_next_clip_when_no_title_card_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        ch2 = copy.deepcopy(data["chapters"][0])
        ch2["chapter_id"] = "ch_02"
        ch2["title_card_sec"] = 0.0
        ch2["voiceovers"] = []
        ch2["clips"][0]["slot_id"] = "ch02_001"
        ch2["clips"][0]["duration_sec"] = 2.0
        ch2["clips"][0]["transition_out"] = None
        ch2["clips"][0]["youtube_safe_substitute"]["duration_sec"] = 3.0
        ch2["clips"][1]["slot_id"] = "ch02_002"
        data["chapters"].append(ch2)
        data["chapters"][0]["clips"][1]["transition_out"] = {
            "type": "cross_dissolve",
            "duration_sec": 2.0,
        }
        with pytest.raises(ValidationError, match="next slot"):
            Storyboard.model_validate(data)

    def test_cross_chapter_transition_ge_next_clip_substitute_when_no_title_card_rejected(
        self,
    ) -> None:
        data = _canonical_storyboard_dict()
        ch2 = copy.deepcopy(data["chapters"][0])
        ch2["chapter_id"] = "ch_02"
        ch2["title_card_sec"] = 0.0
        ch2["voiceovers"] = []
        ch2["clips"][0]["slot_id"] = "ch02_001"
        ch2["clips"][0]["duration_sec"] = 4.0
        ch2["clips"][0]["transition_out"] = None
        ch2["clips"][0]["youtube_safe_substitute"]["duration_sec"] = 2.0
        ch2["clips"][1]["slot_id"] = "ch02_002"
        data["chapters"].append(ch2)
        data["chapters"][0]["clips"][1]["transition_out"] = {
            "type": "cross_dissolve",
            "duration_sec": 2.0,
        }
        with pytest.raises(ValidationError, match="youtube_safe_substitute"):
            Storyboard.model_validate(data)

    def test_storyboard_cross_chapter_three_way_transition_overlap_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        ch2 = copy.deepcopy(data["chapters"][0])
        ch2["chapter_id"] = "ch_02"
        ch2["title_card_sec"] = 0.0
        ch2["voiceovers"] = []
        ch2["clips"][0]["slot_id"] = "ch02_001"
        ch2["clips"][0]["duration_sec"] = 2.0
        ch2["clips"][0]["transition_out"] = {"type": "cross_dissolve", "duration_sec": 1.2}
        ch2["clips"][0]["youtube_safe_substitute"]["duration_sec"] = 4.0
        ch2["clips"][1]["slot_id"] = "ch02_002"
        data["chapters"].append(ch2)
        # ch_01 last clip transitions 1.2s into ch02_001 (2.0s) which transitions 1.2s out => 2.4 > 2.0
        data["chapters"][0]["clips"][1]["transition_out"] = {
            "type": "cross_dissolve",
            "duration_sec": 1.2,
        }
        with pytest.raises(ValidationError, match="incoming \\+ outgoing"):
            Storyboard.model_validate(data)

    def test_storyboard_cross_chapter_three_way_overlap_on_youtube_substitute_rejected(
        self,
    ) -> None:
        data = _canonical_storyboard_dict()
        ch2 = copy.deepcopy(data["chapters"][0])
        ch2["chapter_id"] = "ch_02"
        ch2["title_card_sec"] = 0.0
        ch2["voiceovers"] = []
        ch2["clips"][0]["slot_id"] = "ch02_001"
        ch2["clips"][0]["duration_sec"] = 4.0
        ch2["clips"][0]["transition_out"] = {"type": "cross_dissolve", "duration_sec": 1.2}
        ch2["clips"][0]["youtube_safe_substitute"]["duration_sec"] = 2.0
        ch2["clips"][1]["slot_id"] = "ch02_002"
        data["chapters"].append(ch2)
        # ch_01 last clip transitions 1.2s into ch02_001 (sub 2.0s) which transitions 1.2s out => 2.4 > 2.0
        data["chapters"][0]["clips"][1]["transition_out"] = {
            "type": "cross_dissolve",
            "duration_sec": 1.2,
        }
        with pytest.raises(ValidationError, match="youtube_safe_substitute"):
            Storyboard.model_validate(data)

    def test_storyboard_touching_transitions_ieee754_boundary_accepted(self) -> None:
        data = _canonical_storyboard_dict()
        clip3 = copy.deepcopy(data["chapters"][0]["clips"][1])
        clip3["slot_id"] = "ch01_003"
        data["chapters"][0]["clips"].append(clip3)
        # 0.1 + 0.2 == 0.30000000000000004 in IEEE-754; exact sum equals duration_sec 0.3
        data["chapters"][0]["clips"][0]["transition_out"]["duration_sec"] = 0.1
        mid = data["chapters"][0]["clips"][1]
        mid["media_type"] = "photo"
        mid["treatment"] = "ken_burns"
        mid["start_sec"] = None
        mid["end_sec"] = None
        mid["duration_sec"] = 0.3
        mid["ducking_intervals_sec"] = []
        mid["transition_out"] = {"type": "cross_dissolve", "duration_sec": 0.2}
        sb = Storyboard.model_validate(data)
        assert sb.chapters[0].clips[1].duration_sec == 0.3

    def test_clip_candidate_cloud_blocked_with_human_override_rejected(self) -> None:
        with pytest.raises(ValidationError, match="contradictory"):
            ClipCandidate(
                asset_id="sha256_contra",
                media_type="photo",
                treatment="ken_burns",
                duration_sec=3.0,
                cloud_blocked=True,
                safety_override_by_human=True,
                export_scope="local_only",
            )

    @pytest.mark.parametrize(
        ("prev_type", "mid_type"),
        [
            ("fade_to_black", "cross_dissolve"),
            ("cross_dissolve", "fade_to_black"),
            ("fade_to_black", "fade_to_black"),
        ],
    )
    def test_storyboard_fade_to_black_does_not_count_toward_three_way_overlap(
        self, prev_type: str, mid_type: str
    ) -> None:
        data = _canonical_storyboard_dict()
        clip3 = copy.deepcopy(data["chapters"][0]["clips"][1])
        clip3["slot_id"] = "ch01_003"
        clip3["asset_id"] = "sha256_clip3"
        data["chapters"][0]["clips"].append(clip3)
        # Middle clip is 2.0s; 1.2 + 1.2 = 2.4 > 2.0, but fade_to_black contributes 0 overlap
        data["chapters"][0]["clips"][0]["transition_out"] = {
            "type": prev_type,
            "duration_sec": 1.2,
        }
        mid = data["chapters"][0]["clips"][1]
        mid["start_sec"] = 0.0
        mid["end_sec"] = 2.0
        mid["duration_sec"] = 2.0
        mid["ducking_intervals_sec"] = []
        mid["transition_out"] = {"type": mid_type, "duration_sec": 1.2}
        sb = Storyboard.model_validate(data)
        assert sb.chapters[0].clips[1].duration_sec == 2.0

    def test_storyboard_fade_to_black_longer_than_next_clip_accepted(self) -> None:
        data = _canonical_storyboard_dict()
        # clip 0 is 4.0s (sub 3.5s), fade_to_black 3.0s < 3.5s, next clip is 2.0s (no overlap)
        data["chapters"][0]["clips"][0]["transition_out"] = {
            "type": "fade_to_black",
            "duration_sec": 3.0,
        }
        c1 = data["chapters"][0]["clips"][1]
        c1["start_sec"] = 0.0
        c1["end_sec"] = 2.0
        c1["duration_sec"] = 2.0
        c1["ducking_intervals_sec"] = []
        sb = Storyboard.model_validate(data)
        assert sb.chapters[0].clips[0].transition_out is not None
        assert sb.chapters[0].clips[0].transition_out.type == "fade_to_black"

    def test_storyboard_fade_to_black_ge_own_duration_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        data["chapters"][0]["clips"][1]["transition_out"] = {
            "type": "fade_to_black",
            "duration_sec": 6.8,
        }
        with pytest.raises(ValidationError, match="transition_out.duration_sec"):
            Storyboard.model_validate(data)

    def test_storyboard_trailing_cross_dissolve_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        data["chapters"][0]["clips"][1]["transition_out"] = {
            "type": "cross_dissolve",
            "duration_sec": 0.5,
        }
        with pytest.raises(ValidationError, match="final slot.*cross_dissolve"):
            Storyboard.model_validate(data)

    @pytest.mark.parametrize(
        "trailing_transition",
        [
            {"type": "fade_to_black", "duration_sec": 0.5},
            {"type": "cut", "duration_sec": 0.0},
        ],
    )
    def test_storyboard_trailing_fade_to_black_and_cut_accepted(
        self, trailing_transition: dict[str, Any]
    ) -> None:
        data = _canonical_storyboard_dict()
        data["chapters"][0]["clips"][1]["transition_out"] = trailing_transition
        sb = Storyboard.model_validate(data)
        assert sb.chapters[0].clips[1].transition_out is not None
        assert sb.chapters[0].clips[1].transition_out.type == trailing_transition["type"]

    def test_storyboard_conflicting_safety_flags_between_primaries_rejected(self) -> None:
        data = _canonical_storyboard_dict()
        c0, c1 = data["chapters"][0]["clips"]
        # Same asset_id as c0 (cloud_blocked=True) on c1 (cloud_blocked=False)
        c1["asset_id"] = c0["asset_id"]
        with pytest.raises(ValidationError, match="inconsistent safety flags"):
            Storyboard.model_validate(data)

    def test_storyboard_conflicting_safety_flags_between_primary_and_substitute_rejected(
        self,
    ) -> None:
        data = _canonical_storyboard_dict()
        c0, c1 = data["chapters"][0]["clips"]
        # c1 has youtube_approved=False while c0's substitute has youtube_approved=True
        c1["asset_id"] = c0["youtube_safe_substitute"]["asset_id"]
        with pytest.raises(ValidationError, match="inconsistent safety flags"):
            Storyboard.model_validate(data)

    def test_storyboard_conflicting_safety_flags_between_primary_and_alternate_rejected(
        self,
    ) -> None:
        data = _canonical_storyboard_dict()
        c0, c1 = data["chapters"][0]["clips"]
        # c1 has youtube_review=False, youtube_approved=False while c0 alternate has youtube_approved=True
        c1["asset_id"] = c0["alternates"][0]["asset_id"]
        with pytest.raises(ValidationError, match="inconsistent safety flags"):
            Storyboard.model_validate(data)

    def test_storyboard_consistent_safety_flags_same_asset_id_accepted(self) -> None:
        data = _canonical_storyboard_dict()
        c0, c1 = data["chapters"][0]["clips"]
        c1["asset_id"] = c0["alternates"][0]["asset_id"]
        c1["youtube_approved"] = c0["alternates"][0]["youtube_approved"]
        sb = Storyboard.model_validate(data)
        assert sb.chapters[0].clips[1].asset_id == c0["alternates"][0]["asset_id"]

    @pytest.mark.parametrize("bad_float", [float("nan"), float("inf"), float("-inf")])
    def test_storyboard_nan_and_inf_floats_rejected(self, bad_float: float) -> None:
        data = _canonical_storyboard_dict()
        data["target_duration_sec"] = bad_float
        with pytest.raises(ValidationError):
            Storyboard.model_validate(data)

        data2 = _canonical_storyboard_dict()
        data2["chapters"][0]["clips"][1]["ducking_intervals_sec"] = [[0.0, bad_float]]
        with pytest.raises(ValidationError):
            Storyboard.model_validate(data2)

    @pytest.mark.parametrize(
        "field",
        [
            "cloud_blocked",
            "safety_override_by_human",
            "youtube_review",
            "youtube_approved",
            "approved",
            "isolate_vocals_demucs",
        ],
    )
    @pytest.mark.parametrize("bad_bool", ["no", 1])
    def test_storyboard_clip_strict_bool_rejects_non_bools(
        self, field: str, bad_bool: Any
    ) -> None:
        data = _canonical_storyboard_dict()
        data["chapters"][0]["clips"][1][field] = bad_bool
        with pytest.raises(ValidationError):
            Storyboard.model_validate(data)

    @pytest.mark.parametrize("bad_bool", ["no", 1])
    def test_storyboard_chapter_approved_strict_bool_rejects_non_bools(
        self, bad_bool: Any
    ) -> None:
        data = _canonical_storyboard_dict()
        data["chapters"][0]["approved"] = bad_bool
        with pytest.raises(ValidationError):
            Storyboard.model_validate(data)


# ---------------------------------------------------------------------------
# Schema 2: TimelineManifest tests
# ---------------------------------------------------------------------------


class TestTimelineManifestSchema:
    def test_valid_canonical_manifest_and_roundtrip(self) -> None:
        manifest = TimelineManifest.model_validate(_canonical_manifest_dict())
        assert manifest.total_frames == 384
        assert manifest.cut_name == "local_master"
        reparsed = TimelineManifest.model_validate_json(manifest.model_dump_json())
        assert reparsed == manifest

    # Manifest Invariant 1: duration_frames == end - start > 0
    def test_visual_track_duration_frames_mismatch_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][0]["duration_frames"] = 91
        with pytest.raises(ValidationError, match="duration_frames"):
            TimelineManifest.model_validate(data)

    def test_visual_track_zero_duration_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][0]["timeline_end_frame"] = 0
        data["visual_tracks"][0]["duration_frames"] = 0
        with pytest.raises(ValidationError):
            TimelineManifest.model_validate(data)

    # Manifest Invariant 2: adjacent overlap math
    def test_adjacent_overlap_start_frame_mismatch_rejected(self) -> None:
        data = _canonical_manifest_dict()
        # prev ends at 90 with transition_out=15 => expected start is 75
        data["visual_tracks"][1]["timeline_start_frame"] = 76
        data["visual_tracks"][1]["duration_frames"] = 195 - 76
        with pytest.raises(ValidationError, match="timeline_start_frame"):
            TimelineManifest.model_validate(data)

    def test_adjacent_overlap_missing_transition_in_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][1]["transition_in"] = None
        with pytest.raises(ValidationError, match="transition_in"):
            TimelineManifest.model_validate(data)

    def test_adjacent_overlap_mismatched_transition_in_frames_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][1]["transition_in"] = {"type": "cross_dissolve", "frames": 10}
        with pytest.raises(ValidationError, match="transition_in.frames"):
            TimelineManifest.model_validate(data)

    def test_zero_overlap_with_nonzero_transition_in_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][0]["transition_out"] = None
        data["visual_tracks"][1]["timeline_start_frame"] = 90
        data["visual_tracks"][1]["duration_frames"] = 195 - 90
        # transition_in still has 15 frames despite 0 overlap
        with pytest.raises(ValidationError, match="zero overlap"):
            TimelineManifest.model_validate(data)

    # Manifest Invariant 3: starts at 0, total_frames, total_duration_sec
    def test_first_track_not_starting_at_zero_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][0]["timeline_start_frame"] = 5
        data["visual_tracks"][0]["duration_frames"] = 85
        with pytest.raises(ValidationError, match="must be 0"):
            TimelineManifest.model_validate(data)

    def test_total_frames_mismatch_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["total_frames"] = 385
        data["total_duration_sec"] = round(385 / 30, 6)
        with pytest.raises(ValidationError, match="total_frames"):
            TimelineManifest.model_validate(data)

    def test_total_duration_sec_drift_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["total_duration_sec"] = 12.805  # drift 0.005 > 0.001
        with pytest.raises(ValidationError, match="total_duration_sec"):
            TimelineManifest.model_validate(data)

    # Manifest Invariant 4: audio event frame/sec alignment & visual match
    def test_clip_audio_event_sec_drift_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["audio_plan"]["clip_audio_events"][0]["timeline_start_sec"] = 6.005
        with pytest.raises(ValidationError, match="timeline_start_sec"):
            TimelineManifest.model_validate(data)

    def test_voiceover_event_sec_drift_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["audio_plan"]["voiceover_events"][0]["timeline_end_sec"] = 12.05
        with pytest.raises(ValidationError, match="timeline_end_sec"):
            TimelineManifest.model_validate(data)

    def test_music_event_sec_drift_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["audio_plan"]["music_events"][0]["timeline_end_sec"] = 12.9
        with pytest.raises(ValidationError, match="timeline_end_sec"):
            TimelineManifest.model_validate(data)

    def test_clip_audio_event_frame_mismatch_with_visual_track_rejected(self) -> None:
        data = _canonical_manifest_dict()
        ev = data["audio_plan"]["clip_audio_events"][0]
        ev["timeline_start_frame"] = 183
        ev["timeline_start_sec"] = 6.1
        with pytest.raises(ValidationError, match="must match visual_tracks"):
            TimelineManifest.model_validate(data)

    def test_clip_audio_event_unknown_item_id_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["audio_plan"]["clip_audio_events"][0]["item_id"] = "missing_slot"
        with pytest.raises(ValidationError, match="does not match any visual_tracks"):
            TimelineManifest.model_validate(data)

    def test_clip_audio_event_referencing_title_card_rejected(self) -> None:
        data = _canonical_manifest_dict()
        ev = data["audio_plan"]["clip_audio_events"][0]
        ev["item_id"] = "ch_01_title"
        ev["timeline_start_frame"] = 0
        ev["timeline_end_frame"] = 90
        ev["timeline_start_sec"] = 0.0
        ev["timeline_end_sec"] = 3.0
        ev["speech_or_laughter_timeline_sec"] = []
        with pytest.raises(ValidationError, match="kind='clip'"):
            TimelineManifest.model_validate(data)

    def test_clip_audio_speech_interval_outside_clip_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["audio_plan"]["clip_audio_events"][0]["speech_or_laughter_timeline_sec"] = [[5.5, 8.0]]
        with pytest.raises(ValidationError, match="speech/laughter interval"):
            TimelineManifest.model_validate(data)

    # Manifest Invariant 5: muted_in_remotion & layout
    def test_unmuted_manifest_clip_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][2]["muted_in_remotion"] = False
        with pytest.raises(ValidationError):
            TimelineManifest.model_validate(data)

    def test_invalid_layout_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][2]["layout"] = "diptych"
        with pytest.raises(ValidationError):
            TimelineManifest.model_validate(data)

    # Manifest Invariant 6: native_motion requirements
    def test_native_motion_missing_clip_path_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][1]["motion_clip_path"] = None
        with pytest.raises(ValidationError, match="motion_clip_path"):
            TimelineManifest.model_validate(data)

    @pytest.mark.parametrize("bad_frames", [None, 0, -5, 121])
    def test_native_motion_invalid_duration_frames_rejected(self, bad_frames: int | None) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][1]["motion_duration_frames"] = bad_frames
        with pytest.raises(ValidationError, match="motion_duration_frames"):
            TimelineManifest.model_validate(data)

    def test_native_motion_exact_slot_duration_accepted(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][1]["motion_duration_frames"] = 120
        manifest = TimelineManifest.model_validate(data)
        assert manifest.visual_tracks[1].motion_duration_frames == 120

    def test_dynamic_loudnorm_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["audio_plan"]["loudness_mode"] = "loudnorm"
        with pytest.raises(ValidationError):
            TimelineManifest.model_validate(data)

    def test_three_way_simultaneous_transition_overlap_rejected(self) -> None:
        data = _canonical_manifest_dict()
        # Middle clip is 20 frames with transition_in=15 and transition_out=15 (30 > 20)
        data["visual_tracks"][1]["timeline_start_frame"] = 75
        data["visual_tracks"][1]["timeline_end_frame"] = 95
        data["visual_tracks"][1]["duration_frames"] = 20
        data["visual_tracks"][1]["motion_duration_frames"] = 10
        data["visual_tracks"][2]["timeline_start_frame"] = 80
        data["visual_tracks"][2]["timeline_end_frame"] = 284
        data["visual_tracks"][2]["duration_frames"] = 204
        data["total_frames"] = 284
        data["total_duration_sec"] = round(284 / 30, 6)
        ev = data["audio_plan"]["clip_audio_events"][0]
        ev["timeline_start_frame"] = 80
        ev["timeline_end_frame"] = 284
        ev["timeline_start_sec"] = round(80 / 30, 6)
        ev["timeline_end_sec"] = round(284 / 30, 6)
        ev["speech_or_laughter_timeline_sec"] = [[3.0, 5.0]]
        data["audio_plan"]["music_events"][0]["timeline_end_frame"] = 284
        data["audio_plan"]["music_events"][0]["timeline_end_sec"] = round(284 / 30, 6)
        with pytest.raises(ValidationError, match="exceeds duration_frames"):
            TimelineManifest.model_validate(data)

    def test_exact_touching_transitions_without_three_way_overlap_accepted(self) -> None:
        data = _canonical_manifest_dict()
        # Middle clip is 30 frames with transition_in=15 and transition_out=15 (15 + 15 == 30)
        data["visual_tracks"][1]["timeline_start_frame"] = 75
        data["visual_tracks"][1]["timeline_end_frame"] = 105
        data["visual_tracks"][1]["duration_frames"] = 30
        data["visual_tracks"][1]["motion_duration_frames"] = 30
        data["visual_tracks"][2]["timeline_start_frame"] = 90
        data["visual_tracks"][2]["timeline_end_frame"] = 294
        data["visual_tracks"][2]["duration_frames"] = 204
        data["total_frames"] = 294
        data["total_duration_sec"] = round(294 / 30, 6)
        ev = data["audio_plan"]["clip_audio_events"][0]
        ev["timeline_start_frame"] = 90
        ev["timeline_end_frame"] = 294
        ev["timeline_start_sec"] = round(90 / 30, 6)
        ev["timeline_end_sec"] = round(294 / 30, 6)
        ev["speech_or_laughter_timeline_sec"] = [[4.0, 6.0]]
        data["audio_plan"]["voiceover_events"][0]["timeline_end_frame"] = 294
        data["audio_plan"]["voiceover_events"][0]["timeline_end_sec"] = round(294 / 30, 6)
        data["audio_plan"]["music_events"][0]["timeline_end_frame"] = 294
        data["audio_plan"]["music_events"][0]["timeline_end_sec"] = round(294 / 30, 6)
        manifest = TimelineManifest.model_validate(data)
        assert manifest.visual_tracks[1].duration_frames == 30

    def test_timeline_sec_exact_float_tolerance_boundary_accepted(self) -> None:
        data = _canonical_manifest_dict()
        # In IEEE-754: abs(12.801 - 12.8) == 0.0010000000000012221 > 0.001
        # and abs(6.001 - 6.0) == 0.001000000000000334 > 0.001
        data["total_duration_sec"] = 12.801
        data["audio_plan"]["clip_audio_events"][0]["timeline_start_sec"] = 6.001
        data["audio_plan"]["clip_audio_events"][0]["timeline_end_sec"] = 12.801
        data["audio_plan"]["music_events"][0]["timeline_end_sec"] = 12.801
        manifest = TimelineManifest.model_validate(data)
        assert manifest.total_duration_sec == 12.801

    @pytest.mark.parametrize(
        "bad_ts",
        ["00:60", "00:99", "01:60:00", "01:00:60", "0:00", "00:00\n", "invalid"],
    )
    def test_youtube_chapter_invalid_timestamp_format_rejected(self, bad_ts: str) -> None:
        data = _canonical_manifest_dict()
        data["youtube_chapters"][0]["timestamp_str"] = bad_ts
        with pytest.raises(ValidationError, match="timestamp_str"):
            TimelineManifest.model_validate(data)

    def test_youtube_chapter_empty_list_accepted(self) -> None:
        data = _canonical_manifest_dict()
        data["youtube_chapters"] = []
        manifest = TimelineManifest.model_validate(data)
        assert manifest.youtube_chapters == []

    @pytest.mark.parametrize(
        ("start_frame", "ts"),
        [(15, "00:00"), (30, "00:01")],
    )
    def test_youtube_chapter_first_marker_nonzero_start_frame_rejected(
        self, start_frame: int, ts: str
    ) -> None:
        data = _canonical_manifest_dict()
        data["youtube_chapters"][0]["start_frame"] = start_frame
        data["youtube_chapters"][0]["timestamp_str"] = ts
        with pytest.raises(ValidationError, match="start_frame == 0"):
            TimelineManifest.model_validate(data)

    def test_youtube_chapter_timestamp_mismatch_with_start_frame_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][2]["chapter_id"] = "ch_02"
        data["youtube_chapters"].append(
            {
                "chapter_id": "ch_02",
                "title": "Second",
                "start_frame": 180,
                "timestamp_str": "00:05",
            }
        )
        with pytest.raises(ValidationError, match="does not match start_frame"):
            TimelineManifest.model_validate(data)

    def test_youtube_chapter_fractional_second_floor_accepted(self) -> None:
        # frame 75 at 30fps == 2.5s => integer floor is 2 ("00:02")
        data = _canonical_manifest_dict()
        data["visual_tracks"][1]["chapter_id"] = "ch_02"
        data["visual_tracks"][2]["chapter_id"] = "ch_02"
        data["youtube_chapters"].append(
            {
                "chapter_id": "ch_02",
                "title": "Second",
                "start_frame": 75,
                "timestamp_str": "00:02",
            }
        )
        manifest = TimelineManifest.model_validate(data)
        assert manifest.youtube_chapters[1].timestamp_str == "00:02"

    def test_youtube_chapter_fractional_second_ceil_rejected(self) -> None:
        # frame 75 at 30fps == 2.5s => ceil ("00:03") must be rejected under floor rule
        data = _canonical_manifest_dict()
        data["visual_tracks"][1]["chapter_id"] = "ch_02"
        data["visual_tracks"][2]["chapter_id"] = "ch_02"
        data["youtube_chapters"].append(
            {
                "chapter_id": "ch_02",
                "title": "Second",
                "start_frame": 75,
                "timestamp_str": "00:03",
            }
        )
        with pytest.raises(ValidationError, match="does not match start_frame"):
            TimelineManifest.model_validate(data)

    def test_youtube_chapter_hh_mm_ss_valid_timestamp_accepted(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][2]["chapter_id"] = "ch_02"
        data["youtube_chapters"].append(
            {
                "chapter_id": "ch_02",
                "title": "Second",
                "start_frame": 180,
                "timestamp_str": "00:00:06",
            }
        )
        manifest = TimelineManifest.model_validate(data)
        assert manifest.youtube_chapters[1].timestamp_str == "00:00:06"

    def test_youtube_chapter_unknown_chapter_id_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["youtube_chapters"][0]["chapter_id"] = "ch_unknown"
        with pytest.raises(ValidationError, match="does not match any chapter_id"):
            TimelineManifest.model_validate(data)

    def test_youtube_chapter_duplicate_chapter_id_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["youtube_chapters"].append(
            {
                "chapter_id": "ch_01",
                "title": "Duplicate",
                "start_frame": 90,
                "timestamp_str": "00:03",
            }
        )
        with pytest.raises(ValidationError, match="duplicate youtube_chapters"):
            TimelineManifest.model_validate(data)

    def test_youtube_chapter_start_frame_ge_total_frames_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][2]["chapter_id"] = "ch_02"
        data["youtube_chapters"].append(
            {
                "chapter_id": "ch_02",
                "title": "Past End",
                "start_frame": 384,
                "timestamp_str": "00:12",
            }
        )
        with pytest.raises(ValidationError, match="total_frames"):
            TimelineManifest.model_validate(data)

    def test_youtube_chapter_out_of_order_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][1]["chapter_id"] = "ch_02"
        data["visual_tracks"][2]["chapter_id"] = "ch_03"
        data["youtube_chapters"] = [
            {
                "chapter_id": "ch_01",
                "title": "First",
                "start_frame": 0,
                "timestamp_str": "00:00",
            },
            {
                "chapter_id": "ch_03",
                "title": "Third",
                "start_frame": 180,
                "timestamp_str": "00:06",
            },
            {
                "chapter_id": "ch_02",
                "title": "Second",
                "start_frame": 75,
                "timestamp_str": "00:02",
            },
        ]
        with pytest.raises(ValidationError, match="strictly ascending"):
            TimelineManifest.model_validate(data)

    def test_youtube_chapter_equal_start_frame_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][2]["chapter_id"] = "ch_02"
        data["youtube_chapters"].append(
            {
                "chapter_id": "ch_02",
                "title": "Same Frame",
                "start_frame": 0,
                "timestamp_str": "00:00",
            }
        )
        with pytest.raises(ValidationError, match="strictly ascending"):
            TimelineManifest.model_validate(data)

    def test_clip_audio_event_on_static_photo_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][1]["media_type"] = "photo"
        data["visual_tracks"][1]["treatment"] = "ken_burns"
        data["visual_tracks"][1]["motion_clip_path"] = None
        data["visual_tracks"][1]["motion_duration_frames"] = None
        data["audio_plan"]["clip_audio_events"].append(
            {
                "item_id": "ch01_001",
                "audio_path": "generated/2016/stills/sha256_9f8a.jpg",
                "source_in_sec": 0.0,
                "source_out_sec": 4.0,
                "timeline_start_frame": 75,
                "timeline_end_frame": 195,
                "timeline_start_sec": 2.5,
                "timeline_end_sec": 6.5,
                "pre_norm_lufs": -18.0,
                "fade_in_sec": 0.25,
                "fade_out_sec": 0.25,
                "isolate_vocals_demucs": False,
                "speech_or_laughter_timeline_sec": [],
            }
        )
        with pytest.raises(ValidationError, match="static photo"):
            TimelineManifest.model_validate(data)

    def test_clip_audio_event_on_motion_photo_accepted(self) -> None:
        data = _canonical_manifest_dict()
        data["audio_plan"]["clip_audio_events"].append(
            {
                "item_id": "ch01_001",
                "audio_path": "generated/2016/normalized/sha256_9f8a_motion_30fps_sdr.mp4",
                "source_in_sec": 0.0,
                "source_out_sec": 2.2,
                "timeline_start_frame": 75,
                "timeline_end_frame": 195,
                "timeline_start_sec": 2.5,
                "timeline_end_sec": 6.5,
                "pre_norm_lufs": -18.0,
                "fade_in_sec": 0.25,
                "fade_out_sec": 0.25,
                "isolate_vocals_demucs": False,
                "speech_or_laughter_timeline_sec": [],
            }
        )
        manifest = TimelineManifest.model_validate(data)
        assert len(manifest.audio_plan.clip_audio_events) == 2

    def test_adjacent_transition_type_mismatch_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][0]["transition_out"] = {"type": "fade_to_black", "frames": 15}
        # visual_tracks[1].transition_in is still "cross_dissolve"
        with pytest.raises(ValidationError, match="transition_in.type"):
            TimelineManifest.model_validate(data)

    def test_manifest_fade_to_black_zero_frames_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][2]["transition_out"] = {"type": "fade_to_black", "frames": 0}
        with pytest.raises(ValidationError, match="fade_to_black"):
            TimelineManifest.model_validate(data)

    def test_duplicate_visual_track_item_id_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][1]["item_id"] = "ch_01_title"
        with pytest.raises(ValidationError, match="duplicate visual_tracks item_id"):
            TimelineManifest.model_validate(data)

    def test_duplicate_clip_audio_event_item_id_rejected(self) -> None:
        data = _canonical_manifest_dict()
        ev2 = copy.deepcopy(data["audio_plan"]["clip_audio_events"][0])
        data["audio_plan"]["clip_audio_events"].append(ev2)
        with pytest.raises(ValidationError, match="duplicate clip_audio_event"):
            TimelineManifest.model_validate(data)

    @pytest.mark.parametrize(("field", "bad_value"), [("source_in_sec", 12.5), ("source_out_sec", 19.3)])
    def test_clip_audio_event_source_trim_mismatch_rejected(
        self, field: str, bad_value: float
    ) -> None:
        data = _canonical_manifest_dict()
        data["audio_plan"]["clip_audio_events"][0][field] = bad_value
        with pytest.raises(ValidationError, match="source trim"):
            TimelineManifest.model_validate(data)

    def test_first_track_cross_dissolve_transition_in_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][0]["transition_in"] = {"type": "cross_dissolve", "frames": 15}
        with pytest.raises(ValidationError, match="visual_tracks\\[0\\]"):
            TimelineManifest.model_validate(data)

    def test_last_track_cross_dissolve_transition_out_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][2]["transition_out"] = {"type": "cross_dissolve", "frames": 15}
        with pytest.raises(ValidationError, match="visual_tracks\\[-1\\]"):
            TimelineManifest.model_validate(data)

    @pytest.mark.parametrize(
        "next_transition_in",
        [None, {"type": "fade_to_black", "frames": 15}, {"type": "cut", "frames": 0}],
    )
    def test_manifest_fade_to_black_non_overlapping_accepted(
        self, next_transition_in: dict[str, Any] | None
    ) -> None:
        data = _canonical_manifest_dict()
        # track 0 ends at 90 with fade_to_black (0 overlap) -> track 1 starts at 90
        data["visual_tracks"][0]["transition_out"] = {"type": "fade_to_black", "frames": 15}
        data["visual_tracks"][1]["timeline_start_frame"] = 90
        data["visual_tracks"][1]["timeline_end_frame"] = 210
        data["visual_tracks"][1]["duration_frames"] = 120
        data["visual_tracks"][1]["transition_in"] = next_transition_in
        data["visual_tracks"][2]["timeline_start_frame"] = 195
        data["visual_tracks"][2]["timeline_end_frame"] = 399
        data["visual_tracks"][2]["duration_frames"] = 204
        data["total_frames"] = 399
        data["total_duration_sec"] = round(399 / 30, 6)
        ev = data["audio_plan"]["clip_audio_events"][0]
        ev["timeline_start_frame"] = 195
        ev["timeline_end_frame"] = 399
        ev["timeline_start_sec"] = round(195 / 30, 6)
        ev["timeline_end_sec"] = round(399 / 30, 6)
        ev["speech_or_laughter_timeline_sec"] = [[7.2, 10.8]]
        data["audio_plan"]["music_events"][0]["timeline_end_frame"] = 399
        data["audio_plan"]["music_events"][0]["timeline_end_sec"] = round(399 / 30, 6)
        manifest = TimelineManifest.model_validate(data)
        assert manifest.visual_tracks[1].timeline_start_frame == 90

    def test_manifest_fade_to_black_overlapping_frames_rejected(self) -> None:
        data = _canonical_manifest_dict()
        # track 0 has fade_to_black (0 overlap), so track 1 starting at 75 must be rejected
        data["visual_tracks"][0]["transition_out"] = {"type": "fade_to_black", "frames": 15}
        data["visual_tracks"][1]["transition_in"] = {"type": "fade_to_black", "frames": 15}
        with pytest.raises(ValidationError, match="timeline_start_frame"):
            TimelineManifest.model_validate(data)

    def test_manifest_fade_to_black_does_not_count_toward_three_way_overlap(self) -> None:
        data = _canonical_manifest_dict()
        # Middle clip is 20 frames with fade_to_black(15) in + cross_dissolve(15) out
        # 15 + 15 = 30 > 20, but fade_to_black contributes 0 overlap -> accepted
        data["visual_tracks"][0]["transition_out"] = {"type": "fade_to_black", "frames": 15}
        data["visual_tracks"][1]["timeline_start_frame"] = 90
        data["visual_tracks"][1]["timeline_end_frame"] = 110
        data["visual_tracks"][1]["duration_frames"] = 20
        data["visual_tracks"][1]["motion_duration_frames"] = 10
        data["visual_tracks"][1]["transition_in"] = {"type": "fade_to_black", "frames": 15}
        data["visual_tracks"][1]["transition_out"] = {"type": "cross_dissolve", "frames": 15}
        data["visual_tracks"][2]["timeline_start_frame"] = 95
        data["visual_tracks"][2]["timeline_end_frame"] = 299
        data["visual_tracks"][2]["duration_frames"] = 204
        data["total_frames"] = 299
        data["total_duration_sec"] = round(299 / 30, 6)
        data["audio_plan"]["voiceover_events"][0]["timeline_end_frame"] = 299
        data["audio_plan"]["voiceover_events"][0]["timeline_end_sec"] = round(299 / 30, 6)
        ev = data["audio_plan"]["clip_audio_events"][0]
        ev["timeline_start_frame"] = 95
        ev["timeline_end_frame"] = 299
        ev["timeline_start_sec"] = round(95 / 30, 6)
        ev["timeline_end_sec"] = round(299 / 30, 6)
        ev["speech_or_laughter_timeline_sec"] = [[4.0, 6.0]]
        data["audio_plan"]["music_events"][0]["timeline_end_frame"] = 299
        data["audio_plan"]["music_events"][0]["timeline_end_sec"] = round(299 / 30, 6)
        manifest = TimelineManifest.model_validate(data)
        assert manifest.visual_tracks[1].duration_frames == 20

    def test_manifest_fade_to_black_ge_duration_frames_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][2]["transition_out"] = {"type": "fade_to_black", "frames": 204}
        with pytest.raises(ValidationError, match="transition_out.frames"):
            TimelineManifest.model_validate(data)

    def test_manifest_cross_dissolve_out_with_fade_to_black_in_rejected(self) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][1]["transition_in"] = {"type": "fade_to_black", "frames": 15}
        with pytest.raises(ValidationError, match="transition_in.type"):
            TimelineManifest.model_validate(data)

    def test_manifest_video_source_span_mismatch_rejected(self) -> None:
        data = _canonical_manifest_dict()
        # duration_frames is 204 (6.8s); source span 19.25 - 12.4 = 6.85s == 205.5 frames (diff 1.5 > 1.0)
        data["visual_tracks"][2]["source_out_sec"] = 19.25
        data["audio_plan"]["clip_audio_events"][0]["source_out_sec"] = 19.25
        with pytest.raises(ValidationError, match="source span"):
            TimelineManifest.model_validate(data)

    def test_manifest_video_source_span_within_one_frame_accepted(self) -> None:
        data = _canonical_manifest_dict()
        # duration_frames is 204; (19.2 - 12.4) * 30 = 204.0; shifting source_out by 1/30s -> 205.0 (diff == 1.0)
        new_out = 12.4 + 205 / 30
        data["visual_tracks"][2]["source_out_sec"] = new_out
        data["audio_plan"]["clip_audio_events"][0]["source_out_sec"] = new_out
        manifest = TimelineManifest.model_validate(data)
        assert manifest.visual_tracks[2].duration_frames == 204

    def test_youtube_chapter_mismatched_start_frame_rejected(self) -> None:
        data = _canonical_manifest_dict()
        # ch_02 first appears at frame 180, but marker claims start_frame 90
        data["visual_tracks"][2]["chapter_id"] = "ch_02"
        data["youtube_chapters"].append(
            {
                "chapter_id": "ch_02",
                "title": "Second",
                "start_frame": 90,
                "timestamp_str": "00:03",
            }
        )
        with pytest.raises(ValidationError, match="first visual track timeline_start_frame"):
            TimelineManifest.model_validate(data)

    def test_interleaved_chapters_in_visual_tracks_rejected(self) -> None:
        data = _canonical_manifest_dict()
        # ch_01 -> ch_02 -> ch_01 (non-contiguous)
        data["visual_tracks"][1]["chapter_id"] = "ch_02"
        with pytest.raises(ValidationError, match="contiguous"):
            TimelineManifest.model_validate(data)

    def test_voiceover_event_ending_past_total_frames_rejected(self) -> None:
        data = _canonical_manifest_dict()
        vo = data["audio_plan"]["voiceover_events"][0]
        vo["timeline_end_frame"] = 385
        vo["timeline_end_sec"] = round(385 / 30, 6)
        with pytest.raises(ValidationError, match="<= total_frames"):
            TimelineManifest.model_validate(data)

    def test_music_event_ending_past_total_frames_rejected(self) -> None:
        data = _canonical_manifest_dict()
        music = data["audio_plan"]["music_events"][0]
        music["timeline_end_frame"] = 385
        music["timeline_end_sec"] = round(385 / 30, 6)
        with pytest.raises(ValidationError, match="<= total_frames"):
            TimelineManifest.model_validate(data)

    def test_clip_audio_event_ending_past_total_frames_rejected(self) -> None:
        data = _canonical_manifest_dict()
        ev = data["audio_plan"]["clip_audio_events"][0]
        ev["timeline_end_frame"] = 385
        ev["timeline_end_sec"] = round(385 / 30, 6)
        with pytest.raises(ValidationError, match="<= total_frames"):
            TimelineManifest.model_validate(data)

    @pytest.mark.parametrize("bad_float", [float("nan"), float("inf"), float("-inf")])
    def test_manifest_nan_and_inf_floats_rejected(self, bad_float: float) -> None:
        data = _canonical_manifest_dict()
        data["total_duration_sec"] = bad_float
        with pytest.raises(ValidationError):
            TimelineManifest.model_validate(data)

        data2 = _canonical_manifest_dict()
        data2["audio_plan"]["clip_audio_events"][0]["speech_or_laughter_timeline_sec"] = [
            [7.2, bad_float]
        ]
        with pytest.raises(ValidationError):
            TimelineManifest.model_validate(data2)

    @pytest.mark.parametrize("bad_bool", ["no", 1])
    def test_manifest_strict_bool_rejects_non_bools(self, bad_bool: Any) -> None:
        data = _canonical_manifest_dict()
        data["visual_tracks"][2]["muted_in_remotion"] = bad_bool
        with pytest.raises(ValidationError):
            TimelineManifest.model_validate(data)

        data2 = _canonical_manifest_dict()
        data2["audio_plan"]["clip_audio_events"][0]["isolate_vocals_demucs"] = bad_bool
        with pytest.raises(ValidationError):
            TimelineManifest.model_validate(data2)


def test_build_brief_json_examples_validate() -> None:
    """Both ~~~json example blocks in BUILD_BRIEF.md must validate against canonical schemas."""
    brief_path = Path(__file__).resolve().parent.parent / "BUILD_BRIEF.md"
    text = brief_path.read_text(encoding="utf-8")
    blocks = re.findall(r"~~~json\n(.*?)\n~~~", text, flags=re.DOTALL)
    assert len(blocks) == 2, f"Expected 2 ~~~json blocks in BUILD_BRIEF.md, found {len(blocks)}"

    storyboard = Storyboard.model_validate(json.loads(blocks[0]))
    manifest = TimelineManifest.model_validate(json.loads(blocks[1]))

    assert storyboard.schema_version == "2.3"
    assert manifest.schema_version == "2.3"
