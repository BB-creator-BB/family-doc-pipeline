"""Canonical Pydantic v2 data contracts for storyboard.json and timeline_manifest.json.

Implements Schema 1 (Storyboard) and Schema 2 (TimelineManifest) along with all
mandatory schema, privacy, dual-cut, and frame-accuracy invariants defined in
BUILD_BRIEF.md (v2.3 Final).
"""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

SCHEMA_VERSION: Literal["2.3"] = "2.3"
VIDEO_DURATION_TOLERANCE_SEC = 0.05
TIMELINE_SEC_TOLERANCE_SEC = 0.001
FLOAT_EPSILON = 1e-9

CutName = Literal["local_master", "youtube_safe"]
MediaType = Literal["photo", "video", "motion_photo"]
Treatment = Literal["ken_burns", "trim", "native_motion"]
ExportScope = Literal["local_only", "both"]
LayoutType = Literal["fullscreen", "vertical_ambient_blur"]
TransitionType = Literal["cross_dissolve", "cut", "fade_to_black"]
StoryboardStatus = Literal["draft", "pending_review", "approved", "locked"]

_TIMESTAMP_RE = re.compile(r"[0-9]{2,}:[0-9]{2}(?::[0-9]{2})?")


def _parse_timestamp_sec(value: str) -> int:
    """Parse MM:SS or HH:MM:SS timestamp into total seconds with strict range checks."""
    if not _TIMESTAMP_RE.fullmatch(value):
        raise ValueError(f"timestamp_str '{value}' must match MM:SS or HH:MM:SS format")
    parts = [int(p) for p in value.split(":")]
    if len(parts) == 2:
        minutes, seconds = parts
        if not (0 <= seconds < 60):
            raise ValueError(f"timestamp_str '{value}' seconds must be in 00..59")
        return minutes * 60 + seconds
    hours, minutes, seconds = parts
    if not (0 <= minutes < 60 and 0 <= seconds < 60):
        raise ValueError(f"timestamp_str '{value}' minutes and seconds must be in 00..59")
    return hours * 3600 + minutes * 60 + seconds


class StrictModel(BaseModel):
    """Base model disallowing unknown fields and NaN/Inf floats."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


# ---------------------------------------------------------------------------
# Schema 1: storyboard.json (Editable Source of Truth)
# ---------------------------------------------------------------------------


class TransitionOut(StrictModel):
    """Transition leaving a storyboard clip."""

    type: TransitionType = "cross_dissolve"
    duration_sec: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_transition_duration(self) -> TransitionOut:
        if self.type in ("cross_dissolve", "fade_to_black") and self.duration_sec <= 0.0:
            raise ValueError(f"{self.type} transition_out must have duration_sec > 0.0")
        if self.type == "cut" and self.duration_sec != 0.0:
            raise ValueError("cut transition_out must have duration_sec == 0.0")
        return self


def _transition_overlap_sec(transition: TransitionOut | None) -> float:
    """Return overlap seconds contributed by a transition (cross_dissolve only)."""
    if transition is not None and transition.type == "cross_dissolve":
        return transition.duration_sec
    return 0.0


class ClipCandidate(StrictModel):
    """Media asset specification shared by primary clips, alternates, and substitutes."""

    asset_id: str = Field(min_length=1)
    media_type: MediaType
    treatment: Treatment
    people: list[str] = Field(default_factory=list)
    start_sec: float | None = None
    end_sec: float | None = None
    duration_sec: float = Field(gt=0.0)
    # Fail-closed privacy defaults matching BUILD_BRIEF.md Section 2
    cloud_blocked: StrictBool = True
    safety_override_by_human: StrictBool = False
    youtube_review: StrictBool = False
    youtube_approved: StrictBool = False
    export_scope: ExportScope = "local_only"
    ducking_intervals_sec: list[tuple[float, float]] = Field(default_factory=list)
    isolate_vocals_demucs: StrictBool = False

    @model_validator(mode="after")
    def _validate_candidate_invariants(self) -> ClipCandidate:
        # Invariant 2: human approval clears cloud_blocked to False; cloud_blocked=True
        # with safety_override_by_human=True is contradictory, and cloud_blocked=True
        # always forces export_scope='local_only'.
        if self.cloud_blocked and self.safety_override_by_human:
            raise ValueError(
                "cloud_blocked=True with safety_override_by_human=True is contradictory; "
                "human approval must clear cloud_blocked to False"
            )
        if self.cloud_blocked and self.export_scope != "local_only":
            raise ValueError("cloud_blocked=True requires export_scope='local_only'")

        # Invariant 3: unapproved youtube_review forces local_only.
        if self.youtube_review and not self.youtube_approved:
            if self.export_scope != "local_only":
                raise ValueError(
                    "youtube_review=True with youtube_approved=False requires export_scope='local_only'"
                )

        # Invariants 5 & 6: media_type <-> treatment & trim bounds.
        if self.media_type == "video":
            if self.treatment != "trim":
                raise ValueError("media_type='video' requires treatment='trim'")
            if self.start_sec is None or self.end_sec is None:
                raise ValueError("media_type='video' requires non-null start_sec and end_sec")
            if not (0.0 <= self.start_sec < self.end_sec):
                raise ValueError("video clip must satisfy 0.0 <= start_sec < end_sec")
            trimmed = self.end_sec - self.start_sec
            if abs(trimmed - self.duration_sec) > VIDEO_DURATION_TOLERANCE_SEC + FLOAT_EPSILON:
                raise ValueError(
                    f"video duration_sec ({self.duration_sec}) must match end_sec - start_sec "
                    f"({trimmed}) within {VIDEO_DURATION_TOLERANCE_SEC}s"
                )
        elif self.media_type == "photo":
            if self.treatment != "ken_burns":
                raise ValueError("media_type='photo' requires treatment='ken_burns'")
            if self.start_sec is not None or self.end_sec is not None:
                raise ValueError("media_type='photo' must have start_sec=None and end_sec=None")
        elif self.media_type == "motion_photo":
            if self.treatment not in ("native_motion", "ken_burns"):
                raise ValueError(
                    "media_type='motion_photo' requires treatment in ('native_motion', 'ken_burns')"
                )
            if self.start_sec is not None or self.end_sec is not None:
                raise ValueError(
                    "media_type='motion_photo' must have start_sec=None and end_sec=None"
                )

        # Invariant 7: ducking intervals within [0, duration_sec].
        for start, end in self.ducking_intervals_sec:
            if not (0.0 <= start < end <= self.duration_sec):
                raise ValueError(
                    f"ducking interval [{start}, {end}] must satisfy 0.0 <= s < e <= duration_sec ({self.duration_sec})"
                )

        return self


class StoryboardClip(ClipCandidate):
    """Primary clip slot inside a storyboard chapter."""

    slot_id: str = Field(min_length=1)
    transition_out: TransitionOut | None = None
    lower_third: str | None = None
    approved: StrictBool = False
    youtube_safe_substitute: ClipCandidate | None = None
    alternates: list[ClipCandidate] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_slot_invariants(self) -> StoryboardClip:
        # Invariant 9 (self duration check).
        if self.transition_out is not None:
            if self.transition_out.duration_sec >= self.duration_sec:
                raise ValueError(
                    f"slot '{self.slot_id}' transition_out.duration_sec ({self.transition_out.duration_sec}) "
                    f"must be strictly less than duration_sec ({self.duration_sec})"
                )

        # Whenever a youtube_safe_substitute is provided, it must itself be clean for YouTube
        # and reference a distinct asset_id (never self-substituting a local_only asset).
        if self.youtube_safe_substitute is not None:
            sub = self.youtube_safe_substitute
            if sub.asset_id == self.asset_id:
                raise ValueError(
                    f"slot '{self.slot_id}' youtube_safe_substitute must reference a different asset_id"
                )
            if sub.cloud_blocked:
                raise ValueError(
                    f"slot '{self.slot_id}' youtube_safe_substitute must have cloud_blocked=False"
                )
            if sub.export_scope != "both":
                raise ValueError(
                    f"slot '{self.slot_id}' youtube_safe_substitute must have export_scope='both'"
                )
            if (
                self.transition_out is not None
                and self.transition_out.duration_sec >= sub.duration_sec
            ):
                raise ValueError(
                    f"slot '{self.slot_id}' transition_out.duration_sec "
                    f"({self.transition_out.duration_sec}) must be strictly less than "
                    f"youtube_safe_substitute duration_sec ({sub.duration_sec})"
                )

        return self


class Voiceover(StrictModel):
    """Chapter voiceover anchored to a specific slot."""

    vo_id: str = Field(min_length=1)
    audio_path: str = Field(min_length=1)
    anchor_slot_id: str = Field(min_length=1)
    offset_sec: float = Field(default=0.0, ge=0.0)
    duration_sec: float = Field(gt=0.0)
    transcript: str = ""


class SoundtrackTrack(StrictModel):
    """Soundtrack cue spanning one or more chapters."""

    track_id: str = Field(min_length=1)
    mood_prompt: str = Field(min_length=1)
    chapter_ids: list[str] = Field(min_length=1)
    audio_path: str | None = None
    base_gain_db: float = -8.0
    crossfade_sec: float = Field(default=2.0, ge=0.0)


class Chapter(StrictModel):
    """Story chapter containing ordered clips and optional voiceovers."""

    chapter_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    date_label: str = ""
    location_label: str = ""
    source_cluster_ids: list[str] = Field(default_factory=list)
    title_card_sec: float = Field(default=3.0, ge=0.0)
    approved: StrictBool = False
    voiceovers: list[Voiceover] = Field(default_factory=list)
    clips: list[StoryboardClip] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_chapter_invariants(self) -> Chapter:
        # Invariant 8 (chapter-local voiceover anchors).
        slot_ids = {clip.slot_id for clip in self.clips}
        for vo in self.voiceovers:
            if vo.anchor_slot_id not in slot_ids:
                raise ValueError(
                    f"voiceover '{vo.vo_id}' references unknown anchor_slot_id "
                    f"'{vo.anchor_slot_id}' in chapter '{self.chapter_id}'"
                )

        # Invariant 9 (adjacent cross_dissolve overlap bounds within chapter;
        # fade_to_black and cut have 0 overlap and do not count toward 3-way overlap).
        for idx, curr in enumerate(self.clips):
            prev_overlap = (
                _transition_overlap_sec(self.clips[idx - 1].transition_out) if idx > 0 else 0.0
            )
            curr_overlap = _transition_overlap_sec(curr.transition_out)
            if prev_overlap + curr_overlap > curr.duration_sec + FLOAT_EPSILON:
                raise ValueError(
                    f"slot '{curr.slot_id}' incoming + outgoing transitions "
                    f"({prev_overlap + curr_overlap}) exceed duration_sec ({curr.duration_sec})"
                )
            if curr.youtube_safe_substitute is not None:
                sub_dur = curr.youtube_safe_substitute.duration_sec
                if prev_overlap + curr_overlap > sub_dur + FLOAT_EPSILON:
                    raise ValueError(
                        f"slot '{curr.slot_id}' incoming + outgoing transitions "
                        f"({prev_overlap + curr_overlap}) exceed youtube_safe_substitute "
                        f"duration_sec ({sub_dur})"
                    )
            if idx + 1 < len(self.clips) and curr_overlap > 0.0:
                nxt = self.clips[idx + 1]
                if curr_overlap >= nxt.duration_sec:
                    raise ValueError(
                        f"slot '{curr.slot_id}' transition_out.duration_sec "
                        f"({curr_overlap}) must be strictly less than "
                        f"next slot '{nxt.slot_id}' duration_sec ({nxt.duration_sec})"
                    )
                if nxt.youtube_safe_substitute is not None:
                    nxt_sub_dur = nxt.youtube_safe_substitute.duration_sec
                    if curr_overlap >= nxt_sub_dur:
                        raise ValueError(
                            f"slot '{curr.slot_id}' transition_out.duration_sec ({curr_overlap}) "
                            f"must be strictly less than next slot '{nxt.slot_id}' "
                            f"youtube_safe_substitute duration_sec ({nxt_sub_dur})"
                        )

        return self


class Storyboard(StrictModel):
    """Canonical editable storyboard.json contract (Schema 1)."""

    schema_version: Literal["2.3"] = SCHEMA_VERSION
    year: int = Field(ge=1900, le=2100)
    status: StoryboardStatus = "pending_review"
    cuts: list[CutName] = Field(min_length=1)
    fps: Literal[30] = 30
    target_duration_sec: float = Field(gt=0.0)
    year_context_file: str | None = None
    soundtrack: list[SoundtrackTrack] = Field(default_factory=list)
    chapters: list[Chapter] = Field(min_length=1)

    @field_validator("cuts")
    @classmethod
    def _validate_cuts_unique(cls, value: list[CutName]) -> list[CutName]:
        # Invariant 1: non-empty, valid literals (enforced by CutName), no duplicates.
        if len(value) != len(set(value)):
            raise ValueError("cuts must not contain duplicate cut names")
        return value

    @model_validator(mode="after")
    def _validate_storyboard_invariants(self) -> Storyboard:
        has_youtube_cut = "youtube_safe" in self.cuts

        # Invariant 8: unique chapter_id, unique slot_id across storyboard,
        # unique vo_id / track_id, and valid soundtrack chapter_ids.
        seen_chapter_ids: set[str] = set()
        seen_slot_ids: set[str] = set()
        seen_vo_ids: set[str] = set()
        seen_track_ids: set[str] = set()
        asset_safety_flags: dict[str, tuple[bool, bool, bool, bool]] = {}

        def _check_asset_safety_consistency(candidate: ClipCandidate, context: str) -> None:
            flags = (
                candidate.cloud_blocked,
                candidate.safety_override_by_human,
                candidate.youtube_review,
                candidate.youtube_approved,
            )
            existing = asset_safety_flags.get(candidate.asset_id)
            if existing is None:
                asset_safety_flags[candidate.asset_id] = flags
            elif existing != flags:
                raise ValueError(
                    f"inconsistent safety flags for asset_id '{candidate.asset_id}' at "
                    f"{context}: expected {existing}, got {flags}"
                )

        for chapter in self.chapters:
            if chapter.chapter_id in seen_chapter_ids:
                raise ValueError(f"duplicate chapter_id '{chapter.chapter_id}'")
            seen_chapter_ids.add(chapter.chapter_id)

            for vo in chapter.voiceovers:
                if vo.vo_id in seen_vo_ids:
                    raise ValueError(f"duplicate vo_id '{vo.vo_id}'")
                seen_vo_ids.add(vo.vo_id)

            for clip in chapter.clips:
                if clip.slot_id in seen_slot_ids:
                    raise ValueError(f"duplicate slot_id '{clip.slot_id}'")
                seen_slot_ids.add(clip.slot_id)

                _check_asset_safety_consistency(clip, f"slot '{clip.slot_id}'")
                if clip.youtube_safe_substitute is not None:
                    _check_asset_safety_consistency(
                        clip.youtube_safe_substitute,
                        f"slot '{clip.slot_id}' youtube_safe_substitute",
                    )
                for alt_idx, alt in enumerate(clip.alternates):
                    _check_asset_safety_consistency(
                        alt,
                        f"slot '{clip.slot_id}' alternates[{alt_idx}]",
                    )

                # Invariant 4: local_only slots require a clean youtube_safe_substitute
                # whenever youtube_safe is in cuts.
                if clip.export_scope == "local_only" and has_youtube_cut:
                    if clip.youtube_safe_substitute is None:
                        raise ValueError(
                            f"slot '{clip.slot_id}' has export_scope='local_only' with "
                            "'youtube_safe' in cuts, so youtube_safe_substitute is required"
                        )

        for track in self.soundtrack:
            if track.track_id in seen_track_ids:
                raise ValueError(f"duplicate track_id '{track.track_id}'")
            seen_track_ids.add(track.track_id)
            for cid in track.chapter_ids:
                if cid not in seen_chapter_ids:
                    raise ValueError(
                        f"soundtrack track '{track.track_id}' references unknown chapter_id '{cid}'"
                    )

        # Final clip of the final chapter cannot cross-dissolve into nothing.
        final_clip = self.chapters[-1].clips[-1]
        if (
            final_clip.transition_out is not None
            and final_clip.transition_out.type == "cross_dissolve"
        ):
            raise ValueError(
                f"final slot '{final_clip.slot_id}' cannot have a cross_dissolve transition_out"
            )

        # Invariant 9 across chapter boundaries (cross_dissolve only; within-chapter checks run in Chapter).
        for ch_idx in range(len(self.chapters) - 1):
            last_clip = self.chapters[ch_idx].clips[-1]
            t_dur = _transition_overlap_sec(last_clip.transition_out)
            if t_dur == 0.0:
                continue
            next_ch = self.chapters[ch_idx + 1]
            if next_ch.title_card_sec > 0.0:
                if t_dur >= next_ch.title_card_sec:
                    raise ValueError(
                        f"slot '{last_clip.slot_id}' transition_out.duration_sec ({t_dur}) "
                        f"must be strictly less than next chapter '{next_ch.chapter_id}' "
                        f"title_card_sec ({next_ch.title_card_sec})"
                    )
            else:
                nxt = next_ch.clips[0]
                if t_dur >= nxt.duration_sec:
                    raise ValueError(
                        f"slot '{last_clip.slot_id}' transition_out.duration_sec ({t_dur}) "
                        f"must be strictly less than next slot '{nxt.slot_id}' "
                        f"duration_sec ({nxt.duration_sec})"
                    )
                if nxt.youtube_safe_substitute is not None:
                    nxt_sub_dur = nxt.youtube_safe_substitute.duration_sec
                    if t_dur >= nxt_sub_dur:
                        raise ValueError(
                            f"slot '{last_clip.slot_id}' transition_out.duration_sec ({t_dur}) "
                            f"must be strictly less than next slot '{nxt.slot_id}' "
                            f"youtube_safe_substitute duration_sec ({nxt_sub_dur})"
                        )
                nxt_out = _transition_overlap_sec(nxt.transition_out)
                if t_dur + nxt_out > nxt.duration_sec + FLOAT_EPSILON:
                    raise ValueError(
                        f"slot '{nxt.slot_id}' incoming + outgoing transitions "
                        f"({t_dur + nxt_out}) exceed duration_sec ({nxt.duration_sec})"
                    )
                if nxt.youtube_safe_substitute is not None:
                    nxt_sub_dur = nxt.youtube_safe_substitute.duration_sec
                    if t_dur + nxt_out > nxt_sub_dur + FLOAT_EPSILON:
                        raise ValueError(
                            f"slot '{nxt.slot_id}' incoming + outgoing transitions "
                            f"({t_dur + nxt_out}) exceed youtube_safe_substitute "
                            f"duration_sec ({nxt_sub_dur})"
                        )

        return self


# ---------------------------------------------------------------------------
# Schema 2: timeline_manifest.{cut_name}.json (Compiled Frame-Accurate Truth)
# ---------------------------------------------------------------------------


class Resolution(StrictModel):
    """Output video dimensions in pixels."""

    width: int = Field(gt=0)
    height: int = Field(gt=0)


class YouTubeChapterMarker(StrictModel):
    """Compiled chapter marker aligned to integer frames."""

    chapter_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    start_frame: int = Field(ge=0)
    timestamp_str: str = Field(min_length=5)

    @field_validator("timestamp_str")
    @classmethod
    def _validate_timestamp_format(cls, value: str) -> str:
        _parse_timestamp_sec(value)
        return value


class ManifestTransition(StrictModel):
    """Frame-quantized transition on a visual track item."""

    type: TransitionType = "cross_dissolve"
    frames: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_transition_frames(self) -> ManifestTransition:
        if self.type in ("cross_dissolve", "fade_to_black") and self.frames <= 0:
            raise ValueError(f"{self.type} transition must have frames > 0")
        if self.type == "cut" and self.frames != 0:
            raise ValueError("cut transition must have frames == 0")
        return self


def _manifest_transition_overlap_frames(transition: ManifestTransition | None) -> int:
    """Return overlap frames contributed by a transition (cross_dissolve only)."""
    if transition is not None and transition.type == "cross_dissolve":
        return transition.frames
    return 0


class VisualTrackBase(StrictModel):
    """Shared frame-timing fields for all visual_tracks items."""

    item_id: str = Field(min_length=1)
    chapter_id: str = Field(min_length=1)
    timeline_start_frame: int = Field(ge=0)
    timeline_end_frame: int = Field(gt=0)
    duration_frames: int = Field(gt=0)
    transition_in: ManifestTransition | None = None
    transition_out: ManifestTransition | None = None

    @model_validator(mode="after")
    def _validate_frame_bounds(self) -> VisualTrackBase:
        # Manifest Invariant 1: duration_frames == timeline_end_frame - timeline_start_frame > 0.
        expected = self.timeline_end_frame - self.timeline_start_frame
        if expected <= 0 or self.duration_frames != expected:
            raise ValueError(
                f"visual item '{self.item_id}' must satisfy duration_frames ({self.duration_frames}) "
                f"== timeline_end_frame ({self.timeline_end_frame}) - "
                f"timeline_start_frame ({self.timeline_start_frame}) > 0"
            )
        in_frames = self.transition_in.frames if self.transition_in is not None else 0
        out_frames = self.transition_out.frames if self.transition_out is not None else 0
        if self.transition_in is not None and in_frames >= self.duration_frames:
            raise ValueError(
                f"visual item '{self.item_id}' transition_in.frames ({in_frames}) "
                f"must be strictly less than duration_frames ({self.duration_frames})"
            )
        if self.transition_out is not None and out_frames >= self.duration_frames:
            raise ValueError(
                f"visual item '{self.item_id}' transition_out.frames ({out_frames}) "
                f"must be strictly less than duration_frames ({self.duration_frames})"
            )
        # Only cross_dissolve contributes to 3-way clip overlap.
        in_overlap = _manifest_transition_overlap_frames(self.transition_in)
        out_overlap = _manifest_transition_overlap_frames(self.transition_out)
        if in_overlap + out_overlap > self.duration_frames:
            raise ValueError(
                f"visual item '{self.item_id}' transition_in + transition_out "
                f"({in_overlap + out_overlap}) exceeds duration_frames ({self.duration_frames})"
            )
        return self


class TitleCardTrackItem(VisualTrackBase):
    """Chapter title card entry in visual_tracks."""

    kind: Literal["title_card"]
    title: str = Field(min_length=1)
    subtitle: str | None = None


class ClipTrackItem(VisualTrackBase):
    """Compiled photo, video, or motion_photo clip entry in visual_tracks."""

    kind: Literal["clip"]
    asset_id: str = Field(min_length=1)
    asset_path: str = Field(min_length=1)
    motion_clip_path: str | None = None
    motion_duration_frames: int | None = None
    media_type: MediaType
    treatment: Treatment
    layout: LayoutType
    source_in_sec: float | None = None
    source_out_sec: float | None = None
    lower_third: str | None = None
    # Manifest Invariant 5: all clips must render muted in Remotion.
    muted_in_remotion: StrictBool = True

    @model_validator(mode="after")
    def _validate_clip_track_invariants(self) -> ClipTrackItem:
        if not self.muted_in_remotion:
            raise ValueError(f"clip item '{self.item_id}' must have muted_in_remotion=True")
        if self.media_type == "video":
            if self.treatment != "trim":
                raise ValueError(f"video item '{self.item_id}' requires treatment='trim'")
            if self.source_in_sec is None or self.source_out_sec is None:
                raise ValueError(
                    f"video item '{self.item_id}' requires non-null source_in_sec and source_out_sec"
                )
            if not (0.0 <= self.source_in_sec < self.source_out_sec):
                raise ValueError(
                    f"video item '{self.item_id}' must satisfy 0.0 <= source_in_sec < source_out_sec"
                )
        elif self.media_type == "photo":
            if self.treatment != "ken_burns":
                raise ValueError(f"photo item '{self.item_id}' requires treatment='ken_burns'")
            if self.source_in_sec is not None or self.source_out_sec is not None:
                raise ValueError(
                    f"photo item '{self.item_id}' must have source_in_sec=None and source_out_sec=None"
                )
        elif self.media_type == "motion_photo":
            if self.treatment not in ("native_motion", "ken_burns"):
                raise ValueError(
                    f"motion_photo item '{self.item_id}' requires treatment in ('native_motion', 'ken_burns')"
                )
            if self.source_in_sec is not None or self.source_out_sec is not None:
                raise ValueError(
                    f"motion_photo item '{self.item_id}' must have source_in_sec=None and source_out_sec=None"
                )

        # Manifest Invariant 6: native_motion requires motion_clip_path and valid frame count.
        if self.treatment == "native_motion":
            if not self.motion_clip_path:
                raise ValueError(
                    f"native_motion item '{self.item_id}' requires non-null motion_clip_path"
                )
            if self.motion_duration_frames is None:
                raise ValueError(
                    f"native_motion item '{self.item_id}' requires non-null motion_duration_frames"
                )
            if not (0 < self.motion_duration_frames <= self.duration_frames):
                raise ValueError(
                    f"native_motion item '{self.item_id}' must satisfy "
                    f"0 < motion_duration_frames ({self.motion_duration_frames}) <= "
                    f"duration_frames ({self.duration_frames})"
                )
        else:
            if self.motion_clip_path is not None or self.motion_duration_frames is not None:
                raise ValueError(
                    f"non-native_motion item '{self.item_id}' must have "
                    "motion_clip_path=None and motion_duration_frames=None"
                )

        return self


VisualTrackItem = Annotated[TitleCardTrackItem | ClipTrackItem, Field(discriminator="kind")]


class DuckingRules(StrictModel):
    """3-tier deterministic envelope ducking configuration."""

    music_under_voiceover_db: float = Field(default=-16.0, le=0.0)
    music_under_speech_or_laughter_db: float = Field(default=-14.0, le=0.0)
    clip_audio_under_voiceover_db: float = Field(default=-14.0, le=0.0)
    ramp_sec: float = Field(default=0.25, gt=0.0)


class TimedAudioEventBase(StrictModel):
    """Shared frame/second timing for audio_plan events."""

    audio_path: str = Field(min_length=1)
    timeline_start_frame: int = Field(ge=0)
    timeline_end_frame: int = Field(gt=0)
    timeline_start_sec: float = Field(ge=0.0)
    timeline_end_sec: float = Field(gt=0.0)

    @model_validator(mode="after")
    def _validate_audio_event_order(self) -> TimedAudioEventBase:
        if self.timeline_start_frame >= self.timeline_end_frame:
            raise ValueError("audio event must satisfy timeline_start_frame < timeline_end_frame")
        if self.timeline_start_sec >= self.timeline_end_sec:
            raise ValueError("audio event must satisfy timeline_start_sec < timeline_end_sec")
        return self


class VoiceoverEvent(TimedAudioEventBase):
    """Compiled Tier 1 voiceover event."""

    vo_id: str = Field(min_length=1)
    pre_norm_lufs: float = Field(default=-16.0, lt=0.0)


class ClipAudioEvent(TimedAudioEventBase):
    """Compiled Tier 2 clip audio event."""

    item_id: str = Field(min_length=1)
    source_in_sec: float = Field(ge=0.0)
    source_out_sec: float = Field(gt=0.0)
    pre_norm_lufs: float = Field(default=-18.0, lt=0.0)
    fade_in_sec: float = Field(default=0.25, ge=0.0)
    fade_out_sec: float = Field(default=0.25, ge=0.0)
    isolate_vocals_demucs: StrictBool = False
    speech_or_laughter_timeline_sec: list[tuple[float, float]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_clip_audio_event(self) -> ClipAudioEvent:
        if self.source_in_sec >= self.source_out_sec:
            raise ValueError(
                f"clip audio event '{self.item_id}' must satisfy source_in_sec < source_out_sec"
            )
        for start, end in self.speech_or_laughter_timeline_sec:
            if not (
                self.timeline_start_sec - TIMELINE_SEC_TOLERANCE_SEC - FLOAT_EPSILON
                <= start
                < end
                <= self.timeline_end_sec + TIMELINE_SEC_TOLERANCE_SEC + FLOAT_EPSILON
            ):
                raise ValueError(
                    f"clip audio event '{self.item_id}' speech/laughter interval [{start}, {end}] "
                    f"must lie within [{self.timeline_start_sec}, {self.timeline_end_sec}]"
                )
        return self


class MusicEvent(TimedAudioEventBase):
    """Compiled Tier 3 soundtrack event."""

    track_id: str = Field(min_length=1)
    base_gain_db: float = -8.0
    fade_in_sec: float = Field(default=1.0, ge=0.0)
    fade_out_sec: float = Field(default=1.5, ge=0.0)


class AudioPlan(StrictModel):
    """Master audio mixing and mastering specification."""

    sample_rate_hz: Literal[48000] = 48000
    target_lufs: float = Field(default=-14.0, lt=0.0)
    true_peak_db: float = Field(default=-1.5, le=0.0)
    loudness_mode: Literal["static_gain_limiter"] = "static_gain_limiter"
    ducking_rules: DuckingRules = Field(default_factory=DuckingRules)
    voiceover_events: list[VoiceoverEvent] = Field(default_factory=list)
    clip_audio_events: list[ClipAudioEvent] = Field(default_factory=list)
    music_events: list[MusicEvent] = Field(default_factory=list)


class TimelineManifest(StrictModel):
    """Canonical compiled timeline_manifest.{cut_name}.json contract (Schema 2)."""

    schema_version: Literal["2.3"] = SCHEMA_VERSION
    year: int = Field(ge=1900, le=2100)
    cut_name: CutName
    fps: Literal[30] = 30
    resolution: Resolution
    total_frames: int = Field(gt=0)
    total_duration_sec: float = Field(gt=0.0)
    master_audio_path: str = Field(min_length=1)
    youtube_chapters: list[YouTubeChapterMarker] = Field(default_factory=list)
    visual_tracks: list[VisualTrackItem] = Field(min_length=1)
    audio_plan: AudioPlan

    @model_validator(mode="after")
    def _validate_manifest_invariants(self) -> TimelineManifest:
        tracks = self.visual_tracks

        # Manifest Invariant 3: starts at frame 0, ends at total_frames, duration matches fps.
        if tracks[0].timeline_start_frame != 0:
            raise ValueError(
                f"visual_tracks[0].timeline_start_frame must be 0, got {tracks[0].timeline_start_frame}"
            )
        if tracks[0].transition_in is not None and tracks[0].transition_in.type == "cross_dissolve":
            raise ValueError("visual_tracks[0] cannot have a cross_dissolve transition_in")
        if (
            tracks[-1].transition_out is not None
            and tracks[-1].transition_out.type == "cross_dissolve"
        ):
            raise ValueError("visual_tracks[-1] cannot have a cross_dissolve transition_out")

        if self.total_frames != tracks[-1].timeline_end_frame:
            raise ValueError(
                f"total_frames ({self.total_frames}) must equal visual_tracks[-1].timeline_end_frame "
                f"({tracks[-1].timeline_end_frame})"
            )

        expected_total_sec = self.total_frames / self.fps
        if (
            abs(self.total_duration_sec - expected_total_sec)
            > TIMELINE_SEC_TOLERANCE_SEC + FLOAT_EPSILON
        ):
            raise ValueError(
                f"total_duration_sec ({self.total_duration_sec}) must match "
                f"total_frames / fps ({expected_total_sec}) within {TIMELINE_SEC_TOLERANCE_SEC}s"
            )

        # Unique item_ids, contiguous chapters, video source-span check, and
        # Manifest Invariant 2 (adjacent transition overlap math: cross_dissolve only).
        track_by_id: dict[str, VisualTrackItem] = {}
        chapter_first_start: dict[str, int] = {}
        closed_chapters: set[str] = set()
        current_chapter: str | None = None
        for idx, item in enumerate(tracks):
            if item.item_id in track_by_id:
                raise ValueError(f"duplicate visual_tracks item_id '{item.item_id}'")
            track_by_id[item.item_id] = item

            if item.chapter_id != current_chapter:
                if item.chapter_id in closed_chapters:
                    raise ValueError(
                        f"visual_tracks chapters must be contiguous; chapter_id "
                        f"'{item.chapter_id}' reappears at item '{item.item_id}'"
                    )
                if current_chapter is not None:
                    closed_chapters.add(current_chapter)
                current_chapter = item.chapter_id
                chapter_first_start[item.chapter_id] = item.timeline_start_frame

            if item.kind == "clip" and item.media_type == "video":
                assert item.source_in_sec is not None and item.source_out_sec is not None
                expected_video_frames = (item.source_out_sec - item.source_in_sec) * self.fps
                if abs(expected_video_frames - item.duration_frames) > 1.0 + FLOAT_EPSILON:
                    raise ValueError(
                        f"video item '{item.item_id}' source span "
                        f"({item.source_out_sec - item.source_in_sec}s == {expected_video_frames} "
                        f"frames at {self.fps} fps) must match duration_frames "
                        f"({item.duration_frames}) within 1.0 frame"
                    )

            if idx > 0:
                prev = tracks[idx - 1]
                overlap = _manifest_transition_overlap_frames(prev.transition_out)
                if overlap > 0:
                    assert prev.transition_out is not None
                    if item.transition_in is None or item.transition_in.frames != overlap:
                        raise ValueError(
                            f"visual item '{item.item_id}' must have transition_in.frames == "
                            f"overlap ({overlap})"
                        )
                    if item.transition_in.type != prev.transition_out.type:
                        raise ValueError(
                            f"visual item '{item.item_id}' transition_in.type "
                            f"('{item.transition_in.type}') must match previous item "
                            f"'{prev.item_id}' transition_out.type ('{prev.transition_out.type}')"
                        )
                else:
                    if item.transition_in is not None and item.transition_in.type == "cross_dissolve":
                        prev_type = (
                            prev.transition_out.type if prev.transition_out is not None else "None"
                        )
                        raise ValueError(
                            f"visual item '{item.item_id}' has transition_in.type "
                            f"('cross_dissolve') despite zero overlap from '{prev.item_id}' "
                            f"(transition_out={prev_type})"
                        )
                expected_start = prev.timeline_end_frame - overlap
                if item.timeline_start_frame != expected_start:
                    raise ValueError(
                        f"visual item '{item.item_id}' timeline_start_frame "
                        f"({item.timeline_start_frame}) must equal previous item "
                        f"'{prev.item_id}' timeline_end_frame ({prev.timeline_end_frame}) "
                        f"- overlap ({overlap}) == {expected_start}"
                    )

        # Chapter marker ordering, bounds, uniqueness, chapter existence, exact start_frame
        # alignment with visual_tracks, and floor timestamp alignment.
        if self.youtube_chapters and self.youtube_chapters[0].start_frame != 0:
            raise ValueError(
                f"first youtube_chapters marker '{self.youtube_chapters[0].chapter_id}' "
                f"must start at start_frame == 0 ('00:00'), got "
                f"{self.youtube_chapters[0].start_frame}"
            )

        prev_marker_frame = -1
        seen_marker_chapters: set[str] = set()
        for marker in self.youtube_chapters:
            if marker.chapter_id in seen_marker_chapters:
                raise ValueError(f"duplicate youtube_chapters chapter_id '{marker.chapter_id}'")
            seen_marker_chapters.add(marker.chapter_id)
            if marker.chapter_id not in chapter_first_start:
                raise ValueError(
                    f"youtube_chapters marker '{marker.chapter_id}' does not match any "
                    "chapter_id in visual_tracks"
                )
            if marker.start_frame >= self.total_frames:
                raise ValueError(
                    f"youtube_chapters marker '{marker.chapter_id}' start_frame "
                    f"({marker.start_frame}) must be < total_frames ({self.total_frames})"
                )
            if marker.start_frame <= prev_marker_frame:
                raise ValueError(
                    "youtube_chapters markers must have strictly ascending start_frame values"
                )
            expected_chapter_start = chapter_first_start[marker.chapter_id]
            if marker.start_frame != expected_chapter_start:
                raise ValueError(
                    f"youtube_chapters marker '{marker.chapter_id}' start_frame "
                    f"({marker.start_frame}) must equal chapter's first visual track "
                    f"timeline_start_frame ({expected_chapter_start})"
                )
            ts_sec = _parse_timestamp_sec(marker.timestamp_str)
            expected_sec = marker.start_frame // self.fps
            if ts_sec != expected_sec:
                raise ValueError(
                    f"youtube_chapters marker '{marker.chapter_id}' timestamp_str "
                    f"'{marker.timestamp_str}' ({ts_sec}s) does not match start_frame "
                    f"{marker.start_frame} at {self.fps} fps (expected {expected_sec}s)"
                )
            prev_marker_frame = marker.start_frame

        # Manifest Invariant 4: all audio event bounds, frame/second alignment + clip_audio_events match.
        def _check_event_alignment(event: TimedAudioEventBase, label: str) -> None:
            if event.timeline_end_frame > self.total_frames:
                raise ValueError(
                    f"{label} timeline_end_frame ({event.timeline_end_frame}) must be "
                    f"<= total_frames ({self.total_frames})"
                )
            exp_start = event.timeline_start_frame / self.fps
            exp_end = event.timeline_end_frame / self.fps
            if (
                abs(event.timeline_start_sec - exp_start)
                > TIMELINE_SEC_TOLERANCE_SEC + FLOAT_EPSILON
            ):
                raise ValueError(
                    f"{label} timeline_start_sec ({event.timeline_start_sec}) must match "
                    f"timeline_start_frame / fps ({exp_start}) within {TIMELINE_SEC_TOLERANCE_SEC}s"
                )
            if abs(event.timeline_end_sec - exp_end) > TIMELINE_SEC_TOLERANCE_SEC + FLOAT_EPSILON:
                raise ValueError(
                    f"{label} timeline_end_sec ({event.timeline_end_sec}) must match "
                    f"timeline_end_frame / fps ({exp_end}) within {TIMELINE_SEC_TOLERANCE_SEC}s"
                )

        for vo in self.audio_plan.voiceover_events:
            _check_event_alignment(vo, f"voiceover_event '{vo.vo_id}'")

        for music in self.audio_plan.music_events:
            _check_event_alignment(music, f"music_event '{music.track_id}'")

        seen_clip_audio_ids: set[str] = set()
        for clip_ev in self.audio_plan.clip_audio_events:
            _check_event_alignment(clip_ev, f"clip_audio_event '{clip_ev.item_id}'")
            if clip_ev.item_id in seen_clip_audio_ids:
                raise ValueError(f"duplicate clip_audio_event for item_id '{clip_ev.item_id}'")
            seen_clip_audio_ids.add(clip_ev.item_id)

            visual = track_by_id.get(clip_ev.item_id)
            if visual is None:
                raise ValueError(
                    f"clip_audio_event '{clip_ev.item_id}' does not match any visual_tracks item"
                )
            if visual.kind != "clip":
                raise ValueError(
                    f"clip_audio_event '{clip_ev.item_id}' must reference a kind='clip' visual item"
                )
            if visual.media_type == "photo":
                raise ValueError(
                    f"clip_audio_event '{clip_ev.item_id}' cannot reference a static photo item"
                )
            if (
                clip_ev.timeline_start_frame != visual.timeline_start_frame
                or clip_ev.timeline_end_frame != visual.timeline_end_frame
            ):
                raise ValueError(
                    f"clip_audio_event '{clip_ev.item_id}' frames "
                    f"[{clip_ev.timeline_start_frame}, {clip_ev.timeline_end_frame}] must match "
                    f"visual_tracks frames [{visual.timeline_start_frame}, {visual.timeline_end_frame}]"
                )
            if visual.source_in_sec is not None and visual.source_out_sec is not None:
                if (
                    abs(clip_ev.source_in_sec - visual.source_in_sec)
                    > TIMELINE_SEC_TOLERANCE_SEC + FLOAT_EPSILON
                    or abs(clip_ev.source_out_sec - visual.source_out_sec)
                    > TIMELINE_SEC_TOLERANCE_SEC + FLOAT_EPSILON
                ):
                    raise ValueError(
                        f"clip_audio_event '{clip_ev.item_id}' source trim "
                        f"[{clip_ev.source_in_sec}, {clip_ev.source_out_sec}] must match "
                        f"visual_tracks source trim [{visual.source_in_sec}, {visual.source_out_sec}]"
                    )

        return self


__all__ = [
    "AudioPlan",
    "Chapter",
    "ClipAudioEvent",
    "ClipCandidate",
    "ClipTrackItem",
    "CutName",
    "DuckingRules",
    "ExportScope",
    "LayoutType",
    "ManifestTransition",
    "MediaType",
    "MusicEvent",
    "Resolution",
    "SCHEMA_VERSION",
    "SoundtrackTrack",
    "Storyboard",
    "StoryboardClip",
    "StoryboardStatus",
    "TIMELINE_SEC_TOLERANCE_SEC",
    "TimelineManifest",
    "TitleCardTrackItem",
    "TransitionOut",
    "TransitionType",
    "Treatment",
    "VIDEO_DURATION_TOLERANCE_SEC",
    "VisualTrackItem",
    "Voiceover",
    "VoiceoverEvent",
    "YouTubeChapterMarker",
]
