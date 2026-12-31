"""Stage 4 Timeline Compiler: storyboard.json -> frame-accurate timeline_manifest.{cut}.json.

Compiles a validated Schema 1 `Storyboard` into Schema 2 `TimelineManifest` artifacts
at constant 30 fps integer frames, enforcing `archive.db` as the single source of truth
for `youtube_safe` cuts as specified in BUILD_BRIEF.md (v2.3 Final), Sections 2, 4, and 5.
"""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.db import is_youtube_safe_allowed
from src.schemas import (
    SCHEMA_VERSION,
    AudioPlan,
    ClipAudioEvent,
    ClipCandidate,
    ClipTrackItem,
    CutName,
    DuckingRules,
    LayoutType,
    ManifestTransition,
    MusicEvent,
    Resolution,
    Storyboard,
    StoryboardClip,
    TimelineManifest,
    TitleCardTrackItem,
    TransitionOut,
    VisualTrackItem,
    VoiceoverEvent,
    YouTubeChapterMarker,
)

DEFAULT_RESOLUTION = Resolution(width=1920, height=1080)
DEFAULT_MOTION_PHOTO_FRAMES = 66
DEFAULT_CLIP_AUDIO_FADE_SEC = 0.25
DEFAULT_MUSIC_FADE_IN_SEC = 1.0
DEFAULT_MUSIC_FADE_OUT_SEC = 1.5
DEFAULT_VOICEOVER_PRE_NORM_LUFS = -16.0
DEFAULT_CLIP_PRE_NORM_LUFS = -18.0


@dataclass(frozen=True)
class SafetyViolation:
    """Single safety-gate violation discovered while compiling a restricted cut."""

    slot_id: str
    asset_id: str | None
    reason: str


class SafetyGateError(RuntimeError):
    """Raised when `youtube_safe` compilation fails an authoritative `archive.db` gate."""

    def __init__(
        self,
        message: str,
        *,
        cut_name: CutName = "youtube_safe",
        violations: tuple[SafetyViolation, ...] = (),
    ) -> None:
        super().__init__(message)
        self.cut_name: CutName = cut_name
        self.violations: tuple[SafetyViolation, ...] = violations
        self.slot_id: str | None = violations[0].slot_id if violations else None
        self.asset_id: str | None = violations[0].asset_id if violations else None


@dataclass(frozen=True)
class ResolvedAssetMedia:
    """Resolved media paths and metadata for a single compiled visual slot."""

    asset_path: str
    layout: LayoutType = "fullscreen"
    motion_clip_path: str | None = None
    motion_duration_sec: float | None = None
    motion_duration_frames: int | None = None
    audio_path: str | None = None
    has_audio: bool | None = None


AssetMediaResolver = Callable[
    [ClipCandidate, int, CutName],
    ResolvedAssetMedia | Mapping[str, Any],
]


def _sec_to_frames(seconds: float, fps: int) -> int:
    """Quantize a non-negative duration in seconds to integer frames at `fps`."""
    return round(seconds * fps)


def _frames_to_sec(frames: int, fps: int) -> float:
    """Convert an integer frame index/span to seconds at `fps` (sub-millisecond precision)."""
    return round(frames / fps, 6)


def format_timestamp_sec(total_sec: int) -> str:
    """Format an integer number of seconds as `MM:SS` or `HH:MM:SS` for YouTube chapters."""
    if isinstance(total_sec, bool) or not isinstance(total_sec, int) or total_sec < 0:
        raise ValueError(f"total_sec must be a non-negative integer, got {total_sec!r}")
    hours, remainder = divmod(total_sec, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def chapters_txt_filename(manifest: TimelineManifest) -> str:
    """Return the canonical `YYYY_{cut_name}_chapters.txt` filename for a manifest."""
    return f"{manifest.year}_{manifest.cut_name}_chapters.txt"


def format_youtube_chapters_txt(manifest: TimelineManifest) -> str:
    """Format a manifest's `youtube_chapters` into YouTube description lines.

    Each line uses `MM:SS Title` (or `HH:MM:SS Title` for timestamps >= 1 hour).
    """
    validated = _validate_manifest(manifest)
    if not validated.youtube_chapters:
        return ""
    lines = [
        f"{marker.timestamp_str} {marker.title}" for marker in validated.youtube_chapters
    ]
    return "\n".join(lines) + "\n"


def write_youtube_chapters_txt(
    manifest: TimelineManifest,
    output_path: Path | str,
) -> Path:
    """Write `YYYY_{cut_name}_chapters.txt` to `output_path` (file path or target directory)."""
    validated = _validate_manifest(manifest)
    target = Path(output_path)
    if target.is_dir():
        target = target / chapters_txt_filename(validated)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        format_youtube_chapters_txt(validated),
        encoding="utf-8",
        newline="\n",
    )
    return target


def default_asset_media_resolver(
    candidate: ClipCandidate,
    year: int,
    cut_name: CutName,
) -> ResolvedAssetMedia:
    """Resolve canonical Stage 4 `generated/{year}/...` paths for a clip candidate."""
    del cut_name  # Normalized media files are shared across cuts.
    asset_id = candidate.asset_id
    if candidate.media_type == "video":
        return ResolvedAssetMedia(
            asset_path=f"generated/{year}/normalized/{asset_id}_30fps_sdr.mp4",
            layout="fullscreen",
            has_audio=True,
        )
    if candidate.media_type == "motion_photo":
        motion_path = (
            f"generated/{year}/normalized/{asset_id}_motion_30fps_sdr.mp4"
            if candidate.treatment == "native_motion"
            else None
        )
        return ResolvedAssetMedia(
            asset_path=f"generated/{year}/stills/{asset_id}.jpg",
            layout="fullscreen",
            motion_clip_path=motion_path,
            has_audio=None,
        )
    return ResolvedAssetMedia(
        asset_path=f"generated/{year}/stills/{asset_id}.jpg",
        layout="fullscreen",
        has_audio=False,
    )


def _validate_storyboard(storyboard: Storyboard | Mapping[str, Any]) -> Storyboard:
    """Validate (or re-validate) a `Storyboard` instance or raw mapping."""
    if isinstance(storyboard, Storyboard):
        return Storyboard.model_validate(storyboard.model_dump(mode="python"))
    return Storyboard.model_validate(storyboard)


def _validate_manifest(manifest: TimelineManifest | Mapping[str, Any]) -> TimelineManifest:
    """Validate (or re-validate) a `TimelineManifest` instance or raw mapping."""
    if isinstance(manifest, TimelineManifest):
        return TimelineManifest.model_validate(manifest.model_dump(mode="python"))
    return TimelineManifest.model_validate(manifest)


def _coerce_resolved_media(
    raw: ResolvedAssetMedia | Mapping[str, Any],
    *,
    slot_id: str,
) -> ResolvedAssetMedia:
    """Normalize a resolver result into a `ResolvedAssetMedia` dataclass."""
    if isinstance(raw, ResolvedAssetMedia):
        return raw
    if isinstance(raw, Mapping):
        allowed = {
            "asset_path",
            "layout",
            "motion_clip_path",
            "motion_duration_sec",
            "motion_duration_frames",
            "audio_path",
            "has_audio",
        }
        unknown = set(raw.keys()) - allowed
        if unknown:
            raise ValueError(
                f"asset_media_resolver returned unknown fields {sorted(unknown)} "
                f"for slot '{slot_id}'"
            )
        if "asset_path" not in raw:
            raise ValueError(
                f"asset_media_resolver mapping for slot '{slot_id}' must include 'asset_path'"
            )
        return ResolvedAssetMedia(**dict(raw))
    raise TypeError(
        f"asset_media_resolver for slot '{slot_id}' must return ResolvedAssetMedia or Mapping, "
        f"got {type(raw).__name__}"
    )


def _describe_db_safety_block(conn: sqlite3.Connection, asset_id: str) -> str:
    """Explain why `archive.db` rejected `asset_id` for `youtube_safe` (positional SQL)."""
    row = conn.execute(
        """
        SELECT cloud_blocked, safety_status, youtube_review, youtube_approved
        FROM assets
        WHERE file_sha256 = ?
        """,
        (asset_id,),
    ).fetchone()
    if row is None:
        return "missing row in archive.db"
    cloud_blocked, safety_status, yt_review, yt_approved = row[0], row[1], row[2], row[3]
    reasons: list[str] = []
    if cloud_blocked != 0:
        reasons.append(f"cloud_blocked={cloud_blocked}")
    if safety_status != "clear":
        reasons.append(f"safety_status={safety_status!r}")
    if yt_review == 1 and yt_approved != 1:
        reasons.append(f"youtube_review={yt_review} with youtube_approved={yt_approved}")
    if not reasons:
        return "blocked by archive.db safety gate"
    return ", ".join(reasons)


def _lookup_db_duration_sec(conn: sqlite3.Connection | None, asset_id: str) -> float | None:
    """Best-effort lookup of `assets.duration_sec` from `archive.db`."""
    if conn is None:
        return None
    try:
        row = conn.execute(
            "SELECT duration_sec FROM assets WHERE file_sha256 = ?",
            (asset_id,),
        ).fetchone()
    except sqlite3.OperationalError:
        return None
    if row is None or row[0] is None:
        return None
    val = float(row[0])
    return val if math.isfinite(val) and val > 0.0 else None


def _resolve_slot_candidate(
    clip: StoryboardClip,
    *,
    cut_name: CutName,
    conn: sqlite3.Connection | None,
) -> tuple[ClipCandidate, SafetyViolation | None]:
    """Select the active candidate for `clip` under `cut_name` and enforce `archive.db` gate."""
    if cut_name == "local_master":
        return clip, None

    # Restricted cut (`youtube_safe`): substitute local_only slots and verify EVERY
    # resolved visual asset against archive.db as the authoritative source of truth.
    needs_substitute = (
        clip.export_scope == "local_only"
        or clip.cloud_blocked
        or (clip.youtube_review and not clip.youtube_approved)
    )
    if needs_substitute:
        sub = clip.youtube_safe_substitute
        if sub is None:
            return clip, SafetyViolation(
                slot_id=clip.slot_id,
                asset_id=clip.asset_id,
                reason="local_only slot is missing a youtube_safe_substitute",
            )
        if sub.asset_id == clip.asset_id:
            return sub, SafetyViolation(
                slot_id=clip.slot_id,
                asset_id=sub.asset_id,
                reason="youtube_safe_substitute references the same asset_id as primary slot",
            )
        if sub.cloud_blocked or sub.export_scope != "both" or (
            sub.youtube_review and not sub.youtube_approved
        ):
            return sub, SafetyViolation(
                slot_id=clip.slot_id,
                asset_id=sub.asset_id,
                reason="youtube_safe_substitute is not YouTube-cleared in storyboard",
            )
        active: ClipCandidate = sub
    else:
        active = clip

    if conn is None:
        return active, SafetyViolation(
            slot_id=clip.slot_id,
            asset_id=active.asset_id,
            reason="archive.db connection is required for youtube_safe safety verification",
        )

    if not is_youtube_safe_allowed(conn, active.asset_id):
        reason = _describe_db_safety_block(conn, active.asset_id)
        return active, SafetyViolation(
            slot_id=clip.slot_id,
            asset_id=active.asset_id,
            reason=reason,
        )

    return active, None


def _build_transition_out(
    transition: TransitionOut | None,
    *,
    fps: int,
    slot_id: str,
) -> ManifestTransition | None:
    """Convert a storyboard `TransitionOut` into a frame-quantized `ManifestTransition`."""
    if transition is None:
        return None
    if transition.type == "cut":
        return ManifestTransition(type="cut", frames=0)
    frames = _sec_to_frames(transition.duration_sec, fps)
    if frames <= 0:
        raise ValueError(
            f"slot '{slot_id}' {transition.type} transition_out duration_sec "
            f"({transition.duration_sec}) quantizes to {frames} frames at {fps} fps; must be > 0"
        )
    return ManifestTransition(type=transition.type, frames=frames)


def _overlap_frames(transition: ManifestTransition | None) -> int:
    """Return overlap frames contributed by `transition` (ONLY cross_dissolve overlaps)."""
    if transition is not None and transition.type == "cross_dissolve":
        return transition.frames
    return 0


def _resolve_video_duration_frames(active: ClipCandidate, fps: int) -> int:
    """Compute video `duration_frames` directly from `end_sec - start_sec` at `fps`."""
    assert active.start_sec is not None and active.end_sec is not None
    from_source = _sec_to_frames(active.end_sec - active.start_sec, fps)
    if from_source <= 0:
        raise ValueError(
            f"video asset '{active.asset_id}' source trim span "
            f"[{active.start_sec}, {active.end_sec}] quantizes to <= 0 frames at {fps} fps"
        )
    return from_source


def _resolve_motion_duration_frames(
    *,
    resolved: ResolvedAssetMedia,
    slot_id: str,
    duration_frames: int,
    fps: int,
    db_duration_sec: float | None,
) -> int:
    """Compute `motion_duration_frames` bounded strictly to `1 <= frames <= duration_frames`."""
    if resolved.motion_duration_frames is not None:
        if (
            isinstance(resolved.motion_duration_frames, bool)
            or not isinstance(resolved.motion_duration_frames, int)
            or resolved.motion_duration_frames <= 0
        ):
            raise ValueError(
                f"native_motion slot '{slot_id}' motion_duration_frames must be a positive int, "
                f"got {resolved.motion_duration_frames!r}"
            )
        raw_frames = resolved.motion_duration_frames
    elif resolved.motion_duration_sec is not None:
        if (
            isinstance(resolved.motion_duration_sec, bool)
            or not isinstance(resolved.motion_duration_sec, (int, float))
            or not math.isfinite(float(resolved.motion_duration_sec))
            or float(resolved.motion_duration_sec) <= 0.0
        ):
            raise ValueError(
                f"native_motion slot '{slot_id}' motion_duration_sec must be > 0, "
                f"got {resolved.motion_duration_sec!r}"
            )
        raw_frames = max(1, _sec_to_frames(float(resolved.motion_duration_sec), fps))
    elif db_duration_sec is not None:
        raw_frames = max(1, _sec_to_frames(db_duration_sec, fps))
    else:
        raw_frames = DEFAULT_MOTION_PHOTO_FRAMES

    return max(1, min(raw_frames, duration_frames))


def _format_title_card_subtitle(date_label: str, location_label: str) -> str | None:
    """Join non-empty chapter date and location labels into a clean subtitle string."""
    parts = [part.strip() for part in (date_label, location_label) if part and part.strip()]
    if not parts:
        return None
    return " • ".join(parts)


def compile_cut(
    storyboard: Storyboard | Mapping[str, Any],
    conn: sqlite3.Connection | None,
    cut_name: CutName,
    asset_media_resolver: AssetMediaResolver | None = None,
    *,
    resolution: Resolution | None = None,
    master_audio_path: str | None = None,
) -> TimelineManifest:
    """Compile a single cut (`local_master` or `youtube_safe`) into a validated `TimelineManifest`.

    For `youtube_safe`, substitutes every `local_only` slot with its `youtube_safe_substitute`
    and verifies EVERY resolved visual asset against `archive.db` via `is_youtube_safe_allowed`,
    raising `SafetyGateError` if any asset is blocked, pending, borderline, unapproved for
    YouTube review, or missing from `archive.db`.
    """
    if cut_name not in ("local_master", "youtube_safe"):
        raise ValueError(
            f"cut_name must be 'local_master' or 'youtube_safe', got {cut_name!r}"
        )

    sb = _validate_storyboard(storyboard)
    fps = sb.fps

    if cut_name == "youtube_safe" and conn is None:
        raise SafetyGateError(
            "Cannot compile 'youtube_safe' without an archive.db connection",
            cut_name=cut_name,
        )

    # Phase 1: Resolve active candidates for every slot and run authoritative safety gate.
    resolved_slots: dict[str, ClipCandidate] = {}
    violations: list[SafetyViolation] = []
    if cut_name == "youtube_safe" and "youtube_safe" not in sb.cuts:
        violations.append(
            SafetyViolation(
                slot_id="<storyboard>",
                asset_id=None,
                reason="'youtube_safe' is not enabled in storyboard.cuts",
            )
        )
    for chapter in sb.chapters:
        for clip in chapter.clips:
            active, violation = _resolve_slot_candidate(
                clip,
                cut_name=cut_name,
                conn=conn,
            )
            if violation is not None:
                violations.append(violation)
            resolved_slots[clip.slot_id] = active

    if violations:
        summary = "; ".join(
            f"slot '{v.slot_id}' (asset_id={v.asset_id!r}): {v.reason}"
            for v in violations
        )
        raise SafetyGateError(
            f"youtube_safe safety gate aborted compilation ({len(violations)} violation(s)): "
            f"{summary}",
            cut_name=cut_name,
            violations=tuple(violations),
        )

    # Phase 2: Compile visual_tracks and clip_audio_events at exact 30 fps integer frames.
    resolver = asset_media_resolver or default_asset_media_resolver

    visual_tracks: list[VisualTrackItem] = []
    clip_audio_events: list[ClipAudioEvent] = []
    youtube_chapters: list[YouTubeChapterMarker] = []

    slot_track_map: dict[str, ClipTrackItem] = {}
    chapter_start_frames: dict[str, int] = {}
    chapter_end_frames: dict[str, int] = {}
    seen_item_ids: set[str] = set()

    def _next_start_and_in_transition() -> tuple[int, ManifestTransition | None]:
        if not visual_tracks:
            return 0, None
        prev = visual_tracks[-1]
        overlap = _overlap_frames(prev.transition_out)
        if overlap > 0:
            return (
                prev.timeline_end_frame - overlap,
                ManifestTransition(type="cross_dissolve", frames=overlap),
            )
        return prev.timeline_end_frame, None

    for chapter in sb.chapters:
        chapter_first_frame: int | None = None

        if chapter.title_card_sec > 0.0:
            title_item_id = f"{chapter.chapter_id}_title"
            if title_item_id in seen_item_ids:
                raise ValueError(f"duplicate visual item_id '{title_item_id}'")
            title_frames = _sec_to_frames(chapter.title_card_sec, fps)
            if title_frames <= 0:
                raise ValueError(
                    f"chapter '{chapter.chapter_id}' title_card_sec ({chapter.title_card_sec}) "
                    f"quantizes to <= 0 frames at {fps} fps"
                )
            start_frame, transition_in = _next_start_and_in_transition()
            end_frame = start_frame + title_frames
            title_item = TitleCardTrackItem(
                item_id=title_item_id,
                kind="title_card",
                chapter_id=chapter.chapter_id,
                title=chapter.title,
                subtitle=_format_title_card_subtitle(
                    chapter.date_label,
                    chapter.location_label,
                ),
                timeline_start_frame=start_frame,
                timeline_end_frame=end_frame,
                duration_frames=title_frames,
                transition_in=transition_in,
                transition_out=None,
            )
            visual_tracks.append(title_item)
            seen_item_ids.add(title_item_id)
            chapter_first_frame = start_frame

        for clip in chapter.clips:
            if clip.slot_id in seen_item_ids:
                raise ValueError(f"duplicate visual item_id '{clip.slot_id}'")
            active = resolved_slots[clip.slot_id]
            resolved = _coerce_resolved_media(
                resolver(active, sb.year, cut_name),
                slot_id=clip.slot_id,
            )

            if active.media_type == "video":
                duration_frames = _resolve_video_duration_frames(active, fps)
            else:
                duration_frames = _sec_to_frames(active.duration_sec, fps)
                if duration_frames <= 0:
                    raise ValueError(
                        f"slot '{clip.slot_id}' duration_sec ({active.duration_sec}) "
                        f"quantizes to <= 0 frames at {fps} fps"
                    )

            start_frame, transition_in = _next_start_and_in_transition()
            end_frame = start_frame + duration_frames
            transition_out = _build_transition_out(
                clip.transition_out,
                fps=fps,
                slot_id=clip.slot_id,
            )

            motion_clip_path: str | None = None
            motion_duration_frames: int | None = None
            if active.treatment == "native_motion":
                motion_clip_path = resolved.motion_clip_path
                if not motion_clip_path:
                    raise ValueError(
                        f"native_motion slot '{clip.slot_id}' requires non-null motion_clip_path"
                    )
                db_dur = _lookup_db_duration_sec(conn, active.asset_id)
                motion_duration_frames = _resolve_motion_duration_frames(
                    resolved=resolved,
                    slot_id=clip.slot_id,
                    duration_frames=duration_frames,
                    fps=fps,
                    db_duration_sec=db_dur,
                )

            clip_item = ClipTrackItem(
                item_id=clip.slot_id,
                kind="clip",
                chapter_id=chapter.chapter_id,
                asset_id=active.asset_id,
                asset_path=resolved.asset_path,
                motion_clip_path=motion_clip_path,
                motion_duration_frames=motion_duration_frames,
                media_type=active.media_type,
                treatment=active.treatment,
                layout=resolved.layout,
                timeline_start_frame=start_frame,
                timeline_end_frame=end_frame,
                duration_frames=duration_frames,
                source_in_sec=active.start_sec,
                source_out_sec=active.end_sec,
                transition_in=transition_in,
                transition_out=transition_out,
                lower_third=clip.lower_third,
                muted_in_remotion=True,
            )
            visual_tracks.append(clip_item)
            seen_item_ids.add(clip.slot_id)
            slot_track_map[clip.slot_id] = clip_item

            if chapter_first_frame is None:
                chapter_first_frame = start_frame

            # Tier 2: clip_audio_events (omit static photos; include videos and
            # native_motion clips that carry audio).
            emit_clip_audio = False
            clip_audio_path: str | None = None
            audio_source_in: float | None = None
            audio_source_out: float | None = None

            if active.media_type == "video":
                emit_clip_audio = True
                clip_audio_path = resolved.audio_path or resolved.asset_path
                audio_source_in = active.start_sec
                audio_source_out = active.end_sec
            elif active.media_type == "motion_photo" and active.treatment == "native_motion":
                has_motion_audio = resolved.has_audio is True or (
                    resolved.has_audio is None and bool(active.ducking_intervals_sec)
                )
                if has_motion_audio:
                    assert motion_clip_path is not None
                    assert motion_duration_frames is not None
                    emit_clip_audio = True
                    clip_audio_path = resolved.audio_path or motion_clip_path
                    audio_source_in = 0.0
                    audio_source_out = _frames_to_sec(motion_duration_frames, fps)

            if emit_clip_audio:
                assert clip_audio_path is not None
                assert audio_source_in is not None
                assert audio_source_out is not None
                tl_start_sec = _frames_to_sec(start_frame, fps)
                tl_end_sec = _frames_to_sec(end_frame, fps)
                active_audio_end_sec = min(
                    tl_end_sec,
                    round(tl_start_sec + (audio_source_out - audio_source_in), 6),
                )
                active_span_sec = max(0.0, round(active_audio_end_sec - tl_start_sec, 6))
                fade_sec = min(
                    DEFAULT_CLIP_AUDIO_FADE_SEC,
                    round(active_span_sec / 2.0, 6),
                )

                shifted_ducking: list[tuple[float, float]] = []
                for rel_start, rel_end in active.ducking_intervals_sec:
                    abs_start = max(tl_start_sec, round(tl_start_sec + rel_start, 6))
                    abs_end = min(active_audio_end_sec, round(tl_start_sec + rel_end, 6))
                    if abs_start < abs_end:
                        shifted_ducking.append((abs_start, abs_end))

                clip_audio_events.append(
                    ClipAudioEvent(
                        item_id=clip.slot_id,
                        audio_path=clip_audio_path,
                        source_in_sec=audio_source_in,
                        source_out_sec=audio_source_out,
                        timeline_start_frame=start_frame,
                        timeline_end_frame=end_frame,
                        timeline_start_sec=tl_start_sec,
                        timeline_end_sec=tl_end_sec,
                        pre_norm_lufs=DEFAULT_CLIP_PRE_NORM_LUFS,
                        fade_in_sec=fade_sec,
                        fade_out_sec=fade_sec,
                        isolate_vocals_demucs=active.isolate_vocals_demucs,
                        speech_or_laughter_timeline_sec=shifted_ducking,
                    )
                )

        assert chapter_first_frame is not None
        chapter_start_frames[chapter.chapter_id] = chapter_first_frame
        chapter_end_frames[chapter.chapter_id] = visual_tracks[-1].timeline_end_frame
        youtube_chapters.append(
            YouTubeChapterMarker(
                chapter_id=chapter.chapter_id,
                title=chapter.title,
                start_frame=chapter_first_frame,
                timestamp_str=format_timestamp_sec(chapter_first_frame // fps),
            )
        )

    total_frames = visual_tracks[-1].timeline_end_frame
    total_duration_sec = _frames_to_sec(total_frames, fps)

    # Phase 3: Compile Tier 1 voiceover_events anchored to compiled slot start frames.
    voiceover_events: list[VoiceoverEvent] = []
    for chapter in sb.chapters:
        for vo in chapter.voiceovers:
            anchor_track = slot_track_map[vo.anchor_slot_id]
            vo_start_frame = anchor_track.timeline_start_frame + _sec_to_frames(
                vo.offset_sec,
                fps,
            )
            if vo_start_frame >= total_frames:
                raise ValueError(
                    f"voiceover '{vo.vo_id}' starts at frame {vo_start_frame}, "
                    f"which is >= total_frames ({total_frames})"
                )
            vo_dur_frames = max(1, _sec_to_frames(vo.duration_sec, fps))
            raw_vo_end_frame = vo_start_frame + vo_dur_frames
            if raw_vo_end_frame == total_frames + 1:
                vo_end_frame = total_frames
            elif raw_vo_end_frame > total_frames + 1:
                raise ValueError(
                    f"voiceover '{vo.vo_id}' ends at frame {raw_vo_end_frame}, "
                    f"exceeding total_frames ({total_frames})"
                )
            else:
                vo_end_frame = raw_vo_end_frame
            voiceover_events.append(
                VoiceoverEvent(
                    vo_id=vo.vo_id,
                    audio_path=vo.audio_path,
                    pre_norm_lufs=DEFAULT_VOICEOVER_PRE_NORM_LUFS,
                    timeline_start_frame=vo_start_frame,
                    timeline_end_frame=vo_end_frame,
                    timeline_start_sec=_frames_to_sec(vo_start_frame, fps),
                    timeline_end_sec=_frames_to_sec(vo_end_frame, fps),
                )
            )

    # Phase 4: Compile Tier 3 music_events spanning contiguous runs of each track's chapters.
    chapter_order = {ch.chapter_id: idx for idx, ch in enumerate(sb.chapters)}
    index_to_chapter_id = [ch.chapter_id for ch in sb.chapters]
    music_events: list[MusicEvent] = []
    for track in sb.soundtrack:
        ordered_indices = sorted({chapter_order[cid] for cid in track.chapter_ids})
        contiguous_runs: list[list[str]] = []
        current_run_indices: list[int] = [ordered_indices[0]]
        for idx in ordered_indices[1:]:
            if idx == current_run_indices[-1] + 1:
                current_run_indices.append(idx)
            else:
                contiguous_runs.append(
                    [index_to_chapter_id[i] for i in current_run_indices]
                )
                current_run_indices = [idx]
        contiguous_runs.append([index_to_chapter_id[i] for i in current_run_indices])

        music_audio_path = (
            track.audio_path
            if track.audio_path is not None
            else f"generated/{sb.year}/music/{track.track_id}.wav"
        )
        for run_cids in contiguous_runs:
            music_start_frame = min(chapter_start_frames[cid] for cid in run_cids)
            music_end_frame = min(
                max(chapter_end_frames[cid] for cid in run_cids),
                total_frames,
            )
            music_start_sec = _frames_to_sec(music_start_frame, fps)
            music_end_sec = _frames_to_sec(music_end_frame, fps)
            music_span_sec = music_end_sec - music_start_sec

            if track.crossfade_sec == 0.0:
                fade_in_sec = 0.0
                fade_out_sec = 0.0
            else:
                half_span = round(music_span_sec / 2.0, 6)
                raw_in = (
                    min(DEFAULT_MUSIC_FADE_IN_SEC, track.crossfade_sec)
                    if music_start_frame == 0
                    else track.crossfade_sec
                )
                raw_out = (
                    min(DEFAULT_MUSIC_FADE_OUT_SEC, track.crossfade_sec)
                    if music_end_frame == total_frames
                    else track.crossfade_sec
                )
                fade_in_sec = min(raw_in, half_span)
                fade_out_sec = min(raw_out, half_span)

            music_events.append(
                MusicEvent(
                    track_id=track.track_id,
                    audio_path=music_audio_path,
                    timeline_start_frame=music_start_frame,
                    timeline_end_frame=music_end_frame,
                    timeline_start_sec=music_start_sec,
                    timeline_end_sec=music_end_sec,
                    base_gain_db=track.base_gain_db,
                    fade_in_sec=fade_in_sec,
                    fade_out_sec=fade_out_sec,
                )
            )

    resolved_master_audio = (
        master_audio_path
        if master_audio_path is not None
        else f"generated/{sb.year}/audio/{sb.year}_{cut_name}.wav"
    )
    resolved_resolution = resolution if resolution is not None else DEFAULT_RESOLUTION

    audio_plan = AudioPlan(
        sample_rate_hz=48000,
        target_lufs=-14.0,
        true_peak_db=-1.5,
        loudness_mode="static_gain_limiter",
        ducking_rules=DuckingRules(),
        voiceover_events=voiceover_events,
        clip_audio_events=clip_audio_events,
        music_events=music_events,
    )

    manifest_payload = {
        "schema_version": SCHEMA_VERSION,
        "year": sb.year,
        "cut_name": cut_name,
        "fps": fps,
        "resolution": resolved_resolution.model_dump(mode="python"),
        "total_frames": total_frames,
        "total_duration_sec": total_duration_sec,
        "master_audio_path": resolved_master_audio,
        "youtube_chapters": [m.model_dump(mode="python") for m in youtube_chapters],
        "visual_tracks": [t.model_dump(mode="python") for t in visual_tracks],
        "audio_plan": audio_plan.model_dump(mode="python"),
    }
    return TimelineManifest.model_validate(manifest_payload)


def compile_all_cuts(
    storyboard: Storyboard | Mapping[str, Any],
    conn: sqlite3.Connection | None,
    asset_media_resolver: AssetMediaResolver | None = None,
    *,
    resolution: Resolution | None = None,
    master_audio_paths: Mapping[CutName, str] | None = None,
) -> dict[CutName, TimelineManifest]:
    """Compile `local_master` (always) plus `youtube_safe` when present in `storyboard.cuts`."""
    sb = _validate_storyboard(storyboard)
    cuts_to_compile: list[CutName] = ["local_master"]
    if "youtube_safe" in sb.cuts:
        cuts_to_compile.append("youtube_safe")

    manifests: dict[CutName, TimelineManifest] = {}
    for cut_name in cuts_to_compile:
        custom_audio = (
            master_audio_paths.get(cut_name) if master_audio_paths is not None else None
        )
        manifests[cut_name] = compile_cut(
            sb,
            conn,
            cut_name,
            asset_media_resolver=asset_media_resolver,
            resolution=resolution,
            master_audio_path=custom_audio,
        )
    return manifests


__all__ = [
    "DEFAULT_CLIP_AUDIO_FADE_SEC",
    "DEFAULT_CLIP_PRE_NORM_LUFS",
    "DEFAULT_MOTION_PHOTO_FRAMES",
    "DEFAULT_MUSIC_FADE_IN_SEC",
    "DEFAULT_MUSIC_FADE_OUT_SEC",
    "DEFAULT_RESOLUTION",
    "DEFAULT_VOICEOVER_PRE_NORM_LUFS",
    "AssetMediaResolver",
    "ResolvedAssetMedia",
    "SafetyGateError",
    "SafetyViolation",
    "chapters_txt_filename",
    "compile_all_cuts",
    "compile_cut",
    "default_asset_media_resolver",
    "format_timestamp_sec",
    "format_youtube_chapters_txt",
    "write_youtube_chapters_txt",
]
