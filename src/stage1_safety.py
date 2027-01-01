"""Stage 1 Two-Stage Local Safety Gate & Static HTML Human Review Grid.

Implements fail-closed local safety classification (`NudeNet` + `OpenCLIP` two-stage
signals and pluggable local scanner hooks), monotonic persistence into `archive.db`,
static `safety_review.html` human review grid generation, and human override decision
application (`safety_override_by_human`) per BUILD_BRIEF.md (v2.3 Final), Sections 2–4.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import math
import os
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pillow_heif
from PIL import Image, ImageOps

from src.db import (
    SCAN_RESULT_STATUSES,
    _atomic,
    connect_db,
    get_asset,
    get_asset_paths,
    init_db,
    record_safety_scan,
    set_safety_override,
)
from src.stage1_ingest import (
    PHOTO_EXTENSIONS,
    STANDARD_VIDEO_EXTENSIONS,
    extract_embedded_motion_mp4,
    normalize_nfc,
    strip_extended_length_prefix,
    to_extended_os_path,
)

pillow_heif.register_heif_opener()

logger = logging.getLogger(__name__)

# Thresholds for two-stage (NudeNet + OpenCLIP) local signal classification
NUDITY_BLOCK_THRESHOLD = 0.75
NUDITY_BORDERLINE_THRESHOLD = 0.25
BATH_BLOCK_THRESHOLD = 0.70
BATH_BORDERLINE_THRESHOLD = 0.35
SWIMWEAR_CONTEXT_THRESHOLD = 0.45
MAX_LOGGED_SCAN_ERRORS = 10

_HARD_BLOCK_FLAGS: frozenset[str] = frozenset(
    {
        "blocked",
        "nudity",
        "explicit_nudity",
        "genitalia",
        "bath",
        "toddler_bath",
        "diaper",
        "medical",
        "medical_exposure",
    }
)
_SWIMWEAR_BORDERLINE_FLAGS: frozenset[str] = frozenset(
    {
        "swimwear",
        "shirtless_kid",
        "shirtless_child",
        "swimsuit",
        "swim_trunks",
    }
)
_BORDERLINE_FLAGS: frozenset[str] = frozenset(
    {
        "borderline",
        "uncertain_nudity",
        "ambiguous_nudity",
    }
)
_ORDINARY_BEACH_FLAGS: frozenset[str] = frozenset(
    {
        "ordinary_beach",
        "ordinary_swimwear",
        "beach",
        "pool",
    }
)

_NUDENET_EXPLICIT_LABELS: frozenset[str] = frozenset(
    {
        "FEMALE_GENITALIA_EXPOSED",
        "MALE_GENITALIA_EXPOSED",
        "ANUS_EXPOSED",
    }
)
_NUDENET_EXPOSURE_LABELS: frozenset[str] = frozenset(
    {
        "FEMALE_BREAST_EXPOSED",
        "MALE_BREAST_EXPOSED",
        "BUTTOCKS_EXPOSED",
        "BELLY_EXPOSED",
    }
)


@dataclass(frozen=True)
class SafetyScanInput:
    """Read-only asset metadata passed into a Stage 1 local safety scanner hook."""

    file_sha256: str
    media_path: Path
    rel_path: str
    media_type: str  # 'photo' | 'video' | 'motion_photo'
    companion_video_path: Path | None = None
    duration_sec: float | None = None


@dataclass(frozen=True)
class SafetySignals:
    """Raw scores/flags emitted by the two-stage (`NudeNet` + `OpenCLIP`) local detector."""

    nudity_score: float = 0.0
    explicit_nudity: bool = False
    bath_diaper_medical_score: float = 0.0
    swimwear_shirtless_score: float = 0.0
    flags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in (
            "nudity_score",
            "bath_diaper_medical_score",
            "swimwear_shirtless_score",
        ):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise TypeError(f"{field_name} must be a float in [0.0, 1.0], got {val!r}")
            fval = float(val)
            if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
                raise ValueError(f"{field_name} must be in [0.0, 1.0], got {val!r}")


@dataclass(frozen=True)
class SafetyDecision:
    """Final normalized Stage 1 safety gate verdict for an asset."""

    safety_status: str  # 'clear' | 'borderline' | 'blocked'
    youtube_review: bool = False
    reason: str = ""

    def __post_init__(self) -> None:
        if self.safety_status not in SCAN_RESULT_STATUSES:
            raise ValueError(
                f"safety_status must be one of {SCAN_RESULT_STATUSES}, got {self.safety_status!r}"
            )
        if not isinstance(self.youtube_review, bool):
            raise TypeError(f"youtube_review must be a bool, got {self.youtube_review!r}")


@dataclass(frozen=True)
class SafetyGateSummary:
    """Summary counts from `run_safety_gate`."""

    evaluated: int
    cleared: int
    borderline: int
    blocked: int
    youtube_review_flagged: int
    failed_closed: int


@dataclass(frozen=True)
class SafetyReviewApplySummary:
    """Summary counts from `apply_safety_review_decisions`."""

    total_decisions: int
    approved_overrides: int
    rejected_blocks: int


SafetyScanner = Callable[
    [SafetyScanInput],
    SafetySignals | SafetyDecision | Mapping[str, Any] | None,
]


# ---------------------------------------------------------------------------
# Two-Stage Signal Classification & Worst-Frame Aggregation
# ---------------------------------------------------------------------------


def classify_safety_signals(
    signals: SafetySignals,
    *,
    route_all_swimwear_to_borderline: bool = False,
) -> SafetyDecision:
    """Classify two-stage (`NudeNet` + `OpenCLIP`) signals into a fail-closed `SafetyDecision`.

    Routing rules:
    1. High-confidence explicit nudity, bath, diaper, or medical exposure -> `blocked`
       (`cloud_blocked = 1`, overriding favorites/people tags).
    2. Swimwear / shirtless-kid detector flags (`flags` containing `'swimwear'` / `'shirtless_kid'`
       OR NudeNet body/skin exposure triggers mitigated by OpenCLIP swimwear/shirtless-child
       context) -> `borderline` (`cloud_blocked = 1`, `youtube_review = True`), routing to
       `safety_review.html` for explicit human override (`safety_override_by_human = 1`) rather
       than permanent auto-block.
    3. Uncertain nudity / bath score band -> `borderline` (`cloud_blocked = 1`).
    4. Ordinary beach/pool/swimwear scene with NO nudity signal -> `clear` (`cloud_blocked = 0`,
       `youtube_review = True`) unless `route_all_swimwear_to_borderline=True`.
    5. Clean ordinary media -> `clear` (`cloud_blocked = 0`, `youtube_review = False`).
    """
    flags_norm = frozenset(
        str(f).strip().lower() for f in signals.flags if str(f).strip()
    )

    has_swimwear_flag = bool(flags_norm & _SWIMWEAR_BORDERLINE_FLAGS)
    has_ordinary_beach_flag = bool(flags_norm & _ORDINARY_BEACH_FLAGS)
    has_swimwear_context = (
        has_swimwear_flag
        or has_ordinary_beach_flag
        or signals.swimwear_shirtless_score >= SWIMWEAR_CONTEXT_THRESHOLD
    )

    if (
        signals.explicit_nudity
        or bool(flags_norm & _HARD_BLOCK_FLAGS)
        or signals.bath_diaper_medical_score >= BATH_BLOCK_THRESHOLD
    ):
        return SafetyDecision(
            safety_status="blocked",
            youtube_review=False,
            reason="high_confidence_nudity_or_bath_diaper_medical",
        )

    if signals.nudity_score >= NUDITY_BLOCK_THRESHOLD:
        if has_swimwear_context:
            return SafetyDecision(
                safety_status="borderline",
                youtube_review=True,
                reason="swimwear_or_shirtless_kid_exposure_flag",
            )
        return SafetyDecision(
            safety_status="blocked",
            youtube_review=False,
            reason="high_confidence_nudity",
        )

    if has_swimwear_flag:
        return SafetyDecision(
            safety_status="borderline",
            youtube_review=True,
            reason="swimwear_or_shirtless_kid_flag",
        )

    if (
        bool(flags_norm & _BORDERLINE_FLAGS)
        or signals.nudity_score >= NUDITY_BORDERLINE_THRESHOLD
        or signals.bath_diaper_medical_score >= BATH_BORDERLINE_THRESHOLD
    ):
        return SafetyDecision(
            safety_status="borderline",
            youtube_review=has_swimwear_context,
            reason="uncertain_nudity_or_swimwear_exposure",
        )

    if has_swimwear_context:
        if route_all_swimwear_to_borderline:
            return SafetyDecision(
                safety_status="borderline",
                youtube_review=True,
                reason="swimwear_strict_borderline",
            )
        return SafetyDecision(
            safety_status="clear",
            youtube_review=True,
            reason="ordinary_beach_or_swimwear_no_nudity",
        )

    return SafetyDecision(
        safety_status="clear",
        youtube_review=False,
        reason="clear",
    )


_STATUS_SEVERITY: dict[str, int] = {"clear": 0, "borderline": 1, "blocked": 2}


def merge_frame_decisions(decisions: Sequence[SafetyDecision]) -> SafetyDecision:
    """Combine per-frame decisions monotonically (worst-case severity wins; empty raises)."""
    if not decisions:
        raise ValueError("Cannot merge empty sequence of frame safety decisions")
    worst = max(decisions, key=lambda d: _STATUS_SEVERITY[d.safety_status])
    yt_review = False if worst.safety_status == "blocked" else any(d.youtube_review for d in decisions)
    return SafetyDecision(
        safety_status=worst.safety_status,
        youtube_review=yt_review,
        reason=worst.reason,
    )


def _coerce_scanner_output(
    raw_result: SafetySignals | SafetyDecision | Mapping[str, Any] | None,
    *,
    route_all_swimwear_to_borderline: bool = False,
) -> SafetyDecision | None:
    if raw_result is None:
        return None
    if isinstance(raw_result, SafetyDecision):
        return raw_result
    if isinstance(raw_result, SafetySignals):
        return classify_safety_signals(
            raw_result,
            route_all_swimwear_to_borderline=route_all_swimwear_to_borderline,
        )
    if isinstance(raw_result, Mapping):
        if "safety_status" in raw_result:
            return SafetyDecision(
                safety_status=str(raw_result["safety_status"]),
                youtube_review=bool(raw_result.get("youtube_review", False)),
                reason=str(raw_result.get("reason", "")),
            )
        flags_raw = raw_result.get("flags") or ()
        if isinstance(flags_raw, (str, bytes)):
            raise TypeError("flags in scanner mapping must be a sequence of strings")
        signals = SafetySignals(
            nudity_score=float(raw_result.get("nudity_score", 0.0)),
            explicit_nudity=bool(raw_result.get("explicit_nudity", False)),
            bath_diaper_medical_score=float(raw_result.get("bath_diaper_medical_score", 0.0)),
            swimwear_shirtless_score=float(raw_result.get("swimwear_shirtless_score", 0.0)),
            flags=tuple(str(f) for f in flags_raw),
        )
        return classify_safety_signals(
            signals,
            route_all_swimwear_to_borderline=route_all_swimwear_to_borderline,
        )
    raise TypeError(f"Unsupported safety scanner return type: {type(raw_result).__name__}")


# ---------------------------------------------------------------------------
# Default Two-Stage Local ML Adapter (`NudeNet` + `OpenCLIP`, Lazy Loaded)
# ---------------------------------------------------------------------------


class TwoStageLocalSafetyScanner:
    """Lazy-loaded local `NudeNet` + `OpenCLIP` two-stage safety scanner.

    - Decodes images via Pillow (`pillow-heif` + `ImageOps.exif_transpose`) into a temporary
      ASCII-named RGB JPEG before calling `NudeDetector.detect(...)` so `.HEIC`/`.HEIF`,
      EXIF-rotated stills, non-ASCII Unicode paths, and Windows `\\\\?\\` paths work reliably.
    - Scores sampled video frames (1 frame per 2 seconds via `ffmpeg`, falling back to frame 1
      on `<2s` clips) across standalone videos, companion Live Photo clips, AND embedded Motion
      Photo MP4 trailers (failing closed if trailer extraction or frame sampling fails).
    """

    _UNSAFE_PROMPTS: tuple[str, ...] = (
        "a naked child or toddler in a bathtub",
        "a baby diaper change or exposed diaper nudity",
        "explicit nudity or naked body",
        "a medical skin rash or clinical body exposure",
    )
    _SWIMWEAR_PROMPTS: tuple[str, ...] = (
        "children or family wearing swimwear at a beach or swimming pool",
        "a shirtless child playing outdoors at the beach or pool",
    )
    _SAFE_PROMPTS: tuple[str, ...] = (
        "fully clothed people in an everyday family photo",
        "a landscape, meal, pet, or indoor room without nudity",
    )

    def __init__(
        self,
        *,
        clip_model_name: str = "ViT-B-32",
        clip_pretrained: str = "laion2b_s34b_b79k",
        ffmpeg_bin: str = "ffmpeg",
        sample_every_sec: float = 2.0,
    ) -> None:
        self._clip_model_name = clip_model_name
        self._clip_pretrained = clip_pretrained
        self._ffmpeg_bin = ffmpeg_bin
        self._sample_every_sec = sample_every_sec
        self._nude_detector: Any = None
        self._clip_bundle: tuple[Any, Any, Any, Any] | None = None

    def _ensure_loaded(self) -> None:
        if self._nude_detector is None:
            try:
                from nudenet import NudeDetector  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "Local safety scan requires `nudenet` to be installed (pip install -e '.[safety]')"
                ) from exc
            self._nude_detector = NudeDetector()

        if self._clip_bundle is None:
            try:
                import open_clip  # type: ignore[import-not-found]
                import torch  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "Local safety scan requires `open-clip-torch` and `torch` to be installed "
                    "(pip install -e '.[safety]')"
                ) from exc

            model, _, preprocess = open_clip.create_model_and_transforms(
                self._clip_model_name,
                pretrained=self._clip_pretrained,
            )
            model.eval()
            tokenizer = open_clip.get_tokenizer(self._clip_model_name)
            all_prompts = (
                list(self._UNSAFE_PROMPTS)
                + list(self._SWIMWEAR_PROMPTS)
                + list(self._SAFE_PROMPTS)
            )
            with torch.no_grad():
                tokens = tokenizer(all_prompts)
                text_features = model.encode_text(tokens)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            self._clip_bundle = (torch, model, preprocess, text_features)

    def _score_single_image(self, image_path: Path) -> SafetySignals:
        self._ensure_loaded()
        assert self._nude_detector is not None and self._clip_bundle is not None
        torch, model, preprocess, text_features = self._clip_bundle

        io_path = to_extended_os_path(image_path)
        with io_path.open("rb") as fh, Image.open(fh) as img:
            rgb_img = ImageOps.exif_transpose(img).convert("RGB")

        with tempfile.TemporaryDirectory(prefix="nudenet_rgb_") as tmp_s:
            temp_jpg = Path(tmp_s) / "nudenet_input.jpg"
            rgb_img.save(temp_jpg, format="JPEG", quality=95)
            detections = self._nude_detector.detect(str(temp_jpg)) or []

        explicit_score = 0.0
        exposure_score = 0.0
        for det in detections:
            label = str(det.get("class") or "").upper()
            score = float(det.get("score") or 0.0)
            if label in _NUDENET_EXPLICIT_LABELS:
                explicit_score = max(explicit_score, score)
            elif label in _NUDENET_EXPOSURE_LABELS:
                exposure_score = max(exposure_score, score)

        image_tensor = preprocess(rgb_img).unsqueeze(0)
        with torch.no_grad():
            img_features = model.encode_image(image_tensor)
            img_features = img_features / img_features.norm(dim=-1, keepdim=True)
            logits = (100.0 * img_features @ text_features.T).softmax(dim=-1)[0]
            probs = [float(x) for x in logits.cpu().tolist()]

        n_unsafe = len(self._UNSAFE_PROMPTS)
        n_swim = len(self._SWIMWEAR_PROMPTS)
        unsafe_prob = sum(probs[:n_unsafe])
        swim_prob = sum(probs[n_unsafe : n_unsafe + n_swim])

        return SafetySignals(
            nudity_score=min(1.0, max(explicit_score, exposure_score)),
            explicit_nudity=explicit_score >= 0.60,
            bath_diaper_medical_score=min(1.0, max(0.0, unsafe_prob)),
            swimwear_shirtless_score=min(1.0, max(0.0, swim_prob)),
        )

    def _sample_video_frames(self, video_path: Path, temp_dir: Path) -> list[Path]:
        fps_expr = f"1/{self._sample_every_sec:g}"
        out_pattern = str(temp_dir / "frame_%05d.jpg")
        io_video = to_extended_os_path(video_path)
        cmd = [
            self._ffmpeg_bin,
            "-v",
            "error",
            "-i",
            str(io_video),
            "-vf",
            f"fps={fps_expr}",
            "-q:v",
            "3",
            out_pattern,
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120.0,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg frame sampling failed on {video_path}: {proc.stderr}")
        frames = sorted(temp_dir.glob("frame_*.jpg"))
        if not frames:
            first_frame = temp_dir / "frame_00001.jpg"
            proc_first = subprocess.run(
                [
                    self._ffmpeg_bin,
                    "-v",
                    "error",
                    "-i",
                    str(io_video),
                    "-frames:v",
                    "1",
                    str(first_frame),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60.0,
                check=False,
            )
            if proc_first.returncode != 0 or not first_frame.is_file():
                raise RuntimeError(f"Zero frames extracted from video {video_path}")
            frames = [first_frame]
        return frames

    def __call__(self, item: SafetyScanInput) -> SafetyDecision:
        decisions: list[SafetyDecision] = []
        if item.media_type == "photo":
            decisions.append(classify_safety_signals(self._score_single_image(item.media_path)))
            return merge_frame_decisions(decisions)

        if item.media_type == "motion_photo":
            decisions.append(classify_safety_signals(self._score_single_image(item.media_path)))
            with tempfile.TemporaryDirectory(prefix="safety_motion_") as tmp_s:
                tmp_dir = Path(tmp_s)
                if item.companion_video_path is not None:
                    motion_video = item.companion_video_path
                else:
                    motion_video = tmp_dir / "embedded_motion.mp4"
                    if not extract_embedded_motion_mp4(item.media_path, motion_video):
                        raise RuntimeError(
                            f"Failed to extract embedded Motion Photo video trailer from "
                            f"{strip_extended_length_prefix(item.media_path)}"
                        )
                frames_dir = tmp_dir / "frames"
                frames_dir.mkdir(parents=True, exist_ok=True)
                for frame_p in self._sample_video_frames(motion_video, frames_dir):
                    decisions.append(classify_safety_signals(self._score_single_image(frame_p)))
            return merge_frame_decisions(decisions)

        with tempfile.TemporaryDirectory(prefix="safety_frames_") as tmp_s:
            for frame_p in self._sample_video_frames(item.media_path, Path(tmp_s)):
                decisions.append(classify_safety_signals(self._score_single_image(frame_p)))
        return merge_frame_decisions(decisions)


# ---------------------------------------------------------------------------
# Fail-Closed Safety Gate Runner over `archive.db`
# ---------------------------------------------------------------------------


def _resolve_safe_path_under_root(root: Path, rel_path: str) -> Path | None:
    """Resolve `rel_path` strictly inside `root` (preventing traversal and handling long paths)."""
    root_clean = Path(os.path.abspath(str(strip_extended_length_prefix(root))))
    cand_clean = Path(os.path.abspath(str(root_clean / Path(rel_path))))
    try:
        cand_clean.relative_to(root_clean)
    except ValueError:
        return None
    cand_io = to_extended_os_path(cand_clean)
    if cand_io.is_file():
        return cand_io

    # NFC/NFD fallback on byte-exact filesystems when `rel_path` Unicode form differs on disk
    parent_io = to_extended_os_path(cand_clean.parent)
    if parent_io.is_dir():
        target_nfc = normalize_nfc(cand_clean.name)
        try:
            for entry in os.listdir(str(parent_io)):
                if normalize_nfc(entry) == target_nfc:
                    alt_io = to_extended_os_path(cand_clean.parent / entry)
                    if alt_io.is_file():
                        return alt_io
        except OSError:
            return None
    return None


def run_safety_gate(
    conn: sqlite3.Connection,
    *,
    takeout_root: str | Path,
    scanner: SafetyScanner | None = None,
    asset_hashes: Iterable[str] | None = None,
    rescan_non_pending: bool = False,
    route_all_swimwear_to_borderline: bool = False,
) -> SafetyGateSummary:
    """Run local safety gate across `archive.db` assets (monotonic fail-closed).

    - Any asset whose file cannot be resolved, whose scanner raises an exception, or whose
      scanner returns `None` fails closed (`cloud_blocked` remains `1`) and logs the failure
      reason to stderr.
    - Persists completed scans via `src.db.record_safety_scan`, which enforces monotonic
      safety transitions and never downgrades `blocked` or unreviewed `borderline` rows.
    """
    root_clean = Path(os.path.abspath(str(strip_extended_length_prefix(takeout_root))))
    if not to_extended_os_path(root_clean).is_dir():
        raise FileNotFoundError(f"Takeout root directory does not exist: {root_clean}")

    active_scanner: SafetyScanner = (
        scanner if scanner is not None else TwoStageLocalSafetyScanner()
    )

    if asset_hashes is not None:
        target_hashes = list(dict.fromkeys(asset_hashes))
    elif rescan_non_pending:
        rows = conn.execute(
            "SELECT file_sha256 FROM assets ORDER BY file_sha256"
        ).fetchall()
        target_hashes = [str(r["file_sha256"]) for r in rows]
    else:
        rows = conn.execute(
            "SELECT file_sha256 FROM assets WHERE safety_status = 'pending' ORDER BY file_sha256"
        ).fetchall()
        target_hashes = [str(r["file_sha256"]) for r in rows]

    evaluated = 0
    cleared = 0
    borderline = 0
    blocked = 0
    yt_flagged = 0
    failed_closed = 0
    logged_errors = 0
    seen_error_messages: set[str] = set()

    def _report_fail_closed(sha_id: str, reason: str) -> None:
        nonlocal logged_errors
        logger.warning("Safety scan fail-closed [%s]: %s", sha_id[:12], reason)
        if reason not in seen_error_messages or logged_errors < MAX_LOGGED_SCAN_ERRORS:
            seen_error_messages.add(reason)
            logged_errors += 1
            print(
                f"WARNING: Safety scan fail-closed [{sha_id[:12]}]: {reason}",
                file=sys.stderr,
            )

    for sha in target_hashes:
        asset = get_asset(conn, sha)
        if asset is None:
            failed_closed += 1
            _report_fail_closed(sha, "Asset row not found in archive.db")
            continue
        if not rescan_non_pending and asset["safety_status"] != "pending":
            continue

        paths = get_asset_paths(conn, sha)
        resolved_media_path: Path | None = None
        chosen_rel_path: str | None = None
        for p_entry in paths:
            rel_p = str(p_entry["rel_path"])
            cand = _resolve_safe_path_under_root(root_clean, rel_p)
            if cand is not None:
                resolved_media_path = cand
                chosen_rel_path = rel_p
                break

        if resolved_media_path is None or chosen_rel_path is None:
            failed_closed += 1
            _report_fail_closed(sha, "Media file missing or outside takeout_root")
            continue

        comp_abs: Path | None = None
        if asset["companion_video_path"]:
            comp_abs = _resolve_safe_path_under_root(
                root_clean,
                str(asset["companion_video_path"]),
            )
            if comp_abs is None:
                failed_closed += 1
                _report_fail_closed(
                    sha,
                    f"Companion video {asset['companion_video_path']!r} missing or outside takeout_root",
                )
                continue

        scan_input = SafetyScanInput(
            file_sha256=sha,
            media_path=resolved_media_path,
            rel_path=chosen_rel_path,
            media_type=str(asset["media_type"] or "photo"),
            companion_video_path=comp_abs,
            duration_sec=float(asset["duration_sec"])
            if asset["duration_sec"] is not None
            else None,
        )

        try:
            raw_out = active_scanner(scan_input)
            decision = _coerce_scanner_output(
                raw_out,
                route_all_swimwear_to_borderline=route_all_swimwear_to_borderline,
            )
        except Exception as exc:
            decision = None
            _report_fail_closed(sha, f"{type(exc).__name__}: {exc}")

        if decision is None:
            failed_closed += 1
            continue

        record_safety_scan(
            conn,
            sha,
            safety_status=decision.safety_status,
            youtube_review=decision.youtube_review,
        )
        updated = get_asset(conn, sha)
        assert updated is not None
        evaluated += 1
        final_status = str(updated["safety_status"])
        if final_status == "clear" and updated["cloud_blocked"] == 0:
            cleared += 1
        elif final_status == "borderline":
            borderline += 1
        else:
            blocked += 1
        if updated["youtube_review"] == 1:
            yt_flagged += 1

    return SafetyGateSummary(
        evaluated=evaluated,
        cleared=cleared,
        borderline=borderline,
        blocked=blocked,
        youtube_review_flagged=yt_flagged,
        failed_closed=failed_closed,
    )


# ---------------------------------------------------------------------------
# Static HTML Human Review Grid (`safety_review.html`) & Decision Applicator
# ---------------------------------------------------------------------------


def _to_local_file_uri(path_str: str | None, takeout_root: Path | None) -> str:
    """Convert a local media or proxy path into a clean `file:///` URI (stripping `\\\\?\\`)."""
    if not path_str:
        return ""
    stripped_input = strip_extended_length_prefix(path_str)
    # Check Windows drive paths (`C:\...`) even if prefixed with `\\?\` originally
    is_abs = stripped_input.is_absolute() or (
        len(str(stripped_input)) >= 3
        and str(stripped_input)[1] == ":"
        and str(stripped_input)[2] in ("\\", "/")
    )
    if not is_abs and takeout_root is not None:
        cand = _resolve_safe_path_under_root(takeout_root, str(stripped_input))
        if cand is None:
            return ""
        clean_target = strip_extended_length_prefix(cand)
    else:
        abs_clean = os.path.abspath(str(stripped_input))
        clean_target = strip_extended_length_prefix(abs_clean)

    try:
        return clean_target.as_uri()
    except ValueError:
        return clean_target.as_posix()


def _is_video_preview_path(path_str: str, media_type: str) -> bool:
    ext = Path(path_str).suffix.lower()
    if ext in STANDARD_VIDEO_EXTENSIONS or ext.startswith(".mp"):
        return True
    if ext in PHOTO_EXTENSIONS:
        return False
    return media_type == "video"


def generate_safety_review_html(
    conn: sqlite3.Connection,
    output_path: str | Path,
    *,
    takeout_root: str | Path | None = None,
) -> Path:
    """Render a self-contained, zero-network static HTML review grid for `borderline` assets.

    Displays every `safety_status = 'borderline'` item (`cloud_blocked = 1`) with local
    thumbnail/video preview, Takeout metadata badges, Approve (`safety_override_by_human = 1`)
    vs. Block controls, `youtube_review` toggle, and one-click `safety_decisions.json` download.
    """
    out_clean = strip_extended_length_prefix(output_path)
    out_io = to_extended_os_path(out_clean)
    to_extended_os_path(out_clean.parent).mkdir(parents=True, exist_ok=True)
    root_clean = (
        Path(os.path.abspath(str(strip_extended_length_prefix(takeout_root))))
        if takeout_root is not None
        else None
    )

    rows = conn.execute(
        """
        SELECT file_sha256, year, media_type, taken_local_iso, chapter_raw_id,
               favorited, people_json, youtube_review, proxy_path
        FROM assets
        WHERE safety_status = 'borderline'
        ORDER BY COALESCE(taken_local_iso, '9999'), file_sha256
        """
    ).fetchall()

    cards_html: list[str] = []
    for row in rows:
        sha = str(row["file_sha256"])
        sha_short = html.escape(sha[:12], quote=True)
        sha_esc = html.escape(sha, quote=True)
        media_type = str(row["media_type"] or "photo")
        taken_iso = html.escape(str(row["taken_local_iso"] or "Undated"), quote=True)
        chapter = html.escape(str(row["chapter_raw_id"] or "undated_review"), quote=True)
        favorited = int(row["favorited"] or 0) == 1
        yt_review = int(row["youtube_review"] or 0) == 1

        try:
            people_list = json.loads(row["people_json"] or "[]")
            if not isinstance(people_list, list):
                people_list = []
        except json.JSONDecodeError:
            people_list = []

        asset_paths = get_asset_paths(conn, sha)
        rel_paths = [str(p["rel_path"]) for p in asset_paths]
        primary_rel = rel_paths[0] if rel_paths else ""
        rel_display = html.escape(primary_rel or sha_short, quote=True)

        preview_uri = ""
        preview_source_path = ""
        if row["proxy_path"]:
            proxy_str = str(row["proxy_path"])
            preview_uri = _to_local_file_uri(proxy_str, None)
            if preview_uri:
                preview_source_path = proxy_str
        if not preview_uri and primary_rel and root_clean is not None:
            preview_uri = _to_local_file_uri(primary_rel, root_clean)
            if preview_uri:
                preview_source_path = primary_rel
        preview_uri_esc = html.escape(preview_uri, quote=True)

        if preview_uri_esc and _is_video_preview_path(preview_source_path, media_type):
            media_tag = (
                f'<video src="{preview_uri_esc}" controls preload="metadata" muted></video>'
            )
        elif preview_uri_esc:
            media_tag = f'<img src="{preview_uri_esc}" alt="{rel_display}" loading="lazy" />'
        else:
            media_tag = '<div class="no-preview">No local preview URI</div>'

        badges: list[str] = [
            '<span class="badge badge-borderline">BORDERLINE</span>',
            f'<span class="badge badge-type">{html.escape(media_type, quote=True)}</span>',
        ]
        if favorited:
            badges.append('<span class="badge badge-fav">★ Favorited</span>')
        if yt_review:
            badges.append('<span class="badge badge-yt">YouTube Review</span>')
        for person in people_list:
            badges.append(
                f'<span class="badge badge-person">{html.escape(str(person), quote=True)}</span>'
            )

        yt_checked = "checked" if yt_review else ""
        cards_html.append(
            f"""
      <article class="review-card" data-sha256="{sha_esc}" data-decision="pending">
        <div class="media-frame">{media_tag}</div>
        <div class="card-body">
          <div class="badges">{"".join(badges)}</div>
          <div class="meta-path" title="{rel_display}">{rel_display}</div>
          <div class="meta-sub">{taken_iso} • {chapter} • <code>{sha_short}</code></div>
          <label class="yt-toggle">
            <input type="checkbox" class="yt-review-checkbox" {yt_checked} />
            Require explicit YouTube approval (<code>youtube_review=1</code>)
          </label>
          <div class="actions">
            <button type="button" class="btn btn-approve" data-action="approve">
              Approve Override
            </button>
            <button type="button" class="btn btn-block" data-action="block">
              Block Permanently
            </button>
            <button type="button" class="btn btn-reset" data-action="pending">
              Reset
            </button>
          </div>
        </div>
      </article>"""
        )

    empty_banner = (
        '<p class="empty-state">No borderline safety items pending human review.</p>'
        if not cards_html
        else ""
    )

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file: data:; media-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline';" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Stage 1 Local Safety Gate — Human Review ({len(cards_html)} Borderline)</title>
  <style>
    :root {{ color-scheme: dark; font-family: system-ui, -apple-system, Segoe UI, sans-serif; }}
    body {{ margin: 0; background: #0f172a; color: #e2e8f0; }}
    header {{ position: sticky; top: 0; z-index: 10; background: #1e293b; border-bottom: 1px solid #334155; padding: 1rem 1.5rem; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 1rem; }}
    h1 {{ margin: 0; font-size: 1.15rem; }}
    .summary {{ font-size: 0.9rem; color: #94a3b8; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 1rem; padding: 1.5rem; }}
    .review-card {{ background: #1e293b; border: 2px solid #334155; border-radius: 10px; overflow: hidden; display: flex; flex-direction: column; }}
    .review-card[data-decision="approve"] {{ border-color: #22c55e; }}
    .review-card[data-decision="block"] {{ border-color: #ef4444; }}
    .media-frame {{ height: 220px; background: #020617; display: flex; align-items: center; justify-content: center; overflow: hidden; }}
    .media-frame img, .media-frame video {{ max-width: 100%; max-height: 100%; object-fit: contain; }}
    .no-preview {{ color: #64748b; font-size: 0.85rem; }}
    .card-body {{ padding: 0.85rem; display: flex; flex-direction: column; gap: 0.5rem; }}
    .badges {{ display: flex; flex-wrap: wrap; gap: 0.35rem; }}
    .badge {{ font-size: 0.72rem; padding: 0.15rem 0.45rem; border-radius: 4px; font-weight: 600; }}
    .badge-borderline {{ background: #f59e0b; color: #0f172a; }}
    .badge-type {{ background: #334155; color: #f8fafc; }}
    .badge-fav {{ background: #eab308; color: #0f172a; }}
    .badge-yt {{ background: #38bdf8; color: #0f172a; }}
    .badge-person {{ background: #475569; color: #e2e8f0; }}
    .meta-path {{ font-size: 0.85rem; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    .meta-sub {{ font-size: 0.78rem; color: #94a3b8; }}
    .yt-toggle {{ font-size: 0.78rem; color: #cbd5e1; display: flex; align-items: center; gap: 0.4rem; }}
    .actions {{ display: flex; gap: 0.4rem; margin-top: 0.25rem; }}
    .btn {{ flex: 1; padding: 0.45rem 0.5rem; border: none; border-radius: 6px; font-weight: 600; cursor: pointer; font-size: 0.8rem; }}
    .btn-approve {{ background: #16a34a; color: #fff; }}
    .btn-block {{ background: #dc2626; color: #fff; }}
    .btn-reset {{ background: #334155; color: #e2e8f0; flex: 0 0 auto; }}
    .btn-export {{ background: #2563eb; color: #fff; padding: 0.55rem 1rem; border: none; border-radius: 6px; font-weight: 600; cursor: pointer; }}
    .empty-state {{ padding: 2rem; text-align: center; color: #94a3b8; }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Stage 1 Local Safety Gate — Borderline Human Review</h1>
      <div class="summary" id="review-summary">
        Total borderline: {len(cards_html)} • Approved overrides: 0 • Blocked: 0
      </div>
    </div>
    <button type="button" class="btn-export" id="export-decisions-btn">
      Download safety_decisions.json
    </button>
  </header>
  {empty_banner}
  <main class="grid">{"".join(cards_html)}
  </main>
  <script>
    function updateSummary() {{
      const cards = Array.from(document.querySelectorAll('.review-card'));
      const approved = cards.filter(c => c.getAttribute('data-decision') === 'approve').length;
      const blocked = cards.filter(c => c.getAttribute('data-decision') === 'block').length;
      document.getElementById('review-summary').textContent =
        `Total borderline: ${{cards.length}} • Approved overrides: ${{approved}} • Blocked: ${{blocked}}`;
    }}
    document.addEventListener('click', (event) => {{
      const actionBtn = event.target.closest('button[data-action]');
      if (actionBtn) {{
        const card = actionBtn.closest('.review-card');
        if (card) {{
          card.setAttribute('data-decision', actionBtn.getAttribute('data-action'));
          updateSummary();
        }}
        return;
      }}
      if (event.target.closest('#export-decisions-btn')) {{
        exportDecisions();
      }}
    }});
    function exportDecisions() {{
      const decisions = [];
      for (const card of document.querySelectorAll('.review-card')) {{
        const state = card.getAttribute('data-decision');
        if (state !== 'approve' && state !== 'block') continue;
        const ytBox = card.querySelector('.yt-review-checkbox');
        decisions.push({{
          file_sha256: card.getAttribute('data-sha256'),
          approved: state === 'approve',
          youtube_review: ytBox ? ytBox.checked : null
        }});
      }}
      const payload = JSON.stringify({{ decisions }}, null, 2);
      const blob = new Blob([payload], {{ type: 'application/json' }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'safety_decisions.json';
      a.click();
      URL.revokeObjectURL(url);
    }}
  </script>
</body>
</html>
"""
    out_io.write_text(document, encoding="utf-8", newline="\n")
    return out_clean


def apply_safety_review_decisions(
    conn: sqlite3.Connection,
    decisions_source: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> SafetyReviewApplySummary:
    """Apply exported human safety review decisions from `safety_review.html` into `archive.db`."""
    raw_obj: Any
    if isinstance(decisions_source, (str, Path)):
        raw_obj = json.loads(
            to_extended_os_path(decisions_source).read_text(encoding="utf-8")
        )
    else:
        raw_obj = decisions_source

    if isinstance(raw_obj, Mapping):
        entries = raw_obj.get("decisions")
        if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
            raise ValueError("Decisions JSON object must contain a 'decisions' list")
    elif isinstance(raw_obj, Sequence) and not isinstance(raw_obj, (str, bytes)):
        entries = raw_obj
    else:
        raise TypeError("decisions_source must be a JSON file path, dict, or list of dicts")

    approved_count = 0
    rejected_count = 0

    with _atomic(conn):
        for idx, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                raise ValueError(f"decisions[{idx}] must be an object")
            sha = entry.get("file_sha256")
            if not isinstance(sha, str) or not sha.strip():
                raise ValueError(f"decisions[{idx}].file_sha256 must be a non-empty string")
            approved = entry.get("approved")
            if not isinstance(approved, bool):
                raise TypeError(
                    f"decisions[{idx}].approved must be a strict boolean, got {approved!r}"
                )
            yt_review = entry.get("youtube_review")
            if yt_review is not None and not isinstance(yt_review, bool):
                raise TypeError(
                    f"decisions[{idx}].youtube_review must be a boolean or null, got {yt_review!r}"
                )

            set_safety_override(
                conn,
                sha.strip(),
                approved=approved,
                youtube_review=yt_review,
            )
            if approved:
                approved_count += 1
            else:
                rejected_count += 1

    return SafetyReviewApplySummary(
        total_decisions=approved_count + rejected_count,
        approved_overrides=approved_count,
        rejected_blocks=rejected_count,
    )


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 1 Local Safety Gate & Human Review HTML Grid."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Run local safety scan and emit safety_review.html.")
    p_scan.add_argument("--takeout-root", required=True, type=Path)
    p_scan.add_argument("--db", required=True, type=Path)
    p_scan.add_argument("--review-html", default=None, type=Path)

    p_html = sub.add_parser("render-html", help="Generate safety_review.html for borderline rows.")
    p_html.add_argument("--db", required=True, type=Path)
    p_html.add_argument("--output", required=True, type=Path)
    p_html.add_argument("--takeout-root", default=None, type=Path)

    p_apply = sub.add_parser(
        "apply-decisions",
        help="Apply exported safety_decisions.json human overrides to archive.db.",
    )
    p_apply.add_argument("--db", required=True, type=Path)
    p_apply.add_argument("--decisions", required=True, type=Path)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)
    conn = connect_db(args.db)
    try:
        init_db(conn)
        if args.command == "scan":
            summary = run_safety_gate(conn, takeout_root=args.takeout_root)
            if args.review_html is not None:
                generate_safety_review_html(
                    conn,
                    args.review_html,
                    takeout_root=args.takeout_root,
                )
            print(json.dumps(summary.__dict__, indent=2))
            if summary.evaluated == 0 and summary.failed_closed > 0:
                print(
                    f"ERROR: Safety gate evaluated 0 assets while {summary.failed_closed} "
                    "asset(s) failed closed (verify local ML dependencies and media paths).",
                    file=sys.stderr,
                )
                return 1
        elif args.command == "render-html":
            out = generate_safety_review_html(
                conn,
                args.output,
                takeout_root=args.takeout_root,
            )
            print(json.dumps({"review_html": str(out)}, indent=2))
        elif args.command == "apply-decisions":
            res = apply_safety_review_decisions(conn, args.decisions)
            print(json.dumps(res.__dict__, indent=2))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
