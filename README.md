# Family Doc Pipeline

A local-first Python + React/Remotion pipeline that transforms local Google Takeout photo and video archives into narrative-driven, 6–10 minute annual family documentaries ready for private archival playback and Unlisted YouTube sharing.

## Pipeline Architecture

The pipeline is organized into five deterministic, resumable stages backed by a local SQLite database (`archive.db`) and strict Pydantic v2 data contracts:

1. **Stage 1 — Local Ingestion, Timezones, Chaptering & Safety Gate ($0 local)**
   - Matches Google Takeout sidecar metadata (`.supplemental-metadata.json` truncations, duplicate counters, `-edited` variants, and Motion/Live Photo pairs) without ever modifying source archives.
   - Resolves photo and video timestamps without double-shifting EXIF wall-clock times, preserves missing-EXIF messaging photos, deduplicates bursts via perceptual hashing + sharpness scoring, and organizes media deterministically into Trip + Calendar Month chapters.
   - Generates lightweight 512px JPEG and 480p 30 fps CFR MP4 proxies, runs Silero VAD speech detection, and applies a mandatory two-stage local safety gate (`NudeNet` + `OpenCLIP`).

2. **Stage 2 — Multimodal Curation (Gemini Developer API — Paid Tier Flex)**
   - **Pass 2A (`gemini-3.5-flash-lite`):** Tournament-chunked chapter ranking (respecting the 10-video-per-request cap) with laughter interval extraction and composite SQLite caching keyed by `(input_set_hash, stage_name, prompt_hash, model_version, params_hash)`.
   - **Pass 2B (`gemini-helium`):** Consolidates raw chapters into 6–9 cohesive story chapters (90–120 slots) and emits an editable `storyboard.json` with speech-boundary-snapped video trims and ranked alternates.

3. **Stage 3 — Director's Gate UI (`ui-director/`)**
   - Local FastAPI + React/Vite editor with an embedded `@remotion/player` preview.
   - Supports approving/rejecting slots, swapping alternates, interactive video trim sliders, rescuing rejected memories, and approving safety/YouTube review items before locking the storyboard.

4. **Stage 4 — Timeline Compilation, Media Prep, Soundtrack & Audio Mastering**
   - Compiles the locked `storyboard.json` into 30 fps integer-frame `timeline_manifest.{cut_name}.json` truth files (one per cut).
   - Normalizes VFR clips to 30 fps CFR, tone-maps HDR clips (and only HDR clips) to Rec.709 SDR, converts HEIC stills to oriented JPEGs, and prepares Motion Photo hold frames.
   - Generates instrumental soundtrack cues via `lyria-4` (`v1beta`) and mixes a single 48 kHz stereo master WAV per cut using pre-normalized buses, deterministic VAD/laughter/voiceover ducking, and linear static gain + true-peak limiting (`-14.0 LUFS`, `-1.5 dBTP`).

5. **Stage 5 — Remotion v4 Rendering (`remotion-studio/`)**
   - Consumes `timeline_manifest.{cut_name}.json` directly, rendering muted `<OffthreadVideo>` clips against the cut's single pre-mixed master WAV at frame 0 for frame-accurate audio/video sync across cross-dissolves, Ken Burns pans, `native_motion` play-then-hold slots, and `vertical_ambient_blur` portrait framing.

## Local-First Privacy & Safety Design

- **Read-Only Originals:** Raw Google Takeout directories are treated as strictly read-only; all proxies, databases, manifests, and exports live in separate working directories outside Git.
- **Fail-Closed Cloud Safety Gate:** Every asset defaults to `cloud_blocked = 1` (`safety_status = "pending"`) in `archive.db`. Unscanned, missing, blocked, or unapproved borderline assets are physically barred from cloud upload.
- **Zero Cloud Retention:** Every Gemini request sets `store=False`, and Files API uploads are deleted in a `finally` block regardless of success or failure.
- **Dual-Cut Isolation (`local_master` vs. `youtube_safe`):** The database (`archive.db`) is the single source of truth for safety and YouTube review flags. Any `local_only` or unapproved `youtube_review` slot must carry a verified `youtube_safe_substitute` before compiling the `youtube_safe` cut into its own manifest, audio mix, chapter markers, and MP4.
- **No Personal Data in Git:** `.gitignore` strictly excludes `config/profile.yaml`, `.env`, SQLite databases, generated artifacts, and media files.

## Tech Stack

- **Core Pipeline:** Python 3.12+, Pydantic v2 (`>=2.9`), SQLite, `pytest`
- **Media & Local ML:** FFmpeg / FFprobe, `pillow-heif`, OpenCV, Silero VAD, `NudeNet`, `OpenCLIP`, optional Demucs vocal isolation
- **Cloud APIs (Paid Tier):** `google-genai==3.12.0` (`gemini-3.5-flash-lite`, `gemini-helium`, `lyria-4` via `v1beta`)
- **Director's Gate UI & Renderer:** FastAPI, React, Vite, Remotion v4 (`@remotion/player`)

## Setup

### Prerequisites

- Python 3.12+
- FFmpeg and FFprobe on `PATH` (for media prep and audio mastering stages)
- Node.js 22+ (for the Stage 3 UI and Stage 5 Remotion studio)

### Installation

```bash
git clone <your-repo-url>
cd family-doc-pipeline

python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### Configuration

1. Keep your personal media archive and SQLite database outside this Git repository (with a 3-2-1 backup strategy).
2. Create your local `config/profile.yaml` from `config/profile.example.yaml` once available (never commit `config/profile.yaml`).
3. Store API credentials in a local `.env` file (git-ignored) and configure a billing cap / prepay ceiling before running Stage 2 or Stage 4 music generation.

### Running Tests

```bash
pytest -v
```

## Documentation & Workflow

- [`BUILD_BRIEF.md`](BUILD_BRIEF.md) — Canonical architecture, data contracts (`storyboard.json` & `timeline_manifest.json`), and milestone acceptance tests.
- [`AGENTS.md`](AGENTS.md) — Workspace guardrails for module-by-module development.
- [`REVIEW_PROMPT.md`](REVIEW_PROMPT.md) — Independent code review checklist applied to every feature branch before merging to `main`.
