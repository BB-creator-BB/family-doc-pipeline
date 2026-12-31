# BUILD BRIEF: Automated Yearly Family Documentary Pipeline (v2.3 Final)

## 1. Purpose & Delivery Model

Build a local-first Python + React/Remotion pipeline that transforms local Google Takeout photo and video archives (2014–2026, plus future annual runs) into narrative-driven, 6–10 minute annual family documentaries ready for private archival playback and Unlisted YouTube upload.

- **Builder:** Google Antigravity (one scoped milestone/module per fresh session, on its own branch, test-first, clean git commits).
- **Code Reviewer:** A Claude model in a separate, review-only Antigravity conversation. It audits each branch diff against this brief, the schema invariants, and the pass/fail tests. It never edits code. See `REVIEW_PROMPT.md`.
- **Runtime Stack:**
  - **Local PC ($0):** Takeout ingestion, safety gate, proxy encoding, VAD, timeline compilation, media prep, audio mastering, Director's Gate UI, and Remotion v4 rendering.
  - **Gemini Developer API (Paid Tier — Flex):** `gemini-3.5-flash-lite` (Pass 2A) and `gemini-helium` (Pass 2B).
  - **Music API (Paid Tier):** `lyria-4` (`v1beta`).
  - **Explicitly Out of Scope for v1:** `gemini-omni-1.2-flash` animation, Google Flow (optional later, by hand, for a few favourite stills), `agy -p` as a runtime proxy, automated YouTube uploads, direct Google Photos API calls, and side-by-side diptych layouts (one asset per slot; portrait media uses `vertical_ambient_blur`).

## 2. Non-Negotiable Architectural Guardrails

- **Paid API Only & Billing Ceiling:** All cloud calls use the Gemini Developer API Paid Tier (where Google does not use inputs to improve products). Billing protection relies on an AI Studio Prepay account with Auto-Reload OFF, plus a CLI pre-flight USD cost estimator requiring confirmation before paid runs.
- **No Cloud Retention of Family Media:** The Interactions API stores every request by default (55 days on the paid tier). Every Stage 2 request must set `store=False`. Files uploaded through the Files API must be deleted in a `finally` block as soon as the response is saved or fails. Google still keeps short-term abuse-monitoring logs, so the local safety gate stays mandatory.
- **Real Photos and the Coding Agent:** The owner accepts Google services processing his photos. Antigravity may run the pipeline on `D:\FamilyArchive` and read file names, metadata, and logs. Two limits remain:
  - **Originals are read-only.** Never modify, rename, move, or delete anything in `raw_takeout\`. Write only to `archive.db`, `cache_proxies\`, `generated\`, and `exports\`. Develop on a copied one-month sample first.
  - **Do not open or screenshot an image until `archive.db` says `cloud_blocked = 0`.** Opening an image sends it to a cloud model, so the safety gate applies to the agent too. Before the gate exists, view only `tests/fixtures/` and photos the owner hand-picked.
- **True 3-2-1 Backup Prerequisite:** Before processing any year, raw Takeout archives live on (1) local SSD, (2) local external USB/NAS drive, and (3) offsite storage (original Google Photos cloud archive plus encrypted offsite backup of `archive.db`, `profile.yaml`, `year_context.yaml`, and `storyboard.json`).
- **Zero Silent Memory Loss:** Never auto-drop missing-EXIF photos (WhatsApp/Zalo). Protect Google Photos `favorited` and `people`-tagged items from junk rejection, while still running burst deduplication and within-chapter ranking on them.
- **Two-Stage Local Safety Gate & Dual-Cut Isolation:** Before any media is uploaded to Gemini, run a local two-stage safety screen (`NudeNet` + `OpenCLIP`).
  - Safety flags override favorites and people-tag whitelists.
  - High-confidence bath/diaper/nudity/medical flags are set to `cloud_blocked = 1` and physically barred from cloud upload.
  - **Fail closed:** `cloud_blocked` defaults to `1` (`true`). Unscanned (`pending`), missing rows, or failed scans count as blocked.
  - **One source of truth:** The safety and YouTube review state lives in `archive.db`. Copies in `storyboard.json` are display-only. The cloud upload function and the `youtube_safe` compile must look up every asset in `archive.db` and abort if `archive.db` disagrees or blocks the asset. The `local_master` cut never leaves the PC, so it ignores safety state (this lets Weekend 1 render before the gate exists).
  - **Purpose of the gate:** Account safety and what other people see—not secrecy from Google. An automated child-safety flag can lock the entire Google account, so this gate is never optional.
  - Uncertain nudity routes to a fast local review grid (`safety_review.html`), where explicit human approval (`safety_override_by_human = 1`) clears `cloud_blocked` to `0`.
  - Ordinary beach, pool, swimwear, and shirtless-child photos with no nudity signal **may go to Gemini** (`safety_status = "clear"`, `cloud_blocked = 0`). They receive `youtube_review = 1` and require `youtube_approved = 1` before they can appear in the `youtube_safe` cut.
  - Any `cloud_blocked` item manually rescued in Stage 3 (or any `youtube_review = 1` item with `youtube_approved = 0`) is locked to `export_scope = "local_only"` and must carry a `youtube_safe_substitute` (`cloud_blocked = false`, `export_scope = "both"`, and YouTube-cleared in `archive.db`). When `cuts` includes both `local_master` and `youtube_safe`, Stage 4/5 compiles two separate manifests, two separate audio mixes, two separate chapter files, and two separate MP4s.
- **Single Frame-Accurate Timeline Truth:** Both FFmpeg audio mixing and Remotion video rendering compile from the same 30 fps integer-frame `timeline_manifest.{cut_name}.json`. Cross-dissolve frame overlaps are pre-calculated inside the manifest. Every video clip in Remotion renders muted against the single pre-mixed master WAV at frame 0.
- **Composite Cache Key:** Every AI response and generated asset in `archive.db` is keyed by `(input_set_hash, stage_name, prompt_hash, model_version, params_hash)`. `input_set_hash` is the SHA-256 of the ordered list of every input file hash in that request (because relative rankings depend on which photos were compared together; for single-file steps it is that file's hash). Checkpoint after every chunk so prompt changes invalidate cleanly and interrupted runs resume without re-billing.

## 3. Repository, Storage Layout & SQLite Core

Keep code in Git; keep heavy media and SQLite state outside Git on local SSD:

~~~text
family-doc-pipeline/                 # Git repo (Antigravity workspace)
├── AGENTS.md                        # Short Antigravity workspace rules pointing to BUILD_BRIEF.md
├── REVIEW_PROMPT.md                 # Prompt for the review-only Claude conversation
├── BUILD_BRIEF.md                   # This document (canonical spec)
├── pyproject.toml                   # Python 3.12+, google-genai==3.12.0 (pinned), pydantic>=2.9, pillow-heif, pytest
├── .gitignore                       # Ignores config/profile.yaml, *.db, .env, media artifacts
├── config/
│   ├── profile.example.yaml         # Template only; real profile.yaml is git-ignored
│   └── models.yaml                  # Model IDs, Flex settings, media resolution
├── src/
│   ├── __init__.py
│   ├── schemas.py                   # Pydantic v2 models for storyboard.json & timeline_manifest.json
│   ├── db.py                        # SQLite schema & composite cache helpers
│   ├── stage1_ingest.py             # Takeout sidecars, timezones, burst dedup, Trip/Month chapters, proxies, VAD
│   ├── stage1_safety.py             # NudeNet + OpenCLIP two-stage gate + borderline review HTML
│   ├── stage2_curate.py             # Gemini Flex client, Pass 2A tournament, Pass 2B director
│   ├── timeline_compiler.py         # storyboard.json -> dual-cut frame-accurate timeline_manifest.json
│   ├── media_prep.py                # VFR->30fps CFR, HDR->SDR (HDR clips only), HEIC->JPEG, Motion Photos
│   ├── audio_mixer.py               # Pre-norm, 3-tier VAD/laughter/VO ducking, static gain + limiter
│   └── music_gen.py                 # Lyria 4 (v1beta) WAV generator
├── ui-director/                     # Stage 3: FastAPI + React/Vite + @remotion/player
├── remotion-studio/                 # Stage 5: Remotion v4 compositions (muted clips + master WAV)
└── tests/                           # Unit + integration tests per milestone

D:\FamilyArchive\                    # External to Git (3-2-1 backed up)
├── archive.db                       # SQLite master DB
├── raw_takeout\2014..2026\          # Immutable Takeout folders (READ-ONLY)
├── context\                         # YYYY_facts.yaml + optional chapter voice memos
├── cache_proxies\2014..2026\        # 512px JPEGs + 480p 30fps CFR AAC MP4 proxies
├── generated\2014..2026\            # Normalized full-length clips, JPEG stills, Lyria WAVs, master mixes, manifests
└── exports\                         # YYYY_local_master.mp4, YYYY_youtube_safe.mp4, chapters.txt
~~~

### Core SQLite Tables (`archive.db`)

- **`assets`:** `file_sha256` (PK), `year`, `media_type` (`photo`|`video`|`motion_photo`), `companion_video_path`, `duration_sec`, `source_type` (`camera`|`messaging`|`screenshot`), `taken_local_iso`, `timezone_name`, `tz_source` (`exif_offset`|`gps`|`nearest_gps`|`trip`|`exif_local`|`home_fallback`|`undated`), `time_conflict` (`0`|`1`), `lat`, `lon`, `favorited` (`0`|`1`), `people_json`, `phash`, `burst_group_id`, `is_burst_primary` (`0`|`1`), `sharpness_score`, `chapter_raw_id`, `cloud_blocked` (`INTEGER NOT NULL DEFAULT 1`), `safety_status` (`pending`|`clear`|`borderline`|`blocked`, `DEFAULT 'pending'`), `safety_override_by_human` (`0`|`1`), `youtube_review` (`0`|`1`, `DEFAULT 0`), `youtube_approved` (`0`|`1`, `DEFAULT 0`), `proxy_path`, `vad_speech_json`, `laughter_json`, `is_vfr` (`0`|`1`), `is_hdr` (`0`|`1`).
- **`asset_paths`:** `file_sha256` (FK -> `assets.file_sha256`), `rel_path` (UNIQUE), `album`. Takeout exports the same file in its year folder and in every album, so one hash can have many paths. Merge `favorited` (OR) and `people_json` (set union) across all copies.
- **`ai_cache`:** `cache_key` (PK = SHA-256 of `input_set_hash|stage_name|prompt_hash|model_version|params_hash`), `stage_name`, `model_version`, `input_hashes_json`, `response_json`, `input_tokens`, `output_tokens`, `cost_usd`, `created_at`.

## 4. Stage-by-Stage Technical Specification

### Stage 1: Safe Ingestion, Timezones, Chaptering & Proxies (Local, $0)

- **Resilient Takeout Sidecar Matcher:** Handle Google Takeout's 46–51 character `.supplemental-metadata.json` truncation, shifted duplicate counters (`IMG_3479(1).jpg` matching `IMG_3479.jpg.supplemental-metadata(1).json`), `-edited` variants, and companion Live/Motion Photo `.MP4`/`.MOV` pairs (linked as `media_type = "motion_photo"`).
- **Photo vs. Video Timezone Resolution (Strict Rules):**
  - **Photo precedence:** (1) EXIF `DateTimeOriginal` (already local wall-clock time; never shift; use `OffsetTimeOriginal` for timezone when present). (2) Takeout `photoTakenTime` (Unix UTC), converted to local. (3) Filename date.
  - **Video precedence:** (1) QuickTime `com.apple.quicktime.creationdate` (carries its own offset). (2) Takeout `photoTakenTime` (Unix UTC), converted to local. (3) MP4/MOV `CreateDate`, treated as UTC (`CreateDate` comes last because some cameras wrongly write local time into it).
  - **UTC to local chain:** Asset's own GPS (`timezonefinder`), then nearest GPS-tagged asset within ±12 hours, then timezone of the trip containing it, then active `home_locations` entry in `profile.yaml`.
  - **Conflicts:** If two valid timestamp sources differ by more than 24 hours after conversion, set `time_conflict = 1` and surface for review.
  - Never trust OS file-modified dates. Items with no valid metadata timestamp go to `tz_source = "undated"` and `chapter_raw_id = "undated_review"`.
- **Non-Destructive Triage & Burst Deduplication:**
  - Missing-EXIF images (WhatsApp/Zalo) are tagged `source_type = "messaging"` and kept unless flagged by a strict screenshot/receipt detector (exact screen aspect ratio plus high OCR text density).
  - Favorites and `people`-tagged photos cannot be dropped by the screenshot/blur filter, but still participate in burst grouping and Stage 2 ranking (favorites receive a ranking tie-breaker).
  - Group bursts within 10 seconds and `pHash` Hamming distance <= 6; elect sharpest frame via OpenCV Laplacian variance and retain siblings as burst alternates.
- **Deterministic Trip + Month Chaptering (No HDBSCAN):**
  - Using dated `home_locations` in `profile.yaml` (e.g., Saigon, Nha Trang, Vancouver, Chilliwack), any span of 1 or more nights spent > 50 km from the active home location becomes a Trip Chapter (named via offline GeoNames reverse geocoding).
  - All remaining at-home media groups by Calendar Month, ensuring quiet home milestones are never dropped as clustering noise.
- **True Media Proxies & Local Speech Detection:**
  - **Photos:** 512px max-edge JPEGs (decoding HEIC via `pillow-heif`).
  - **Videos:** 480p H.264 30 fps CFR MP4s with AAC audio (no silent contact sheets).
  - Run Silero VAD on every video proxy and persist `[start_ms, end_ms]` speech spans in `archive.db`.
- **Two-Stage Local Safety Gate (`stage1_safety.py`, mandatory before Weekend 2's first cloud call):**
  - Run `NudeNet` + `OpenCLIP` (scoring prompts for toddler bath, diaper, nudity, medical exposure, swimwear, shirtless children) on every photo and sampled video frames (1 frame per 2s).
  - High-confidence nudity/bath/diaper/medical -> `safety_status = "blocked"`, `cloud_blocked = 1` (overrides favorites/people tags).
  - Uncertain nudity band -> `safety_status = "borderline"`, `cloud_blocked = 1` until reviewed in local thumbnail grid (`safety_review.html`). Clicking Approve sets `safety_override_by_human = 1`, `cloud_blocked = 0`.
  - Ordinary beach, pool, swimwear, and shirtless-child photos with no nudity signal -> `safety_status = "clear"`, `cloud_blocked = 0`, `youtube_review = 1`.

### Stage 2: Multimodal Curation via Gemini Flex API

Use `google-genai==3.12.0` with `client = genai.Client(http_options={"api_version": "v1beta", "timeout": 900000})`, `service_tier="flex"`, and `store=False`. Set `api_version="v1beta"` explicitly because SDK 3.0 changed its default to `v1`.

- **Mandatory SDK Rules:**
  - Omit `temperature`, `top_p`, and `top_k` on all requests (`top_k` returns HTTP 400 on `gemini-3.5-flash-lite` and `gemini-helium`).
  - Set `store=False` on every request, and delete Files API uploads inside a `finally` block.
  - Send at most **10 videos per request** (Gemini hard limit). Chunks containing videos split on whichever hits first: 40 assets or 10 videos.
  - Do not mix `thinking_level` with legacy `thinking_budget`. Helium defaults to high thinking (billed as output), so log thinking/output tokens on the first run.
  - Set per-item `"resolution": "low"` on image/video inputs to control token billing (audio is fixed at 25 tokens/sec).
  - Implement exponential backoff retries for HTTP 429, 503, and transient `httpx2` timeout/network errors (`google.genai.errors.APIError` + `httpx2.HTTPError`). Cap concurrent workers (start at 4–6).
  - Verify `cloud_blocked == 0` in `archive.db` immediately before reading/uploading every asset. Checkpoint every completed chunk to `ai_cache` immediately.
  - Pass Takeout `people_json` names alongside each asset in the prompt.
- **Pass 2A — Tournament-Chunked Chapter Ranking (`gemini-3.5-flash-lite`, Flex: $0.15 in / $1.25 out per 1M):**
  - Process one raw chapter at a time. Split chapters with > 40 candidates into chunks of `min(40 assets, 10 videos)` (advancing top 8–10 per chunk), followed by a chapter finals round.
  - Enforce proportional chapter quotas to produce 200–250 finalists + ranked alternates per year.
  - For every video proxy, extract `laughter_intervals_sec` alongside speech notes, store in `assets.laughter_json`, and merge with Silero VAD speech intervals into `ducking_intervals_sec`.
- **Pass 2B — Documentary Director (`gemini-helium`, Flex: $0.75 in / $3.75 out per 1M):**
  - Consumes `context/YYYY_facts.yaml`, local Whisper transcripts of optional chapter voice memos, and the 200–250 finalists. Photos are sent as images; videos are sent as Pass 2A's written description, speech/laughter intervals, and 2–3 keyframes (avoiding the 10-video request cap).
  - Consolidates raw Trip/Month clusters into **6–9 cohesive story chapters**.
  - Targets **6–10 minutes = 90–120 clip slots** (~3.5s per photo, ~5–7s per video).
  - Prioritizes real video and `native_motion` (Live/Motion Photos; 2014–2016 relies primarily on real video + Ken Burns). Motion clips are shorter than their slot, so play the motion once and then hold on the full-resolution still.
  - Emits `storyboard.json` with `start_sec` / `end_sec` trim bounds for every primary clip, every alternate, and any `youtube_safe_substitute`, snapped locally to the nearest Silero VAD speech pause (±0.8s) so dialogue never cuts mid-word.

### Stage 3: Director's Gate UI (`ui-director/`)

Local FastAPI backend + React/Vite frontend at `http://localhost:8080`:

- **Storyboard Editor:** Approve/reject slots, reorder or rename chapters, edit lower-thirds, toggle `native_motion` vs `ken_burns`, and one-click **Swap** using pre-trimmed alternates.
- **Video Trim Sliders:** Interactive `start_sec` / `end_sec` trim controls for every video slot—required for video clips rescued from Browse Rejected that have no Pass 2B trims.
- **Three Review Tabs:**
  1. **Main Storyboard**
  2. **Browse Rejected** (rescue missed memories)
  3. **Local-Only Rescues, Borderline Safety & YouTube Review:** Badged `LOCAL ONLY` unless human-cleared in `archive.db`; enforces that every `local_only` slot has an approved `youtube_safe_substitute` before locking; provides one-click `youtube_approved` sign-off for `youtube_review = 1` beach/swimwear items.
- **Live Preview:** Embedded `@remotion/player` playing 480p audio proxies + voice memos before final mastering.

### Stage 4: Timeline Compiler, Media Prep, Music & Audio Mastering

- **Timeline Compiler (`timeline_compiler.py`):**
  - Reads locked `storyboard.json` and queries `archive.db` as the **single source of truth** for safety and YouTube status.
  - Always compiles `timeline_manifest.local_master.json` at constant **30 fps** integer frames (ignoring safety state because `local_master` never leaves the PC).
  - When `"youtube_safe"` is in `storyboard.cuts`, compiles a second independent `timeline_manifest.youtube_safe.json`, swapping every `local_only` slot with its `youtube_safe_substitute`, verifying every resulting asset has `cloud_blocked == 0` AND (`youtube_review == 0` OR `youtube_approved == 1`) in `archive.db` (aborting hard on any mismatch), and recalculating every downstream frame index, audio event, and chapter timestamp independently.
- **Media Prep (`media_prep.py`):**
  - Prepares full-length normalized assets into `generated\YYYY\` (reusable across trim tweaks):
    - **VFR -> 30 fps CFR** (`-fps_mode cfr -r 30`).
    - **HDR -> Rec.709 SDR on HDR clips ONLY** (checked via `is_hdr` / `ffprobe` color transfer; never tone-map already-SDR clips): `zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p`.
    - **HEIC -> full-res JPEG** (`pillow-heif`, preserving EXIF orientation) so Remotion/Chromium loads stills reliably.
    - **Motion Photos:** Normalizes companion motion video to 30 fps CFR SDR plus full-res JPEG hold still.
- **Custom Soundtrack (`music_gen.py`):** Calls `lyria-4` with `http_options={"api_version": "v1beta", "timeout": 300000}` and `response_format={"type": "audio", "mime_type": "audio/wav"}` ($0.10 flat per 48 kHz stereo track, up to 5 min).
- **3-Tier Pre-Normalized Audio Master (`audio_mixer.py`):** Builds one 48 kHz stereo master WAV **per cut** directly from `timeline_manifest.{cut_name}.json`:
  - **Pre-Normalize Every Input Bus First:** Measure and level each voiceover (`-16 LUFS`) and each trimmed clip (`-18 LUFS`) using static gain before mixing.
  - **Optional Vocal Isolation:** If `isolate_vocals_demucs == true` (copyrighted radio/TV bleeding into a home video), run local Demucs stem separation and retain only vocals.
  - **Deterministic Envelope Ducking (VAD + Laughter + Voiceover — NOT Amplitude Sidechain):**
    - **Tier 1 (Voiceover):** `0 dB`.
    - **Tier 2 (Clip Audio):** Ducks `-14 dB` (250 ms linear ramps) whenever Tier 1 Voiceover is active.
    - **Tier 3 (Lyria Music):** Ducks `-16 dB` during Tier 1 Voiceover and `-14 dB` during `speech_or_laughter_timeline_sec` intervals in Tier 2 (ignoring wind, waves, and traffic).
  - **Guaranteed-Linear Final Mastering (Static Gain + Limiter):** Measure integrated loudness of the mixed master with FFmpeg `ebur128`, apply one fixed `volume` shift to hit `-14.0 LUFS`, and finish with a gentle true-peak limiter (`alimiter=limit=-1.5dB:attack=5:release=50`). Never use dynamic single-pass `loudnorm` (which pumps gain back up and undoes ducking).

### Stage 5: Remotion v4 Assembly & Exports (`remotion-studio/`)

- Consumes `timeline_manifest.{cut_name}.json` as `inputProps`.
- Renders all `<OffthreadVideo>` clips with `muted={true}` and attaches the cut's single pre-mixed `master_audio_path` at frame 0.
- Renders chapter title cards, lower-thirds, Ken Burns pans on photos, `native_motion` (plays `motion_clip_path` once for `motion_duration_frames`, then seamlessly holds on `asset_path` JPEG for the rest of the slot), cross-dissolves matching exact manifest frame overlaps, and portrait framing via `vertical_ambient_blur` (no diptychs in v1).
- Outputs per cut: `YYYY_{cut_name}.mp4` (1080p/4K H.264), `YYYY_{cut_name}_chapters.txt`, and thumbnail JPG. Upload `YYYY_youtube_safe.mp4` manually as **Unlisted** (if ever automated via YouTube Data API, explicitly pass `status.privacyStatus = "unlisted"`, as omitting it defaults to Public).

## 5. Canonical Data Contracts

### Schema 1: `storyboard.json` (Editable Source of Truth)

~~~json
{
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
      "chapter_ids": ["ch_01", "ch_02"],
      "audio_path": "generated/2016/music/score_01.wav",
      "base_gain_db": -8.0,
      "crossfade_sec": 2.0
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
      "approved": true,
      "voiceovers": [
        {
          "vo_id": "vo_ch01_01",
          "audio_path": "context/2016_ch01_memo.m4a",
          "anchor_slot_id": "ch01_001",
          "offset_sec": 0.5,
          "duration_sec": 14.2,
          "transcript": "That spring in Saigon was our last stretch before..."
        }
      ],
      "clips": [
        {
          "slot_id": "ch01_001",
          "asset_id": "sha256_9f8a...",
          "media_type": "photo",
          "treatment": "ken_burns",
          "people": ["Alex", "Sam"],
          "start_sec": null,
          "end_sec": null,
          "duration_sec": 4.0,
          "transition_out": { "type": "cross_dissolve", "duration_sec": 0.5 },
          "lower_third": "Ho Chi Minh City • April 2016",
          "cloud_blocked": true,
          "safety_override_by_human": false,
          "youtube_review": false,
          "youtube_approved": false,
          "export_scope": "local_only",
          "ducking_intervals_sec": [],
          "isolate_vocals_demucs": false,
          "approved": true,
          "youtube_safe_substitute": {
            "asset_id": "sha256_5e2d...",
            "media_type": "photo",
            "treatment": "ken_burns",
            "people": ["Alex", "Sam"],
            "start_sec": null,
            "end_sec": null,
            "duration_sec": 3.5,
            "cloud_blocked": false,
            "youtube_review": false,
            "youtube_approved": true,
            "export_scope": "both",
            "ducking_intervals_sec": [],
            "isolate_vocals_demucs": false
          },
          "alternates": [
            {
              "asset_id": "sha256_3c1b...",
              "media_type": "video",
              "treatment": "trim",
              "people": ["Alex", "Sam"],
              "start_sec": 4.2,
              "end_sec": 9.8,
              "duration_sec": 5.6,
              "cloud_blocked": false,
              "youtube_review": false,
              "youtube_approved": true,
              "export_scope": "both",
              "ducking_intervals_sec": [[0.8, 3.9]],
              "isolate_vocals_demucs": false
            }
          ]
        }
      ]
    }
  ]
}
~~~

**Mandatory Pydantic Invariants (`src/schemas.py`):**
1. `cuts` must be non-empty, contain only `"local_master"` and/or `"youtube_safe"`, and have no duplicates. `status` must be one of `StoryboardStatus` (`"draft"`, `"pending_review"`, `"approved"`, `"locked"`).
2. `cloud_blocked == True` with `safety_override_by_human == True` is contradictory and **must** be rejected (human approval clears `cloud_blocked` to `False`). If `cloud_blocked == True`, `export_scope` **must** equal `"local_only"`.
3. If `youtube_review == True` and `youtube_approved == False`, `export_scope` **must** equal `"local_only"`.
4. If `export_scope == "local_only"` and `"youtube_safe"` is in `cuts`, `youtube_safe_substitute` **must** be non-null; whenever `youtube_safe_substitute` is present, its `asset_id` must differ from the primary clip's `asset_id`, it must have `cloud_blocked == False`, `export_scope == "both"`, and satisfy (`youtube_review == False` or `youtube_approved == True`). Across all primary clips, substitutes, and alternates in the storyboard, every occurrence of the same `asset_id` must agree on `(cloud_blocked, safety_override_by_human, youtube_review, youtube_approved)`.
5. For any clip, alternate, or substitute with `media_type == "video"`, `treatment` must be `"trim"`, `start_sec` and `end_sec` must be non-null with `0.0 <= start_sec < end_sec`, and `abs((end_sec - start_sec) - duration_sec) <= 0.05`.
6. For `media_type == "photo"`, `treatment` must be `"ken_burns"`; for `media_type == "motion_photo"`, `treatment` must be `"native_motion"` or `"ken_burns"`.
7. Every `ducking_intervals_sec` pair `[s, e]` must satisfy `0.0 <= s < e <= duration_sec`.
8. Every `slot_id`, `chapter_id`, `vo_id`, and `track_id` must be unique across the storyboard; every `voiceovers[].anchor_slot_id` must exist in its chapter's `clips`; every `soundtrack[].chapter_ids` entry must exist in `chapters`.
9. `transition_out.type` must be one of `TransitionType` (`"cross_dissolve"`, `"fade_to_black"`, `"cut"`): `"cross_dissolve"` and `"fade_to_black"` require `duration_sec > 0.0` and strictly less than the clip's `duration_sec` (and its `youtube_safe_substitute.duration_sec` if present), while `"cut"` requires `duration_sec == 0.0`. Only `"cross_dissolve"` overlaps adjacent items (`overlap = duration_sec`; `"fade_to_black"` and `"cut"` have `overlap = 0.0` and do not count toward 3-way clip overlap). For `"cross_dissolve"`, `duration_sec` must also be strictly less than the adjacent clip's (or next chapter's title card's) duration, incoming + outgoing cross-dissolve overlaps on any clip (or substitute) must not exceed its `duration_sec`, and the final clip of the final chapter cannot have `transition_out.type == "cross_dissolve"`.

### Schema 2: `timeline_manifest.{cut_name}.json` (Compiled Frame-Accurate Truth)

~~~json
{
  "schema_version": "2.3",
  "year": 2016,
  "cut_name": "local_master",
  "fps": 30,
  "resolution": { "width": 1920, "height": 1080 },
  "total_frames": 384,
  "total_duration_sec": 12.8,
  "master_audio_path": "generated/2016/audio/2016_local_master.wav",
  "youtube_chapters": [
    {
      "chapter_id": "ch_01",
      "title": "Spring in Saigon",
      "start_frame": 0,
      "timestamp_str": "00:00"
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
      "transition_in": null,
      "transition_out": { "type": "cross_dissolve", "frames": 15 }
    },
    {
      "item_id": "ch01_001",
      "kind": "clip",
      "chapter_id": "ch_01",
      "asset_id": "sha256_9f8a...",
      "asset_path": "generated/2016/stills/sha256_9f8a.jpg",
      "motion_clip_path": "generated/2016/normalized/sha256_9f8a_motion_30fps_sdr.mp4",
      "motion_duration_frames": 66,
      "media_type": "motion_photo",
      "treatment": "native_motion",
      "layout": "fullscreen",
      "timeline_start_frame": 75,
      "timeline_end_frame": 195,
      "duration_frames": 120,
      "source_in_sec": null,
      "source_out_sec": null,
      "transition_in": { "type": "cross_dissolve", "frames": 15 },
      "transition_out": { "type": "cross_dissolve", "frames": 15 },
      "lower_third": "Ho Chi Minh City • April 2016",
      "muted_in_remotion": true
    },
    {
      "item_id": "ch01_002",
      "kind": "clip",
      "chapter_id": "ch_01",
      "asset_id": "sha256_4b2c...",
      "asset_path": "generated/2016/normalized/sha256_4b2c_30fps_sdr.mp4",
      "motion_clip_path": null,
      "motion_duration_frames": null,
      "media_type": "video",
      "treatment": "trim",
      "layout": "vertical_ambient_blur",
      "timeline_start_frame": 180,
      "timeline_end_frame": 384,
      "duration_frames": 204,
      "source_in_sec": 12.4,
      "source_out_sec": 19.2,
      "transition_in": { "type": "cross_dissolve", "frames": 15 },
      "transition_out": null,
      "lower_third": null,
      "muted_in_remotion": true
    }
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
      "ramp_sec": 0.25
    },
    "voiceover_events": [
      {
        "vo_id": "vo_ch01_01",
        "audio_path": "context/2016_ch01_memo.m4a",
        "pre_norm_lufs": -16.0,
        "timeline_start_frame": 90,
        "timeline_end_frame": 360,
        "timeline_start_sec": 3.0,
        "timeline_end_sec": 12.0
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
        "isolate_vocals_demucs": false,
        "speech_or_laughter_timeline_sec": [[7.2, 10.8]]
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
        "fade_out_sec": 1.5
      }
    ]
  }
}
~~~

**Mandatory Manifest & Compiler Invariants (`src/schemas.py` & `src/timeline_compiler.py`):**
1. For every `visual_tracks` item, `duration_frames == timeline_end_frame - timeline_start_frame` and `duration_frames > 0`. For `media_type == "video"` items, `abs((source_out_sec - source_in_sec) * fps - duration_frames) <= 1.0`.
2. Transitions use `TransitionType` (`"cross_dissolve"`, `"fade_to_black"`, `"cut"`): `"cross_dissolve"` and `"fade_to_black"` require `frames > 0` and strictly less than the item's `duration_frames`, while `"cut"` requires `frames == 0`. Only `"cross_dissolve"` overlaps adjacent tracks (`overlap = prev.transition_out.frames`); `"fade_to_black"` and `"cut"` have `overlap = 0` (`curr.timeline_start_frame == prev.timeline_end_frame`) and do not count toward 3-way clip overlap. For every adjacent pair `(prev, curr)` in `visual_tracks`, `curr.timeline_start_frame == prev.timeline_end_frame - overlap`; if `overlap > 0`, `curr.transition_in` must be a matching `"cross_dissolve"` with `curr.transition_in.frames == overlap`; if `overlap == 0`, `curr.transition_in` cannot be `"cross_dissolve"`. Incoming + outgoing `"cross_dissolve"` overlap frames on any track item must not exceed `duration_frames`. Neither `visual_tracks[0].transition_in` nor `visual_tracks[-1].transition_out` may be `"cross_dissolve"`.
3. `visual_tracks[0].timeline_start_frame == 0`, `total_frames == visual_tracks[-1].timeline_end_frame`, and `abs(total_duration_sec - (total_frames / fps)) <= 0.001`. Chapters in `visual_tracks` must be contiguous (no interleaved `chapter_id`s); every `youtube_chapters` marker must reference an existing `chapter_id`, match that chapter's first `timeline_start_frame` exactly, start at frame `0` (`"00:00"`) for the first marker, have strictly ascending `start_frame < total_frames`, and format `timestamp_str` (`MM:SS` or `HH:MM:SS`) using the exact integer floor `start_frame // fps`.
4. Every `clip_audio_events`, `voiceover_events`, and `music_events` entry must satisfy `timeline_end_frame <= total_frames`, `abs(timeline_start_sec - (timeline_start_frame / fps)) <= 0.001`, and `abs(timeline_end_sec - (timeline_end_frame / fps)) <= 0.001`, and each `clip_audio_events` entry must match its `visual_tracks` item's `timeline_start_frame` and `timeline_end_frame` exactly.
5. Every `kind == "clip"` item in `visual_tracks` has `muted_in_remotion == True` and `layout in ("fullscreen", "vertical_ambient_blur")`.
6. When `treatment == "native_motion"`, `motion_clip_path` is non-null and `0 < motion_duration_frames <= duration_frames`.
7. `cut_name == "youtube_safe"` contains zero assets that are `cloud_blocked == 1`, `pending`, missing, or (`youtube_review == 1` and `youtube_approved == 0`) in `archive.db`.

## 6. Pass/Fail Acceptance Tests (Milestones 1–3)

Every milestone must pass **all** tests below before moving to the next weekend. Build one module per branch and run the Claude reviewer (`REVIEW_PROMPT.md`) on every branch before merging to `main`.

### Weekend 1 — Vertical Slice (1 Month -> 60s Video, Zero Cloud Calls)
*Branches (in order): `feat/schemas` -> `feat/db-ingest` -> `feat/timeline-compiler` -> `feat/media-audio` -> `feat/remotion-v1`. Uses a hand-edited 15-clip `storyboard.json` with `cuts: ["local_master"]` (plus dual-cut unit tests against mocked `archive.db`).*

- **W1-T1 — Schema & Privacy Invariants (`pytest`):** Validating a storyboard where `cloud_blocked=True` with `safety_override_by_human=True` or `export_scope="both"`, or `youtube_review=True` + `youtube_approved=False` and `export_scope="both"`, or `export_scope="local_only"` without a clean `youtube_safe_substitute` when `"youtube_safe"` is in `cuts`, or video duration mismatch, or invalid `ducking_intervals_sec`, or unmuted manifest clip raises `ValidationError`.
- **W1-T2 — Dual-Cut Frame Math & DB Source-of-Truth (`pytest`):** Compiling a 15-clip storyboard containing 1 `local_only` slot (4.0s) with a `youtube_safe_substitute` (6.5s) and 0.5s cross-dissolves emits two manifests whose `total_frames` differ by exactly `75` frames, whose downstream `youtube_chapters` shift by exactly `2.5s`, and where every `clip_audio_events` frame/second matches `visual_tracks` within 1 ms. Mutating `archive.db` to set `cloud_blocked=1` or `youtube_review=1, youtube_approved=0` on a slot marked clean in `storyboard.json` causes `youtube_safe` compile to abort with an error while `local_master` still compiles cleanly.
- **W1-T3 — Media Prep (`ffprobe` + `pytest`):** Running `media_prep.py` on: (a) a VFR 10-bit HDR clip outputs `avg_frame_rate == r_frame_rate == 30/1`, `pix_fmt == yuv420p`, `color_primaries == bt709`; (b) an SDR clip does NOT apply the HDR tonemap filter; (c) an HEIC photo outputs an oriented full-res JPEG; (d) a Motion Photo produces both a 30 fps CFR motion clip and full-res hold JPEG.
- **W1-T4 — 3-Tier Audio Ducking & Static Linear Mastering (`pytest` + `ffprobe`):** Mixing a synthetic test timeline (constant-tone music + loud wind clip with no VAD + quiet speech clip with VAD + voiceover) yields: (a) integrated loudness `-14.0 ± 0.5 LUFS` and true peak <= `-1.0 dBTP` via `static_gain_limiter`; (b) music RMS drops >= 12 dB during speech and voiceover, and changes < 1.5 dB during wind-only segments; (c) clip audio RMS drops >= 12 dB during voiceover.
- **W1-T5 — End-to-End 60s Render (Eyes & Ears Gate):** Rendering the hand-edited 15-clip storyboard in Remotion v4 exits 0 with zero dropped frames, lip-sync error < 1 frame across dissolves, clean `vertical_ambient_blur` framing, working `native_motion` play-then-hold, and all source clips muted inside Remotion.

### Weekend 2 — Safety Gate, 2016 Messy Data Stress Test & Stage 2 Flex Curation
*Branches: `feat/safety-gate` -> `feat/stage2-flex` -> `feat/music-lyria`.*

- **W2-T1 — Fail-Closed Cloud Safety Gate (`pytest` + mock client):** Seed fixtures with 5 bath/diaper/nudity items (2 marked `favorited=1` with `people` tags), 3 unscanned (`pending`) items, 3 borderline nudity items, and 5 ordinary beach swimwear items. Stage 2 upload guard asserts **0 blocked, 0 pending, 0 missing-row, and 0 unreviewed borderline assets** ever enter the API payload; ordinary beach swimwear items (`youtube_review=1, cloud_blocked=0`) ARE permitted to upload to Gemini; flipping `safety_override_by_human=1` on 2 borderline items makes only those 2 upload-eligible.
- **W2-T2 — 2016 Takeout Sidecar, Dedup & Timezone Torture Test (`pytest`):** On the real 2016 archive: (a) >= 98% of media match truncated `.supplemental-metadata.json` or `(1)` counter sidecars; (b) duplicate exports across year + album folders deduplicate into one `assets` row with multiple `asset_paths` rows and merged `favorited`/`people_json`; (c) photo EXIF `DateTimeOriginal` stays unshifted while video QuickTime `creationdate` / Takeout `photoTakenTime` / MP4 `CreateDate` converts once so co-shot photos and videos sort within 60 seconds; (d) GPS-less Slovenia trip photos borrow timezone from nearest GPS asset (±12h) or trip timezone; (e) > 24h timestamp discrepancies set `time_conflict = 1`; (f) 0 WhatsApp/Zalo photos are auto-deleted for missing EXIF.
- **W2-T3 — Flex SDK Compliance, Cleanup & `input_set_hash` Cache (`pytest`):** Mock client verifies every request sets `api_version="v1beta"`, `store=False`, `service_tier="flex"`, `timeout=900000`, `resolution="low"`, <= 10 videos per request, and omits `temperature`/`top_p`/`top_k`. Injecting an exception mid-request verifies Files API uploads are still deleted in `finally`. Re-running unchanged chunks makes **0 API calls**; reordering or swapping one photo in a 40-item chunk changes `input_set_hash` and invalidates only that chunk; simulated `429`/`503`/`httpx2` errors succeed via backoff.
- **W2-T4 — Blind 50-Photo Recall Benchmark (Pilot Year):** Hand-pick 50 must-have photos into `gold_50.txt` before Stage 2 runs. Run Pass 2A + Pass 2B (consolidating into 6–9 chapters, 90–120 slots). **Pass:** >= 75% (38/50) survive into Pass 2A finalists, and >= 50% (25/50) appear in Pass 2B's storyboard or alternates. Log total Helium thinking + output tokens.
- **W2-T5 — Lyria 4 & Laughter Ducking:** `music_gen.py` returns a valid 48 kHz stereo WAV via `v1beta` at `$0.10/track`. >= 80% of known laughter clips in the pilot year have non-empty `ducking_intervals_sec` merged from Silero VAD + Pass 2A laughter intervals.

### Weekend 3 — Director's Gate UI & Dual-Cut Production Readiness
*Branches: `feat/director-ui` -> `feat/e2e-dual-cut`.*

- **W3-T1 — Swap, Rescue Trim Sliders & YouTube Review (Browser E2E):** In `localhost:8080`, swapping a primary video with an alternate preserves the alternate's pre-computed `start_sec`/`end_sec`. Rescuing a video from Browse Rejected shows working `start_sec`/`end_sec` sliders and blocks save until valid bounds are set. Approving a `youtube_review=1` beach clip updates `archive.db` (`youtube_approved=1`).
- **W3-T2 — Dual-Cut Leakage Audit (Automated):** Rescue 1 `cloud_blocked` photo and leave 1 `youtube_review=1` beach clip unapproved, attach valid `youtube_safe_substitute` entries, click Lock & Render, and verify: (a) `YYYY_local_master.mp4` includes both; (b) `YYYY_youtube_safe.mp4` contains **zero frames** of either, uses its own matched master WAV with zero drift, and emits its own accurate `YYYY_youtube_safe_chapters.txt`.
- **W3-T3 — Full-Year Budget & Repeatability Gate:** Full pilot-year run logs total API spend < $2.50 in `ai_cache.cost_usd`, keeps Prepay Auto-Reload OFF, and runs end-to-end on a second year folder via a single CLI command with zero code edits.