# Workspace Rules (Antigravity)

- Read `BUILD_BRIEF.md` before planning any task. It is the canonical architecture and schema spec.
- `D:\FamilyArchive\raw_takeout` is read-only: never modify, rename, move, or delete originals. Never open or screenshot a real image unless `archive.db` says `cloud_blocked = 0` or the owner hand-picked it.
- Work on ONE module per session, on its own git branch. Keep each change small enough for a clean diff review.
- Never change `storyboard.json` or `timeline_manifest.json` fields without updating `src/schemas.py` and `BUILD_BRIEF.md`.
- Never upload media unless `archive.db` says `cloud_blocked = 0` for that exact file. Unscanned (`pending`) or missing rows mean blocked.
- Every Gemini request in Stage 2: `api_version="v1beta"`, `store=False`, `service_tier="flex"`, `timeout=900000`, at most 10 videos, and no `temperature`, `top_p`, or `top_k`. Retry transient errors using `httpx2` and `google.genai.errors.APIError` (SDK 3.12 uses `httpx2`, not `httpx`).
- Never make a paid API call from a test. Mock the client.
- Never weaken, skip, or delete a test to make it pass. If a test looks wrong, stop and say so.
- Never commit `config/profile.yaml`, API keys, media files, or databases.
- Run `pytest -v` after every edit and paste the real output when you summarize the branch for review.