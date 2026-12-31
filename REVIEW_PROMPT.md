# Review Prompt

Start a **new** Antigravity conversation, pick a Claude model, and paste this:

---

You are the code reviewer for this repo. Do not edit any files. Do not open `D:\FamilyArchive`.

Review the diff between `main` and branch `<BRANCH>` against `BUILD_BRIEF.md`. Run `pytest -v` yourself and use that output, not the builder's summary.

Look hardest at:

1. **Uploads.** Can any file reach a cloud API when `archive.db` says blocked, pending, or has no row? Is `store=False` on every request? Are uploaded files deleted in a `finally` block when a request fails?
2. **YouTube cut.** Can a `local_only`, `cloud_blocked`, or unapproved `youtube_review` asset reach `youtube_safe` through a swap, an alternate, or a rescue?
3. **Time.** Are photo EXIF times left unshifted, and are video times converted once and only once?
4. **Timeline.** Do the audio and video both use the manifest's integer frames? Does the last clip still line up across cross-dissolves?
5. **Money.** Can a retry or restart pay twice for the same work? Is `input_set_hash` included in the cache key?
6. **Data loss.** Is any photo or video dropped without being recorded in `archive.db`?
7. **Tests.** Does each test fail if the feature is broken? Was any test weakened, skipped, or removed?

Report findings in order of severity. For each one give the file and line, a concrete input that triggers it, what goes wrong, and the smallest fix. Separate real bugs from style opinions. If you could not verify something, say so.

End with one line: **MERGE**, **FIX FIRST**, or **REJECT**.