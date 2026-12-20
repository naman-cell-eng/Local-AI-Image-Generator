# Darkroom Studio development status

[Latest GitHub commit on main](https://github.com/naman-cell-eng/Local-AI-Image-Generator/commits/main/) · Installed revision via `git log -1 --oneline`

## Delivered

- Direct Windows Python launch instructions, startup messages, environment-only check, port conflict guidance, Ctrl+Enter submission, elapsed render time, batch progress and cancellation feedback. Updated screenshots use the built-in artwork.

- Python startup now checks Torch, CUDA and supporting imports before serving the UI. It tries existing project environments if the selected interpreter fails. Verified the missing-Torch failure locally and passed four runtime tests with simulated interpreter selection. Windows CUDA confirmation remains pending.

- Privacy Mode defaults to a clean canvas and covered gallery entries. README includes direct Python commands for both Windows environment folder names.
- Verified with Chromium and a temporary output folder. No gallery or PNG requests on private startup, no thumbnail loads before selection, draft suppression and opt-in history verified.

- Offline studio launcher and loopback server alongside classic Streamlit. No changes to package pins. Based on main at 6640dfe.
- Responsive light and dark workspace, reduced motion, animated controls, progress, previews and completion notices.
- Prompt Studio, five creative presets, custom checkpoints, variation and comparison workflows, refinement, region editing, polish and face guidance.
- Gallery search, SQLite favorites, browser preferences, PNG reuse and download, cancellation, GPU telemetry and model unload.

## Verification

Linux, Python 3.12, isolated CPU Torch 2.8 and the project's pinned Diffusers and Streamlit packages. All 24 tests passed with DARKROOM_TEST_DIFFUSERS=1, including tiny real CPU pipelines for text, refinement and region editing, synthetic checkpoint headers, mocked loader/offload tests, classic UI, server routes, locking and cancellation. Verified HTTP startup and Ctrl+C shutdown.

Chromium smoke test using a simulated generation pipeline with real PNG writing and HTTP requests passed. Covered keyboard submission, elapsed time, both themes, panel transition, Prompt Studio, draft model switching, cancellation and retry, favorites, fullscreen, download, gallery filters, reuse, polish, region controls, reset, persistence and reduced motion. Checked widths of 1440, 1366, 820, 390 and 320 pixels.

## Pending hardware checks and known limits

- Windows 11 and Python 3.11.9 with the actual RTX 3050, cached SD 1.5 and Realistic Vision V6, optional model files and face adapter still need hardware verification. Check CUDA memory peaks, loading, GPU telemetry and timing there. No production weights were used in the test workspace.
- Offline mode requires complete cached configs. Cancellation is cooperative. A model load or final decode may finish before it takes effect. Gallery metadata is scanned on refresh and may be slow with very large folders.
- Reuse restores sampling and prompt settings. Source and face images must be provided again. Run one application server at a time on a 4 GB card.

## Run checks

From a configured environment at the repository root in PowerShell:

```powershell
$env:DARKROOM_TEST_DIFFUSERS = '1'
.\venv\Scripts\python.exe -m unittest discover -s tests -v
Remove-Item Env:DARKROOM_TEST_DIFFUSERS
```
