# VisiMove Claude Guide

Read this file first. Then read `docs/CLAUDE_HANDOFF.md`. Open other files only when the handoff points to them.

## Repository Scope

This repository is the Windows desktop/backend eye-control application. The separately developed website frontend is not stored here.

## Current Verified Baseline

- Full automated suite: `251 passed` on 2026-10-18.
- Primary real gaze backend: landmark (pursuit calibration).
- Primary cursor mode: absolute.
- Primary smoothing filter: bounded One Euro.
- Active MobileGaze profile (2026-10-14 09:19): `good`, 9/9 points, grid. Backup in `data/calibration/backup/`.
- Product scope and priorities: `docs/VISIMOVE_PRODUCT_AND_DELIVERY_SPEC.md`.
- Held-out live accuracy is measured with `scripts/validate_live_tracking.py` (cursor always disabled).
- Status: usable product with control window and installer; see `docs/CLAUDE_HANDOFF.md` section 20.

## Mandatory Working Rules

1. Preserve cursor safety defaults. Never silently enable the cursor, disable PyAutoGUI fail-safe, or bypass low-quality/live-domain checks.
2. Keep model paths, thresholds, gains, timing, and quality limits config-driven.
3. Keep external repositories under `external/`; access them only through adapters in `src/visimove/`.
4. Do not commit model weights, calibration profiles, datasets, logs, virtual environments, or external repositories.
5. Do not treat dummy gaze or dummy blink as real functionality.
6. Add focused tests for behavioral changes, then run the complete test suite.
7. Update `docs/CLAUDE_HANDOFF.md`, `docs/PROJECT_CONTEXT.md`, and `docs/PROJECT_STATE.json` after substantial work.
8. Do not rewrite or revert unrelated dirty files. This handoff is being created over a large intentional working tree.

## Fast Read Order

For calibration work:

1. `docs/CLAUDE_HANDOFF.md`
2. `scripts/run_calibration.py`
3. `src/visimove/calibration/calibration_ui.py`
4. `src/visimove/calibration/calibration_quality.py`
5. `src/visimove/calibration/mapping_diagnostics.py`
6. `src/visimove/calibration/mapping_model.py`
7. Relevant tests in `src/visimove/tests/`

For runtime cursor work:

1. `scripts/run_tracking.py`
2. `src/visimove/pipeline/realtime_pipeline.py`
3. `src/visimove/calibration/mapper.py`
4. `src/visimove/smoothing/one_euro_filter.py`
5. `src/visimove/cursor/cursor_safety.py`
6. Cursor controller selected under `src/visimove/cursor/`

## Immediate Next Task

Follow `docs/CLAUDE_HANDOFF.md` section 20 (remaining: clean-machine test, release, website link). The gaze backend is
`landmark` with pursuit calibration; do not reopen gaze-model research. Use
`run_tracking.py --duration-seconds N` for timed runs, never an external kill.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q src scripts
git diff --check
```

