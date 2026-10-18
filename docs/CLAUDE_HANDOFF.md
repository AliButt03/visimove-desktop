# VisiMove Development Handoff

Updated: 2026-10-02

## 1. Purpose

VisiMove is a Windows accessibility desktop application that uses a webcam to estimate gaze, calibrate gaze to screen coordinates, stabilize the result, and optionally move and click the Windows cursor.

This repository contains the Python desktop/backend application. The completed website frontend discussed in project documentation exists separately and is not part of this Git repository.

## 2. Current Reality

### Working and integrated

- OpenCV webcam capture.
- MediaPipe FaceLandmarker support when its task model is present.
- OpenCV Haar fallback detection.
- Face and eye/landmark detection paths.
- MobileGaze ONNX inference using a detected face crop.
- MobileGaze yaw/pitch conversion to normalized raw gaze.
- Five-sample temporal median preprocessing inside the MobileGaze adapter.
- Backend-aware calibration profile generation.
- Grid, IDW, affine, linear, ridge, and polynomial mapping implementations.
- Calibration mapping diagnostics and quality warnings.
- Raw calibration-domain monitoring during live tracking.
- Edge-reach mapping from the inset calibration rectangle to the screen.
- Axis gain and offset adjustment.
- EMA, deadzone, fixation, adaptive, Kalman, and bounded One Euro filters.
- PyAutoGUI, Win32, and dry-run cursor controllers.
- Cursor pause/resume, confidence checks, speed limiting, and live-domain safety.
- Absolute cursor mode and an experimental velocity mode.
- Dwell selection logic in code.
- Startup summaries, debug output, and performance timings.

### Partial or not release-ready

- Accurate absolute gaze placement: blocked by inconsistent calibration signals.
- Live cursor use: controller works, but current calibration safety correctly disables it.
- Dwell click: implemented and unit-tested, not sufficiently validated with reliable live gaze.
- Blink click: state machine/adapters exist, but no real blink backend is validated; runtime normally uses dummy blink.
- EyeTrax: integrated but current setup showed Y-axis saturation.
- GazeFollower: integrated but current setup showed weak directional separation.
- MobileGaze: best available backend, but not yet accurate enough for pinpoint absolute control.
- Windows executable packaging: not implemented.

## 3. Verified Baseline

The full suite passed on 2026-10-02:

```text
172 passed in 17.04s
```

The working tree contains a large set of intentional implementation changes beyond commit `e0e0a88`. Do not discard or reset them.

## 4. Runtime Data Flow

```text
OpenCV camera
  -> detector
     MediaPipe FaceLandmarker when available
     OpenCV Haar fallback
  -> gaze adapter
     MobileGaze face crop
     ONNX yaw and pitch inference
     normalized raw gaze
     five-sample temporal median
  -> CalibrationMapper
     profile compatibility check
     calibrated raw-domain clamp
     selected mapping model
     screen clamp
  -> edge reach
  -> axis gain and offset
  -> smoothing
     bounded One Euro by default
  -> cursor safety
     pause state
     confidence
     target visibility
     live-domain quality
     speed limiting
  -> cursor controller
     PyAutoGUI by default
  -> optional dwell click
```

The principal construction and loop code is in:

- `scripts/run_tracking.py`
- `src/visimove/pipeline/realtime_pipeline.py`

## 5. Calibration Data Flow

```text
scripts/run_calibration.py
  -> backend setup and compatibility metadata
  -> MobileGazeCalibrationGazeProvider
  -> CalibrationUi full-screen targets
  -> raw samples grouped by target
  -> point-mean training data
  -> auto mapper selection
  -> temporary profile
  -> mapping diagnostics
  -> calibration quality report
  -> JSON profile
```

Important files:

- `scripts/run_calibration.py`: CLI, backend setup, profile metadata.
- `src/visimove/calibration/mobilegaze_provider.py`: webcam, detection, MobileGaze provider.
- `src/visimove/calibration/calibration_ui.py`: target timing, sample collection, fit, save.
- `src/visimove/calibration/calibration_quality.py`: profile-level quality classification.
- `src/visimove/calibration/mapping_model.py`: mapping implementations.
- `src/visimove/calibration/mapping_diagnostics.py`: point/sample errors and warnings.
- `src/visimove/calibration/calibration_store.py`: JSON schema and persistence.

## 6. Current Blocking Defect

The latest 9-point MobileGaze profile is not usable:

- Mapping model: grid.
- Mean absolute error: about `170.9px X`, `112.2px Y`.
- Raw-sample mean absolute error: about `287.7px X`, `209.3px Y`.
- Worst calibration point X error: `457px`.
- Worst calibration point Y error: `676px`.
- Quality: `needs_review`.

The top-left raw mean was approximately `0.402, 0.572`, while middle-left was approximately `0.375, 0.547`. Their vertical ordering is contradictory. Similar target overlap occurs elsewhere.

Because the profile is `needs_review`, startup forces:

```text
cursor_enabled=no
cursor_skip=cursor disabled
```

This is correct behavior. It is not a cursor-controller failure.

## 7. Root Cause Boundary

The dominant error exists before smoothing:

```text
unstable/overlapping target raw gaze
  -> incorrect mapped target
  -> smooth but inaccurate cursor
```

Smoothing can reduce visible shake but cannot infer which target the user intended when multiple targets generated overlapping raw gaze values.

Likely contributors to investigate:

- Head movement between calibration targets.
- Face crop position/scale changes.
- Natural MobileGaze model noise for this camera/user.
- Samples accepted solely because count/confidence pass.
- No target-local robust outlier rejection before point aggregation.
- No cross-target row/column consistency gate before profile activation.

## 8. Already Tried and Rejected

Do not repeat these without new evidence:

- Large horizontal or vertical offsets.
- High axis gain.
- Aggressive edge boost.
- Repeated smoothing parameter changes.
- Velocity mode as a replacement for accurate absolute mapping.
- Switching blindly between affine, polynomial, IDW, and grid.
- More calibration points without stronger sample acceptance.
- Enabling low-quality calibration for normal operation.

Prior held-out comparison found grid to be the best existing mapping option. The limitation was target signal overlap, not lack of mapper complexity.

## 9. Next Implementation Slice

Implement this in small tested stages:

### Stage A: target-local robust samples

- Group samples by target.
- Compute robust center using median.
- Reject large X/Y excursions with a configurable MAD or percentile rule.
- Record original, retained, and rejected counts.
- Mark a point weak when too few stable samples remain.

### Stage B: face/head stability

- Make the calibration provider expose normalized face-box center and size in gaze metadata.
- Establish a neutral face-pose baseline.
- Reject samples or restart the current target when translation/scale exceeds configurable limits.
- Avoid hard-coded command-line tuning.

### Stage C: cross-target consistency

- Check that horizontal target columns have useful raw-X separation.
- Check that vertical target rows have useful raw-Y separation.
- Detect inversions, overlaps, and collapsed rows/columns.
- Classify severe violations as poor, not merely good sample count.

### Stage D: profile activation

- Fit and diagnose a candidate profile.
- If quality is poor or `needs_review`, save it to a rejected/diagnostic path.
- Do not overwrite a previously acceptable active profile.
- Show the reason clearly in CLI and calibration UI.

### Stage E: validation

- Add synthetic regression tests for outliers, head-pose drift, row/column overlap, and profile preservation.
- Run the full suite.
- Perform a new 9-point live calibration.
- Diagnose before enabling cursor.

## 10. Safety Invariants

These must remain true:

- Cursor disabled by default.
- Dummy gaze cannot control the real cursor without explicit test override.
- Poor or `needs_review` calibration blocks cursor movement.
- Repeated live raw-domain violations block movement.
- Pause/resume key remains available.
- PyAutoGUI fail-safe remains enabled.
- Screen-edge margin avoids triggering the fail-safe corner.
- External backend failure falls back safely and never masquerades as valid real gaze.

The CLI exposes override flags for careful diagnosis. Do not make them default behavior.

## 11. Configuration Ownership

Runtime defaults:

- `config/default.yaml`

Calibration defaults:

- `config/calibration.yaml`

Keep new thresholds in these files and pass them through dataclass/config objects. Do not bury user-specific corrections in launch commands.

## 12. External Assets Not in Git

The following are intentionally ignored:

- `.venv/`
- `external/eyetrax/`
- `external/gazefollower/`
- `external/mobilegaze/`
- `external/ocec/`
- model files such as ONNX, MNN, PKL, TASK, PT, and PTH
- `data/calibration/*.json`
- datasets and logs

The new PC must obtain the MobileGaze repository and model separately. Expected runtime model:

```text
external/mobilegaze/weights/mobileone_s0_gaze.onnx
```

Calibration is user, camera, posture, monitor, and machine specific. Do not copy the current rejected profile as a release profile; recalibrate on the new PC.

## 13. New-PC Bootstrap

```powershell
git clone https://github.com/AliButt03/visimove-desktop.git
cd visimove-desktop
py -3.11 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
python scripts\setup_external_repos.py --clone --depth 1
```

Then place the MobileGaze ONNX model at the expected path and run:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\run_tracking.py --gaze-backend mobilegaze --show-debug
```

Do not enable the cursor until a new calibration passes.

## 14. Normal Development Commands

Calibration:

```powershell
.\.venv\Scripts\python.exe scripts\run_calibration.py --gaze-backend mobilegaze --mode 9 --verbose-quality
```

Diagnostics:

```powershell
.\.venv\Scripts\python.exe scripts\diagnose_calibration_mapping.py --profile data\calibration\user_profile_mobilegaze.json
```

Safe preview:

```powershell
.\.venv\Scripts\python.exe scripts\run_tracking.py --gaze-backend mobilegaze --show-debug
```

Cursor test only after quality passes:

```powershell
.\.venv\Scripts\python.exe scripts\run_tracking.py --gaze-backend mobilegaze --enable-cursor --show-debug --cursor-mode absolute
```

Verification:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q src scripts
git diff --check
```

## 15. Tests by Area

- Calibration quality: `test_calibration_quality.py`
- Mapper behavior: `test_mapper.py`, `test_mapping_model.py`
- Diagnostics: `test_mapping_diagnostics.py`, `test_diagnose_live_gaze.py`
- MobileGaze/adapters: `test_gaze_adapters.py`
- Startup and profile safety: `test_run_tracking_startup.py`
- Runtime live safety: `test_realtime_live_safety.py`
- Smoothing: `test_smoothing.py`
- Cursor backends: `test_pyautogui_controller.py`, `test_cursor_safety.py`
- Dwell: `test_dwell.py`
- Velocity experiment: `test_velocity_control.py`
- Detection: `test_detection.py`, `test_yolo_detector.py`

## 16. Suggested First Claude Prompt

```text
Read CLAUDE.md and docs/CLAUDE_HANDOFF.md first. Do not scan the whole repository.
Run the full tests to establish the baseline. Then implement Stage A only:
config-driven robust per-target calibration outlier rejection before mapping,
with retained/rejected metrics and focused regression tests. Preserve all cursor
safety gates and do not change smoothing, mapper selection, offsets, or edge reach.
Update the handoff and project memory after verification.
```

## 17. Update 2026-10-11: EAR Blink Click

- Added `EarBlinkModel` (`src/visimove/blink/ear_blink_model.py`), selectable with `blink.backend: ear` / `--blink-backend ear`; now the config default, with automatic fallback to dummy blink when MediaPipe landmarks are unavailable.
- Added cursor freeze during blinks in `realtime_pipeline.py` (`_update_blink_hold`) and `BlinkStateMachine.busy`.
- Blink timing defaults changed for deliberate blinks: min 350 ms, max 900 ms, long 1300 ms.
- Tests: `test_ear_blink_model.py` (11 tests). Live webcam validation of EAR thresholds is still pending.

## 18. Update 2026-10-14: Held-Out Live Validation

Scope and priorities now come from `docs/VISIMOVE_PRODUCT_AND_DELIVERY_SPEC.md`.

### New tooling

- `RealtimeVisiMovePipeline.process_frame()` returns a `FrameResult`; `run()` calls it (no behaviour change).
- `scripts/run_tracking.py` exposes `build_arg_parser()` for reuse.
- `scripts/validate_live_tracking.py`: full-screen, cursor-disabled run over 12 held-out targets
  (columns 6/35/65/94 %, rows 8/50/92 %). Reports per-target error, jitter, dwell feasibility
  (real `DwellSelector` replay), safety/blink-hold ratios and FPS. JSON to `data/logs/` (git-ignored).
  No frames are saved.
- Metrics: `src/visimove/calibration/live_validation.py`, tests in `test_live_validation.py`.

### Findings (2560x1440, reference webcam)

1. Cursor-disabled tracking: profile loads, `fallback=no`, `face_found=yes` on all sampled frames.
   Processing ~14 FPS end-to-end in `run_tracking`, ~17 FPS processing-only in validation.
2. Active morning profile validated 2.5 h later: 0/12 hits, mean error 740 px. Raw gaze kept its
   ordering but shifted (Y ~0.1 up, left side compressed). Cause: session/head-pose drift.
   The live-domain gate did not trigger (0 % outside) because shifted gaze stayed inside the domain.
3. Fresh calibration (`data/calibration/test_profile_mobilegaze.json`, quality `needs_review`,
   worst X error 442 px) validated immediately: 3/12 hits within 150 px, mean 354 px,
   mean jitter RMS 225 px. Left-side targets are the noisiest (up to 848 px RMS).
4. Raw X span is asymmetric in both sessions: left-to-centre ~0.05-0.09, centre-to-right ~0.12.
   The mapper multiplies left-side noise roughly twice as much as right-side noise.
5. Raw Y depends on X (the right column reads ~0.05 lower than the left). Separable grid cannot model this.
6. Offline held-out comparison on the same session (point means fit, edge reach applied):
   grid 370 px mean, affine 262 px, polynomial 347 px, idw 336 px, ridge 853 px.
   One session only; replicate before changing the default.
7. Dwell (1200 ms, 35 px) fired on 2/12 targets: 35 px is far below the measured jitter.

### Second session and decision

8. Session 2 (fresh calibration, auto picked IDW, rated `good`): live mean 300 px, 1/12 hits.
   Offline: grid 277, affine 262 (median 176), idw 259, polynomial 371 px.
9. Leave-one-out over the 9 points: idw 628-760 px in every profile, grid ~ affine.
   In-sample quality rated IDW `good` while it is unreliable between points.

Implemented (config `config/calibration.yaml`, `holdout_*` keys):

- `src/visimove/calibration/holdout.py`: four check points at 31 %/69 % after the nine targets.
- `CalibrationUi`: check samples never enter training data or the saved samples. With `auto`,
  grid and affine (never IDW) are fitted and the lowest check-point mean error wins.
- Quality = worse of the sanity checks (with in-sample fit-error checks disabled) and the
  check-point rating: good <= 200 px, acceptable <= 300 px, else poor. Fewer than 3 usable check
  points -> `needs_review`. Results are stored in `quality_metrics.holdout`.
- `run_tracking.effective_calibration_quality` skips the in-sample downgrade for profiles with
  `quality_metrics.holdout`. Older profiles keep the previous behaviour.
- Tests: `test_holdout.py`.

### Next steps (in order)

Session 3 (check points live): selected affine, check-point mean 283 px (grid 353 px), rated
`acceptable`. Validation: mean 311 px, median 214 px, 1/12 within 150 px. Excluding the two worst
far-left targets (top, middle), the other 10 averaged ~194 px. Check-point error is a fair predictor.
Far-left targets remain the weakest in all sessions (raw X compressed toward centre, jitter
630-710 px RMS). The live-domain gate blocked 75 % of top far-right frames as designed.

1. Add session-drift protection: store a face-position baseline in the profile and warn or
   require recalibration when live face position moves too far. Calibrate at session start.
2. Tune fixation stability and dwell radius against measured jitter, then enable the cursor.

### Session 4 (left-side lighting added) and mapper decision

- Lighting was uneven (window on the right, no light on the left). After adding a left light:
  check points 179 px (`good`), validation median 192 px, 4/12 within 150 px, reach 97 %/97 %.
  Far-left targets improved from 671/1112 px to 135-201 px. Document even face lighting as a
  setup requirement in the user guide and first-run camera check.
- New weak spot: 35 % column (462-894 px). Calibration itself showed the 31 % check point and
  the 50 % centre reading the same raw X, and bottom-centre equal to middle-centre in raw Y.
  Per-point raw ranges reach 0.22-0.27 on left targets.
- Offline over sessions 1-4 (12 validation targets): affine avg 289 px vs grid 355 px, affine
  better in 3 of 4. Median or 20 % trimmed point aggregation gains only ~10 px; not adopted.
- `holdout_candidates` set to `[affine]`. Check points still decide quality.
- Realistic accuracy floor with MobileGaze and this webcam: ~190-210 px median, ~250-300 px
  mean. The UI and dwell must be designed for that (large targets).

### Session-drift protection (implemented, live test pending)

- `src/visimove/calibration/head_drift.py`: face pose = face-box centre and width as fractions
  of the camera frame (resolution independent: calibration uses 1280 px, runtime 640 px).
- `MobileGazeCalibrationGazeProvider` records a pose with every gaze sample. `CalibrationUi`
  stores the median as `quality_metrics.face_baseline`.
- `HeadDriftMonitor`: rolling median over `head_drift_window_size` frames; `drifted` when the
  centre shift exceeds `head_drift_max_center_shift` (0.08) or the width changes by more than
  `head_drift_max_scale_change` (15 %). Recovery needs 80 % of each limit (hysteresis).
- Pipeline: when drifted, smoothing receives no target and `cursor_skip=head moved since
  calibration`, so movement, dwell and blink clicks are held. Console messages on change.
  Debug line shows `head_drift`, `head_shift`, `head_scale`.
- Profiles without a baseline (all made before this change) run without drift protection;
  the startup summary says so. Recalibrate to enable it.
- Thresholds are initial estimates; tune from live `head_shift`/`head_scale` values.
- Validation reports `head_drift_ratio`. Tests: `test_head_drift.py`.

### Calibration/runtime camera mismatch (fixed 2026-10-14)

- The first drift-protection live run blocked 100 % of frames. Cause: the MobileGaze
  calibration provider opened `cv2.VideoCapture` with no settings (driver default 640x480,
  4:3) while tracking requests 1280x720 (16:9) and resizes to 640 px. Calibration and tracking
  therefore saw differently framed images. This affected every earlier profile and validation.
- Fix: `run_calibration.build_runtime_camera()` builds the same `WebcamCamera` as tracking and
  loads `config/performance.yaml` for `resize_width`. The provider takes that camera.
- Profiles record `backend_metadata.camera_mode`; `calibration_mismatch_reasons` rejects
  MobileGaze profiles whose camera mode is missing or different, so recalibration is required.
- Accuracy numbers in sessions 1-4 above were measured with this mismatch; re-measure.

### Session 5 (even-light room, matching camera mode, drift protection active)

- Active profile `user_profile_mobilegaze.json`: affine, check points 144 px, `good`,
  face baseline centre (0.509, 0.765), width 0.220.
- First validation: bottom row blocked 52-93 % by the clipped-output gate. Affine extrapolated
  past the screen edge because `clamp_raw_input_to_mapping_domain` was false (harmless with grid,
  which clamps to its knots). Set to true in `config/default.yaml`.
- Re-validation: mean 239 px, median 273 px, max 372 px (no >1000 px outliers), 4/12 within
  150 px, safety blocks 0 %, head drift 0 %, 16.5 FPS. Jitter RMS ~45-165 px except the 6 %
  far-left column (~495 px).
- Remaining systematic error: bottom row lands ~310 px too high (raw Y compressed when looking
  down, likely eyelid occlusion). Y reach 75 %.

### Drift protection live evidence

- Movement test (cursor disabled): sliding left gave shift 0.29-0.34, leaning in gave scale
  1.6-1.8; both detected immediately, and the release message appeared on return.
- The user's natural seating position ~10 min after calibration was shift 0.085-0.13 and
  scale ~0.79 (sitting further back), so the cursor was held.
- Validation in that natural position with drift logged but not enforced
  (`head_drift_max_* = 10`): mean 640 px, median 707 px (vs 239/273 px at the calibration
  position), systematic ~500-800 px left/up bias. Live-domain gate flagged only 1 %.
- Conclusion: thresholds (0.08 shift, 15 % scale) are justified and unchanged. Users must
  calibrate in the posture they will actually use; the desktop UI should offer one-step
  recalibration when drift holds the cursor.
- Validation reports `head_shift_median` and `head_scale_median`.

### Next steps (current)

1. Calibrate in the natural posture, then tune fixation stability and dwell radius against
   measured jitter; then enable the real cursor (priority steps 2 and 4).
2. Investigate bottom-row compression (more bottom calibration weight or a lower bottom row).
3. Desktop UI: recalibrate prompt when drift holds the cursor.

### Session 6 (relaxed posture) and selection tuning

- Relaxed-posture calibration: face width 0.192 of frame (vs 0.22-0.30 in good sessions),
  check points 424 px -> `poor`; validation mean 484 px with a steady head. Advisory warning
  added below `min_face_width` (0.20). Users should sit about 50-60 cm from the camera.
- That poor profile overwrote the active one (spec section 7.4 violation). Fixed:
  `protect_active_profile` saves poor/needs_review candidates to
  `<profile>.rejected.json` and keeps the active profile. The session 6 file was renamed to
  `user_profile_mobilegaze.rejected.json`, so there is currently no active MobileGaze profile.
- Validation reports now include a per-frame trace (adjusted/smoothed coordinates, no images).
- Offline replay of that trace:
  - Lower One Euro `min_cutoff` cut jitter (212 -> 144 px), but a clean 150-800 px step took
    over 4 s below 0.1 (1.06 s at 0.35). Kept 0.35. A higher beta was worse.
  - Dwell: first-point anchor at 120 px fired 3/12; centroid anchor 9/12 (11/12 at 160 px).
    Implemented `DwellSelector(anchor="centroid")`. Config: `dwell_anchor: centroid`,
    `dwell_radius_px: 120`, still 1200 ms.
- Re-verify both on the next session's trace before enabling the real cursor.

### Session 7: first real cursor test (dwell off)

- Calibration at ~50-60 cm: affine, check points 198 px, `good`, face width 0.241.
  Validation: Y excellent (mean |dy| 52 px), X poor on the 35 %/65 % columns (400-850 px left).
  Raw X for the left/middle columns moved ~0.06-0.08 within a minute with no measurable head
  translation (shift 0.014). Suspected head yaw, which the face-box monitor cannot see.
  Centroid dwell fired 9/12 (2 on target), so accuracy now limits selection, not dwell.
- Real cursor test (70 s, `--enable-cursor`, dwell disabled): drift protection held the cursor
  the whole time. Scale 1.15-1.19 and shift 0.08-0.14: the user leaned in to reach the keyboard
  for `p`. The only feedback was a console line the user could not see.
- Fix: the preview now shows `Cursor: ACTIVE / PAUSED / HELD: <hint>` (lean back, move closer,
  move face into the yellow box) and draws the calibration face position as a yellow box.

### Next steps (current)

1. Repeat the cursor test, aligning the face with the yellow box after pressing `p`.
2. Head-yaw/pitch proxy from MediaPipe landmarks in the drift monitor (rotation drift), and a
   quick look-at-centre offset correction. Validate against the X wander above.
3. Hands-free or global pause/resume for the desktop UI (reaching the keyboard causes drift).

### Session 7 user feedback and response

- User: cursor "moved on its own", followed the eyes only loosely, was shaky/jumpy at times,
  and could not reach the taskbar. The yellow box / status line was clear.
- Decision (user delegated): (1) stabilise and design for large targets, then (2) test an
  iris/head-pose landmark signal offline against MobileGaze before adopting it.
- (1) `FixationHoldFilter` (`src/visimove/smoothing/fixation_hold.py`) wraps the configured
  filter: hold while output stays within 120 px of the anchor, release after 3 frames outside.
  Replay on two traces: moving frames during fixation 49-54 % -> ~10 %, +~0.2 s settle,
  dwell unchanged. Config `smoothing.fixation_hold_*`.
- Calibration dot inset is now configurable (`calibration.point_margin`, still 0.12). Bottom
  reach is not yet attributed to dot placement; decide from the next session.
- (2) Detector results keep unrounded landmarks (`landmarks["normalized"]`).
  `src/visimove/gaze/landmark_features.py` computes iris-in-eye position, eye openness and
  head yaw/pitch/roll proxies. The validation trace stores these plus raw MobileGaze per frame,
  so a leave-one-target-out comparison can run offline on one validation session.

### Session 8: signal comparison

- Calibration `acceptable` (226 px). Validation mean 521 px (X shifted right this time).
- Offline leave-one-target-out on the validation trace (fit and test within one session):
  MobileGaze 196 px, iris only 438 px, iris+head 215 px, MobileGaze+head 185 px,
  all features (ridge) 159 px. Within one moment MobileGaze is ~200 px accurate; the large
  live error comes from its raw output drifting between calibration and use (minutes),
  not from intrinsic imprecision. MediaPipe iris alone is too coarse at this resolution.
- Cursor stage timing is normally 0.1-1 ms (one 41 ms spike). End-to-end ~14.7-14.9 FPS;
  slower runs come from gaze inference slowing under CPU load.
- Calibration now saves `<profile>.samples.json` (per-sample raw gaze + landmark features,
  no images) to test whether head-pose-aware mapping survives the calibration->use gap.

### Session 9: MobileGaze ruled out for precise pointing; EyeTrax re-test prepared

- Calibration poor (337 px) -> rejected file, previous profile kept (protection works).
- Cross-time (fit on calibration samples, test on validation a minute later): MobileGaze 453 px;
  + head pose 800 px; iris+head 619 px; all features 398 px. Head pose does not explain drift.
- Uniform-offset correction (1-point recentre) across 6 calibration/validation pairs:
  368 -> 440 px (single anchor), ideal offset 352 px. Drift is not a uniform shift.
- Region hit rates over 13 live validations: 2x2 58 %, 3x3 49 % (about 69 % / 58 % excluding
  known bad-condition runs). Coarse region selection is not reliable either.
- Conclusion: controlled evidence that MobileGaze with this webcam cannot meet the "move the
  cursor to useful targets" requirement (spec clause permitting alternatives).
- Earlier EyeTrax/GazeFollower rejections predate the camera-mode fix: `eyetrax_provider.py`
  also opens `cv2.VideoCapture(camera_index)` at the driver default. They were not fair tests.
- Plan (user delegated): re-test EyeTrax properly; if insufficient, add head pointing.
- EyeTrax cloned to `external/eyetrax` (git-ignored). `landmark_features.eyetrax_features` ports
  its feature extraction (MIT). Calibration `.samples.json` and validation traces record it, so a
  cross-time comparison (fit on calibration, test on validation) runs offline.

### Session 10: EyeTrax-style signal wins; native `landmark` backend added

- Cross-time comparison (fit on calibration frames, test on validation a minute later, 9 usable
  targets): MobileGaze affine 432 px mean / 392 median, 2/9 within 250 px, frame noise 153 px.
  EyeTrax-style ridge (alpha 10): 163 / 147 px, 8/9, noise 100 px. Adding MobileGaze: no gain.
- New backend `gaze_backend: landmark` (`src/visimove/gaze/landmark_gaze.py`): ridge regression
  (numpy, standardized) on `eyetrax_features` from the detector's own MediaPipe landmarks. No
  ONNX inference and no external repo at runtime.
- Calibration (`--gaze-backend landmark`): the provider collects features; `_fit_landmark_model`
  fits on the 9 targets, replaces every sample's raw gaze with the normalized prediction (check
  points predicted by a model that never saw them), then the usual affine/holdout/quality/domain
  steps run. The model is saved as `<profile>.landmark_model.json` (default profile
  `data/calibration/user_profile_landmark.json`).
- Tracking: the model path is derived from the profile; a missing model -> dummy fallback and the
  cursor gate. Mismatch reasons check `landmark_preprocessing_version` and `camera_mode`.
- Config: `landmark.ridge_alpha: 10`, `landmark.temporal_median_window: 5`.
- Next: live calibrate + validate + cursor test with `--gaze-backend landmark`.

### Session 11: first live landmark run; face cut off by the frame

- Landmark calibration `acceptable` (check points 247 px). Speed: 54 FPS processing-only,
  28.5 FPS end-to-end tracking (gaze 0.9 ms vs ~40 ms for MobileGaze).
- Validation 100 % held by drift (shift 0.094 right after calibration); the cursor test was mostly
  held by the live-domain gate, with raw predictions like (-0.76, 1.22) and scale swings 0.64-1.07.
- Cause: face baseline centre y 0.785, width 0.258, so the face extends below the frame and the chin
  and jaw landmarks (part of the EyeTrax feature set) are out of view. MediaPipe guesses them,
  which corrupts the features and the face-box drift measurement.
- Added `face_touches_frame_edge`. Calibration downgrades to `needs_review` with a warning when
  >20 % of frames touch the frame border (`face_edge_ratio` metric). The tracking preview shows
  "Face partly outside camera view". Setup requirement: whole face, including the chin, centred.
- Timed cursor tests were stopped with an external `timeout`. On Windows one tracking process kept
  running with cursor control enabled and, once killed, left the camera driver locked (DSHOW open
  fails; MSMF cannot grab). Added `run_tracking.py --duration-seconds N` (pipeline exits its loop
  cleanly and releases the camera). Use it for every timed run instead of `timeout`.

### Session 12: research and snap-to-target

- Research (user allowed internet): the best published webcam gaze (WebGazer) is ~100-250 px;
  commercial AAC tools make imprecise gaze usable with "snap-to-item". The landmark backend's
  ~163 px cross-time error is already near the webcam ceiling, so the gain now comes from
  interaction design, not from another model. (Codex's earlier EyeTrax rejection predates the
  camera-mode and face-framing fixes.)
- `src/visimove/cursor/target_snap.py`: when dwell fires, a 5x5 UI Automation probe within
  `cursor.snap_radius_px` (200) picks the nearest clickable element (buttons, list/menu/tree items,
  links, ...); the cursor warps to its centre and clicks. ~45-65 ms, only at click time. Verified
  live on taskbar buttons. Config `cursor.snap_to_targets: true`.
- Controllers gained `warp_to(x, y)` (instant move, resets speed limiting; no-op while paused).
- New dependency `uiautomation==2.0.29` (requirements.txt; pyproject, Windows only).
- Not done: implicit recalibration from confirmed selections (WebGazer idea). It needs a way to
  confirm a click was intended, otherwise wrong clicks would train the model.
- Implemented implicit recalibration (landmark backend, `landmark.adaptive_recalibration: true`):
  when a dwell snaps onto a UI element, the last dwell-window of feature frames is labelled with
  the element centre and the ridge model is refitted in memory on the calibration frames
  (`<profile>.samples.json`, 997 frames) plus the last 20 confirmed selections. About 50 ms per
  refit. Only snapped selections teach (dwells on empty space are not trusted). Saved files are
  never changed, so a restart resets adaptation. Remaining risk: an unintended snapped click
  also teaches.

### Session 13: why static-dot landmark calibration fails; smooth-pursuit calibration

- Framing check passed (face fully in view, 0 % edge contact, ~30 FPS camera).
- Landmark calibration with 9 static dots: check points 758 px (`poor`, rejected, previous kept).
- Offline (same data): trained on the 9 dots, the ridge fits them to 32-42 px but misses the 4
  check points by 758-860 px; leave-one-target-out over 13 targets gives 210-280 px. The 490-feature
  model memorises the sequentially shown dots (time/posture confounded with target). EyeTrax's
  default 9-point calibration has the same weakness; this likely explains Codex's rejection.
- Fix: smooth-pursuit calibration for the landmark backend (`calibration.landmark_pursuit_seconds:
  26`). A dot follows a Lissajous path (x period 9 s, y 13 s, 5 % margin, 1.5 s lead-in); each frame
  is labelled with the dot position 100 ms earlier (`pursuit_lag_ms`); closed-eye frames
  (openness < 0.12) are skipped. The 4 static check points follow and still set quality. Quality
  analysis uses expected_point_count 0 and min 1 sample per target for pursuit data.
- EyeTrax also offers `lissajous`/`dense` calibration modes; this is the same idea, native.
- User feedback: could not get the face into the yellow box before the timed test ended.
  Fixes: the tracking preview is mirrored (selfie view) after drawing boxes and before text, and
  drift hints are directional in the user's terms (`HeadDriftState.center_dx/dy`: "move left/right",
  "move up/down", "lean back", "move closer"). Live tests now run with `--duration-seconds 180`
  (q ends early). Drift thresholds are unchanged (backed by the session-6 evidence).

### Session 14: pursuit works; posture robustness via stronger ridge

- Pursuit calibration: 780 samples, check points 120 px, `good` (vs 758 px with static dots).
  Validation mean 256 px / median 232 px on usable targets; live test 27.7 FPS, 7 selections
  learned. The bottom row was blocked by the live-domain gate: predictions there reached
  y = 1.3-1.8 screen heights.
- Cause: head pitch proxy moved 0.77-0.79 (pursuit) -> 0.86-0.88 (validation); yaw ~0.06. Head-pose
  features barely varied during calibration, so standardization turned a small tilt into extreme
  values. Rotation is not covered by the face-box drift monitor.
- Offline on that data (fit on pursuit, test on validation): alpha 10 335 px; alpha 100 214 px;
  alpha 1000 168 px mean / 147 median, 10/12 within 250 px, check points 76 px. Feature clipping to
  the calibration range made it worse (303-557 px). Dropping lower-face features traded bottom-row
  for top-row error. 4:3 camera mode crops the sides on this webcam (no extra vertical room).
- `landmark.ridge_alpha` is now 1000 (CalibrationUiConfig/run_calibration defaults match).
  The active model was refitted at alpha 1000 (backup `*.alpha10.bak.json`), but recalibrate,
  because the profile's affine stage was fitted on alpha-10 outputs.
- Possible next step: add head-rotation (pitch/yaw proxy) change to the drift monitor.

### Session 15: alpha 1000 confirmed live (best result so far)

- Pursuit calibration (767 samples): check points 144 px, `good`, face width 0.208.
- Validation (all 12 targets measured): mean 210 px, median 208 px, 5/12 within 150 px,
  dwell fired 12/12 (5 on target within 150 px), safety blocks 0 %, domain 1 %, 29.7 FPS.
  Reach X 80 %, Y 78 %.
- Live 3-minute test with snap + adaptation: cursor active 63 %, drift holds 8 %, live-domain
  holds 26 %, 11 selections learned, 27.8 FPS. The domain holds are spread over the session and
  coincide with clearly off-screen predictions (y 1.3-3.0, x -0.9, y -0.2), e.g. looking at the
  keyboard. Readings near y 1.3 can occur near the taskbar, so the bottom edge can still trip the
  gate occasionally.

### Session 15 user feedback and zoom-to-click

- User: cursor followed gaze worse than an earlier run, dwell clicks did not hit the intended
  icons, still a bit jumpy, taskbar unreachable. Logs: live cursor y never exceeded 1338 (taskbar
  from ~1360); ~200 px gaze error vs ~80-100 px icon spacing made nearest-element snapping pick
  neighbours; adaptive recalibration then learned 11 of those selections.
- Validation (fixating static dots) overstated live usability; judge changes by live use too.
- Changes: `landmark.adaptive_recalibration: false`, `cursor.snap_to_targets: false`.
  New `src/visimove/cursor/zoom_click.py` with `cursor.zoom_click: true` (factor 4, 8 s timeout).
  The first dwell captures the region around the gaze (clamped inside the screen, so the taskbar is
  included near the bottom) and shows it full-screen, topmost, magnified 4x in an OpenCV window.
  A dwell inside it is mapped back and clicked (gaze error / 4 on the real screen). Expiry closes
  it without clicking. Tests: `test_zoom_click.py`.

### Session 16: alpha 100, calibration history, refit without recalibrating

- User: alpha 1000 felt worse than before; stop recalibrating repeatedly.
- Range check on session-15 data: alpha 1000 shrinks the horizontal range to 92 % (sluggish, misses
  edges); alpha 10-100 keep ~105-117 %. Error: alpha 10 121 px, alpha 100 126 px (session 15);
  alpha 10 335 px vs alpha 100 214 px under the session-14 head tilt. `ridge_alpha: 100`.
- Calibration history (`<profile>.history.npz`, newest 5 accepted sessions): the landmark model
  trains on the current session plus history, so posture/lighting variation across sessions is
  learned; a single still-held session cannot teach it. Appended only for accepted calibrations.
- `scripts/refit_landmark_profile.py` rebuilds the active model, affine stage, raw domain and
  check-point quality from the saved per-sample features (no camera). It refuses to save a `poor`
  result. Refit at alpha 100: check points 94 px (`good`); history seeded with session 15.
  Backup of the alpha-1000 profile/model in `data/calibration/backup/`.
- Live test after the refit (no recalibration): live-domain gate held 60 % of frames. Live
  predictions sat up-left (median x 0.16, y -0.06) with head shift only 0.026: the model's output
  drifts between sessions. History has one session, so it cannot help yet.
- Offline: the session-15 model on session-14 validation was 270 px on held-out targets, 134 px
  after a 5-point affine re-centre (same-session data: 115 -> 110 px).
- Added `run_calibration.py --gaze-backend landmark --recentre` (~10 s): 5 dots (centre and
  corners), predicted with the stored model; only the profile's affine stage, raw domain and face
  baseline are refitted. The model, pursuit sidecar and history are untouched. Poor results go to
  the rejected file as usual. Use it at the start of a session instead of a full calibration.

## 19. Verdict (2026-10-15) - development plan, no more model research

- Gaze backend: `landmark` (EyeTrax-style features, per-user ridge alpha 100) with smooth-pursuit
  calibration. Measured 94-210 px, at the published webcam ceiling (WebGazer ~100-250 px).
  Do not spend more time on gaze models.
- Cursor: One Euro + fixation hold (no jitter while fixating) and zoom-to-click (accurate
  selection at ~200 px error). Snapping and adaptive recalibration stay off.
- Interruptions removed: no yellow box; drift is warn-only (`head_drift_hold_cursor: false`, the
  preview shows "Position changed: re-centre..."); landmark live-domain margin 0.15 so only clearly
  off-screen readings hold the cursor. Face loss, confidence and the off-screen domain gate still
  stop movement (spec section 7.7).
- Calibration routine: one full pursuit calibration (~40 s); `--recentre` (~10 s) at session start
  or when the cursor feels off. Accepted calibrations accumulate in the 5-session history.
- Remaining order: (1) live check of the current behaviour, (2) EAR blink validation and enablement,
  (3) minimal control window (Start/Pause, Re-centre, Calibrate), (4) PyInstaller + Inno Setup
  installer tested on a clean machine, (5) GitHub Release + website download link.

## 20. Update 2026-10-18: usable product, control window, installer

Live-validated (dwell only) in the control window: 30-32 of 32 click attempts complete, right icon
hit including the taskbar, double and right click work, 28-29 FPS. Packaged calibration: good, 75 px.

- Cursor: fixation hold now glides (`fixation_hold_glide: 0.25`) instead of jumping. Axis gains
  fitted on real zoom clicks (`horizontal_gain 1.08`, `vertical_gain 1.22`, `vertical_offset -30`):
  first-dwell miss 196 -> 172 px mean, 127 px median; the cursor reaches all edges. The rest is
  random webcam scatter: online offset learning from clicks gained only ~5%, so it was not added.
- Zoom (`cursor/zoom_click.py`): 3x, two levels (`zoom_levels: 2`, the second cropped from the same
  screenshot, ~5x total), snaps to a nearby edge, 12% dark border so magnified taskbar/corners sit
  where gaze reaches, Left/Double/Right buttons in the top border (`zoom_click_buttons`), 180 px
  dwell radius inside, 10 s timeout. Dwell no longer resets on zoom open, so a click needs a new
  fixation (removed ~6 accidental clicks per session).
- Blink: off by default (`blink.click_enabled: false`); 350 ms blinks gave 4 unintended clicks per
  minute. Opt-in mode (consent dialog in the window): dwell opens zoom, eyes closed >= 1.5 s clicks
  inside it; hysteresis (`open_threshold 0.35`) and `merge_gap_ms 250` stop closures fragmenting.
- Position: preview and window show "Position: good" or a hint (lean back, move up...). Re-centre
  is unreliable (rejected twice); recalibrate (30 s) instead.
- Control window `scripts/visimove_app.py`: Start, Pause/Resume, Stop (control file, clean camera
  release), Calibrate, dwell time, blink opt-in. Settings in `%LOCALAPPDATA%\VisiMove\user.yaml`
  (merged only via `VISIMOVE_USER_CONFIG`), each run's output in `last_run.log`.
  Test runs: `VISIMOVE_DEBUG=1 .venv\Scripts\python.exe scripts\visimove_app.py`.
- Packaging: `packaging/visimove.spec` (PyInstaller one-folder, windowed; keep matplotlib, mediapipe
  imports it) and `packaging/visimove.iss` (Inno Setup, per-user, no admin). Packaged app root is
  `%LOCALAPPDATA%\VisiMove\app` (config refreshed each start, models copied once, calibration
  there). `VisiMove.exe selftest` checks detector + model. Build:
  `python -m PyInstaller packaging\visimove.spec --distpath build\dist --workpath build\work`,
  then `ISCC packaging\visimove.iss` -> `build\installer\VisiMove-Setup-1.0.0.exe` (~93 MB).
- Remaining: clean-machine install test, GitHub Release with SHA-256, website download link
  (ask the user before changing the website repo).

## 21. Update 2026-10-18 (evening): hands-free pause

- Always-on-top pill at the top centre (`ui/pause_button.py`, logic in `cursor/gaze_toggle.py`):
  looking at it for `pause_button_hold_seconds` (2 s) pauses or resumes tracking, so a user alone
  can stop the cursor to read. Gaze is still tracked while paused, so the same pill resumes;
  dwell is blocked over it and it hides while a zoom view is open. Live: resume, pause (45 s, 0
  clicks), resume all by gaze; user confirmed 2 s and reachability.
- Low FPS (~14) in the evening was the webcam (43 ms/frame without the pill too): dim light
  lengthens exposure. More light restores ~28 FPS.
- Installer version 1.1.0 includes the pill.
