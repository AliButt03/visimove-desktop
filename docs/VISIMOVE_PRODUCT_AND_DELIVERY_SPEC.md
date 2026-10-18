# VisiMove Product, Architecture, and Delivery Specification

## 1. Purpose of This Document

This document is the high-level product and engineering reference for VisiMove. It explains what the project is building, who it is for, how its website and Windows desktop application fit together, how the current implementation is organized, and what the finished product should look like when packaged and released.

This is not a defect log or an experiment history. It should be used as the starting context for any developer or AI assistant working on the project. Implementation decisions must still be verified against the current source code and configuration before changes are made.

## 2. Product Summary

VisiMove is a Windows accessibility application that uses an ordinary RGB webcam to turn eye gaze into mouse-pointer control. Its primary audience is people who cannot use a conventional mouse reliably, including users with severe upper-limb motor impairments who may depend mainly on eye movement.

The intended product consists of two separate but connected deliverables:

1. A local Windows desktop application that performs webcam capture, face and eye detection, gaze estimation, calibration, cursor movement, and click interaction.
2. A public Next.js website, deployed on Vercel, that explains VisiMove and provides a trusted download link for the Windows installer.

All sensitive webcam processing must remain local to the user's computer. The Vercel website is not the gaze-processing backend and must not receive webcam frames, facial landmarks, calibration samples, or gaze coordinates.

## 3. Product Vision

The finished VisiMove experience should allow a user to:

1. Download VisiMove from the public website.
2. Install it on a supported Windows computer.
3. Complete a short first-run setup that checks the webcam, face lighting, and detector readiness.
4. Calibrate gaze by looking at targets displayed around the screen.
5. Start cursor control only after calibration passes quality and safety checks.
6. Move the pointer by looking at screen locations.
7. Select items using deliberate blink gestures or dwell selection.
8. Pause or stop control immediately through a keyboard command or emergency mouse action.
9. Recalibrate when seating position, camera position, display, or lighting changes materially.

The product should feel like an assistive desktop utility, not a research script. Its release interface should be simple, readable, predictable, and usable with minimal physical input.

## 4. Scope

### 4.1 Phase-One Scope

Phase one is Windows-first and includes:

- RGB webcam capture.
- Face and eye/landmark detection.
- Local gaze inference.
- Per-user, per-environment screen calibration.
- Gaze-to-screen mapping.
- Cursor stabilization and bounded movement.
- Explicit cursor enable, pause, and emergency-stop behavior.
- Dwell selection as a supported click path.
- Deliberate blink gesture infrastructure, pending final live validation.
- Performance and safety diagnostics.
- Windows packaging and installer creation.
- Distribution through the existing Vercel website.

### 4.2 Outside the Initial Release

The initial release does not require:

- Cloud gaze inference.
- Storage of webcam images on a server.
- User accounts or a remote database.
- Android or iOS control.
- Multi-user calibration sharing.
- Medical-device certification.
- Guaranteed operation for every camera, lighting condition, display, or clinical condition.

The project is an accessibility prototype and final-year project. It must not be represented as a certified medical device.

## 5. System Boundary

VisiMove has two repositories with different responsibilities.

### 5.1 Desktop Repository

Repository: `visimove-desktop`

Responsibilities:

- Webcam and detector access.
- Local model inference.
- Calibration and profile persistence.
- Screen-coordinate mapping.
- Filtering and cursor control.
- Blink and dwell event processing.
- Safety gates, diagnostics, and performance monitoring.
- Windows executable and installer production.

Primary language and runtime:

- Python 3.10 or newer.
- OpenCV.
- MediaPipe.
- NumPy.
- ONNX Runtime.
- PyAutoGUI and native Windows cursor support.
- PyYAML and Pydantic for configuration/data validation.
- scikit-learn and SciPy where required by optional adapters.
- Pytest for automated tests.

### 5.2 Website Repository

Repository: `VisiMove` (`AliButt03/VisiMove`)

Responsibilities:

- Product presentation.
- Accessibility-focused explanation of the workflow.
- Feature, technology, trust, and download sections.
- Responsive desktop, tablet, and mobile presentation.
- Linking users to the current signed/versioned Windows release.

Current website stack:

- Next.js 16.
- React 19.
- TypeScript.
- Tailwind CSS 4.
- Three.js, React Three Fiber, and Drei.
- GSAP and Lenis.
- Lucide React.
- Vercel deployment.

The website's download button is currently a placeholder (`href="/"`) in `src/components/sections/download-section.tsx`. It must be connected to a real release URL only after a validated Windows artifact exists.

## 6. End-to-End Runtime Architecture

The intended desktop pipeline is:

```text
Webcam frame
  -> face and eye/landmark detection
  -> face/eye region preparation
  -> gaze model inference
  -> normalized raw gaze
  -> saved calibration mapping
  -> safe screen-domain expansion
  -> temporal smoothing and movement bounds
  -> live-quality and confidence safety gates
  -> Windows cursor controller
  -> dwell or deliberate-blink click event
```

Each stage has a clear responsibility. Mapping must correct spatial position; smoothing must reduce temporal noise. Smoothing must not be used to hide an invalid calibration, and calibration must not bypass runtime safety.

## 7. Desktop Modules

### 7.1 Camera Capture

Key files:

- `src/visimove/camera/base.py`
- `src/visimove/camera/opencv_camera.py`
- `src/visimove/camera/webcam.py`

Responsibilities:

- Open the configured webcam.
- Capture frames at the requested resolution and frame rate.
- Resize frames when performance settings require it.
- Release the camera cleanly when tracking stops.

The default configuration requests a 1280 x 720 camera stream at 30 FPS. Actual processing FPS depends on camera behavior, detector cadence, and gaze inference cost.

### 7.2 Face and Eye Detection

Key files:

- `src/visimove/detection/base_detector.py`
- `src/visimove/detection/mediapipe_detector.py`
- `src/visimove/detection/opencv_detector.py`
- `src/visimove/detection/yolo_detector.py`
- `models/detection/face_landmarker.task`

The preferred launch configuration uses MediaPipe Face Landmarker. Detection provides the face region, eye regions/landmarks, confidence, and geometry required by gaze and blink processing. OpenCV and YOLO-compatible paths exist as alternative detector implementations, but backend selection must remain explicit and testable.

The detector layer must never silently claim that a face is valid when required geometry is absent. Missing or low-confidence observations must propagate to the pipeline so cursor movement and clicking can be held safely.

### 7.3 Gaze Estimation

Key files:

- `src/visimove/gaze/base_gaze_model.py`
- `src/visimove/gaze/mobilegaze_adapter.py`
- `src/visimove/gaze/eyetrax_adapter.py`
- `src/visimove/gaze/gazefollower_adapter.py`
- `external/mobilegaze/onnx_inference.py`
- `external/mobilegaze/weights/mobileone_s0_gaze.onnx`

The active primary path is MobileGaze. It runs locally through ONNX Runtime and predicts gaze yaw and pitch in radians. The adapter converts native model output into VisiMove's normalized raw-gaze representation and attaches confidence, timing, native units, and diagnostic metadata.

External research code remains isolated under `external/`. First-party pipeline modules must interact with external implementations through adapters rather than importing research code throughout the application.

All backends must produce the same internal gaze-result contract so calibration, smoothing, diagnostics, and safety behavior remain backend-independent.

### 7.4 Calibration

Key files:

- `scripts/run_calibration.py`
- `src/visimove/calibration/calibration_ui.py`
- `src/visimove/calibration/calibration_quality.py`
- `src/visimove/calibration/calibration_store.py`
- `src/visimove/calibration/calibration_points.py`
- `src/visimove/calibration/mapping_model.py`
- `src/visimove/calibration/mapper.py`

Calibration connects model output to physical screen coordinates. The current MobileGaze workflow uses nine targets and can select a bounded mapping model such as grid or IDW based on configuration and quality evaluation.

A calibration profile stores:

- Gaze and detector backend identity.
- Screen dimensions.
- Target locations.
- Raw gaze samples/statistics.
- Mapping model type and fitted parameters.
- Calibrated raw-gaze domain.
- Quality classification and warnings.
- Timestamp and preprocessing metadata.

Only `good` or permitted `acceptable` candidates should become the active profile. A failed candidate must not overwrite the last acceptable profile. Tracking must reject missing, backend-mismatched, screen-size-mismatched, or low-quality profiles unless a developer explicitly uses a diagnostic override.

Expected calibration command:

```powershell
python scripts\run_calibration.py --gaze-backend mobilegaze --detector-backend mediapipe --verbose-quality
```

### 7.5 Mapping and Edge Reach

Mapping converts calibrated raw gaze to screen position. Its job is spatial accuracy, full-screen coverage, and bounded behavior. The mapped position is clamped to valid screen limits, and raw-domain validation monitors whether live gaze resembles the domain observed during calibration.

Edge reach expands the inset calibration target rectangle toward usable screen edges. It must remain bounded and must not turn small gaze noise into uncontrolled corner jumps. Edge boost is separate and is disabled by default because it can amplify noise.

### 7.6 Smoothing

Key directory: `src/visimove/smoothing/`

Available filters include:

- Exponential moving average.
- Dead-zone filtering.
- Fixation filtering.
- Adaptive filtering.
- One Euro filtering.
- Kalman filtering.

The configured release path uses absolute cursor control with One Euro smoothing and movement-speed/acceleration bounds. Smoothing reduces fixation jitter while retaining acceptable response to intentional gaze movement. It cannot compensate for a wrong gaze direction or poor calibration.

### 7.7 Cursor Control

Key files:

- `src/visimove/cursor/base_cursor_controller.py`
- `src/visimove/cursor/pyautogui_controller.py`
- `src/visimove/cursor/win32_controller.py`
- `src/visimove/cursor/cursor_safety.py`
- `src/visimove/cursor/dwell.py`

The release interaction model is absolute positioning: the pointer should move toward the location represented by calibrated gaze. Velocity steering remains an experimental mode and is not the default direct-gaze experience.

Safety behavior includes:

- Cursor disabled unless explicitly enabled.
- Startup paused by default.
- `p` toggles pause/resume while the preview has focus.
- `q` exits tracking.
- PyAutoGUI's corner fail-safe pauses control rather than terminating the process unexpectedly.
- Low confidence, missing targets, unsafe live-domain behavior, or invalid calibration can block movement.
- Cursor and click actions are held during invalid observations.

Expected tracking commands:

```powershell
# Preview only
python scripts\run_tracking.py --gaze-backend mobilegaze --detector-backend mediapipe --show-debug

# Explicit cursor control
python scripts\run_tracking.py --gaze-backend mobilegaze --detector-backend mediapipe --enable-cursor --show-debug
```

### 7.8 Dwell Selection

Dwell selection is implemented as a one-shot selection mechanism. When a safe, valid cursor target remains within a configured radius for the configured dwell duration, it can generate one left click. It resets when the target becomes invalid or leaves the dwell region.

Default configuration currently uses a 1,200 ms dwell time and a 35-pixel radius. These values must remain configurable and should be exposed through the eventual desktop settings interface.

### 7.9 Blink Clicking - Pending Completion

Key files:

- `src/visimove/blink/ear_blink_model.py`
- `src/visimove/blink/blink_state_machine.py`
- `src/visimove/blink/onnx_blink_model.py`
- `src/visimove/blink/ocec_adapter.py`
- `docs/blink_click.md`

The repository contains blink infrastructure and an Eye Aspect Ratio (EAR) backend based on MediaPipe landmarks. The state machine supports deliberate single blink, double blink, and long blink events with cooldown and cursor freeze behavior.

However, blink clicking is still pending final live validation and must not be described as release-complete. Before release it must demonstrate:

- Natural blinks do not trigger clicks.
- A deliberate closure generates exactly one intended click.
- Double-blink recognition does not accidentally emit a single click first.
- Long-blink right click is repeatable.
- Cursor movement freezes while the eyes are closed so the click lands at the pre-blink target.
- Missing landmarks, partial face loss, or one-eye noise cannot click.
- Cooldown blocks duplicate click events.
- Blink behavior is configurable or can be disabled in favor of dwell.

Until those checks pass, dwell should remain the dependable selection fallback and the user interface should label blink control as pending or experimental.

### 7.10 Real-Time Pipeline and Diagnostics

Key files:

- `scripts/run_tracking.py`
- `src/visimove/pipeline/realtime_pipeline.py`
- `src/visimove/pipeline/performance_monitor.py`
- `src/visimove/calibration/live_quality.py`

The real-time pipeline coordinates every stage and produces debug information such as:

- Selected and effective backend.
- Raw and native gaze.
- Mapped and smoothed screen coordinates.
- Face availability.
- Gaze confidence.
- Blink probability and click event.
- Live calibration-domain status.
- Cursor enable/skip reason.
- Camera, detector, gaze, smoothing, and cursor timing.
- Overall FPS.

Debug output is for development and acceptance testing. The packaged user interface should replace verbose console output with short, actionable status messages while retaining an optional diagnostic log export.

## 8. Configuration

Primary configuration files:

- `config/default.yaml`
- `config/calibration.yaml`
- `config/performance.yaml`

Configuration controls camera settings, model paths, detector confidence, calibration policy, mapping, smoothing, cursor safety, dwell timing, blink thresholds, and diagnostics.

Release builds should ship with conservative defaults. Unsafe developer overrides must not be exposed as normal user controls. Configuration migrations should preserve compatibility with saved profiles where possible and invalidate profiles when preprocessing or model semantics change.

## 9. Data and Privacy

VisiMove is local-first:

- Webcam frames are processed on the user's Windows machine.
- Calibration profiles are stored locally as JSON.
- Model weights are bundled locally.
- Normal operation does not require a cloud API.
- The Vercel website does not process gaze or video.

Any diagnostic feature that saves frames or face crops must:

- Be explicitly initiated by the user.
- Explain what will be saved.
- Save only to a local diagnostics directory.
- Avoid Git tracking through `.gitignore`.
- Provide a clear deletion path.

## 10. Intended Desktop User Interface

The final packaged application should open as a compact Windows desktop utility rather than requiring PowerShell. A practical first release should include these views:

### 10.1 Welcome and Camera Check

- Product name and version.
- Webcam selector.
- Live preview.
- Face detected/not detected status.
- Lighting and camera-position guidance.
- Privacy statement confirming local processing.

### 10.2 Calibration

- Full-screen target sequence.
- Clear progress indicator.
- Ability to cancel safely.
- Quality result: ready, retry recommended, or failed.
- Recalibration command/button.

### 10.3 Control Panel

- Large Start/Pause button.
- Current state: paused, calibrating, tracking, unsafe, or no face.
- Selection mode: dwell, blink when validated, or disabled.
- Dwell duration setting.
- Emergency-stop reminder.
- Recalibrate and camera-settings actions.

### 10.4 Diagnostics

- Selected backends.
- Calibration date and screen size.
- Current FPS and face availability.
- Export diagnostic log.
- No raw webcam recording by default.

Controls must be reachable and understandable for users with limited motor ability. Text and focus targets should be large, contrast should be high, and the interface should avoid requiring precise mouse input before gaze control is ready.

## 11. Windows Packaging Target

The desktop application must be delivered as a versioned Windows installer, not as a source-code folder or a Python command sequence.

### 11.1 Recommended Release Artifacts

```text
VisiMove-Setup-<version>-x64.exe
VisiMove-<version>-windows-x64.zip   (optional portable build)
SHA256SUMS.txt
RELEASE_NOTES.md
```

### 11.2 Bundle Contents

The packaged application must include or install:

- VisiMove Python modules.
- Python runtime required by the frozen application.
- OpenCV, MediaPipe, ONNX Runtime, NumPy, and cursor dependencies.
- `face_landmarker.task`.
- MobileGaze ONNX model.
- Required configuration defaults.
- Application icon and version metadata.
- Third-party license notices for bundled repositories, models, and libraries.

Per-user calibration profiles and logs must be stored in a writable user-data directory such as:

```text
%LOCALAPPDATA%\VisiMove\
  calibration\
  config\
  logs\
  diagnostics\
```

They must not be written beside the executable under `Program Files`.

### 11.3 Packaging Toolchain

No final packager is currently committed. A conservative implementation path is:

1. Freeze the Python application with PyInstaller or Nuitka.
2. Verify that MediaPipe task assets and ONNX weights are collected explicitly.
3. Build an installer with Inno Setup or WiX.
4. Add Windows version information, icon, uninstall support, and Start Menu entry.
5. Sign the executable and installer if a code-signing certificate is available.
6. Test on a clean Windows virtual machine without Python installed.

The chosen tool must be pinned and documented. Packaging is complete only when the installer works on a clean machine.

### 11.4 First-Run Requirements

On first launch the packaged application should:

1. Create its local data directories.
2. Detect available webcams.
3. Verify model assets.
4. Open the camera check.
5. Require calibration before enabling cursor control.
6. Keep cursor control paused until the user explicitly starts it.

## 12. Release and Website Deployment

### 12.1 Correct Distribution Architecture

The Windows installer should not be embedded directly into the Next.js source tree unless the artifact is small and Vercel's deployment limits are intentionally accepted. The preferred arrangement is:

```text
GitHub release or release storage
  -> versioned Windows installer
  -> checksum and release notes
  -> stable download URL
  -> Vercel website download button
```

GitHub Releases is suitable for the current project because both repositories already use GitHub. An object-storage/CDN release bucket is another valid option.

### 12.2 Website Release Steps

1. Build and validate the Windows installer.
2. Calculate its SHA-256 checksum.
3. Create a version tag such as `v0.1.0-beta`.
4. Publish the installer, checksum, and release notes to GitHub Releases.
5. Replace the placeholder `href="/"` in `src/components/sections/download-section.tsx` with the stable release URL or a versioned download route.
6. Add the visible version, Windows architecture, approximate download size, and system requirements near the button.
7. Keep unreleased platforms labeled as roadmap items.
8. Run `npm run lint` and `npm run build`.
9. Commit and push the website change.
10. Allow the connected Vercel project to deploy from the production branch.
11. Verify the production download from a clean browser and confirm the checksum matches.

### 12.3 Website Content Requirements

The deployed website should state:

- VisiMove is Windows-first.
- A webcam is required.
- Processing occurs locally.
- Calibration is required.
- Results vary by camera, lighting, display, and user.
- The current release is an accessibility prototype, not a certified medical device.
- Blink clicking is experimental until validation is complete; dwell is available as an alternative.
- How to pause or stop cursor control.
- Where to report issues and obtain release notes.

The website should never claim capabilities that are not present in the downloadable release.

## 13. Build, Test, and Release Workflow

### 13.1 Desktop Development Verification

From the desktop repository:

```powershell
python -m pytest
python scripts\run_calibration.py --gaze-backend mobilegaze --detector-backend mediapipe --verbose-quality
python scripts\run_tracking.py --gaze-backend mobilegaze --detector-backend mediapipe --show-debug
```

Real cursor testing is a separate, explicit step:

```powershell
python scripts\run_tracking.py --gaze-backend mobilegaze --detector-backend mediapipe --enable-cursor --show-debug
```

### 13.2 Website Verification

From the website repository:

```powershell
npm install
npm run lint
npm run build
npm run dev
```

Verify desktop and mobile layouts, keyboard navigation, the download URL, release metadata, and the complete download response.

### 13.3 Clean-Machine Acceptance Test

Before publishing a release:

- Install on supported Windows x64 without Python installed.
- Confirm the installer and uninstaller complete successfully.
- Confirm the model and task assets resolve from the packaged location.
- Confirm the webcam permission/error path is understandable.
- Complete calibration and restart the application.
- Confirm the calibration profile reloads.
- Confirm cursor starts paused and only moves after explicit activation.
- Confirm face loss and unsafe gaze hold movement.
- Confirm emergency stop works.
- Confirm dwell behavior.
- Confirm blink behavior only if its live acceptance tests have passed.
- Confirm no webcam frames are uploaded or saved by default.

## 14. Release Acceptance Criteria

The first downloadable release should not be published as complete until:

### Core Runtime

- Webcam and MediaPipe detector initialize on the target machine.
- MobileGaze initializes with `fallback=no`.
- Calibration collects every target and produces `good` or allowed `acceptable` quality.
- The active profile matches backend and screen size.
- Cursor-disabled preview runs without crashes.
- Cursor control follows gaze across the usable display with bounded behavior.
- Invalid face/gaze observations hold movement rather than jumping.
- Pause/resume and emergency stop are reliable.

### Selection

- Dwell produces one click per completed hold and resets correctly.
- Blink clicking remains disabled/experimental until its dedicated live criteria pass.

### Performance

- The measured processing rate meets the documented minimum target on the reference machine.
- Cursor-update latency remains suitable for the intended interaction.
- Performance claims include the test hardware and camera.

### Packaging

- Installer succeeds on a clean supported Windows machine.
- No separate Python installation is required.
- Models, task assets, and licenses are included.
- User data is stored outside `Program Files`.
- Uninstall behavior is verified.

### Website

- Production website builds successfully on Vercel.
- Download points to the intended release artifact.
- Published version and checksum are correct.
- Product wording matches the release's actual capabilities.

## 15. Current Implementation Snapshot

The current codebase contains:

- A modular Python desktop architecture.
- OpenCV webcam capture.
- MediaPipe, OpenCV, and YOLO-compatible detector paths.
- MobileGaze ONNX integration and backend adapters.
- Nine-point calibration and profile quality reporting.
- Grid, IDW, affine, linear, and polynomial mapping support.
- Multiple smoothing filters.
- PyAutoGUI and Win32 cursor controllers.
- Runtime calibration-domain safety and explicit cursor gating.
- Dwell selection.
- EAR, ONNX, OCEC, and dummy blink interfaces.
- Blink event state-machine logic.
- Stage timing and debug diagnostics.
- An automated Pytest suite.
- A completed responsive Next.js marketing/download website deployed separately through Vercel.

Release work still includes:

- Final live validation of gaze cursor usability on target hardware.
- Final live validation and enablement decision for deliberate blink clicking.
- A non-command-line desktop control interface.
- Frozen Windows executable and installer production.
- Clean-machine acceptance testing.
- Publishing a versioned artifact and connecting the website's placeholder download button.

## 16. Repository Map

### Desktop

```text
visimove-desktop/
  config/                  Runtime, calibration, and performance settings
  data/calibration/        Local calibration profiles and diagnostics
  docs/                    Architecture and operating documentation
  external/                Isolated third-party gaze repositories
  models/                  Detection and optional model assets
  scripts/                 Calibration, tracking, setup, and diagnostics
  src/visimove/
    blink/                 Blink inference and event state machine
    calibration/           Collection, quality, mapping, and persistence
    camera/                Webcam abstraction and OpenCV implementation
    cursor/                Windows movement, safety, dwell, and clicks
    detection/             Face/eye detector implementations
    gaze/                  Gaze interfaces and external adapters
    pipeline/              Real-time orchestration and performance
    smoothing/             Temporal cursor filters
    tests/                 Automated tests
```

### Website

```text
VisiMove/
  public/models/           3D eye model
  src/app/                 Next.js layout, page, and global styles
  src/components/layout/   Navbar and footer
  src/components/sections/ Product sections, including download
  src/components/three/    Three.js eye scene
  src/components/ui/       Shared presentation components
  src/hooks/               Section/scene state
```

## 17. Engineering Rules for Future Work

Any future developer or AI assistant should follow these rules:

1. Read this specification and the current source/configuration before changing behavior.
2. Preserve the separation between external repositories and first-party adapters.
3. Keep webcam inference local.
4. Keep cursor disabled and paused by default.
5. Never bypass calibration-quality or live-safety gates in release behavior.
6. Do not use smoothing to conceal a mapping or model failure.
7. Do not overwrite a valid calibration profile with a failed candidate.
8. Keep blink and dwell actions blocked when face/gaze observations are invalid.
9. Add focused tests for behavioral changes and run the full suite before release.
10. Keep website claims synchronized with the actual packaged build.
11. Treat model weights, licenses, installer assets, and configuration as versioned release inputs.
12. Do not commit private webcam-frame diagnostic archives.

## 18. Definition of the Finished Product

VisiMove is finished for the first public prototype when a user can visit the Vercel website, download a versioned Windows installer, install and launch the application without Python, complete an understandable camera check and calibration, safely control the pointer through gaze, select through validated dwell or deliberate blink interaction, pause or stop control immediately, and use the product without webcam data leaving the machine.

The website and desktop application are one product experience but remain separate deployments: Vercel delivers information and the release link; the installed Windows application performs all accessibility interaction locally.
