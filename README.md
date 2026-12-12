# Ghostlight

Native Swift 6 / Metal glasses-free 3D holographic stage built for **iPhone Duo** (`iOS 27.1+`).

Ghostlight treats the unfolded laptop-posture iPhone Duo as a single folded two-panel physical optical stage—an upright backdrop panel and a horizontal tabletop floor panel joined at a live hinge—rendering true off-axis asymmetric frustums per panel from tracked viewer eye coordinates.

## Highlights

- **Holo Mirror (Live 3D Avatar & `.glb` Import):** Real-time 52-blendshape ARKit / Vision expression tracking (`AvatarTrackingFrame`, `AvatarExpressionFilter`) driving a built-in watertight split-seam sculpted holographic bust (`HoloMirrorContent`) with GPU compute morph + skinning, plus a zero-dependency glTF 2.0 / `.glb` rigged avatar importer (`GLBAvatarImporter`).
- **3-Tab Eye Exam Workbench & Analytic Center-Lock:** Interactive on-device calibration workbench (`Sway Lock` | `Dial Lab` | `A/B Exam`) paired with a non-interactive upright-wall alignment reticle (`PhoropterOverlayView`, `PhoropterCalibrator`, `CalibrationStore`), analytic optical Center-Lock (`PosePredictor.computeStageAnchorOffset`), zero-parallax `Stage Depth Z` auto-pinning, live sway correlation recording, and 9-stage instant A/B lens bracketing.
- **3-Tier iPhone Duo Face & Eye Tracking:** Automatic fallback chain (`ARKit Face` → `ARKit + Vision` → `Inner UDC + Vision`) in `ARKitFaceEyeProvider`, adaptive One-Euro smoothing (`OneEuroFilter`), tangential lead-time pose prediction (`PosePredictor`), exact two-panel folded geometry (`FoldedStageGeometry`), Kooima generalized off-axis projection (`PanelProjection`), closed cover-screen posture detection, and a manual eye-orbit Simulator fallback.
- **Deep Room 120 Hz Metal Stage:** Dual-panel Metal renderer (`StageRenderer`, `StageShaders.metal`) with receding Deep Room horizon dissolve into OLED black, luminous pedestal ring, cast PCF shadows, reflections, and **Hologram** / **Solid** rendering looks.
- **Multi-Mode 3D Stages:** Switch between **Holo Mirror**, **Holo Stocks** live + offline 3D market ribbons (`NVDA`, `AAPL`, `MSFT`, `AMZN`, `GOOGL`, `META`, `TSLA`, `SPY`, `BTC`; `1D`/`1W`/`1M`/`1Y`, `HoloStocksContent`), **Holo Droid** 3D spatial benchmark (`HoloBotContent`), **Calibration Cube** (`CalibrationCubeContent`), and a persistent `.usdz` / `.usd` / `.obj` / `.stl` / `.glb` **Asset Stage** (`AssetImporter`, `ImportedAssetLibrary`, `StageNormalizer`).
- **Edge-Hugging Floor HUD:** 120 Hz turntable auto-rotation, uncluttered floor control deck (`FloorControlBar`), vertical zoom slider pill, frosted turntable arc, and diagnostics sheet (`DiagnosticsSheet`).

## Requirements

- Xcode with iOS 27.1+ SDK (`iphoneos` / `iphonesimulator`)
- Target device: **iPhone Duo** (physical hardware for live inner-camera eye/expression tracking and live hinge telemetry, or the **iPhone Duo** Simulator with manual eye-orbit and Demo avatar playback)
- **Zero third-party dependencies** — built exclusively on Apple system frameworks (`Metal`, `MetalKit`, `ModelIO`, `ARKit`, `AVFoundation`, `Vision`, `CoreMotion`, `QuartzCore`, `SwiftUI`, `UniformTypeIdentifiers`).

## Building & Signing

1. Open `Ghostlight.xcodeproj` in Xcode.
2. To run on a physical device, select the **Ghostlight** and **GhostlightTests** targets → **Signing & Capabilities**:
   - Choose your own **Team** (`DEVELOPMENT_TEAM` is intentionally blank in the repository).
   - Set a unique **Bundle Identifier** (defaults to placeholder `com.example.ghostlight` and `com.example.ghostlight.tests`).
3. Select the `Ghostlight` scheme and an **iPhone Duo** device or Simulator destination, then build and run (`⌘R`).

## Running Tests

Run the full XCTest suite (`AvatarTrackingTests`, `HoloAvatarPipelineTests`, `MarketDataTests`, `PanelProjectionTests`, `StageNormalizerTests`, `TrackerMathTests`) from the command line:

```bash
xcodebuild test \
  -project Ghostlight.xcodeproj \
  -scheme Ghostlight \
  -destination 'platform=iOS Simulator,name=iPhone Duo'
```

## License

Released under the [MIT License](LICENSE).
