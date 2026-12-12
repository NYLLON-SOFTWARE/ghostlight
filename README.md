# Ghostlight

Native Swift 6 / Metal glasses-free 3D holographic stage and live facial avatar mirror built for **iPhone Duo** (`iOS 27.1+`).

Ghostlight treats the unfolded laptop-posture iPhone Duo as a single folded two-panel physical optical stage—an upright backdrop panel and a horizontal tabletop floor panel joined at a live hinge—rendering true off-axis Kooima asymmetric frustums per panel from real-time tracked viewer eye coordinates.

## What Ghostlight Does

- **Off-Axis Dual-Panel 120 Hz Metal Stage:** Dual-viewport renderer (`StageRenderer`, `StageShaders.metal`) driven by exact two-panel folded geometry (`FoldedStageGeometry`), Kooima generalized off-axis projection (`PanelProjection`), a receding OLED Deep Room floor, luminous pedestal ring, cast PCF shadows, reflections, and **Hologram** / **Solid** looks.
- **Holo Mirror (Live 3D Avatar + `.glb` Import):** Star Wars-style semi-translucent live facial hologram driven by 52-blendshape ARKit / Vision expression tracking (`AvatarTrackingFrame`, `AvatarExpressionFilter`) with a built-in watertight split-seam sculpted bust (`HoloMirrorContent`), GPU compute morph + linear-blend skinning, and a zero-dependency glTF 2.0 / `.glb` rigged avatar importer (`GLBAvatarImporter`).
- **3-Tab Eye Exam Workbench & Analytic Center-Lock:** Interactive floor-half calibration workbench (`Sway Lock` | `Dial Lab` | `A/B Exam`) paired with a non-interactive upright-wall alignment reticle (`PhoropterOverlayView`, `PhoropterCalibrator`). Analytic optical Center-Lock (`PosePredictor.computeStageAnchorOffset`) and zero-parallax `Stage Depth Z` auto-pinning keep objects pinned dead-center as you lean left and right to look around them.
- **3-Tier Face & Eye Tracking:** Automatic fallback chain (`ARKit Face` → `ARKit + Vision` → `Inner UDC + Vision`) in `ARKitFaceEyeProvider`, adaptive One-Euro smoothing, tangential pose prediction, closed cover-screen posture detection, and Simulator manual eye-orbit / Demo playback.
- **Multi-Mode 3D Stages:** Switch cleanly between **Holo Mirror**, **Holo Stocks** (3D market chart visual demo with bundled offline + live data), **Holo Droid** (3D spatial benchmark), **Calibration Cube**, and a persistent **USDZ / OBJ / STL / GLB Asset Stage**.
- **Zero Third-Party Dependencies:** Built exclusively on Apple system frameworks (`Metal`, `MetalKit`, `ModelIO`, `ARKit`, `AVFoundation`, `Vision`, `CoreMotion`, `QuartzCore`, `SwiftUI`, `UniformTypeIdentifiers`).

## What Was Removed for Open Source

Before publishing this repository, all personal signing settings, credentials, and private presets were intentionally stripped or neutralized so you can configure your own locally:

- **`DEVELOPMENT_TEAM` cleared:** Set to `""` across all Debug and Release build configurations in `Ghostlight.xcodeproj/project.pbxproj`.
- **Neutralized Bundle Identifiers:** Set to placeholder `com.example.ghostlight` (app) and `com.example.ghostlight.tests` (tests) — replace these with a unique reverse-DNS identifier before provisioning on physical hardware.
- **No Certificates, Profiles, or API Keys:** Zero signing certificates, `.mobileprovision` files, or API keys are included. `twelveDataAPIKey` defaults to `""`; **Holo Stocks** automatically uses bundled sample quotes and a public chart endpoint fallback, or you can optionally enter your own Twelve Data API key in **Diagnostics**.
- **No Personal Calibration Presets:** Only generic tabletop defaults ship in code. Open **Eye Exam → Sway Lock** on first run to dial in your seated posture, viewing depth, and Center-Lock.

## Quick Start with an AI Coding Agent (USB Direct Connection)

Connect your iPhone Duo to your Mac via USB, open this repo in your AI coding agent (Claude Code, Cursor, Codex, Antigravity, etc.), and paste the prompt below:

```text
Build, sign, install, and launch Ghostlight on my USB-connected iPhone from this repository:

1. Detect my USB-connected iPhone using `xcrun devicectl list devices`. If no device is detected or it is unavailable for development, pause and remind me to unlock the phone, tap "Trust This Computer", and enable Settings -> Privacy & Security -> Developer Mode.
2. Check my local Apple code-signing identities with `security find-identity -v -p codesigning` to detect my Development Team ID, or ask me for my Apple Development Team ID and a unique reverse-DNS Bundle Identifier (for example, `com.<yourname>.ghostlight`).
3. Update `DEVELOPMENT_TEAM` and `PRODUCT_BUNDLE_IDENTIFIER` locally for both the `Ghostlight` and `GhostlightTests` targets in `Ghostlight.xcodeproj/project.pbxproj` (do NOT commit my personal Team ID or Bundle Identifier back to git).
4. Build for my connected USB device with:
   xcodebuild -project Ghostlight.xcodeproj -scheme Ghostlight -destination 'id=<DEVICE_UDID>' -allowProvisioningUpdates build
5. Install the built `.app` onto the device using `xcrun devicectl device install app --device <DEVICE_UDID> <PATH_TO_GHOSTLIGHT_APP>`, then launch it with `xcrun devicectl device process launch --device <DEVICE_UDID> <BUNDLE_ID>`. If iOS prompts on first launch, remind me to trust my developer certificate under Settings -> General -> VPN & Device Management.
6. Optionally run the Simulator unit test suite to verify everything locally:
   xcodebuild test -project Ghostlight.xcodeproj -scheme Ghostlight -destination 'platform=iOS Simulator,name=iPhone Duo'
7. Once launched, give me a brief first-run guide: open Eye Exam -> Sway Lock to dial in Center-Lock and viewing depth, and optionally switch to Mirror mode to import a rigged Avaturn T2 or MetaPerson `.glb` avatar via the Files picker.
```

## Manual Xcode Setup & Running Tests

**Requirements:** Xcode with the iOS 27.1+ SDK (`iphoneos` / `iphonesimulator`) and either an **iPhone Duo** device or the **iPhone Duo** Simulator.

1. Open `Ghostlight.xcodeproj` in Xcode.
2. Select the **Ghostlight** and **GhostlightTests** targets → **Signing & Capabilities**, choose your **Team**, and replace `com.example.ghostlight` / `com.example.ghostlight.tests` with your own unique Bundle Identifiers.
3. Select the `Ghostlight` scheme and your **iPhone Duo** device or Simulator destination, then build and run (`⌘R`).

Run the full XCTest suite (`AvatarTrackingTests`, `HoloAvatarPipelineTests`, `MarketDataTests`, `PanelProjectionTests`, `StageNormalizerTests`, `TrackerMathTests`) from the command line:

```bash
xcodebuild test \
  -project Ghostlight.xcodeproj \
  -scheme Ghostlight \
  -destination 'platform=iOS Simulator,name=iPhone Duo'
```

## License

Ghostlight is released by **Nyllon LLC** under the canonical OSI [MIT License](LICENSE), which provides the software **"AS IS", WITHOUT WARRANTY OF ANY KIND**, and excludes author, copyright holder, and contributor liability to the fullest extent permitted by law.

## Disclaimer

- **Use at Your Own Discretion — No Liability:** Ghostlight is experimental open-source software provided strictly "as is" at your own discretion. Nyllon LLC makes no warranties, guarantees, or support commitments and assumes no liability of any kind. You assume full responsibility for building, installing, modifying, and running it on your hardware.
- **Not Financial Advice:** The **Holo Stocks** stage displays sample and/or delayed market data solely as a 3D holographic visualization demo. Nothing in this software constitutes financial, trading, or investment advice.
- **Camera & Privacy:** All live camera, ARKit, and Vision face/eye tracking runs ephemerally on-device; Ghostlight transmits zero biometric, facial, or camera data off your device. Use of any third-party `.glb` avatar generators or external market data APIs is entirely optional and solely at your own discretion.
