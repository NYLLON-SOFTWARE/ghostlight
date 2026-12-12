import SwiftUI
import UIKit

// MARK: - Upright Wall Alignment Reticle Overlay (Non-Interactive)

/// Precision optical plumb-line & live horizontal center-drift marker drawn over the upright wall half
/// while the Eye Exam is open (`showExamReticle == true`), giving immediate visual feedback as the user
/// sways left/right to verify the 3D hologram stays locked dead-center on the glass.
struct EyeExamReticleOverlay: View {
    let stageGeometry: FoldedStageGeometry
    let liveDriftXMm: Float
    let liveHeadXMm: Float

    private let cyanAccent = Color(red: 0.36, green: 0.88, blue: 1.0)
    private let mintAccent = Color(red: 0.10, green: 0.90, blue: 0.62)
    private let amberAccent = Color(red: 1.0, green: 0.78, blue: 0.26)

    private var driftColor: Color {
        let absDrift = abs(liveDriftXMm)
        if absDrift < 1.5 { return mintAccent }
        if absDrift < 5.0 { return cyanAccent }
        return amberAccent
    }

    var body: some View {
        let wallWidthMm = max(Double(stageGeometry.widthMeters) * 1000.0, 40.0)
        let clampedDriftMm = Double(min(max(liveDriftXMm.isFinite ? liveDriftXMm : 0.0, -60.0), 60.0))

        ZStack(alignment: .bottomLeading) {
            Canvas { ctx, size in
                let w = size.width
                let h = size.height
                guard w > 24, h > 24 else { return }

                let cx = w * 0.5
                let cy = h * 0.56
                let pxPerMm = w / wallWidthMm

                // 1. Subtle vertical center plumb-line (dashed so the 3D hologram remains crystal clear)
                var plumb = Path()
                plumb.move(to: CGPoint(x: cx, y: 24))
                plumb.addLine(to: CGPoint(x: cx, y: h - 8))
                ctx.stroke(
                    plumb,
                    with: .color(.black.opacity(0.45)),
                    style: StrokeStyle(lineWidth: 2.5, dash: [5, 5])
                )
                ctx.stroke(
                    plumb,
                    with: .color(cyanAccent.opacity(0.55)),
                    style: StrokeStyle(lineWidth: 1.0, dash: [5, 5])
                )

                // 2. Subtle horizontal alignment horizon line across middle 68% of the glass
                let hSpan = min(w * 0.34, 42.0 * pxPerMm)
                var horizon = Path()
                horizon.move(to: CGPoint(x: cx - hSpan, y: cy))
                horizon.addLine(to: CGPoint(x: cx + hSpan, y: cy))
                ctx.stroke(
                    horizon,
                    with: .color(.black.opacity(0.35)),
                    style: StrokeStyle(lineWidth: 2.0)
                )
                ctx.stroke(
                    horizon,
                    with: .color(cyanAccent.opacity(0.36)),
                    style: StrokeStyle(lineWidth: 0.9)
                )

                // 3. 10 mm horizontal ruler ticks centered at x = 0 mm
                var mm = -40.0
                while mm <= 40.0 {
                    let tx = cx + mm * pxPerMm
                    if tx >= 16 && tx <= w - 16 {
                        let isCenter = abs(mm) < 0.1
                        let isMajor = Int(mm.rounded()) % 20 == 0
                        let tickHalf: CGFloat = isCenter ? 8.0 : (isMajor ? 5.5 : 3.2)
                        var tick = Path()
                        tick.move(to: CGPoint(x: tx, y: cy - tickHalf))
                        tick.addLine(to: CGPoint(x: tx, y: cy + tickHalf))
                        ctx.stroke(
                            tick,
                            with: .color(cyanAccent.opacity(isCenter ? 0.85 : (isMajor ? 0.52 : 0.32))),
                            lineWidth: isCenter ? 1.4 : 0.9
                        )
                    }
                    mm += 10.0
                }

                // 4. 10 mm vertical ruler ticks along the center plumb-line
                var vMm = -30.0
                while vMm <= 30.0 {
                    if abs(vMm) > 0.1 {
                        let ty = cy + vMm * pxPerMm
                        if ty >= 28 && ty <= h - 12 {
                            var vTick = Path()
                            vTick.move(to: CGPoint(x: cx - 3.5, y: ty))
                            vTick.addLine(to: CGPoint(x: cx + 3.5, y: ty))
                            ctx.stroke(vTick, with: .color(cyanAccent.opacity(0.34)), lineWidth: 0.9)
                        }
                    }
                    vMm += 10.0
                }

                // 5. Live projected center-drift reticle marker sliding horizontally along the horizon
                let markerX = min(max(cx + clampedDriftMm * pxPerMm, 16.0), w - 16.0)
                let markerRadius: CGFloat = abs(liveDriftXMm) < 1.5 ? 6.5 : 5.5
                let markerRect = CGRect(
                    x: markerX - markerRadius,
                    y: cy - markerRadius,
                    width: markerRadius * 2.0,
                    height: markerRadius * 2.0
                )

                // Connecting bar from dead-center plumb-line to live drift marker when drifting > 1 mm
                if abs(markerX - cx) > 1.5 {
                    var deltaBar = Path()
                    deltaBar.move(to: CGPoint(x: cx, y: cy))
                    deltaBar.addLine(to: CGPoint(x: markerX, y: cy))
                    ctx.stroke(
                        deltaBar,
                        with: .color(driftColor.opacity(0.85)),
                        style: StrokeStyle(lineWidth: 2.2, lineCap: .round)
                    )
                }

                // Crisp ring + center dot
                ctx.fill(Path(ellipseIn: markerRect), with: .color(.black.opacity(0.55)))
                ctx.stroke(Path(ellipseIn: markerRect), with: .color(driftColor), lineWidth: 1.8)
                let dotRect = CGRect(x: markerX - 1.8, y: cy - 1.8, width: 3.6, height: 3.6)
                ctx.fill(Path(ellipseIn: dotRect), with: .color(driftColor))
            }

            // Crisp non-blocking mono drift badge pinned cleanly at bottom-left of upright wall (clear of UDC notch)
            HStack(spacing: 5) {
                Circle()
                    .fill(driftColor)
                    .frame(width: 6, height: 6)
                Text(
                    abs(liveDriftXMm) < 1.5
                        ? String(format: "%.1fmm LOCKED", abs(liveDriftXMm))
                        : String(format: "Drift %+.1fmm", liveDriftXMm)
                )
                .font(.system(size: 10, weight: .bold, design: .monospaced))
                .foregroundStyle(driftColor)
                Text(String(format: "· Head %+.0fmm", liveHeadXMm))
                    .font(.system(size: 9, weight: .semibold, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.76))
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(
                Capsule()
                    .fill(.black.opacity(0.62))
                    .overlay(Capsule().stroke(driftColor.opacity(0.55), lineWidth: 0.9))
            )
            .padding(.leading, 12)
            .padding(.bottom, 10)
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

// MARK: - Supercharged 3-Tab Eye Exam Overlay (Floor Half)

/// Compact frosted floor-half Eye Exam workbench (`Sway Lock` | `Dial Lab` | `A/B Exam`) pinned cleanly
/// inside the flat floor half (`<= 270 pt`), keeping the upright wall, crease, UDC camera, and 3D stage clear.
struct PhoropterOverlayView: View {
    @ObservedObject var appState: AppState
    @ObservedObject var session: PhoropterSession

    @State private var copiedDiagnostic: Bool = false

    /// Single source of truth for Before preview, derived from `session.activeLens`
    /// so tab switches, slider moves, or VoiceOver toggles never desync banner/button chrome.
    private var isShowingBefore: Bool {
        session.activeLens == .original
    }

    private let cyanAccent = Color(red: 0.36, green: 0.88, blue: 1.0)
    private let mintAccent = Color(red: 0.10, green: 0.90, blue: 0.62)
    private let amberAccent = Color(red: 1.0, green: 0.78, blue: 0.26)
    private let cobaltAccent = Color(red: 0.16, green: 0.56, blue: 1.0)

    private static let displayTabs: [EyeExamTab] = [.sway, .lab, .guided]
    private static let previewObjectModes: [StageMode] = [.mirror, .droid, .calibration, .stocks]

    private var autoFlipTaskKey: String {
        "\(session.activeTab.rawValue)-\(session.autoFlipEnabled)-\(session.stage.rawValue)-\(session.isComplete)"
    }

    var body: some View {
        VStack(spacing: 6) {
            topChromeBar
            liveTelemetryAndObjectBar

            switch session.activeTab {
            case .sway:
                swayLockTabContent
                persistentActionFooter
            case .lab:
                dialLabTabContent
                persistentActionFooter
            case .guided:
                if session.isComplete {
                    completionStrip
                } else {
                    guidedExamTabContent
                }
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background(
            RoundedRectangle(cornerRadius: 20, style: .continuous)
                .fill(.black.opacity(0.74))
                .overlay(
                    RoundedRectangle(cornerRadius: 20, style: .continuous)
                        .fill(.white.opacity(0.08))
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 20, style: .continuous)
                        .stroke(.white.opacity(0.30), lineWidth: 1)
                )
        )
        .shadow(color: .black.opacity(0.55), radius: 14, y: 4)
        .padding(.horizontal, 10)
        .task(id: autoFlipTaskKey) {
            guard session.activeTab == .guided && session.autoFlipEnabled && !session.isComplete else { return }
            while !Task.isCancelled && session.activeTab == .guided && session.autoFlipEnabled && !session.isComplete {
                try? await Task.sleep(nanoseconds: 1_800_000_000)
                guard !Task.isCancelled && session.activeTab == .guided && session.autoFlipEnabled && !session.isComplete else { break }
                appState.togglePhoropterLens()
            }
        }
    }

    // MARK: - Top Bar (3-Tab Switcher + Reticle / Undo / Close)

    private var topChromeBar: some View {
        HStack(spacing: 5) {
            // Segmented 3-tab switcher: Sway Lock | Dial Lab | A/B Exam
            HStack(spacing: 2) {
                ForEach(Self.displayTabs) { tab in
                    let isSelected = (session.activeTab == tab)
                    Button {
                        triggerLightHaptic()
                        appState.setPhoropterTab(tab)
                    } label: {
                        ViewThatFits(in: .horizontal) {
                            Text(tab.rawValue)
                                .font(.system(size: 10, weight: .bold))
                                .fixedSize()
                            Text(shortTabLabel(tab))
                                .font(.system(size: 10, weight: .bold))
                                .fixedSize()
                        }
                        .foregroundStyle(isSelected ? .black : .white.opacity(0.88))
                        .padding(.horizontal, 8)
                        .frame(height: 26)
                        .background(
                            Capsule()
                                .fill(isSelected ? cyanAccent : Color.clear)
                        )
                        .frame(minHeight: 32)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("\(tab.rawValue) Tab")
                    .accessibilityValue(isSelected ? "Selected" : "Not selected")
                    .accessibilityAddTraits(isSelected ? .isSelected : [])
                }
            }
            .padding(2)
            .background(
                Capsule()
                    .fill(.white.opacity(0.10))
                    .overlay(Capsule().stroke(.white.opacity(0.22), lineWidth: 0.8))
            )

            Spacer(minLength: 2)

            // Alignment Reticle toggle
            let reticleOn = appState.activeRenderCalibration.showExamReticle
            Button {
                triggerLightHaptic()
                appState.setPhoropterShowExamReticle(!reticleOn)
            } label: {
                Image(systemName: "plus.viewfinder")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundStyle(reticleOn ? .black : .white.opacity(0.90))
                    .frame(width: 26, height: 26)
                    .background(reticleOn ? cyanAccent : .white.opacity(0.12), in: Circle())
                    .overlay(Circle().stroke(reticleOn ? Color.clear : .white.opacity(0.28), lineWidth: 1))
                    .frame(minWidth: 32, minHeight: 32)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Alignment Reticle Overlay")
            .accessibilityValue(reticleOn ? "On" : "Off")
            .accessibilityHint("Shows or hides the upright wall center plumb-line and drift marker")

            // Undo
            Button {
                triggerLightHaptic()
                appState.undoPhoropterStep()
            } label: {
                Image(systemName: "arrow.uturn.backward")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(session.canUndo ? .white.opacity(0.94) : .white.opacity(0.34))
                    .frame(width: 26, height: 26)
                    .background(.white.opacity(0.12), in: Circle())
                    .overlay(Circle().stroke(.white.opacity(session.canUndo ? 0.28 : 0.12), lineWidth: 1))
                    .frame(minWidth: 32, minHeight: 32)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(!session.canUndo)
            .accessibilityLabel("Undo Last Calibration Change")

            // Close
            Button {
                appState.cancelEyeExam()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundStyle(.white.opacity(0.92))
                    .frame(width: 26, height: 26)
                    .background(.white.opacity(0.12), in: Circle())
                    .overlay(Circle().stroke(.white.opacity(0.28), lineWidth: 1))
                    .frame(minWidth: 32, minHeight: 32)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Close Eye Exam")
        }
    }

    // MARK: - Always-Visible 1-Line Live Telemetry & Object Bar

    private var liveTelemetryAndObjectBar: some View {
        let drift = session.liveDriftXMm
        let absDrift = abs(drift)
        let driftTint: Color = absDrift < 1.5 ? mintAccent : (absDrift < 5.0 ? cyanAccent : amberAccent)
        let driftLabel = absDrift < 1.5
            ? String(format: "%.1fmm LOCKED", absDrift)
            : String(format: "%+.1fmm", drift)

        return ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 5) {
                // Live Head-X mini visual track (L | • | R) + mm
                HStack(spacing: 4) {
                    headTrackIndicator(headXMm: session.liveHeadXMm)
                    Text(String(format: "%+.0fmm", session.liveHeadXMm))
                        .font(.system(size: 9, weight: .semibold, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.84))
                        .fixedSize()
                }
                .padding(.horizontal, 6)
                .frame(height: 24)
                .background(.white.opacity(0.08), in: Capsule())
                .accessibilityElement(children: .combine)
                .accessibilityLabel("Live Head Horizontal Position")
                .accessibilityValue(String(format: "%.0f millimeters", session.liveHeadXMm))

                // Live Center Drift pill
                HStack(spacing: 4) {
                    Circle()
                        .fill(driftTint)
                        .frame(width: 6, height: 6)
                    Text(driftLabel)
                        .font(.system(size: 9, weight: .bold, design: .monospaced))
                        .foregroundStyle(driftTint)
                        .fixedSize()
                }
                .padding(.horizontal, 7)
                .frame(height: 24)
                .background(
                    Capsule()
                        .fill(driftTint.opacity(0.16))
                        .overlay(Capsule().stroke(driftTint.opacity(0.55), lineWidth: 0.8))
                )
                .accessibilityElement(children: .combine)
                .accessibilityLabel("Live Projected Center Drift")
                .accessibilityValue(driftLabel)

                // Backend + eye distance badge
                Text(String(format: "%@ · %.0fcm", appState.eyeExamBackendShortLabel, appState.eyeExamDistanceCm))
                    .font(.system(size: 9, weight: .semibold, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.80))
                    .padding(.horizontal, 6)
                    .frame(height: 24)
                    .background(.white.opacity(0.08), in: Capsule())
                    .fixedSize()
                    .accessibilityLabel("Tracking Backend and Distance")
                    .accessibilityValue("\(appState.eyeExamBackendShortLabel), \(Int(appState.eyeExamDistanceCm.rounded())) centimeters")

                // 1-tap Recenter button
                Button {
                    triggerLightHaptic()
                    appState.recenterFromEyeExam()
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: "scope")
                            .font(.system(size: 9, weight: .bold))
                        Text("Center")
                            .font(.system(size: 9, weight: .bold))
                            .fixedSize()
                    }
                    .foregroundStyle(.white.opacity(0.95))
                    .padding(.horizontal, 7)
                    .frame(height: 24)
                    .background(
                        Capsule()
                            .fill(.white.opacity(0.14))
                            .overlay(Capsule().stroke(.white.opacity(0.30), lineWidth: 0.8))
                    )
                    .frame(minHeight: 32)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Recenter Seated Position")
                .accessibilityHint("Locks your current seated position as dead center and clears sway telemetry")

                // Compact live preview Object switcher pills (Mirror / Droid / Cube / Stocks)
                HStack(spacing: 3) {
                    ForEach(Self.previewObjectModes) { mode in
                        let isActive = (appState.stageMode == mode)
                        Button {
                            triggerLightHaptic()
                            appState.setEyeExamPreviewMode(mode)
                        } label: {
                            Text(shortObjectLabel(mode))
                                .font(.system(size: 9, weight: .bold))
                                .foregroundStyle(isActive ? .black : .white.opacity(0.84))
                                .padding(.horizontal, 6)
                                .frame(height: 22)
                                .background(
                                    Capsule()
                                        .fill(isActive ? cyanAccent : .white.opacity(0.10))
                                )
                                .frame(minHeight: 32)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Preview \(mode.rawValue)")
                        .accessibilityValue(isActive ? "Active" : "Inactive")
                        .accessibilityAddTraits(isActive ? .isSelected : [])
                    }
                }
            }
        }
        .frame(height: 30)
    }

    private func headTrackIndicator(headXMm: Float) -> some View {
        let clampedNorm = CGFloat(min(max(headXMm / 150.0, -1.0), 1.0))
        return ZStack {
            Capsule()
                .fill(.white.opacity(0.18))
                .frame(width: 28, height: 3)
            Rectangle()
                .fill(.white.opacity(0.45))
                .frame(width: 1, height: 7)
            Circle()
                .fill(cyanAccent)
                .frame(width: 6, height: 6)
                .offset(x: clampedNorm * 11.0)
        }
        .frame(width: 30, height: 10)
    }

    // MARK: - Tab 1: Sway Lock

    private var swayLockTabContent: some View {
        let w = session.workingSettings
        let summary = session.swaySummary
        let bannerTint: Color = {
            if summary.sampleCount < 3 || summary.headTravelMm < 15.0 { return cyanAccent }
            if summary.peakAbsDriftXMm <= 2.0 { return mintAccent }
            if summary.movesWithHead { return amberAccent }
            return cyanAccent
        }()
        let swayPrompt: String = {
            if isShowingBefore {
                return "Showing Original (Before)"
            }
            if !session.isRecordingSway && summary.sampleCount == 0 {
                return "Tap Record Sway, then move head L ↔ R (~10 cm)"
            }
            return summary.diagnosisLabel
        }()

        return VStack(spacing: 6) {
            // Live Sway Diagnostic Banner
            HStack(spacing: 6) {
                Circle()
                    .fill(isShowingBefore ? amberAccent : (session.isRecordingSway ? Color.red : bannerTint))
                    .frame(width: 7, height: 7)

                Text(swayPrompt)
                    .font(.system(size: 10, weight: .bold))
                    .foregroundStyle(isShowingBefore ? amberAccent : bannerTint)
                    .lineLimit(1)
                    .minimumScaleFactor(0.82)

                Spacer(minLength: 4)

                if summary.sampleCount >= 2 {
                    Text(String(format: "Travel %.0fmm · Max %.1fmm", summary.headTravelMm, summary.peakAbsDriftXMm))
                        .font(.system(size: 9, weight: .semibold, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.84))
                        .fixedSize()
                }
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 5)
            .background(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill((isShowingBefore ? amberAccent : bannerTint).opacity(0.14))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .stroke((isShowingBefore ? amberAccent : bannerTint).opacity(0.42), lineWidth: 0.9)
                    )
            )
            .accessibilityElement(children: .combine)
            .accessibilityLabel("Sway Diagnostic")
            .accessibilityValue(swayPrompt)

            // Center Lock (0% -> 100%) slider
            compactSliderControl(
                title: "Center Lock",
                valueText: String(format: "%.0f%%", w.centerLockStrength * 100.0),
                value: Binding(
                    get: { Double(w.centerLockStrength) },
                    set: { appState.setPhoropterCenterLockStrength(Float($0)) }
                ),
                range: 0.0...1.0,
                step: 0.05,
                tint: mintAccent
            )

            // Stage Depth Z (-65 mm -> +35 mm) slider + 1-tap Auto-Pin Depth button
            HStack(spacing: 6) {
                compactSliderControl(
                    title: "Depth Z",
                    valueText: String(format: "%+.0fmm", w.stageDepthOffsetMeters * 1000.0),
                    value: Binding(
                        get: { Double(w.stageDepthOffsetMeters * 1000.0) },
                        set: { appState.setPhoropterStageDepthOffsetMeters(Float($0 / 1000.0)) }
                    ),
                    range: -65.0...35.0,
                    step: 2.0,
                    tint: cyanAccent
                )

                Button {
                    triggerMediumHaptic()
                    appState.autoPinZeroParallaxDepth()
                } label: {
                    Text("Auto-Pin")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(.black)
                        .padding(.horizontal, 8)
                        .frame(height: 26)
                        .background(cyanAccent, in: Capsule())
                        .frame(minHeight: 32)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Auto-Pin Depth to Glass Plane")
                .accessibilityHint("Computes the exact Depth Z that minimizes horizontal shift on the upright glass")
            }

            // Quick Actions (Flip L/R, Record Sway) + Presets row
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 5) {
                    Button {
                        triggerLightHaptic()
                        appState.setPhoropterFlipHorizontal(!w.flipHorizontalTracking)
                    } label: {
                        HStack(spacing: 3) {
                            Image(systemName: "arrow.left.arrow.right")
                                .font(.system(size: 9, weight: .bold))
                            Text(w.flipHorizontalTracking ? "Flip: On" : "Flip: Off")
                                .font(.system(size: 10, weight: .bold))
                                .fixedSize()
                        }
                        .foregroundStyle(w.flipHorizontalTracking ? .black : .white.opacity(0.92))
                        .padding(.horizontal, 8)
                        .frame(height: 26)
                        .background(
                            Capsule()
                                .fill(w.flipHorizontalTracking ? amberAccent : .white.opacity(0.14))
                                .overlay(Capsule().stroke(.white.opacity(w.flipHorizontalTracking ? 0 : 0.28), lineWidth: 0.9))
                        )
                        .frame(minHeight: 32)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Flip Horizontal Tracking")
                    .accessibilityValue(w.flipHorizontalTracking ? "Flipped" : "Normal")

                    Button {
                        triggerMediumHaptic()
                        appState.toggleSwayRecording()
                    } label: {
                        HStack(spacing: 4) {
                            Circle()
                                .fill(session.isRecordingSway ? Color.white : Color.red)
                                .frame(width: 6, height: 6)
                            Text(session.isRecordingSway ? "Stop Sway" : "Record Sway")
                                .font(.system(size: 10, weight: .bold))
                                .fixedSize()
                        }
                        .foregroundStyle(.white)
                        .padding(.horizontal, 8)
                        .frame(height: 26)
                        .background(
                            Capsule()
                                .fill(session.isRecordingSway ? Color.red.opacity(0.85) : .white.opacity(0.14))
                                .overlay(Capsule().stroke(session.isRecordingSway ? Color.red : .white.opacity(0.28), lineWidth: 0.9))
                        )
                        .frame(minHeight: 32)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(session.isRecordingSway ? "Stop Sway Recording" : "Start Sway Recording")
                    .accessibilityHint("Measures head travel and peak horizontal drift as you move side to side")

                    ForEach(CalibrationPreset.allCases) { preset in
                        Button {
                            triggerMediumHaptic()
                            appState.applyPhoropterPreset(preset)
                        } label: {
                            Text(presetShortLabel(preset))
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundStyle(.white.opacity(0.94))
                                .padding(.horizontal, 8)
                                .frame(height: 26)
                                .background(
                                    Capsule()
                                        .fill(cobaltAccent.opacity(preset == .centerLocked ? 0.34 : 0.16))
                                        .overlay(
                                            Capsule().stroke(
                                                preset == .centerLocked ? cyanAccent.opacity(0.70) : .white.opacity(0.26),
                                                lineWidth: 0.9
                                            )
                                        )
                                )
                                .frame(minHeight: 32)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Apply \(preset.rawValue) Preset")
                    }
                }
            }
            .frame(height: 32)
        }
    }

    // MARK: - Tab 2: Precision Dial Lab

    private var dialLabTabContent: some View {
        let w = session.workingSettings
        let horizontalOffsetMm = (w.autoCenterSeated ? w.seatedTrimXMeters : w.cameraOffsetMeters.x) * 1000.0
        let horizontalRange: ClosedRange<Double> = w.autoCenterSeated ? (-80.0...80.0) : (-140.0...160.0)

        return ScrollView(.vertical, showsIndicators: true) {
            VStack(spacing: 6) {
                dialRow(
                    title: "Center Lock",
                    valueText: String(format: "%.0f%%", w.centerLockStrength * 100.0),
                    value: Double(w.centerLockStrength),
                    range: 0.0...1.0,
                    step: 0.05,
                    tint: mintAccent
                ) { appState.setPhoropterCenterLockStrength(Float($0)) }

                dialRow(
                    title: "Stage Depth Z",
                    valueText: String(format: "%+.0f mm", w.stageDepthOffsetMeters * 1000.0),
                    value: Double(w.stageDepthOffsetMeters * 1000.0),
                    range: -65.0...35.0,
                    step: 2.0,
                    tint: cyanAccent
                ) { appState.setPhoropterStageDepthOffsetMeters(Float($0 / 1000.0)) }

                // Parallax X + inline Link X/Y toggle
                VStack(spacing: 2) {
                    HStack(spacing: 6) {
                        Text(session.linkParallaxXY ? "Parallax X/Y" : "Parallax X")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(.white.opacity(0.88))

                        Button {
                            triggerLightHaptic()
                            appState.setPhoropterLinkParallaxXY(!session.linkParallaxXY)
                        } label: {
                            HStack(spacing: 2) {
                                Image(systemName: session.linkParallaxXY ? "link" : "link.badge.plus")
                                    .font(.system(size: 9, weight: .bold))
                                Text(session.linkParallaxXY ? "Linked" : "Split")
                                    .font(.system(size: 9, weight: .bold))
                            }
                            .foregroundStyle(session.linkParallaxXY ? cyanAccent : amberAccent)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(.white.opacity(0.10), in: Capsule())
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Link Horizontal and Vertical Parallax")
                        .accessibilityValue(session.linkParallaxXY ? "Linked" : "Independent")

                        Spacer()
                        Text(String(format: "%.2f×", w.parallaxGain))
                            .font(.system(size: 10, weight: .bold, design: .monospaced))
                            .foregroundStyle(cyanAccent)
                    }

                    stepperSliderStrip(
                        label: session.linkParallaxXY ? "Parallax X and Y" : "Horizontal Parallax X",
                        valueText: String(format: "%.2f×", w.parallaxGain),
                        value: Double(w.parallaxGain),
                        range: 0.0...2.0,
                        step: 0.05,
                        tint: cyanAccent
                    ) { appState.setPhoropterParallaxGainX(Float($0)) }
                }

                if !session.linkParallaxXY {
                    dialRow(
                        title: "Parallax Y",
                        valueText: String(format: "%.2f×", w.verticalParallaxGain),
                        value: Double(w.verticalParallaxGain),
                        range: 0.0...2.0,
                        step: 0.05,
                        tint: cyanAccent
                    ) { appState.setPhoropterParallaxGainY(Float($0)) }
                }

                dialRow(
                    title: "Distance Scale",
                    valueText: String(format: "%.2f×", w.radialDepthScale),
                    value: Double(w.radialDepthScale),
                    range: 0.60...1.60,
                    step: 0.05,
                    tint: cyanAccent
                ) { appState.setPhoropterRadialDepthScale(Float($0)) }

                dialRow(
                    title: "Camera Pitch",
                    valueText: String(format: "%+.1f°", w.cameraPitchOffsetDegrees),
                    value: Double(w.cameraPitchOffsetDegrees),
                    range: -10.0...48.0,
                    step: 1.0,
                    tint: cyanAccent
                ) { appState.setPhoropterCameraPitchDegrees(Float($0)) }

                dialRow(
                    title: "Camera Yaw",
                    valueText: String(format: "%+.1f°", w.cameraYawOffsetDegrees),
                    value: Double(w.cameraYawOffsetDegrees),
                    range: -20.0...20.0,
                    step: 1.0,
                    tint: cyanAccent
                ) { appState.setPhoropterCameraYawDegrees(Float($0)) }

                dialRow(
                    title: w.autoCenterSeated ? "Seated Trim X" : "Camera Offset X",
                    valueText: String(format: "%+.0f mm", horizontalOffsetMm),
                    value: Double(horizontalOffsetMm),
                    range: horizontalRange,
                    step: 2.0,
                    tint: cyanAccent
                ) { appState.setPhoropterHorizontalOffsetMeters(Float($0 / 1000.0)) }

                dialRow(
                    title: "Hinge Offset",
                    valueText: String(format: "%+.1f°", w.hingeAngleOffsetDegrees),
                    value: Double(w.hingeAngleOffsetDegrees),
                    range: -15.0...20.0,
                    step: 0.5,
                    tint: cyanAccent
                ) { appState.setPhoropterHingeOffsetDegrees(Float($0)) }

                // Quick Toggles & Backdrop Mode Row
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 5) {
                        labToggleChip("Flip X", isOn: w.flipHorizontalTracking) {
                            appState.setPhoropterFlipHorizontal(!w.flipHorizontalTracking)
                        }
                        labToggleChip("Auto-Center", isOn: w.autoCenterSeated) {
                            appState.setPhoropterAutoCenterSeated(!w.autoCenterSeated)
                        }
                        labToggleChip("Lock Mirror", isOn: w.lockMirrorBustCenter) {
                            appState.setPhoropterLockMirrorBustCenter(!w.lockMirrorBustCenter)
                        }

                        // Backdrop selector (Deep / Wall / 90°)
                        HStack(spacing: 2) {
                            backdropChip(.deepRoom, "Deep", active: w.backWallMode == .deepRoom)
                            backdropChip(.coplanar, "Wall", active: w.backWallMode == .coplanar)
                            backdropChip(.vertical90, "90°", active: w.backWallMode == .vertical90)
                        }
                        .padding(2)
                        .background(.white.opacity(0.08), in: Capsule())
                    }
                }
                .frame(height: 32)
            }
            .padding(.trailing, 4)
        }
        .frame(maxHeight: 136)
    }

    // MARK: - Tab 3: Guided A/B Exam (with 9-Stage Jumper Pills)

    private var guidedExamTabContent: some View {
        VStack(spacing: 6) {
            // Horizontal Stage Jumper pills across all 9 active stages + Auto / Skip controls
            HStack(spacing: 5) {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 4) {
                        ForEach(PhoropterStage.activeStages) { stageItem in
                            let isCurrent = (session.stage == stageItem)
                            let isPast = (stageItem.rawValue < session.stage.rawValue)
                            Button {
                                triggerLightHaptic()
                                appState.jumpToPhoropterStage(stageItem)
                            } label: {
                                Text("\(stageItem.rawValue + 1). \(stageShortTitle(stageItem))")
                                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                                    .foregroundStyle(isCurrent ? .black : (isPast ? cyanAccent : .white.opacity(0.82)))
                                    .padding(.horizontal, 7)
                                    .frame(height: 24)
                                    .background(
                                        Capsule()
                                            .fill(isCurrent ? cyanAccent : .white.opacity(isPast ? 0.14 : 0.08))
                                            .overlay(
                                                Capsule().stroke(
                                                    isCurrent ? Color.clear : .white.opacity(isPast ? 0.35 : 0.18),
                                                    lineWidth: 0.8
                                                )
                                            )
                                    )
                                    .frame(minHeight: 32)
                                    .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel("Jump to Stage \(stageItem.rawValue + 1): \(stageShortTitle(stageItem))")
                            .accessibilityValue(isCurrent ? "Current stage" : (isPast ? "Completed" : "Upcoming"))
                            .accessibilityAddTraits(isCurrent ? .isSelected : [])
                        }
                    }
                }
                .frame(height: 30)

                Button {
                    session.autoFlipEnabled.toggle()
                    triggerLightHaptic()
                } label: {
                    HStack(spacing: 2) {
                        Image(systemName: "repeat")
                            .font(.system(size: 9, weight: .bold))
                        Text("Auto")
                            .font(.system(size: 9, weight: .bold))
                    }
                    .foregroundStyle(session.autoFlipEnabled ? .black : .white.opacity(0.92))
                    .padding(.horizontal, 7)
                    .frame(height: 24)
                    .background(
                        Capsule()
                            .fill(session.autoFlipEnabled ? cyanAccent : .white.opacity(0.14))
                            .overlay(Capsule().stroke(session.autoFlipEnabled ? Color.clear : .white.opacity(0.28), lineWidth: 0.9))
                    )
                    .frame(minHeight: 32)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Auto-Flip Lenses")
                .accessibilityValue(session.autoFlipEnabled ? "On" : "Off")
                .accessibilityAddTraits(session.autoFlipEnabled ? .isSelected : [])

                Button {
                    triggerLightHaptic()
                    appState.skipPhoropterStage()
                } label: {
                    Image(systemName: "forward.end.fill")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(.white.opacity(0.92))
                        .frame(width: 24, height: 24)
                        .background(.white.opacity(0.12), in: Circle())
                        .overlay(Circle().stroke(.white.opacity(0.28), lineWidth: 0.9))
                        .frame(minWidth: 32, minHeight: 32)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Skip Stage")
            }

            // Instruction prompt
            Text(session.instructionText)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.white.opacity(0.94))
                .frame(maxWidth: .infinity, alignment: .leading)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)

            // Instant 0 ms Lens 1 ↔ Lens 2 switcher
            HStack(spacing: 7) {
                lensButton(
                    number: "1",
                    label: session.lens1Label,
                    isActive: session.activeLens == .lens1,
                    accent: cobaltAccent
                ) {
                    triggerLightHaptic()
                    appState.selectPhoropterLens(.lens1)
                }

                lensButton(
                    number: "2",
                    label: session.lens2Label,
                    isActive: session.activeLens == .lens2,
                    accent: mintAccent
                ) {
                    triggerLightHaptic()
                    appState.selectPhoropterLens(.lens2)
                }
            }

            // 2AFC decision buttons
            HStack(spacing: 6) {
                choiceButton(title: "1 is Better", tint: Color(red: 0.22, green: 0.62, blue: 1.0)) {
                    triggerMediumHaptic()
                    appState.choosePhoropterOption(.prefer1)
                }

                choiceButton(title: "Same (Lock)", tint: .white.opacity(0.78)) {
                    triggerMediumHaptic()
                    appState.choosePhoropterOption(.same)
                }

                choiceButton(title: "2 is Better", tint: Color(red: 0.08, green: 0.86, blue: 0.58)) {
                    triggerMediumHaptic()
                    appState.choosePhoropterOption(.prefer2)
                }
            }
        }
    }

    // MARK: - Guided Completion Summary Strip

    private var completionStrip: some View {
        let w = session.workingSettings
        return VStack(spacing: 7) {
            HStack(spacing: 7) {
                Image(systemName: "checkmark.seal.fill")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(mintAccent)

                Text(isShowingBefore ? "Showing Original (Before)" : "Eye Exam Complete · Prescription Ready")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundStyle(isShowingBefore ? amberAccent : .white)
                    .lineLimit(1)

                Spacer(minLength: 4)
            }

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 5) {
                    prescriptionChip("Flip X", w.flipHorizontalTracking ? "On" : "Off")
                    prescriptionChip("Lock", String(format: "%.0f%%", w.centerLockStrength * 100.0))
                    prescriptionChip("Depth Z", String(format: "%+.0fmm", w.stageDepthOffsetMeters * 1000.0))
                    prescriptionChip("Pitch", String(format: "%+.1f°", w.cameraPitchOffsetDegrees))
                    if w.autoCenterSeated {
                        prescriptionChip("Trim X", String(format: "%+.0fmm", w.seatedTrimXMeters * 1000.0))
                    } else {
                        prescriptionChip("Off X", String(format: "%+.0fmm", w.cameraOffsetMeters.x * 1000.0))
                    }
                    prescriptionChip("Gain X", String(format: "%.2f×", w.parallaxGain))
                    prescriptionChip("Gain Y", String(format: "%.2f×", w.verticalParallaxGain))
                    prescriptionChip("Hinge", String(format: "%+.1f°", w.hingeAngleOffsetDegrees))
                    prescriptionChip("Mode", w.autoCenterSeated ? "Seated" : "Physical")
                    prescriptionChip("Room", backWallShortLabel(w.backWallMode))
                }
            }

            persistentActionFooter
        }
    }

    // MARK: - Persistent Compact Action Footer (Hold Before | Copy Diag | Save & Done)

    private var persistentActionFooter: some View {
        HStack(spacing: 6) {
            // Press-and-hold flips instantaneously to .original so the user feels the exact Before/After jump
            HStack(spacing: 4) {
                Image(systemName: "eye.trianglebadge.exclamationmark")
                    .font(.system(size: 10, weight: .semibold))
                Text(isShowingBefore ? "Before" : "Hold Before")
                    .font(.system(size: 10, weight: .bold))
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
            }
            .foregroundStyle(isShowingBefore ? .black : .white.opacity(0.92))
            .frame(maxWidth: .infinity)
            .frame(height: 34)
            .background(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill(isShowingBefore ? amberAccent : .white.opacity(0.14))
                    .overlay(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .stroke(.white.opacity(0.30), lineWidth: 1)
                    )
            )
            .contentShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { _ in
                        if session.activeLens != .original {
                            triggerLightHaptic()
                            appState.selectPhoropterLens(.original)
                        }
                    }
                    .onEnded { _ in
                        if session.activeLens == .original {
                            triggerLightHaptic()
                            appState.selectPhoropterLens(.lens1)
                        }
                    }
            )
            .accessibilityElement(children: .ignore)
            .accessibilityAddTraits(.isButton)
            .accessibilityLabel("Preview Before Settings")
            .accessibilityValue(isShowingBefore ? "Showing original settings" : "Showing tuned settings")
            .accessibilityHint("Hold to compare original settings, or activate to toggle preview")
            .accessibilityAction {
                let showOriginal = session.activeLens != .original
                triggerLightHaptic()
                appState.selectPhoropterLens(showOriginal ? .original : .lens1)
            }

            Button {
                let report = appState.currentFullEyeExamReport()
                UIPasteboard.general.string = report
                triggerLightHaptic()
                copiedDiagnostic = true
                Task { @MainActor in
                    try? await Task.sleep(nanoseconds: 1_800_000_000)
                    copiedDiagnostic = false
                }
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: copiedDiagnostic ? "checkmark" : "doc.on.doc")
                        .font(.system(size: 10, weight: .semibold))
                    Text(copiedDiagnostic ? "Copied!" : "Copy Diag")
                        .font(.system(size: 10, weight: .bold))
                        .lineLimit(1)
                }
                .foregroundStyle(copiedDiagnostic ? mintAccent : .white.opacity(0.92))
                .padding(.horizontal, 10)
                .frame(height: 34)
                .background(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .fill(.white.opacity(0.14))
                        .overlay(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .stroke(.white.opacity(0.30), lineWidth: 1)
                        )
                )
                .contentShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Copy Full Optical Diagnostic Report")
            .accessibilityValue(copiedDiagnostic ? "Copied" : "")

            Button {
                triggerMediumHaptic()
                appState.applyPhoropterAndDismiss()
            } label: {
                Text("Save & Done")
                    .font(.system(size: 11, weight: .bold))
                    .foregroundStyle(.black)
                    .frame(maxWidth: .infinity)
                    .frame(height: 34)
                    .background(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .fill(mintAccent)
                    )
                    .contentShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Save Prescription and Done")
            .accessibilityHint("Saves tuned optical settings and closes the Eye Exam")
        }
    }

    // MARK: - Reusable Dial & Pill Builders

    private func compactSliderControl(
        title: String,
        valueText: String,
        value: Binding<Double>,
        range: ClosedRange<Double>,
        step: Double,
        tint: Color
    ) -> some View {
        HStack(spacing: 6) {
            Text(title)
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(.white.opacity(0.88))
                .frame(width: 62, alignment: .leading)

            Slider(
                value: value,
                in: range,
                step: step,
                onEditingChanged: { editing in
                    if editing {
                        appState.beginPhoropterSliderEdit()
                    } else {
                        appState.endPhoropterSliderEdit()
                    }
                }
            )
                .tint(tint)
                .controlSize(.mini)
                .accessibilityLabel(title)
                .accessibilityValue(valueText)

            Text(valueText)
                .font(.system(size: 10, weight: .bold, design: .monospaced))
                .foregroundStyle(tint)
                .frame(width: 48, alignment: .trailing)
        }
        .frame(height: 26)
    }

    private func dialRow(
        title: String,
        valueText: String,
        value: Double,
        range: ClosedRange<Double>,
        step: Double,
        tint: Color,
        onChange: @escaping (Double) -> Void
    ) -> some View {
        VStack(spacing: 2) {
            HStack {
                Text(title)
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.white.opacity(0.88))
                Spacer()
                Text(valueText)
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundStyle(tint)
            }

            stepperSliderStrip(
                label: title,
                valueText: valueText,
                value: value,
                range: range,
                step: step,
                tint: tint,
                onChange: onChange
            )
        }
    }

    private func stepperSliderStrip(
        label: String,
        valueText: String,
        value: Double,
        range: ClosedRange<Double>,
        step: Double,
        tint: Color,
        onChange: @escaping (Double) -> Void
    ) -> some View {
        let clamped = min(max(value, range.lowerBound), range.upperBound)
        return HStack(spacing: 6) {
            Button {
                triggerLightHaptic()
                onChange(max(range.lowerBound, clamped - step))
            } label: {
                Image(systemName: "minus")
                    .font(.system(size: 9, weight: .bold))
                    .foregroundStyle(.white.opacity(0.92))
                    .frame(width: 24, height: 24)
                    .background(.white.opacity(0.12), in: Circle())
                    .overlay(Circle().stroke(.white.opacity(0.24), lineWidth: 0.8))
                    .frame(minWidth: 32, minHeight: 32)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Decrease \(label)")

            Slider(
                value: Binding(
                    get: { clamped },
                    set: { onChange($0) }
                ),
                in: range,
                step: step,
                onEditingChanged: { editing in
                    if editing {
                        appState.beginPhoropterSliderEdit()
                    } else {
                        appState.endPhoropterSliderEdit()
                    }
                }
            )
            .tint(tint)
            .controlSize(.mini)
            .accessibilityLabel(label)
            .accessibilityValue(valueText)

            Button {
                triggerLightHaptic()
                onChange(min(range.upperBound, clamped + step))
            } label: {
                Image(systemName: "plus")
                    .font(.system(size: 9, weight: .bold))
                    .foregroundStyle(.white.opacity(0.92))
                    .frame(width: 24, height: 24)
                    .background(.white.opacity(0.12), in: Circle())
                    .overlay(Circle().stroke(.white.opacity(0.24), lineWidth: 0.8))
                    .frame(minWidth: 32, minHeight: 32)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Increase \(label)")
        }
        .frame(height: 28)
    }

    private func labToggleChip(_ title: String, isOn: Bool, action: @escaping () -> Void) -> some View {
        Button {
            triggerLightHaptic()
            action()
        } label: {
            Text("\(title): \(isOn ? "On" : "Off")")
                .font(.system(size: 9, weight: .bold))
                .foregroundStyle(isOn ? .black : .white.opacity(0.90))
                .padding(.horizontal, 8)
                .frame(height: 24)
                .background(
                    Capsule()
                        .fill(isOn ? cyanAccent : .white.opacity(0.12))
                        .overlay(Capsule().stroke(isOn ? Color.clear : .white.opacity(0.26), lineWidth: 0.8))
                )
                .frame(minHeight: 32)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title)
        .accessibilityValue(isOn ? "On" : "Off")
        .accessibilityAddTraits(isOn ? .isSelected : [])
    }

    private func backdropChip(_ mode: BackWallMode, _ title: String, active: Bool) -> some View {
        Button {
            triggerLightHaptic()
            appState.setPhoropterBackWallMode(mode)
        } label: {
            Text(title)
                .font(.system(size: 9, weight: .bold))
                .foregroundStyle(active ? .black : .white.opacity(0.86))
                .padding(.horizontal, 7)
                .frame(height: 22)
                .background(Capsule().fill(active ? cyanAccent : Color.clear))
                .frame(minHeight: 32)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Backdrop \(title)")
        .accessibilityValue(active ? "Selected" : "Not selected")
        .accessibilityAddTraits(active ? .isSelected : [])
    }

    private func lensButton(
        number: String,
        label: String,
        isActive: Bool,
        accent: Color,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            HStack(spacing: 6) {
                Text(number)
                    .font(.system(size: 11, weight: .black, design: .monospaced))
                    .foregroundStyle(isActive ? .black : .white)
                    .frame(width: 19, height: 19)
                    .background(isActive ? .white : accent.opacity(0.42), in: Circle())

                Text(label)
                    .font(.system(size: 11, weight: .bold))
                    .foregroundStyle(isActive ? .white : .white.opacity(0.90))
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
            }
            .frame(maxWidth: .infinity)
            .frame(height: 34)
            .background(
                RoundedRectangle(cornerRadius: 11, style: .continuous)
                    .fill(isActive ? accent.opacity(0.45) : .white.opacity(0.10))
                    .overlay(
                        RoundedRectangle(cornerRadius: 11, style: .continuous)
                            .stroke(isActive ? accent : .white.opacity(0.30), lineWidth: isActive ? 1.8 : 1.0)
                    )
            )
            .contentShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Lens \(number): \(label)")
        .accessibilityValue(isActive ? "Active" : "Inactive")
        .accessibilityAddTraits(isActive ? .isSelected : [])
        .accessibilityHint("Previews Lens \(number) immediately")
    }

    private func choiceButton(title: String, tint: Color, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: 11, weight: .bold))
                .foregroundStyle(.white.opacity(0.96))
                .lineLimit(1)
                .minimumScaleFactor(0.82)
                .frame(maxWidth: .infinity)
                .frame(height: 34)
                .background(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .fill(tint.opacity(0.22))
                        .overlay(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .stroke(tint.opacity(0.56), lineWidth: 1)
                        )
                )
                .contentShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title)
        .accessibilityHint("Records your preference and advances the Eye Exam")
    }

    private func prescriptionChip(_ key: String, _ value: String) -> some View {
        HStack(spacing: 4) {
            Text(key)
                .font(.system(size: 9, weight: .medium))
                .foregroundStyle(.white.opacity(0.78))
            Text(value)
                .font(.system(size: 9, weight: .bold, design: .monospaced))
                .foregroundStyle(.cyan)
        }
        .padding(.horizontal, 7)
        .padding(.vertical, 3)
        .background(.white.opacity(0.10), in: Capsule())
        .accessibilityElement(children: .combine)
        .accessibilityLabel("\(key): \(value)")
    }

    // MARK: - Label & Haptic Helpers

    private func shortTabLabel(_ tab: EyeExamTab) -> String {
        switch tab {
        case .sway: return "Sway"
        case .lab: return "Lab"
        case .guided: return "A/B"
        }
    }

    private func shortObjectLabel(_ mode: StageMode) -> String {
        switch mode {
        case .mirror: return "Mirror"
        case .droid: return "Droid"
        case .calibration: return "Cube"
        case .stocks: return "Stocks"
        case .assets: return "Asset"
        }
    }

    private func presetShortLabel(_ preset: CalibrationPreset) -> String {
        switch preset {
        case .centerLocked: return "Center-Locked"
        case .glassPlane: return "Glass Plane"
        case .physicalRoom: return "Physical"
        case .resetDefaults: return "Defaults"
        }
    }

    private func stageShortTitle(_ stage: PhoropterStage) -> String {
        switch stage {
        case .flipX: return "L/R"
        case .centerLock: return "Lock"
        case .stageDepthZ: return "Depth"
        case .seatedMode: return "Mode"
        case .cameraPitch: return "Pitch"
        case .cameraOffsetX: return "Center"
        case .parallaxGain: return "3D"
        case .hingeOffset: return "Fold"
        case .backdropMode: return "Room"
        case .complete: return "Done"
        }
    }

    private func backWallShortLabel(_ mode: BackWallMode) -> String {
        switch mode {
        case .deepRoom: return "Deep"
        case .coplanar: return "Wall"
        case .vertical90: return "90°"
        }
    }

    private func triggerLightHaptic() {
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
    }

    private func triggerMediumHaptic() {
        UIImpactFeedbackGenerator(style: .medium).impactOccurred()
    }
}
