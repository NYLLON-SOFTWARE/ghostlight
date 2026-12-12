import SwiftUI
import UIKit

// MARK: - Right-Edge Frosted Vertical Zoom Slider Pill (Upright Half)

struct VerticalZoomSliderPill: View {
    @ObservedObject var appState: AppState

    private let minScale: Float = 0.55
    private let maxScale: Float = 1.45
    private let trackHeight: CGFloat = 136

    var body: some View {
        let fraction = CGFloat(min(max((appState.stageScale - minScale) / (maxScale - minScale), 0), 1))

        VStack(spacing: 6) {
            Image(systemName: "plus")
                .font(.system(size: 10, weight: .bold))
                .foregroundStyle(.white.opacity(0.78))

            GeometryReader { geo in
                let h = max(geo.size.height, 1)
                let thumbY = (1.0 - fraction) * (h - 18) + 9

                ZStack(alignment: .bottom) {
                    Capsule()
                        .fill(.white.opacity(0.16))
                        .frame(width: 4)
                        .frame(maxWidth: .infinity)

                    Capsule()
                        .fill(.white.opacity(0.86))
                        .frame(width: 4, height: max(6, fraction * h))
                        .frame(maxWidth: .infinity)

                    Circle()
                        .fill(.white)
                        .frame(width: 16, height: 16)
                        .shadow(color: .black.opacity(0.45), radius: 4, y: 1)
                        .position(x: geo.size.width * 0.5, y: thumbY)
                }
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { value in
                            let norm = 1.0 - min(max(value.location.y / h, 0), 1)
                            let targetScale = minScale + Float(norm) * (maxScale - minScale)
                            appState.setStageScale(targetScale)
                        }
                )
                .onTapGesture(count: 2) {
                    withAnimation(.spring(response: 0.28, dampingFraction: 0.82)) {
                        appState.setStageScale(1.0)
                    }
                }
            }
            .frame(width: 28, height: trackHeight)

            Image(systemName: "minus")
                .font(.system(size: 10, weight: .bold))
                .foregroundStyle(.white.opacity(0.86))
        }
        .padding(.vertical, 10)
        .padding(.horizontal, 5)
        .background(
            Capsule()
                .fill(.black.opacity(0.58))
                .overlay(
                    Capsule()
                        .fill(.white.opacity(0.10))
                )
                .overlay(
                    Capsule()
                        .stroke(.white.opacity(0.32), lineWidth: 1)
                )
        )
        .shadow(color: .black.opacity(0.45), radius: 10, y: 4)
        .contentShape(Capsule())
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Stage Zoom")
        .accessibilityValue(String(format: "%.0f percent", appState.stageScale * 100.0))
        .accessibilityHint("Drag vertically to zoom or double-tap to reset to 100 percent")
        .accessibilityAdjustableAction { direction in
            switch direction {
            case .increment:
                appState.setStageScale(appState.stageScale + 0.10)
            case .decrement:
                appState.setStageScale(appState.stageScale - 0.10)
            @unknown default:
                break
            }
        }
    }
}

// MARK: - Frosted Semicircular Turntable Arc (Floor Half Outer Rim)

private struct TurntableArcBandShape: Shape {
    let startDegrees: Double
    let endDegrees: Double
    let bandThickness: CGFloat

    func path(in rect: CGRect) -> Path {
        let radius = min(rect.width * 0.48, rect.height * 0.92)
        let center = CGPoint(x: rect.midX, y: rect.minY + 4)
        var arc = Path()
        arc.addArc(
            center: center,
            radius: max(radius - bandThickness * 0.5, 10),
            startAngle: .degrees(startDegrees),
            endAngle: .degrees(endDegrees),
            clockwise: false
        )
        return arc.strokedPath(StrokeStyle(lineWidth: bandThickness, lineCap: .round))
    }
}

struct FrostedTurntableArc: View {
    @ObservedObject var appState: AppState
    @State private var lastDragX: CGFloat?
    @State private var isDraggingArc: Bool = false

    private let startDeg: Double = 22
    private let endDeg: Double = 158
    private let bandThickness: CGFloat = 30

    var body: some View {
        let hitShape = TurntableArcBandShape(
            startDegrees: startDeg,
            endDegrees: endDeg,
            bandThickness: bandThickness + 14
        )

        GeometryReader { geo in
            let w = geo.size.width
            let h = geo.size.height
            let radius = min(w * 0.48, h * 0.92) - bandThickness * 0.5
            let center = CGPoint(x: w * 0.5, y: 4)
            let angleRad = Double(appState.turntableAngle)

            Canvas { ctx, _ in
                guard radius > 16 else { return }

                // Frosted glass semicircular band
                var baseArc = Path()
                baseArc.addArc(
                    center: center,
                    radius: radius,
                    startAngle: .degrees(startDeg),
                    endAngle: .degrees(endDeg),
                    clockwise: false
                )
                ctx.stroke(
                    baseArc,
                    with: .color(.black.opacity(0.42)),
                    style: StrokeStyle(lineWidth: bandThickness + 2, lineCap: .round)
                )
                ctx.stroke(
                    baseArc,
                    with: .color(.white.opacity(0.11)),
                    style: StrokeStyle(lineWidth: bandThickness, lineCap: .round)
                )

                // Crisp outer & inner frosted rim highlights
                var outerRim = Path()
                outerRim.addArc(
                    center: center,
                    radius: radius + bandThickness * 0.5,
                    startAngle: .degrees(startDeg),
                    endAngle: .degrees(endDeg),
                    clockwise: false
                )
                ctx.stroke(outerRim, with: .color(.white.opacity(0.24)), lineWidth: 1.0)

                var innerRim = Path()
                innerRim.addArc(
                    center: center,
                    radius: radius - bandThickness * 0.5,
                    startAngle: .degrees(startDeg),
                    endAngle: .degrees(endDeg),
                    clockwise: false
                )
                ctx.stroke(innerRim, with: .color(.white.opacity(0.14)), lineWidth: 0.8)

                // Rotating subtle radial degree ticks tied directly to `turntableAngle`
                let angleDeg = angleRad * 180.0 / Double.pi
                let tickStep = 10.0
                let offsetMod = angleDeg.truncatingRemainder(dividingBy: tickStep)

                var deg = startDeg + 4.0 + offsetMod
                while deg <= endDeg - 4.0 {
                    if deg >= startDeg + 3.0 && deg <= endDeg - 3.0 {
                        let rad = deg * Double.pi / 180.0
                        let worldTickIndex = Int(round((deg - angleDeg) / tickStep))
                        let isMajor = (worldTickIndex % 3 == 0)
                        let halfLen: CGFloat = isMajor ? 7.0 : 4.0
                        let p0 = CGPoint(
                            x: center.x + cos(rad) * (radius - halfLen),
                            y: center.y + sin(rad) * (radius - halfLen)
                        )
                        let p1 = CGPoint(
                            x: center.x + cos(rad) * (radius + halfLen),
                            y: center.y + sin(rad) * (radius + halfLen)
                        )
                        var tick = Path()
                        tick.move(to: p0)
                        tick.addLine(to: p1)
                        ctx.stroke(
                            tick,
                            with: .color(.white.opacity(isMajor ? 0.58 : 0.24)),
                            lineWidth: isMajor ? 1.5 : 1.0
                        )
                    }
                    deg += tickStep
                }

                // Luminous center notch at 90° (bottom apex of the arc)
                let apexRad = Double.pi * 0.5
                let n0 = CGPoint(x: center.x + cos(apexRad) * (radius - 9), y: center.y + sin(apexRad) * (radius - 9))
                let n1 = CGPoint(x: center.x + cos(apexRad) * (radius + 9), y: center.y + sin(apexRad) * (radius + 9))
                var notch = Path()
                notch.move(to: n0)
                notch.addLine(to: n1)
                ctx.stroke(
                    notch,
                    with: .color(Color(red: 0.34, green: 0.84, blue: 1.0).opacity(0.92)),
                    style: StrokeStyle(lineWidth: 2.6, lineCap: .round)
                )
            }
            .contentShape(hitShape)
            .gesture(
                DragGesture(minimumDistance: 2)
                    .onChanged { value in
                        if !isDraggingArc {
                            isDraggingArc = true
                            appState.beginTurntableDrag()
                        }
                        let currentX = value.location.x
                        if let prevX = lastDragX {
                            let dx = currentX - prevX
                            let sensitivity: Float = 0.0135
                            appState.adjustTurntable(deltaRadians: Float(dx) * sensitivity)
                        }
                        lastDragX = currentX
                    }
                    .onEnded { _ in
                        lastDragX = nil
                        if isDraggingArc {
                            isDraggingArc = false
                            appState.endTurntableDrag()
                        }
                    }
            )
            .onTapGesture(count: 2) {
                withAnimation(.spring(response: 0.30, dampingFraction: 0.80)) {
                    appState.resetTurntableAndScale()
                }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("360 Turntable Dial")
        .accessibilityValue(String(format: "%d degrees", Int((Double(appState.liveTurntableAngle) * 180.0 / Double.pi).rounded())))
        .accessibilityHint("Drag horizontally to rotate the 3D stage or double-tap to reset")
        .accessibilityAdjustableAction { direction in
            let stepRadians: Float = Float.pi / 12.0 // 15° increments
            switch direction {
            case .increment:
                appState.adjustTurntable(deltaRadians: stepRadians)
            case .decrement:
                appState.adjustTurntable(deltaRadians: -stepRadians)
            @unknown default:
                break
            }
        }
    }
}

// MARK: - Uncluttered Corner-Hugging Floor Controls

struct FloorControlBar: View {
    @ObservedObject var appState: AppState
    let onOpenDiagnostics: () -> Void
    let onOpenDrawer: () -> Void
    let onStartEyeExam: () -> Void
    var onImportMirrorAvatar: () -> Void = {}

    private static let scrubTimeFormatter: DateFormatter = {
        let df = DateFormatter()
        df.dateFormat = "MMM d · HH:mm"
        return df
    }()

    var body: some View {
        VStack(spacing: 8) {
            // Transient scrub readout or non-blocking status toast (zero permanent slab)
            if let bar = appState.scrubbedBar {
                scrubToast(bar: bar)
            } else if let status = appState.trackingStatusMessage {
                Text(status)
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(Color(red: 1.0, green: 0.80, blue: 0.34))
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
                    .background(frostedCapsuleFill)
            }

            // Compact Holo Mirror controls (Import .glb, Neutral Calibrate, Reset Bust, Tracking Source)
            if appState.stageMode == .mirror {
                mirrorControlStrip
            }

            // Bottom corner-hugging controls ONLY (wide open center for the 3D sculpture & turntable arc)
            HStack(alignment: .center, spacing: 5) {
                // Bottom-left cluster: Diagnostics gear + 1-tap Eye Exam + Solid/Holo + Live/Searching/Manual
                HStack(spacing: 4) {
                    Button(action: onOpenDiagnostics) {
                        Image(systemName: "slider.horizontal.3")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(.white.opacity(0.94))
                            .frame(width: 36, height: 36)
                            .background(frostedCircleFill)
                            .contentShape(Circle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Diagnostics and Calibration")

                    Button(action: onStartEyeExam) {
                        HStack(spacing: 4) {
                            Image(systemName: "eyeglasses")
                                .font(.system(size: 11, weight: .bold))
                            ViewThatFits(in: .horizontal) {
                                Text("Eye Exam")
                                    .font(.system(size: 11, weight: .bold))
                                    .fixedSize()
                                Text("Exam")
                                    .font(.system(size: 11, weight: .bold))
                                    .fixedSize()
                            }
                        }
                        .foregroundStyle(Color(red: 0.42, green: 0.95, blue: 1.0))
                        .padding(.horizontal, 9)
                        .frame(height: 36)
                        .background(
                            Capsule()
                                .fill(.black.opacity(0.64))
                                .overlay(Capsule().fill(Color(red: 0.13, green: 0.45, blue: 1.0).opacity(0.26)))
                                .overlay(Capsule().stroke(Color(red: 0.40, green: 0.92, blue: 1.0).opacity(0.65), lineWidth: 1))
                                .shadow(color: .black.opacity(0.45), radius: 8, y: 3)
                        )
                        .contentShape(Capsule())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Start Optometrist Eye Exam")
                    .accessibilityHint("Opens the guided A B calibration strip")

                    Button {
                        appState.toggleLook()
                    } label: {
                        HStack(spacing: 3) {
                            Image(systemName: appState.look == .hologram ? "sparkles" : "cube.fill")
                                .font(.system(size: 10, weight: .semibold))
                            Text(appState.look == .hologram ? "Holo" : "Solid")
                                .font(.system(size: 11, weight: .semibold))
                                .lineLimit(1)
                        }
                        .foregroundStyle(appState.look == .hologram ? Color(red: 0.42, green: 0.95, blue: 1.0) : .white)
                        .padding(.horizontal, 8)
                        .frame(height: 36)
                        .background(frostedCapsuleFill)
                        .contentShape(Capsule())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Stage Appearance")
                    .accessibilityValue(appState.look == .hologram ? "Hologram" : "Solid")
                    .accessibilityHint("Switches between Solid and Hologram looks")

                    Button {
                        appState.toggleTrackingMode()
                    } label: {
                        HStack(spacing: 4) {
                            Circle()
                                .fill(trackingIndicatorColor)
                                .frame(width: 7, height: 7)
                            Text(trackingButtonLabel)
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(.white.opacity(0.95))
                                .lineLimit(1)
                        }
                        .padding(.horizontal, 8)
                        .frame(height: 36)
                        .background(frostedCapsuleFill)
                        .contentShape(Capsule())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Eye Tracking Mode")
                    .accessibilityValue(trackingButtonLabel)
                    .accessibilityHint("Switches between Live camera tracking and Manual viewpoint")

                    if appState.trackingMode == .live {
                        Button {
                            UIImpactFeedbackGenerator(style: .light).impactOccurred()
                            appState.recenterNow()
                        } label: {
                            ViewThatFits(in: .horizontal) {
                                HStack(spacing: 4) {
                                    Image(systemName: "scope")
                                        .font(.system(size: 11, weight: .bold))
                                    Text("Center")
                                        .font(.system(size: 11, weight: .semibold))
                                        .fixedSize()
                                }
                                .foregroundStyle(.white.opacity(0.95))
                                .padding(.horizontal, 9)
                                .frame(height: 36)
                                .background(frostedCapsuleFill)
                                .contentShape(Capsule())

                                Image(systemName: "scope")
                                    .font(.system(size: 13, weight: .semibold))
                                    .foregroundStyle(.white.opacity(0.95))
                                    .frame(width: 36, height: 36)
                                    .background(frostedCircleFill)
                                    .contentShape(Circle())
                            }
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Recenter Viewpoint")
                        .accessibilityHint("Locks your current seated position as dead center")
                    }
                }

                Spacer(minLength: 4)

                // Bottom-right cluster: 1-tap Mirror + Droid/Stocks quick toggles + Active Stage/Drawer pill
                HStack(spacing: 4) {
                    Button {
                        appState.setStageMode(appState.stageMode == .mirror ? .stocks : .mirror)
                    } label: {
                        let isMirrorActive = (appState.stageMode == .mirror)
                        ViewThatFits(in: .horizontal) {
                            HStack(spacing: 3) {
                                Image(systemName: "person.fill.viewfinder")
                                    .font(.system(size: 10, weight: .semibold))
                                Text("Mirror")
                                    .font(.system(size: 11, weight: .semibold))
                                    .fixedSize()
                            }
                            .foregroundStyle(
                                isMirrorActive
                                    ? Color(red: 0.42, green: 0.95, blue: 1.0)
                                    : .white.opacity(0.92)
                            )
                            .padding(.horizontal, 9)
                            .frame(height: 36)
                            .background(isMirrorActive ? AnyView(cyanAccentCapsuleFill) : AnyView(frostedCapsuleFill))
                            .contentShape(Capsule())

                            Image(systemName: "person.fill.viewfinder")
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundStyle(
                                    isMirrorActive
                                        ? Color(red: 0.42, green: 0.95, blue: 1.0)
                                        : .white.opacity(0.92)
                                )
                                .frame(width: 36, height: 36)
                                .background(isMirrorActive ? AnyView(cyanAccentCircleFill) : AnyView(frostedCircleFill))
                                .contentShape(Circle())
                        }
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(appState.stageMode == .mirror ? "Switch from Holo Mirror to Holo Stocks" : "Switch to Holo Mirror")
                    .accessibilityValue(appState.stageMode == .mirror ? "Active" : "Inactive")

                    Button {
                        appState.setStageMode(appState.stageMode == .droid ? .stocks : .droid)
                    } label: {
                        let tint = appState.stageMode == .droid
                            ? Color(red: 0.16, green: 0.92, blue: 0.72)
                            : Color(red: 0.38, green: 0.72, blue: 1.0)
                        let symbol = appState.stageMode == .droid ? "chart.bar.fill" : "cpu.fill"
                        let title = appState.stageMode == .droid ? "Stocks" : "Droid"
                        ViewThatFits(in: .horizontal) {
                            HStack(spacing: 3) {
                                Image(systemName: symbol)
                                    .font(.system(size: 10, weight: .semibold))
                                Text(title)
                                    .font(.system(size: 11, weight: .semibold))
                                    .fixedSize()
                            }
                            .foregroundStyle(tint)
                            .padding(.horizontal, 9)
                            .frame(height: 36)
                            .background(frostedCapsuleFill)
                            .contentShape(Capsule())

                            Image(systemName: symbol)
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundStyle(tint)
                                .frame(width: 36, height: 36)
                                .background(frostedCircleFill)
                                .contentShape(Circle())
                        }
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(appState.stageMode == .droid ? "Switch to Holo Stocks" : "Switch to Holo Droid")

                    Button(action: onOpenDrawer) {
                        HStack(spacing: 4) {
                            Circle()
                                .fill(modePillDotColor)
                                .frame(width: 6, height: 6)
                            Text(activeContextLabel)
                                .font(.system(size: 11, weight: .bold, design: .monospaced))
                                .foregroundStyle(.white.opacity(0.94))
                                .lineLimit(1)
                            Image(systemName: "square.3.layers.3d.top.filled")
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundStyle(.white.opacity(0.74))
                        }
                        .padding(.horizontal, 9)
                        .frame(height: 36)
                        .background(frostedCapsuleFill)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Tickers, Chart Style & 3D Models")
                }
            }
            .padding(.horizontal, 10)
        }
    }

    private func scrubToast(bar: OHLCVBar) -> some View {
        HStack(spacing: 8) {
            Text(appState.selectedSymbol)
                .font(.system(size: 11, weight: .bold, design: .monospaced))
                .foregroundStyle(Color(red: 0.36, green: 0.94, blue: 1.0))
            Text(Self.scrubTimeFormatter.string(from: bar.timestamp))
                .font(.system(size: 10, weight: .medium, design: .monospaced))
                .foregroundStyle(.white.opacity(0.84))
            ohlcLabel("O", bar.open)
            ohlcLabel("H", bar.high)
            ohlcLabel("L", bar.low)
            ohlcLabel("C", bar.close)
            Button {
                appState.clearScrub()
            } label: {
                Image(systemName: "xmark.circle.fill")
                    .font(.system(size: 14))
                    .foregroundStyle(.white.opacity(0.82))
                    .frame(minWidth: 28, minHeight: 28)
                    .contentShape(Circle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Clear Scrub Selection")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(frostedCapsuleFill)
    }

    private func ohlcLabel(_ prefix: String, _ value: Double) -> some View {
        let formatted = value >= 1000 ? String(format: "%.0f", value) : String(format: "%.2f", value)
        return Text("\(prefix) \(formatted)")
            .font(.system(size: 10, weight: .semibold, design: .monospaced))
            .foregroundStyle(.white.opacity(0.92))
    }

    private var mirrorControlStrip: some View {
        HStack(spacing: 6) {
            // Subtle tracking source indicator (ARKit / Vision / Demo)
            HStack(spacing: 5) {
                Circle()
                    .fill(mirrorSourceIndicatorColor)
                    .frame(width: 7, height: 7)
                Text(mirrorSourceShortLabel)
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .foregroundStyle(.white.opacity(0.95))
                    .fixedSize()
            }
            .padding(.horizontal, 9)
            .frame(height: 34)
            .background(frostedCapsuleFill)
            .accessibilityElement(children: .combine)
            .accessibilityLabel("Mirror Tracking Source")
            .accessibilityValue(mirrorSourceAccessibilityLabel)

            // Import .glb / .gltf rigged avatar
            Button(action: onImportMirrorAvatar) {
                HStack(spacing: 4) {
                    if appState.isImportingMirrorAvatar {
                        ProgressView()
                            .controlSize(.mini)
                            .tint(Color(red: 0.42, green: 0.95, blue: 1.0))
                    } else {
                        Image(systemName: "square.and.arrow.down")
                            .font(.system(size: 11, weight: .bold))
                    }
                    Text(appState.isImportingMirrorAvatar ? "Loading…" : "Import .glb")
                        .font(.system(size: 11, weight: .bold))
                        .fixedSize()
                }
                .foregroundStyle(Color(red: 0.42, green: 0.95, blue: 1.0))
                .padding(.horizontal, 10)
                .frame(height: 34)
                .background(cyanAccentCapsuleFill)
                .contentShape(Capsule())
            }
            .buttonStyle(.plain)
            .disabled(appState.isImportingMirrorAvatar)
            .accessibilityLabel("Import GLB Avatar")
            .accessibilityHint("Select a rigged GLB or glTF avatar to project on the Holo Mirror stage")

            // 1-second neutral baseline calibration with live feedback (tap again while calibrating to cancel)
            Button {
                UIImpactFeedbackGenerator(style: .light).impactOccurred()
                if appState.isCalibratingMirrorNeutral {
                    appState.cancelMirrorNeutralCalibration()
                } else {
                    appState.calibrateMirrorNeutral()
                }
            } label: {
                HStack(spacing: 4) {
                    if appState.isCalibratingMirrorNeutral {
                        ProgressView()
                            .controlSize(.mini)
                            .tint(Color(red: 0.42, green: 0.95, blue: 1.0))
                        Text("Calibrating…")
                            .font(.system(size: 11, weight: .semibold))
                            .fixedSize()
                    } else if appState.hasMirrorNeutralCalibration {
                        Image(systemName: "checkmark.circle.fill")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(Color(red: 0.36, green: 0.94, blue: 0.72))
                        Text("Calibrate")
                            .font(.system(size: 11, weight: .semibold))
                            .fixedSize()
                    } else {
                        Image(systemName: "face.smiling")
                            .font(.system(size: 11, weight: .semibold))
                        Text("Calibrate")
                            .font(.system(size: 11, weight: .semibold))
                            .fixedSize()
                    }
                }
                .foregroundStyle(
                    appState.isCalibratingMirrorNeutral
                        ? Color(red: 0.42, green: 0.95, blue: 1.0)
                        : .white.opacity(0.95)
                )
                .padding(.horizontal, 10)
                .frame(height: 34)
                .background(appState.isCalibratingMirrorNeutral ? AnyView(cyanAccentCapsuleFill) : AnyView(frostedCapsuleFill))
                .contentShape(Capsule())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Calibrate Neutral Expression")
            .accessibilityValue(mirrorCalibrationAccessibilityValue)
            .accessibilityHint("Captures a 1-second neutral facial baseline for live Holo Mirror tracking")

            // Reset to built-in bust (only visible when a custom .glb avatar is loaded)
            if appState.mirrorHasCustomAvatar {
                Button {
                    UIImpactFeedbackGenerator(style: .light).impactOccurred()
                    appState.resetMirrorToBuiltInBust()
                } label: {
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 4) {
                            Image(systemName: "arrow.counterclockwise")
                                .font(.system(size: 10, weight: .bold))
                            Text("Reset Bust")
                                .font(.system(size: 11, weight: .semibold))
                                .fixedSize()
                        }
                        .foregroundStyle(.white.opacity(0.95))
                        .padding(.horizontal, 9)
                        .frame(height: 34)
                        .background(frostedCapsuleFill)
                        .contentShape(Capsule())

                        HStack(spacing: 3) {
                            Image(systemName: "arrow.counterclockwise")
                                .font(.system(size: 10, weight: .bold))
                            Text("Reset")
                                .font(.system(size: 11, weight: .semibold))
                                .fixedSize()
                        }
                        .foregroundStyle(.white.opacity(0.95))
                        .padding(.horizontal, 8)
                        .frame(height: 34)
                        .background(frostedCapsuleFill)
                        .contentShape(Capsule())
                    }
                }
                .buttonStyle(.plain)
                .disabled(appState.isImportingMirrorAvatar)
                .accessibilityLabel("Reset to Built-In Holo Bust")
                .accessibilityHint("Restores the default sculpted holographic bust")
            }
        }
        .padding(.horizontal, 10)
    }

    private var mirrorSourceShortLabel: String {
        switch appState.mirrorTrackingSource {
        case .arkitTrueDepth:
            return "ARKit"
        case .visionLandmarks:
            return "Vision"
        case .demoProcedural:
            return "Demo"
        case .idle:
            return appState.isMirrorUsingLiveTracking ? "Searching" : "Demo"
        }
    }

    private var mirrorSourceAccessibilityLabel: String {
        switch appState.mirrorTrackingSource {
        case .arkitTrueDepth:
            return "ARKit TrueDepth"
        case .visionLandmarks:
            return "Vision Landmarks"
        case .demoProcedural:
            return "Procedural Demo"
        case .idle:
            return appState.isMirrorUsingLiveTracking ? "Searching for face" : "Procedural Demo"
        }
    }

    private var mirrorSourceIndicatorColor: Color {
        switch appState.mirrorTrackingSource {
        case .arkitTrueDepth:
            return .green
        case .visionLandmarks:
            return Color(red: 0.42, green: 0.95, blue: 1.0)
        case .demoProcedural:
            return Color(red: 0.42, green: 0.78, blue: 1.0)
        case .idle:
            return appState.isMirrorUsingLiveTracking
                ? Color(red: 1.0, green: 0.76, blue: 0.22)
                : Color(red: 0.42, green: 0.78, blue: 1.0)
        }
    }

    private var mirrorCalibrationAccessibilityValue: String {
        if appState.isCalibratingMirrorNeutral {
            return String(format: "Calibrating %d percent", Int((appState.mirrorCalibrationProgress * 100.0).rounded()))
        }
        return appState.hasMirrorNeutralCalibration ? "Calibrated" : "Not calibrated"
    }

    private var cyanAccentCapsuleFill: some View {
        Capsule()
            .fill(.black.opacity(0.64))
            .overlay(Capsule().fill(Color(red: 0.13, green: 0.45, blue: 1.0).opacity(0.26)))
            .overlay(Capsule().stroke(Color(red: 0.40, green: 0.92, blue: 1.0).opacity(0.65), lineWidth: 1))
            .shadow(color: .black.opacity(0.45), radius: 8, y: 3)
    }

    private var cyanAccentCircleFill: some View {
        Circle()
            .fill(.black.opacity(0.64))
            .overlay(Circle().fill(Color(red: 0.13, green: 0.45, blue: 1.0).opacity(0.26)))
            .overlay(Circle().stroke(Color(red: 0.40, green: 0.92, blue: 1.0).opacity(0.65), lineWidth: 1))
            .shadow(color: .black.opacity(0.45), radius: 8, y: 3)
    }

    private var frostedCircleFill: some View {
        Circle()
            .fill(.black.opacity(0.60))
            .overlay(Circle().fill(.white.opacity(0.10)))
            .overlay(Circle().stroke(.white.opacity(0.32), lineWidth: 1))
            .shadow(color: .black.opacity(0.45), radius: 8, y: 3)
    }

    private var frostedCapsuleFill: some View {
        Capsule()
            .fill(.black.opacity(0.60))
            .overlay(Capsule().fill(.white.opacity(0.10)))
            .overlay(Capsule().stroke(.white.opacity(0.30), lineWidth: 1))
            .shadow(color: .black.opacity(0.45), radius: 8, y: 3)
    }

    private var activeContextLabel: String {
        switch appState.stageMode {
        case .stocks:
            let sym = appState.selectedSymbol == "BTC-USD" ? "BTC" : appState.selectedSymbol
            return "\(sym) · \(appState.selectedTimeframe.rawValue)"
        case .droid:
            return "Droid"
        case .mirror:
            return appState.mirrorHasCustomAvatar
                ? String(appState.mirrorAvatarName.prefix(10))
                : "Mirror"
        case .calibration:
            return "Cube"
        case .assets:
            if let active = appState.activeImportedContent {
                return String(active.title.prefix(10))
            }
            return "3D Model"
        }
    }

    private var modePillDotColor: Color {
        switch appState.stageMode {
        case .stocks:
            return appState.activeSeries.isPositive
                ? Color(red: 0.06, green: 0.85, blue: 0.55)
                : Color(red: 1.0, green: 0.27, blue: 0.34)
        case .droid:
            return Color(red: 0.13, green: 0.39, blue: 1.0)
        case .mirror:
            return Color(red: 0.36, green: 0.92, blue: 1.0)
        case .calibration:
            return Color(red: 1.0, green: 0.80, blue: 0.28)
        case .assets:
            return Color(red: 0.28, green: 0.78, blue: 1.0)
        }
    }

    private var trackingButtonLabel: String {
        if appState.trackingMode == .live {
            return appState.telemetry.isFaceTracked ? "Live" : "Searching"
        }
        return "Manual"
    }

    private var trackingIndicatorColor: Color {
        if appState.trackingMode == .live {
            return appState.telemetry.isFaceTracked ? .green : Color(red: 1.0, green: 0.76, blue: 0.22)
        }
        if appState.cameraAccessDenied {
            return .orange
        }
        return Color(red: 0.28, green: 0.68, blue: 1.0)
    }
}

// MARK: - Clean Bottom Drawer Sheet (Tickers, Chart Style, Calibration & 3D Assets)

struct MarketAndModelsSheet: View {
    @ObservedObject var appState: AppState
    let onOpenFileImporter: () -> Void
    var onOpenMirrorImporter: (() -> Void)? = nil
    @Environment(\.dismiss) private var dismiss

    private enum ChartStyleChoice: String, CaseIterable, Identifiable {
        case monolith = "Monolith"
        case candles = "Candles"
        case compare = "Compare"
        var id: String { rawValue }
    }

    private var currentChartStyle: ChartStyleChoice {
        if appState.compareMode { return .compare }
        if appState.showCandlesticks { return .candles }
        return .monolith
    }

    var body: some View {
        NavigationStack {
            List {
                // 1. Stage Mode
                Section("Stage Mode") {
                    Picker("Mode", selection: Binding(
                        get: { appState.stageMode },
                        set: { appState.setStageMode($0) }
                    )) {
                        ForEach(StageMode.allCases) { mode in
                            Text(mode == .calibration ? "Calib" : mode.rawValue)
                                .accessibilityLabel(mode.rawValue)
                                .tag(mode)
                        }
                    }
                    .pickerStyle(.segmented)
                    .listRowBackground(Color.white.opacity(0.05))
                }

                // 2. Holo Stocks Market Controls
                if appState.stageMode == .stocks {
                    Section("Ticker") {
                        LazyVGrid(columns: [GridItem(.adaptive(minimum: 74), spacing: 8)], spacing: 8) {
                            ForEach(MarketSymbolCatalog.defaultSymbols, id: \.self) { symbol in
                                let isSelected = appState.selectedSymbol == symbol
                                Button {
                                    appState.selectSymbol(symbol)
                                } label: {
                                    Text(symbol == "BTC-USD" ? "BTC" : symbol)
                                        .font(.system(size: 13, weight: .bold, design: .monospaced))
                                        .foregroundStyle(isSelected ? .black : .white)
                                        .frame(maxWidth: .infinity)
                                        .padding(.vertical, 9)
                                        .background(
                                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                                .fill(isSelected ? Color(red: 0.20, green: 0.86, blue: 1.0) : Color.white.opacity(0.10))
                                        )
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        .listRowBackground(Color.clear)
                        .listRowInsets(EdgeInsets(top: 4, leading: 16, bottom: 4, trailing: 16))
                    }

                    Section("Timeframe & 3D Style") {
                        Picker("Timeframe", selection: Binding(
                            get: { appState.selectedTimeframe },
                            set: { appState.selectTimeframe($0) }
                        )) {
                            ForEach(Timeframe.allCases) { tf in
                                Text(tf.rawValue).tag(tf)
                            }
                        }
                        .pickerStyle(.segmented)

                        Picker("3D Style", selection: Binding(
                            get: { currentChartStyle },
                            set: { style in
                                switch style {
                                case .monolith:
                                    if appState.compareMode { appState.toggleCompareMode() }
                                    if appState.showCandlesticks { appState.toggleCandlesticks() }
                                case .candles:
                                    if appState.compareMode { appState.toggleCompareMode() }
                                    if !appState.showCandlesticks { appState.toggleCandlesticks() }
                                case .compare:
                                    if !appState.compareMode { appState.toggleCompareMode() }
                                }
                            }
                        )) {
                            ForEach(ChartStyleChoice.allCases) { style in
                                Text(style.rawValue).tag(style)
                            }
                        }
                        .pickerStyle(.segmented)

                        HStack {
                            Text("Feed")
                            Spacer()
                            HStack(spacing: 6) {
                                Circle()
                                    .fill(appState.activeSeries.isLive ? Color.green : Color.cyan)
                                    .frame(width: 7, height: 7)
                                Text("\(appState.activeSeries.formattedPrice()) \(appState.activeSeries.formattedChangePercent) · \(appState.activeSeries.sourceLabel)")
                                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                    .foregroundStyle(.secondary)
                            }
                        }

                        if appState.trackingMode == .manual {
                            Toggle("Floor Drag Scrubs Chart (Manual)", isOn: Binding(
                                get: { appState.manualFloorScrubEnabled },
                                set: { _ in appState.toggleManualFloorScrub() }
                            ))
                        }
                    }
                }

                // 3. Holo Droid Benchmark Info
                if appState.stageMode == .droid {
                    Section("Holo Droid Benchmark (64 mm)") {
                        Text("Articulated ceramic-white & electric cobalt-blue astromech benchmark planted strictly at y = 0 for A/B 3D parallax, shadow, and crease alignment comparison.")
                            .font(.system(size: 12))
                            .foregroundStyle(.secondary)

                        Button {
                            appState.setStageMode(.stocks)
                            dismiss()
                        } label: {
                            Label("Switch Back to Holo Stocks", systemImage: "chart.bar.fill")
                                .fontWeight(.semibold)
                                .foregroundStyle(Color(red: 0.06, green: 0.85, blue: 0.55))
                        }
                    }
                }

                // 3b. Holo Mirror Avatar Controls
                if appState.stageMode == .mirror {
                    Section("Holo Mirror Avatar") {
                        HStack {
                            Text("Active Avatar")
                            Spacer()
                            Text(appState.mirrorAvatarName)
                                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                                .foregroundStyle(.cyan)
                                .lineLimit(1)
                        }

                        HStack {
                            Text("Rig / Morphs")
                            Spacer()
                            Text("\(appState.mirrorJointCount) joints · \(appState.mirrorMorphTargetCount) ARKit morphs")
                                .font(.system(size: 11, weight: .medium, design: .monospaced))
                                .foregroundStyle(.secondary)
                        }

                        Button {
                            dismiss()
                            DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
                                (onOpenMirrorImporter ?? onOpenFileImporter)()
                            }
                        } label: {
                            Label("Import Rigged Avatar (.glb / .gltf)", systemImage: "square.and.arrow.down")
                                .fontWeight(.semibold)
                                .foregroundStyle(Color(red: 0.24, green: 0.88, blue: 1.0))
                        }
                        .disabled(appState.isImportingMirrorAvatar)

                        Button {
                            if appState.isCalibratingMirrorNeutral {
                                appState.cancelMirrorNeutralCalibration()
                            } else {
                                appState.calibrateMirrorNeutral()
                            }
                        } label: {
                            Label(
                                appState.isCalibratingMirrorNeutral
                                    ? "Cancel Neutral Calibration"
                                    : "Calibrate Neutral Expression (1s)",
                                systemImage: appState.isCalibratingMirrorNeutral ? "xmark.circle" : "face.smiling"
                            )
                        }

                        if appState.hasMirrorNeutralCalibration {
                            Button {
                                appState.resetMirrorNeutralCalibration()
                            } label: {
                                Label("Clear Neutral Calibration", systemImage: "xmark.circle")
                            }
                        }

                        if appState.mirrorHasCustomAvatar {
                            Button {
                                appState.resetMirrorToBuiltInBust()
                            } label: {
                                Label("Reset to Built-In Holo Bust", systemImage: "arrow.counterclockwise")
                            }
                            .disabled(appState.isImportingMirrorAvatar)
                        }

                        Toggle("Procedural Demo Expressions", isOn: $appState.mirrorDemoModeEnabled)
                    }
                }

                // 4. Calibration Quick Actions
                if appState.stageMode == .calibration {
                    Section("Physical Calibration") {
                        Toggle("Pencil-Tip 3D Crosshair", isOn: Binding(
                            get: { appState.calibrationStore.settings.showPencilTarget },
                            set: { appState.calibrationStore.settings.showPencilTarget = $0 }
                        ))

                        if appState.trackingMode == .manual {
                            Button {
                                appState.resetManualViewpoint()
                            } label: {
                                Label("Reset Manual Eye Viewpoint", systemImage: "arrow.counterclockwise")
                            }
                        }
                    }
                }

                // 4. 3D Assets Library & Importer
                Section("3D Assets (.usdz / .glb / .obj / .stl / Folder)") {
                    Button {
                        dismiss()
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
                            onOpenFileImporter()
                        }
                    } label: {
                        Label("Import 3D Model or Folder", systemImage: "plus.circle.fill")
                            .fontWeight(.semibold)
                            .foregroundStyle(Color(red: 0.24, green: 0.88, blue: 1.0))
                    }

                    if appState.assetLibrary.records.isEmpty {
                        Text("Import .usdz, .glb, .gltf, .obj (+ .mtl/textures), .stl, .ply, or .abc models to place them on the 3D stage.")
                            .font(.system(size: 12))
                            .foregroundStyle(.secondary)
                    } else {
                        ForEach(appState.assetLibrary.records) { record in
                            let isSelected = appState.stageMode == .assets && appState.selectedAssetRecordID == record.id
                            Button {
                                appState.setStageMode(.assets)
                                appState.selectImportedAsset(record)
                                dismiss()
                            } label: {
                                HStack {
                                    Image(systemName: isSelected ? "checkmark.circle.fill" : "cube.fill")
                                        .foregroundStyle(isSelected ? .cyan : .secondary)
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(record.name)
                                            .foregroundStyle(.white)
                                        Text("\(record.fileExtension.uppercased()) · \(record.triangleCount) tris")
                                            .font(.system(size: 11, design: .monospaced))
                                            .foregroundStyle(.secondary)
                                    }
                                }
                            }
                            .swipeActions(edge: .trailing) {
                                Button(role: .destructive) {
                                    appState.deleteImportedAsset(record)
                                } label: {
                                    Label("Delete", systemImage: "trash")
                                }
                            }
                        }
                    }
                }

                // 5. Turntable & Scale Reset
                Section("Stage Framing") {
                    Toggle("Auto-Rotate 3D Stage", isOn: $appState.isAutoRotateEnabled)

                    let deg = Int((Double(appState.liveTurntableAngle) * 180.0 / Double.pi).rounded())
                    HStack {
                        Text("Turntable / Zoom")
                        Spacer()
                        Text(String(format: "%d° · %.2f×", deg, appState.stageScale))
                            .font(.system(size: 12, weight: .semibold, design: .monospaced))
                            .foregroundStyle(.cyan)
                    }

                    if appState.canSaveFraming {
                        Button {
                            appState.saveFraming()
                        } label: {
                            Label(appState.savedFraming == nil ? "Save Framing" : "Replace Saved Framing",
                                  systemImage: "bookmark")
                        }
                        if let framing = appState.savedFraming {
                            Button {
                                appState.restoreFraming()
                            } label: {
                                HStack {
                                    Label("Restore Framing", systemImage: "arrow.uturn.backward")
                                    Spacer()
                                    Text(String(format: "%.0f° · %.2f×", framing.angle * 180 / .pi, framing.scale))
                                        .monospacedDigit()
                                }
                            }
                            .accessibilityHint("Restores this stage’s angle and zoom and stops auto-rotation")
                        }
                    }

                    Button {
                        appState.resetTurntableAndScale()
                    } label: {
                        Label("Reset Angle (0°) & Zoom (1.0×)", systemImage: "arrow.counterclockwise.circle")
                    }
                }
            }
            .scrollContentBackground(.hidden)
            .background(Color(red: 0.04, green: 0.05, blue: 0.08))
            .navigationTitle("Ghostlight Stage")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Done") { dismiss() }
                        .fontWeight(.semibold)
                }
            }
        }
        .preferredColorScheme(.dark)
        .presentationDetents([.medium, .large])
        .presentationBackground(.ultraThinMaterial)
    }
}
