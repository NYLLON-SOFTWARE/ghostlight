import SwiftUI
import UIKit
import simd

struct DiagnosticsSheet: View {
    @ObservedObject var appState: AppState
    @Environment(\.dismiss) private var dismiss

    @State private var copiedFeedback: Bool = false
    @State private var copiedPrescriptionFeedback: Bool = false

    private var settings: Binding<CalibrationSettings> {
        Binding(
            get: { appState.calibrationStore.settings },
            set: { appState.calibrationStore.settings = $0 }
        )
    }

    var body: some View {
        NavigationStack {
            Form {
                eyeExamBannerSection
                telemetrySection
                faceTrackingDebugSection
                eyeAndTrackingSection
                physicalCalibrationSection
                manualFilmingSection
                marketFeedSection
                actionsSection
            }
            .scrollContentBackground(.hidden)
            .background(Color(red: 0.04, green: 0.05, blue: 0.08))
            .navigationTitle("Diagnostics & Calibration")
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

    // MARK: - 0. Optometrist A/B Eye Exam Launcher

    private var eyeExamBannerSection: some View {
        Section {
            Button {
                dismiss()
                Task { @MainActor in
                    try? await Task.sleep(nanoseconds: 120_000_000)
                    appState.startEyeExam()
                }
            } label: {
                HStack(spacing: 12) {
                    Image(systemName: "eyeglasses")
                        .font(.system(size: 20, weight: .bold))
                        .foregroundStyle(.black)
                        .frame(width: 38, height: 38)
                        .background(Color(red: 0.28, green: 0.90, blue: 1.0), in: RoundedRectangle(cornerRadius: 10, style: .continuous))

                    VStack(alignment: .leading, spacing: 2) {
                        Text("Run Optometrist Eye Exam (1 or 2?)")
                            .font(.system(size: 14, weight: .bold))
                            .foregroundStyle(.white)
                        Text("40-second A/B lens test tunes pitch, parallax & room depth")
                            .font(.system(size: 11))
                            .foregroundStyle(.white.opacity(0.85))
                    }

                    Spacer(minLength: 4)

                    Image(systemName: "chevron.right")
                        .font(.system(size: 12, weight: .bold))
                        .foregroundStyle(Color(red: 0.28, green: 0.90, blue: 1.0))
                }
                .padding(.vertical, 4)
            }
            .accessibilityLabel("Run Optometrist Eye Exam")
            .accessibilityHint("Starts a 40-second guided A B lens calibration")
            .listRowBackground(Color(red: 0.08, green: 0.20, blue: 0.36).opacity(0.84))
        }
    }

    // MARK: - 1. Live Telemetry

    private var telemetrySection: some View {
        Section("Live Telemetry") {
            let t = appState.telemetry
            LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                metricTile("Camera FPS", String(format: "%.1f", t.cameraFPS))
                metricTile("Display FPS", String(format: "%.1f", t.displayFPS))
                metricTile("Pose Age", String(format: "%.1f ms", t.poseAgeMs))
                metricTile("Glass Lat.", String(format: "%.1f ms", t.glassLatencyMs))
                metricTile("p95 Age", String(format: "%.1f ms", t.p95PoseAgeMs))
                metricTile("Hinge", String(format: "%.1f°", appState.effectiveHingeAngleDegrees))
            }
            .listRowInsets(EdgeInsets(top: 8, leading: 12, bottom: 8, trailing: 12))

            HStack {
                Text("Renderer")
                Spacer()
                HStack(spacing: 6) {
                    Circle()
                        .fill(appState.renderer != nil ? Color.green : Color.red)
                        .frame(width: 8, height: 8)
                    Text(appState.renderer != nil ? "Ready (Metal)" : "Startup Error")
                        .font(.system(size: 12, weight: .semibold, design: .monospaced))
                        .foregroundStyle(appState.renderer != nil ? .green : .red)
                }
            }

            if let rendererError = appState.rendererStartupError {
                Text(rendererError)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.red.opacity(0.92))
            }

            HStack {
                Text("Face Tracked")
                Spacer()
                HStack(spacing: 6) {
                    Circle()
                        .fill(t.isFaceTracked ? Color.green : Color.orange)
                        .frame(width: 8, height: 8)
                    Text(t.isFaceTracked ? "Tracked (\(t.activeProviderName))" : "Not Tracked (\(t.activeProviderName))")
                        .font(.system(size: 12, weight: .semibold, design: .monospaced))
                        .foregroundStyle(t.isFaceTracked ? .green : .secondary)
                }
            }

            HStack {
                Text("Active Eye (mm)")
                Spacer()
                Text(String(format: "X %.0f  Y %.0f  Z %.0f", t.activeEyeStageMm.x, t.activeEyeStageMm.y, t.activeEyeStageMm.z))
                    .font(.system(size: 12, weight: .medium, design: .monospaced))
                    .foregroundStyle(.cyan)
            }

            HStack {
                Text("Posture")
                Spacer()
                Text(postureLabel(appState.stageGeometry.posture))
                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                    .foregroundStyle(appState.stageGeometry.posture == .valid ? .green : .orange)
            }

            HStack {
                Text("Split / Crease Band")
                Spacer()
                Text(String(format: "%.1f%% · %.1f mm · %d jumps",
                            appState.stageGeometry.splitFraction * 100.0,
                            appState.stageGeometry.curvedBandWidthMeters * 1000.0,
                            t.droppedJumpCount))
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
        }
    }

    // MARK: - 1b. Face Tracking Debug

    private var faceTrackingDebugSection: some View {
        Section("Face Tracking Debug") {
            let t = appState.telemetry

            debugRow("Backend", t.trackingBackend, valueColor: .cyan)
            debugRow("Camera", t.captureDeviceLabel)
            debugRow("Permission", t.cameraAuthStatus)
            debugRow("ARKit Support", t.arKitSupported ? "Yes" : "No", valueColor: t.arKitSupported ? .green : .orange)
            debugRow("Session", t.isSessionRunning ? "Running" : "Stopped", valueColor: t.isSessionRunning ? .green : .secondary)
            debugRow("Frames / Faces", "\(t.rawFrameCount) / \(t.rawFaceCount)")
            debugRow("Quality", t.trackingQuality)

            if !t.visionOrientationLabel.isEmpty {
                debugRow("Vision Orient.", t.visionOrientationLabel, valueColor: .cyan)
            }

            if appState.stageMode == .mirror {
                debugRow(
                    "Mirror Avatar",
                    "\(appState.mirrorAvatarName) (\(appState.mirrorMorphTargetCount)m/\(appState.mirrorJointCount)j)",
                    valueColor: .cyan
                )
                debugRow("Mirror Source", appState.mirrorTrackingSource.rawValue, valueColor: .cyan)
            }

            debugRow("Clock Δ", String(format: "%.1f ms", t.rawClockDeltaMs))
            debugRow(
                "Cam Eye (mm)",
                String(format: "X %.0f  Y %.0f  Z %.0f", t.rawCameraEyeMm.x, t.rawCameraEyeMm.y, t.rawCameraEyeMm.z),
                valueColor: .cyan
            )

            if !t.lastError.isEmpty {
                VStack(alignment: .leading, spacing: 3) {
                    Text("Last Error")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(.orange)
                    Text(t.lastError)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(.red.opacity(0.95))
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }

    private func debugRow(_ title: String, _ value: String, valueColor: Color = .secondary) -> some View {
        HStack {
            Text(title)
            Spacer()
            Text(value)
                .font(.system(size: 12, weight: .medium, design: .monospaced))
                .foregroundStyle(valueColor)
                .lineLimit(1)
                .truncationMode(.middle)
        }
    }

    // MARK: - 2. Eye & Tracking

    private var eyeAndTrackingSection: some View {
        Section("Eye & Tracking") {
            Picker("Eye Selection", selection: settings.eyeSelection) {
                Text("Left").tag(EyeSelection.left)
                Text("Right").tag(EyeSelection.right)
                Text("Both").tag(EyeSelection.both)
            }
            .pickerStyle(.segmented)

            Picker("Display Cadence", selection: settings.preferredMaxFPS) {
                Text("60 Hz").tag(60)
                Text("120 Hz").tag(120)
            }
            .pickerStyle(.segmented)

            Toggle("Flip Horizontal (X)", isOn: settings.flipHorizontalTracking)
            Toggle("Auto-Center Seated", isOn: settings.autoCenterSeated)

            if appState.calibrationStore.settings.autoCenterSeated {
                sliderRow(
                    title: "Seated Center Trim",
                    valueText: String(format: "%+.1f mm", appState.calibrationStore.settings.seatedTrimXMeters * 1000.0),
                    value: Binding(
                        get: { Double(appState.calibrationStore.settings.seatedTrimXMeters * 1000.0) },
                        set: { appState.calibrationStore.settings.seatedTrimXMeters = Float($0 / 1000.0) }
                    ),
                    range: -80...80,
                    step: 1.0
                )
            }

            Button {
                appState.recenterNow()
            } label: {
                Label("Recenter Here", systemImage: "scope")
                    .fontWeight(.semibold)
                    .foregroundStyle(.cyan)
            }

            sliderRow(
                title: "Parallax Gain",
                valueText: String(format: "%.2f×", appState.calibrationStore.settings.parallaxGain),
                value: floatBinding(settings.parallaxGain),
                range: 0.50...2.00,
                step: 0.02
            )

            Toggle("Auto-Rotate 3D Stage", isOn: $appState.isAutoRotateEnabled)
            Toggle("Auto-Hide Controls (6s)", isOn: settings.autoHideControls)

            Toggle("Lead Prediction to Presentation", isOn: settings.predictionEnabled)

            sliderRow(
                title: "Max Prediction Lead",
                valueText: String(format: "%.0f ms", appState.calibrationStore.settings.maxPredictionLeadSeconds * 1000.0),
                value: Binding(
                    get: { Double(appState.calibrationStore.settings.maxPredictionLeadSeconds * 1000.0) },
                    set: { appState.calibrationStore.settings.maxPredictionLeadSeconds = Float($0 / 1000.0) }
                ),
                range: 0...60,
                step: 1
            )

            sliderRow(
                title: "Max Prediction Offset",
                valueText: String(format: "%.0f mm", appState.calibrationStore.settings.maxPredictionOffsetMeters * 1000.0),
                value: Binding(
                    get: { Double(appState.calibrationStore.settings.maxPredictionOffsetMeters * 1000.0) },
                    set: { appState.calibrationStore.settings.maxPredictionOffsetMeters = Float($0 / 1000.0) }
                ),
                range: 0...25,
                step: 1
            )

            sliderRow(
                title: "One Euro XY Cutoff",
                valueText: String(format: "%.2f Hz", appState.calibrationStore.settings.minCutoffXY),
                value: floatBinding(settings.minCutoffXY),
                range: 0.2...4.0,
                step: 0.05
            )

            sliderRow(
                title: "One Euro XY Beta",
                valueText: String(format: "%.3f", appState.calibrationStore.settings.betaXYPerMm),
                value: floatBinding(settings.betaXYPerMm),
                range: 0.0...0.08,
                step: 0.002
            )

            sliderRow(
                title: "One Euro Z Cutoff",
                valueText: String(format: "%.2f Hz", appState.calibrationStore.settings.minCutoffZ),
                value: floatBinding(settings.minCutoffZ),
                range: 0.2...3.0,
                step: 0.05
            )

            sliderRow(
                title: "One Euro Z Beta",
                valueText: String(format: "%.3f", appState.calibrationStore.settings.betaZPerMm),
                value: floatBinding(settings.betaZPerMm),
                range: 0.0...0.05,
                step: 0.002
            )
        }
    }

    // MARK: - 3. Physical & Camera Calibration

    private var physicalCalibrationSection: some View {
        Section("Physical & Camera Calibration") {
            sliderRow(
                title: "Panel Scale",
                valueText: String(format: "%.3f×", appState.calibrationStore.settings.panelScale),
                value: floatBinding(settings.panelScale),
                range: 0.90...1.10,
                step: 0.002
            )

            sliderRow(
                title: "Hinge Angle Offset",
                valueText: String(format: "%+.2f°", appState.calibrationStore.settings.hingeAngleOffsetDegrees),
                value: floatBinding(settings.hingeAngleOffsetDegrees),
                range: -15...20,
                step: 0.25
            )

            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("Raw Hinge Angle (Sim / Override)")
                        .font(.system(size: 13))
                    Spacer()
                    Text(String(format: "%.0f°", appState.rawHingeAngleDegrees))
                        .font(.system(size: 12, weight: .semibold, design: .monospaced))
                        .foregroundStyle(.cyan)
                }
                Slider(
                    value: Binding(
                        get: { Double(appState.rawHingeAngleDegrees) },
                        set: { appState.setRawHingeAngleDegrees(Float($0)) }
                    ),
                    in: 0...180,
                    step: 1
                )
                HStack(spacing: 8) {
                    ForEach([90, 119, 135, 180], id: \.self) { preset in
                        Button("\(preset)°") {
                            appState.setRawHingeAngleDegrees(Float(preset))
                        }
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .buttonStyle(.bordered)
                    }
                }
            }

            Picker("Crease Model", selection: settings.creaseModel) {
                Text("Sharp Hinge").tag(CreaseModel.sharpHinge)
                Text("Bend Radius").tag(CreaseModel.bendRadiusTangent)
            }
            .pickerStyle(.segmented)

            Picker("Stage Room", selection: settings.backWallMode) {
                Text("Deep Room").tag(BackWallMode.deepRoom)
                Text("Coplanar").tag(BackWallMode.coplanar)
                Text("Vertical 90°").tag(BackWallMode.vertical90)
            }
            .pickerStyle(.segmented)

            sliderRow(
                title: "Lens Offset X",
                valueText: String(format: "%+.1f mm", appState.calibrationStore.settings.cameraOffsetMeters.x * 1000.0),
                value: Binding(
                    get: { Double(appState.calibrationStore.settings.cameraOffsetMeters.x * 1000.0) },
                    set: { appState.calibrationStore.settings.cameraOffsetMeters.x = Float($0 / 1000.0) }
                ),
                range: -160...160,
                step: 1.0
            )

            sliderRow(
                title: "Lens Offset Y",
                valueText: String(format: "%+.1f mm", appState.calibrationStore.settings.cameraOffsetMeters.y * 1000.0),
                value: Binding(
                    get: { Double(appState.calibrationStore.settings.cameraOffsetMeters.y * 1000.0) },
                    set: { appState.calibrationStore.settings.cameraOffsetMeters.y = Float($0 / 1000.0) }
                ),
                range: -30...30,
                step: 0.5
            )

            sliderRow(
                title: "Lens Offset Z (Depth)",
                valueText: String(format: "%+.1f mm", appState.calibrationStore.settings.cameraOffsetMeters.z * 1000.0),
                value: Binding(
                    get: { Double(appState.calibrationStore.settings.cameraOffsetMeters.z * 1000.0) },
                    set: { appState.calibrationStore.settings.cameraOffsetMeters.z = Float($0 / 1000.0) }
                ),
                range: -30...30,
                step: 0.5
            )

            sliderRow(
                title: "Camera Pitch",
                valueText: String(format: "%+.1f°", appState.calibrationStore.settings.cameraPitchOffsetDegrees),
                value: floatBinding(settings.cameraPitchOffsetDegrees),
                range: -15...48,
                step: 0.5
            )

            sliderRow(
                title: "Camera Yaw",
                valueText: String(format: "%+.1f°", appState.calibrationStore.settings.cameraYawOffsetDegrees),
                value: floatBinding(settings.cameraYawOffsetDegrees),
                range: -8...8,
                step: 0.2
            )

            sliderRow(
                title: "Radial Depth Scale",
                valueText: String(format: "%.2f×", appState.calibrationStore.settings.radialDepthScale),
                value: floatBinding(settings.radialDepthScale),
                range: 0.60...1.50,
                step: 0.01
            )

            Toggle("Curved-Band Overlay", isOn: settings.showCurvedBandOverlay)
            Toggle("Pencil-Tip 3D Crosshair", isOn: settings.showPencilTarget)
        }
    }

    // MARK: - 4. Manual Filming Viewpoint

    private var manualFilmingSection: some View {
        Section("Manual Filming Viewpoint (Tripod Lens mm)") {
            manualAxisRow(
                label: "Lens X (mm)",
                valueMm: Binding(
                    get: { Double(appState.calibrationStore.settings.manualEyeMeters.x * 1000.0) },
                    set: { appState.setManualEyeAxisMeters(x: Float($0 / 1000.0)) }
                ),
                range: -300...300
            )

            manualAxisRow(
                label: "Lens Y (mm)",
                valueMm: Binding(
                    get: { Double(appState.calibrationStore.settings.manualEyeMeters.y * 1000.0) },
                    set: { appState.setManualEyeAxisMeters(y: Float($0 / 1000.0)) }
                ),
                range: 90...650
            )

            manualAxisRow(
                label: "Lens Z (mm)",
                valueMm: Binding(
                    get: { Double(appState.calibrationStore.settings.manualEyeMeters.z * 1000.0) },
                    set: { appState.setManualEyeAxisMeters(z: Float($0 / 1000.0)) }
                ),
                range: 140...900
            )

            Button {
                appState.resetManualViewpoint()
            } label: {
                Label("Reset Neutral Viewpoint (0, 230, 420 mm)", systemImage: "arrow.counterclockwise")
            }
        }
    }

    // MARK: - 5. Market Feed

    private var marketFeedSection: some View {
        Section("Market Feed") {
            HStack {
                Text("Feed Status")
                Spacer()
                HStack(spacing: 6) {
                    Circle()
                        .fill(appState.activeSeries.isLive ? Color.green : Color.cyan)
                        .frame(width: 8, height: 8)
                    Text(appState.activeSeries.sourceLabel)
                        .font(.system(size: 12, weight: .semibold, design: .monospaced))
                }
            }

            if let err = appState.lastMarketError {
                Text("Last fallback reason: \(err)")
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.orange)
            }

            HStack {
                Text("Twelve Data Key")
                TextField("Optional API key", text: settings.twelveDataAPIKey)
                    .multilineTextAlignment(.trailing)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled(true)
                    .font(.system(size: 12, design: .monospaced))
            }

            Button {
                appState.refreshMarketData(force: true)
            } label: {
                HStack {
                    Label("Refresh Live Quotes", systemImage: "arrow.clockwise")
                    Spacer()
                    if appState.isRefreshingMarketData {
                        ProgressView()
                            .controlSize(.small)
                    }
                }
            }
        }
    }

    // MARK: - 6. Actions

    private var actionsSection: some View {
        Section("Actions") {
            Button {
                let prescription = appState.currentPrescriptionLine()
                UIPasteboard.general.string = prescription
                copiedPrescriptionFeedback = true
                Task { @MainActor in
                    try? await Task.sleep(nanoseconds: 1_800_000_000)
                    copiedPrescriptionFeedback = false
                }
            } label: {
                Label(
                    copiedPrescriptionFeedback ? "Copied Prescription" : "Copy Prescription",
                    systemImage: copiedPrescriptionFeedback ? "checkmark.circle.fill" : "eyeglasses"
                )
                .foregroundStyle(copiedPrescriptionFeedback ? .green : Color(red: 0.36, green: 0.94, blue: 1.0))
            }

            Button {
                let json = appState.exportDiagnosticsJSON()
                UIPasteboard.general.string = json
                copiedFeedback = true
                Task { @MainActor in
                    try? await Task.sleep(nanoseconds: 1_800_000_000)
                    copiedFeedback = false
                }
            } label: {
                Label(
                    copiedFeedback ? "Copied JSON to Clipboard" : "Copy JSON Diagnostics",
                    systemImage: copiedFeedback ? "checkmark.circle.fill" : "doc.on.doc"
                )
                .foregroundStyle(copiedFeedback ? .green : .cyan)
            }

            Button(role: .destructive) {
                appState.resetAllCalibration()
            } label: {
                Label("Reset All Calibration", systemImage: "trash")
            }
        }
    }

    // MARK: - Reusable Components

    private func metricTile(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(.secondary)
            Text(value)
                .font(.system(size: 13, weight: .bold, design: .monospaced))
                .foregroundStyle(.white)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(8)
        .background(.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        .accessibilityElement(children: .combine)
    }

    private func sliderRow(
        title: String,
        valueText: String,
        value: Binding<Double>,
        range: ClosedRange<Double>,
        step: Double
    ) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title)
                    .font(.system(size: 13))
                Spacer()
                Text(valueText)
                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                    .foregroundStyle(.cyan)
            }
            Slider(value: value, in: range, step: step)
                .accessibilityLabel(title)
                .accessibilityValue(valueText)
        }
    }

    private func manualAxisRow(
        label: String,
        valueMm: Binding<Double>,
        range: ClosedRange<Double>
    ) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(label)
                    .font(.system(size: 13))
                Spacer()
                TextField("mm", value: valueMm, format: .number.precision(.fractionLength(0...1)))
                    .keyboardType(.numbersAndPunctuation)
                    .multilineTextAlignment(.trailing)
                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                    .foregroundStyle(.cyan)
                    .frame(width: 78)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 3)
                    .background(.white.opacity(0.08), in: RoundedRectangle(cornerRadius: 6))
                    .accessibilityLabel("\(label) numeric input")
            }
            Slider(value: valueMm, in: range, step: 1)
                .accessibilityLabel(label)
                .accessibilityValue(String(format: "%.0f millimeters", valueMm.wrappedValue))
        }
    }

    private func floatBinding(_ source: Binding<Float>) -> Binding<Double> {
        Binding(
            get: { Double(source.wrappedValue) },
            set: { source.wrappedValue = Float($0) }
        )
    }

    private func postureLabel(_ posture: TabletopPosture) -> String {
        switch posture {
        case .valid: return "Valid Tabletop"
        case .closedCoverDisplay: return "Cover Screen (Folded)"
        case .reversedCameraOnFloor: return "Reversed (Flip Duo)"
        case .flatOrUnfolded: return "Flat / Unfolded"
        case .unknown: return "Unknown"
        }
    }
}
