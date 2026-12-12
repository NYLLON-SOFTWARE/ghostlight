import Combine
import CoreMotion
import Darwin
import Foundation
import Metal
import QuartzCore
import SwiftUI
import UIKit
import simd

enum StageMode: String, CaseIterable, Identifiable, Sendable {
    case stocks = "Stocks"
    case droid = "Droid"
    case mirror = "Mirror"
    case calibration = "Calibration"
    case assets = "Assets"

    var id: String { rawValue }
}

private struct SendableAppDeviceBox: @unchecked Sendable {
    let device: MTLDevice
}

private struct PersistedMirrorAvatarManifest: Codable, Sendable {
    let relativePath: String
    let displayName: String
}

private struct StagedMirrorAvatarResult: @unchecked Sendable {
    let asset: LoadedAvatarAsset
    let stagingFolder: URL
    let folderName: String
    let manifestRelativePath: String
}

private struct PreMirrorStageSnapshot {
    let autoRotateEnabled: Bool
    let look: StageLook
    let turntableAngle: Float
    var userModifiedAutoRotateInMirror: Bool = false
    var userModifiedLookInMirror: Bool = false
    var userModifiedTurntableInMirror: Bool = false
}

@MainActor
final class AppState: ObservableObject {
    // Core subsystems
    let device: MTLDevice?
    let renderer: StageRenderer?
    let calibrationStore: CalibrationStore
    let manualEyeProvider: ManualEyeProvider
    let arkitEyeProvider: ARKitFaceEyeProvider
    let posePredictor: PosePredictor
    let calibrationContent: CalibrationCubeContent
    let holoStocksContent: HoloStocksContent
    let holoBotContent: HoloBotContent
    let holoMirrorContent: HoloMirrorContent
    let avatarExpressionFilter: AvatarExpressionFilter
    let avatarDemoDriver = AvatarDemoDriver()
    let mirrorAvatarsDirectory: URL
    let assetLibrary: ImportedAssetLibrary
    let marketProvider: CompositeMarketDataProvider
    let phoropterSession = PhoropterSession()

    // Published application state
    @Published var stageMode: StageMode = .stocks
    @Published var look: StageLook = .solid {
        didSet {
            if stageMode == .mirror && !isApplyingMirrorModeTransition && look != oldValue {
                preMirrorSnapshot?.userModifiedLookInMirror = true
            }
        }
    }
    @Published var trackingMode: TrackingMode = .manual
    @Published var stageScale: Float = 1.0
    @Published var turntableAngle: Float = 0.0
    @Published var isAutoRotateEnabled: Bool = true {
        didSet {
            if stageMode == .mirror && !isApplyingMirrorModeTransition && isAutoRotateEnabled != oldValue {
                preMirrorSnapshot?.userModifiedAutoRotateInMirror = true
            }
        }
    }
    /// Non-published live turntable angle stepped at 120 Hz inside `handleRenderFrame`
    /// with zero SwiftUI `objectWillChange` churn.
    private(set) var liveTurntableAngle: Float = 0.0
    static let autoRotateSpeedRadiansPerSecond: Float = 0.36
    private var isUserDraggingTurntable: Bool = false
    private var autoRotateResumeRamp: Float = 1.0
    private var lastTurntablePublishTime: CFTimeInterval = 0
    @Published var selectedSymbol: String = "NVDA"
    @Published var selectedTimeframe: Timeframe = .oneDay
    @Published private(set) var activeSeries: MarketSeries
    @Published var compareMode: Bool = false
    @Published var showCandlesticks: Bool = false
    @Published var manualFloorScrubEnabled: Bool = false
    @Published private(set) var scrubbedBar: OHLCVBar?
    @Published var selectedAssetRecordID: UUID? {
        didSet {
            if oldValue != selectedAssetRecordID { savedFramings[.assets] = nil }
        }
    }

    struct StageFraming {
        let angle: Float
        let scale: Float
        let assetPitch: Float?
    }

    @Published private var savedFramings: [StageMode: StageFraming] = [:]

    var savedFraming: StageFraming? { savedFramings[stageMode] }

    var canSaveFraming: Bool {
        guard stageMode == .assets else { return stageMode != .calibration }
        guard let selectedAssetRecordID else { return false }
        return activeImportedContent?.record.id == selectedAssetRecordID
    }
    @Published private(set) var activeImportedContent: ImportedAssetContent?

    // Published Holo Mirror avatar & tracking state
    @Published private(set) var mirrorAvatarName: String = "Holo Bust"
    @Published private(set) var mirrorHasCustomAvatar: Bool = false
    @Published private(set) var mirrorMorphTargetCount: Int = 0
    @Published private(set) var mirrorJointCount: Int = 0
    @Published private(set) var mirrorTrackingSource: AvatarTrackingSource = .idle
    @Published private(set) var isCalibratingMirrorNeutral: Bool = false
    @Published private(set) var hasMirrorNeutralCalibration: Bool = false
    @Published private(set) var mirrorCalibrationProgress: Float = 0.0
    @Published var mirrorDemoModeEnabled: Bool = false {
        didSet {
            if mirrorDemoModeEnabled && isCalibratingMirrorNeutral {
                cancelPendingMirrorCalibrationIfNeeded()
            }
        }
    }
    @Published private(set) var isImportingMirrorAvatar: Bool = false

    @Published var isPhoropterPresented: Bool = false
    @Published private(set) var eyeExamDistanceCm: Float = 44.0
    @Published private(set) var eyeExamBackendShortLabel: String = "Manual"
    @Published private(set) var eyeExamDiagnosticsLine: String = ""
    @Published var isDiagnosticsPresented: Bool = false {
        didSet { updateHUDAutoHideForModalState() }
    }
    @Published var isMarketDrawerPresented: Bool = false {
        didSet { updateHUDAutoHideForModalState() }
    }
    @Published private(set) var isHUDAutoHidden: Bool = false
    @Published var isHUDHiddenForFilming: Bool = false {
        didSet { updateHUDAutoHideForModalState() }
    }
    @Published var isPostureOverlayDismissed: Bool = false
    @Published var isScenePaused: Bool = false
    @Published private(set) var isCameraActive: Bool = false
    @Published private(set) var cameraAccessDenied: Bool = false

    @Published var rawHingeAngleDegrees: Float = 119.0
    @Published private(set) var stageGeometry: FoldedStageGeometry = FoldedStageGeometry()
    @Published private(set) var telemetry: TrackingTelemetry = TrackingTelemetry()

    @Published private(set) var isRefreshingMarketData: Bool = false
    @Published private(set) var lastMarketError: String?
    @Published var importErrorMessage: String?
    @Published private(set) var rendererStartupError: String?
    @Published private(set) var trackingStatusMessage: String?

    // Testable refresh & auto-hide telemetry
    private(set) var marketRefreshCount: Int = 0
    private(set) var lastMarketRefreshWasForced: Bool = false
    private let periodicMarketRefreshIntervalNanoseconds: UInt64
    private let hudAutoHideIntervalNanoseconds: UInt64
    private var snapEyeOnNextFrame: Bool = false
    var isSnapEyePendingForTest: Bool { snapEyeOnNextFrame }

    // Private frame timing & sensor state
    static let motionDeliveryQueue: OperationQueue = .main
    /// Hysteresis deadband applied to hardware `UIHinge` updates so micro-flutter (< 0.6°)
    /// does not wobble the virtual back wall or camera rig transform.
    static let hingeFlutterDeadbandDegrees: Float = 0.6
    private let motionManager = CMMotionManager()
    private var hasReceivedSystemHingeAngle: Bool = false

    private var lastReservedRegions = ReservedRegionsSnapshot()
    private var latestGravity: SIMD3<Float>?
    private var animationTime: Float = 0
    private var lastFrameTargetTimestamp: CFTimeInterval?
    private var smoothedDisplayFPS: Double = 60.0
    private var lastTelemetryPublishTime: CFTimeInterval = 0
    private var lastEyeExamTelemetryPublishTime: CFTimeInterval = 0
    private var eyeExamUserPickedPreviewMode: Bool = false
    private var lastMirrorCalibrationPublishTime: CFTimeInterval = 0
    private var lastMirrorLiveRawSource: AvatarTrackingSource?
    private var preMirrorSnapshot: PreMirrorStageSnapshot?
    private var isApplyingMirrorModeTransition: Bool = false
    private var committedMirrorAvatarFolderName: String?
    private var mirrorAvatarGeneration: UInt64 = 0
    private var mirrorRestoreTask: Task<Void, Never>?
    #if DEBUG
    private var lastDebugSummaryLogTime: CFTimeInterval = 0
    private var lastLoggedHingeAngleDegrees: Float = .nan
    private var lastLoggedClosedCover: Bool?
    #endif
    private var marketRefreshTask: Task<Void, Never>?
    private var periodicMarketRefreshTask: Task<Void, Never>?
    private var trackingStatusDismissTask: Task<Void, Never>?
    private var hudAutoHideTask: Task<Void, Never>?
    private var hasLeftActivePhase: Bool = false
    private var cancellables: Set<AnyCancellable> = []

    /// Active calibration used by the renderer, tracker, and stage geometry:
    /// while the Optometrist Eye Exam is open, returns the live preview lens settings.
    var activeRenderCalibration: CalibrationSettings {
        isPhoropterPresented ? phoropterSession.previewSettings() : calibrationStore.settings
    }

    /// Reference 3D anchor point of the currently visible subject in stage coordinates (meters),
    /// used for analytic Center-Lock compensation and live upright-glass drift diagnostics.
    var activeStageAnchorMeters: SIMD3<Float> {
        switch stageMode {
        case .mirror:
            return SIMD3<Float>(0.0, 0.036, HoloMirrorContent.defaultBustPivotZMeters)
        case .droid, .stocks, .calibration, .assets:
            return SIMD3<Float>(0.0, 0.028, stageGeometry.stagePivot.z)
        }
    }

    var effectiveHingeAngleDegrees: Float {
        if rawHingeAngleDegrees < FoldedStageGeometry.closedCoverThresholdDegrees {
            return FoldedStageGeometry.closedCoverPreviewAngleDegrees
        }
        return min(
            max(rawHingeAngleDegrees + activeRenderCalibration.hingeAngleOffsetDegrees, FoldedStageGeometry.minimumActiveHingeAngleDegrees),
            180.0
        )
    }

    var activeContent: StageContent {
        switch stageMode {
        case .calibration:
            return calibrationContent
        case .stocks:
            return holoStocksContent
        case .droid:
            return holoBotContent
        case .mirror:
            return holoMirrorContent
        case .assets:
            return activeImportedContent ?? calibrationContent
        }
    }

    /// True when Holo Mirror should drive the bust from live camera tracking (`ARKit` / `Vision`)
    /// rather than falling back to `avatarDemoDriver`.
    var isMirrorUsingLiveTracking: Bool {
        guard !mirrorDemoModeEnabled else { return false }
        if trackingMode == .live && (isCameraActive || arkitEyeProvider.isActive) {
            return true
        }
        return arkitEyeProvider.latestAvatarTrackingFrame() != nil
    }

    init(
        periodicMarketRefreshIntervalSeconds: TimeInterval = 60.0,
        hudAutoHideIntervalSeconds: TimeInterval = 6.0,
        mirrorAvatarsDirectory: URL? = nil
    ) {
        let clampedInterval = max(periodicMarketRefreshIntervalSeconds, 0.02)
        self.periodicMarketRefreshIntervalNanoseconds = UInt64(clampedInterval * 1_000_000_000)
        let clampedAutoHide = max(hudAutoHideIntervalSeconds, 0.02)
        self.hudAutoHideIntervalNanoseconds = UInt64(clampedAutoHide * 1_000_000_000)

        let metalDevice = MTLCreateSystemDefaultDevice()
        self.device = metalDevice
        if let metalDevice {
            do {
                self.renderer = try StageRenderer(device: metalDevice)
                self.rendererStartupError = nil
            } catch {
                self.renderer = nil
                self.rendererStartupError = error.localizedDescription
            }
        } else {
            self.renderer = nil
            self.rendererStartupError = "Metal GPU device is unavailable on this device."
        }

        let store = CalibrationStore()
        self.calibrationStore = store
        self.manualEyeProvider = ManualEyeProvider(initialEyeMeters: store.settings.manualEyeMeters)
        self.arkitEyeProvider = ARKitFaceEyeProvider()
        self.posePredictor = PosePredictor()
        self.calibrationContent = CalibrationCubeContent()

        let bundled = BundledMarketDataProvider()
        let initialSeries = bundled.makeSeries(symbol: "NVDA", timeframe: .oneDay)
        self.activeSeries = initialSeries
        self.holoStocksContent = HoloStocksContent(initialSeries: initialSeries)
        self.holoBotContent = HoloBotContent()
        self.holoMirrorContent = HoloMirrorContent()
        self.avatarExpressionFilter = AvatarExpressionFilter()
        if let mirrorAvatarsDirectory {
            self.mirrorAvatarsDirectory = mirrorAvatarsDirectory
        } else {
            let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
                ?? FileManager.default.temporaryDirectory
            self.mirrorAvatarsDirectory = appSupport.appendingPathComponent("MirrorAvatars", isDirectory: true)
        }
        self.assetLibrary = ImportedAssetLibrary()
        self.marketProvider = CompositeMarketDataProvider(bundled: bundled)

        // Default to Live tracking on physical camera-capable hardware (ARKit or Inner Cam + Vision), Manual in Simulator.
        if ARKitFaceEyeProvider.isLiveTrackingCapable {
            self.trackingMode = .live
        } else {
            self.trackingMode = .manual
        }

        syncGeometryFromState()
        configureBindings()
        syncScrubAllowance()
        syncLiveDiagnosticsSnapshot()

        if let firstRecord = assetLibrary.records.first {
            selectImportedAsset(firstRecord)
        }

        syncMirrorMetadataFromContent()
        restorePersistedMirrorAvatarIfNeeded()

        refreshMarketData(force: false)
    }

    // MARK: - Bindings & Geometry Sync

    private func configureBindings() {
        calibrationStore.objectWillChange
            .sink { [weak self] _ in
                guard let self else { return }
                self.objectWillChange.send()
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    self.syncGeometryFromState()
                    if !self.calibrationStore.settings.autoHideControls {
                        self.cancelHUDAutoHideAndWake()
                    } else if self.isHUDAutoHideAllowed && self.hudAutoHideTask == nil && !self.isHUDAutoHidden {
                        self.scheduleHUDAutoHide()
                    }
                }
            }
            .store(in: &cancellables)

        phoropterSession.objectWillChange
            .sink { [weak self] _ in
                self?.objectWillChange.send()
            }
            .store(in: &cancellables)

        assetLibrary.objectWillChange
            .sink { [weak self] _ in
                self?.objectWillChange.send()
            }
            .store(in: &cancellables)

        arkitEyeProvider.$cameraAccessDenied
            .sink { [weak self] denied in
                guard let self else { return }
                self.cameraAccessDenied = denied
                if denied && self.trackingMode == .live {
                    self.showTrackingStatusMessage("Camera access denied — enable in Settings")
                    self.setTrackingMode(.manual)
                }
            }
            .store(in: &cancellables)

        arkitEyeProvider.onCameraActiveChanged = { [weak self] active in
            self?.isCameraActive = active
        }

        holoStocksContent.onScrubBarChanged = { [weak self] bar in
            guard let self else { return }
            self.scrubbedBar = bar
            self.noteUserInteraction()
        }
    }

    private func syncGeometryFromState() {
        let settings = activeRenderCalibration
        var g = stageGeometry
        if rawHingeAngleDegrees < FoldedStageGeometry.closedCoverThresholdDegrees {
            g.hingeAngleDegrees = rawHingeAngleDegrees
        } else {
            g.hingeAngleDegrees = effectiveHingeAngleDegrees
        }
        g.panelScale = settings.panelScale
        g.creaseModel = settings.creaseModel
        g.backWallMode = settings.backWallMode
        g.update(regions: lastReservedRegions, gravity: latestGravity)

        if g != stageGeometry {
            let prevPosture = stageGeometry.posture
            stageGeometry = g
            if g.posture != prevPosture && g.posture == .valid {
                isPostureOverlayDismissed = false
            }
        }

        arkitEyeProvider.updateContext(geometry: stageGeometry, calibration: settings)
    }

    private func syncScrubAllowance() {
        holoStocksContent.isScrubbingAllowed = (trackingMode == .live || manualFloorScrubEnabled)
    }

    #if DEBUG
    nonisolated private static func debugLog(_ message: String) {
        print("[HoloTrack] \(message)")
        Darwin.fflush(Darwin.stdout)
    }
    #endif

    // MARK: - Scene Lifecycle

    func handleScenePhaseChange(_ phase: ScenePhase) {
        #if DEBUG
        Self.debugLog("AppState.scenePhase=\(phase) mode=\(trackingMode.rawValue) arActive=\(arkitEyeProvider.isActive) awaitingPerm=\(arkitEyeProvider.isAwaitingCameraPermission) hinge=\(String(format: "%.1f", rawHingeAngleDegrees))")
        #endif
        switch phase {
        case .active:
            let returningFromBackgroundOrInactive = hasLeftActivePhase
            hasLeftActivePhase = false
            isScenePaused = false
            UIApplication.shared.isIdleTimerDisabled = true
            startMotionUpdates()
            resumeActiveTrackingProviderIfNeeded()
            startPeriodicMarketRefresh()
            if returningFromBackgroundOrInactive {
                refreshMarketData(force: true)
            }
            noteUserInteraction()
            syncLiveDiagnosticsSnapshot()
        case .inactive:
            // Keep ARKit/camera session intact across transient `.inactive` transitions
            // (system Camera Permission prompt, Control Center, Duo fold/unfold display switch).
            hasLeftActivePhase = true
            isScenePaused = true
            UIApplication.shared.isIdleTimerDisabled = false
            cancelHUDAutoHideAndWake()
            stopMotionUpdates()
            stopPeriodicMarketRefresh()
            marketRefreshTask?.cancel()
            marketRefreshTask = nil
            isRefreshingMarketData = false
            manualEyeProvider.stop()
            syncLiveDiagnosticsSnapshot()
        case .background:
            hasLeftActivePhase = true
            isScenePaused = true
            UIApplication.shared.isIdleTimerDisabled = false
            cancelHUDAutoHideAndWake()
            stopMotionUpdates()
            stopPeriodicMarketRefresh()
            marketRefreshTask?.cancel()
            marketRefreshTask = nil
            isRefreshingMarketData = false
            arkitEyeProvider.stop()
            manualEyeProvider.stop()
            syncLiveDiagnosticsSnapshot()
        @unknown default:
            hasLeftActivePhase = true
            isScenePaused = true
            stopMotionUpdates()
            stopPeriodicMarketRefresh()
            arkitEyeProvider.stop()
            syncLiveDiagnosticsSnapshot()
        }
    }

    private func resumeActiveTrackingProviderIfNeeded() {
        switch trackingMode {
        case .live:
            arkitEyeProvider.updateContext(geometry: stageGeometry, calibration: calibrationStore.settings)
            if !arkitEyeProvider.isActive && !arkitEyeProvider.isAwaitingCameraPermission {
                startActiveTrackingProvider()
            }
        case .manual:
            startActiveTrackingProvider()
        }
    }

    private func startPeriodicMarketRefresh() {
        guard periodicMarketRefreshTask == nil else { return }
        let intervalNs = periodicMarketRefreshIntervalNanoseconds
        periodicMarketRefreshTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: intervalNs)
                guard let self, !Task.isCancelled else { break }
                guard !self.isScenePaused else { break }
                self.refreshMarketData(force: true)
            }
        }
    }

    private func stopPeriodicMarketRefresh() {
        periodicMarketRefreshTask?.cancel()
        periodicMarketRefreshTask = nil
    }

    private func startActiveTrackingProvider() {
        #if DEBUG
        Self.debugLog("AppState.startActiveTrackingProvider mode=\(trackingMode.rawValue) capable=\(ARKitFaceEyeProvider.isLiveTrackingCapable) denied=\(cameraAccessDenied) paused=\(isScenePaused)")
        #endif
        switch trackingMode {
        case .live:
            manualEyeProvider.stop()
            arkitEyeProvider.updateContext(geometry: stageGeometry, calibration: calibrationStore.settings)
            if ARKitFaceEyeProvider.isLiveTrackingCapable {
                arkitEyeProvider.start()
            } else {
                showTrackingStatusMessage("Live camera unavailable in Simulator")
                trackingMode = .manual
                manualEyeProvider.start()
                syncScrubAllowance()
            }
        case .manual:
            arkitEyeProvider.stop()
            manualEyeProvider.setManualPositionMeters(calibrationStore.settings.manualEyeMeters)
            manualEyeProvider.start()
        }
        syncLiveDiagnosticsSnapshot()
    }

    func syncLiveDiagnosticsSnapshot(_ overrideDiagnostics: LiveTrackingDiagnostics? = nil) {
        let diag = overrideDiagnostics ?? arkitEyeProvider.liveDiagnostics
        posePredictor.mergeLiveDiagnostics(diag)
        telemetry = posePredictor.telemetry
    }

    private func showTrackingStatusMessage(_ message: String) {
        trackingStatusMessage = message
        trackingStatusDismissTask?.cancel()
        trackingStatusDismissTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 3_500_000_000)
            guard let self, !Task.isCancelled else { return }
            if self.trackingStatusMessage == message {
                self.trackingStatusMessage = nil
            }
        }
    }

    /// Builds a `nonisolated` CoreMotion handler so Swift 6 never attaches a `@MainActor`
    /// runtime executor assertion to the Objective-C `CMDeviceMotionHandler` block.
    nonisolated static func makeDeviceMotionHandler(
        onGravity: @escaping @MainActor @Sendable (SIMD3<Float>) -> Void
    ) -> CMDeviceMotionHandler {
        return { motion, _ in
            guard let motion else { return }
            let g = SIMD3<Float>(
                Float(motion.gravity.x),
                Float(motion.gravity.y),
                Float(motion.gravity.z)
            )
            Task { @MainActor in
                onGravity(g)
            }
        }
    }

    private func startMotionUpdates() {
        guard motionManager.isDeviceMotionAvailable, !motionManager.isDeviceMotionActive else { return }
        motionManager.deviceMotionUpdateInterval = 1.0 / 30.0
        let handler = Self.makeDeviceMotionHandler { [weak self] gravity in
            guard let self else { return }
            self.latestGravity = gravity
            self.syncGeometryFromState()
        }
        motionManager.startDeviceMotionUpdates(to: Self.motionDeliveryQueue, withHandler: handler)
    }

    private func stopMotionUpdates() {
        if motionManager.isDeviceMotionActive {
            motionManager.stopDeviceMotionUpdates()
        }
    }

    // MARK: - 120 Hz Metal Render Loop

    func handleRenderFrame(
        drawable: CAMetalDrawable,
        targetTimestamp: CFTimeInterval,
        targetPresentationTimestamp: CFTimeInterval
    ) {
        guard let device, let renderer else { return }

        let dt: Float
        if let prev = lastFrameTargetTimestamp {
            let rawDt = targetTimestamp - prev
            if rawDt > 0.0005 && rawDt < 0.25 {
                let instFPS = 1.0 / rawDt
                smoothedDisplayFPS = smoothedDisplayFPS * 0.90 + instFPS * 0.10
            }
            dt = Float(min(max(rawDt, 1.0 / 240.0), 0.05))
        } else {
            dt = 1.0 / 60.0
        }
        lastFrameTargetTimestamp = targetTimestamp
        animationTime += dt

        let settings = activeRenderCalibration
        let shouldSnapEye = snapEyeOnNextFrame
        snapEyeOnNextFrame = false

        let isLive = (trackingMode == .live)
        let activeSample: EyeSample? = isLive ? arkitEyeProvider.latestSample : manualEyeProvider.latestSample
        let eyeStagePos = posePredictor.evaluateEyePosition(
            sample: activeSample,
            manualFallback: manualEyeProvider.currentEyeMeters,
            targetPresentationTimestamp: targetPresentationTimestamp,
            geometry: stageGeometry,
            calibration: settings,
            isLiveMode: isLive,
            snapImmediately: shouldSnapEye
        )
        posePredictor.mergeLiveDiagnostics(arkitEyeProvider.liveDiagnostics)

        syncActiveContentTransformsForRender(dt: dt, timestamp: targetTimestamp)
        let content = activeContent
        content.rebuildGeometryIfNeeded(device: device, geometry: stageGeometry)
        content.update(
            time: animationTime,
            dt: dt,
            geometry: stageGeometry,
            calibration: settings,
            look: look
        )

        let anchorStagePos = activeStageAnchorMeters
        let stageAnchorOffset = PosePredictor.computeStageAnchorOffset(
            eyeStagePos: eyeStagePos,
            anchorStagePos: anchorStagePos,
            geometry: stageGeometry,
            calibration: settings
        )

        if stageMode == .mirror {
            stepMirrorTracking(
                eyeStagePos: eyeStagePos - stageAnchorOffset,
                presentationTimestamp: targetPresentationTimestamp,
                animationTime: animationTime
            )
        }

        if isPhoropterPresented {
            updateEyeExamLiveTelemetryIfNeeded(
                eyeStagePos: eyeStagePos,
                anchorStagePos: anchorStagePos,
                stageAnchorOffset: stageAnchorOffset,
                timestamp: targetTimestamp
            )
        }

        let currentDisplayFPS = smoothedDisplayFPS
        renderer.render(
            drawable: drawable,
            geometry: stageGeometry,
            eyeStagePos: eyeStagePos,
            look: look,
            content: content,
            calibration: settings,
            time: animationTime,
            dt: dt,
            stageAnchorOffset: stageAnchorOffset
        ) { [weak self] presentedTime in
            Task { @MainActor [weak self] in
                self?.recordGlassPresentation(
                    frameTimestamp: targetTimestamp,
                    presentedTime: presentedTime,
                    displayFPS: currentDisplayFPS
                )
            }
        }
    }

    private func recordGlassPresentation(
        frameTimestamp: CFTimeInterval,
        presentedTime: CFTimeInterval,
        displayFPS: Double
    ) {
        posePredictor.recordGlassPresentation(
            frameTimestamp: frameTimestamp,
            presentedTime: presentedTime,
            displayFPS: displayFPS
        )
        // Throttle UI telemetry publication to ~10 Hz to preserve 120 Hz Metal headroom.
        let now = CACurrentMediaTime()
        if now - lastTelemetryPublishTime >= 0.10 {
            lastTelemetryPublishTime = now
            telemetry = posePredictor.telemetry
        }
        #if DEBUG
        if now - lastDebugSummaryLogTime >= 1.0 {
            lastDebugSummaryLogTime = now
            let t = posePredictor.telemetry
            let errSuffix = t.lastError.isEmpty ? "" : " err=\"\(t.lastError)\""
            Self.debugLog(
                String(
                    format: "summary mode=%@ tracked=%@ backend=\"%@\" cam=\"%@\" camFPS=%.1f dispFPS=%.1f frames=%d/%d poseAge=%.1fms clockDelta=%.1fms posture=%@ hinge=%.1f(eff=%.1f)%@",
                    trackingMode.rawValue,
                    t.isFaceTracked ? "YES" : "NO",
                    t.trackingBackend,
                    t.captureDeviceLabel,
                    t.cameraFPS,
                    t.displayFPS,
                    t.rawFrameCount,
                    t.rawFaceCount,
                    t.poseAgeMs,
                    t.rawClockDeltaMs,
                    String(describing: stageGeometry.posture),
                    rawHingeAngleDegrees,
                    effectiveHingeAngleDegrees,
                    errSuffix
                )
            )
        }
        #endif
    }

    // MARK: - Hardware Hinge & Reserved Regions

    func handleSystemHingeAngle(degrees: Float) {
        guard degrees.isFinite else { return }
        let clamped = min(max(degrees, 0.0), 180.0)
        let wasClosed = rawHingeAngleDegrees < FoldedStageGeometry.closedCoverThresholdDegrees
        let willBeClosed = clamped < FoldedStageGeometry.closedCoverThresholdDegrees
        let isFirstSystemReading = !hasReceivedSystemHingeAngle
        let crossesClosedThreshold = (wasClosed != willBeClosed)
        let exceedsDeadband = abs(clamped - rawHingeAngleDegrees) >= Self.hingeFlutterDeadbandDegrees

        guard isFirstSystemReading || crossesClosedThreshold || exceedsDeadband else { return }

        hasReceivedSystemHingeAngle = true
        rawHingeAngleDegrees = clamped
        syncGeometryFromState()
        #if DEBUG
        let closed = stageGeometry.isClosedCoverDisplay
        let angleDelta = lastLoggedHingeAngleDegrees.isFinite ? abs(clamped - lastLoggedHingeAngleDegrees) : .infinity
        if angleDelta > 1.0 || lastLoggedClosedCover != closed {
            lastLoggedHingeAngleDegrees = clamped
            lastLoggedClosedCover = closed
            Self.debugLog(
                String(
                    format: "AppState.hinge raw=%.1f eff=%.1f closedCover=%@ posture=%@",
                    clamped,
                    effectiveHingeAngleDegrees,
                    closed ? "true" : "false",
                    String(describing: stageGeometry.posture)
                )
            )
        }
        #endif
    }

    func setRawHingeAngleDegrees(_ degrees: Float) {
        rawHingeAngleDegrees = min(max(degrees, 0.0), 180.0)
        syncGeometryFromState()
    }

    func handleReservedRegionsChanged(_ snapshot: ReservedRegionsSnapshot) {
        lastReservedRegions = snapshot
        syncGeometryFromState()
        #if DEBUG
        let divStr = snapshot.divisionInsetRect.map {
            String(format: "(%.1f,%.1f %.1fx%.1f)", $0.origin.x, $0.origin.y, $0.size.width, $0.size.height)
        } ?? "nil"
        let camStr = snapshot.cameraOcclusionInsetRect.map {
            String(format: "(%.1f,%.1f %.1fx%.1f)", $0.origin.x, $0.origin.y, $0.size.width, $0.size.height)
        } ?? "nil"
        Self.debugLog(
            String(
                format: "AppState.regions bounds=%.0fx%.0f div=%@ camOcc=%@ allOcc=%d split=%.3f posture=%@",
                snapshot.viewBounds.width,
                snapshot.viewBounds.height,
                divStr,
                camStr,
                snapshot.allOcclusionInsetRects.count,
                stageGeometry.splitFraction,
                String(describing: stageGeometry.posture)
            )
        )
        #endif
    }

    // MARK: - Ergonomic Floor-Half Gestures

    func handleFloorDrag(point: SIMD2<Float>, delta: SIMD2<Float>, phase: DragPhase) {
        noteUserInteraction()
        let context = StageInteractionContext(
            geometry: stageGeometry,
            normalizedFloorPoint: point,
            normalizedFloorDelta: delta,
            phase: phase
        )

        let assetContent = (stageMode == .assets) ? activeImportedContent : nil
        if assetContent != nil, phase == .began {
            beginTurntableDrag()
        }
        let beforeAssetYaw = assetContent?.yawAngle ?? 0.0

        let handled = activeContent.handleFloorDrag(context)

        if let assetContent {
            if handled {
                let deltaYaw = assetContent.yawAngle - beforeAssetYaw
                if abs(deltaYaw) > 1e-6 {
                    liveTurntableAngle = Self.wrapTurntableAngle(liveTurntableAngle + deltaYaw)
                    turntableAngle = liveTurntableAngle
                    holoStocksContent.turntableAngle = liveTurntableAngle
                    holoBotContent.turntableAngle = liveTurntableAngle
                    holoMirrorContent.turntableAngle = liveTurntableAngle
                    calibrationContent.turntableAngle = liveTurntableAngle
                }
                assetContent.yawAngle = liveTurntableAngle
            }
            if phase == .ended {
                endTurntableDrag()
            }
        }

        if !handled && trackingMode == .manual {
            if phase == .changed {
                manualEyeProvider.orbit(deltaX: delta.x, deltaY: delta.y, around: stageGeometry.stagePivot)
            } else if phase == .ended {
                calibrationStore.settings.manualEyeMeters = manualEyeProvider.currentEyeMeters
            }
        }
    }

    func handleFloorPinch(scale: Float) {
        noteUserInteraction()
        guard scale.isFinite, scale > 0.05 else { return }
        if stageMode == .stocks || stageMode == .droid || stageMode == .mirror || stageMode == .assets {
            setStageScale(stageScale * scale)
        } else if trackingMode == .manual {
            manualEyeProvider.zoom(scaleFactor: scale, around: stageGeometry.stagePivot)
            calibrationStore.settings.manualEyeMeters = manualEyeProvider.currentEyeMeters
        }
    }

    func setStageScale(_ scale: Float) {
        noteUserInteraction()
        guard scale.isFinite else { return }
        let clamped = min(max(scale, 0.55), 1.45)
        if abs(clamped - stageScale) > 1e-4 {
            stageScale = clamped
        }
        holoStocksContent.stageScale = clamped
        holoBotContent.stageScale = clamped
        holoMirrorContent.stageScale = clamped
        activeImportedContent?.userScale = clamped
    }

    func beginTurntableDrag() {
        isUserDraggingTurntable = true
        autoRotateResumeRamp = 0.0
        if stageMode == .mirror && !isApplyingMirrorModeTransition {
            preMirrorSnapshot?.userModifiedTurntableInMirror = true
        }
        noteUserInteraction()
    }

    func endTurntableDrag() {
        isUserDraggingTurntable = false
        autoRotateResumeRamp = 0.0
        noteUserInteraction()
    }

    /// Advances `liveTurntableAngle` smoothly at 120 Hz without firing SwiftUI `@Published` churn.
    func stepAutoRotate(dt: Float) {
        guard isAutoRotateEnabled && !isUserDraggingTurntable && !isScenePaused && scrubbedBar == nil else {
            return
        }
        let clampedDt = min(max(dt, 0.0), 0.05)
        autoRotateResumeRamp = min(1.0, autoRotateResumeRamp + clampedDt / 0.8)
        liveTurntableAngle = Self.wrapTurntableAngle(
            liveTurntableAngle + clampedDt * Self.autoRotateSpeedRadiansPerSecond * autoRotateResumeRamp
        )
    }

    /// Paced (~20 Hz) sync of `@Published var turntableAngle` so `FrostedTurntableArc` ticks
    /// follow continuous auto-rotation smoothly without firing 120 Hz SwiftUI redraws.
    func publishPacedTurntableAngleIfNeeded(at timestamp: CFTimeInterval) {
        guard !isHUDHiddenForFilming && !isHUDAutoHidden && !isPhoropterPresented else { return }
        guard timestamp - lastTurntablePublishTime >= 0.05 else { return }
        let diff = abs(Self.wrapTurntableAngle(liveTurntableAngle - turntableAngle))
        guard diff > 0.004 else { return }
        turntableAngle = liveTurntableAngle
        lastTurntablePublishTime = timestamp
    }

    /// Advances auto-rotation, paces dial publication, and pushes shared `liveTurntableAngle` & `stageScale`
    /// into every active 3D stage content before rendering a frame.
    func syncActiveContentTransformsForRender(dt: Float, timestamp: CFTimeInterval) {
        stepAutoRotate(dt: dt)
        publishPacedTurntableAngleIfNeeded(at: timestamp)

        holoStocksContent.stageScale = stageScale
        holoStocksContent.turntableAngle = liveTurntableAngle
        holoBotContent.stageScale = stageScale
        holoBotContent.turntableAngle = liveTurntableAngle
        holoMirrorContent.stageScale = stageScale
        holoMirrorContent.turntableAngle = liveTurntableAngle
        calibrationContent.turntableAngle = liveTurntableAngle
        if let assetContent = activeImportedContent {
            assetContent.autoSpinEnabled = false
            assetContent.userScale = stageScale
            assetContent.yawAngle = liveTurntableAngle
        }
    }

    func setActiveImportedContentForTest(_ content: ImportedAssetContent?) {
        activeImportedContent = content
        if let content {
            content.autoSpinEnabled = false
            content.userScale = stageScale
            content.yawAngle = liveTurntableAngle
        }
    }

    private static func wrapTurntableAngle(_ angle: Float) -> Float {
        let twoPi = Float.pi * 2.0
        var wrapped = angle.truncatingRemainder(dividingBy: twoPi)
        if wrapped > Float.pi {
            wrapped -= twoPi
        } else if wrapped < -Float.pi {
            wrapped += twoPi
        }
        return wrapped
    }

    func adjustTurntable(deltaRadians: Float) {
        noteUserInteraction()
        guard deltaRadians.isFinite else { return }
        if stageMode == .mirror && !isApplyingMirrorModeTransition {
            preMirrorSnapshot?.userModifiedTurntableInMirror = true
        }
        liveTurntableAngle = Self.wrapTurntableAngle(liveTurntableAngle + deltaRadians)
        turntableAngle = liveTurntableAngle
        holoStocksContent.turntableAngle = liveTurntableAngle
        holoBotContent.turntableAngle = liveTurntableAngle
        holoMirrorContent.turntableAngle = liveTurntableAngle
        calibrationContent.turntableAngle = liveTurntableAngle
        if let assetContent = activeImportedContent {
            assetContent.autoSpinEnabled = false
            assetContent.yawAngle = liveTurntableAngle
        }
    }

    func saveFraming() {
        guard canSaveFraming else { return }
        savedFramings[stageMode] = StageFraming(
            angle: liveTurntableAngle,
            scale: stageScale,
            assetPitch: stageMode == .assets ? activeImportedContent?.pitchAngle : nil
        )
    }

    func restoreFraming() {
        guard canSaveFraming, let savedFraming else { return }
        isAutoRotateEnabled = false
        adjustTurntable(deltaRadians: savedFraming.angle - liveTurntableAngle)
        setStageScale(savedFraming.scale)
        if let pitch = savedFraming.assetPitch {
            activeImportedContent?.pitchAngle = pitch
        }
    }

    func resetTurntableAndScale() {
        noteUserInteraction()
        if stageMode == .mirror && !isApplyingMirrorModeTransition {
            preMirrorSnapshot?.userModifiedTurntableInMirror = true
        }
        liveTurntableAngle = 0.0
        turntableAngle = 0.0
        stageScale = 1.0
        holoStocksContent.turntableAngle = 0.0
        holoStocksContent.stageScale = 1.0
        holoBotContent.turntableAngle = 0.0
        holoBotContent.stageScale = 1.0
        holoMirrorContent.turntableAngle = 0.0
        holoMirrorContent.stageScale = 1.0
        calibrationContent.turntableAngle = 0.0
        activeImportedContent?.resetTransform()
    }

    func handleFloorDoubleTap() {
        guard !isPhoropterPresented else { return }
        withAnimation(.easeInOut(duration: 0.22)) {
            isHUDHiddenForFilming.toggle()
        }
        if !isHUDHiddenForFilming {
            noteUserInteraction()
        }
    }

    // MARK: - 6-Second Auto-Hiding HUD Chrome

    var isHUDAutoHideAllowed: Bool {
        calibrationStore.settings.autoHideControls
            && !isPhoropterPresented
            && !isDiagnosticsPresented
            && !isMarketDrawerPresented
            && !isHUDHiddenForFilming
            && scrubbedBar == nil
            && !isScenePaused
    }

    func noteUserInteraction() {
        if isHUDAutoHidden {
            turntableAngle = liveTurntableAngle
            withAnimation(.easeOut(duration: 0.25)) {
                isHUDAutoHidden = false
            }
        }
        if isHUDAutoHideAllowed {
            scheduleHUDAutoHide()
        } else {
            hudAutoHideTask?.cancel()
            hudAutoHideTask = nil
        }
    }

    private func scheduleHUDAutoHide() {
        hudAutoHideTask?.cancel()
        let delayNs = hudAutoHideIntervalNanoseconds
        hudAutoHideTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: delayNs)
            guard let self, !Task.isCancelled else { return }
            guard self.isHUDAutoHideAllowed else { return }
            withAnimation(.easeInOut(duration: 0.35)) {
                self.isHUDAutoHidden = true
            }
        }
    }

    private func cancelHUDAutoHideAndWake() {
        hudAutoHideTask?.cancel()
        hudAutoHideTask = nil
        if isHUDAutoHidden {
            turntableAngle = liveTurntableAngle
            withAnimation(.easeOut(duration: 0.25)) {
                isHUDAutoHidden = false
            }
        }
    }

    private func updateHUDAutoHideForModalState() {
        if isPhoropterPresented || isDiagnosticsPresented || isMarketDrawerPresented || isHUDHiddenForFilming {
            cancelHUDAutoHideAndWake()
        } else {
            noteUserInteraction()
        }
    }

    // MARK: - Optometrist A/B Phoropter Eye Exam, Sway Lock & Precision Dial Lab

    /// Publishes throttled (~18 Hz) head-X, projected glass center-drift, distance, and backend telemetry
    /// while the Eye Exam is active, avoiding 120 Hz SwiftUI redraw churn.
    func updateEyeExamLiveTelemetryIfNeeded(
        eyeStagePos: SIMD3<Float>,
        anchorStagePos: SIMD3<Float>,
        stageAnchorOffset: SIMD3<Float>,
        timestamp: CFTimeInterval,
        forcePublish: Bool = false
    ) {
        if !forcePublish && (timestamp - lastEyeExamTelemetryPublishTime < 0.055) {
            return
        }
        lastEyeExamTelemetryPublishTime = timestamp

        let worldTarget = anchorStagePos + stageAnchorOffset
        let drift = PosePredictor.projectedWallDriftMeters(
            eyeStagePos: eyeStagePos,
            worldTargetPos: worldTarget,
            geometry: stageGeometry
        )
        let headXMm = eyeStagePos.x * 1000.0
        let driftXMm = drift.x * 1000.0
        phoropterSession.ingestLiveTelemetry(headXMm: headXMm, driftXMm: driftXMm)

        let rawDistCm = simd_length(eyeStagePos - worldTarget) * 100.0
        let distCm = rawDistCm.isFinite ? min(max(rawDistCm, 5.0), 250.0) : 44.0
        if abs(eyeExamDistanceCm - distCm) >= 0.4 || forcePublish {
            eyeExamDistanceCm = distCm
        }

        let shortBackend = resolveShortTrackingBackendLabel()
        if eyeExamBackendShortLabel != shortBackend {
            eyeExamBackendShortLabel = shortBackend
        }

        let diagLine = String(format: "%@ · %.0fcm · Drift %+.1fmm", shortBackend, distCm, driftXMm)
        if eyeExamDiagnosticsLine != diagLine {
            eyeExamDiagnosticsLine = diagLine
        }
    }

    private func resolveShortTrackingBackendLabel() -> String {
        if trackingMode == .manual {
            return "Manual"
        }
        let backend = posePredictor.telemetry.trackingBackend.lowercased()
        if backend.contains("vision") {
            return "Vision"
        }
        if backend.contains("arkit") {
            return "ARKit"
        }
        return isCameraActive ? "Live" : "Manual"
    }

    func startEyeExam(initialTab: EyeExamTab = .guided) {
        let baselineRaw: SIMD3<Float>? = (telemetry.isFaceTracked || simd_length(telemetry.rawCameraEyeMm) > 1.0)
            ? telemetry.rawCameraEyeMm
            : nil
        phoropterSession.begin(
            from: calibrationStore.settings,
            baselineRawCamMm: baselineRaw,
            initialTab: initialTab
        )
        eyeExamUserPickedPreviewMode = false
        lastEyeExamTelemetryPublishTime = 0
        if initialTab == .guided {
            syncStageModeForPhoropter()
        }

        if ARKitFaceEyeProvider.isLiveTrackingCapable && !cameraAccessDenied && trackingMode != .live {
            setTrackingMode(.live)
        }

        eyeExamBackendShortLabel = resolveShortTrackingBackendLabel()
        isHUDHiddenForFilming = false
        isDiagnosticsPresented = false
        isMarketDrawerPresented = false
        cancelHUDAutoHideAndWake()
        isPhoropterPresented = true
        snapEyeOnNextFrame = true
        syncGeometryFromState()
    }

    func setPhoropterTab(_ tab: EyeExamTab) {
        phoropterSession.activeTab = tab
        if tab != .guided {
            phoropterSession.autoFlipEnabled = false
        }
        if phoropterSession.activeLens == .original {
            phoropterSession.selectLens(.lens1)
        }
        snapEyeOnNextFrame = true
        syncGeometryFromState()
        noteUserInteraction()
    }

    func jumpToPhoropterStage(_ stage: PhoropterStage) {
        phoropterSession.jumpToStage(stage)
        if !eyeExamUserPickedPreviewMode {
            syncStageModeForPhoropter()
        }
        snapEyeOnNextFrame = true
        syncGeometryFromState()
        noteUserInteraction()
    }

    func setEyeExamPreviewMode(_ mode: StageMode) {
        eyeExamUserPickedPreviewMode = true
        setStageMode(mode)
        snapEyeOnNextFrame = true
        syncGeometryFromState()
    }

    func selectPhoropterLens(_ lens: PhoropterLens) {
        phoropterSession.selectLens(lens)
        if phoropterSession.stage == .seatedMode && phoropterSession.previewSettings().autoCenterSeated {
            posePredictor.recenterAutoCenter()
        }
        snapEyeOnNextFrame = true
        syncGeometryFromState()
    }

    func togglePhoropterLens() {
        phoropterSession.toggleLens()
        if phoropterSession.stage == .seatedMode && phoropterSession.previewSettings().autoCenterSeated {
            posePredictor.recenterAutoCenter()
        }
        snapEyeOnNextFrame = true
        syncGeometryFromState()
    }

    func choosePhoropterOption(_ choice: PhoropterChoice) {
        let stageBefore = phoropterSession.stage
        phoropterSession.choose(choice)
        if (stageBefore == .seatedMode && phoropterSession.workingSettings.autoCenterSeated)
            || phoropterSession.isComplete
        {
            posePredictor.recenterAutoCenter()
        }
        snapEyeOnNextFrame = true
        if !eyeExamUserPickedPreviewMode {
            syncStageModeForPhoropter()
        }
        syncGeometryFromState()
    }

    func undoPhoropterStep() {
        phoropterSession.undo()
        snapEyeOnNextFrame = true
        if phoropterSession.activeTab == .guided && !eyeExamUserPickedPreviewMode {
            syncStageModeForPhoropter()
        }
        syncGeometryFromState()
    }

    func skipPhoropterStage() {
        phoropterSession.skipStage()
        snapEyeOnNextFrame = true
        if !eyeExamUserPickedPreviewMode {
            syncStageModeForPhoropter()
        }
        syncGeometryFromState()
    }

    // MARK: - Eye Exam Live Lab & Sway Setters (0 ms instant preview)

    func beginPhoropterSliderEdit() {
        phoropterSession.beginSliderEdit()
        noteUserInteraction()
    }

    func endPhoropterSliderEdit() {
        phoropterSession.endSliderEdit()
        noteUserInteraction()
    }

    private func finishPhoropterLiveMutation() {
        if phoropterSession.activeLens == .original {
            phoropterSession.selectLens(.lens1)
        }
        snapEyeOnNextFrame = true
        syncGeometryFromState()
        noteUserInteraction()
    }

    func setPhoropterCenterLockStrength(_ value: Float) {
        phoropterSession.setCenterLockStrength(value)
        finishPhoropterLiveMutation()
    }

    func setPhoropterStageDepthOffsetMeters(_ meters: Float) {
        phoropterSession.setStageDepthOffsetMeters(meters)
        finishPhoropterLiveMutation()
    }

    func setPhoropterParallaxGainX(_ value: Float) {
        phoropterSession.setParallaxGainX(value)
        finishPhoropterLiveMutation()
    }

    func setPhoropterParallaxGainY(_ value: Float) {
        phoropterSession.setParallaxGainY(value)
        finishPhoropterLiveMutation()
    }

    func setPhoropterLinkParallaxXY(_ linked: Bool) {
        phoropterSession.setLinkParallaxXY(linked)
        finishPhoropterLiveMutation()
    }

    func setPhoropterRadialDepthScale(_ value: Float) {
        phoropterSession.setRadialDepthScale(value)
        finishPhoropterLiveMutation()
    }

    func setPhoropterFlipHorizontal(_ flipped: Bool) {
        phoropterSession.setFlipHorizontal(flipped)
        finishPhoropterLiveMutation()
    }

    func setPhoropterAutoCenterSeated(_ enabled: Bool) {
        phoropterSession.setAutoCenterSeated(enabled)
        if enabled {
            posePredictor.recenterAutoCenter()
        }
        finishPhoropterLiveMutation()
    }

    func setPhoropterCameraPitchDegrees(_ degrees: Float) {
        phoropterSession.setCameraPitchDegrees(degrees)
        finishPhoropterLiveMutation()
    }

    func setPhoropterCameraYawDegrees(_ degrees: Float) {
        phoropterSession.setCameraYawDegrees(degrees)
        finishPhoropterLiveMutation()
    }

    func setPhoropterHorizontalOffsetMeters(_ meters: Float) {
        phoropterSession.setHorizontalOffsetMeters(meters)
        finishPhoropterLiveMutation()
    }

    func setPhoropterHingeOffsetDegrees(_ degrees: Float) {
        phoropterSession.setHingeOffsetDegrees(degrees)
        finishPhoropterLiveMutation()
    }

    func setPhoropterLockMirrorBustCenter(_ locked: Bool) {
        phoropterSession.setLockMirrorBustCenter(locked)
        finishPhoropterLiveMutation()
    }

    func setPhoropterBackWallMode(_ mode: BackWallMode) {
        phoropterSession.setBackWallMode(mode)
        finishPhoropterLiveMutation()
    }

    func setPhoropterShowExamReticle(_ show: Bool) {
        phoropterSession.setShowExamReticle(show)
        noteUserInteraction()
    }

    func applyPhoropterPreset(_ preset: CalibrationPreset) {
        phoropterSession.applyPreset(
            preset,
            anchorStagePos: activeStageAnchorMeters,
            geometry: stageGeometry
        )
        if phoropterSession.workingSettings.autoCenterSeated {
            posePredictor.recenterAutoCenter()
        }
        phoropterSession.resetSwayRecording()
        finishPhoropterLiveMutation()
    }

    func autoPinZeroParallaxDepth() {
        phoropterSession.autoPinToZeroParallaxDepth(
            anchorStagePos: activeStageAnchorMeters,
            geometry: stageGeometry
        )
        phoropterSession.resetSwayRecording()
        finishPhoropterLiveMutation()
    }

    func toggleSwayRecording() {
        noteUserInteraction()
        if phoropterSession.isRecordingSway {
            phoropterSession.stopSwayRecording()
        } else {
            phoropterSession.startSwayRecording()
        }
    }

    func resetSwayRecording() {
        noteUserInteraction()
        phoropterSession.resetSwayRecording()
    }

    func recenterFromEyeExam() {
        recenterNow()
        phoropterSession.resetSwayRecording()
    }

    func currentFullEyeExamReport() -> String {
        phoropterSession.exportFullDiagnosticReport(
            winningStageMm: telemetry.activeEyeStageMm,
            hingeDegrees: rawHingeAngleDegrees,
            backend: eyeExamBackendShortLabel,
            eyeDistanceCm: eyeExamDistanceCm
        )
    }

    func applyPhoropterAndDismiss() {
        phoropterSession.stopSwayRecording()
        calibrationStore.settings = phoropterSession.workingSettings
        posePredictor.recenterAutoCenter()
        #if DEBUG
        Self.debugLog(currentFullEyeExamReport())
        #endif
        isPhoropterPresented = false
        snapEyeOnNextFrame = true
        syncGeometryFromState()
        noteUserInteraction()
    }

    func cancelEyeExam() {
        phoropterSession.stopSwayRecording()
        isPhoropterPresented = false
        snapEyeOnNextFrame = true
        syncGeometryFromState()
        noteUserInteraction()
    }

    func currentPrescriptionLine() -> String {
        if isPhoropterPresented {
            return phoropterSession.prescriptionLine(
                winningStageMm: telemetry.activeEyeStageMm,
                hingeDegrees: rawHingeAngleDegrees
            )
        }
        let rawCam: SIMD3<Float>? = (telemetry.isFaceTracked || simd_length(telemetry.rawCameraEyeMm) > 1.0)
            ? telemetry.rawCameraEyeMm
            : nil
        return calibrationStore.exportPrescriptionLine(
            baselineRawCamMm: rawCam,
            winningStageMm: telemetry.activeEyeStageMm,
            hingeDegrees: rawHingeAngleDegrees
        )
    }

    func recenterNow() {
        posePredictor.recenterAutoCenter()
        if !activeRenderCalibration.autoCenterSeated && telemetry.isFaceTracked {
            // Center physical horizontal offset so current seated position aligns to stage X = 0.
            let currentStageX = telemetry.activeEyeStageMm.x / 1000.0
            let adjusted = calibrationStore.settings.cameraOffsetMeters.x - currentStageX
            calibrationStore.settings.cameraOffsetMeters.x = min(max(adjusted, -0.16), 0.16)
        }
        snapEyeOnNextFrame = true
        syncGeometryFromState()
        showTrackingStatusMessage("Recentered eye position")
        noteUserInteraction()
    }

    private func syncStageModeForPhoropter() {
        switch phoropterSession.recommendedContentTag {
        case "droid":
            if stageMode != .droid { setStageMode(.droid) }
        case "calibration":
            if stageMode != .calibration { setStageMode(.calibration) }
        case "stocks":
            if stageMode != .stocks { setStageMode(.stocks) }
        default:
            break
        }
    }

    // MARK: - Everyday Controls

    func setStageMode(_ mode: StageMode) {
        let previousMode = stageMode
        stageMode = mode
        if mode != .stocks {
            clearScrub()
        }
        if mode == .mirror && previousMode != .mirror {
            isApplyingMirrorModeTransition = true
            preMirrorSnapshot = PreMirrorStageSnapshot(
                autoRotateEnabled: isAutoRotateEnabled,
                look: look,
                turntableAngle: liveTurntableAngle
            )
            isAutoRotateEnabled = false
            liveTurntableAngle = 0.0
            turntableAngle = 0.0
            holoMirrorContent.turntableAngle = 0.0
            look = .hologram
            isApplyingMirrorModeTransition = false
            syncMirrorMetadataFromContent()
        } else if previousMode == .mirror && mode != .mirror {
            if let snapshot = preMirrorSnapshot {
                isApplyingMirrorModeTransition = true
                if !snapshot.userModifiedAutoRotateInMirror {
                    isAutoRotateEnabled = snapshot.autoRotateEnabled
                }
                if !snapshot.userModifiedLookInMirror {
                    look = snapshot.look
                }
                if !snapshot.userModifiedTurntableInMirror {
                    liveTurntableAngle = snapshot.turntableAngle
                    turntableAngle = snapshot.turntableAngle
                    holoStocksContent.turntableAngle = liveTurntableAngle
                    holoBotContent.turntableAngle = liveTurntableAngle
                    holoMirrorContent.turntableAngle = liveTurntableAngle
                    calibrationContent.turntableAngle = liveTurntableAngle
                    if let assetContent = activeImportedContent {
                        assetContent.autoSpinEnabled = false
                        assetContent.yawAngle = liveTurntableAngle
                    }
                }
                preMirrorSnapshot = nil
                isApplyingMirrorModeTransition = false
            }
        }
        if mode == .assets && activeImportedContent == nil, let first = assetLibrary.records.first {
            selectImportedAsset(first)
        }
        noteUserInteraction()
    }

    func toggleLook() {
        look = (look == .hologram) ? .solid : .hologram
        noteUserInteraction()
    }

    func toggleTrackingMode() {
        let next: TrackingMode = trackingMode == .live ? .manual : .live
        #if DEBUG
        Self.debugLog("AppState.toggleTrackingMode \(trackingMode.rawValue) -> \(next.rawValue)")
        #endif
        setTrackingMode(next)
    }

    func setTrackingMode(_ mode: TrackingMode) {
        #if DEBUG
        Self.debugLog("AppState.setTrackingMode target=\(mode.rawValue) capable=\(ARKitFaceEyeProvider.isLiveTrackingCapable) denied=\(cameraAccessDenied) paused=\(isScenePaused)")
        #endif
        if mode == .live {
            if !ARKitFaceEyeProvider.isLiveTrackingCapable {
                showTrackingStatusMessage("Live camera unavailable in Simulator")
                trackingMode = .manual
                syncScrubAllowance()
                startActiveTrackingProvider()
                return
            }
            if cameraAccessDenied {
                showTrackingStatusMessage("Camera access denied — enable in Settings")
                trackingMode = .manual
                syncScrubAllowance()
                startActiveTrackingProvider()
                return
            }
            trackingStatusMessage = nil
        }
        trackingMode = mode
        if mode == .manual && isCalibratingMirrorNeutral {
            cancelPendingMirrorCalibrationIfNeeded()
        }
        syncScrubAllowance()
        if !isScenePaused {
            startActiveTrackingProvider()
        }
    }

    func toggleManualFloorScrub() {
        manualFloorScrubEnabled.toggle()
        syncScrubAllowance()
    }

    // MARK: - Stocks Controls & Market Data

    func selectSymbol(_ symbol: String) {
        let upper = symbol.uppercased()
        guard upper != selectedSymbol else { return }
        selectedSymbol = upper
        applyInstantMarketSnapshotAndFetch(force: false)
    }

    func selectTimeframe(_ timeframe: Timeframe) {
        guard timeframe != selectedTimeframe else { return }
        selectedTimeframe = timeframe
        applyInstantMarketSnapshotAndFetch(force: false)
    }

    func toggleCompareMode() {
        compareMode.toggle()
        holoStocksContent.compareMode = compareMode
        if compareMode {
            refreshMarketData(force: false)
        }
    }

    func toggleCandlesticks() {
        showCandlesticks.toggle()
        holoStocksContent.showCandlesticks = showCandlesticks
    }

    func clearScrub() {
        holoStocksContent.clearScrubImmediately()
        scrubbedBar = nil
    }

    func refreshMarketData(force: Bool) {
        marketRefreshCount += 1
        lastMarketRefreshWasForced = force
        applyInstantMarketSnapshotAndFetch(force: force)
    }

    private func applyInstantMarketSnapshotAndFetch(force: Bool) {
        let symbol = selectedSymbol
        let timeframe = selectedTimeframe
        let apiKey = calibrationStore.settings.twelveDataAPIKey
        let needCompare = compareMode
        let peers = MarketSymbolCatalog.comparePeers(for: symbol)

        marketRefreshTask?.cancel()
        marketRefreshTask = Task { @MainActor [weak self] in
            guard let self else { return }

            // Instant uncached snapshot so switching symbols/timeframes triggers 120 Hz morph immediately.
            let instant = await self.marketProvider.instantSnapshot(symbol: symbol, timeframe: timeframe)
            guard !Task.isCancelled else { return }
            self.activeSeries = instant
            self.holoStocksContent.setPrimarySeries(instant, animated: true)

            if needCompare {
                var instantPeers: [MarketSeries] = []
                for p in peers {
                    let s = await self.marketProvider.instantSnapshot(symbol: p, timeframe: timeframe)
                    instantPeers.append(s)
                }
                guard !Task.isCancelled else { return }
                self.holoStocksContent.setCompareSeries(instantPeers)
            }

            // Attempt live Yahoo / Twelve Data refresh in background with silent fallback.
            self.isRefreshingMarketData = true
            let liveSeries = await self.marketProvider.fetchLiveOrFallback(
                symbol: symbol,
                timeframe: timeframe,
                twelveDataAPIKey: apiKey,
                forceRefresh: force
            )
            guard !Task.isCancelled else {
                self.isRefreshingMarketData = false
                return
            }

            if liveSeries != self.activeSeries {
                self.activeSeries = liveSeries
                self.holoStocksContent.setPrimarySeries(liveSeries, animated: true)
            }

            if needCompare {
                var livePeers: [MarketSeries] = []
                for p in peers {
                    if p == symbol {
                        livePeers.append(liveSeries)
                    } else {
                        let s = await self.marketProvider.fetchLiveOrFallback(
                            symbol: p,
                            timeframe: timeframe,
                            twelveDataAPIKey: apiKey,
                            forceRefresh: force
                        )
                        livePeers.append(s)
                    }
                }
                guard !Task.isCancelled else {
                    self.isRefreshingMarketData = false
                    return
                }
                self.holoStocksContent.setCompareSeries(livePeers)
            }

            self.lastMarketError = await self.marketProvider.lastErrorMessage()
            self.isRefreshingMarketData = false
        }
    }

    // MARK: - Holo Mirror Live Tracking, Calibration & Custom .glb Avatars

    nonisolated static let mirrorLiveFrameStalenessSeconds: CFTimeInterval = 0.25
    nonisolated private static let maxMirrorStagedFileCount = 128
    nonisolated private static let maxMirrorStagedTotalBytes: Int64 = 512 * 1024 * 1024
    nonisolated private static let mirrorGLTFCompanionExtensions: Set<String> = [
        "gltf", "bin", "png", "jpg", "jpeg", "webp", "ktx", "ktx2", "bmp", "tga"
    ]

    /// Evaluates one live (filtered ARKit/Vision) or procedural Demo tracking frame and applies it to `holoMirrorContent`.
    func stepMirrorTracking(
        eyeStagePos: SIMD3<Float>,
        presentationTimestamp: CFTimeInterval,
        animationTime: Float
    ) {
        let wasCalibrating = avatarExpressionFilter.isCalibratingNeutral
        let frame: AvatarTrackingFrame

        if isMirrorUsingLiveTracking {
            var raw = arkitEyeProvider.latestAvatarTrackingFrame()
                ?? AvatarTrackingFrame(timestamp: presentationTimestamp, isTracked: false, source: .idle)

            // Guard against stale live frames freezing the bust forever (e.g. camera stall or Vision interruption).
            if raw.isTracked && presentationTimestamp - raw.timestamp > Self.mirrorLiveFrameStalenessSeconds {
                raw.isTracked = false
            }

            // Reset One-Euro state and neutral baseline cleanly when switching between ARKit and Vision backends.
            if raw.isTracked && (raw.source == .arkitTrueDepth || raw.source == .visionLandmarks) {
                if let prevSource = lastMirrorLiveRawSource, prevSource != raw.source {
                    avatarExpressionFilter.reset(clearCalibration: true)
                    syncMirrorCalibrationStateFromFilter(forcePublish: true, timestamp: presentationTimestamp)
                }
                lastMirrorLiveRawSource = raw.source
            }

            frame = avatarExpressionFilter.filter(raw, presentationTimestamp: presentationTimestamp)
        } else {
            frame = avatarDemoDriver.frame(at: presentationTimestamp)
        }

        holoMirrorContent.stageScale = stageScale
        holoMirrorContent.turntableAngle = liveTurntableAngle
        holoMirrorContent.applyTrackingFrame(frame, eyeStagePos: eyeStagePos, time: animationTime)

        syncMirrorMetadataFromContent()

        if mirrorTrackingSource != frame.source {
            mirrorTrackingSource = frame.source
        }

        let finishedCalibration = wasCalibrating
            && !avatarExpressionFilter.isCalibratingNeutral
            && avatarExpressionFilter.hasNeutralCalibration
        let timedOutOrCancelledCalibration = wasCalibrating
            && !avatarExpressionFilter.isCalibratingNeutral
            && !avatarExpressionFilter.hasNeutralCalibration
        syncMirrorCalibrationStateFromFilter(
            forcePublish: finishedCalibration
                || timedOutOrCancelledCalibration
                || (presentationTimestamp - lastMirrorCalibrationPublishTime >= 0.10),
            timestamp: presentationTimestamp
        )
        if finishedCalibration {
            UIImpactFeedbackGenerator(style: .light).impactOccurred()
            showTrackingStatusMessage("Neutral baseline locked")
        }
    }

    func calibrateMirrorNeutral() {
        noteUserInteraction()
        guard isMirrorUsingLiveTracking else {
            showTrackingStatusMessage("Switch to Live camera to calibrate neutral")
            return
        }
        avatarExpressionFilter.beginNeutralCalibration()
        syncMirrorCalibrationStateFromFilter(forcePublish: true)
        showTrackingStatusMessage("Hold neutral expression (1s)…")
    }

    func cancelMirrorNeutralCalibration() {
        noteUserInteraction()
        guard avatarExpressionFilter.isCalibratingNeutral else { return }
        avatarExpressionFilter.cancelNeutralCalibration()
        syncMirrorCalibrationStateFromFilter(forcePublish: true)
        showTrackingStatusMessage("Neutral calibration cancelled")
    }

    func resetMirrorNeutralCalibration() {
        noteUserInteraction()
        avatarExpressionFilter.resetNeutralCalibration()
        syncMirrorCalibrationStateFromFilter(forcePublish: true)
        showTrackingStatusMessage("Neutral calibration cleared")
    }

    private func cancelPendingMirrorCalibrationIfNeeded() {
        guard avatarExpressionFilter.isCalibratingNeutral else { return }
        avatarExpressionFilter.cancelNeutralCalibration()
        syncMirrorCalibrationStateFromFilter(forcePublish: true)
    }

    private func syncMirrorMetadataFromContent() {
        if mirrorAvatarName != holoMirrorContent.activeAvatarName {
            mirrorAvatarName = holoMirrorContent.activeAvatarName
        }
        if mirrorHasCustomAvatar != holoMirrorContent.hasCustomAvatar {
            mirrorHasCustomAvatar = holoMirrorContent.hasCustomAvatar
        }
        if mirrorMorphTargetCount != holoMirrorContent.morphTargetCount {
            mirrorMorphTargetCount = holoMirrorContent.morphTargetCount
        }
        if mirrorJointCount != holoMirrorContent.jointCount {
            mirrorJointCount = holoMirrorContent.jointCount
        }
    }

    private func syncMirrorCalibrationStateFromFilter(
        forcePublish: Bool,
        timestamp: CFTimeInterval = CACurrentMediaTime()
    ) {
        let calibrating = avatarExpressionFilter.isCalibratingNeutral
        let calibrated = avatarExpressionFilter.hasNeutralCalibration
        let progress = avatarExpressionFilter.calibrationProgress

        if isCalibratingMirrorNeutral != calibrating {
            isCalibratingMirrorNeutral = calibrating
        }
        if hasMirrorNeutralCalibration != calibrated {
            hasMirrorNeutralCalibration = calibrated
        }
        if forcePublish || abs(mirrorCalibrationProgress - progress) >= 0.05 {
            if abs(mirrorCalibrationProgress - progress) > 1e-4 {
                mirrorCalibrationProgress = progress
            }
            lastMirrorCalibrationPublishTime = timestamp
        }
    }

    /// Imports a rigged `.glb`/`.gltf` avatar for Holo Mirror, persists it under `Application Support/MirrorAvatars/`,
    /// hot-swaps it onto `holoMirrorContent`, updates published metadata, and switches to `.mirror`.
    func importMirrorAvatar(from url: URL) {
        importMirrorAvatars(from: [url])
    }

    func importMirrorAvatars(from urls: [URL]) {
        guard !urls.isEmpty else { return }
        Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                try await self.loadAndInstallMirrorAvatar(from: urls)
            } catch {
                self.importErrorMessage = error.localizedDescription
            }
        }
    }

    /// Async implementation of Mirror avatar import (used by UI and directly awaitable in unit tests).
    func loadAndInstallMirrorAvatar(from urls: [URL]) async throws {
        guard !urls.isEmpty else {
            throw AssetImportError.emptyAsset
        }
        guard let device else {
            throw AssetImportError.loadFailed("Metal device is unavailable.")
        }

        mirrorRestoreTask?.cancel()
        mirrorRestoreTask = nil
        mirrorAvatarGeneration &+= 1
        let expectedGeneration = mirrorAvatarGeneration
        isImportingMirrorAvatar = true
        defer {
            if mirrorAvatarGeneration == expectedGeneration {
                isImportingMirrorAvatar = false
            }
        }

        let storageDir = self.mirrorAvatarsDirectory
        let deviceBox = SendableAppDeviceBox(device: device)

        let staged = try await Task.detached(priority: .userInitiated) {
            try Self.stageAndLoadMirrorAvatarOffMainThread(
                urls: urls,
                storageDirectory: storageDir,
                device: deviceBox.device
            )
        }.value

        // Commit manifest & prune superseded folders strictly on MainActor after verifying generation parity.
        guard mirrorAvatarGeneration == expectedGeneration else {
            let orphanFolder = staged.stagingFolder
            Task.detached(priority: .utility) {
                try? FileManager.default.removeItem(at: orphanFolder)
            }
            return
        }

        let previousCommittedFolder = committedMirrorAvatarFolderName
        do {
            try Self.commitPersistedMirrorAvatar(
                manifestRelativePath: staged.manifestRelativePath,
                displayName: staged.asset.name,
                newFolderName: staged.folderName,
                previousFolderName: previousCommittedFolder,
                in: storageDir
            )
        } catch {
            try? FileManager.default.removeItem(at: staged.stagingFolder)
            throw error
        }
        committedMirrorAvatarFolderName = staged.folderName

        holoMirrorContent.loadCustomAvatar(from: staged.asset)
        syncMirrorMetadataFromContent()
        setStageMode(.mirror)
        showTrackingStatusMessage("Loaded \(staged.asset.name)")
    }

    func resetMirrorToBuiltInBust() {
        noteUserInteraction()
        mirrorRestoreTask?.cancel()
        mirrorRestoreTask = nil
        mirrorAvatarGeneration &+= 1
        isImportingMirrorAvatar = false
        holoMirrorContent.resetToBuiltInBust(device: device)
        syncMirrorMetadataFromContent()
        Self.clearCommittedPersistedMirrorAvatar(
            committedFolderName: committedMirrorAvatarFolderName,
            in: mirrorAvatarsDirectory
        )
        committedMirrorAvatarFolderName = nil
        showTrackingStatusMessage("Restored built-in Holo Bust")
    }

    private func restorePersistedMirrorAvatarIfNeeded() {
        guard let device else { return }
        let manifestURL = mirrorAvatarsDirectory.appendingPathComponent("active.json", isDirectory: false)
        let fm = FileManager.default
        guard fm.fileExists(atPath: manifestURL.path) else {
            // Sweep any orphaned staging folders from an interrupted launch when no active manifest exists.
            Self.sweepOrphanMirrorFolders(keepingFolderName: nil, in: mirrorAvatarsDirectory)
            return
        }

        guard let data = try? Data(contentsOf: manifestURL),
              let manifest = try? JSONDecoder().decode(PersistedMirrorAvatarManifest.self, from: data)
        else {
            try? fm.removeItem(at: manifestURL)
            Self.sweepOrphanMirrorFolders(keepingFolderName: nil, in: mirrorAvatarsDirectory)
            return
        }

        let targetURL = mirrorAvatarsDirectory.appendingPathComponent(manifest.relativePath, isDirectory: false)
            .standardizedFileURL
        let rootPrefix = mirrorAvatarsDirectory.standardizedFileURL.resolvingSymlinksInPath().path + "/"
        let resolvedPath = targetURL.resolvingSymlinksInPath().path
        let folderName = manifest.relativePath.split(separator: "/").first.map(String.init)

        guard resolvedPath.hasPrefix(rootPrefix),
              fm.fileExists(atPath: resolvedPath)
        else {
            try? fm.removeItem(at: manifestURL)
            Self.sweepOrphanMirrorFolders(keepingFolderName: nil, in: mirrorAvatarsDirectory)
            return
        }

        Self.applyExcludedFromBackup(to: mirrorAvatarsDirectory)
        Self.sweepOrphanMirrorFolders(keepingFolderName: folderName, in: mirrorAvatarsDirectory)
        committedMirrorAvatarFolderName = folderName

        let expectedGeneration = mirrorAvatarGeneration
        let storageDir = self.mirrorAvatarsDirectory
        let packageRootURL = folderName.map { storageDir.appendingPathComponent($0, isDirectory: true) }
        let deviceBox = SendableAppDeviceBox(device: device)
        mirrorRestoreTask = Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                let loaded = try await Task.detached(priority: .utility) {
                    try GLBAvatarImporter.loadRiggedAvatar(
                        from: targetURL,
                        packageRootURL: packageRootURL,
                        device: deviceBox.device
                    )
                }.value
                guard !Task.isCancelled, self.mirrorAvatarGeneration == expectedGeneration else { return }
                self.holoMirrorContent.loadCustomAvatar(from: loaded)
                self.syncMirrorMetadataFromContent()
            } catch {
                // Corrupt or unreadable cached avatar: delete active.json & corrupt folder so future launches don't retry it.
                guard !Task.isCancelled, self.mirrorAvatarGeneration == expectedGeneration else { return }
                Self.clearCommittedPersistedMirrorAvatar(
                    committedFolderName: folderName,
                    in: storageDir
                )
                self.committedMirrorAvatarFolderName = nil
            }
        }
    }

    nonisolated private static func applyExcludedFromBackup(to directoryURL: URL) {
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        var mutableURL = directoryURL
        try? mutableURL.setResourceValues(values)
    }

    nonisolated private static func commitPersistedMirrorAvatar(
        manifestRelativePath: String,
        displayName: String,
        newFolderName: String,
        previousFolderName: String?,
        in storageDirectory: URL
    ) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: storageDirectory, withIntermediateDirectories: true)
        applyExcludedFromBackup(to: storageDirectory)

        let manifest = PersistedMirrorAvatarManifest(
            relativePath: manifestRelativePath,
            displayName: displayName
        )
        let manifestData = try JSONEncoder().encode(manifest)
        let manifestURL = storageDirectory.appendingPathComponent("active.json", isDirectory: false)
        try manifestData.write(to: manifestURL, options: .atomic)

        if let prev = previousFolderName, prev != newFolderName {
            let prevURL = storageDirectory.appendingPathComponent(prev, isDirectory: true)
            try? fm.removeItem(at: prevURL)
        }
    }

    nonisolated private static func clearCommittedPersistedMirrorAvatar(
        committedFolderName: String?,
        in storageDirectory: URL
    ) {
        let fm = FileManager.default
        let manifestURL = storageDirectory.appendingPathComponent("active.json", isDirectory: false)

        var foldersToDelete: Set<String> = []
        if let committedFolderName, !committedFolderName.isEmpty {
            foldersToDelete.insert(committedFolderName)
        }
        if let data = try? Data(contentsOf: manifestURL),
           let manifest = try? JSONDecoder().decode(PersistedMirrorAvatarManifest.self, from: data),
           let manifestFolder = manifest.relativePath.split(separator: "/").first,
           !manifestFolder.isEmpty
        {
            foldersToDelete.insert(String(manifestFolder))
        }

        try? fm.removeItem(at: manifestURL)
        for folder in foldersToDelete {
            let target = storageDirectory.appendingPathComponent(folder, isDirectory: true)
            try? fm.removeItem(at: target)
        }
    }

    nonisolated private static func sweepOrphanMirrorFolders(
        keepingFolderName: String?,
        in storageDirectory: URL
    ) {
        let fm = FileManager.default
        guard let items = try? fm.contentsOfDirectory(at: storageDirectory, includingPropertiesForKeys: nil) else {
            return
        }
        for item in items where item.lastPathComponent != "active.json" && item.lastPathComponent != keepingFolderName {
            try? fm.removeItem(at: item)
        }
    }

    nonisolated static func selectionTargetsGLBAvatar(_ urls: [URL]) -> Bool {
        let fm = FileManager.default
        for url in urls {
            let ext = url.pathExtension.lowercased()
            if ext == "glb" || ext == "gltf" {
                return true
            }
            let didAccess = url.startAccessingSecurityScopedResource()
            defer {
                if didAccess {
                    url.stopAccessingSecurityScopedResource()
                }
            }
            var isDir: ObjCBool = false
            if fm.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue,
               let items = try? fm.contentsOfDirectory(at: url, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])
            {
                if items.contains(where: { ["glb", "gltf"].contains($0.pathExtension.lowercased()) }) {
                    return true
                }
            }
        }
        return false
    }

    nonisolated private static func stageAndLoadMirrorAvatarOffMainThread(
        urls: [URL],
        storageDirectory: URL,
        device: MTLDevice
    ) throws -> StagedMirrorAvatarResult {
        var accessedURLs: [URL] = []
        accessedURLs.reserveCapacity(urls.count)
        for url in urls {
            if url.startAccessingSecurityScopedResource() {
                accessedURLs.append(url)
            }
        }
        defer {
            for url in accessedURLs {
                url.stopAccessingSecurityScopedResource()
            }
        }

        let fm = FileManager.default
        try fm.createDirectory(at: storageDirectory, withIntermediateDirectories: true)
        applyExcludedFromBackup(to: storageDirectory)

        let avatarID = UUID().uuidString
        let stagingFolder = storageDirectory.appendingPathComponent(avatarID, isDirectory: true)
        try fm.createDirectory(at: stagingFolder, withIntermediateDirectories: true)

        do {
            // Collect candidate regular files (single file, multi-file, or folder) filtered to glTF/GLB asset types.
            struct StagedCandidate {
                let sourceURL: URL
                let relativePath: String
            }
            var allFiles: [StagedCandidate] = []
            let allowedFolderExtensions = mirrorGLTFCompanionExtensions.union(["glb"])

            if urls.count == 1 {
                let resolved = urls[0].standardizedFileURL.resolvingSymlinksInPath()
                var isDir: ObjCBool = false
                if fm.fileExists(atPath: resolved.path, isDirectory: &isDir), isDir.boolValue {
                    let rootPrefix = resolved.path.hasSuffix("/") ? resolved.path : resolved.path + "/"
                    if let enumerator = fm.enumerator(
                        at: resolved,
                        includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey],
                        options: [.skipsHiddenFiles]
                    ) {
                        for case let item as URL in enumerator {
                            if allFiles.count >= maxMirrorStagedFileCount { break }
                            let resItem = item.standardizedFileURL.resolvingSymlinksInPath()
                            guard resItem.path.hasPrefix(rootPrefix) else { continue }
                            var itemIsDir: ObjCBool = false
                            guard fm.fileExists(atPath: resItem.path, isDirectory: &itemIsDir), !itemIsDir.boolValue else { continue }
                            let ext = resItem.pathExtension.lowercased()
                            guard allowedFolderExtensions.contains(ext) else { continue }
                            let rel = String(resItem.path.dropFirst(rootPrefix.count))
                            if !rel.isEmpty {
                                allFiles.append(StagedCandidate(sourceURL: resItem, relativePath: rel))
                            }
                        }
                    }
                } else {
                    let safeName = resolved.lastPathComponent.isEmpty ? "avatar.glb" : resolved.lastPathComponent
                    allFiles.append(StagedCandidate(sourceURL: resolved, relativePath: safeName))
                }
            } else {
                for url in urls {
                    let resolved = url.standardizedFileURL.resolvingSymlinksInPath()
                    var isDir: ObjCBool = false
                    guard fm.fileExists(atPath: resolved.path, isDirectory: &isDir), !isDir.boolValue else { continue }
                    let ext = resolved.pathExtension.lowercased()
                    guard allowedFolderExtensions.contains(ext) else { continue }
                    let safeName = resolved.lastPathComponent
                    guard !safeName.isEmpty, safeName != ".", safeName != ".." else { continue }
                    allFiles.append(StagedCandidate(sourceURL: resolved, relativePath: safeName))
                }
            }

            // Pick primary .glb (preferred) or .gltf file
            let primaryCandidate = allFiles
                .filter { ["glb", "gltf"].contains($0.sourceURL.pathExtension.lowercased()) }
                .min { lhs, rhs in
                    let lhsRank = lhs.sourceURL.pathExtension.lowercased() == "glb" ? 0 : 1
                    let rhsRank = rhs.sourceURL.pathExtension.lowercased() == "glb" ? 0 : 1
                    if lhsRank != rhsRank { return lhsRank < rhsRank }
                    return lhs.relativePath.localizedStandardCompare(rhs.relativePath) == .orderedAscending
                }

            guard let primary = primaryCandidate else {
                let fallbackExt = urls.first?.pathExtension.lowercased() ?? "file"
                throw AssetImportError.unsupportedFormat(fallbackExt.isEmpty ? "file" : fallbackExt)
            }

            let stagingRootPath = stagingFolder.standardizedFileURL.resolvingSymlinksInPath().path
            let stagingPrefix = stagingRootPath + "/"
            var copiedRelativePaths: Set<String> = []
            var copiedFilesCount: Int = 0
            var copiedBytesTotal: Int64 = 0

            func streamCopyWithBudget(from src: URL, relativePath: String, required: Bool) throws {
                guard !copiedRelativePaths.contains(relativePath) else { return }
                if copiedFilesCount >= maxMirrorStagedFileCount {
                    if required {
                        throw AssetImportError.loadFailed("Avatar package exceeds the \(maxMirrorStagedFileCount)-file staging limit.")
                    }
                    return
                }

                if let attrs = try? fm.attributesOfItem(atPath: src.path),
                   let fileSize = attrs[.size] as? NSNumber,
                   copiedBytesTotal + fileSize.int64Value > maxMirrorStagedTotalBytes
                {
                    if required {
                        throw AssetImportError.loadFailed("Avatar exceeds the 512 MB staging size limit.")
                    }
                    return
                }

                let dest = stagingFolder.appendingPathComponent(relativePath, isDirectory: false).standardizedFileURL
                let destParent = dest.deletingLastPathComponent()
                try fm.createDirectory(at: destParent, withIntermediateDirectories: true)
                let resolvedDestParent = destParent.resolvingSymlinksInPath().path
                guard resolvedDestParent == stagingRootPath || resolvedDestParent.hasPrefix(stagingPrefix) else {
                    return
                }
                if fm.fileExists(atPath: dest.path) {
                    try fm.removeItem(at: dest)
                }

                let readHandle: FileHandle
                do {
                    readHandle = try FileHandle(forReadingFrom: src)
                } catch {
                    if required { throw error }
                    return
                }
                defer { try? readHandle.close() }

                guard fm.createFile(atPath: dest.path, contents: nil) else {
                    throw AssetImportError.loadFailed("Could not stage '\(relativePath)'.")
                }
                let writeHandle = try FileHandle(forWritingTo: dest)
                defer { try? writeHandle.close() }

                var fileBytes: Int64 = 0
                let chunkSize = 256 * 1024
                while let data = try readHandle.read(upToCount: chunkSize), !data.isEmpty {
                    if copiedBytesTotal + fileBytes + Int64(data.count) > maxMirrorStagedTotalBytes {
                        try? fm.removeItem(at: dest)
                        if required {
                            throw AssetImportError.loadFailed("Avatar exceeds the 512 MB staging size limit.")
                        }
                        return
                    }
                    try writeHandle.write(contentsOf: data)
                    fileBytes += Int64(data.count)
                }

                copiedRelativePaths.insert(relativePath)
                copiedFilesCount += 1
                copiedBytesTotal += fileBytes
            }

            // Copy primary avatar file first.
            try streamCopyWithBudget(from: primary.sourceURL, relativePath: primary.relativePath, required: true)

            let primaryExt = primary.sourceURL.pathExtension.lowercased()
            if primaryExt == "gltf" {
                // Stage allowed companion files from folder/multi-file selection within the 512 MB budget.
                for item in allFiles where item.relativePath != primary.relativePath {
                    let itemExt = item.sourceURL.pathExtension.lowercased()
                    guard mirrorGLTFCompanionExtensions.contains(itemExt) else { continue }
                    try? streamCopyWithBudget(from: item.sourceURL, relativePath: item.relativePath, required: false)
                }

                // Resolve every external buffer/image URI in the .gltf JSON; surface an explicit error when
                // iOS sandbox scope blocks sibling files on a single-file .gltf pick.
                if let gltfData = try? Data(contentsOf: primary.sourceURL),
                   let json = try? JSONSerialization.jsonObject(with: gltfData) as? [String: Any]
                {
                    let gltfDir = primary.sourceURL.deletingLastPathComponent().standardizedFileURL.resolvingSymlinksInPath()
                    let gltfPrefix = gltfDir.path.hasSuffix("/") ? gltfDir.path : gltfDir.path + "/"
                    let primaryRelDir = (primary.relativePath as NSString).deletingLastPathComponent

                    var uris: [String] = []
                    if let buffers = json["buffers"] as? [[String: Any]] {
                        uris.append(contentsOf: buffers.compactMap { $0["uri"] as? String })
                    }
                    if let images = json["images"] as? [[String: Any]] {
                        uris.append(contentsOf: images.compactMap { $0["uri"] as? String })
                    }
                    for raw in uris {
                        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !trimmed.isEmpty,
                              !trimmed.lowercased().hasPrefix("data:"),
                              !trimmed.lowercased().hasPrefix("http://"),
                              !trimmed.lowercased().hasPrefix("https://"),
                              !trimmed.hasPrefix("/")
                        else { continue }

                        let decoded = (trimmed.removingPercentEncoding ?? trimmed).replacingOccurrences(of: "\\", with: "/")
                        let destRel = primaryRelDir.isEmpty ? decoded : "\(primaryRelDir)/\(decoded)"
                        let stagedCompanionURL = stagingFolder.appendingPathComponent(destRel, isDirectory: false).standardizedFileURL
                        if copiedRelativePaths.contains(destRel) || fm.fileExists(atPath: stagedCompanionURL.path) {
                            continue
                        }

                        let candidate = gltfDir.appendingPathComponent(decoded).standardizedFileURL.resolvingSymlinksInPath()
                        guard candidate.path.hasPrefix(gltfPrefix) else { continue }

                        if fm.isReadableFile(atPath: candidate.path) {
                            let relUnderGltf = String(candidate.path.dropFirst(gltfPrefix.count))
                            if !relUnderGltf.isEmpty {
                                let safeDestRel = primaryRelDir.isEmpty ? relUnderGltf : "\(primaryRelDir)/\(relUnderGltf)"
                                try streamCopyWithBudget(from: candidate, relativePath: safeDestRel, required: true)
                            }
                        } else {
                            throw AssetImportError.loadFailed(
                                "Cannot access external glTF resource '\(trimmed)'. Select the folder containing the .gltf and its .bin/textures, or use a self-contained .glb file."
                            )
                        }
                    }
                }
            }
            // Note: For self-contained `.glb`, we intentionally copy ONLY the primary `.glb` file (no sibling sweep).

            let stagedModelURL = stagingFolder.appendingPathComponent(primary.relativePath, isDirectory: false)
            let loaded = try GLBAvatarImporter.loadRiggedAvatar(
                from: stagedModelURL,
                packageRootURL: stagingFolder,
                device: device
            )

            return StagedMirrorAvatarResult(
                asset: loaded,
                stagingFolder: stagingFolder,
                folderName: avatarID,
                manifestRelativePath: "\(avatarID)/\(primary.relativePath)"
            )
        } catch {
            try? fm.removeItem(at: stagingFolder)
            throw error
        }
    }

    // MARK: - Imported 3D Assets

    func importAsset(from url: URL) {
        importAssets(from: [url])
    }

    func importAssets(from urls: [URL]) {
        guard !urls.isEmpty else { return }
        if stageMode == .mirror && Self.selectionTargetsGLBAvatar(urls) {
            importMirrorAvatars(from: urls)
            return
        }
        guard let device else {
            importErrorMessage = "Metal device is unavailable."
            return
        }
        Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                let record = try await self.assetLibrary.importFiles(at: urls, device: device)
                let content = try await self.assetLibrary.loadContent(for: record, device: device)
                self.selectedAssetRecordID = record.id
                self.activeImportedContent = content
                self.stageMode = .assets
            } catch {
                self.importErrorMessage = error.localizedDescription
            }
        }
    }

    func selectImportedAsset(_ record: ImportedAssetRecord) {
        guard let device else { return }
        selectedAssetRecordID = record.id
        Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                let content = try await self.assetLibrary.loadContent(for: record, device: device)
                guard self.selectedAssetRecordID == record.id else { return }
                self.activeImportedContent = content
            } catch {
                self.importErrorMessage = error.localizedDescription
            }
        }
    }

    func deleteImportedAsset(_ record: ImportedAssetRecord) {
        do {
            try assetLibrary.delete(record)
        } catch {
            importErrorMessage = "Failed to delete asset: \(error.localizedDescription)"
            return
        }
        if selectedAssetRecordID == record.id {
            activeImportedContent = nil
            selectedAssetRecordID = nil
            if let next = assetLibrary.records.first {
                selectImportedAsset(next)
            }
        }
    }

    // MARK: - Calibration & Manual Tripod Helpers

    func setManualEyeAxisMeters(x: Float? = nil, y: Float? = nil, z: Float? = nil) {
        var pos = calibrationStore.settings.manualEyeMeters
        if let x { pos.x = x }
        if let y { pos.y = y }
        if let z { pos.z = z }
        calibrationStore.settings.manualEyeMeters = pos
        manualEyeProvider.setManualPositionMeters(pos)
    }

    func resetManualViewpoint() {
        manualEyeProvider.resetToNeutral(geometry: stageGeometry)
        calibrationStore.settings.manualEyeMeters = manualEyeProvider.currentEyeMeters
    }

    func resetAllCalibration() {
        calibrationStore.reset()
        manualEyeProvider.setManualPositionMeters(calibrationStore.settings.manualEyeMeters)
        posePredictor.reset()
        syncGeometryFromState()
    }

    func exportDiagnosticsJSON() -> String {
        calibrationStore.exportJSON(telemetry: posePredictor.telemetry, geometry: stageGeometry)
    }
}
