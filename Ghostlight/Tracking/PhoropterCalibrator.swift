import Combine
import Foundation
import simd

enum PhoropterChoice: Sendable {
    case prefer1
    case prefer2
    case same
}

enum PhoropterLens: Sendable {
    case lens1
    case lens2
    case original
}

enum EyeExamTab: String, CaseIterable, Identifiable, Sendable {
    case guided = "A/B Exam"
    case sway = "Sway Lock"
    case lab = "Dial Lab"

    var id: String { rawValue }
}

enum CalibrationPreset: String, CaseIterable, Identifiable, Sendable {
    case centerLocked = "Center-Locked"
    case glassPlane = "Glass Plane"
    case physicalRoom = "Physical Room"
    case resetDefaults = "Defaults"

    var id: String { rawValue }
}

struct SwayCalibrationSample: Equatable, Sendable {
    let headXMm: Float
    let driftXMm: Float
}

/// Live & recorded horizontal sway drift telemetry summary used by the Eye Exam Sway Lock tab
/// to quantify residual drift across the upright glass and diagnose its optical root cause.
struct SwayCalibrationSummary: Equatable, Sendable {
    var sampleCount: Int = 0
    var minHeadXMm: Float = 0.0
    var maxHeadXMm: Float = 0.0
    var headTravelMm: Float = 0.0
    var minDriftXMm: Float = 0.0
    var maxDriftXMm: Float = 0.0
    var peakAbsDriftXMm: Float = 0.0
    var latestHeadXMm: Float = 0.0
    var latestDriftXMm: Float = 0.0
    /// `true` when positive covariance between head X and projected wall drift X shows the object
    /// slides in the same direction as the user's head (typically inverted Flip X or too far behind glass).
    var movesWithHead: Bool = false
    /// Normalized Pearson correlation `r ∈ [-1, +1]` between head X and wall drift X.
    var headDriftCorrelation: Float = 0.0

    var diagnosisLabel: String {
        if sampleCount < 3 || headTravelMm < 15.0 {
            return "Move head slowly left & right (~10 cm)"
        }
        if peakAbsDriftXMm <= 2.0 {
            return "LOCKED ON CENTER"
        }
        if movesWithHead {
            return "Moving WITH head (try Flip X or pull Depth Z forward)"
        }
        return "Shifting opposite head (raise Center Lock / push Depth Z back)"
    }
}

/// 1D Bayesian Bradley-Terry pairwise preference estimator ("1 or 2?") over a 201-bin uniform grid.
///
/// Selects symmetric `(q22, q78)` quantile pairs separated by at least `jnd * 1.2`,
/// uses a `6%` lapse rate so accidental mis-taps recover gracefully, supports Gaussian tie updates
/// on `.same`, and stores O(1) history snapshots for exact `undo()`.
struct BayesianPhoropter1D: Sendable {
    static let binCount: Int = 201

    let minValue: Float
    let maxValue: Float
    let jnd: Float
    let maxRounds: Int
    let lapseRate: Float

    private let grid: [Double]
    private var posterior: [Double]
    private(set) var roundCount: Int = 0
    private(set) var lens1Value: Float = 0.0
    private(set) var lens2Value: Float = 0.0

    private struct HistorySnapshot: Sendable {
        let posterior: [Double]
        let roundCount: Int
        let lens1Value: Float
        let lens2Value: Float
    }

    private var history: [HistorySnapshot] = []

    init(
        minValue: Float,
        maxValue: Float,
        jnd: Float,
        maxRounds: Int = 5,
        lapseRate: Float = 0.06
    ) {
        let lo = min(minValue, maxValue)
        let hi = max(maxValue, lo + 1e-4)
        self.minValue = lo
        self.maxValue = hi
        self.jnd = max(jnd, 1e-4)
        self.maxRounds = max(maxRounds, 1)
        self.lapseRate = min(max(lapseRate, 0.0), 0.45)

        let n = Self.binCount
        var g: [Double] = []
        g.reserveCapacity(n)
        let step = Double(hi - lo) / Double(n - 1)
        for i in 0..<n {
            g.append(Double(lo) + step * Double(i))
        }
        self.grid = g
        self.posterior = Array(repeating: 1.0 / Double(n), count: n)
        recomputeLensPair()
    }

    var canUndo: Bool {
        !history.isEmpty
    }

    var posteriorMean: Float {
        var mean: Double = 0.0
        for i in 0..<grid.count {
            mean += grid[i] * posterior[i]
        }
        return Float(mean)
    }

    var posteriorStdDev: Float {
        let m = Double(posteriorMean)
        var variance: Double = 0.0
        for i in 0..<grid.count {
            let d = grid[i] - m
            variance += d * d * posterior[i]
        }
        return Float(sqrt(max(variance, 0.0)))
    }

    var isConverged: Bool {
        (2.0 * posteriorStdDev <= jnd) || (roundCount >= maxRounds)
    }

    mutating func record(_ choice: PhoropterChoice) {
        history.append(
            HistorySnapshot(
                posterior: posterior,
                roundCount: roundCount,
                lens1Value: lens1Value,
                lens2Value: lens2Value
            )
        )

        let a = Double(lens1Value)
        let b = Double(lens2Value)
        let sigma = max(Double(jnd) * 1.2, abs(b - a) * 0.12)
        let lapse = Double(lapseRate)

        var total: Double = 0.0
        switch choice {
        case .prefer1:
            for i in 0..<grid.count {
                let theta = grid[i]
                let d1 = abs(theta - a)
                let d2 = abs(theta - b)
                let exponent = min(max((d1 - d2) / sigma, -40.0), 40.0)
                let p1 = 1.0 / (1.0 + exp(exponent))
                let likelihood = (1.0 - lapse) * p1 + 0.5 * lapse
                posterior[i] *= likelihood
                total += posterior[i]
            }
        case .prefer2:
            for i in 0..<grid.count {
                let theta = grid[i]
                let d1 = abs(theta - a)
                let d2 = abs(theta - b)
                let exponent = min(max((d2 - d1) / sigma, -40.0), 40.0)
                let p2 = 1.0 / (1.0 + exp(exponent))
                let likelihood = (1.0 - lapse) * p2 + 0.5 * lapse
                posterior[i] *= likelihood
                total += posterior[i]
            }
        case .same:
            let mid = 0.5 * (a + b)
            let sigmaTie = max(abs(b - a) * 0.35, sigma * 0.75)
            let invTwoVar = 1.0 / (2.0 * sigmaTie * sigmaTie)
            for i in 0..<grid.count {
                let diff = grid[i] - mid
                let gaussian = exp(-diff * diff * invTwoVar)
                let likelihood = (1.0 - lapse) * gaussian + 0.5 * lapse
                posterior[i] *= likelihood
                total += posterior[i]
            }
        }

        if total > 1e-18 && total.isFinite {
            let invTotal = 1.0 / total
            for i in 0..<posterior.count {
                posterior[i] *= invTotal
            }
        } else {
            let uniform = 1.0 / Double(posterior.count)
            for i in 0..<posterior.count {
                posterior[i] = uniform
            }
        }

        roundCount += 1
        recomputeLensPair()
    }

    @discardableResult
    mutating func undo() -> Bool {
        guard let previous = history.popLast() else { return false }
        posterior = previous.posterior
        roundCount = previous.roundCount
        lens1Value = previous.lens1Value
        lens2Value = previous.lens2Value
        return true
    }

    private func quantile(_ q: Double) -> Float {
        var cumulative: Double = 0.0
        for i in 0..<grid.count {
            cumulative += posterior[i]
            if cumulative >= q {
                return Float(grid[i])
            }
        }
        return maxValue
    }

    private mutating func recomputeLensPair() {
        var low = quantile(0.22)
        var high = quantile(0.78)
        let minSep = min(jnd * 1.2, maxValue - minValue)

        if high - low < minSep {
            let center = posteriorMean
            low = max(minValue, center - minSep * 0.5)
            high = min(maxValue, low + minSep)
            low = max(minValue, high - minSep)
        }

        lens1Value = low
        lens2Value = high
    }
}

enum PhoropterStage: Int, CaseIterable, Identifiable, Sendable {
    case flipX = 0
    case centerLock
    case stageDepthZ
    case seatedMode
    case cameraPitch
    case cameraOffsetX
    case parallaxGain
    case hingeOffset
    case backdropMode
    case complete

    var id: Int { rawValue }
    static let activeStageCount: Int = 9

    static var activeStages: [PhoropterStage] {
        allCases.filter { $0 != .complete }
    }
}

/// Interactive Optometrist A/B Phoropter, Sway Lock analyzer, and live Precision Dial Lab
/// guiding the user to dial in horizontal parity, analytic Center Lock, zero-parallax Depth Z,
/// decoupled X/Y parallax gain, tracking mode, vertical pitch, center alignment, hinge offset,
/// and stage room backdrop.
@MainActor
final class PhoropterSession: ObservableObject {
    @Published var activeTab: EyeExamTab = .guided
    @Published var linkParallaxXY: Bool = true
    @Published private(set) var stage: PhoropterStage = .flipX
    @Published private(set) var activeLens: PhoropterLens = .lens1
    @Published var autoFlipEnabled: Bool = false
    @Published private(set) var roundInStage: Int = 1
    @Published private(set) var workingSettings: CalibrationSettings
    @Published private(set) var originalSettings: CalibrationSettings
    @Published private(set) var baselineRawCamMm: SIMD3<Float>?
    @Published private(set) var isRecordingSway: Bool = false
    @Published private(set) var swaySummary: SwayCalibrationSummary = SwayCalibrationSummary()
    @Published private(set) var liveHeadXMm: Float = 0.0
    @Published private(set) var liveDriftXMm: Float = 0.0

    private var centerLockEstimator = BayesianPhoropter1D(minValue: 0.0, maxValue: 1.0, jnd: 0.10, maxRounds: 4)
    private var stageDepthZEstimator = BayesianPhoropter1D(minValue: -0.065, maxValue: 0.025, jnd: 0.006, maxRounds: 4)
    private var pitchEstimator = BayesianPhoropter1D(minValue: 6.0, maxValue: 48.0, jnd: 2.0, maxRounds: 5)
    private var offsetXEstimator = PhoropterSession.makeOffsetXEstimator(autoCenterSeated: false)
    private var parallaxEstimator = BayesianPhoropter1D(minValue: 0.70, maxValue: 1.85, jnd: 0.12, maxRounds: 4)
    private var hingeEstimator = BayesianPhoropter1D(minValue: -12.0, maxValue: 18.0, jnd: 1.5, maxRounds: 4)

    private var recordedSwaySamples: [SwayCalibrationSample] = []
    private static let maxRecordedSwaySamples: Int = 600
    private static let maxUndoSnapshots: Int = 64

    private static func makeOffsetXEstimator(autoCenterSeated: Bool) -> BayesianPhoropter1D {
        if autoCenterSeated {
            return BayesianPhoropter1D(minValue: -0.080, maxValue: 0.080, jnd: 0.006, maxRounds: 5)
        } else {
            return BayesianPhoropter1D(minValue: -0.140, maxValue: 0.160, jnd: 0.010, maxRounds: 5)
        }
    }

    private struct SessionUndoSnapshot: Sendable {
        let activeTab: EyeExamTab
        let linkParallaxXY: Bool
        let stage: PhoropterStage
        let activeLens: PhoropterLens
        let roundInStage: Int
        let workingSettings: CalibrationSettings
        let centerLockEstimator: BayesianPhoropter1D
        let stageDepthZEstimator: BayesianPhoropter1D
        let pitchEstimator: BayesianPhoropter1D
        let offsetXEstimator: BayesianPhoropter1D
        let parallaxEstimator: BayesianPhoropter1D
        let hingeEstimator: BayesianPhoropter1D
    }

    private var undoStack: [SessionUndoSnapshot] = []
    private var isSliderDragActive: Bool = false
    private var hasPushedDragSnapshot: Bool = false

    init(initialSettings: CalibrationSettings = CalibrationSettings()) {
        self.workingSettings = initialSettings
        self.originalSettings = initialSettings
        self.linkParallaxXY = abs(initialSettings.parallaxGain - initialSettings.verticalParallaxGain) < 1e-3
    }

    var isComplete: Bool {
        stage == .complete
    }

    var canUndo: Bool {
        !undoStack.isEmpty
    }

    var stageIndexDisplay: String {
        switch stage {
        case .complete:
            return "Done"
        default:
            return "\(stage.rawValue + 1) / \(PhoropterStage.activeStageCount)"
        }
    }

    var stageTitle: String {
        switch stage {
        case .flipX:
            return "Left / Right"
        case .centerLock:
            return "Center Lock"
        case .stageDepthZ:
            return "Depth Plane Z"
        case .seatedMode:
            return "Tracking Mode"
        case .cameraPitch:
            return "Vertical Height"
        case .cameraOffsetX:
            return "Straighten Center"
        case .parallaxGain:
            return "3D Depth Feel"
        case .hingeOffset:
            return "Fold Alignment"
        case .backdropMode:
            return "Stage Room"
        case .complete:
            return "Prescription Ready"
        }
    }

    var instructionText: String {
        switch stage {
        case .flipX:
            return "Lean left and right — which lens moves naturally like a real object?"
        case .centerLock:
            return "Move your head left and right — which lens keeps the object locked dead-center?"
        case .stageDepthZ:
            return "Sway side to side — which depth plane feels anchored cleanest in the glass?"
        case .seatedMode:
            return "Relax in your seat — prefer Physical Room or Auto-Center?"
        case .cameraPitch:
            return "Which lens lifts the Droid cleanly up the screen?"
        case .cameraOffsetX:
            return "Sit centered — which lens stands the Droid bolt upright without leaning left or right?"
        case .parallaxGain:
            return "Lean gently side to side — which lens feels most solidly 3D?"
        case .hingeOffset:
            return "Look across the fold crease — which lens keeps the diagonal straightest?"
        case .backdropMode:
            return "Look past the fold — prefer Deep Room depth or Flat Wall?"
        case .complete:
            return "Hold Before to compare, then Save & Done."
        }
    }

    var lens1Label: String {
        switch stage {
        case .flipX:
            return "Normal"
        case .centerLock:
            return String(format: "%.0f%%", centerLockEstimator.lens1Value * 100.0)
        case .stageDepthZ:
            return String(format: "%+.0f mm", stageDepthZEstimator.lens1Value * 1000.0)
        case .cameraPitch:
            return String(format: "%+.1f°", pitchEstimator.lens1Value)
        case .cameraOffsetX:
            return String(format: "%+.0f mm", offsetXEstimator.lens1Value * 1000.0)
        case .parallaxGain:
            return String(format: "%.2f×", parallaxEstimator.lens1Value)
        case .hingeOffset:
            return String(format: "%+.1f°", hingeEstimator.lens1Value)
        case .seatedMode:
            return "Physical Room"
        case .backdropMode:
            return "Deep Room"
        case .complete:
            return "After"
        }
    }

    var lens2Label: String {
        switch stage {
        case .flipX:
            return "Flipped"
        case .centerLock:
            return String(format: "%.0f%%", centerLockEstimator.lens2Value * 100.0)
        case .stageDepthZ:
            return String(format: "%+.0f mm", stageDepthZEstimator.lens2Value * 1000.0)
        case .cameraPitch:
            return String(format: "%+.1f°", pitchEstimator.lens2Value)
        case .cameraOffsetX:
            return String(format: "%+.0f mm", offsetXEstimator.lens2Value * 1000.0)
        case .parallaxGain:
            return String(format: "%.2f×", parallaxEstimator.lens2Value)
        case .hingeOffset:
            return String(format: "%+.1f°", hingeEstimator.lens2Value)
        case .seatedMode:
            return "Auto-Center"
        case .backdropMode:
            return "Flat Wall"
        case .complete:
            return "Before"
        }
    }

    var recommendedContentTag: String {
        switch stage {
        case .flipX, .centerLock, .stageDepthZ, .seatedMode, .cameraPitch, .cameraOffsetX, .parallaxGain:
            return "droid"
        case .hingeOffset:
            return "calibration"
        case .backdropMode, .complete:
            return "stocks"
        }
    }

    func begin(
        from current: CalibrationSettings,
        baselineRawCamMm: SIMD3<Float>?,
        initialTab: EyeExamTab = .guided
    ) {
        self.originalSettings = current
        var seeded = current
        // Apply guided A/B walkthrough seed only when starting in `.guided`; preserve saved Dial Lab
        // pitch (< 24°) and seated trim X verbatim when opening `.sway` or `.lab`.
        if initialTab == .guided {
            let currentPitch = current.cameraPitchOffsetDegrees.isFinite ? current.cameraPitchOffsetDegrees : 24.0
            seeded.cameraPitchOffsetDegrees = min(max(currentPitch, 24.0), 48.0)
            seeded.seatedTrimXMeters = 0.0
        }
        self.workingSettings = seeded
        self.baselineRawCamMm = baselineRawCamMm
        self.activeTab = initialTab
        self.linkParallaxXY = abs(current.parallaxGain - current.verticalParallaxGain) < 1e-3
        self.stage = .flipX
        self.activeLens = .lens1
        self.autoFlipEnabled = false
        self.roundInStage = 1
        self.undoStack.removeAll(keepingCapacity: true)
        self.isSliderDragActive = false
        self.hasPushedDragSnapshot = false
        resetSwayRecording()

        self.centerLockEstimator = BayesianPhoropter1D(minValue: 0.0, maxValue: 1.0, jnd: 0.10, maxRounds: 4)
        self.stageDepthZEstimator = BayesianPhoropter1D(minValue: -0.065, maxValue: 0.025, jnd: 0.006, maxRounds: 4)
        self.pitchEstimator = BayesianPhoropter1D(minValue: 6.0, maxValue: 48.0, jnd: 2.0, maxRounds: 5)
        self.offsetXEstimator = Self.makeOffsetXEstimator(autoCenterSeated: seeded.autoCenterSeated)
        self.parallaxEstimator = BayesianPhoropter1D(minValue: 0.70, maxValue: 1.85, jnd: 0.12, maxRounds: 4)
        self.hingeEstimator = BayesianPhoropter1D(minValue: -12.0, maxValue: 18.0, jnd: 1.5, maxRounds: 4)
    }

    func jumpToStage(_ target: PhoropterStage) {
        pushUndoSnapshot()
        activeTab = .guided
        stage = target
        roundInStage = 1
        activeLens = .lens1
        if target == .cameraOffsetX {
            offsetXEstimator = Self.makeOffsetXEstimator(autoCenterSeated: workingSettings.autoCenterSeated)
        }
        if target == .complete {
            autoFlipEnabled = false
        }
    }

    func selectLens(_ lens: PhoropterLens) {
        activeLens = lens
    }

    func toggleLens() {
        switch activeLens {
        case .lens1:
            activeLens = .lens2
        case .lens2, .original:
            activeLens = .lens1
        }
    }

    func choose(_ choice: PhoropterChoice) {
        guard stage != .complete else { return }
        pushUndoSnapshot()

        switch stage {
        case .flipX:
            if choice == .prefer1 {
                workingSettings.flipHorizontalTracking = false
            } else if choice == .prefer2 {
                workingSettings.flipHorizontalTracking = true
            }
            advanceStage()

        case .centerLock:
            centerLockEstimator.record(choice)
            workingSettings.centerLockStrength = min(max(centerLockEstimator.posteriorMean, 0.0), 1.0)
            if choice == .same || centerLockEstimator.isConverged {
                advanceStage()
            } else {
                roundInStage = centerLockEstimator.roundCount + 1
                activeLens = .lens1
            }

        case .stageDepthZ:
            stageDepthZEstimator.record(choice)
            workingSettings.stageDepthOffsetMeters = min(
                max(stageDepthZEstimator.posteriorMean, PosePredictor.minStageDepthOffsetMeters),
                PosePredictor.maxStageDepthOffsetMeters
            )
            if choice == .same || stageDepthZEstimator.isConverged {
                advanceStage()
            } else {
                roundInStage = stageDepthZEstimator.roundCount + 1
                activeLens = .lens1
            }

        case .cameraPitch:
            pitchEstimator.record(choice)
            workingSettings.cameraPitchOffsetDegrees = pitchEstimator.posteriorMean
            if choice == .same || pitchEstimator.isConverged {
                advanceStage()
            } else {
                roundInStage = pitchEstimator.roundCount + 1
                activeLens = .lens1
            }

        case .cameraOffsetX:
            offsetXEstimator.record(choice)
            if workingSettings.autoCenterSeated {
                workingSettings.seatedTrimXMeters = offsetXEstimator.posteriorMean
            } else {
                workingSettings.cameraOffsetMeters.x = offsetXEstimator.posteriorMean
            }
            if choice == .same || offsetXEstimator.isConverged {
                advanceStage()
            } else {
                roundInStage = offsetXEstimator.roundCount + 1
                activeLens = .lens1
            }

        case .parallaxGain:
            parallaxEstimator.record(choice)
            workingSettings.parallaxGain = parallaxEstimator.posteriorMean
            if linkParallaxXY {
                workingSettings.verticalParallaxGain = parallaxEstimator.posteriorMean
            }
            if choice == .same || parallaxEstimator.isConverged {
                advanceStage()
            } else {
                roundInStage = parallaxEstimator.roundCount + 1
                activeLens = .lens1
            }

        case .hingeOffset:
            hingeEstimator.record(choice)
            workingSettings.hingeAngleOffsetDegrees = hingeEstimator.posteriorMean
            if choice == .same || hingeEstimator.isConverged {
                advanceStage()
            } else {
                roundInStage = hingeEstimator.roundCount + 1
                activeLens = .lens1
            }

        case .seatedMode:
            if choice == .prefer1 {
                workingSettings.autoCenterSeated = false
            } else if choice == .prefer2 {
                workingSettings.autoCenterSeated = true
            }
            configureOffsetXForSeatedMode()
            advanceStage()

        case .backdropMode:
            if choice == .prefer1 {
                workingSettings.backWallMode = .deepRoom
            } else if choice == .prefer2 {
                workingSettings.backWallMode = .coplanar
            }
            advanceStage()

        case .complete:
            break
        }
    }

    func undo() {
        guard let snap = undoStack.popLast() else { return }
        isSliderDragActive = false
        hasPushedDragSnapshot = false
        activeTab = snap.activeTab
        linkParallaxXY = snap.linkParallaxXY
        stage = snap.stage
        activeLens = snap.activeLens
        roundInStage = snap.roundInStage
        workingSettings = snap.workingSettings
        centerLockEstimator = snap.centerLockEstimator
        stageDepthZEstimator = snap.stageDepthZEstimator
        pitchEstimator = snap.pitchEstimator
        offsetXEstimator = snap.offsetXEstimator
        parallaxEstimator = snap.parallaxEstimator
        hingeEstimator = snap.hingeEstimator
    }

    func skipStage() {
        guard stage != .complete else { return }
        pushUndoSnapshot()
        if stage == .seatedMode {
            configureOffsetXForSeatedMode()
        }
        advanceStage()
    }

    // MARK: - Live Precision Dial Lab & Preset Controls

    /// Marks the beginning of a continuous slider drag so multiple drag updates coalesce into a single Undo step.
    func beginSliderEdit() {
        isSliderDragActive = true
        hasPushedDragSnapshot = false
    }

    /// Marks the end of a continuous slider drag.
    func endSliderEdit() {
        isSliderDragActive = false
        hasPushedDragSnapshot = false
    }

    private func pushLiveEditSnapshotIfNeeded() {
        if isSliderDragActive {
            if !hasPushedDragSnapshot {
                pushUndoSnapshot()
                hasPushedDragSnapshot = true
            }
        } else {
            pushUndoSnapshot()
        }
    }

    func setCenterLockStrength(_ value: Float) {
        guard value.isFinite else { return }
        let clamped = min(max(value, 0.0), 1.0)
        guard abs(clamped - workingSettings.centerLockStrength) > 1e-6 else { return }
        pushLiveEditSnapshotIfNeeded()
        workingSettings.centerLockStrength = clamped
    }

    func setStageDepthOffsetMeters(_ value: Float) {
        guard value.isFinite else { return }
        let clamped = min(
            max(value, PosePredictor.minStageDepthOffsetMeters),
            PosePredictor.maxStageDepthOffsetMeters
        )
        guard abs(clamped - workingSettings.stageDepthOffsetMeters) > 1e-6 else { return }
        pushLiveEditSnapshotIfNeeded()
        workingSettings.stageDepthOffsetMeters = clamped
    }

    func setParallaxGainX(_ value: Float) {
        guard value.isFinite else { return }
        let clamped = min(max(value, 0.0), 2.0)
        let changesX = abs(clamped - workingSettings.parallaxGain) > 1e-6
        let changesY = linkParallaxXY && abs(clamped - workingSettings.verticalParallaxGain) > 1e-6
        guard changesX || changesY else { return }
        pushLiveEditSnapshotIfNeeded()
        workingSettings.parallaxGain = clamped
        if linkParallaxXY {
            workingSettings.verticalParallaxGain = clamped
        }
    }

    func setParallaxGainY(_ value: Float) {
        guard value.isFinite else { return }
        let clamped = min(max(value, 0.0), 2.0)
        let willUnlink = abs(clamped - workingSettings.parallaxGain) > 1e-3 && linkParallaxXY
        guard abs(clamped - workingSettings.verticalParallaxGain) > 1e-6 || willUnlink else { return }
        pushLiveEditSnapshotIfNeeded()
        workingSettings.verticalParallaxGain = clamped
        if abs(clamped - workingSettings.parallaxGain) > 1e-3 {
            linkParallaxXY = false
        }
    }

    func setLinkParallaxXY(_ linked: Bool) {
        let syncsY = linked && abs(workingSettings.verticalParallaxGain - workingSettings.parallaxGain) > 1e-6
        guard linkParallaxXY != linked || syncsY else { return }
        pushUndoSnapshot()
        linkParallaxXY = linked
        if linked {
            workingSettings.verticalParallaxGain = workingSettings.parallaxGain
        }
    }

    func setRadialDepthScale(_ value: Float) {
        guard value.isFinite else { return }
        let clamped = min(max(value, 0.60), 1.60)
        guard abs(clamped - workingSettings.radialDepthScale) > 1e-6 else { return }
        pushLiveEditSnapshotIfNeeded()
        workingSettings.radialDepthScale = clamped
    }

    func setFlipHorizontal(_ flipped: Bool) {
        guard workingSettings.flipHorizontalTracking != flipped else { return }
        pushUndoSnapshot()
        workingSettings.flipHorizontalTracking = flipped
    }

    func setAutoCenterSeated(_ enabled: Bool) {
        guard workingSettings.autoCenterSeated != enabled else { return }
        pushUndoSnapshot()
        workingSettings.autoCenterSeated = enabled
        configureOffsetXForSeatedMode()
    }

    func setCameraPitchDegrees(_ degrees: Float) {
        guard degrees.isFinite else { return }
        let clamped = min(max(degrees, -10.0), 55.0)
        guard abs(clamped - workingSettings.cameraPitchOffsetDegrees) > 1e-6 else { return }
        pushLiveEditSnapshotIfNeeded()
        workingSettings.cameraPitchOffsetDegrees = clamped
    }

    func setCameraYawDegrees(_ degrees: Float) {
        guard degrees.isFinite else { return }
        let clamped = min(max(degrees, -25.0), 25.0)
        guard abs(clamped - workingSettings.cameraYawOffsetDegrees) > 1e-6 else { return }
        pushLiveEditSnapshotIfNeeded()
        workingSettings.cameraYawOffsetDegrees = clamped
    }

    func setHorizontalOffsetMeters(_ meters: Float) {
        guard meters.isFinite else { return }
        if workingSettings.autoCenterSeated {
            let clamped = min(max(meters, -0.080), 0.080)
            guard abs(clamped - workingSettings.seatedTrimXMeters) > 1e-6 else { return }
            pushLiveEditSnapshotIfNeeded()
            workingSettings.seatedTrimXMeters = clamped
        } else {
            let clamped = min(max(meters, -0.160), 0.160)
            guard abs(clamped - workingSettings.cameraOffsetMeters.x) > 1e-6 else { return }
            pushLiveEditSnapshotIfNeeded()
            workingSettings.cameraOffsetMeters.x = clamped
        }
    }

    func setHingeOffsetDegrees(_ degrees: Float) {
        guard degrees.isFinite else { return }
        let clamped = min(max(degrees, -20.0), 25.0)
        guard abs(clamped - workingSettings.hingeAngleOffsetDegrees) > 1e-6 else { return }
        pushLiveEditSnapshotIfNeeded()
        workingSettings.hingeAngleOffsetDegrees = clamped
    }

    func setLockMirrorBustCenter(_ locked: Bool) {
        guard workingSettings.lockMirrorBustCenter != locked else { return }
        pushUndoSnapshot()
        workingSettings.lockMirrorBustCenter = locked
    }

    func setBackWallMode(_ mode: BackWallMode) {
        guard workingSettings.backWallMode != mode else { return }
        pushUndoSnapshot()
        workingSettings.backWallMode = mode
    }

    func setShowExamReticle(_ show: Bool) {
        guard workingSettings.showExamReticle != show else { return }
        pushUndoSnapshot()
        workingSettings.showExamReticle = show
    }

    func applyPreset(
        _ preset: CalibrationPreset,
        anchorStagePos: SIMD3<Float>? = nil,
        geometry: FoldedStageGeometry = FoldedStageGeometry()
    ) {
        pushUndoSnapshot()
        let anchor = anchorStagePos ?? SIMD3<Float>(0.0, 0.030, geometry.stagePivot.z)
        switch preset {
        case .centerLocked:
            workingSettings.centerLockStrength = 1.0
            workingSettings.stageDepthOffsetMeters = 0.0
            workingSettings.parallaxGain = 0.85
            workingSettings.verticalParallaxGain = 0.80
            workingSettings.autoCenterSeated = true
            workingSettings.lockMirrorBustCenter = true
            linkParallaxXY = false

        case .glassPlane:
            let zeroParallaxZ = PosePredictor.solveZeroParallaxDepthOffsetZ(
                anchorStagePos: anchor,
                geometry: geometry
            )
            workingSettings.stageDepthOffsetMeters = zeroParallaxZ
            workingSettings.centerLockStrength = 0.0
            workingSettings.parallaxGain = 0.85
            workingSettings.verticalParallaxGain = 0.80
            workingSettings.autoCenterSeated = true
            workingSettings.lockMirrorBustCenter = true
            linkParallaxXY = false

        case .physicalRoom:
            workingSettings.autoCenterSeated = false
            workingSettings.centerLockStrength = 0.0
            workingSettings.stageDepthOffsetMeters = 0.0
            workingSettings.parallaxGain = 1.0
            workingSettings.verticalParallaxGain = 1.0
            workingSettings.radialDepthScale = 1.0
            workingSettings.lockMirrorBustCenter = false
            linkParallaxXY = true
            configureOffsetXForSeatedMode()

        case .resetDefaults:
            var fresh = CalibrationSettings()
            fresh.twelveDataAPIKey = originalSettings.twelveDataAPIKey
            workingSettings = fresh
            linkParallaxXY = true
            configureOffsetXForSeatedMode()
        }
    }

    func autoPinToZeroParallaxDepth(
        anchorStagePos: SIMD3<Float>,
        geometry: FoldedStageGeometry
    ) {
        pushUndoSnapshot()
        let solvedZ = PosePredictor.solveZeroParallaxDepthOffsetZ(
            anchorStagePos: anchorStagePos,
            geometry: geometry
        )
        workingSettings.stageDepthOffsetMeters = solvedZ
    }

    // MARK: - Live Horizontal Sway Recorder & Drift Analyzer

    func startSwayRecording() {
        recordedSwaySamples.removeAll(keepingCapacity: true)
        swaySummary = SwayCalibrationSummary(
            latestHeadXMm: liveHeadXMm,
            latestDriftXMm: liveDriftXMm
        )
        isRecordingSway = true
    }

    func stopSwayRecording() {
        isRecordingSway = false
    }

    func resetSwayRecording() {
        isRecordingSway = false
        recordedSwaySamples.removeAll(keepingCapacity: true)
        swaySummary = SwayCalibrationSummary(
            latestHeadXMm: liveHeadXMm,
            latestDriftXMm: liveDriftXMm
        )
    }

    func ingestLiveTelemetry(headXMm: Float, driftXMm: Float) {
        guard headXMm.isFinite, driftXMm.isFinite else { return }
        liveHeadXMm = headXMm
        liveDriftXMm = driftXMm
        swaySummary.latestHeadXMm = headXMm
        swaySummary.latestDriftXMm = driftXMm

        guard isRecordingSway else { return }
        if recordedSwaySamples.count >= Self.maxRecordedSwaySamples {
            recordedSwaySamples.removeFirst()
        }
        recordedSwaySamples.append(SwayCalibrationSample(headXMm: headXMm, driftXMm: driftXMm))
        recomputeSwaySummary()
    }

    private func recomputeSwaySummary() {
        let count = recordedSwaySamples.count
        guard count > 0 else {
            swaySummary = SwayCalibrationSummary(
                latestHeadXMm: liveHeadXMm,
                latestDriftXMm: liveDriftXMm
            )
            return
        }

        var minHead = Float.greatestFiniteMagnitude
        var maxHead = -Float.greatestFiniteMagnitude
        var minDrift = Float.greatestFiniteMagnitude
        var maxDrift = -Float.greatestFiniteMagnitude
        var peakAbsDrift: Float = 0.0
        var sumX: Double = 0.0
        var sumY: Double = 0.0

        for s in recordedSwaySamples {
            minHead = min(minHead, s.headXMm)
            maxHead = max(maxHead, s.headXMm)
            minDrift = min(minDrift, s.driftXMm)
            maxDrift = max(maxDrift, s.driftXMm)
            peakAbsDrift = max(peakAbsDrift, abs(s.driftXMm))
            sumX += Double(s.headXMm)
            sumY += Double(s.driftXMm)
        }

        let invN = 1.0 / Double(count)
        let meanX = sumX * invN
        let meanY = sumY * invN

        var covXY: Double = 0.0
        var varX: Double = 0.0
        var varY: Double = 0.0
        for s in recordedSwaySamples {
            let dx = Double(s.headXMm) - meanX
            let dy = Double(s.driftXMm) - meanY
            covXY += dx * dy
            varX += dx * dx
            varY += dy * dy
        }

        let correlation: Float
        if count >= 3 && varX > 1e-4 && varY > 1e-4 {
            let r = covXY / sqrt(varX * varY)
            correlation = Float(min(max(r, -1.0), 1.0))
        } else {
            correlation = 0.0
        }
        let movesWithHead = (count >= 3 && varX > 1.0 && covXY > 0.0)

        swaySummary = SwayCalibrationSummary(
            sampleCount: count,
            minHeadXMm: minHead,
            maxHeadXMm: maxHead,
            headTravelMm: max(maxHead - minHead, 0.0),
            minDriftXMm: minDrift,
            maxDriftXMm: maxDrift,
            peakAbsDriftXMm: peakAbsDrift,
            latestHeadXMm: liveHeadXMm,
            latestDriftXMm: liveDriftXMm,
            movesWithHead: movesWithHead,
            headDriftCorrelation: correlation
        )
    }

    func exportFullDiagnosticReport(
        winningStageMm: SIMD3<Float>,
        hingeDegrees: Float,
        backend: String,
        eyeDistanceCm: Float
    ) -> String {
        let rxLine = workingSettings.exportPrescriptionLine(
            baselineRawCamMm: baselineRawCamMm,
            winningStageMm: winningStageMm,
            hingeDegrees: hingeDegrees
        )
        let sway = swaySummary
        let safeDist = eyeDistanceCm.isFinite ? eyeDistanceCm : 0.0
        let lines: [String] = [
            rxLine,
            String(
                format: "[HoloSway] samples=%d headTravel=%.1fmm peakDrift=%.2fmm range=[%+.1f,%+.1f]mm corr=%+.2f movesWithHead=%@ verdict=\"%@\"",
                sway.sampleCount,
                sway.headTravelMm,
                sway.peakAbsDriftXMm,
                sway.minDriftXMm,
                sway.maxDriftXMm,
                sway.headDriftCorrelation,
                sway.movesWithHead ? "true" : "false",
                sway.diagnosisLabel
            ),
            String(
                format: "[HoloRig] backend=\"%@\" hinge=%.1fdeg eyeDist=%.1fcm mirrorBustLock=%@ reticle=%@",
                backend,
                hingeDegrees,
                safeDist,
                workingSettings.lockMirrorBustCenter ? "true" : "false",
                workingSettings.showExamReticle ? "true" : "false"
            ),
        ]
        return lines.joined(separator: "\n")
    }

    private func configureOffsetXForSeatedMode() {
        if workingSettings.autoCenterSeated {
            workingSettings.seatedTrimXMeters = 0.0
            offsetXEstimator = Self.makeOffsetXEstimator(autoCenterSeated: true)
        } else {
            offsetXEstimator = Self.makeOffsetXEstimator(autoCenterSeated: false)
        }
    }

    func previewSettings() -> CalibrationSettings {
        if activeLens == .original {
            return originalSettings
        }
        // In Sway Lock or Dial Lab tabs (or completed exam), sliders/presets preview directly from workingSettings.
        if activeTab != .guided || stage == .complete {
            return workingSettings
        }

        var preview = workingSettings
        let useFirst = (activeLens == .lens1)

        switch stage {
        case .flipX:
            preview.flipHorizontalTracking = !useFirst
        case .centerLock:
            preview.centerLockStrength = useFirst ? centerLockEstimator.lens1Value : centerLockEstimator.lens2Value
        case .stageDepthZ:
            preview.stageDepthOffsetMeters = useFirst ? stageDepthZEstimator.lens1Value : stageDepthZEstimator.lens2Value
        case .cameraPitch:
            preview.cameraPitchOffsetDegrees = useFirst ? pitchEstimator.lens1Value : pitchEstimator.lens2Value
        case .cameraOffsetX:
            let candidateX = useFirst ? offsetXEstimator.lens1Value : offsetXEstimator.lens2Value
            if preview.autoCenterSeated {
                preview.seatedTrimXMeters = candidateX
            } else {
                preview.cameraOffsetMeters.x = candidateX
            }
        case .parallaxGain:
            let candidateGain = useFirst ? parallaxEstimator.lens1Value : parallaxEstimator.lens2Value
            preview.parallaxGain = candidateGain
            if linkParallaxXY {
                preview.verticalParallaxGain = candidateGain
            }
        case .hingeOffset:
            preview.hingeAngleOffsetDegrees = useFirst ? hingeEstimator.lens1Value : hingeEstimator.lens2Value
        case .seatedMode:
            preview.autoCenterSeated = !useFirst
            if preview.autoCenterSeated {
                preview.seatedTrimXMeters = 0.0
            }
        case .backdropMode:
            preview.backWallMode = useFirst ? .deepRoom : .coplanar
        case .complete:
            break
        }
        return preview
    }

    func prescriptionLine(winningStageMm: SIMD3<Float>, hingeDegrees: Float) -> String {
        workingSettings.exportPrescriptionLine(
            baselineRawCamMm: baselineRawCamMm,
            winningStageMm: winningStageMm,
            hingeDegrees: hingeDegrees
        )
    }

    private func pushUndoSnapshot() {
        if undoStack.count >= Self.maxUndoSnapshots {
            undoStack.removeFirst()
        }
        undoStack.append(
            SessionUndoSnapshot(
                activeTab: activeTab,
                linkParallaxXY: linkParallaxXY,
                stage: stage,
                activeLens: activeLens,
                roundInStage: roundInStage,
                workingSettings: workingSettings,
                centerLockEstimator: centerLockEstimator,
                stageDepthZEstimator: stageDepthZEstimator,
                pitchEstimator: pitchEstimator,
                offsetXEstimator: offsetXEstimator,
                parallaxEstimator: parallaxEstimator,
                hingeEstimator: hingeEstimator
            )
        )
    }

    private func advanceStage() {
        if let next = PhoropterStage(rawValue: stage.rawValue + 1) {
            stage = next
        } else {
            stage = .complete
        }
        roundInStage = 1
        activeLens = .lens1

        if stage == .complete {
            autoFlipEnabled = false
            #if DEBUG
            let line = workingSettings.exportPrescriptionLine(
                baselineRawCamMm: baselineRawCamMm,
                winningStageMm: .zero,
                hingeDegrees: 119.0
            )
            print(line)
            fflush(stdout)
            #endif
        }
    }
}
