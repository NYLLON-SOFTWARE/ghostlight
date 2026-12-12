import CoreFoundation
import Foundation
import simd

// MARK: - OneEuroFilter1D Seeding Extension

extension OneEuroFilter1D {
    /// Seeds the filter state directly to `value` at `timestamp` with zero derivative so
    /// recovery after tracking loss or ease-to-neutral glides smoothly without snapping.
    mutating func seed(value: Float, timestamp: CFTimeInterval) {
        reset()
        _ = filter(value: value, timestamp: timestamp)
    }
}

// MARK: - Quaternion One-Euro Filter (SO(3) SLERP)

/// Adaptive One-Euro low-pass filter operating directly on unit quaternions via shortest-arc SLERP,
/// avoiding Euler gimbal lock and antipodal flips while preserving snappy head turns without overshoot.
struct OneEuroQuaternionFilter: Sendable {
    var minCutoff: Float
    var beta: Float
    var dCutoff: Float

    private(set) var isInitialized: Bool = false
    private(set) var filteredQuaternion: simd_quatf = simd_quatf(ix: 0.0, iy: 0.0, iz: 0.0, r: 1.0)
    private(set) var smoothedAngularSpeed: Float = 0.0
    private var lastTimestamp: CFTimeInterval = 0.0

    init(minCutoff: Float = 1.5, beta: Float = 0.03, dCutoff: Float = 1.0) {
        self.minCutoff = minCutoff
        self.beta = beta
        self.dCutoff = dCutoff
    }

    mutating func reset() {
        isInitialized = false
        filteredQuaternion = simd_quatf(ix: 0.0, iy: 0.0, iz: 0.0, r: 1.0)
        smoothedAngularSpeed = 0.0
        lastTimestamp = 0.0
    }

    /// Seeds the quaternion filter directly to `raw` at `timestamp` with zero angular velocity
    /// so recovery after tracking loss SLERPs smoothly from the last displayed pose without popping.
    mutating func seed(quaternion raw: simd_quatf, timestamp: CFTimeInterval) {
        reset()
        _ = filter(quaternion: raw, timestamp: timestamp)
    }

    mutating func filter(quaternion raw: simd_quatf, timestamp: CFTimeInterval) -> simd_quatf {
        let v = raw.vector
        guard v.x.isFinite, v.y.isFinite, v.z.isFinite, v.w.isFinite,
              simd_length_squared(v) > 1e-8
        else {
            return filteredQuaternion
        }
        let normalizedRaw = simd_normalize(raw)

        if !isInitialized {
            isInitialized = true
            filteredQuaternion = normalizedRaw
            smoothedAngularSpeed = 0.0
            lastTimestamp = timestamp
            return normalizedRaw
        }

        let dt = max(Float(timestamp - lastTimestamp), 1e-3)
        lastTimestamp = timestamp

        // Align hemisphere so SLERP always follows the shortest geodesic arc.
        var aligned = normalizedRaw
        let dotVal = simd_dot(filteredQuaternion.vector, aligned.vector)
        if dotVal < 0.0 {
            aligned = simd_quatf(vector: -aligned.vector)
        }
        let relative = simd_inverse(filteredQuaternion) * aligned
        let angularDisplacement = 2.0 * atan2(simd_length(relative.imag), abs(relative.real))
        let angularSpeed = angularDisplacement / dt

        let alphaD = OneEuroFilter1D.smoothingFactor(dt: dt, cutoff: dCutoff)
        smoothedAngularSpeed = alphaD * angularSpeed + (1.0 - alphaD) * smoothedAngularSpeed

        if angularDisplacement < 1e-6 {
            return filteredQuaternion
        }

        let adaptiveCutoff = max(minCutoff + beta * abs(smoothedAngularSpeed), 1e-4)
        let alphaQ = OneEuroFilter1D.smoothingFactor(dt: dt, cutoff: adaptiveCutoff)
        filteredQuaternion = simd_normalize(simd_slerp(filteredQuaternion, aligned, alphaQ))
        return filteredQuaternion
    }
}

// MARK: - Procedural Upper-Body Kinematic Split

/// Critically damped upper-body pose distribution splitting total head rotation smoothly across
/// chest (`~15%`), neck (`~30%`), and head (`~55%`) plus continuous `0.25 Hz` breathing.
struct UpperBodyPoseSplit: Sendable {
    var chestRotation: SIMD3<Float> = .zero
    var neckRotation: SIMD3<Float> = .zero
    var headLocalRotation: SIMD3<Float> = .zero
    var chestQuat: simd_quatf = simd_quatf(ix: 0.0, iy: 0.0, iz: 0.0, r: 1.0)
    var neckQuat: simd_quatf = simd_quatf(ix: 0.0, iy: 0.0, iz: 0.0, r: 1.0)
    var headLocalQuat: simd_quatf = simd_quatf(ix: 0.0, iy: 0.0, iz: 0.0, r: 1.0)
    var torsoLeanXZ: SIMD2<Float> = .zero
    var breathPhase: Float = 0.0

    static let neutral = UpperBodyPoseSplit()
}

// MARK: - Avatar Expression Filter

/// Dual-duty facial expression & upper-body filter for live holographic avatars:
/// - Per-channel One-Euro filters tuned separately for head pose (`1.5 Hz`, `β = 0.03`, SLERP),
///   eye gaze (`2.0 Hz`, `β = 0.20`, clamped `±35°` yaw / `±25°` pitch), blinks (`10.0 Hz`, `β = 0.5`),
///   mouth & jaw (`5.0 Hz`, `β = 0.15`), and brows/cheeks/nose (`2.5 Hz`, `β = 0.05`).
/// - Floor-panel downward-gaze blink de-biasing: `blink_eff = clamp(eyeBlink - 0.30 * eyeLookDown, 0, 1)`.
/// - 1-second neutral baseline calibration subtracting resting blendshape & neutral head quaternion bias.
/// - Critically damped procedural upper-body spring-damper (`15%` chest / `30%` neck / `55%` head) + `0.25 Hz` breathing.
/// - Graceful loss-of-tracking `200 ms` hold → `0.6 s` smooth ease back to neutral.
@MainActor
final class AvatarExpressionFilter {
    // Filter tuning constants
    nonisolated static let headMinCutoffHz: Float = 1.5
    nonisolated static let headBeta: Float = 0.03

    nonisolated static let eyeGazeMinCutoffHz: Float = 2.0
    nonisolated static let eyeGazeBeta: Float = 0.20
    nonisolated static let maxEyeYawRadians: Float = 35.0 * (.pi / 180.0)
    nonisolated static let maxEyePitchRadians: Float = 25.0 * (.pi / 180.0)

    nonisolated static let blinkMinCutoffHz: Float = 10.0
    nonisolated static let blinkBeta: Float = 0.50
    nonisolated static let downwardGazeBlinkDebiasFactor: Float = 0.30

    nonisolated static let mouthJawMinCutoffHz: Float = 5.0
    nonisolated static let mouthJawBeta: Float = 0.15
    nonisolated static let closedMouthJawDeadzone: Float = 0.08
    nonisolated static let closedMouthLipResidualDeadzone: Float = 0.08
    nonisolated static let bilabialMouthCloseAttenuation: Float = 0.75
    nonisolated static let bilabialMouthPressThresholdJaw: Float = 0.25
    nonisolated static let bilabialMouthPressAttenuation: Float = 0.60
    nonisolated static let toothySmileThreshold: Float = 0.45

    nonisolated static let browCheekNoseMinCutoffHz: Float = 2.5
    nonisolated static let browCheekNoseBeta: Float = 0.05

    // Upper-body kinematic distribution & breathing
    nonisolated static let chestRotationShare: Float = 0.15
    nonisolated static let neckRotationShare: Float = 0.30
    nonisolated static let headRotationShare: Float = 0.55
    nonisolated static let chestSpringOmega: Float = 4.2
    nonisolated static let neckSpringOmega: Float = 7.0
    nonisolated static let torsoLeanSpringOmega: Float = 4.5
    nonisolated static let maxTorsoLeanMeters: Float = 0.055
    nonisolated static let breathingFrequencyHz: Double = 0.25
    nonisolated static let breathingPitchAmplitudeRadians: Float = 0.014

    // Loss-of-tracking hold & ease
    nonisolated static let trackingLossHoldSeconds: CFTimeInterval = 0.20
    nonisolated static let trackingLossEaseSeconds: CFTimeInterval = 0.60

    // Neutral calibration timing & uncalibrated high-pass translation baseline
    nonisolated static let calibrationMaxGapSeconds: CFTimeInterval = 0.20
    nonisolated static let calibrationTimeoutSeconds: CFTimeInterval = 3.0
    nonisolated static let uncalibratedTranslationHighPassCutoffHz: Float = 0.10

    // Neutral calibration state
    private(set) var isCalibratingNeutral: Bool = false
    private(set) var hasNeutralCalibration: Bool = false
    private(set) var calibrationProgress: Float = 0.0
    private(set) var neutralBlendShapes: [Float] = [Float](repeating: 0.0, count: AvatarTrackingFrame.blendShapeCount)
    private(set) var neutralHeadRotation: simd_quatf = simd_quatf(ix: 0.0, iy: 0.0, iz: 0.0, r: 1.0)
    private(set) var neutralHeadTranslation: SIMD3<Float> = .zero
    private(set) var latestUpperBodySplit: UpperBodyPoseSplit = .neutral

    private var calibrationDuration: CFTimeInterval = 1.0
    private var calibrationStartTimestamp: CFTimeInterval?
    private var calibrationLastTrackedTimestamp: CFTimeInterval?
    private var calibrationNoFaceStartTimestamp: CFTimeInterval?
    private var calibrationSampleCount: Int = 0
    private var calibrationBlendShapeSum: [Float] = [Float](repeating: 0.0, count: AvatarTrackingFrame.blendShapeCount)
    private var calibrationTranslationSum: SIMD3<Float> = .zero
    private var calibrationQuatVecSum: SIMD4<Float> = .zero
    private var calibrationReferenceQuat: simd_quatf?

    // Uncalibrated slow-baseline high-pass for head translation (prevents pinning at clamp corner before calibration).
    private var uncalibratedTranslationBaseline: SIMD3<Float>?
    private var lastTranslationBaselineTimestamp: CFTimeInterval?

    // Preallocated scratch buffers (eliminates per-tick heap allocations at 120 Hz).
    private var scratchDebiased: [Float] = [Float](repeating: 0.0, count: AvatarTrackingFrame.blendShapeCount)
    private var scratchCalibrated: [Float] = [Float](repeating: 0.0, count: AvatarTrackingFrame.blendShapeCount)
    private var scratchFiltered: [Float] = [Float](repeating: 0.0, count: AvatarTrackingFrame.blendShapeCount)

    // Per-channel One-Euro filters
    private var headTransFilterX: OneEuroFilter1D
    private var headTransFilterY: OneEuroFilter1D
    private var headTransFilterZ: OneEuroFilter1D
    private var headRotationFilter: OneEuroQuaternionFilter

    private var leftEyePitchFilter: OneEuroFilter1D
    private var leftEyeYawFilter: OneEuroFilter1D
    private var rightEyePitchFilter: OneEuroFilter1D
    private var rightEyeYawFilter: OneEuroFilter1D

    private var blendShapeFilters: [OneEuroFilter1D]

    // Procedural upper-body critically damped springs
    private var chestSpring = Spring3(position: .zero, velocity: .zero, omega: AvatarExpressionFilter.chestSpringOmega)
    private var neckSpring = Spring3(position: .zero, velocity: .zero, omega: AvatarExpressionFilter.neckSpringOmega)
    private var leanSpring = Spring3(position: .zero, velocity: .zero, omega: AvatarExpressionFilter.torsoLeanSpringOmega)
    private var hasInitializedSprings: Bool = false
    private var lastSpringTimestamp: CFTimeInterval?

    // Loss-of-tracking hold/ease, zero-pop recovery & duplicate-timestamp protection
    private var lastTrackedTimestamp: CFTimeInterval?
    private var lastTrackedFrame: AvatarTrackingFrame?
    private var lastDisplayedFrame: AvatarTrackingFrame?
    private var wasPreviouslyUntracked: Bool = false
    private var didCompleteEaseToNeutral: Bool = false
    private var lastRawTrackedTimestamp: CFTimeInterval?
    private var lastRawTrackedSource: AvatarTrackingSource?

    init() {
        headTransFilterX = OneEuroFilter1D(minCutoff: Self.headMinCutoffHz, beta: Self.headBeta)
        headTransFilterY = OneEuroFilter1D(minCutoff: Self.headMinCutoffHz, beta: Self.headBeta)
        headTransFilterZ = OneEuroFilter1D(minCutoff: Self.headMinCutoffHz, beta: Self.headBeta)
        headRotationFilter = OneEuroQuaternionFilter(minCutoff: Self.headMinCutoffHz, beta: Self.headBeta)

        leftEyePitchFilter = OneEuroFilter1D(minCutoff: Self.eyeGazeMinCutoffHz, beta: Self.eyeGazeBeta)
        leftEyeYawFilter = OneEuroFilter1D(minCutoff: Self.eyeGazeMinCutoffHz, beta: Self.eyeGazeBeta)
        rightEyePitchFilter = OneEuroFilter1D(minCutoff: Self.eyeGazeMinCutoffHz, beta: Self.eyeGazeBeta)
        rightEyeYawFilter = OneEuroFilter1D(minCutoff: Self.eyeGazeMinCutoffHz, beta: Self.eyeGazeBeta)

        blendShapeFilters = ARKitBlendShapeIndex.allCases.map { shape in
            let profile = Self.filterProfile(for: shape)
            return OneEuroFilter1D(minCutoff: profile.minCutoff, beta: profile.beta)
        }
    }

    // MARK: - Pure Mathematical Helpers (Testable & Nonisolated)

    /// Returns the One-Euro `(minCutoff, beta)` tuning for a given ARKit-52 blendshape channel.
    nonisolated static func filterProfile(for shape: ARKitBlendShapeIndex) -> (minCutoff: Float, beta: Float) {
        switch shape {
        case .eyeBlinkLeft, .eyeBlinkRight:
            return (blinkMinCutoffHz, blinkBeta)
        case .eyeLookDownLeft, .eyeLookDownRight,
             .eyeLookInLeft, .eyeLookInRight,
             .eyeLookOutLeft, .eyeLookOutRight,
             .eyeLookUpLeft, .eyeLookUpRight:
            return (eyeGazeMinCutoffHz, eyeGazeBeta)
        case .eyeSquintLeft, .eyeSquintRight,
             .eyeWideLeft, .eyeWideRight:
            return (mouthJawMinCutoffHz, mouthJawBeta)
        case .jawForward, .jawLeft, .jawRight, .jawOpen,
             .mouthClose, .mouthDimpleLeft, .mouthDimpleRight,
             .mouthFrownLeft, .mouthFrownRight, .mouthFunnel,
             .mouthLeft, .mouthLowerDownLeft, .mouthLowerDownRight,
             .mouthPressLeft, .mouthPressRight, .mouthPucker,
             .mouthRight, .mouthRollLower, .mouthRollUpper,
             .mouthShrugLower, .mouthShrugUpper, .mouthSmileLeft,
             .mouthSmileRight, .mouthStretchLeft, .mouthStretchRight,
             .mouthUpperUpLeft, .mouthUpperUpRight,
             .tongueOut:
            return (mouthJawMinCutoffHz, mouthJawBeta)
        case .browDownLeft, .browDownRight, .browInnerUp,
             .browOuterUpLeft, .browOuterUpRight,
             .cheekPuff, .cheekSquintLeft, .cheekSquintRight,
             .noseSneerLeft, .noseSneerRight:
            return (browCheekNoseMinCutoffHz, browCheekNoseBeta)
        }
    }

    /// Removes tabletop floor-panel downward-gaze eyelid droop bias while rescaling `[bias, 1] -> [0, 1]`
    /// so genuine full blinks still reach `1.0`: `blink_eff = clamp((eyeBlink - k * eyeLookDown) / max(1 - k * eyeLookDown, ε), 0, 1)`.
    nonisolated static func debiasedBlink(rawBlink: Float, eyeLookDown: Float) -> Float {
        let blink = rawBlink.isFinite ? min(max(rawBlink, 0.0), 1.0) : 0.0
        let lookDown = eyeLookDown.isFinite ? min(max(eyeLookDown, 0.0), 1.0) : 0.0
        let bias = downwardGazeBlinkDebiasFactor * lookDown
        let denom = max(1.0 - bias, 1e-4)
        return min(max((blink - bias) / denom, 0.0), 1.0)
    }

    /// Removes resting neutral blendshape offset while rescaling `[baseline, 1] -> [0, 1]`
    /// so full expressions and blinks are never capped below `1.0`.
    nonisolated static func removeNeutralOffset(value: Float, baseline: Float) -> Float {
        let v = value.isFinite ? min(max(value, 0.0), 1.0) : 0.0
        let n = baseline.isFinite ? min(max(baseline, 0.0), 0.95) : 0.0
        let denom = max(1.0 - n, 1e-4)
        return min(max((v - n) / denom, 0.0), 1.0)
    }

    /// Applies a resting closed-mouth deadzone (`[0.08...1.0] -> [0.0...1.0]`) and bilabial lip-seal
    /// attenuation (`mouthClose * 0.75` plus `mouthPress` when `rawJawOpen < 0.25`) so a closed mouth
    /// never cracks teeth open at rest while full jaw opening still reaches `1.0`.
    nonisolated static func gatedJawOpen(
        rawJawOpen: Float,
        mouthClose: Float,
        mouthPressLeft: Float,
        mouthPressRight: Float
    ) -> Float {
        let jaw = rawJawOpen.isFinite ? min(max(rawJawOpen, 0.0), 1.0) : 0.0
        let close = mouthClose.isFinite ? min(max(mouthClose, 0.0), 1.0) : 0.0
        let pressL = mouthPressLeft.isFinite ? min(max(mouthPressLeft, 0.0), 1.0) : 0.0
        let pressR = mouthPressRight.isFinite ? min(max(mouthPressRight, 0.0), 1.0) : 0.0

        let dz = closedMouthJawDeadzone
        let remapped = jaw <= dz ? 0.0 : min(max((jaw - dz) / max(1.0 - dz, 1e-4), 0.0), 1.0)

        let pressAvg = 0.5 * (pressL + pressR)
        let pressAtten: Float = jaw < bilabialMouthPressThresholdJaw
            ? (pressAvg * bilabialMouthPressAttenuation)
            : 0.0
        let sealAtten = close * bilabialMouthCloseAttenuation + pressAtten
        return min(max(remapped - sealAtten, 0.0), 1.0)
    }

    /// Anatomically clamps eye `(pitch, yaw)` to `±25°` pitch and `±35°` yaw.
    nonisolated static func clampEyePitchYaw(_ pitchYaw: SIMD2<Float>) -> SIMD2<Float> {
        let pitch = pitchYaw.x.isFinite ? min(max(pitchYaw.x, -maxEyePitchRadians), maxEyePitchRadians) : 0.0
        let yaw = pitchYaw.y.isFinite ? min(max(pitchYaw.y, -maxEyeYawRadians), maxEyeYawRadians) : 0.0
        return SIMD2<Float>(pitch, yaw)
    }

    /// Continuous `0.25 Hz` breathing phase in `[0, 1]` (4.0 s cycle, precision-safe at large timestamps).
    nonisolated static func breathingPhase(at timestamp: CFTimeInterval) -> Float {
        guard timestamp.isFinite else { return 0.0 }
        let period = 1.0 / breathingFrequencyHz
        var modTime = timestamp.truncatingRemainder(dividingBy: period)
        if modTime < 0.0 { modTime += period }
        let angle = Float(2.0 * Double.pi * breathingFrequencyHz * modTime)
        return min(max(0.5 - 0.5 * cos(angle), 0.0), 1.0)
    }

    /// Extracts `(pitch, yaw, roll)` radians from a right-handed quaternion using YXZ intrinsic order
    /// (`R_y(yaw) * R_x(pitch) * R_z(roll)`).
    nonisolated static func eulerPitchYawRoll(from quaternion: simd_quatf) -> SIMD3<Float> {
        let q = simd_length_squared(quaternion.vector) > 1e-8
            ? simd_normalize(quaternion)
            : simd_quatf(ix: 0.0, iy: 0.0, iz: 0.0, r: 1.0)
        let m = simd_float3x3(q)
        let sinPitch = min(max(-m.columns.2.y, -1.0), 1.0)
        let pitch = asin(sinPitch)
        let yaw: Float
        let roll: Float
        if abs(sinPitch) < 0.9995 {
            yaw = atan2(m.columns.2.x, m.columns.2.z)
            roll = atan2(m.columns.0.y, m.columns.1.y)
        } else {
            yaw = atan2(-m.columns.0.z, m.columns.0.x)
            roll = 0.0
        }
        return SIMD3<Float>(
            pitch.isFinite ? pitch : 0.0,
            yaw.isFinite ? yaw : 0.0,
            roll.isFinite ? roll : 0.0
        )
    }

    /// Builds a right-handed unit quaternion from `(pitch, yaw, roll)` radians (`R_y(yaw) * R_x(pitch) * R_z(roll)`).
    nonisolated static func quaternionFromEulerPitchYawRoll(_ euler: SIMD3<Float>) -> simd_quatf {
        let p = euler.x.isFinite ? euler.x : 0.0
        let y = euler.y.isFinite ? euler.y : 0.0
        let r = euler.z.isFinite ? euler.z : 0.0
        let qY = simd_quatf(angle: y, axis: SIMD3<Float>(0.0, 1.0, 0.0))
        let qX = simd_quatf(angle: p, axis: SIMD3<Float>(1.0, 0.0, 0.0))
        let qZ = simd_quatf(angle: r, axis: SIMD3<Float>(0.0, 0.0, 1.0))
        return simd_normalize(qY * qX * qZ)
    }

    // MARK: - Calibration & Lifecycle

    /// Begins a 1-second neutral baseline capture (averages de-biased blendshapes & neutral head pose).
    func beginNeutralCalibration(duration: CFTimeInterval = 1.0) {
        calibrationDuration = max(duration.isFinite ? duration : 1.0, 0.05)
        isCalibratingNeutral = true
        calibrationProgress = 0.0
        clearCalibrationAccumulators()
    }

    /// Cancels an in-progress neutral calibration capture while preserving any previously stored baseline.
    func cancelNeutralCalibration() {
        isCalibratingNeutral = false
        calibrationProgress = hasNeutralCalibration ? 1.0 : 0.0
        clearCalibrationAccumulators()
    }

    /// Clears any active or stored neutral calibration offsets.
    func resetNeutralCalibration() {
        isCalibratingNeutral = false
        hasNeutralCalibration = false
        calibrationProgress = 0.0
        clearCalibrationAccumulators()
        for i in 0..<AvatarTrackingFrame.blendShapeCount {
            neutralBlendShapes[i] = 0.0
        }
        neutralHeadRotation = simd_quatf(ix: 0.0, iy: 0.0, iz: 0.0, r: 1.0)
        neutralHeadTranslation = .zero
    }

    /// Resets per-channel One-Euro filters, upper-body springs, and hold/ease history.
    func reset(clearCalibration: Bool = false) {
        resetOneEuroFilters()
        chestSpring.reset(to: .zero)
        neckSpring.reset(to: .zero)
        leanSpring.reset(to: .zero)
        hasInitializedSprings = false
        lastSpringTimestamp = nil
        lastTrackedTimestamp = nil
        lastTrackedFrame = nil
        lastDisplayedFrame = nil
        wasPreviouslyUntracked = false
        didCompleteEaseToNeutral = false
        lastRawTrackedTimestamp = nil
        lastRawTrackedSource = nil
        uncalibratedTranslationBaseline = nil
        lastTranslationBaselineTimestamp = nil
        latestUpperBodySplit = .neutral
        if clearCalibration {
            resetNeutralCalibration()
        }
    }

    private func clearCalibrationAccumulators() {
        calibrationStartTimestamp = nil
        calibrationLastTrackedTimestamp = nil
        calibrationNoFaceStartTimestamp = nil
        calibrationSampleCount = 0
        for i in 0..<AvatarTrackingFrame.blendShapeCount {
            calibrationBlendShapeSum[i] = 0.0
        }
        calibrationTranslationSum = .zero
        calibrationQuatVecSum = .zero
        calibrationReferenceQuat = nil
    }

    // MARK: - Frame Filtering

    /// Filters a raw `AvatarTrackingFrame`, applying downward-gaze blink de-biasing, neutral calibration,
    /// per-channel One-Euro smoothing, critically damped upper-body spring follow-through + `0.25 Hz` breathing,
    /// and graceful `200 ms` hold → `0.6 s` ease-to-neutral on tracking loss.
    ///
    /// Pass `presentationTimestamp` when rendering at 120 Hz on 60 Hz camera samples so upper-body springs
    /// and breathing continue advancing smoothly without re-stepping One-Euro filters on duplicate raw timestamps.
    func filter(
        _ rawFrame: AvatarTrackingFrame,
        presentationTimestamp: CFTimeInterval? = nil
    ) -> AvatarTrackingFrame {
        let evalTs: CFTimeInterval
        if let presentationTimestamp, presentationTimestamp.isFinite {
            evalTs = presentationTimestamp
        } else {
            evalTs = rawFrame.timestamp
        }
        let breath = Self.breathingPhase(at: evalTs)

        guard rawFrame.isTracked else {
            return handleUntrackedFrame(rawFrame, evalTimestamp: evalTs, breathPhase: breath)
        }

        // Check whether this is a duplicate 60 Hz sensor sample being re-evaluated at 120 Hz display cadence.
        let isDuplicateSensorSample: Bool
        if presentationTimestamp != nil,
           !wasPreviouslyUntracked,
           let prevRawTs = lastRawTrackedTimestamp,
           let prevSource = lastRawTrackedSource,
           prevSource == rawFrame.source,
           abs(rawFrame.timestamp - prevRawTs) < 1e-6
        {
            isDuplicateSensorSample = true
        } else {
            isDuplicateSensorSample = false
        }

        // If recovering from any untracked hold/ease state, seed One-Euro filters from the last displayed
        // output so the bust glides smoothly from held/mid-ease/neutral back to the live pose without popping.
        if wasPreviouslyUntracked {
            if didCompleteEaseToNeutral && !hasNeutralCalibration {
                // Re-center uncalibrated high-pass baseline after full ease so returning at a new seat doesn't pin.
                uncalibratedTranslationBaseline = nil
                lastTranslationBaselineTimestamp = nil
            }
            didCompleteEaseToNeutral = false
            if let displayed = lastDisplayedFrame {
                let rawDelta = rawFrame.timestamp - displayed.timestamp
                let clampedStep = min(max(rawDelta.isFinite ? rawDelta : (1.0 / 60.0), 1.0 / 120.0), 1.0 / 30.0)
                let seedTs = rawFrame.timestamp - clampedStep
                seedOneEuroFilters(from: displayed, timestamp: seedTs)
            } else {
                resetOneEuroFilters()
            }
            wasPreviouslyUntracked = false
        }

        // 1. Floor-panel downward-gaze blink de-biasing into preallocated scratch buffer.
        let rawCount = rawFrame.blendShapes.count
        for i in 0..<AvatarTrackingFrame.blendShapeCount {
            let v = i < rawCount ? rawFrame.blendShapes[i] : 0.0
            scratchDebiased[i] = v.isFinite ? min(max(v, 0.0), 1.0) : 0.0
        }
        scratchDebiased[ARKitBlendShapeIndex.eyeBlinkLeft.rawValue] = Self.debiasedBlink(
            rawBlink: scratchDebiased[ARKitBlendShapeIndex.eyeBlinkLeft.rawValue],
            eyeLookDown: scratchDebiased[ARKitBlendShapeIndex.eyeLookDownLeft.rawValue]
        )
        scratchDebiased[ARKitBlendShapeIndex.eyeBlinkRight.rawValue] = Self.debiasedBlink(
            rawBlink: scratchDebiased[ARKitBlendShapeIndex.eyeBlinkRight.rawValue],
            eyeLookDown: scratchDebiased[ARKitBlendShapeIndex.eyeLookDownRight.rawValue]
        )

        // 2. Neutral calibration accumulation (only on fresh sensor samples).
        if isCalibratingNeutral && !isDuplicateSensorSample {
            accumulateCalibrationSample(
                headTranslation: rawFrame.headTranslationMeters,
                headRotation: rawFrame.headRotation,
                timestamp: rawFrame.timestamp
            )
        }

        // 3. Apply neutral baseline (or slow high-pass translation delta before manual calibration).
        let calibratedHeadTrans: SIMD3<Float>
        let calibratedHeadRot: simd_quatf

        if hasNeutralCalibration {
            for i in 0..<AvatarTrackingFrame.blendShapeCount {
                scratchCalibrated[i] = Self.removeNeutralOffset(
                    value: scratchDebiased[i],
                    baseline: neutralBlendShapes[i]
                )
            }
            calibratedHeadTrans = rawFrame.headTranslationMeters - neutralHeadTranslation
            calibratedHeadRot = simd_normalize(simd_inverse(neutralHeadRotation) * rawFrame.headRotation)
            uncalibratedTranslationBaseline = neutralHeadTranslation
            lastTranslationBaselineTimestamp = rawFrame.timestamp
        } else {
            for i in 0..<AvatarTrackingFrame.blendShapeCount {
                scratchCalibrated[i] = scratchDebiased[i]
            }
            calibratedHeadTrans = computeUncalibratedTranslationDelta(
                rawTranslation: rawFrame.headTranslationMeters,
                timestamp: rawFrame.timestamp,
                isDuplicateSample: isDuplicateSensorSample
            )
            calibratedHeadRot = rawFrame.headRotation
        }

        // 3b. Resting closed-mouth deadzone & bilabial lip-seal suppression so closed lips never expose teeth.
        let gatedJaw = Self.gatedJawOpen(
            rawJawOpen: scratchCalibrated[ARKitBlendShapeIndex.jawOpen.rawValue],
            mouthClose: scratchCalibrated[ARKitBlendShapeIndex.mouthClose.rawValue],
            mouthPressLeft: scratchCalibrated[ARKitBlendShapeIndex.mouthPressLeft.rawValue],
            mouthPressRight: scratchCalibrated[ARKitBlendShapeIndex.mouthPressRight.rawValue]
        )
        scratchCalibrated[ARKitBlendShapeIndex.jawOpen.rawValue] = gatedJaw
        if gatedJaw == 0.0 {
            let smileAvg = 0.5 * (
                scratchCalibrated[ARKitBlendShapeIndex.mouthSmileLeft.rawValue] +
                scratchCalibrated[ARKitBlendShapeIndex.mouthSmileRight.rawValue]
            )
            if smileAvg < Self.toothySmileThreshold {
                if scratchCalibrated[ARKitBlendShapeIndex.mouthLowerDownLeft.rawValue] < Self.closedMouthLipResidualDeadzone {
                    scratchCalibrated[ARKitBlendShapeIndex.mouthLowerDownLeft.rawValue] = 0.0
                }
                if scratchCalibrated[ARKitBlendShapeIndex.mouthLowerDownRight.rawValue] < Self.closedMouthLipResidualDeadzone {
                    scratchCalibrated[ARKitBlendShapeIndex.mouthLowerDownRight.rawValue] = 0.0
                }
                if scratchCalibrated[ARKitBlendShapeIndex.mouthUpperUpLeft.rawValue] < Self.closedMouthLipResidualDeadzone {
                    scratchCalibrated[ARKitBlendShapeIndex.mouthUpperUpLeft.rawValue] = 0.0
                }
                if scratchCalibrated[ARKitBlendShapeIndex.mouthUpperUpRight.rawValue] < Self.closedMouthLipResidualDeadzone {
                    scratchCalibrated[ARKitBlendShapeIndex.mouthUpperUpRight.rawValue] = 0.0
                }
            }
        }

        // 4. Per-channel One-Euro filtering (or reuse cached values on duplicate 120 Hz display tick).
        let filteredHeadTrans: SIMD3<Float>
        let filteredHeadRot: simd_quatf
        let filteredLeftEye: SIMD2<Float>
        let filteredRightEye: SIMD2<Float>

        if isDuplicateSensorSample, let cached = lastTrackedFrame {
            filteredHeadTrans = cached.headTranslationMeters
            filteredHeadRot = cached.headRotation
            filteredLeftEye = cached.leftEyePitchYaw
            filteredRightEye = cached.rightEyePitchYaw
            for i in 0..<AvatarTrackingFrame.blendShapeCount {
                scratchFiltered[i] = i < cached.blendShapes.count ? cached.blendShapes[i] : 0.0
            }
        } else {
            let filterTs = rawFrame.timestamp
            filteredHeadTrans = SIMD3<Float>(
                headTransFilterX.filter(value: calibratedHeadTrans.x, timestamp: filterTs),
                headTransFilterY.filter(value: calibratedHeadTrans.y, timestamp: filterTs),
                headTransFilterZ.filter(value: calibratedHeadTrans.z, timestamp: filterTs)
            )
            filteredHeadRot = headRotationFilter.filter(quaternion: calibratedHeadRot, timestamp: filterTs)

            let clampedLeft = Self.clampEyePitchYaw(rawFrame.leftEyePitchYaw)
            let clampedRight = Self.clampEyePitchYaw(rawFrame.rightEyePitchYaw)
            filteredLeftEye = Self.clampEyePitchYaw(SIMD2<Float>(
                leftEyePitchFilter.filter(value: clampedLeft.x, timestamp: filterTs),
                leftEyeYawFilter.filter(value: clampedLeft.y, timestamp: filterTs)
            ))
            filteredRightEye = Self.clampEyePitchYaw(SIMD2<Float>(
                rightEyePitchFilter.filter(value: clampedRight.x, timestamp: filterTs),
                rightEyeYawFilter.filter(value: clampedRight.y, timestamp: filterTs)
            ))

            for i in 0..<AvatarTrackingFrame.blendShapeCount {
                let v = blendShapeFilters[i].filter(value: scratchCalibrated[i], timestamp: filterTs)
                scratchFiltered[i] = min(max(v, 0.0), 1.0)
            }
            // Snap sub-0.5% exponential filter tail on jawOpen to exact 0.0 once gated closed.
            if scratchCalibrated[ARKitBlendShapeIndex.jawOpen.rawValue] == 0.0 &&
               scratchFiltered[ARKitBlendShapeIndex.jawOpen.rawValue] < 0.005
            {
                scratchFiltered[ARKitBlendShapeIndex.jawOpen.rawValue] = 0.0
            }

            lastRawTrackedTimestamp = rawFrame.timestamp
            lastRawTrackedSource = rawFrame.source
        }

        // 5. Recompute consistent lookAtPoint from clamped filtered eye angles (preserving original gaze depth).
        let rawLookDist = simd_length(rawFrame.lookAtPoint)
        let gazeDist: Float = (rawLookDist.isFinite && rawLookDist > 0.12 && rawLookDist < 3.0) ? rawLookDist : 0.50
        let avgPitch = 0.5 * (filteredLeftEye.x + filteredRightEye.x)
        let avgYaw = 0.5 * (filteredLeftEye.y + filteredRightEye.y)
        let filteredLookAt = SIMD3<Float>(
            sin(avgYaw) * cos(avgPitch),
            sin(avgPitch),
            cos(avgYaw) * cos(avgPitch)
        ) * gazeDist

        // 6. Procedural upper-body critically damped spring-damper + 0.25 Hz breathing.
        let split = stepUpperBodySprings(
            headRotation: filteredHeadRot,
            headTranslation: filteredHeadTrans,
            timestamp: evalTs,
            breathPhase: breath
        )
        latestUpperBodySplit = split

        let output = AvatarTrackingFrame(
            timestamp: evalTs,
            isTracked: true,
            source: rawFrame.source,
            trackingConfidence: rawFrame.trackingConfidence,
            headTranslationMeters: filteredHeadTrans,
            headRotation: filteredHeadRot,
            leftEyePitchYaw: filteredLeftEye,
            rightEyePitchYaw: filteredRightEye,
            lookAtPoint: filteredLookAt,
            blendShapes: scratchFiltered,
            torsoRotation: split.chestRotation,
            torsoLeanXZ: split.torsoLeanXZ,
            breathPhase: breath,
            isExpressionFiltered: true
        )

        lastTrackedTimestamp = evalTs
        lastTrackedFrame = output
        lastDisplayedFrame = output
        return output
    }

    // MARK: - Private Pipeline Stages

    private func resetOneEuroFilters() {
        headTransFilterX.reset()
        headTransFilterY.reset()
        headTransFilterZ.reset()
        headRotationFilter.reset()
        leftEyePitchFilter.reset()
        leftEyeYawFilter.reset()
        rightEyePitchFilter.reset()
        rightEyeYawFilter.reset()
        for i in 0..<blendShapeFilters.count {
            blendShapeFilters[i].reset()
        }
    }

    private func seedOneEuroFilters(from displayed: AvatarTrackingFrame, timestamp: CFTimeInterval) {
        headTransFilterX.seed(value: displayed.headTranslationMeters.x, timestamp: timestamp)
        headTransFilterY.seed(value: displayed.headTranslationMeters.y, timestamp: timestamp)
        headTransFilterZ.seed(value: displayed.headTranslationMeters.z, timestamp: timestamp)
        headRotationFilter.seed(quaternion: displayed.headRotation, timestamp: timestamp)
        leftEyePitchFilter.seed(value: displayed.leftEyePitchYaw.x, timestamp: timestamp)
        leftEyeYawFilter.seed(value: displayed.leftEyePitchYaw.y, timestamp: timestamp)
        rightEyePitchFilter.seed(value: displayed.rightEyePitchYaw.x, timestamp: timestamp)
        rightEyeYawFilter.seed(value: displayed.rightEyePitchYaw.y, timestamp: timestamp)
        let count = displayed.blendShapes.count
        for i in 0..<blendShapeFilters.count {
            let v = i < count ? displayed.blendShapes[i] : 0.0
            blendShapeFilters[i].seed(value: v, timestamp: timestamp)
        }
    }

    private func computeUncalibratedTranslationDelta(
        rawTranslation: SIMD3<Float>,
        timestamp: CFTimeInterval,
        isDuplicateSample: Bool
    ) -> SIMD3<Float> {
        guard let currentBaseline = uncalibratedTranslationBaseline else {
            uncalibratedTranslationBaseline = rawTranslation
            lastTranslationBaselineTimestamp = timestamp
            return .zero
        }
        guard !isDuplicateSample else {
            return rawTranslation - currentBaseline
        }
        let prevTs = lastTranslationBaselineTimestamp ?? timestamp
        let rawDt = Float(timestamp - prevTs)
        let dt = (rawDt.isFinite && rawDt > 0.0) ? min(rawDt, 0.25) : 0.0
        lastTranslationBaselineTimestamp = timestamp
        if dt > 0.0 {
            let alpha = OneEuroFilter1D.smoothingFactor(dt: dt, cutoff: Self.uncalibratedTranslationHighPassCutoffHz)
            let updated = currentBaseline + (rawTranslation - currentBaseline) * alpha
            uncalibratedTranslationBaseline = updated
            return rawTranslation - updated
        }
        return rawTranslation - currentBaseline
    }

    private func accumulateCalibrationSample(
        headTranslation: SIMD3<Float>,
        headRotation: simd_quatf,
        timestamp: CFTimeInterval
    ) {
        calibrationNoFaceStartTimestamp = nil

        if let prevSampleTs = calibrationLastTrackedTimestamp {
            let gap = timestamp - prevSampleTs
            if gap >= Self.calibrationTimeoutSeconds {
                // Prolonged silence without tracked frames: abort capture while keeping any prior baseline.
                cancelNeutralCalibration()
                return
            }
            if gap > Self.calibrationMaxGapSeconds {
                // Restart capture clock cleanly after any tracking interruption longer than 200 ms.
                clearCalibrationAccumulators()
                calibrationProgress = 0.0
            }
        }
        calibrationLastTrackedTimestamp = timestamp

        if calibrationStartTimestamp == nil {
            calibrationStartTimestamp = timestamp
        }
        guard let startTs = calibrationStartTimestamp else { return }

        for i in 0..<AvatarTrackingFrame.blendShapeCount {
            calibrationBlendShapeSum[i] += min(max(scratchDebiased[i], 0.0), 1.0)
        }
        calibrationTranslationSum += headTranslation

        // Align all quaternions into the first sample's hemisphere before averaging.
        let q = simd_normalize(headRotation)
        let ref: simd_quatf
        if let existingRef = calibrationReferenceQuat {
            ref = existingRef
        } else {
            calibrationReferenceQuat = q
            ref = q
        }
        let alignedVec = simd_dot(ref.vector, q.vector) < 0.0 ? -q.vector : q.vector
        calibrationQuatVecSum += alignedVec
        calibrationSampleCount += 1

        let elapsed = max(0.0, timestamp - startTs)
        calibrationProgress = min(max(Float(elapsed / calibrationDuration), 0.0), 1.0)

        if elapsed >= calibrationDuration && calibrationSampleCount > 0 {
            let invN = 1.0 / Float(calibrationSampleCount)
            for i in 0..<AvatarTrackingFrame.blendShapeCount {
                neutralBlendShapes[i] = min(max(calibrationBlendShapeSum[i] * invN, 0.0), 1.0)
            }
            neutralHeadTranslation = calibrationTranslationSum * invN
            if simd_length_squared(calibrationQuatVecSum) > 1e-8 {
                neutralHeadRotation = simd_normalize(simd_quatf(vector: calibrationQuatVecSum))
            } else {
                neutralHeadRotation = simd_quatf(ix: 0.0, iy: 0.0, iz: 0.0, r: 1.0)
            }
            hasNeutralCalibration = true
            isCalibratingNeutral = false
            calibrationProgress = 1.0
            clearCalibrationAccumulators()
            // Seed One-Euro filters from the last displayed pose so the bust glides smoothly into the new
            // calibrated baseline instead of snapping 20–30° on the completion frame.
            if let displayed = lastDisplayedFrame {
                let rawDelta = timestamp - displayed.timestamp
                let clampedStep = min(max(rawDelta.isFinite ? rawDelta : (1.0 / 60.0), 1.0 / 120.0), 1.0 / 30.0)
                seedOneEuroFilters(from: displayed, timestamp: timestamp - clampedStep)
            } else {
                resetOneEuroFilters()
            }
        }
    }

    private func stepUpperBodySprings(
        headRotation: simd_quatf,
        headTranslation: SIMD3<Float>,
        timestamp: CFTimeInterval,
        breathPhase: Float
    ) -> UpperBodyPoseSplit {
        let totalEuler = Self.eulerPitchYawRoll(from: headRotation)
        let chestTarget = totalEuler * Self.chestRotationShare
        let neckTarget = totalEuler * Self.neckRotationShare
        let leanTarget = SIMD3<Float>(
            min(max(headTranslation.x * 0.35, -Self.maxTorsoLeanMeters), Self.maxTorsoLeanMeters),
            0.0,
            min(max(headTranslation.z * 0.20, -Self.maxTorsoLeanMeters), Self.maxTorsoLeanMeters)
        )

        let chestBase: SIMD3<Float>
        let neckBase: SIMD3<Float>
        let leanPos: SIMD3<Float>

        if !hasInitializedSprings {
            chestSpring.reset(to: chestTarget)
            neckSpring.reset(to: neckTarget)
            leanSpring.reset(to: leanTarget)
            hasInitializedSprings = true
            lastSpringTimestamp = timestamp
            chestBase = chestTarget
            neckBase = neckTarget
            leanPos = leanTarget
        } else {
            let prevTs = lastSpringTimestamp ?? timestamp
            let rawDt = Float(timestamp - prevTs)
            let dt = (rawDt.isFinite && rawDt > 0.0) ? min(rawDt, 0.25) : 0.0
            lastSpringTimestamp = timestamp
            if dt > 0.0 {
                chestBase = chestSpring.step(toward: chestTarget, dt: dt)
                neckBase = neckSpring.step(toward: neckTarget, dt: dt)
                leanPos = leanSpring.step(toward: leanTarget, dt: dt)
            } else {
                chestBase = chestSpring.position
                neckBase = neckSpring.position
                leanPos = leanSpring.position
            }
        }

        let breathingPitch = (breathPhase - 0.5) * Self.breathingPitchAmplitudeRadians
        let chestWithBreath = SIMD3<Float>(chestBase.x + breathingPitch, chestBase.y, chestBase.z)
        let headLocal = totalEuler * Self.headRotationShare

        return UpperBodyPoseSplit(
            chestRotation: chestWithBreath,
            neckRotation: neckBase,
            headLocalRotation: headLocal,
            chestQuat: Self.quaternionFromEulerPitchYawRoll(chestWithBreath),
            neckQuat: Self.quaternionFromEulerPitchYawRoll(neckBase),
            headLocalQuat: Self.quaternionFromEulerPitchYawRoll(headLocal),
            torsoLeanXZ: SIMD2<Float>(leanPos.x, leanPos.z),
            breathPhase: breathPhase
        )
    }

    private func handleUntrackedFrame(
        _ rawFrame: AvatarTrackingFrame,
        evalTimestamp: CFTimeInterval,
        breathPhase: Float
    ) -> AvatarTrackingFrame {
        wasPreviouslyUntracked = true

        // Time out neutral calibration cleanly after 3.0 s without a tracked face (preserving prior baseline).
        if isCalibratingNeutral {
            if calibrationNoFaceStartTimestamp == nil {
                calibrationNoFaceStartTimestamp = evalTimestamp
            }
            if let noFaceStart = calibrationNoFaceStartTimestamp,
               evalTimestamp - noFaceStart >= Self.calibrationTimeoutSeconds
            {
                cancelNeutralCalibration()
            }
        }

        let breathingPitch = (breathPhase - 0.5) * Self.breathingPitchAmplitudeRadians
        let neutralBreathingTorso = SIMD3<Float>(breathingPitch, 0.0, 0.0)

        guard let held = lastTrackedFrame, let lostSince = lastTrackedTimestamp else {
            latestUpperBodySplit = UpperBodyPoseSplit(
                chestRotation: neutralBreathingTorso,
                neckRotation: .zero,
                headLocalRotation: .zero,
                chestQuat: Self.quaternionFromEulerPitchYawRoll(neutralBreathingTorso),
                neckQuat: simd_quatf(ix: 0.0, iy: 0.0, iz: 0.0, r: 1.0),
                headLocalQuat: simd_quatf(ix: 0.0, iy: 0.0, iz: 0.0, r: 1.0),
                torsoLeanXZ: .zero,
                breathPhase: breathPhase
            )
            let idleOut = AvatarTrackingFrame(
                timestamp: evalTimestamp,
                isTracked: false,
                source: rawFrame.source,
                trackingConfidence: 0.0,
                torsoRotation: neutralBreathingTorso,
                torsoLeanXZ: .zero,
                breathPhase: breathPhase,
                isExpressionFiltered: true
            )
            lastDisplayedFrame = idleOut
            return idleOut
        }

        let lostElapsed = max(0.0, evalTimestamp - lostSince)

        // Phase 1: 200 ms hold (bridges brief blinks/occlusions without popping).
        if lostElapsed <= Self.trackingLossHoldSeconds {
            var heldOut = held
            heldOut.timestamp = evalTimestamp
            heldOut.isTracked = false
            heldOut.breathPhase = breathPhase
            heldOut.isExpressionFiltered = true
            lastDisplayedFrame = heldOut
            return heldOut
        }

        // Phase 2: 0.6 s smoothstep ease back to neutral with live breathing.
        let easeLinear = min(max(Float((lostElapsed - Self.trackingLossHoldSeconds) / Self.trackingLossEaseSeconds), 0.0), 1.0)
        let smooth = easeLinear * easeLinear * (3.0 - 2.0 * easeLinear)

        let neutralTarget = AvatarTrackingFrame(
            timestamp: evalTimestamp,
            isTracked: false,
            source: rawFrame.source,
            trackingConfidence: 0.0,
            torsoRotation: neutralBreathingTorso,
            torsoLeanXZ: .zero,
            breathPhase: breathPhase,
            isExpressionFiltered: true
        )

        var eased = AvatarTrackingFrame.interpolate(from: held, to: neutralTarget, t: smooth)
        eased.timestamp = evalTimestamp
        eased.isTracked = false
        eased.source = rawFrame.source
        eased.trackingConfidence = held.trackingConfidence * (1.0 - smooth)
        eased.breathPhase = breathPhase
        eased.isExpressionFiltered = true

        // Keep springs synchronized with the eased pose so recovery has zero discontinuity.
        let easedEuler = Self.eulerPitchYawRoll(from: eased.headRotation)
        chestSpring.reset(to: easedEuler * Self.chestRotationShare)
        neckSpring.reset(to: easedEuler * Self.neckRotationShare)
        leanSpring.reset(to: SIMD3<Float>(eased.torsoLeanXZ.x, 0.0, eased.torsoLeanXZ.y))
        lastSpringTimestamp = evalTimestamp
        latestUpperBodySplit = UpperBodyPoseSplit(
            chestRotation: eased.torsoRotation,
            neckRotation: easedEuler * Self.neckRotationShare,
            headLocalRotation: easedEuler * Self.headRotationShare,
            chestQuat: Self.quaternionFromEulerPitchYawRoll(eased.torsoRotation),
            neckQuat: Self.quaternionFromEulerPitchYawRoll(easedEuler * Self.neckRotationShare),
            headLocalQuat: Self.quaternionFromEulerPitchYawRoll(easedEuler * Self.headRotationShare),
            torsoLeanXZ: eased.torsoLeanXZ,
            breathPhase: breathPhase
        )

        if easeLinear >= 1.0 {
            didCompleteEaseToNeutral = true
        }
        lastDisplayedFrame = eased
        return eased
    }
}

// MARK: - Simulator & Demo Procedural Expression Driver

/// Deterministic procedural Star Wars hologram expression generator for Simulator runs and
/// camera-off Mirror mode: organic single/double blinks, bursty speaking syllables, gentle smiles,
/// attentive brow lifts, slow Lissajous head engagement, natural eye glances, and `0.25 Hz` breathing.
struct AvatarDemoDriver: Sendable {
    var timeOffset: CFTimeInterval

    init(timeOffset: CFTimeInterval = 0.0) {
        self.timeOffset = timeOffset.isFinite ? timeOffset : 0.0
    }

    func frame(at timestamp: CFTimeInterval) -> AvatarTrackingFrame {
        let tRaw = (timestamp.isFinite ? timestamp : 0.0) + timeOffset
        var shapes = [Float](repeating: 0.0, count: AvatarTrackingFrame.blendShapeCount)

        // 1. Realistic asymmetric blink envelope wrapped cleanly per 3-cycle super-period (zero phase jump).
        let blinkAmount = Self.evaluateBlinkEnvelope(tRaw: tRaw)
        shapes[ARKitBlendShapeIndex.eyeBlinkLeft.rawValue] = blinkAmount
        shapes[ARKitBlendShapeIndex.eyeBlinkRight.rawValue] = blinkAmount

        // 2. Bursty conversational speech envelope (speaking ~3.2 s, attentive pause ~2.0 s), wrapped per 5.2 s cycle.
        let phraseCycle = Float(Self.positiveMod(tRaw, period: 5.2))
        let speechGate: Float
        if phraseCycle < 3.2 {
            let fadeIn = Self.smoothstep(edge0: 0.0, edge1: 0.22, x: phraseCycle)
            let fadeOut = 1.0 - Self.smoothstep(edge0: 2.95, edge1: 3.2, x: phraseCycle)
            speechGate = fadeIn * fadeOut
        } else {
            speechGate = 0.0
        }

        // Multi-harmonic syllable carrier (~3.7 Hz + 5.9 Hz + 2.1 Hz) with Double per-oscillator phase wrapping.
        let syllableRaw = 0.50
            + 0.28 * Self.sinOsc(tRaw, freq: 3.7)
            + 0.16 * Self.sinOsc(tRaw, freq: 5.9, phase: 1.1)
            + 0.12 * Self.cosOsc(tRaw, freq: 2.1, phase: 0.4)
        let syllable = min(max(syllableRaw, 0.0), 1.0) * speechGate

        let vowelRound = max(0.0, Self.sinOsc(tRaw, freq: 1.45, phase: 0.7)) * speechGate
        let plosiveClose = max(0.0, -Self.sinOsc(tRaw, freq: 3.7, phase: 0.35)) * speechGate * 0.45

        let jawOpen = min(max(0.06 * speechGate + 0.36 * syllable, 0.0), 0.52)
        shapes[ARKitBlendShapeIndex.jawOpen.rawValue] = jawOpen
        shapes[ARKitBlendShapeIndex.mouthFunnel.rawValue] = min(max(0.28 * vowelRound * syllable, 0.0), 0.45)
        shapes[ARKitBlendShapeIndex.mouthPucker.rawValue] = min(max(0.22 * max(0.0, Self.cosOsc(tRaw, freq: 1.9)) * speechGate, 0.0), 0.35)
        shapes[ARKitBlendShapeIndex.mouthClose.rawValue] = min(max(plosiveClose, 0.0), 0.35)
        shapes[ARKitBlendShapeIndex.mouthLowerDownLeft.rawValue] = jawOpen * 0.42
        shapes[ARKitBlendShapeIndex.mouthLowerDownRight.rawValue] = jawOpen * 0.42
        shapes[ARKitBlendShapeIndex.mouthUpperUpLeft.rawValue] = jawOpen * 0.18
        shapes[ARKitBlendShapeIndex.mouthUpperUpRight.rawValue] = jawOpen * 0.18
        shapes[ARKitBlendShapeIndex.mouthPressLeft.rawValue] = plosiveClose * 0.55
        shapes[ARKitBlendShapeIndex.mouthPressRight.rawValue] = plosiveClose * 0.55

        // 3. Gentle warm holographic smile & attentive micro-expressions.
        let smileWave = 0.5 + 0.5 * Self.sinOsc(tRaw, freq: 0.11, phase: -0.6)
        let smileBase = 0.14 + 0.24 * smileWave * (1.0 - 0.35 * vowelRound)
        shapes[ARKitBlendShapeIndex.mouthSmileLeft.rawValue] = min(max(smileBase, 0.0), 0.50)
        shapes[ARKitBlendShapeIndex.mouthSmileRight.rawValue] = min(max(smileBase * 0.96, 0.0), 0.50)
        shapes[ARKitBlendShapeIndex.mouthDimpleLeft.rawValue] = smileBase * 0.30
        shapes[ARKitBlendShapeIndex.mouthDimpleRight.rawValue] = smileBase * 0.30
        shapes[ARKitBlendShapeIndex.mouthStretchLeft.rawValue] = 0.08 * syllable
        shapes[ARKitBlendShapeIndex.mouthStretchRight.rawValue] = 0.08 * syllable

        let cheekSquint = min(max(smileBase * 0.45 + blinkAmount * 0.14, 0.0), 0.45)
        shapes[ARKitBlendShapeIndex.cheekSquintLeft.rawValue] = cheekSquint
        shapes[ARKitBlendShapeIndex.cheekSquintRight.rawValue] = cheekSquint
        shapes[ARKitBlendShapeIndex.eyeSquintLeft.rawValue] = min(max(smileBase * 0.25 + blinkAmount * 0.18, 0.0), 0.40)
        shapes[ARKitBlendShapeIndex.eyeSquintRight.rawValue] = min(max(smileBase * 0.25 + blinkAmount * 0.18, 0.0), 0.40)
        shapes[ARKitBlendShapeIndex.noseSneerLeft.rawValue] = max(0.0, smileBase - 0.22) * 0.25
        shapes[ARKitBlendShapeIndex.noseSneerRight.rawValue] = max(0.0, smileBase - 0.22) * 0.25

        // 4. Expressive brow emphasis tied softly to speech peaks.
        let browLiftWave = max(0.0, Self.sinOsc(tRaw, freq: 0.31, phase: 0.5)) * (0.35 + 0.65 * speechGate)
        let browInner = min(max(0.06 + 0.28 * browLiftWave, 0.0), 0.45)
        let browOuter = min(max(0.04 + 0.22 * browLiftWave, 0.0), 0.38)
        shapes[ARKitBlendShapeIndex.browInnerUp.rawValue] = browInner
        shapes[ARKitBlendShapeIndex.browOuterUpLeft.rawValue] = browOuter
        shapes[ARKitBlendShapeIndex.browOuterUpRight.rawValue] = browOuter
        let listenFocus = (1.0 - speechGate) * max(0.0, Self.sinOsc(tRaw, freq: 0.23)) * 0.14
        shapes[ARKitBlendShapeIndex.browDownLeft.rawValue] = listenFocus
        shapes[ARKitBlendShapeIndex.browDownRight.rawValue] = listenFocus

        // 5. Organic head pose (gentle multi-frequency engagement + subtle nodding during speech).
        let headYaw: Float = 0.14 * Self.sinOsc(tRaw, freq: 0.13) + 0.05 * Self.sinOsc(tRaw, freq: 0.29, phase: 1.2)
        let headPitch: Float = 0.055 * Self.sinOsc(tRaw, freq: 0.19, phase: 0.4) + 0.032 * speechGate * Self.sinOsc(tRaw, freq: 0.85)
        let headRoll: Float = 0.045 * Self.sinOsc(tRaw, freq: 0.11, phase: 2.0)
        let headEuler = SIMD3<Float>(headPitch, headYaw, headRoll)
        let headRot = AvatarExpressionFilter.quaternionFromEulerPitchYawRoll(headEuler)

        let headTrans = SIMD3<Float>(
            0.008 * Self.sinOsc(tRaw, freq: 0.13, phase: -0.3),
            0.003 * Self.sinOsc(tRaw, freq: 0.25),
            0.006 * Self.cosOsc(tRaw, freq: 0.17)
        )

        // 6. Natural eye saccades + attentive viewer contact (well inside anatomical ±25° / ±35° bounds).
        let saccadeYaw = 0.10 * Self.sinOsc(tRaw, freq: 0.23, phase: 0.9) + 0.04 * tanh(3.0 * Self.sinOsc(tRaw, freq: 0.47))
        let saccadePitch = 0.05 * Self.sinOsc(tRaw, freq: 0.17, phase: -0.5)
        let clampedEye = AvatarExpressionFilter.clampEyePitchYaw(SIMD2<Float>(saccadePitch, saccadeYaw))
        let lookAt = SIMD3<Float>(
            sin(clampedEye.y) * cos(clampedEye.x),
            sin(clampedEye.x),
            cos(clampedEye.y) * cos(clampedEye.x)
        ) * 0.50

        // Drive eyeLook* blendshapes consistently with eye pitch/yaw.
        let yawNorm = clampedEye.y / AvatarExpressionFilter.maxEyeYawRadians
        let pitchNorm = clampedEye.x / AvatarExpressionFilter.maxEyePitchRadians
        shapes[ARKitBlendShapeIndex.eyeLookUpLeft.rawValue] = max(0.0, pitchNorm)
        shapes[ARKitBlendShapeIndex.eyeLookUpRight.rawValue] = max(0.0, pitchNorm)
        shapes[ARKitBlendShapeIndex.eyeLookDownLeft.rawValue] = max(0.0, -pitchNorm)
        shapes[ARKitBlendShapeIndex.eyeLookDownRight.rawValue] = max(0.0, -pitchNorm)
        shapes[ARKitBlendShapeIndex.eyeLookOutLeft.rawValue] = max(0.0, yawNorm)
        shapes[ARKitBlendShapeIndex.eyeLookInRight.rawValue] = max(0.0, yawNorm)
        shapes[ARKitBlendShapeIndex.eyeLookInLeft.rawValue] = max(0.0, -yawNorm)
        shapes[ARKitBlendShapeIndex.eyeLookOutRight.rawValue] = max(0.0, -yawNorm)

        // 7. Coordinated 0.25 Hz breathing & upper-body follow-through (~15% chest share).
        let breath = AvatarExpressionFilter.breathingPhase(at: timestamp)
        let breathPitch = (breath - 0.5) * AvatarExpressionFilter.breathingPitchAmplitudeRadians
        let torsoRot = SIMD3<Float>(
            headPitch * AvatarExpressionFilter.chestRotationShare + breathPitch,
            headYaw * AvatarExpressionFilter.chestRotationShare,
            headRoll * AvatarExpressionFilter.chestRotationShare
        )
        let torsoLean = SIMD2<Float>(headTrans.x * 0.35, headTrans.z * 0.20)

        return AvatarTrackingFrame(
            timestamp: timestamp,
            isTracked: true,
            source: .demoProcedural,
            trackingConfidence: 1.0,
            headTranslationMeters: headTrans,
            headRotation: headRot,
            leftEyePitchYaw: clampedEye,
            rightEyePitchYaw: clampedEye,
            lookAtPoint: lookAt,
            blendShapes: shapes,
            torsoRotation: torsoRot,
            torsoLeanXZ: torsoLean,
            breathPhase: breath
        )
    }

    private static func positiveMod(_ value: Double, period: Double) -> Double {
        let m = value.truncatingRemainder(dividingBy: period)
        return m < 0.0 ? m + period : m
    }

    private static func sinOsc(_ t: Double, freq: Double, phase: Double = 0.0) -> Float {
        let cycles = positiveMod(t * freq, period: 1.0)
        return Float(sin(2.0 * Double.pi * cycles + phase))
    }

    private static func cosOsc(_ t: Double, freq: Double, phase: Double = 0.0) -> Float {
        let cycles = positiveMod(t * freq, period: 1.0)
        return Float(cos(2.0 * Double.pi * cycles + phase))
    }

    private static func evaluateBlinkEnvelope(tRaw: Double) -> Float {
        // Primary blink every 3.65 s + occasional double-blink pulse 0.24 s later on every 3rd cycle
        // (exact 10.95 s super-period prevents any wrap discontinuity).
        let cycleLen: Double = 3.65
        let superPeriod: Double = cycleLen * 3.0
        let wrapped = positiveMod(tRaw, period: superPeriod)
        let cycleIdx = Int(floor(wrapped / cycleLen))
        let local = Float(wrapped - Double(cycleIdx) * cycleLen)

        let primary = singleBlinkPulse(elapsed: local - 0.60)
        let secondary: Float
        if cycleIdx == 2 {
            secondary = singleBlinkPulse(elapsed: local - 0.84) * 0.88
        } else {
            secondary = 0.0
        }
        return min(max(max(primary, secondary), 0.0), 0.96)
    }

    private static func singleBlinkPulse(elapsed: Float) -> Float {
        // Fast eyelid closure (55 ms), softer natural reopen (85 ms).
        let closeDur: Float = 0.055
        let openDur: Float = 0.085
        guard elapsed >= 0.0, elapsed <= (closeDur + openDur) else { return 0.0 }
        if elapsed < closeDur {
            let u = elapsed / closeDur
            return 0.95 * (u * u * (3.0 - 2.0 * u))
        } else {
            let u = 1.0 - (elapsed - closeDur) / openDur
            return 0.95 * (u * u * (3.0 - 2.0 * u))
        }
    }

    private static func smoothstep(edge0: Float, edge1: Float, x: Float) -> Float {
        guard edge1 > edge0 else { return x >= edge1 ? 1.0 : 0.0 }
        let u = min(max((x - edge0) / (edge1 - edge0), 0.0), 1.0)
        return u * u * (3.0 - 2.0 * u)
    }
}
