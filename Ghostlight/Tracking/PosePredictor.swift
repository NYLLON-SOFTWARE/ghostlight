import CoreFoundation
import Foundation
import simd

/// Unconditionally stable, zero-overshoot critically damped 2nd-order 3D spring
/// ($\ddot{x} + 2\omega \dot{x} + \omega^2 (x - x_{\text{target}}) = 0$) for $C^1$-smooth 60 Hz → 120 Hz tracking.
struct Spring3: Sendable {
    var position: SIMD3<Float>
    var velocity: SIMD3<Float> = .zero
    var omega: Float = 20.0

    init(position: SIMD3<Float>, velocity: SIMD3<Float> = .zero, omega: Float = 20.0) {
        self.position = position
        self.velocity = velocity
        self.omega = omega
    }

    mutating func reset(to target: SIMD3<Float>) {
        position = target
        velocity = .zero
    }

    mutating func step(toward target: SIMD3<Float>, dt: Float) -> SIMD3<Float> {
        guard dt.isFinite, dt > 0.0 else { return position }
        let safeDt = min(dt, 1.0)
        let w = max(omega, 1.0)
        let e = exp(-w * safeDt)
        let x0 = position - target
        let v0 = velocity
        let c = v0 + w * x0
        position = target + (x0 + c * safeDt) * e
        velocity = (v0 - w * c * safeDt) * e
        return position
    }
}

/// Smooth `0.45 s` cubic smoothstep blender used on face reacquisition and confirmed fast leans
/// so blink recovery glides naturally without visual pops.
struct EyeBlender: Sendable {
    static let defaultDurationSeconds: CFTimeInterval = 0.45

    private(set) var isActive: Bool = false
    private var startPosition: SIMD3<Float> = .zero
    private var startTimestamp: CFTimeInterval = 0.0
    private var duration: CFTimeInterval = defaultDurationSeconds

    mutating func reset() {
        isActive = false
    }

    mutating func start(
        from startPos: SIMD3<Float>,
        at timestamp: CFTimeInterval,
        duration: CFTimeInterval = defaultDurationSeconds
    ) {
        guard timestamp.isFinite else {
            isActive = false
            return
        }
        startPosition = startPos
        startTimestamp = timestamp
        self.duration = max(duration, 1e-3)
        isActive = true
    }

    mutating func apply(to target: SIMD3<Float>, at timestamp: CFTimeInterval) -> SIMD3<Float> {
        guard isActive, timestamp.isFinite else { return target }
        let elapsed = timestamp - startTimestamp
        if elapsed <= 0.0 {
            return startPosition
        }
        if elapsed >= duration {
            isActive = false
            return target
        }
        let u = Float(elapsed / duration)
        let smooth = u * u * (3.0 - 2.0 * u)
        return simd_mix(startPosition, target, SIMD3<Float>(repeating: smooth))
    }
}

/// Filters, validates, predicts, smoothly blends, cushions, and clamps 3D eye viewpoints for 60/120 Hz hologram rendering.
///
/// Key behaviors:
/// - Millimeter-domain `OneEuroFilter3DMillimeters` with velocity reset on reacquisition.
/// - 3-frame confirmed outlier jump rejection (`> 140 mm`, capped at 5 frames to prevent lockout).
/// - 3-frame calm reacquisition gate after tracking loss, gliding via `0.35 s` `EyeBlender` (bypassed on `snapImmediately = true`).
/// - `0.35 s` blink-only face-loss hold followed by a smooth `0.90 s` ease toward the seated/neutral resting viewpoint.
/// - Critically damped 2nd-order `Spring3(omega = 20.0)` for silky $C^1$-smooth 120 Hz interpolation with zero overshoot.
/// - Static locked `autoCenterSeated` anchor (settles over first `0.45 s` / `15` calm frames then freezes with zero chasing drift) + 1-tap `recenterAutoCenter()`.
/// - Smooth `tanh` ergonomic viewpoint cushion keeping extreme leans comfortably framed inside the glass.
/// - Strict plane clearance clamping via `PanelProjection.clampEyePosition`.
@MainActor
final class PosePredictor {
    static let jumpThresholdMeters: Float = 0.140
    static let jumpClusterToleranceMeters: Float = 0.095
    static let jumpConfirmationFrames: Int = 3
    static let jumpMaxHoldFrames: Int = 5
    static let reacquireConfirmationFrames: Int = 3
    static let reacquireClusterToleranceMeters: Float = 0.045
    static let reacquireBlendDurationSeconds: CFTimeInterval = 0.35
    static let faceLossHoldDurationSeconds: CFTimeInterval = 0.35
    static let faceLossEaseDurationSeconds: CFTimeInterval = 0.90
    static let maxTrackedSampleAgeSeconds: CFTimeInterval = 0.40
    static let predictionVelocityDeadbandMetersPerSecond: Float = 0.020
    static let autoCenterLockWindowSeconds: CFTimeInterval = 0.45
    static let autoCenterLockFrameCount: Int = 15
    static let autoCenterCalmToleranceMeters: Float = 0.045
    static let physicalParallaxAnchorMeters = SIMD3<Float>(0.0, 0.175, 0.440)
    static let neutralEyeMeters = SIMD3<Float>(0.0, 0.168, 0.440)
    nonisolated static let cushionMaxAbsDeltaXMeters: Float = 0.175
    nonisolated static let cushionMinYMeters: Float = 0.125
    nonisolated static let cushionMaxYMeters: Float = 0.380
    nonisolated static let cushionMinZMeters: Float = 0.280
    nonisolated static let cushionMaxZMeters: Float = 0.650

    private var filter = OneEuroFilter3DMillimeters()
    private var spring = Spring3(position: PosePredictor.neutralEyeMeters, omega: 20.0)
    private var eyeBlender = EyeBlender()

    private var hasEverTracked: Bool = false
    private var hasProcessedAnySample: Bool = false
    private var lastProcessedSampleTimestamp: CFTimeInterval = -Double.infinity
    private var lastAcceptedSampleTimestamp: CFTimeInterval = 0.0
    private var lastFilteredStagePosition: SIMD3<Float> = PosePredictor.neutralEyeMeters
    private var needsFilterResetOnReacquire: Bool = false
    private var pendingReacquireAnchor: SIMD3<Float>?
    private var pendingReacquireCount: Int = 0
    private var lastReacquireSampleTimestamp: CFTimeInterval = -Double.infinity

    private var hasRenderedLiveEye: Bool = false
    private var lastEvalTimestamp: CFTimeInterval = -Double.infinity
    private var shouldSnapSpringOnInitialLock: Bool = false

    private struct PhysicalCalibrationKey: Equatable, Sendable {
        let flipHorizontalTracking: Bool
        let pitchDeciDegrees: Int
        let yawDeciDegrees: Int
        let offsetXHalfMm: Int
        let offsetYHalfMm: Int
        let offsetZHalfMm: Int
        let radialDepthMilli: Int
        let hingeOffsetDeciDegrees: Int

        init(calibration: CalibrationSettings) {
            self.flipHorizontalTracking = calibration.flipHorizontalTracking
            self.pitchDeciDegrees = Self.quantize(calibration.cameraPitchOffsetDegrees, scale: 10.0)
            self.yawDeciDegrees = Self.quantize(calibration.cameraYawOffsetDegrees, scale: 10.0)
            self.offsetXHalfMm = Self.quantize(calibration.cameraOffsetMeters.x, scale: 2000.0)
            self.offsetYHalfMm = Self.quantize(calibration.cameraOffsetMeters.y, scale: 2000.0)
            self.offsetZHalfMm = Self.quantize(calibration.cameraOffsetMeters.z, scale: 2000.0)
            self.radialDepthMilli = Self.quantize(calibration.radialDepthScale, scale: 1000.0)
            self.hingeOffsetDeciDegrees = Self.quantize(calibration.hingeAngleOffsetDegrees, scale: 10.0)
        }

        private static func quantize(_ value: Float, scale: Float) -> Int {
            guard value.isFinite else { return 0 }
            let scaled = value * scale
            guard scaled.isFinite else { return 0 }
            return Int(scaled.rounded())
        }
    }

    private struct LockedAnchorState: Sendable {
        var value: SIMD3<Float>?
        var sampleCount: Int = 0
        var lockStartTimestamp: CFTimeInterval = -Double.infinity
        var isLocked: Bool = false

        mutating func unlock() {
            value = nil
            sampleCount = 0
            lockStartTimestamp = -Double.infinity
            isLocked = false
        }

        mutating func resolve(
            sampleValue: SIMD3<Float>,
            timestamp: CFTimeInterval,
            allowAnchorUpdate: Bool,
            lockWindowSeconds: CFTimeInterval,
            lockFrameCount: Int,
            calmToleranceMeters: Float
        ) -> SIMD3<Float> {
            guard let existing = value else {
                value = sampleValue
                sampleCount = 1
                lockStartTimestamp = timestamp.isFinite ? timestamp : 0.0
                isLocked = false
                return sampleValue
            }

            if isLocked || !allowAnchorUpdate {
                return existing
            }

            let elapsed = (timestamp.isFinite && lockStartTimestamp.isFinite)
                ? max(0.0, timestamp - lockStartTimestamp)
                : 0.0
            if sampleCount >= lockFrameCount || elapsed >= lockWindowSeconds {
                isLocked = true
                return existing
            }

            // If user starts a deliberate lean (> 45 mm) before the 0.45 s settle window finishes,
            // lock the initial center immediately rather than chasing the lean.
            if simd_distance(sampleValue, existing) > calmToleranceMeters {
                isLocked = true
                return existing
            }

            sampleCount += 1
            let updated = existing + (sampleValue - existing) / Float(sampleCount)
            value = updated
            if sampleCount >= lockFrameCount || elapsed >= lockWindowSeconds {
                isLocked = true
            }
            return updated
        }
    }

    // Locked (static) auto-center seated anchor (zero chasing EMA drift once locked).
    private var seatedPanelCamAnchor = LockedAnchorState()
    private var seatedStageAnchor = LockedAnchorState()
    private var lastOrientedPanelCam: SIMD3<Float>?
    private var lastRawStageSample: SIMD3<Float>?
    private var lastAutoCenterFlipX: Bool?
    private var wasAutoCenterSeated: Bool = false
    private var needsReResolveOnNextEval: Bool = false

    // Locked (static) Physical Room parallax anchor (excludes parallaxGain so Stage 5 flips never jump at rest).
    private var physicalParallaxAnchorState = LockedAnchorState()
    private var lastPhysicalCalibrationKey: PhysicalCalibrationKey?

    var isAutoCenterLocked: Bool {
        seatedPanelCamAnchor.isLocked || seatedStageAnchor.isLocked
    }

    var isPhysicalParallaxAnchorLocked: Bool {
        physicalParallaxAnchorState.isLocked
    }

    private var pendingJumpAnchor: SIMD3<Float>?
    private var pendingJumpConfirmCount: Int = 0
    private var pendingJumpFramesHeld: Int = 0
    private var droppedJumpCount: Int = 0

    private var poseAgeWindowMs: [Double] = []
    private let maxTelemetryWindow: Int = 120

    private(set) var telemetry = TrackingTelemetry()

    init() {}

    func reset() {
        filter.reset()
        spring.reset(to: Self.neutralEyeMeters)
        eyeBlender.reset()
        hasEverTracked = false
        hasProcessedAnySample = false
        lastProcessedSampleTimestamp = -Double.infinity
        lastAcceptedSampleTimestamp = 0.0
        lastFilteredStagePosition = Self.neutralEyeMeters
        needsFilterResetOnReacquire = false
        clearPendingReacquire()
        hasRenderedLiveEye = false
        lastEvalTimestamp = -Double.infinity
        shouldSnapSpringOnInitialLock = false
        unlockAutoCenterAnchor()
        unlockPhysicalParallaxAnchor()
        lastPhysicalCalibrationKey = nil
        lastOrientedPanelCam = nil
        lastRawStageSample = nil
        lastAutoCenterFlipX = nil
        wasAutoCenterSeated = false
        needsReResolveOnNextEval = false
        pendingJumpAnchor = nil
        pendingJumpConfirmCount = 0
        pendingJumpFramesHeld = 0
        droppedJumpCount = 0
        poseAgeWindowMs.removeAll(keepingCapacity: true)
        telemetry = TrackingTelemetry()
    }

    /// Computes the heroic seated resting eye position used when `calibration.autoCenterSeated == true`.
    ///
    /// Starts from `neutralEyeMeters` (`(0.0, 0.168, 0.440)`), applies vertical pitch trim around
    /// `geometry.stagePivot` in the YZ plane relative to baseline `24.0°` with the same sign as
    /// `FoldedStageGeometry` (`+pitch` -> eye moves DOWN `-Y` and FORWARD `+Z` -> lifts hero higher
    /// up the upright wall), and adds fine horizontal trim `clamp(seatedTrimXMeters, -0.080, +0.080)`.
    static func seatedRestingEye(
        calibration: CalibrationSettings,
        geometry: FoldedStageGeometry
    ) -> SIMD3<Float> {
        let pivot = geometry.stagePivot
        let rel = Self.neutralEyeMeters - pivot

        let rawPitch = calibration.cameraPitchOffsetDegrees.isFinite
            ? calibration.cameraPitchOffsetDegrees
            : 24.0
        let deltaDeg = min(max(rawPitch - 24.0, -20.0), 22.0)
        let deltaRad = deltaDeg * (.pi / 180.0)
        let cp = cos(deltaRad)
        let sp = sin(deltaRad)

        let rotatedY = cp * rel.y - sp * rel.z
        let rotatedZ = sp * rel.y + cp * rel.z

        let rawTrimX = calibration.seatedTrimXMeters.isFinite
            ? calibration.seatedTrimXMeters
            : 0.0
        let fineTrimX = min(max(rawTrimX, -0.080), 0.080)

        return SIMD3<Float>(
            pivot.x + rel.x + fineTrimX,
            pivot.y + rotatedY,
            pivot.z + rotatedZ
        )
    }

    /// Smooth `C^1` ergonomic `tanh` viewpoint cushion keeping extreme head leans comfortably framed
    /// inside the glass without slamming onto hard floor/edge clamps:
    /// - Symmetric lateral cushion: `restingEye.x + 0.175 * tanh(dx / 0.175)` (~95% linear inside `±70 mm`).
    /// - Asymmetric vertical cushion into `[0.125, 0.380] m` (prevents low-Y floor-clamp corner shooting).
    /// - Asymmetric depth cushion into `[0.280, 0.650] m`.
    nonisolated static func applyErgonomicViewpointCushion(
        _ stageEye: SIMD3<Float>,
        restingEye: SIMD3<Float>
    ) -> SIMD3<Float> {
        let dx = stageEye.x - restingEye.x
        let maxAbsX = cushionMaxAbsDeltaXMeters
        let cushionedX = restingEye.x + maxAbsX * tanh(dx / maxAbsX)

        let refY = min(max(restingEye.y, cushionMinYMeters + 0.010), cushionMaxYMeters - 0.010)
        let dy = stageEye.y - refY
        let cushionedY: Float
        if dy >= 0.0 {
            let upSpan = max(cushionMaxYMeters - refY, 0.010)
            cushionedY = refY + upSpan * tanh(dy / upSpan)
        } else {
            let downSpan = max(refY - cushionMinYMeters, 0.010)
            cushionedY = refY + downSpan * tanh(dy / downSpan)
        }

        let refZ = min(max(restingEye.z, cushionMinZMeters + 0.020), cushionMaxZMeters - 0.020)
        let dz = stageEye.z - refZ
        let cushionedZ: Float
        if dz >= 0.0 {
            let farSpan = max(cushionMaxZMeters - refZ, 0.020)
            cushionedZ = refZ + farSpan * tanh(dz / farSpan)
        } else {
            let nearSpan = max(refZ - cushionMinZMeters, 0.020)
            cushionedZ = refZ + nearSpan * tanh(dz / nearSpan)
        }

        return SIMD3<Float>(cushionedX, cushionedY, cushionedZ)
    }

    // MARK: - Analytic Horizontal Center-Lock & Zero-Parallax Depth Math

    nonisolated static let minStageDepthOffsetMeters: Float = -0.065
    nonisolated static let maxStageDepthOffsetMeters: Float = 0.035
    nonisolated static let maxCenterLockShiftXMeters: Float = 0.055

    /// Computes the uniform stage-space translation `(dx, 0, dz)` applied across scene content,
    /// floor/wall grids, shadows, and reflections:
    /// - `dz` shifts the stage deeper toward/behind the tilted wall plane (`[-0.065, +0.035] m`).
    /// - `dx` applies exact analytic horizontal Center-Lock compensation:
    ///   `dx = cLock * (h_front / d_eye) * (eyeStagePos.x - anchorStagePos.x)`, clamped to `±55 mm`.
    ///   At `centerLockStrength == 1.0`, the viewing ray from `eyeStagePos` through
    ///   `anchorStagePos + offset` pierces `geometry.wallPanel` at `x_hit == anchorStagePos.x`
    ///   (`0.000 mm` lateral drift) while preserving ~89% of the 3D look-around parallax angle.
    nonisolated static func computeStageAnchorOffset(
        eyeStagePos: SIMD3<Float>,
        anchorStagePos: SIMD3<Float>,
        geometry: FoldedStageGeometry,
        calibration: CalibrationSettings
    ) -> SIMD3<Float> {
        guard eyeStagePos.x.isFinite, eyeStagePos.y.isFinite, eyeStagePos.z.isFinite,
              anchorStagePos.x.isFinite, anchorStagePos.y.isFinite, anchorStagePos.z.isFinite
        else {
            return .zero
        }

        let rawDepthZ = calibration.stageDepthOffsetMeters.isFinite ? calibration.stageDepthOffsetMeters : 0.0
        let clampedDepthZ = min(max(rawDepthZ, minStageDepthOffsetMeters), maxStageDepthOffsetMeters)

        let rawCenterLock = calibration.centerLockStrength.isFinite ? calibration.centerLockStrength : 0.0
        let clampedCenterLock = min(max(rawCenterLock, 0.0), 1.0)

        guard clampedCenterLock > 1e-5 else {
            return SIMD3<Float>(0.0, 0.0, clampedDepthZ)
        }

        let wallPa = geometry.wallPanel.pa
        let wallNormal = geometry.wallNormal
        let shiftedAnchor = anchorStagePos + SIMD3<Float>(0.0, 0.0, clampedDepthZ)
        let hFront = simd_dot(wallNormal, shiftedAnchor - wallPa)
        let dEye = max(simd_dot(wallNormal, eyeStagePos - wallPa), 0.08)

        let rawDx = clampedCenterLock * (hFront / dEye) * (eyeStagePos.x - anchorStagePos.x)
        let dx = rawDx.isFinite
            ? min(max(rawDx, -maxCenterLockShiftXMeters), maxCenterLockShiftXMeters)
            : 0.0
        return SIMD3<Float>(dx, 0.0, clampedDepthZ)
    }

    /// Intersects the viewing ray from `eyeStagePos` through `worldTargetPos` with `geometry.wallPanel`
    /// and returns `(x_hit - wallCenter.x, y_hit_along_wallUp - wallHalfHeight)` in meters.
    /// Returns `.zero` if the ray is parallel to the wall plane or inputs are non-finite.
    nonisolated static func projectedWallDriftMeters(
        eyeStagePos: SIMD3<Float>,
        worldTargetPos: SIMD3<Float>,
        geometry: FoldedStageGeometry
    ) -> SIMD2<Float> {
        guard eyeStagePos.x.isFinite, eyeStagePos.y.isFinite, eyeStagePos.z.isFinite,
              worldTargetPos.x.isFinite, worldTargetPos.y.isFinite, worldTargetPos.z.isFinite
        else {
            return .zero
        }

        let panel = geometry.wallPanel
        let n = panel.normal
        let dEye = simd_dot(n, eyeStagePos - panel.pa)
        let dTarget = simd_dot(n, worldTargetPos - panel.pa)
        let denom = dEye - dTarget
        guard dEye > 1e-4, abs(denom) > 1e-4 else {
            return .zero
        }

        let t = dEye / denom
        guard t.isFinite else { return .zero }

        let hit = eyeStagePos + t * (worldTargetPos - eyeStagePos)
        let wallCenter = panel.center
        let driftX = hit.x - wallCenter.x
        let driftY = simd_dot(hit - panel.pa, panel.up) - (panel.height * 0.5)
        guard driftX.isFinite, driftY.isFinite else {
            return .zero
        }
        return SIMD2<Float>(driftX, driftY)
    }

    /// Solves the exact stage depth offset `dz ∈ [-0.065, +0.035] m` that places `anchorStagePos + (0, 0, dz)`
    /// directly onto `geometry.wallPanel`'s zero-parallax glass plane (`dot(wallNormal, p - wallPa) == 0`).
    nonisolated static func solveZeroParallaxDepthOffsetZ(
        anchorStagePos: SIMD3<Float>,
        geometry: FoldedStageGeometry
    ) -> Float {
        guard anchorStagePos.x.isFinite, anchorStagePos.y.isFinite, anchorStagePos.z.isFinite else {
            return 0.0
        }
        let wallPa = geometry.wallPanel.pa
        let wallNormal = geometry.wallNormal
        guard abs(wallNormal.z) > 1e-4 else { return 0.0 }

        let hFront = simd_dot(wallNormal, anchorStagePos - wallPa)
        let rawDz = -hFront / wallNormal.z
        guard rawDz.isFinite else { return 0.0 }
        return min(max(rawDz, minStageDepthOffsetMeters), maxStageDepthOffsetMeters)
    }

    /// Unlocks the frozen seated and Physical Room anchors so the user's current/next clean live pose
    /// becomes the new dead-center resting reference in one tap.
    func recenterAutoCenter() {
        unlockAutoCenterAnchor()
        unlockPhysicalParallaxAnchor()
        needsReResolveOnNextEval = true
    }

    private func unlockAutoCenterAnchor() {
        seatedPanelCamAnchor.unlock()
        seatedStageAnchor.unlock()
    }

    private func unlockPhysicalParallaxAnchor() {
        physicalParallaxAnchorState.unlock()
    }

    private func activeRestingReference(
        calibration: CalibrationSettings,
        geometry: FoldedStageGeometry
    ) -> SIMD3<Float> {
        if calibration.autoCenterSeated {
            return Self.seatedRestingEye(calibration: calibration, geometry: geometry)
        }
        return physicalParallaxAnchorState.value ?? Self.neutralEyeMeters
    }

    func mergeLiveDiagnostics(_ diagnostics: LiveTrackingDiagnostics) {
        telemetry.applyLiveDiagnostics(diagnostics)
        if !diagnostics.trackingBackend.isEmpty && telemetry.activeProviderName != "Manual" {
            telemetry.activeProviderName = diagnostics.trackingBackend
        }
    }

    func evaluateEyePosition(
        sample: EyeSample?,
        manualFallback: SIMD3<Float>,
        targetPresentationTimestamp: CFTimeInterval,
        geometry: FoldedStageGeometry,
        calibration: CalibrationSettings,
        isLiveMode: Bool,
        diagnostics: LiveTrackingDiagnostics? = nil,
        snapImmediately: Bool = false
    ) -> SIMD3<Float> {
        if let diagnostics {
            telemetry.applyLiveDiagnostics(diagnostics)
        }
        filter.updateParameters(
            minCutoffXY: calibration.minCutoffXY,
            betaXYPerMm: calibration.betaXYPerMm,
            minCutoffZ: calibration.minCutoffZ,
            betaZPerMm: calibration.betaZPerMm
        )

        if !isLiveMode {
            needsFilterResetOnReacquire = true
            clearPendingReacquire()
            lastProcessedSampleTimestamp = -Double.infinity
            hasRenderedLiveEye = false
            lastEvalTimestamp = -Double.infinity
            shouldSnapSpringOnInitialLock = false
            eyeBlender.reset()
            clearPendingJump()
            let clamped = PanelProjection.clampEyePosition(
                manualFallback,
                geometry: geometry,
                minFloorClearanceMeters: calibration.minFloorClearanceMeters,
                minWallClearanceMeters: calibration.minWallClearanceMeters
            )
            spring.reset(to: clamped)
            telemetry.isFaceTracked = false
            telemetry.cameraFPS = 0.0
            telemetry.poseAgeMs = 0.0
            telemetry.activeProviderName = "Manual"
            if diagnostics == nil {
                telemetry.trackingBackend = "Manual"
            }
            telemetry.activeEyeStageMm = clamped * 1000.0
            telemetry.droppedJumpCount = droppedJumpCount
            return clamped
        }

        if let sample {
            telemetry.activeProviderName = sample.providerName
            if diagnostics == nil {
                telemetry.trackingBackend = sample.providerName
                if !sample.captureDeviceLabel.isEmpty {
                    telemetry.captureDeviceLabel = sample.captureDeviceLabel
                }
                telemetry.rawFrameCount = sample.rawFrameCount
                telemetry.rawFaceCount = sample.rawFaceCount
                telemetry.trackingQuality = sample.trackingQuality
                telemetry.rawClockDeltaMs = sample.rawClockDeltaMs
                telemetry.visionOrientationLabel = sample.visionOrientationLabel
                telemetry.lastError = sample.lastError
                if let camPos = sample.cameraSpacePosition {
                    telemetry.rawCameraEyeMm = camPos * 1000.0
                }
            }
        } else if let diagnostics, !diagnostics.trackingBackend.isEmpty {
            telemetry.activeProviderName = diagnostics.trackingBackend
        } else {
            telemetry.activeProviderName = "ARKit Face"
        }

        if let sample,
           sample.isTracked,
           Self.isFreshFiniteSample(sample, at: targetPresentationTimestamp)
        {
            telemetry.cameraFPS = sample.cameraFPS
            let isNewSample = !hasProcessedAnySample || (sample.timestamp > lastProcessedSampleTimestamp + 1e-6)
            if snapImmediately {
                // Instant 0 ms Phoropter lens flip: re-evaluate live sample with new calibration and snap Spring3 + EyeBlender.
                needsReResolveOnNextEval = false
                clearPendingReacquire()
                let instantStagePos = resolveStagePosition(
                    from: sample,
                    geometry: geometry,
                    calibration: calibration,
                    allowAnchorUpdate: false
                )
                filter.reset()
                clearPendingJump()
                let filtered = filter.filter(positionMeters: instantStagePos, timestamp: sample.timestamp)
                lastFilteredStagePosition = filtered
                lastAcceptedSampleTimestamp = sample.timestamp
                lastProcessedSampleTimestamp = sample.timestamp
                hasEverTracked = true
                hasProcessedAnySample = true
                needsFilterResetOnReacquire = false
            } else if isNewSample
                || (!hasEverTracked && needsFilterResetOnReacquire)
                || (needsReResolveOnNextEval && !needsFilterResetOnReacquire)
            {
                let reResolveRequested = needsReResolveOnNextEval
                needsReResolveOnNextEval = false
                // While waiting for 3 calm frames on reacquisition, do not let an unconfirmed spike seed the anchor.
                let awaitingReacquire = hasEverTracked && needsFilterResetOnReacquire
                let resolvedStagePos = resolveStagePosition(
                    from: sample,
                    geometry: geometry,
                    calibration: calibration,
                    allowAnchorUpdate: (isNewSample || reResolveRequested) && !awaitingReacquire
                )
                ingestTrackedSample(
                    rawPos: resolvedStagePos,
                    timestamp: sample.timestamp
                )
            }

            let restingReference = activeRestingReference(calibration: calibration, geometry: geometry)
            let poseAgeSeconds = max(0.0, targetPresentationTimestamp - lastAcceptedSampleTimestamp)
            let poseAgeMs = poseAgeSeconds * 1000.0
            recordPoseAge(poseAgeMs)

            let awaitingReacquireConfirmation = hasEverTracked && needsFilterResetOnReacquire
            var candidate: SIMD3<Float>
            if awaitingReacquireConfirmation {
                // Hold the current calm rendered pose during the 2-frame (~33 ms) calm reacquisition gate.
                candidate = hasRenderedLiveEye ? spring.position : restingReference
            } else {
                candidate = lastFilteredStagePosition
                if calibration.predictionEnabled && pendingJumpConfirmCount == 0 && !snapImmediately {
                    candidate = applyTangentialPrediction(
                        filteredPosition: lastFilteredStagePosition,
                        velocityStage: filter.velocityMetersPerSecond,
                        rawLeadSeconds: Float(poseAgeSeconds),
                        geometry: geometry,
                        calibration: calibration
                    )
                }
                candidate = Self.applyErgonomicViewpointCushion(candidate, restingEye: restingReference)
            }

            let clampedTarget = PanelProjection.clampEyePosition(
                candidate,
                geometry: geometry,
                minFloorClearanceMeters: calibration.minFloorClearanceMeters,
                minWallClearanceMeters: calibration.minWallClearanceMeters
            )

            let outputEye = advanceSpringAndBlender(
                target: clampedTarget,
                at: targetPresentationTimestamp,
                geometry: geometry,
                calibration: calibration,
                snapImmediately: snapImmediately
            )

            telemetry.isFaceTracked = !awaitingReacquireConfirmation
            telemetry.poseAgeMs = poseAgeMs
            telemetry.activeEyeStageMm = outputEye * 1000.0
            telemetry.droppedJumpCount = droppedJumpCount
            return outputEye
        }

        // Face untracked, stale/frozen camera feed, non-finite sample, or not yet available in Live mode.
        if let sample,
           sample.timestamp.isFinite,
           targetPresentationTimestamp.isFinite,
           (targetPresentationTimestamp - sample.timestamp) <= Self.maxTrackedSampleAgeSeconds
        {
            telemetry.cameraFPS = sample.cameraFPS
        } else {
            telemetry.cameraFPS = 0.0
        }
        telemetry.isFaceTracked = false
        needsFilterResetOnReacquire = true
        clearPendingReacquire()
        clearPendingJump()

        let restingReference = activeRestingReference(calibration: calibration, geometry: geometry)
        let restingTarget = PanelProjection.clampEyePosition(
            Self.applyErgonomicViewpointCushion(restingReference, restingEye: restingReference),
            geometry: geometry,
            minFloorClearanceMeters: calibration.minFloorClearanceMeters,
            minWallClearanceMeters: calibration.minWallClearanceMeters
        )

        let candidate: SIMD3<Float>
        if hasEverTracked && targetPresentationTimestamp.isFinite {
            let elapsedSinceTracked = max(0.0, targetPresentationTimestamp - lastAcceptedSampleTimestamp)
            telemetry.poseAgeMs = elapsedSinceTracked * 1000.0
            let cushionedLast = Self.applyErgonomicViewpointCushion(
                lastFilteredStagePosition,
                restingEye: restingReference
            )
            if elapsedSinceTracked <= Self.faceLossHoldDurationSeconds {
                candidate = cushionedLast
            } else {
                let easeProgress = min(
                    max((elapsedSinceTracked - Self.faceLossHoldDurationSeconds) / Self.faceLossEaseDurationSeconds, 0.0),
                    1.0
                )
                let u = Float(easeProgress)
                let smoothBlend = u * u * (3.0 - 2.0 * u)
                candidate = simd_mix(
                    cushionedLast,
                    restingTarget,
                    SIMD3<Float>(repeating: smoothBlend)
                )
            }
        } else {
            telemetry.poseAgeMs = 0.0
            candidate = manualFallback
        }

        let clampedTarget = PanelProjection.clampEyePosition(
            candidate,
            geometry: geometry,
            minFloorClearanceMeters: calibration.minFloorClearanceMeters,
            minWallClearanceMeters: calibration.minWallClearanceMeters
        )

        let outputEye: SIMD3<Float>
        if hasEverTracked {
            outputEye = advanceSpringAndBlender(
                target: clampedTarget,
                at: targetPresentationTimestamp,
                geometry: geometry,
                calibration: calibration,
                snapImmediately: snapImmediately
            )
        } else {
            eyeBlender.reset()
            spring.reset(to: clampedTarget)
            hasRenderedLiveEye = false
            lastEvalTimestamp = targetPresentationTimestamp.isFinite ? targetPresentationTimestamp : -Double.infinity
            outputEye = clampedTarget
        }

        telemetry.activeEyeStageMm = outputEye * 1000.0
        telemetry.droppedJumpCount = droppedJumpCount
        return outputEye
    }

    func recordGlassPresentation(
        frameTimestamp: CFTimeInterval,
        presentedTime: CFTimeInterval,
        displayFPS: Double
    ) {
        if displayFPS.isFinite && displayFPS >= 0.0 {
            telemetry.displayFPS = displayFPS
        }

        let referenceTimestamp: CFTimeInterval
        if telemetry.isFaceTracked && lastAcceptedSampleTimestamp > 0.0 {
            referenceTimestamp = lastAcceptedSampleTimestamp
        } else {
            referenceTimestamp = frameTimestamp
        }

        if presentedTime >= referenceTimestamp {
            let latencyMs = (presentedTime - referenceTimestamp) * 1000.0
            if latencyMs.isFinite && latencyMs < 2000.0 {
                telemetry.glassLatencyMs = latencyMs
            }
        }
    }

    // MARK: - Optical Coordinate Resolution (Locked Seated Anchor, Flip X, Parallax Gain)

    private func resolveStagePosition(
        from sample: EyeSample,
        geometry: FoldedStageGeometry,
        calibration: CalibrationSettings,
        allowAnchorUpdate: Bool
    ) -> SIMD3<Float> {
        // Resolve physical stage eye position from raw panel-camera observation when present
        // (enables 0 ms Phoropter lens flips across flipX / pitch / offsetX / hingeOffset without waiting for next camera frame).
        let physicalStagePos: SIMD3<Float>
        var orientedPanelCam: SIMD3<Float>?

        if let rawPanel = sample.rawPanelCameraPosition {
            let (scaledCam, stagePos) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
                eyeInPanelCameraSpace: rawPanel,
                geometry: geometry,
                calibration: calibration
            )
            orientedPanelCam = scaledCam
            physicalStagePos = stagePos
        } else {
            physicalStagePos = sample.stageSpacePosition
            if let camPos = sample.cameraSpacePosition {
                var oriented = camPos
                if calibration.flipHorizontalTracking {
                    oriented.x = -oriented.x
                }
                orientedPanelCam = oriented
            }
        }

        if let cam = orientedPanelCam {
            lastOrientedPanelCam = cam
        }
        lastRawStageSample = physicalStagePos

        // Apply locked (static) autoCenterSeated or Physical Room parallax anchor mapping.
        // Both settle over the first 0.45 s / 15 calm frames and then FREEZE so leaning or looking away never drifts.
        var stagePos: SIMD3<Float>
        let parallaxAnchor: SIMD3<Float>
        if calibration.autoCenterSeated {
            let enteredAutoCenter = !wasAutoCenterSeated
            let flipChanged = (lastAutoCenterFlipX != nil && lastAutoCenterFlipX != calibration.flipHorizontalTracking)
            if enteredAutoCenter || flipChanged {
                unlockAutoCenterAnchor()
            }
            if enteredAutoCenter {
                unlockPhysicalParallaxAnchor()
                lastPhysicalCalibrationKey = nil
            }
            wasAutoCenterSeated = true
            lastAutoCenterFlipX = calibration.flipHorizontalTracking

            let restingEye = Self.seatedRestingEye(calibration: calibration, geometry: geometry)
            parallaxAnchor = restingEye

            if let cam = orientedPanelCam {
                let anchor = seatedPanelCamAnchor.resolve(
                    sampleValue: cam,
                    timestamp: sample.timestamp,
                    allowAnchorUpdate: allowAnchorUpdate,
                    lockWindowSeconds: Self.autoCenterLockWindowSeconds,
                    lockFrameCount: Self.autoCenterLockFrameCount,
                    calmToleranceMeters: Self.autoCenterCalmToleranceMeters
                )
                let camToStage = geometry.cameraToStageTransform(calibration: calibration)
                let deltaCam = cam - anchor
                let rotStage = simd_float3x3(columns: (
                    SIMD3<Float>(camToStage.columns.0.x, camToStage.columns.0.y, camToStage.columns.0.z),
                    SIMD3<Float>(camToStage.columns.1.x, camToStage.columns.1.y, camToStage.columns.1.z),
                    SIMD3<Float>(camToStage.columns.2.x, camToStage.columns.2.y, camToStage.columns.2.z)
                ))
                stagePos = restingEye + rotStage * deltaCam
            } else {
                let anchor = seatedStageAnchor.resolve(
                    sampleValue: physicalStagePos,
                    timestamp: sample.timestamp,
                    allowAnchorUpdate: allowAnchorUpdate,
                    lockWindowSeconds: Self.autoCenterLockWindowSeconds,
                    lockFrameCount: Self.autoCenterLockFrameCount,
                    calmToleranceMeters: Self.autoCenterCalmToleranceMeters
                )
                stagePos = restingEye + (physicalStagePos - anchor)
            }
        } else {
            let transitionedFromSeated = wasAutoCenterSeated
            wasAutoCenterSeated = false
            lastAutoCenterFlipX = nil

            let currentPhysicalKey = PhysicalCalibrationKey(calibration: calibration)
            if transitionedFromSeated || (lastPhysicalCalibrationKey != nil && lastPhysicalCalibrationKey != currentPhysicalKey) {
                unlockPhysicalParallaxAnchor()
            }
            lastPhysicalCalibrationKey = currentPhysicalKey

            parallaxAnchor = physicalParallaxAnchorState.resolve(
                sampleValue: physicalStagePos,
                timestamp: sample.timestamp,
                allowAnchorUpdate: allowAnchorUpdate,
                lockWindowSeconds: Self.autoCenterLockWindowSeconds,
                lockFrameCount: Self.autoCenterLockFrameCount,
                calmToleranceMeters: Self.autoCenterCalmToleranceMeters
            )
            stagePos = physicalStagePos
        }

        // Apply decoupled horizontal/vertical parallax gain scaling (`0.0...2.0`) around the locked resting anchor
        // (0.0 mm vertical/horizontal jump at rest when adjusting parallax gains!).
        let gainX = min(max(calibration.parallaxGain.isFinite ? calibration.parallaxGain : 1.0, 0.0), 2.0)
        let gainY = min(max(calibration.verticalParallaxGain.isFinite ? calibration.verticalParallaxGain : gainX, 0.0), 2.0)
        if abs(gainX - 1.0) > 1e-4 || abs(gainY - 1.0) > 1e-4 {
            let delta = stagePos - parallaxAnchor
            stagePos = parallaxAnchor + SIMD3<Float>(delta.x * gainX, delta.y * gainY, delta.z)
        }

        return stagePos
    }

    private static func isFreshFiniteSample(
        _ sample: EyeSample,
        at targetPresentationTimestamp: CFTimeInterval
    ) -> Bool {
        guard sample.timestamp.isFinite, targetPresentationTimestamp.isFinite else {
            return false
        }
        let pos = sample.stageSpacePosition
        guard pos.x.isFinite, pos.y.isFinite, pos.z.isFinite else {
            return false
        }
        if let rawCam = sample.rawPanelCameraPosition {
            guard rawCam.x.isFinite, rawCam.y.isFinite, rawCam.z.isFinite else {
                return false
            }
        }
        let sampleAge = targetPresentationTimestamp - sample.timestamp
        return sampleAge <= maxTrackedSampleAgeSeconds
    }

    private func ingestTrackedSample(rawPos: SIMD3<Float>, timestamp: CFTimeInterval) {
        lastProcessedSampleTimestamp = timestamp
        hasProcessedAnySample = true
        guard rawPos.x.isFinite, rawPos.y.isFinite, rawPos.z.isFinite else { return }

        if !hasEverTracked {
            filter.reset()
            clearPendingJump()
            let filtered = filter.filter(positionMeters: rawPos, timestamp: timestamp)
            lastFilteredStagePosition = filtered
            lastAcceptedSampleTimestamp = timestamp
            hasEverTracked = true
            hasProcessedAnySample = true
            needsFilterResetOnReacquire = false
            shouldSnapSpringOnInitialLock = true
            return
        }

        if needsFilterResetOnReacquire {
            // Count ONLY distinct camera timestamps so 120 Hz display ticks re-evaluating one 30 Hz camera frame
            // can never advance `pendingReacquireCount` multiple times on a single bad sample.
            guard timestamp > lastReacquireSampleTimestamp + 1e-6 else { return }
            lastReacquireSampleTimestamp = timestamp

            // Reacquiring face after loss: require 3 consecutive calm frames within 45 mm before accepting,
            // then glide smoothly over 0.35 s via EyeBlender so single-frame spikes never jump the stage.
            if let anchor = pendingReacquireAnchor,
               simd_distance(rawPos, anchor) <= Self.reacquireClusterToleranceMeters
            {
                pendingReacquireCount += 1
                pendingReacquireAnchor = rawPos
            } else {
                pendingReacquireAnchor = rawPos
                pendingReacquireCount = 1
            }

            if pendingReacquireCount < Self.reacquireConfirmationFrames {
                return
            }

            clearPendingReacquire()
            filter.reset()
            clearPendingJump()
            let filtered = filter.filter(positionMeters: rawPos, timestamp: timestamp)
            lastFilteredStagePosition = filtered
            lastAcceptedSampleTimestamp = timestamp
            hasProcessedAnySample = true
            needsFilterResetOnReacquire = false
            if hasRenderedLiveEye {
                eyeBlender.start(
                    from: spring.position,
                    at: timestamp,
                    duration: Self.reacquireBlendDurationSeconds
                )
            } else {
                shouldSnapSpringOnInitialLock = true
            }
            return
        }

        let jumpDistance = simd_distance(rawPos, lastFilteredStagePosition)
        if jumpDistance > Self.jumpThresholdMeters {
            if let anchor = pendingJumpAnchor,
               simd_distance(rawPos, anchor) <= Self.jumpClusterToleranceMeters
            {
                pendingJumpConfirmCount += 1
                pendingJumpAnchor = rawPos
            } else {
                pendingJumpAnchor = rawPos
                pendingJumpConfirmCount = 1
            }
            pendingJumpFramesHeld += 1

            if pendingJumpConfirmCount >= Self.jumpConfirmationFrames
                || pendingJumpFramesHeld >= Self.jumpMaxHoldFrames
            {
                // Confirmed genuine fast lean (or hold cap reached): reset filter & glide smoothly over 0.45 s.
                filter.reset()
                clearPendingJump()
                let filtered = filter.filter(positionMeters: rawPos, timestamp: timestamp)
                lastFilteredStagePosition = filtered
                lastAcceptedSampleTimestamp = timestamp
                if hasRenderedLiveEye {
                    eyeBlender.start(from: spring.position, at: timestamp)
                } else {
                    shouldSnapSpringOnInitialLock = true
                }
            } else {
                droppedJumpCount += 1
            }
            return
        }

        clearPendingJump()
        let filtered = filter.filter(positionMeters: rawPos, timestamp: timestamp)
        lastFilteredStagePosition = filtered
        lastAcceptedSampleTimestamp = timestamp
        hasProcessedAnySample = true
    }

    private func clearPendingJump() {
        pendingJumpAnchor = nil
        pendingJumpConfirmCount = 0
        pendingJumpFramesHeld = 0
    }

    private func clearPendingReacquire() {
        pendingReacquireAnchor = nil
        pendingReacquireCount = 0
        lastReacquireSampleTimestamp = -Double.infinity
    }

    private func applyTangentialPrediction(
        filteredPosition: SIMD3<Float>,
        velocityStage: SIMD3<Float>,
        rawLeadSeconds: Float,
        geometry: FoldedStageGeometry,
        calibration: CalibrationSettings
    ) -> SIMD3<Float> {
        let maxLead = max(calibration.maxPredictionLeadSeconds, 0.0)
        let maxOffset = max(calibration.maxPredictionOffsetMeters, 0.0)
        guard maxLead > 1e-5, maxOffset > 1e-6, rawLeadSeconds > 0.0 else {
            return filteredPosition
        }

        // Smooth C-infinity tanh saturation prevents hard-cap sawtooth judder at 120 Hz.
        let effectiveLead = maxLead * tanh(rawLeadSeconds / maxLead)

        // Project velocity orthogonal to the camera-to-eye ray: radial depth is filtered without prediction.
        let cameraToStage = geometry.cameraToStageTransform(calibration: calibration)
        let cameraOrigin = SIMD3<Float>(
            cameraToStage.columns.3.x,
            cameraToStage.columns.3.y,
            cameraToStage.columns.3.z
        )
        let ray = filteredPosition - cameraOrigin
        let rayLength = simd_length(ray)

        let tangentialVelocity: SIMD3<Float>
        if rayLength > 1e-4 {
            let rayDir = ray / rayLength
            let radialComponent = simd_dot(velocityStage, rayDir) * rayDir
            tangentialVelocity = velocityStage - radialComponent
        } else {
            tangentialVelocity = SIMD3<Float>(velocityStage.x, velocityStage.y, 0.0)
        }

        // Velocity deadband prevents amplifying stationary RGB noise into jitter.
        let tangentialSpeed = simd_length(tangentialVelocity)
        guard tangentialSpeed >= Self.predictionVelocityDeadbandMetersPerSecond else {
            return filteredPosition
        }
        let effectiveSpeed = tangentialSpeed - Self.predictionVelocityDeadbandMetersPerSecond
        let deadbandedVelocity = tangentialVelocity * (effectiveSpeed / tangentialSpeed)

        let rawOffset = deadbandedVelocity * effectiveLead
        let rawOffsetLength = simd_length(rawOffset)
        guard rawOffsetLength > 1e-6 else {
            return filteredPosition
        }

        let saturatedLength = maxOffset * tanh(rawOffsetLength / maxOffset)
        let predictedOffset = rawOffset * (saturatedLength / rawOffsetLength)
        return filteredPosition + predictedOffset
    }

    private func advanceSpringAndBlender(
        target: SIMD3<Float>,
        at timestamp: CFTimeInterval,
        geometry: FoldedStageGeometry,
        calibration: CalibrationSettings,
        snapImmediately: Bool
    ) -> SIMD3<Float> {
        guard timestamp.isFinite else {
            eyeBlender.reset()
            spring.reset(to: target)
            hasRenderedLiveEye = true
            shouldSnapSpringOnInitialLock = false
            return target
        }

        if snapImmediately || !hasRenderedLiveEye || shouldSnapSpringOnInitialLock || !lastEvalTimestamp.isFinite {
            eyeBlender.reset()
            spring.reset(to: target)
            hasRenderedLiveEye = true
            shouldSnapSpringOnInitialLock = false
            lastEvalTimestamp = timestamp
            return target
        }

        let blendedTarget = eyeBlender.apply(to: target, at: timestamp)

        let rawDt = timestamp - lastEvalTimestamp
        lastEvalTimestamp = timestamp
        guard rawDt > 0.0 else {
            return spring.position
        }

        let dt = Float(min(max(rawDt, 0.001), 1.0))
        let stepped = spring.step(toward: blendedTarget, dt: dt)
        let clamped = PanelProjection.clampEyePosition(
            stepped,
            geometry: geometry,
            minFloorClearanceMeters: calibration.minFloorClearanceMeters,
            minWallClearanceMeters: calibration.minWallClearanceMeters
        )
        spring.position = clamped
        return clamped
    }

    private func recordPoseAge(_ ageMs: Double) {
        guard ageMs.isFinite, ageMs >= 0.0 else { return }
        poseAgeWindowMs.append(ageMs)
        if poseAgeWindowMs.count > maxTelemetryWindow {
            poseAgeWindowMs.removeFirst()
        }

        let sorted = poseAgeWindowMs.sorted()
        let p95Index = min(Int(ceil(Double(sorted.count) * 0.95)) - 1, sorted.count - 1)
        telemetry.p95PoseAgeMs = sorted[max(p95Index, 0)]
    }
}
