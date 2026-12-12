import Foundation
import Metal
import simd
import XCTest
@testable import Ghostlight

final class TrackerMathTests: XCTestCase {
    /// Zero-offset Physical Room calibration helper for unit tests validating raw optical transforms,
    /// jump rejection, staleness, prediction, or noise damping independent of seated auto-centering.
    private static var rawPhysicalCalibration: CalibrationSettings {
        var cal = CalibrationSettings()
        cal.cameraPitchOffsetDegrees = 0.0
        cal.autoCenterSeated = false
        cal.parallaxGain = 1.0
        cal.verticalParallaxGain = 1.0
        return cal
    }

    func testDefaultCalibrationSettingsMatchVerifiedDuoBaseline() {
        let defaults = CalibrationSettings()
        XCTAssertEqual(defaults.cameraPitchOffsetDegrees, 22.9, accuracy: 1e-5)
        XCTAssertTrue(defaults.autoCenterSeated)
        XCTAssertEqual(defaults.parallaxGain, 0.80, accuracy: 1e-5)
        XCTAssertEqual(defaults.backWallMode, .deepRoom)
        XCTAssertFalse(defaults.flipHorizontalTracking)
        XCTAssertEqual(defaults.seatedTrimXMeters, 0.0, accuracy: 1e-5)
        XCTAssertEqual(defaults.hingeAngleOffsetDegrees, 0.0, accuracy: 1e-5)
    }

    @MainActor
    func testDefaultCalibrationSettingsEndToEndPosePredictorSeatedAndLean() {
        // End-to-end verification passing UNCHANGED CalibrationSettings() (22.9° / autoCenterSeated=true / 0.80×)
        // directly through PosePredictor.evaluateEyePosition for initial seated lock + sideways lean.
        let defaults = CalibrationSettings()
        let geometry = FoldedStageGeometry()
        let predictor = PosePredictor()
        let expectedResting = PosePredictor.seatedRestingEye(calibration: defaults, geometry: geometry)

        // Verify 22.9° seated pitch applies the expected -1.1° trim relative to 24.0° neutral without clamping.
        XCTAssertEqual(expectedResting.x, 0.0, accuracy: 1e-5)
        XCTAssertEqual(expectedResting.y, 0.1758, accuracy: 0.001)
        XCTAssertEqual(expectedResting.z, 0.4367, accuracy: 0.001)

        let offCenterPanel = SIMD3<Float>(-0.085, 0.060, 0.460)
        let (_, offCenterStage) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: offCenterPanel,
            geometry: geometry,
            calibration: defaults
        )
        let initialSample = EyeSample(
            cameraSpacePosition: offCenterPanel,
            stageSpacePosition: offCenterStage,
            timestamp: 10.0,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal",
            rawPanelCameraPosition: offCenterPanel
        )
        let firstSeated = predictor.evaluateEyePosition(
            sample: initialSample,
            manualFallback: defaults.manualEyeMeters,
            targetPresentationTimestamp: 10.008,
            geometry: geometry,
            calibration: defaults,
            isLiveMode: true
        )
        XCTAssertEqual(
            simd_distance(firstSeated, expectedResting),
            0.0,
            accuracy: 1e-4,
            "First live frame with shipped defaults must auto-center to seatedRestingEye at 22.9°"
        )

        // Sideways lean (+50 mm right in panel-camera space) must scale cleanly by shipped 0.80× parallaxGain
        // -> +40 mm in +X without shifting resting elevation (snapImmediately checks exact optical target).
        let leanPanel = offCenterPanel + SIMD3<Float>(0.050, 0.0, 0.0)
        let (_, leanStage) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: leanPanel,
            geometry: geometry,
            calibration: defaults
        )
        let leanSample = EyeSample(
            cameraSpacePosition: leanPanel,
            stageSpacePosition: leanStage,
            timestamp: 10.016,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal",
            rawPanelCameraPosition: leanPanel
        )
        let snappedLean = predictor.evaluateEyePosition(
            sample: leanSample,
            manualFallback: defaults.manualEyeMeters,
            targetPresentationTimestamp: 10.024,
            geometry: geometry,
            calibration: defaults,
            isLiveMode: true,
            snapImmediately: true
        )
        XCTAssertEqual(
            snappedLean.x - firstSeated.x,
            0.040,
            accuracy: 1e-3,
            "50 mm sideways lean with shipped 0.80× parallaxGain and flipX=false must produce +40 mm stage X shift"
        )
        XCTAssertEqual(
            snappedLean.y,
            firstSeated.y,
            accuracy: 1e-3,
            "Pure sideways lean must preserve shipped 22.9° seated resting elevation"
        )

        // Normal (non-snapped) live 60/120 Hz evaluation with unchanged defaults tracks the lean smoothly without overshoot.
        let livePredictor = PosePredictor()
        let liveInitialSample = EyeSample(
            cameraSpacePosition: offCenterPanel,
            stageSpacePosition: offCenterStage,
            timestamp: 20.0,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal",
            rawPanelCameraPosition: offCenterPanel
        )
        let liveFirst = livePredictor.evaluateEyePosition(
            sample: liveInitialSample,
            manualFallback: defaults.manualEyeMeters,
            targetPresentationTimestamp: 20.008,
            geometry: geometry,
            calibration: defaults,
            isLiveMode: true
        )
        XCTAssertEqual(simd_distance(liveFirst, expectedResting), 0.0, accuracy: 1e-4)

        var latestLive = liveFirst
        for i in 1...36 { // 0.30 s at 120 Hz with 60 Hz camera samples
            let tDisp = 20.0 + Double(i) / 120.0
            let tCam = 20.0 + Double(i - (i % 2)) / 120.0
            let sample = EyeSample(
                cameraSpacePosition: leanPanel,
                stageSpacePosition: leanStage,
                timestamp: tCam,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal",
                rawPanelCameraPosition: leanPanel
            )
            latestLive = livePredictor.evaluateEyePosition(
                sample: sample,
                manualFallback: defaults.manualEyeMeters,
                targetPresentationTimestamp: tDisp,
                geometry: geometry,
                calibration: defaults,
                isLiveMode: true
            )
            XCTAssertLessThanOrEqual(
                latestLive.x - liveFirst.x,
                0.041,
                "Live tracking with shipped 0.80× defaults must never overshoot the +40 mm scaled target"
            )
        }
        XCTAssertGreaterThan(
            latestLive.x - liveFirst.x,
            0.020,
            "Live tracking with shipped defaults must respond smoothly in +X during a sideways lean"
        )
        XCTAssertEqual(latestLive.y, liveFirst.y, accuracy: 0.003)
    }

    func testOneEuroFilterMillimeterUnitScalingEquivalence() {
        // Filtering meters internally in mm with beta_mm = 0.02 / 0.01 must match
        // filtering directly in meters with beta_m = 20.0 / 10.0 (1000x scaling).
        var mmFilter = OneEuroFilter3DMillimeters(
            minCutoffXY: 1.2,
            betaXYPerMm: 0.02,
            minCutoffZ: 0.8,
            betaZPerMm: 0.01,
            dCutoff: 1.0
        )

        var meterX = OneEuroFilter1D(minCutoff: 1.2, beta: 20.0, dCutoff: 1.0)
        var meterY = OneEuroFilter1D(minCutoff: 1.2, beta: 20.0, dCutoff: 1.0)
        var meterZ = OneEuroFilter1D(minCutoff: 0.8, beta: 10.0, dCutoff: 1.0)

        var unscaledMeterX = OneEuroFilter1D(minCutoff: 1.2, beta: 0.02, dCutoff: 1.0)

        var maxDiff: Float = 0.0
        var unscaledDiffAtPeak: Float = 0.0

        for i in 0..<90 {
            let t = Double(i) / 60.0
            let pos = SIMD3<Float>(
                0.15 * sin(Float(t) * 4.0),
                0.23 + 0.05 * cos(Float(t) * 3.0),
                0.42 + 0.04 * sin(Float(t) * 2.0)
            )
            let outMM = mmFilter.filter(positionMeters: pos, timestamp: t)
            let outMeters = SIMD3<Float>(
                meterX.filter(value: pos.x, timestamp: t),
                meterY.filter(value: pos.y, timestamp: t),
                meterZ.filter(value: pos.z, timestamp: t)
            )
            let outUnscaledX = unscaledMeterX.filter(value: pos.x, timestamp: t)

            maxDiff = max(maxDiff, simd_distance(outMM, outMeters))
            unscaledDiffAtPeak = max(unscaledDiffAtPeak, abs(outMM.x - outUnscaledX))
        }

        XCTAssertLessThan(maxDiff, 1e-5, "mm-domain filter must match 1000x-beta meter-domain filter")
        XCTAssertGreaterThan(
            unscaledDiffAtPeak,
            0.01,
            "Unscaled beta in meters should lag significantly behind mm-domain tuning"
        )
    }

    func testOneEuroFilterTimestampDtHandlingAndVelocityResetOnReacquisition() {
        var filter = OneEuroFilter3DMillimeters()
        let p0 = SIMD3<Float>(0.0, 0.23, 0.42)
        let first = filter.filter(positionMeters: p0, timestamp: 1.0)
        XCTAssertEqual(simd_distance(first, p0), 0.0, accuracy: 1e-6)
        XCTAssertEqual(simd_length(filter.velocityMetersPerSecond), 0.0, accuracy: 1e-6)

        // Duplicate / non-increasing timestamp is clamped safely to dt = 1e-3 without NaN.
        let dup = filter.filter(positionMeters: SIMD3<Float>(0.01, 0.23, 0.42), timestamp: 1.0)
        XCTAssertTrue(dup.x.isFinite && dup.y.isFinite && dup.z.isFinite)

        // Irregular variable frame times build up responsive velocity.
        let timestamps: [Double] = [1.016, 1.033, 1.066, 1.074, 1.091]
        for (idx, t) in timestamps.enumerated() {
            let x = 0.02 + Float(idx + 1) * 0.025
            _ = filter.filter(positionMeters: SIMD3<Float>(x, 0.23, 0.42), timestamp: t)
        }
        XCTAssertGreaterThan(filter.velocityMetersPerSecond.x, 0.3)

        // Reset on face reacquisition clears velocity immediately and avoids overshoot.
        filter.reset()
        XCTAssertFalse(filter.isInitialized)
        let reacquiredPos = SIMD3<Float>(-0.12, 0.26, 0.45)
        let reacquiredOut = filter.filter(positionMeters: reacquiredPos, timestamp: 2.0)
        XCTAssertEqual(simd_distance(reacquiredOut, reacquiredPos), 0.0, accuracy: 1e-6)
        XCTAssertEqual(simd_length(filter.velocityMetersPerSecond), 0.0, accuracy: 1e-6)
    }

    @MainActor
    func testJumpRejectionVsFastLeanConfirmationNoLockout() {
        let predictor = PosePredictor()
        let geometry = FoldedStageGeometry()
        var calibration = Self.rawPhysicalCalibration
        calibration.predictionEnabled = false

        let basePos = SIMD3<Float>(0.0, 0.23, 0.42)
        let cushionedBasePos = PosePredictor.applyErgonomicViewpointCushion(basePos, restingEye: basePos)
        let glitchPos = SIMD3<Float>(0.30, 0.23, 0.42) // 300 mm jump (> 140 mm threshold)

        // Establish steady tracking.
        for i in 0..<5 {
            let t = 10.0 + Double(i) * (1.0 / 60.0)
            let sample = EyeSample(
                cameraSpacePosition: nil,
                stageSpacePosition: basePos,
                timestamp: t,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal"
            )
            let eye = predictor.evaluateEyePosition(
                sample: sample,
                manualFallback: basePos,
                targetPresentationTimestamp: t + 0.008,
                geometry: geometry,
                calibration: calibration,
                isLiveMode: true
            )
            XCTAssertEqual(simd_distance(eye, cushionedBasePos), 0.0, accuracy: 1e-4)
        }

        // 1-frame and 2-frame glitch (> 140 mm) must be rejected.
        let tGlitch1 = 10.10
        let glitchSample1 = EyeSample(
            cameraSpacePosition: nil,
            stageSpacePosition: glitchPos,
            timestamp: tGlitch1,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal"
        )
        let afterGlitch1 = predictor.evaluateEyePosition(
            sample: glitchSample1,
            manualFallback: basePos,
            targetPresentationTimestamp: tGlitch1 + 0.008,
            geometry: geometry,
            calibration: calibration,
            isLiveMode: true
        )
        XCTAssertEqual(simd_distance(afterGlitch1, cushionedBasePos), 0.0, accuracy: 1e-4)
        XCTAssertEqual(predictor.telemetry.droppedJumpCount, 1)

        // Second 120 Hz display tick seeing the SAME camera timestamp must not double-count drop.
        _ = predictor.evaluateEyePosition(
            sample: glitchSample1,
            manualFallback: basePos,
            targetPresentationTimestamp: tGlitch1 + 0.016,
            geometry: geometry,
            calibration: calibration,
            isLiveMode: true
        )
        XCTAssertEqual(predictor.telemetry.droppedJumpCount, 1)

        // Return to basePos clears the pending jump cleanly.
        let tReturn = 10.12
        let returnSample = EyeSample(
            cameraSpacePosition: nil,
            stageSpacePosition: basePos,
            timestamp: tReturn,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal"
        )
        let afterReturn = predictor.evaluateEyePosition(
            sample: returnSample,
            manualFallback: basePos,
            targetPresentationTimestamp: tReturn + 0.008,
            geometry: geometry,
            calibration: calibration,
            isLiveMode: true
        )
        XCTAssertEqual(simd_distance(afterReturn, cushionedBasePos), 0.0, accuracy: 1e-4)

        // Now simulate a genuine sustained fast lean (220 mm sideways across 3 consecutive frames).
        let fastLeanPos = SIMD3<Float>(0.22, 0.25, 0.44)
        let cushionedFastLeanPos = PosePredictor.applyErgonomicViewpointCushion(fastLeanPos, restingEye: basePos)
        var leanOutput = cushionedBasePos
        for frame in 0..<3 {
            let t = 10.20 + Double(frame) * (1.0 / 60.0)
            let leanSample = EyeSample(
                cameraSpacePosition: nil,
                stageSpacePosition: fastLeanPos,
                timestamp: t,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal"
            )
            leanOutput = predictor.evaluateEyePosition(
                sample: leanSample,
                manualFallback: basePos,
                targetPresentationTimestamp: t + 0.008,
                geometry: geometry,
                calibration: calibration,
                isLiveMode: true
            )
            if frame < 2 {
                XCTAssertEqual(simd_distance(leanOutput, cushionedBasePos), 0.0, accuracy: 1e-4)
            }
        }
        // Confirmed on frame 3: glides smoothly via 0.45 s EyeBlender (no hard snap, no lockout),
        // converging cleanly to `cushionedFastLeanPos` over the next ~0.6 s!
        for step in 1...40 {
            let t = 10.24 + Double(step) * (1.0 / 60.0)
            let holdLeanSample = EyeSample(
                cameraSpacePosition: nil,
                stageSpacePosition: fastLeanPos,
                timestamp: t,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal"
            )
            leanOutput = predictor.evaluateEyePosition(
                sample: holdLeanSample,
                manualFallback: basePos,
                targetPresentationTimestamp: t + 0.008,
                geometry: geometry,
                calibration: calibration,
                isLiveMode: true
            )
        }
        XCTAssertEqual(simd_distance(leanOutput, cushionedFastLeanPos), 0.0, accuracy: 0.002)
    }

    @MainActor
    func testFaceLossHoldForOnePointFiveSecondsThenGentleEaseToNeutral() {
        let predictor = PosePredictor()
        let geometry = FoldedStageGeometry()
        var calibration = Self.rawPhysicalCalibration
        calibration.predictionEnabled = false

        // Lock Physical Room resting anchor at neutralEyeMeters, then move to trackedPos before losing face.
        for i in 0..<18 {
            let tRest = 19.0 + Double(i) / 60.0
            let restSample = EyeSample(
                cameraSpacePosition: nil,
                stageSpacePosition: PosePredictor.neutralEyeMeters,
                timestamp: tRest,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal"
            )
            _ = predictor.evaluateEyePosition(
                sample: restSample,
                manualFallback: PosePredictor.neutralEyeMeters,
                targetPresentationTimestamp: tRest + 0.008,
                geometry: geometry,
                calibration: calibration,
                isLiveMode: true
            )
        }
        XCTAssertTrue(predictor.isPhysicalParallaxAnchorLocked)

        let trackedPos = SIMD3<Float>(0.16, 0.30, 0.48)
        let cushionedTracked = PosePredictor.applyErgonomicViewpointCushion(
            trackedPos,
            restingEye: PosePredictor.neutralEyeMeters
        )
        let tTracked = 20.0
        let sample = EyeSample(
            cameraSpacePosition: nil,
            stageSpacePosition: trackedPos,
            timestamp: tTracked,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal"
        )
        _ = predictor.evaluateEyePosition(
            sample: sample,
            manualFallback: PosePredictor.neutralEyeMeters,
            targetPresentationTimestamp: tTracked + 0.008,
            geometry: geometry,
            calibration: calibration,
            isLiveMode: true,
            snapImmediately: true
        )

        let lostSample = EyeSample(
            cameraSpacePosition: nil,
            stageSpacePosition: trackedPos,
            timestamp: tTracked + 0.1,
            isTracked: false,
            cameraFPS: 60.0,
            trackingQuality: "Normal"
        )

        // At +0.15 s and +0.32 s: still inside 0.35 s blink-only hold window -> holds exact last cushioned position.
        let holdEarly = predictor.evaluateEyePosition(
            sample: lostSample,
            manualFallback: PosePredictor.neutralEyeMeters,
            targetPresentationTimestamp: tTracked + 0.15,
            geometry: geometry,
            calibration: calibration,
            isLiveMode: true
        )
        let holdJustBeforeEnd = predictor.evaluateEyePosition(
            sample: lostSample,
            manualFallback: PosePredictor.neutralEyeMeters,
            targetPresentationTimestamp: tTracked + 0.32,
            geometry: geometry,
            calibration: calibration,
            isLiveMode: true
        )
        XCTAssertEqual(simd_distance(holdEarly, cushionedTracked), 0.0, accuracy: 1e-4)
        XCTAssertEqual(simd_distance(holdJustBeforeEnd, cushionedTracked), 0.0, accuracy: 1e-4)

        // At +0.80 s (0.45 s into the 0.90 s ease window): smoothly easing halfway toward neutral.
        let midEase = predictor.evaluateEyePosition(
            sample: lostSample,
            manualFallback: PosePredictor.neutralEyeMeters,
            targetPresentationTimestamp: tTracked + 0.80,
            geometry: geometry,
            calibration: calibration,
            isLiveMode: true
        )
        let totalDist = simd_distance(cushionedTracked, PosePredictor.neutralEyeMeters)
        let midDistToNeutral = simd_distance(midEase, PosePredictor.neutralEyeMeters)
        XCTAssertGreaterThan(midDistToNeutral, 0.02)
        XCTAssertLessThan(midDistToNeutral, totalDist - 0.02)

        // By +1.80 s (past 0.35 + 0.90 = 1.25 s + spring settle): fully eased to neutral.
        var settled = midEase
        for i in 1...12 {
            settled = predictor.evaluateEyePosition(
                sample: lostSample,
                manualFallback: PosePredictor.neutralEyeMeters,
                targetPresentationTimestamp: tTracked + 1.25 + Double(i) * 0.05,
                geometry: geometry,
                calibration: calibration,
                isLiveMode: true
            )
        }
        XCTAssertEqual(simd_distance(settled, PosePredictor.neutralEyeMeters), 0.0, accuracy: 1e-4)
    }

    func testPlaneClampingEnforcesFloorWallAndMaxDistanceConstraints() {
        let testAngles: [Float] = [70.0, 90.0, 119.0, 135.0, 180.0]
        let badCandidates: [SIMD3<Float>] = [
            SIMD3<Float>(0.0, -0.20, 0.40),
            SIMD3<Float>(0.0, 0.02, 0.05),
            SIMD3<Float>(0.0, 0.25, -0.30),
            SIMD3<Float>(0.0, 0.0, 0.0),
            SIMD3<Float>(2.5, 0.20, 0.30),
            SIMD3<Float>(0.0, 2.5, 3.0),
            SIMD3<Float>(.nan, .infinity, -.infinity),
        ]

        let minFloor: Float = 0.090
        let minWall: Float = 0.140
        let maxDist: Float = 1.20

        for angle in testAngles {
            var geometry = FoldedStageGeometry()
            geometry.hingeAngleDegrees = angle

            for candidate in badCandidates {
                let clamped = PanelProjection.clampEyePosition(
                    candidate,
                    geometry: geometry,
                    minFloorClearanceMeters: minFloor,
                    minWallClearanceMeters: minWall,
                    maxDistanceMeters: maxDist
                )
                XCTAssertTrue(clamped.x.isFinite && clamped.y.isFinite && clamped.z.isFinite)
                XCTAssertGreaterThanOrEqual(clamped.y, minFloor - 1e-5, "Floor clearance violated at \(angle)°")
                let wallDist = simd_dot(geometry.wallNormal, clamped - geometry.wallPanel.pa)
                XCTAssertGreaterThanOrEqual(wallDist, minWall - 1e-5, "Wall clearance violated at \(angle)°")
                let radialDist = simd_distance(clamped, geometry.stagePivot)
                XCTAssertLessThanOrEqual(radialDist, maxDist + 1e-3, "Max distance violated at \(angle)°")
            }
        }
    }

    @MainActor
    func testSmoothTangentialPredictionBoundsAndRadialNonPrediction() {
        let geometry = FoldedStageGeometry()
        var calibration = Self.rawPhysicalCalibration
        calibration.predictionEnabled = true
        calibration.maxPredictionLeadSeconds = 0.045
        calibration.maxPredictionOffsetMeters = 0.012

        // 1. Pure tangential motion (+X sideways across camera ray): smooth bounded prediction <= maxPredictionOffsetMeters.
        //    Compare identical histories with predictionEnabled=true vs predictionEnabled=false to isolate prediction from 120 Hz render damping.
        let predictorTangential = PosePredictor()
        let predictorTangentialNoPred = PosePredictor()
        var calNoPred = calibration
        calNoPred.predictionEnabled = false

        // Lock Physical Room resting anchor centered at x = 0 before starting the tangential sweep.
        let centerRest = SIMD3<Float>(0.0, 0.23, 0.42)
        for i in 0..<18 {
            let tRest = 29.0 + Double(i) * (1.0 / 60.0)
            let restSample = EyeSample(
                cameraSpacePosition: nil,
                stageSpacePosition: centerRest,
                timestamp: tRest,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal"
            )
            _ = predictorTangential.evaluateEyePosition(
                sample: restSample,
                manualFallback: centerRest,
                targetPresentationTimestamp: tRest,
                geometry: geometry,
                calibration: calibration,
                isLiveMode: true
            )
            _ = predictorTangentialNoPred.evaluateEyePosition(
                sample: restSample,
                manualFallback: centerRest,
                targetPresentationTimestamp: tRest,
                geometry: geometry,
                calibration: calNoPred,
                isLiveMode: true
            )
        }

        var lastT = 30.0
        var lastPos = centerRest
        for i in 0..<15 {
            lastT = 30.0 + Double(i) * (1.0 / 60.0)
            // Fast 0.8 m/s sideways motion through center (~13 mm per 60 Hz frame, well below 140 mm jump limit).
            lastPos = SIMD3<Float>(-0.10 + Float(i) * (0.8 / 60.0), 0.23, 0.42)
            let s = EyeSample(
                cameraSpacePosition: nil,
                stageSpacePosition: lastPos,
                timestamp: lastT,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal"
            )
            _ = predictorTangential.evaluateEyePosition(
                sample: s,
                manualFallback: lastPos,
                targetPresentationTimestamp: lastT,
                geometry: geometry,
                calibration: calibration,
                isLiveMode: true
            )
            _ = predictorTangentialNoPred.evaluateEyePosition(
                sample: s,
                manualFallback: lastPos,
                targetPresentationTimestamp: lastT,
                geometry: geometry,
                calibration: calNoPred,
                isLiveMode: true
            )
        }

        let baseSample = EyeSample(
            cameraSpacePosition: nil,
            stageSpacePosition: lastPos,
            timestamp: lastT,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal"
        )

        var previousOffset: Float = 0.0
        for leadMs in [8.0, 16.0, 25.0, 35.0, 60.0, 150.0] {
            let tTarget = lastT + leadMs / 1000.0
            let predicted = predictorTangential.evaluateEyePosition(
                sample: baseSample,
                manualFallback: lastPos,
                targetPresentationTimestamp: tTarget,
                geometry: geometry,
                calibration: calibration,
                isLiveMode: true
            )
            let unpredicted = predictorTangentialNoPred.evaluateEyePosition(
                sample: baseSample,
                manualFallback: lastPos,
                targetPresentationTimestamp: tTarget,
                geometry: geometry,
                calibration: calNoPred,
                isLiveMode: true
            )
            let offset = simd_distance(predicted, unpredicted)
            XCTAssertGreaterThan(offset, previousOffset - 1e-5, "Prediction should grow monotonically with lead time")
            XCTAssertLessThanOrEqual(
                offset,
                calibration.maxPredictionOffsetMeters + 1e-5,
                "Prediction must stay bounded by maxPredictionOffsetMeters"
            )
            previousOffset = offset
        }
        XCTAssertGreaterThan(previousOffset, 0.004, "Tangential motion should produce meaningful prediction")

        // 2. Pure radial motion straight along camera ray: radial depth must NOT be predicted.
        //    Use linear isotropic cutoffs (beta = 0) so per-axis adaptive cutoffs don't bend the diagonal ray,
        //    proving zero radial projection and zero total 3D prediction offset.
        var calRadialPred = calibration
        calRadialPred.minCutoffZ = calRadialPred.minCutoffXY
        calRadialPred.betaXYPerMm = 0.0
        calRadialPred.betaZPerMm = 0.0
        var calRadialNoPred = calRadialPred
        calRadialNoPred.predictionEnabled = false

        let predictorRadialWithPred = PosePredictor()
        let predictorRadialNoPred = PosePredictor()

        let camTransform = geometry.cameraToStageTransform(calibration: calRadialPred)
        let camOrigin = SIMD3<Float>(camTransform.columns.3.x, camTransform.columns.3.y, camTransform.columns.3.z)
        let rayDir = simd_normalize(SIMD3<Float>(0.0, 0.23, 0.42) - camOrigin)

        var lastRadialPos = camOrigin + rayDir * 0.35
        var lastRadialT = 40.0
        for i in 0..<25 {
            lastRadialT = 40.0 + Double(i) * (1.0 / 60.0)
            lastRadialPos = camOrigin + rayDir * (0.35 + Float(i) * 0.008)
            let s = EyeSample(
                cameraSpacePosition: nil,
                stageSpacePosition: lastRadialPos,
                timestamp: lastRadialT,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal"
            )
            _ = predictorRadialWithPred.evaluateEyePosition(
                sample: s,
                manualFallback: lastRadialPos,
                targetPresentationTimestamp: lastRadialT,
                geometry: geometry,
                calibration: calRadialPred,
                isLiveMode: true
            )
            _ = predictorRadialNoPred.evaluateEyePosition(
                sample: s,
                manualFallback: lastRadialPos,
                targetPresentationTimestamp: lastRadialT,
                geometry: geometry,
                calibration: calRadialNoPred,
                isLiveMode: true
            )
        }

        let radialSample = EyeSample(
            cameraSpacePosition: nil,
            stageSpacePosition: lastRadialPos,
            timestamp: lastRadialT,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal"
        )
        let radialPredAt40ms = predictorRadialWithPred.evaluateEyePosition(
            sample: radialSample,
            manualFallback: lastRadialPos,
            targetPresentationTimestamp: lastRadialT + 0.040,
            geometry: geometry,
            calibration: calRadialPred,
            isLiveMode: true
        )
        let radialNoPredAt40ms = predictorRadialNoPred.evaluateEyePosition(
            sample: radialSample,
            manualFallback: lastRadialPos,
            targetPresentationTimestamp: lastRadialT + 0.040,
            geometry: geometry,
            calibration: calRadialNoPred,
            isLiveMode: true
        )
        let radialDiff = radialPredAt40ms - radialNoPredAt40ms
        XCTAssertEqual(abs(simd_dot(radialDiff, rayDir)), 0.0, accuracy: 1e-5)
        XCTAssertEqual(
            simd_length(radialDiff),
            0.0,
            accuracy: 1e-4,
            "Pure radial motion along camera ray should have zero prediction offset"
        )
    }

    @MainActor
    func testCalibrationStorePersistenceResetAndRedactedJSONExport() {
        let suiteName = "com.ghostlight.tests.\(UUID().uuidString)"
        guard let defaults = UserDefaults(suiteName: suiteName) else {
            XCTFail("Failed to create isolated UserDefaults suite")
            return
        }
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let store = CalibrationStore(userDefaults: defaults, storageKey: "test_cal")
        store.settings.panelScale = 1.04
        store.settings.hingeAngleOffsetDegrees = -2.5
        store.settings.creaseModel = .bendRadiusTangent
        store.settings.twelveDataAPIKey = "secret-test-key-123"

        let reloaded = CalibrationStore(userDefaults: defaults, storageKey: "test_cal")
        XCTAssertEqual(reloaded.settings.panelScale, 1.04, accuracy: 1e-6)
        XCTAssertEqual(reloaded.settings.hingeAngleOffsetDegrees, -2.5, accuracy: 1e-6)
        XCTAssertEqual(reloaded.settings.creaseModel, .bendRadiusTangent)

        let json = reloaded.exportJSON(telemetry: TrackingTelemetry(), geometry: FoldedStageGeometry())
        XCTAssertTrue(json.contains("[redacted]"))
        XCTAssertFalse(json.contains("secret-test-key-123"))

        reloaded.reset()
        XCTAssertEqual(reloaded.settings, CalibrationSettings())
    }

    @MainActor
    func testManualEyeProviderOrbitZoomAndReset() {
        let geometry = FoldedStageGeometry()
        let provider = ManualEyeProvider()
        provider.start()
        XCTAssertTrue(provider.isActive)

        let initial = provider.currentEyeMeters
        provider.orbit(deltaX: 0.25, deltaY: 0.1, around: geometry.stagePivot)
        XCTAssertNotEqual(provider.currentEyeMeters, initial)

        let distBeforeZoom = simd_distance(provider.currentEyeMeters, geometry.stagePivot)
        provider.zoom(scaleFactor: 1.25, around: geometry.stagePivot)
        let distAfterZoom = simd_distance(provider.currentEyeMeters, geometry.stagePivot)
        XCTAssertLessThan(distAfterZoom, distBeforeZoom)

        provider.resetToNeutral(geometry: geometry)
        XCTAssertEqual(
            simd_distance(provider.currentEyeMeters, ManualEyeProvider.defaultEyeMeters),
            0.0,
            accuracy: 1e-4
        )
        provider.stop()
        XCTAssertFalse(provider.isActive)
    }

    @MainActor
    func testStaleAndNonFiniteTrackedSamplesFallThroughAndEaseToNeutral() {
        let predictor = PosePredictor()
        let geometry = FoldedStageGeometry()
        var calibration = Self.rawPhysicalCalibration
        calibration.predictionEnabled = false

        let manualFallback = SIMD3<Float>(-0.05, 0.24, 0.40)

        // 1. Non-finite tracked sample before any valid tracking must be rejected (no false isFaceTracked).
        let nanSample = EyeSample(
            cameraSpacePosition: nil,
            stageSpacePosition: SIMD3<Float>(.nan, 0.25, 0.42),
            timestamp: 49.0,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal"
        )
        let afterNaN = predictor.evaluateEyePosition(
            sample: nanSample,
            manualFallback: manualFallback,
            targetPresentationTimestamp: 49.008,
            geometry: geometry,
            calibration: calibration,
            isLiveMode: true
        )
        XCTAssertFalse(predictor.telemetry.isFaceTracked)
        XCTAssertEqual(simd_distance(afterNaN, manualFallback), 0.0, accuracy: 1e-4)

        // 2. Lock resting anchor at neutralEyeMeters, then establish valid live tracking at an off-center eye position.
        for i in 0..<18 {
            let tRest = 49.3 + Double(i) / 60.0
            let restSample = EyeSample(
                cameraSpacePosition: nil,
                stageSpacePosition: PosePredictor.neutralEyeMeters,
                timestamp: tRest,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal"
            )
            _ = predictor.evaluateEyePosition(
                sample: restSample,
                manualFallback: manualFallback,
                targetPresentationTimestamp: tRest + 0.008,
                geometry: geometry,
                calibration: calibration,
                isLiveMode: true
            )
        }
        XCTAssertTrue(predictor.isPhysicalParallaxAnchorLocked)

        let trackedPos = SIMD3<Float>(0.18, 0.30, 0.48)
        let cushionedTracked = PosePredictor.applyErgonomicViewpointCushion(
            trackedPos,
            restingEye: PosePredictor.neutralEyeMeters
        )
        let tTracked = 50.0
        let frozenTrackedSample = EyeSample(
            cameraSpacePosition: nil,
            stageSpacePosition: trackedPos,
            timestamp: tTracked,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal"
        )
        let freshEye = predictor.evaluateEyePosition(
            sample: frozenTrackedSample,
            manualFallback: manualFallback,
            targetPresentationTimestamp: tTracked + 0.05,
            geometry: geometry,
            calibration: calibration,
            isLiveMode: true,
            snapImmediately: true
        )
        XCTAssertTrue(predictor.telemetry.isFaceTracked)
        XCTAssertEqual(simd_distance(freshEye, cushionedTracked), 0.0, accuracy: 1e-4)

        // 3. Camera freezes: same `isTracked: true` sample ages past `maxTrackedSampleAgeSeconds` (0.40 s).
        //    At +0.45 s, sample is stale -> rejected (`isFaceTracked == false`, `cameraFPS == 0`), beginning ease.
        let staleHold = predictor.evaluateEyePosition(
            sample: frozenTrackedSample,
            manualFallback: manualFallback,
            targetPresentationTimestamp: tTracked + 0.45,
            geometry: geometry,
            calibration: calibration,
            isLiveMode: true
        )
        XCTAssertFalse(predictor.telemetry.isFaceTracked)
        XCTAssertEqual(predictor.telemetry.cameraFPS, 0.0, accuracy: 1e-6)
        XCTAssertLessThan(simd_distance(staleHold, cushionedTracked), 0.02)

        // 4. At +0.80 s (0.45 s into the 0.90 s ease window), stale tracked sample eases smoothly partway toward neutral.
        let staleMidEase = predictor.evaluateEyePosition(
            sample: frozenTrackedSample,
            manualFallback: manualFallback,
            targetPresentationTimestamp: tTracked + 0.80,
            geometry: geometry,
            calibration: calibration,
            isLiveMode: true
        )
        XCTAssertFalse(predictor.telemetry.isFaceTracked)
        let totalDist = simd_distance(cushionedTracked, PosePredictor.neutralEyeMeters)
        let midDistToNeutral = simd_distance(staleMidEase, PosePredictor.neutralEyeMeters)
        XCTAssertGreaterThan(midDistToNeutral, 0.02)
        XCTAssertLessThan(midDistToNeutral, totalDist - 0.02)

        // 5. By +2.00 s (well past 0.35 + 0.90 s), stale tracked sample settles cleanly at neutral.
        var staleSettled = staleMidEase
        for i in 1...12 {
            staleSettled = predictor.evaluateEyePosition(
                sample: frozenTrackedSample,
                manualFallback: manualFallback,
                targetPresentationTimestamp: tTracked + 1.30 + Double(i) * 0.05,
                geometry: geometry,
                calibration: calibration,
                isLiveMode: true
            )
        }
        XCTAssertFalse(predictor.telemetry.isFaceTracked)
        XCTAssertEqual(simd_distance(staleSettled, PosePredictor.neutralEyeMeters), 0.0, accuracy: 1e-4)

        // 6. Camera recovers with 3 calm frames at a new position -> 3-frame calm gate prevents frame-1 pop,
        //    then EyeBlender glides smoothly over 0.35 s to `cushionedRecovered` with `isFaceTracked == true`.
        let recoveredPos = SIMD3<Float>(-0.14, 0.25, 0.40)
        let cushionedRecovered = PosePredictor.applyErgonomicViewpointCushion(
            recoveredPos,
            restingEye: PosePredictor.neutralEyeMeters
        )
        var recoveredStart = staleSettled
        for calmIdx in 0..<3 {
            let ts = tTracked + 5.00 + Double(calmIdx) * (1.0 / 60.0)
            let recoveredSample = EyeSample(
                cameraSpacePosition: nil,
                stageSpacePosition: recoveredPos,
                timestamp: ts,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal"
            )
            recoveredStart = predictor.evaluateEyePosition(
                sample: recoveredSample,
                manualFallback: manualFallback,
                targetPresentationTimestamp: ts + 0.008,
                geometry: geometry,
                calibration: calibration,
                isLiveMode: true
            )
            if calmIdx < 2 {
                XCTAssertFalse(predictor.telemetry.isFaceTracked, "Frames 1-2 of calm reacquire gate must stay held")
            }
        }
        XCTAssertTrue(predictor.telemetry.isFaceTracked)
        // Smooth blend starts near neutral (no hard 140 mm pop on first reacquired frame).
        XCTAssertLessThan(simd_distance(recoveredStart, PosePredictor.neutralEyeMeters), 0.02)

        // After ~0.65 s of steady recovered samples, converges cleanly onto cushionedRecovered.
        var recoveredFinal = recoveredStart
        for step in 3...43 {
            let ts = tTracked + 5.00 + Double(step) * (1.0 / 60.0)
            let s = EyeSample(
                cameraSpacePosition: nil,
                stageSpacePosition: recoveredPos,
                timestamp: ts,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal"
            )
            recoveredFinal = predictor.evaluateEyePosition(
                sample: s,
                manualFallback: manualFallback,
                targetPresentationTimestamp: ts + 0.008,
                geometry: geometry,
                calibration: calibration,
                isLiveMode: true
            )
        }
        XCTAssertEqual(simd_distance(recoveredFinal, cushionedRecovered), 0.0, accuracy: 0.002)
    }

    @MainActor
    func testARKitFaceEyeProviderStopClearsLatestSample() {
        let provider = ARKitFaceEyeProvider()
        let sample = EyeSample(
            cameraSpacePosition: SIMD3<Float>(0.02, 0.04, 0.40),
            stageSpacePosition: SIMD3<Float>(0.02, 0.24, 0.42),
            timestamp: 100.0,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal"
        )

        provider.setSampleForTesting(sample)
        XCTAssertNotNil(provider.latestSample)

        provider.stop()
        XCTAssertNil(provider.latestSample)
        XCTAssertFalse(provider.isActive)

        if !ARKitFaceEyeProvider.isSupported {
            provider.setSampleForTesting(sample)
            XCTAssertNotNil(provider.latestSample)
            provider.start()
            XCTAssertNil(provider.latestSample)
            XCTAssertFalse(provider.isActive)
        }
    }

    @MainActor
    func testARKitFaceEyeProviderLazyInitLifecycleAndFallbackViewMatrix() {
        let provider = ARKitFaceEyeProvider()
        XCTAssertFalse(provider.isActive)
        XCTAssertNil(provider.latestSample)
        XCTAssertFalse(provider.cameraAccessDenied)

        var activeNotifications: [Bool] = []
        provider.onCameraActiveChanged = { activeNotifications.append($0) }

        provider.updateContext(geometry: FoldedStageGeometry(), calibration: CalibrationSettings())
        XCTAssertFalse(provider.isActive)

        provider.start()
        if !ARKitFaceEyeProvider.isSupported {
            XCTAssertFalse(provider.isActive)
            XCTAssertNil(provider.latestSample)
            XCTAssertEqual(activeNotifications.last, false)
        }

        // Calling stop() repeatedly is idempotent and clears tracking state safely.
        provider.stop()
        provider.stop()
        XCTAssertFalse(provider.isActive)
        XCTAssertNil(provider.latestSample)

        // Verify fallbackCameraViewMatrix at 0° (LandscapeRight), 90° (Portrait), 180°, 270°.
        var camTransform = matrix_identity_float4x4
        camTransform.columns.3 = SIMD4<Float>(0.10, -0.05, 0.20, 1.0)
        let worldPoint = SIMD4<Float>(0.10 + 0.04, -0.05 + 0.07, 0.20 - 0.40, 1.0)

        let v0 = ARKitFaceEyeProvider.fallbackCameraViewMatrix(
            cameraTransform: camTransform,
            viewRotationAngleDegrees: 0.0
        ) * worldPoint
        XCTAssertEqual(v0.x, 0.04, accuracy: 1e-5)
        XCTAssertEqual(v0.y, 0.07, accuracy: 1e-5)
        XCTAssertEqual(v0.z, -0.40, accuracy: 1e-5)

        let v90 = ARKitFaceEyeProvider.fallbackCameraViewMatrix(
            cameraTransform: camTransform,
            viewRotationAngleDegrees: 90.0
        ) * worldPoint
        XCTAssertEqual(v90.x, -0.07, accuracy: 1e-5)
        XCTAssertEqual(v90.y, 0.04, accuracy: 1e-5)
        XCTAssertEqual(v90.z, -0.40, accuracy: 1e-5)

        let v180 = ARKitFaceEyeProvider.fallbackCameraViewMatrix(
            cameraTransform: camTransform,
            viewRotationAngleDegrees: 180.0
        ) * worldPoint
        XCTAssertEqual(v180.x, -0.04, accuracy: 1e-5)
        XCTAssertEqual(v180.y, -0.07, accuracy: 1e-5)
        XCTAssertEqual(v180.z, -0.40, accuracy: 1e-5)

        let v270 = ARKitFaceEyeProvider.fallbackCameraViewMatrix(
            cameraTransform: camTransform,
            viewRotationAngleDegrees: 270.0
        ) * worldPoint
        XCTAssertEqual(v270.x, 0.07, accuracy: 1e-5)
        XCTAssertEqual(v270.y, -0.04, accuracy: 1e-5)
        XCTAssertEqual(v270.z, -0.40, accuracy: 1e-5)
    }

    func testVisionEyeTriangulatorGeometrySignsSelectionAndGuards() {
        let imageSize = CGSize(width: 720, height: 1280)
        // Portrait intrinsics: fx = fy = 600 px, principal point at center.
        let intrinsics = simd_float3x3(columns: (
            SIMD3<Float>(600.0, 0.0, 0.0),
            SIMD3<Float>(0.0, 600.0, 0.0),
            SIMD3<Float>(360.0, 640.0, 1.0)
        ))
        let geometry = FoldedStageGeometry()
        let calibration = Self.rawPhysicalCalibration

        // 1. Centered face: IPD = 0.125 * 720 = 90 px -> Z = 600 * 0.063 / 90 = 0.42 m.
        let centered = VisionEyeTriangulator.triangulateEyeInPanelCameraSpace(
            leftEyeOrientedNorm: SIMD2<Float>(0.4375, 0.5),
            rightEyeOrientedNorm: SIMD2<Float>(0.5625, 0.5),
            eyeSelection: .both,
            imageSize: imageSize,
            intrinsics: intrinsics,
            isMirroredOrientation: true
        )
        XCTAssertNotNil(centered)
        XCTAssertEqual(centered?.x ?? 99, 0.0, accuracy: 1e-5)
        XCTAssertEqual(centered?.y ?? 99, 0.0, accuracy: 1e-5)
        XCTAssertEqual(centered?.z ?? 0, 0.42, accuracy: 1e-4)

        // 2. Leaning viewer-right -> +X in panel-camera and stage space (mirrored u > 0.5 AND unmirrored u < 0.5).
        let mirroredRight = VisionEyeTriangulator.triangulateEyeInPanelCameraSpace(
            leftEyeOrientedNorm: SIMD2<Float>(0.5875, 0.5),
            rightEyeOrientedNorm: SIMD2<Float>(0.7125, 0.5),
            eyeSelection: .both,
            imageSize: imageSize,
            intrinsics: intrinsics,
            isMirroredOrientation: true
        )
        let unmirroredRight = VisionEyeTriangulator.triangulateEyeInPanelCameraSpace(
            leftEyeOrientedNorm: SIMD2<Float>(0.2875, 0.5),
            rightEyeOrientedNorm: SIMD2<Float>(0.4125, 0.5),
            eyeSelection: .both,
            imageSize: imageSize,
            intrinsics: intrinsics,
            isMirroredOrientation: false
        )
        XCTAssertNotNil(mirroredRight)
        XCTAssertNotNil(unmirroredRight)
        XCTAssertGreaterThan(mirroredRight?.x ?? 0, 0.05)
        XCTAssertEqual(mirroredRight?.x ?? 0, unmirroredRight?.x ?? -1, accuracy: 1e-5)
        let (_, stageRight) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: mirroredRight ?? .zero,
            geometry: geometry,
            calibration: calibration
        )
        XCTAssertGreaterThan(stageRight.x, 0.05)

        // 3. Leaning up (v > 0.5) -> +Y in panel-camera and higher Y in stage space.
        let leaningUp = VisionEyeTriangulator.triangulateEyeInPanelCameraSpace(
            leftEyeOrientedNorm: SIMD2<Float>(0.4375, 0.65),
            rightEyeOrientedNorm: SIMD2<Float>(0.5625, 0.65),
            eyeSelection: .both,
            imageSize: imageSize,
            intrinsics: intrinsics,
            isMirroredOrientation: true
        )
        XCTAssertGreaterThan(leaningUp?.y ?? 0, 0.05)
        let (_, stageCenter) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: centered ?? .zero,
            geometry: geometry,
            calibration: calibration
        )
        let (_, stageUp) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: leaningUp ?? .zero,
            geometry: geometry,
            calibration: calibration
        )
        XCTAssertGreaterThan(stageUp.y, stageCenter.y + 0.04)

        // 4. Leaning closer (wider IPD in px) -> strictly smaller +Z.
        let closer = VisionEyeTriangulator.triangulateEyeInPanelCameraSpace(
            leftEyeOrientedNorm: SIMD2<Float>(0.375, 0.5),
            rightEyeOrientedNorm: SIMD2<Float>(0.625, 0.5),
            eyeSelection: .both,
            imageSize: imageSize,
            intrinsics: intrinsics,
            isMirroredOrientation: true
        )
        XCTAssertNotNil(closer)
        XCTAssertEqual(closer?.z ?? 0, 0.21, accuracy: 1e-4)
        XCTAssertLessThan(closer?.z ?? 1, centered?.z ?? 0)

        // 5. Left / Right / Both eye selection separation equals assumed IPD (63 mm).
        let leftOnly = VisionEyeTriangulator.triangulateEyeInPanelCameraSpace(
            leftEyeOrientedNorm: SIMD2<Float>(0.4375, 0.5),
            rightEyeOrientedNorm: SIMD2<Float>(0.5625, 0.5),
            eyeSelection: .left,
            imageSize: imageSize,
            intrinsics: intrinsics,
            isMirroredOrientation: true
        )
        let rightOnly = VisionEyeTriangulator.triangulateEyeInPanelCameraSpace(
            leftEyeOrientedNorm: SIMD2<Float>(0.4375, 0.5),
            rightEyeOrientedNorm: SIMD2<Float>(0.5625, 0.5),
            eyeSelection: .right,
            imageSize: imageSize,
            intrinsics: intrinsics,
            isMirroredOrientation: true
        )
        XCTAssertNotNil(leftOnly)
        XCTAssertNotNil(rightOnly)
        XCTAssertEqual((rightOnly?.x ?? 0) - (leftOnly?.x ?? 0), 0.063, accuracy: 1e-4)
        XCTAssertEqual(0.5 * ((leftOnly?.x ?? 0) + (rightOnly?.x ?? 0)), centered?.x ?? 99, accuracy: 1e-5)

        // 6. FOV fallback works cleanly when intrinsics == nil.
        let fovFallback = VisionEyeTriangulator.triangulateEyeInPanelCameraSpace(
            leftEyeOrientedNorm: SIMD2<Float>(0.44, 0.5),
            rightEyeOrientedNorm: SIMD2<Float>(0.56, 0.5),
            eyeSelection: .both,
            imageSize: imageSize,
            intrinsics: nil,
            fallbackHorizontalFOVDegrees: 72.0,
            isMirroredOrientation: true
        )
        XCTAssertNotNil(fovFallback)
        XCTAssertGreaterThan(fovFallback?.z ?? 0, 0.16)
        XCTAssertLessThan(fovFallback?.z ?? 99, 1.15)

        // 7. Degenerate zero-IPD, zero imageSize, and NaN inputs return nil safely.
        XCTAssertNil(
            VisionEyeTriangulator.triangulateEyeInPanelCameraSpace(
                leftEyeOrientedNorm: SIMD2<Float>(0.5, 0.5),
                rightEyeOrientedNorm: SIMD2<Float>(0.5, 0.5),
                eyeSelection: .both,
                imageSize: imageSize,
                intrinsics: intrinsics,
                isMirroredOrientation: true
            )
        )
        XCTAssertNil(
            VisionEyeTriangulator.triangulateEyeInPanelCameraSpace(
                leftEyeOrientedNorm: SIMD2<Float>(0.4, 0.5),
                rightEyeOrientedNorm: SIMD2<Float>(0.6, 0.5),
                eyeSelection: .both,
                imageSize: .zero,
                intrinsics: intrinsics,
                isMirroredOrientation: true
            )
        )
        XCTAssertNil(
            VisionEyeTriangulator.triangulateEyeInPanelCameraSpace(
                leftEyeOrientedNorm: SIMD2<Float>(.nan, 0.5),
                rightEyeOrientedNorm: SIMD2<Float>(0.6, 0.5),
                eyeSelection: .both,
                imageSize: imageSize,
                intrinsics: intrinsics,
                isMirroredOrientation: true
            )
        )
    }

    @MainActor
    func testTimestampClockDomainNormalizationAnd30FPSStalenessThreshold() {
        // 1. Small clock delta (15 ms) preserves raw sensor timestamp.
        let mediaNow: CFTimeInterval = 500.0
        let (normFresh, deltaFreshMs) = ARKitFaceEyeProvider.normalizeTimestampToMediaClock(
            rawTimestamp: 499.985,
            mediaNow: mediaNow
        )
        XCTAssertEqual(normFresh, 499.985, accuracy: 1e-6)
        XCTAssertEqual(deltaFreshMs, 15.0, accuracy: 0.1)

        // 2. Large clock-domain offset (e.g. 3600 s post-sleep skew) normalizes to mediaNow.
        let (normSkewed, deltaSkewedMs) = ARKitFaceEyeProvider.normalizeTimestampToMediaClock(
            rawTimestamp: 4100.0,
            mediaNow: mediaNow
        )
        XCTAssertEqual(normSkewed, mediaNow, accuracy: 1e-6)
        XCTAssertEqual(deltaSkewedMs, -3_600_000.0, accuracy: 1.0)

        // 3. PosePredictor accepts 0.33 s age (30 fps UDC + Vision) while rejecting > 0.40 s frozen feeds.
        let predictor = PosePredictor()
        let geometry = FoldedStageGeometry()
        var calibration = Self.rawPhysicalCalibration
        calibration.predictionEnabled = false

        let eyePos = SIMD3<Float>(0.08, 0.26, 0.44)
        var diag = LiveTrackingDiagnostics()
        diag.trackingBackend = "Inner Cam + Vision"
        diag.captureDeviceLabel = "InnerUltraWide 1280x720@30"
        diag.cameraAuthStatus = "Authorized"
        diag.isSessionRunning = true
        diag.rawFrameCount = 42
        diag.rawFaceCount = 1
        diag.visionOrientationLabel = "leftMirrored"
        diag.rawClockDeltaMs = deltaSkewedMs

        let normalizedSample = EyeSample(
            cameraSpacePosition: SIMD3<Float>(0.08, 0.04, 0.42),
            stageSpacePosition: eyePos,
            timestamp: normSkewed,
            isTracked: true,
            cameraFPS: 30.0,
            trackingQuality: "Vision Locked",
            providerName: "Inner Cam + Vision",
            captureDeviceLabel: diag.captureDeviceLabel,
            rawFrameCount: 42,
            rawFaceCount: 1,
            rawClockDeltaMs: deltaSkewedMs,
            visionOrientationLabel: "leftMirrored"
        )

        // At +0.33 s (inside 0.40 s threshold): still accepted as tracked!
        let at330ms = predictor.evaluateEyePosition(
            sample: normalizedSample,
            manualFallback: PosePredictor.neutralEyeMeters,
            targetPresentationTimestamp: normSkewed + 0.33,
            geometry: geometry,
            calibration: calibration,
            isLiveMode: true,
            diagnostics: diag
        )
        let expectedEyePos = PosePredictor.applyErgonomicViewpointCushion(
            eyePos,
            restingEye: eyePos
        )
        XCTAssertTrue(predictor.telemetry.isFaceTracked)
        XCTAssertEqual(simd_distance(at330ms, expectedEyePos), 0.0, accuracy: 1e-4)
        XCTAssertEqual(predictor.telemetry.trackingBackend, "Inner Cam + Vision")
        XCTAssertEqual(predictor.telemetry.captureDeviceLabel, "InnerUltraWide 1280x720@30")
        XCTAssertEqual(predictor.telemetry.visionOrientationLabel, "leftMirrored")
        XCTAssertEqual(predictor.telemetry.rawFrameCount, 42)
        XCTAssertEqual(predictor.telemetry.rawFaceCount, 1)

        // At +0.45 s (past 0.40 s threshold): rejected as stale!
        _ = predictor.evaluateEyePosition(
            sample: normalizedSample,
            manualFallback: PosePredictor.neutralEyeMeters,
            targetPresentationTimestamp: normSkewed + 0.45,
            geometry: geometry,
            calibration: calibration,
            isLiveMode: true,
            diagnostics: diag
        )
        XCTAssertFalse(predictor.telemetry.isFaceTracked)
        XCTAssertEqual(predictor.telemetry.cameraFPS, 0.0, accuracy: 1e-6)
    }

    func testGravityAlignedCameraToPanelBasisAcrossAllFourSensorRotationsAndFoldedTabletopSample() {
        // Construct invCameraTransform from a camera rotation in world space (where column 1 of invCam is world +Y in cam space).
        func makeInvCam(worldUpInCam: SIMD3<Float>) -> simd_float4x4 {
            var m = matrix_identity_float4x4
            m.columns.1 = SIMD4<Float>(worldUpInCam, 0.0)
            return m
        }

        // 1. Test all 4 sensor mountings: 0° (up=+Y), 90° Portrait (up=+X), 180° Duo Inner UDC (up=-Y), 270° (up=-X).
        let sensorCases: [(label: String, upInCam: SIMD3<Float>, expectedRightInCam: SIMD3<Float>)] = [
            ("0° LandscapeRight", SIMD3<Float>(0, 1, 0), SIMD3<Float>(-1, 0, 0)),
            ("90° Portrait", SIMD3<Float>(1, 0, 0), SIMD3<Float>(0, 1, 0)),
            ("180° Duo Inner UDC", SIMD3<Float>(0, -1, 0), SIMD3<Float>(1, 0, 0)),
            ("270° UpsideDown", SIMD3<Float>(-1, 0, 0), SIMD3<Float>(0, -1, 0)),
        ]

        let fwdInCam = SIMD3<Float>(0.0, 0.0, -1.0)
        for c in sensorCases {
            // Simulate a camera tilted back at 118.6° (world +Y has both sensor-plane and -Z components).
            let theta: Float = 118.6 * (.pi / 180.0)
            let tiltedUpInCam = c.upInCam * sin(theta) + (-fwdInCam) * cos(theta)
            let invCam = makeInvCam(worldUpInCam: tiltedUpInCam)

            // Construct a physical viewer eye at panelCam = (+0.08 right, +0.05 up, +0.45 forward) in raw camera coords:
            let baseRaw = c.expectedRightInCam * 0.08 + c.upInCam * 0.05 + fwdInCam * 0.45
            let resBase = ARKitFaceEyeProvider.transformRawARKitCameraEyeToPanel(
                rawCamEye: baseRaw,
                invCameraTransform: invCam
            )
            XCTAssertEqual(simd_distance(resBase.resolvedUpInCam, c.upInCam), 0.0, accuracy: 1e-5, c.label)
            XCTAssertEqual(simd_distance(resBase.rightInCam, c.expectedRightInCam), 0.0, accuracy: 1e-5, c.label)
            XCTAssertEqual(resBase.panelCam.x, 0.08, accuracy: 1e-5, c.label)
            XCTAssertEqual(resBase.panelCam.y, 0.05, accuracy: 1e-5, c.label)
            XCTAssertEqual(resBase.panelCam.z, 0.45, accuracy: 1e-5, c.label)

            // Leaning right increases +X.
            let leanRight = ARKitFaceEyeProvider.transformRawARKitCameraEyeToPanel(
                rawCamEye: baseRaw + c.expectedRightInCam * 0.06,
                invCameraTransform: invCam
            ).panelCam
            XCTAssertEqual(leanRight.x - resBase.panelCam.x, 0.06, accuracy: 1e-5, c.label)

            // Leaning up increases +Y.
            let leanUp = ARKitFaceEyeProvider.transformRawARKitCameraEyeToPanel(
                rawCamEye: baseRaw + c.upInCam * 0.04,
                invCameraTransform: invCam
            ).panelCam
            XCTAssertEqual(leanUp.y - resBase.panelCam.y, 0.04, accuracy: 1e-5, c.label)

            // Leaning closer decreases +Z.
            let leanCloser = ARKitFaceEyeProvider.transformRawARKitCameraEyeToPanel(
                rawCamEye: baseRaw - fwdInCam * 0.10,
                invCameraTransform: invCam
            ).panelCam
            XCTAssertEqual(leanCloser.z - resBase.panelCam.z, -0.10, accuracy: 1e-5, c.label)
        }

        // 2. Folded tabletop inner-camera sample verification:
        //    hinge = 118.6°, bounds = 669x951, camOcc = (22.4, 230.4, 39.5x62.0),
        //    rawCamEye = (+41.2, +104.5, -509.8) mm on 180° Duo inner UDC -> stageEye ≈ (-7.3, +183.6, +480.7) mm!
        var duoGeom = FoldedStageGeometry()
        duoGeom.hingeAngleDegrees = 118.6
        duoGeom.update(
            regions: ReservedRegionsSnapshot(
                viewBounds: CGRect(x: 0, y: 0, width: 669.0, height: 951.0),
                divisionInsetRect: CGRect(x: 0, y: 475.5, width: 669.0, height: 0.0),
                cameraOcclusionInsetRect: CGRect(x: 22.4, y: 230.4, width: 39.5, height: 62.0),
                allOcclusionInsetRects: [CGRect(x: 22.4, y: 230.4, width: 39.5, height: 62.0)]
            ),
            gravity: nil
        )
        let thetaDuo: Float = 118.6 * (.pi / 180.0)
        let invCamDuo = makeInvCam(
            worldUpInCam: SIMD3<Float>(0.0, -sin(thetaDuo), -cos(thetaDuo))
        )
        let rawInnerCamSample = SIMD3<Float>(0.0412, 0.1045, -0.5098)
        let duoPanel = ARKitFaceEyeProvider.transformRawARKitCameraEyeToPanel(
            rawCamEye: rawInnerCamSample,
            invCameraTransform: invCamDuo
        ).panelCam
        XCTAssertEqual(duoPanel.x, 0.0412, accuracy: 1e-4)
        XCTAssertEqual(duoPanel.y, -0.1045, accuracy: 1e-4)
        XCTAssertEqual(duoPanel.z, 0.5098, accuracy: 1e-4)

        let (_, stageSample) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: duoPanel,
            geometry: duoGeom,
            calibration: Self.rawPhysicalCalibration
        )
        XCTAssertEqual(stageSample.x * 1000.0, -7.3, accuracy: 2.0)
        XCTAssertEqual(stageSample.y * 1000.0, 183.6, accuracy: 3.0)
        XCTAssertEqual(stageSample.z * 1000.0, 480.7, accuracy: 3.0)

        // 3. Near-flat guard (world +Y aligned with camera Z axis -> projection < 0.15) uses fallback cleanly.
        let flatInvCam = makeInvCam(worldUpInCam: SIMD3<Float>(0.0, 0.0, -1.0))
        let flatRes = ARKitFaceEyeProvider.transformRawARKitCameraEyeToPanel(
            rawCamEye: rawInnerCamSample,
            invCameraTransform: flatInvCam,
            fallbackUpInCam: SIMD3<Float>(0.0, -1.0, 0.0)
        )
        XCTAssertEqual(flatRes.resolvedUpInCam.y, -1.0, accuracy: 1e-5)
        XCTAssertEqual(flatRes.panelCam.x, 0.0412, accuracy: 1e-4)
    }

    func testInnerCameraAnatomicalRightFlipAndCenterAlignment() {
        // Folded tabletop inner-camera sample telemetry:
        // hinge = 118.6°, bounds = 669x951, camOcc = (22.4, 230.4, 39.5x62.0) => cam_stage_x = -48.5 mm,
        // upPanelInCam = (0, +1, 0), rawCamEye = (+47.1, +120.3, -463.8) mm,
        // anatomical faceLeftToRightInCam = (+0.063, 0, 0) (viewer's right = +X_cam).
        var duoGeom = FoldedStageGeometry()
        duoGeom.hingeAngleDegrees = 118.6
        duoGeom.update(
            regions: ReservedRegionsSnapshot(
                viewBounds: CGRect(x: 0, y: 0, width: 669.0, height: 951.0),
                divisionInsetRect: CGRect(x: 0, y: 475.5, width: 669.0, height: 0.0),
                cameraOcclusionInsetRect: CGRect(x: 22.4, y: 230.4, width: 39.5, height: 62.0),
                allOcclusionInsetRects: [CGRect(x: 22.4, y: 230.4, width: 39.5, height: 62.0)]
            ),
            gravity: nil
        )

        let theta: Float = 118.6 * (.pi / 180.0)
        var invCam = matrix_identity_float4x4
        invCam.columns.1 = SIMD4<Float>(0.0, sin(theta), -cos(theta), 0.0)

        let rawCenteredSample = SIMD3<Float>(0.0471, 0.1203, -0.4638)
        let faceLeftToRight = SIMD3<Float>(0.063, 0.0, 0.0)

        let resolved = ARKitFaceEyeProvider.transformRawARKitCameraEyeToPanel(
            rawCamEye: rawCenteredSample,
            invCameraTransform: invCam,
            faceLeftToRightInCam: faceLeftToRight
        )

        // Anatomical check flips cross(up, fwd) = (-1, 0, 0) -> (+1, 0, 0)!
        XCTAssertEqual(resolved.rightInCam.x, 1.0, accuracy: 1e-5)
        XCTAssertEqual(resolved.panelCam.x, 0.0471, accuracy: 1e-4)
        XCTAssertEqual(resolved.panelCam.y, 0.1203, accuracy: 1e-4)
        XCTAssertEqual(resolved.panelCam.z, 0.4638, accuracy: 1e-4)

        let (_, stageCentered) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: resolved.panelCam,
            geometry: duoGeom,
            calibration: Self.rawPhysicalCalibration
        )
        // Centered horizontally within 3 mm of dead center (-1.4 mm)!
        XCTAssertEqual(stageCentered.x * 1000.0, -1.4, accuracy: 3.0)

        // Leaning 60 mm to viewer's right (+X_cam) increases stageEye.x by +60 mm.
        let leanRightPanel = ARKitFaceEyeProvider.transformRawARKitCameraEyeToPanel(
            rawCamEye: rawCenteredSample + SIMD3<Float>(0.060, 0.0, 0.0),
            invCameraTransform: invCam,
            faceLeftToRightInCam: faceLeftToRight
        ).panelCam
        let (_, stageLeanRight) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: leanRightPanel,
            geometry: duoGeom,
            calibration: Self.rawPhysicalCalibration
        )
        XCTAssertEqual((stageLeanRight.x - stageCentered.x) * 1000.0, 60.0, accuracy: 0.5)
    }

    @MainActor
    func testRGBNoiseDampingAt120HzAndRealLeanTracking() {
        let predictor = PosePredictor()
        let geometry = FoldedStageGeometry()
        var calibration = CalibrationSettings() // Uses smooth v2 defaults (predictionEnabled=false, 0.65/0.40 Hz)
        calibration.autoCenterSeated = false
        calibration.parallaxGain = 1.0
        XCTAssertFalse(calibration.predictionEnabled)
        XCTAssertEqual(calibration.minCutoffXY, 0.65, accuracy: 1e-5)
        XCTAssertEqual(calibration.minCutoffZ, 0.40, accuracy: 1e-5)

        let center = SIMD3<Float>(0.0, 0.24, 0.42)
        var currentSample: EyeSample?
        var steadyOutputs: [SIMD3<Float>] = []

        // 1. Feed 60 Hz camera samples with ±4 mm high-frequency RGB jitter, evaluated at 120 Hz for 2.0 s.
        for dispIdx in 0..<240 {
            let tDisp = 100.0 + Double(dispIdx) / 120.0
            if dispIdx % 2 == 0 {
                let camIdx = dispIdx / 2
                // High-frequency alternating ±4 mm noise across X, Y, Z.
                let signX: Float = (camIdx % 2 == 0) ? 1.0 : -1.0
                let signY: Float = ((camIdx / 2) % 2 == 0) ? 1.0 : -1.0
                let signZ: Float = ((camIdx + 1) % 3 == 0) ? 1.0 : -1.0
                let noisyPos = center + SIMD3<Float>(0.004 * signX, 0.004 * signY, 0.004 * signZ)
                currentSample = EyeSample(
                    cameraSpacePosition: nil,
                    stageSpacePosition: noisyPos,
                    timestamp: tDisp,
                    isTracked: true,
                    cameraFPS: 60.0,
                    trackingQuality: "Normal"
                )
            }

            let eye = predictor.evaluateEyePosition(
                sample: currentSample,
                manualFallback: center,
                targetPresentationTimestamp: tDisp + 0.008,
                geometry: geometry,
                calibration: calibration,
                isLiveMode: true
            )
            if dispIdx >= 120 {
                steadyOutputs.append(eye)
            }
        }

        // Compute RMS deviation from mean across the final 1.0 s (120 display frames): must be < 0.8 mm!
        var mean = SIMD3<Float>.zero
        for p in steadyOutputs { mean += p }
        mean /= Float(steadyOutputs.count)

        var sumSq: Float = 0.0
        for p in steadyOutputs {
            sumSq += simd_length_squared(p - mean)
        }
        let rmsMeters = sqrt(sumSq / Float(steadyOutputs.count))
        XCTAssertLessThan(
            rmsMeters,
            0.0008,
            "120 Hz smoothed output RMS jitter (\(rmsMeters * 1000) mm) must stay below 0.8 mm for ±4 mm 60 Hz RGB noise"
        )

        // 2. Real deliberate 100 mm lateral lean (+0.100 m over 0.4 s, then hold 0.8 s) tracks cleanly!
        var lastLeanEye = center
        for dispIdx in 0..<144 {
            let tDisp = 102.0 + Double(dispIdx) / 120.0
            let progress = min(Float(dispIdx) / 48.0, 1.0)
            let targetPos = center + SIMD3<Float>(0.100 * progress, 0.0, 0.0)
            if dispIdx % 2 == 0 {
                currentSample = EyeSample(
                    cameraSpacePosition: nil,
                    stageSpacePosition: targetPos,
                    timestamp: tDisp,
                    isTracked: true,
                    cameraFPS: 60.0,
                    trackingQuality: "Normal"
                )
            }
            lastLeanEye = predictor.evaluateEyePosition(
                sample: currentSample,
                manualFallback: center,
                targetPresentationTimestamp: tDisp + 0.008,
                geometry: geometry,
                calibration: calibration,
                isLiveMode: true
            )
        }
        let expectedLeanX = PosePredictor.applyErgonomicViewpointCushion(
            SIMD3<Float>(center.x + 0.100, center.y, center.z),
            restingEye: PosePredictor.neutralEyeMeters
        ).x
        XCTAssertEqual(
            lastLeanEye.x,
            expectedLeanX,
            accuracy: 0.005,
            "Deliberate 100 mm lean should converge within 5 mm of cushioned target"
        )
    }

    func testBayesianPhoropter1DConvergenceMistapRecoveryAndUndo() {
        // 1. 5-tap convergence to < 1.5° over [-15°, +35°] across distinct ground-truth targets.
        for trueTarget in [Float(-6.5), Float(12.0), Float(24.5)] {
            var phoropter = BayesianPhoropter1D(minValue: -15.0, maxValue: 35.0, jnd: 1.5, maxRounds: 5)
            for _ in 0..<5 {
                let d1 = abs(phoropter.lens1Value - trueTarget)
                let d2 = abs(phoropter.lens2Value - trueTarget)
                let choice: PhoropterChoice = abs(d1 - d2) < 0.25 ? .same : (d1 < d2 ? .prefer1 : .prefer2)
                phoropter.record(choice)
            }
            XCTAssertTrue(phoropter.isConverged)
            XCTAssertLessThan(
                abs(phoropter.posteriorMean - trueTarget),
                1.5,
                "5-tap Bayesian phoropter missed target \(trueTarget)° (got \(phoropter.posteriorMean)°)"
            )
        }

        // 2. Recovery after a deliberate Round-1 mis-tap (lapseRate = 0.06 preserves tail probability).
        let mistapTarget: Float = 20.0
        var recovery = BayesianPhoropter1D(minValue: -15.0, maxValue: 35.0, jnd: 1.5, maxRounds: 7)
        // Round 1: answer WRONG (pick whichever lens is farther from true target).
        let wrongChoice: PhoropterChoice = abs(recovery.lens1Value - mistapTarget) > abs(recovery.lens2Value - mistapTarget)
            ? .prefer1 : .prefer2
        recovery.record(wrongChoice)
        // Rounds 2..7: answer truthfully.
        for _ in 0..<6 {
            let d1 = abs(recovery.lens1Value - mistapTarget)
            let d2 = abs(recovery.lens2Value - mistapTarget)
            recovery.record(d1 < d2 ? .prefer1 : .prefer2)
        }
        XCTAssertLessThan(
            abs(recovery.posteriorMean - mistapTarget),
            2.5,
            "Bayesian phoropter must recover after a Round-1 mis-tap (got \(recovery.posteriorMean)°)"
        )

        // 3. Exact O(1) undo() restores posteriorMean, roundCount, and lens pair identically.
        var undoTest = BayesianPhoropter1D(minValue: -15.0, maxValue: 35.0, jnd: 2.0, maxRounds: 5)
        XCTAssertFalse(undoTest.canUndo)
        undoTest.record(.prefer2)
        let savedMean = undoTest.posteriorMean
        let savedRound = undoTest.roundCount
        let savedL1 = undoTest.lens1Value
        let savedL2 = undoTest.lens2Value

        undoTest.record(.prefer1)
        XCTAssertEqual(undoTest.roundCount, 2)
        XCTAssertTrue(undoTest.undo())
        XCTAssertEqual(undoTest.roundCount, savedRound)
        XCTAssertEqual(undoTest.posteriorMean, savedMean, accuracy: 1e-6)
        XCTAssertEqual(undoTest.lens1Value, savedL1, accuracy: 1e-6)
        XCTAssertEqual(undoTest.lens2Value, savedL2, accuracy: 1e-6)
    }

    @MainActor
    func testPhoropterSessionFull7StageWalkthroughPreviewAndPrescription() {
        let session = PhoropterSession()
        var initial = CalibrationSettings()
        initial.backWallMode = .coplanar
        initial.cameraPitchOffsetDegrees = 0.0
        initial.cameraOffsetMeters.x = 0.070
        initial.seatedTrimXMeters = 0.025
        session.begin(from: initial, baselineRawCamMm: SIMD3<Float>(34.0, 145.0, -458.0))

        // begin() keeps originalSettings untouched for Hold-Before while lifting working pitch >= 24° and zeroing seatedTrimXMeters.
        XCTAssertEqual(session.originalSettings.cameraPitchOffsetDegrees, 0.0, accuracy: 1e-5)
        XCTAssertEqual(session.originalSettings.seatedTrimXMeters, 0.025, accuracy: 1e-5)
        XCTAssertEqual(session.workingSettings.cameraPitchOffsetDegrees, 24.0, accuracy: 1e-5)
        XCTAssertEqual(session.workingSettings.seatedTrimXMeters, 0.0, accuracy: 1e-5)
        XCTAssertEqual(session.stage, .flipX)
        XCTAssertEqual(session.stageIndexDisplay, "1 / 9")
        XCTAssertEqual(session.recommendedContentTag, "droid")
        XCTAssertFalse(session.canUndo)

        // Stage 1: flipX -> preview Lens 1 (false) vs Lens 2 (true) vs Original.
        session.selectLens(.lens1)
        XCTAssertFalse(session.previewSettings().flipHorizontalTracking)
        session.toggleLens()
        XCTAssertEqual(session.activeLens, .lens2)
        XCTAssertTrue(session.previewSettings().flipHorizontalTracking)
        session.selectLens(.original)
        XCTAssertEqual(session.previewSettings(), initial)
        session.choose(.prefer2) // choose flipped
        XCTAssertTrue(session.workingSettings.flipHorizontalTracking)
        XCTAssertEqual(session.stage, .centerLock)
        XCTAssertEqual(session.recommendedContentTag, "droid")
        XCTAssertTrue(session.canUndo)

        // Test undo across stage boundary!
        session.undo()
        XCTAssertEqual(session.stage, .flipX)
        XCTAssertFalse(session.workingSettings.flipHorizontalTracking)
        session.choose(.prefer1) // choose normal
        XCTAssertEqual(session.stage, .centerLock)

        // Stage 2: centerLock -> probes [0.0, 1.0] bracket (~22% vs ~78%).
        session.selectLens(.lens1)
        let cLockL1 = session.previewSettings().centerLockStrength
        session.selectLens(.lens2)
        let cLockL2 = session.previewSettings().centerLockStrength
        XCTAssertEqual(cLockL1, 0.22, accuracy: 0.05)
        XCTAssertEqual(cLockL2, 0.78, accuracy: 0.05)
        session.choose(.same)
        XCTAssertEqual(session.stage, .stageDepthZ)
        XCTAssertEqual(session.recommendedContentTag, "droid")

        // Stage 3: stageDepthZ -> probes [-65, +25] mm bracket.
        session.selectLens(.lens1)
        let depthL1 = session.previewSettings().stageDepthOffsetMeters
        session.selectLens(.lens2)
        let depthL2 = session.previewSettings().stageDepthOffsetMeters
        XCTAssertLessThan(depthL1, -0.035)
        XCTAssertGreaterThan(depthL2, -0.005)
        session.choose(.same)
        XCTAssertEqual(session.stage, .seatedMode)

        // Stage 2: seatedMode -> test Physical Room branch first (`[-140, +160] mm` cameraOffsetMeters.x bracket),
        // then undo across seatedMode and pick Auto-Center (`[-80, +80] mm` seatedTrimXMeters, leaving cameraOffsetMeters.x intact)!
        session.selectLens(.lens1)
        XCTAssertFalse(session.previewSettings().autoCenterSeated)
        session.selectLens(.lens2)
        XCTAssertTrue(session.previewSettings().autoCenterSeated)
        XCTAssertEqual(session.previewSettings().seatedTrimXMeters, 0.0, accuracy: 1e-6)
        XCTAssertEqual(session.previewSettings().cameraOffsetMeters.x, 0.070, accuracy: 1e-6)

        session.choose(.prefer1) // Physical Room
        XCTAssertFalse(session.workingSettings.autoCenterSeated)
        XCTAssertEqual(session.stage, .cameraPitch)
        // Advance quickly to cameraOffsetX to inspect Physical Room bracket (q22 ~ -74 mm, q78 ~ +94 mm).
        session.choose(.same)
        XCTAssertEqual(session.stage, .cameraOffsetX)
        session.selectLens(.lens1)
        let physX1 = session.previewSettings().cameraOffsetMeters.x
        session.selectLens(.lens2)
        let physX2 = session.previewSettings().cameraOffsetMeters.x
        XCTAssertLessThan(physX1, -0.060, "Physical Room offsetX Lens 1 should probe < -60 mm")
        XCTAssertGreaterThan(physX2, 0.080, "Physical Room offsetX Lens 2 should probe > +80 mm")

        // Undo back across cameraPitch AND seatedMode, then choose Auto-Center (prefer2).
        session.undo()
        XCTAssertEqual(session.stage, .cameraPitch)
        session.undo()
        XCTAssertEqual(session.stage, .seatedMode)
        XCTAssertEqual(session.workingSettings.cameraOffsetMeters.x, 0.070, accuracy: 1e-5)

        session.choose(.prefer2) // Auto-Center
        XCTAssertTrue(session.workingSettings.autoCenterSeated)
        XCTAssertEqual(session.workingSettings.seatedTrimXMeters, 0.0, accuracy: 1e-6)
        XCTAssertEqual(session.workingSettings.cameraOffsetMeters.x, 0.070, accuracy: 1e-6, "Auto-Center must not clobber Physical Room cameraOffsetMeters.x")
        XCTAssertEqual(session.stage, .cameraPitch)
        XCTAssertEqual(session.recommendedContentTag, "droid")

        // Stage 3: cameraPitch -> widened [6°, 48°] bracket starts tall (~+15.2° vs ~+38.8°).
        session.selectLens(.lens1)
        let pitchL1 = session.previewSettings().cameraPitchOffsetDegrees
        session.selectLens(.lens2)
        let pitchL2 = session.previewSettings().cameraPitchOffsetDegrees
        XCTAssertEqual(pitchL1, 15.24, accuracy: 0.6)
        XCTAssertEqual(pitchL2, 38.76, accuracy: 0.6)
        session.choose(.same)
        XCTAssertEqual(session.stage, .cameraOffsetX)
        XCTAssertEqual(session.recommendedContentTag, "droid")

        // Stage 4: cameraOffsetX in Auto-Center mode probes seatedTrimXMeters ([-80, +80] mm) without altering cameraOffsetMeters.x!
        session.selectLens(.lens1)
        let autoX1 = session.previewSettings().seatedTrimXMeters
        XCTAssertEqual(session.previewSettings().cameraOffsetMeters.x, 0.070, accuracy: 1e-6)
        session.selectLens(.lens2)
        let autoX2 = session.previewSettings().seatedTrimXMeters
        XCTAssertEqual(autoX1, -0.0448, accuracy: 0.005)
        XCTAssertEqual(autoX2, 0.0448, accuracy: 0.005)
        session.choose(.same)
        XCTAssertEqual(session.workingSettings.cameraOffsetMeters.x, 0.070, accuracy: 1e-6)
        XCTAssertEqual(session.stage, .parallaxGain)
        XCTAssertEqual(session.recommendedContentTag, "droid")

        // Stage 5: parallaxGain -> widened [0.70, 1.85] bracket.
        session.selectLens(.lens1)
        let pGainL1 = session.previewSettings().parallaxGain
        session.selectLens(.lens2)
        let pGainL2 = session.previewSettings().parallaxGain
        XCTAssertGreaterThan(pGainL1, 0.90)
        XCTAssertGreaterThan(pGainL2, 1.55)
        session.choose(.same)
        XCTAssertEqual(session.stage, .hingeOffset)
        XCTAssertEqual(session.recommendedContentTag, "calibration")

        // Stage 6: hingeOffset -> widened [-12°, +18°] bracket.
        session.selectLens(.lens1)
        let hingeL1 = session.previewSettings().hingeAngleOffsetDegrees
        session.selectLens(.lens2)
        let hingeL2 = session.previewSettings().hingeAngleOffsetDegrees
        XCTAssertLessThan(hingeL1, -4.0)
        XCTAssertGreaterThan(hingeL2, 10.0)
        session.choose(.same)
        XCTAssertEqual(session.stage, .backdropMode)
        XCTAssertEqual(session.recommendedContentTag, "stocks")

        // Stage 7: backdropMode -> choose Deep Room (prefer1).
        session.choose(.prefer1)
        XCTAssertEqual(session.workingSettings.backWallMode, .deepRoom)
        XCTAssertTrue(session.isComplete)
        XCTAssertEqual(session.stageIndexDisplay, "Done")
        XCTAssertEqual(session.recommendedContentTag, "stocks")

        // Hold for Before returns originalSettings; normal returns workingSettings.
        session.selectLens(.original)
        XCTAssertEqual(session.previewSettings().backWallMode, .coplanar)
        XCTAssertEqual(session.previewSettings().cameraPitchOffsetDegrees, 0.0, accuracy: 1e-5)
        session.selectLens(.lens1)
        XCTAssertEqual(session.previewSettings().backWallMode, .deepRoom)

        let line = session.prescriptionLine(winningStageMm: SIMD3<Float>(-1.2, 168.0, 440.0), hingeDegrees: 119.0)
        XCTAssertTrue(line.contains("[HoloPrescription] v1"))
        XCTAssertTrue(line.contains("seatedX=0.0"))
        XCTAssertTrue(line.contains("autoCenter=true"))
        XCTAssertTrue(line.contains("wall=deepRoom"))
        XCTAssertTrue(line.contains("cLock="))
        XCTAssertTrue(line.contains("depthZ="))
        XCTAssertTrue(line.contains("pGainY="))
        XCTAssertTrue(line.contains("rDepth="))
        XCTAssertTrue(line.contains("yaw="))
    }

    @MainActor
    func testSpring3ZeroOvershootAndEyeBlenderVsSnapImmediately() {
        // 1. Critically damped Spring3 settles smoothly with strictly ZERO overshoot.
        let start = SIMD3<Float>(0.0, 0.20, 0.40)
        let target = SIMD3<Float>(0.12, 0.28, 0.46)
        var spring = Spring3(position: start, omega: 20.0)
        var prevX = start.x
        for _ in 0..<72 { // 0.6 s at 120 Hz
            let pos = spring.step(toward: target, dt: 1.0 / 120.0)
            XCTAssertGreaterThanOrEqual(pos.x, prevX - 1e-6, "Spring3 must advance monotonically")
            XCTAssertLessThanOrEqual(pos.x, target.x + 1e-6, "Critically damped Spring3 must never overshoot")
            XCTAssertLessThanOrEqual(pos.y, target.y + 1e-6)
            XCTAssertLessThanOrEqual(pos.z, target.z + 1e-6)
            prevX = pos.x
        }
        XCTAssertLessThan(simd_distance(spring.position, target), 0.0005)

        // 2. EyeBlender glides smoothly over 0.45 s, while PosePredictor snapImmediately=true snaps in 0 ms!
        var blender = EyeBlender()
        blender.start(from: start, at: 10.0)
        let atMid = blender.apply(to: target, at: 10.225)
        XCTAssertEqual(atMid.x, 0.06, accuracy: 1e-4)
        let atEnd = blender.apply(to: target, at: 10.50)
        XCTAssertEqual(simd_distance(atEnd, target), 0.0, accuracy: 1e-6)
        XCTAssertFalse(blender.isActive)

        let predictor = PosePredictor()
        let geometry = FoldedStageGeometry()
        var cal1 = Self.rawPhysicalCalibration
        cal1.flipHorizontalTracking = false
        var cal2 = cal1
        cal2.flipHorizontalTracking = true

        let rawPanel = SIMD3<Float>(0.08, 0.02, 0.42)
        let (_, stageNormal) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: rawPanel,
            geometry: geometry,
            calibration: cal1
        )
        let (_, stageFlipped) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: rawPanel,
            geometry: geometry,
            calibration: cal2
        )
        XCTAssertEqual(stageNormal.x, -stageFlipped.x, accuracy: 1e-5)

        let sample = EyeSample(
            cameraSpacePosition: rawPanel,
            stageSpacePosition: stageNormal,
            timestamp: 60.0,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal",
            rawPanelCameraPosition: rawPanel
        )
        let eyeLens1 = predictor.evaluateEyePosition(
            sample: sample,
            manualFallback: PosePredictor.neutralEyeMeters,
            targetPresentationTimestamp: 60.008,
            geometry: geometry,
            calibration: cal1,
            isLiveMode: true,
            snapImmediately: true
        )
        // Flip Lens 1 -> Lens 2 with snapImmediately: true on the SAME camera sample -> 0 ms instant optical snap!
        let eyeLens2 = predictor.evaluateEyePosition(
            sample: sample,
            manualFallback: PosePredictor.neutralEyeMeters,
            targetPresentationTimestamp: 60.016,
            geometry: geometry,
            calibration: cal2,
            isLiveMode: true,
            snapImmediately: true
        )
        let expectedLens1 = PosePredictor.applyErgonomicViewpointCushion(
            stageNormal,
            restingEye: stageNormal
        )
        let expectedLens2 = PosePredictor.applyErgonomicViewpointCushion(
            stageFlipped,
            restingEye: stageFlipped
        )
        XCTAssertEqual(eyeLens1.x, expectedLens1.x, accuracy: 1e-4)
        XCTAssertEqual(eyeLens2.x, expectedLens2.x, accuracy: 1e-4)
        XCTAssertGreaterThan(abs(eyeLens1.x - eyeLens2.x), 0.14)
    }

    @MainActor
    func testParallaxGainAutoCenterSeatedAndBackwardCompatibleDecode() throws {
        let geometry = FoldedStageGeometry()

        // 0. seatedRestingEye responds to BOTH cameraPitchOffsetDegrees (+pitch lowers Y / pushes +Z -> lifts hero)
        //    and seatedTrimXMeters (fine horizontal trim clamped to [-80, +80] mm), ignoring Physical Room cameraOffsetMeters.x!
        var calBaseline = CalibrationSettings()
        calBaseline.cameraPitchOffsetDegrees = 24.0
        calBaseline.cameraOffsetMeters.x = 0.071 // leftover Physical Room bezel offset MUST NOT leak into Seated Mode!
        calBaseline.seatedTrimXMeters = 0.0
        let baselineRest = PosePredictor.seatedRestingEye(calibration: calBaseline, geometry: geometry)
        XCTAssertEqual(simd_distance(baselineRest, PosePredictor.neutralEyeMeters), 0.0, accuracy: 1e-5)

        var calHigherPitch = calBaseline
        calHigherPitch.cameraPitchOffsetDegrees = 32.0
        calHigherPitch.seatedTrimXMeters = 0.035
        let pitchedRest = PosePredictor.seatedRestingEye(calibration: calHigherPitch, geometry: geometry)
        XCTAssertLessThan(pitchedRest.y, baselineRest.y - 0.04, "+pitch must move seated eye DOWN (-Y) to lift hero up the wall")
        XCTAssertGreaterThan(pitchedRest.z, baselineRest.z + 0.01, "+pitch must move seated eye FORWARD (+Z)")
        XCTAssertEqual(pitchedRest.x, 0.035, accuracy: 1e-5, "Seated horizontal trim must apply seatedTrimXMeters")

        var calExtremeTrim = calBaseline
        calExtremeTrim.seatedTrimXMeters = 0.250
        XCTAssertEqual(
            PosePredictor.seatedRestingEye(calibration: calExtremeTrim, geometry: geometry).x,
            0.080,
            accuracy: 1e-5,
            "Seated fine horizontal trim must clamp to +80 mm"
        )

        // 1. autoCenterSeated maps an off-center seated user straight to seatedRestingEye,
        //    amplifies tangential leans with widened parallaxGain (up to 2.00x), resets cleanly on
        //    flipHorizontalTracking toggle / mode re-entry (no stale leftward lean!), and recenterAutoCenter() re-zeros.
        let predictorAuto = PosePredictor()
        var calAuto = CalibrationSettings()
        calAuto.autoCenterSeated = true
        calAuto.cameraPitchOffsetDegrees = 24.0
        calAuto.parallaxGain = 1.0

        let offCenterPanel = SIMD3<Float>(-0.12, 0.08, 0.48)
        let (_, offCenterStage) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: offCenterPanel,
            geometry: geometry,
            calibration: calAuto
        )
        let s0 = EyeSample(
            cameraSpacePosition: offCenterPanel,
            stageSpacePosition: offCenterStage,
            timestamp: 70.0,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal",
            rawPanelCameraPosition: offCenterPanel
        )
        let centered = predictorAuto.evaluateEyePosition(
            sample: s0,
            manualFallback: PosePredictor.neutralEyeMeters,
            targetPresentationTimestamp: 70.008,
            geometry: geometry,
            calibration: calAuto,
            isLiveMode: true,
            snapImmediately: true
        )
        XCTAssertEqual(simd_distance(centered, PosePredictor.neutralEyeMeters), 0.0, accuracy: 1e-4)

        // Leaning +50 mm right with widened parallaxGain = 1.80 amplifies Δx to +90 mm without shifting resting Y.
        calAuto.parallaxGain = 1.80
        let leanPanel = offCenterPanel + SIMD3<Float>(0.050, 0.0, 0.0)
        let sLean = EyeSample(
            cameraSpacePosition: leanPanel,
            stageSpacePosition: offCenterStage,
            timestamp: 70.02,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal",
            rawPanelCameraPosition: leanPanel
        )
        let amplified = predictorAuto.evaluateEyePosition(
            sample: sLean,
            manualFallback: PosePredictor.neutralEyeMeters,
            targetPresentationTimestamp: 70.028,
            geometry: geometry,
            calibration: calAuto,
            isLiveMode: true,
            snapImmediately: true
        )
        let expectedAmplifiedX = PosePredictor.applyErgonomicViewpointCushion(
            PosePredictor.neutralEyeMeters + SIMD3<Float>(0.090, 0.0, 0.0),
            restingEye: PosePredictor.neutralEyeMeters
        ).x
        XCTAssertEqual(amplified.x, expectedAmplifiedX, accuracy: 1e-3)
        XCTAssertGreaterThan(amplified.x - PosePredictor.neutralEyeMeters.x, 0.080)
        XCTAssertEqual(amplified.y, PosePredictor.neutralEyeMeters.y, accuracy: 1e-3)

        // Toggling flipHorizontalTracking while autoCenterSeated == true must immediately reset the EMA mean
        // so there is ZERO stale leftward/rightward lean from the previous X sign!
        var calAutoFlipped = calAuto
        calAutoFlipped.flipHorizontalTracking = true
        let afterFlip = predictorAuto.evaluateEyePosition(
            sample: sLean,
            manualFallback: PosePredictor.neutralEyeMeters,
            targetPresentationTimestamp: 70.032,
            geometry: geometry,
            calibration: calAutoFlipped,
            isLiveMode: true,
            snapImmediately: true
        )
        XCTAssertEqual(simd_distance(afterFlip, PosePredictor.neutralEyeMeters), 0.0, accuracy: 1e-4)

        // Leaving autoCenterSeated (false) and re-entering (true) at a new head pose also resets the mean cleanly!
        var calPhysical = calAutoFlipped
        calPhysical.autoCenterSeated = false
        _ = predictorAuto.evaluateEyePosition(
            sample: sLean,
            manualFallback: PosePredictor.neutralEyeMeters,
            targetPresentationTimestamp: 70.040,
            geometry: geometry,
            calibration: calPhysical,
            isLiveMode: true,
            snapImmediately: true
        )
        let newSeatPanel = SIMD3<Float>(0.15, 0.04, 0.46)
        let sNewSeat = EyeSample(
            cameraSpacePosition: newSeatPanel,
            stageSpacePosition: offCenterStage,
            timestamp: 70.050,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal",
            rawPanelCameraPosition: newSeatPanel
        )
        let reentered = predictorAuto.evaluateEyePosition(
            sample: sNewSeat,
            manualFallback: PosePredictor.neutralEyeMeters,
            targetPresentationTimestamp: 70.056,
            geometry: geometry,
            calibration: calAutoFlipped,
            isLiveMode: true,
            snapImmediately: true
        )
        XCTAssertEqual(simd_distance(reentered, PosePredictor.neutralEyeMeters), 0.0, accuracy: 1e-4)

        // 1-tap recenterAutoCenter() re-zeros after leaning away back to seatedRestingEye!
        let sLeantAgain = EyeSample(
            cameraSpacePosition: newSeatPanel + SIMD3<Float>(0.06, 0.0, 0.0),
            stageSpacePosition: offCenterStage,
            timestamp: 70.064,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal",
            rawPanelCameraPosition: newSeatPanel + SIMD3<Float>(0.06, 0.0, 0.0)
        )
        _ = predictorAuto.evaluateEyePosition(
            sample: sLeantAgain,
            manualFallback: PosePredictor.neutralEyeMeters,
            targetPresentationTimestamp: 70.070,
            geometry: geometry,
            calibration: calAutoFlipped,
            isLiveMode: true,
            snapImmediately: true
        )
        predictorAuto.recenterAutoCenter()
        let recentered = predictorAuto.evaluateEyePosition(
            sample: sLeantAgain,
            manualFallback: PosePredictor.neutralEyeMeters,
            targetPresentationTimestamp: 70.078,
            geometry: geometry,
            calibration: calAutoFlipped,
            isLiveMode: true,
            snapImmediately: true
        )
        XCTAssertEqual(simd_distance(recentered, PosePredictor.neutralEyeMeters), 0.0, accuracy: 1e-4)

        // 2. Backward-compatible decoding of legacy CalibrationSettings JSON missing the 4 new fields.
        let legacyJSON = """
        {
            "panelScale": 1.03,
            "hingeAngleOffsetDegrees": 2.0,
            "backWallMode": "coplanar"
        }
        """
        let decoded = try JSONDecoder().decode(CalibrationSettings.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(decoded.panelScale, 1.03, accuracy: 1e-5)
        XCTAssertEqual(decoded.hingeAngleOffsetDegrees, 2.0, accuracy: 1e-5)
        XCTAssertEqual(decoded.backWallMode, .coplanar)
        XCTAssertEqual(decoded.cameraPitchOffsetDegrees, 22.9, accuracy: 1e-5)
        XCTAssertFalse(decoded.flipHorizontalTracking)
        XCTAssertEqual(decoded.parallaxGain, 0.80, accuracy: 1e-5)
        XCTAssertTrue(decoded.autoCenterSeated)
        XCTAssertEqual(decoded.seatedTrimXMeters, 0.0, accuracy: 1e-5)
        XCTAssertTrue(decoded.autoHideControls)
    }

    @MainActor
    func testCalibrationStoreLegacyV1MigrationPreservesSettingsAndUpgradesDefaultFilter() throws {
        // 1. Authentic base-version `.v1` JSON (exact base `main` keys without any `v2` keys,
        //    and exact base `v1` filter defaults 1.2 / 0.02 / 0.8 / 0.01 / predictionEnabled=true / 0.045 / 0.012)
        //    migrates cleanly into `.v2`, preserves all user calibration/key fields, upgrades default filter, and persists to `.v2`.
        let suiteA = "com.ghostlight.tests.migrationA.\(UUID().uuidString)"
        guard let defaultsA = UserDefaults(suiteName: suiteA) else {
            XCTFail("Failed to allocate isolated UserDefaults suite A")
            return
        }
        defer { defaultsA.removePersistentDomain(forName: suiteA) }

        let baseV1JSON = """
        {
            "panelScale": 1.04,
            "hingeAngleOffsetDegrees": 3.5,
            "creaseModel": "sharpHinge",
            "backWallMode": "coplanar",
            "cameraOffsetMeters": [0.048, -0.004, 0.002],
            "cameraPitchOffsetDegrees": 19.5,
            "cameraYawOffsetDegrees": -1.5,
            "radialDepthScale": 0.96,
            "eyeSelection": "both",
            "minCutoffXY": 1.2,
            "betaXYPerMm": 0.02,
            "minCutoffZ": 0.8,
            "betaZPerMm": 0.01,
            "predictionEnabled": true,
            "maxPredictionLeadSeconds": 0.045,
            "maxPredictionOffsetMeters": 0.012,
            "minFloorClearanceMeters": 0.09,
            "minWallClearanceMeters": 0.14,
            "manualEyeMeters": [0.0, 0.23, 0.42],
            "preferredMaxFPS": 120,
            "showCurvedBandOverlay": true,
            "showPencilTarget": false,
            "twelveDataAPIKey": "td_live_migrated_key_99"
        }
        """
        defaultsA.set(Data(baseV1JSON.utf8), forKey: CalibrationStore.legacyStorageKey)
        XCTAssertNil(defaultsA.data(forKey: CalibrationStore.defaultStorageKey))

        let migratedStore = CalibrationStore(userDefaults: defaultsA)
        XCTAssertEqual(migratedStore.settings.twelveDataAPIKey, "td_live_migrated_key_99")
        XCTAssertEqual(migratedStore.settings.panelScale, 1.04, accuracy: 1e-5)
        XCTAssertEqual(migratedStore.settings.hingeAngleOffsetDegrees, 3.5, accuracy: 1e-5)
        XCTAssertEqual(migratedStore.settings.cameraOffsetMeters.x, 0.048, accuracy: 1e-5)
        XCTAssertEqual(migratedStore.settings.cameraPitchOffsetDegrees, 19.5, accuracy: 1e-5)
        XCTAssertEqual(migratedStore.settings.cameraYawOffsetDegrees, -1.5, accuracy: 1e-5)
        XCTAssertEqual(migratedStore.settings.radialDepthScale, 0.96, accuracy: 1e-5)
        XCTAssertEqual(migratedStore.settings.backWallMode, .coplanar)
        // Untouched base v1 filter & prediction defaults upgrade cleanly to smooth v2 defaults.
        let v2Defaults = CalibrationSettings()
        XCTAssertEqual(migratedStore.settings.minCutoffXY, v2Defaults.minCutoffXY, accuracy: 1e-5)
        XCTAssertEqual(migratedStore.settings.betaXYPerMm, v2Defaults.betaXYPerMm, accuracy: 1e-5)
        XCTAssertEqual(migratedStore.settings.minCutoffZ, v2Defaults.minCutoffZ, accuracy: 1e-5)
        XCTAssertEqual(migratedStore.settings.betaZPerMm, v2Defaults.betaZPerMm, accuracy: 1e-5)
        XCTAssertFalse(migratedStore.settings.predictionEnabled)
        XCTAssertEqual(migratedStore.settings.maxPredictionLeadSeconds, v2Defaults.maxPredictionLeadSeconds, accuracy: 1e-5)
        XCTAssertEqual(migratedStore.settings.maxPredictionOffsetMeters, v2Defaults.maxPredictionOffsetMeters, accuracy: 1e-5)
        // New v2 keys receive the verified Duo tabletop defaults.
        XCTAssertFalse(migratedStore.settings.flipHorizontalTracking)
        XCTAssertEqual(migratedStore.settings.parallaxGain, 0.80, accuracy: 1e-5)
        XCTAssertTrue(migratedStore.settings.autoCenterSeated)
        XCTAssertEqual(migratedStore.settings.seatedTrimXMeters, 0.0, accuracy: 1e-5)
        XCTAssertTrue(migratedStore.settings.autoHideControls)
        // Immediately persisted under `.v2`.
        XCTAssertNotNil(defaultsA.data(forKey: CalibrationStore.defaultStorageKey))

        // 1b. Untouched base-v1 `cameraPitchOffsetDegrees == 0.0` upgrades to verified Duo `22.9°` pitch.
        let suiteA2 = "com.ghostlight.tests.migrationA2.\(UUID().uuidString)"
        guard let defaultsA2 = UserDefaults(suiteName: suiteA2) else {
            XCTFail("Failed to allocate isolated UserDefaults suite A2")
            return
        }
        defer { defaultsA2.removePersistentDomain(forName: suiteA2) }
        let untouchedPitchV1JSON = baseV1JSON.replacingOccurrences(of: "\"cameraPitchOffsetDegrees\": 19.5", with: "\"cameraPitchOffsetDegrees\": 0.0")
        defaultsA2.set(Data(untouchedPitchV1JSON.utf8), forKey: CalibrationStore.legacyStorageKey)
        let migratedUntouchedPitch = CalibrationStore(userDefaults: defaultsA2)
        XCTAssertEqual(migratedUntouchedPitch.settings.cameraPitchOffsetDegrees, 22.9, accuracy: 1e-5)
        XCTAssertEqual(migratedUntouchedPitch.settings.twelveDataAPIKey, "td_live_migrated_key_99")

        // 2. Custom user-tuned filter values in `.v1` are NOT overwritten during migration.
        let suiteB = "com.ghostlight.tests.migrationB.\(UUID().uuidString)"
        guard let defaultsB = UserDefaults(suiteName: suiteB) else {
            XCTFail("Failed to allocate isolated UserDefaults suite B")
            return
        }
        defer { defaultsB.removePersistentDomain(forName: suiteB) }

        var customV1 = CalibrationSettings()
        customV1.twelveDataAPIKey = "td_custom_filter_key"
        customV1.minCutoffXY = 1.15
        customV1.betaXYPerMm = 0.012
        customV1.predictionEnabled = true
        defaultsB.set(try JSONEncoder().encode(customV1), forKey: CalibrationStore.legacyStorageKey)

        let customMigrated = CalibrationStore(userDefaults: defaultsB)
        XCTAssertEqual(customMigrated.settings.twelveDataAPIKey, "td_custom_filter_key")
        XCTAssertEqual(customMigrated.settings.minCutoffXY, 1.15, accuracy: 1e-5)
        XCTAssertEqual(customMigrated.settings.betaXYPerMm, 0.012, accuracy: 1e-5)
        XCTAssertTrue(customMigrated.settings.predictionEnabled)

        // 3. Existing `.v2` data takes precedence over `.v1`.
        let suiteC = "com.ghostlight.tests.migrationC.\(UUID().uuidString)"
        guard let defaultsC = UserDefaults(suiteName: suiteC) else {
            XCTFail("Failed to allocate isolated UserDefaults suite C")
            return
        }
        defer { defaultsC.removePersistentDomain(forName: suiteC) }

        var oldV1 = CalibrationSettings()
        oldV1.twelveDataAPIKey = "old_v1_key"
        var existingV2 = CalibrationSettings()
        existingV2.twelveDataAPIKey = "newer_v2_key"
        existingV2.cameraPitchOffsetDegrees = 28.0
        defaultsC.set(try JSONEncoder().encode(oldV1), forKey: CalibrationStore.legacyStorageKey)
        defaultsC.set(try JSONEncoder().encode(existingV2), forKey: CalibrationStore.defaultStorageKey)

        let precedenceStore = CalibrationStore(userDefaults: defaultsC)
        XCTAssertEqual(precedenceStore.settings.twelveDataAPIKey, "newer_v2_key")
        XCTAssertEqual(precedenceStore.settings.cameraPitchOffsetDegrees, 28.0, accuracy: 1e-5)
    }

    @MainActor
    func testCaptureRecoveryPolicyAndStoppedStatePropagation() {
        var policy = CaptureRecoveryPolicy(maxConsecutiveRestartAttempts: 3, restartBackoffSeconds: 0.25)

        // 1. Ignored when capture should not be running or session is still running on a non-reset error.
        XCTAssertEqual(
            policy.evaluateRuntimeError(
                shouldBeRunning: false,
                isSessionRunning: false,
                isMediaServicesReset: true,
                errorDescription: "Media Services Reset"
            ),
            .ignore
        )
        XCTAssertEqual(
            policy.evaluateRuntimeError(
                shouldBeRunning: true,
                isSessionRunning: true,
                isMediaServicesReset: false,
                errorDescription: "Transient warning"
            ),
            .ignore
        )
        XCTAssertEqual(policy.consecutiveFailures, 0)

        // 2. Recoverable media-services reset schedules bounded restarts (1..3), then stops and reports.
        XCTAssertEqual(
            policy.evaluateRuntimeError(
                shouldBeRunning: true,
                isSessionRunning: false,
                isMediaServicesReset: true,
                errorDescription: "Media Services Reset"
            ),
            .restartAfterBackoff(delaySeconds: 0.25, attempt: 1)
        )
        XCTAssertEqual(
            policy.evaluatePostRestartState(
                shouldBeRunning: true,
                isSessionRunning: false,
                errorDescription: "Media Services Reset"
            ),
            .restartAfterBackoff(delaySeconds: 0.25, attempt: 2)
        )
        XCTAssertEqual(
            policy.evaluatePostRestartState(
                shouldBeRunning: true,
                isSessionRunning: false,
                errorDescription: "Media Services Reset"
            ),
            .restartAfterBackoff(delaySeconds: 0.25, attempt: 3)
        )
        if case .stopAndReport(let reason) = policy.evaluatePostRestartState(
            shouldBeRunning: true,
            isSessionRunning: false,
            errorDescription: "Media Services Reset"
        ) {
            XCTAssertTrue(reason.contains("3"))
            XCTAssertTrue(reason.contains("Media Services Reset"))
        } else {
            XCTFail("Expected stopAndReport once maxConsecutiveRestartAttempts is exhausted")
        }

        // 3. Healthy frame delivery resets consecutive failure count so future resets recover again.
        policy.recordHealthyFrame()
        XCTAssertEqual(policy.consecutiveFailures, 0)
        XCTAssertEqual(
            policy.evaluateRuntimeError(
                shouldBeRunning: true,
                isSessionRunning: false,
                isMediaServicesReset: true,
                errorDescription: "Later Media Reset"
            ),
            .restartAfterBackoff(delaySeconds: 0.25, attempt: 1)
        )

        // 4. ARKitFaceEyeProvider.handleCaptureSessionStopped propagates stopped state (`isActive == false`)
        //    so resumeActiveTrackingProviderIfNeeded() can cleanly restart capture.
        let provider = ARKitFaceEyeProvider()
        var reportedCameraActive: Bool?
        provider.onCameraActiveChanged = { active in
            reportedCameraActive = active
        }
        provider.handleCaptureSessionStopped(reason: "Media services reset exhausted")
        XCTAssertFalse(provider.isActive)
        XCTAssertNil(provider.latestSample)
        XCTAssertFalse(provider.liveDiagnostics.isSessionRunning)
        XCTAssertEqual(provider.liveDiagnostics.trackingQuality, "Camera Error")
        XCTAssertEqual(provider.liveDiagnostics.lastError, "Media services reset exhausted")
        XCTAssertEqual(reportedCameraActive, false)
    }

    @MainActor
    func testLockedSeatedAnchorHasZeroChasingDriftOver30Seconds() {
        let geometry = FoldedStageGeometry()
        let predictor = PosePredictor()
        let defaults = CalibrationSettings() // autoCenterSeated = true, pitch = 22.9°, parallaxGain = 0.80

        let centerPanel = SIMD3<Float>(-0.045, 0.055, 0.455)
        let (_, centerStage) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: centerPanel,
            geometry: geometry,
            calibration: defaults
        )

        // 1. Settle calmly for 0.50 s (30 frames at 60 Hz) so the seated anchor locks cleanly.
        for i in 0..<30 {
            let t = 10.0 + Double(i) / 60.0
            let sample = EyeSample(
                cameraSpacePosition: centerPanel,
                stageSpacePosition: centerStage,
                timestamp: t,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal",
                rawPanelCameraPosition: centerPanel
            )
            _ = predictor.evaluateEyePosition(
                sample: sample,
                manualFallback: defaults.manualEyeMeters,
                targetPresentationTimestamp: t + 0.008,
                geometry: geometry,
                calibration: defaults,
                isLiveMode: true
            )
        }
        XCTAssertTrue(predictor.isAutoCenterLocked, "Seated anchor must freeze after the initial calm settle window")

        // 2. Lean +100 mm sideways and hold for 30 full simulated seconds (1800 frames at 60 Hz)!
        //    With the old 8 s chasing EMA, outputEye.x would have decayed back to ~0; with the locked anchor,
        //    outputEye.x must remain rock-solid constant throughout all 30 seconds!
        let leanPanel = centerPanel + SIMD3<Float>(0.100, 0.0, 0.0)
        let (_, leanStage) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: leanPanel,
            geometry: geometry,
            calibration: defaults
        )
        let resting = PosePredictor.seatedRestingEye(calibration: defaults, geometry: geometry)
        let expectedX = PosePredictor.applyErgonomicViewpointCushion(
            resting + SIMD3<Float>(0.100 * defaults.parallaxGain, 0.0, 0.0),
            restingEye: resting
        ).x

        var eyeAt2s: SIMD3<Float> = .zero
        var eyeAt15s: SIMD3<Float> = .zero
        var eyeAt30s: SIMD3<Float> = .zero

        for i in 0..<1800 {
            let t = 10.50 + Double(i) / 60.0
            let sample = EyeSample(
                cameraSpacePosition: leanPanel,
                stageSpacePosition: leanStage,
                timestamp: t,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal",
                rawPanelCameraPosition: leanPanel
            )
            let eye = predictor.evaluateEyePosition(
                sample: sample,
                manualFallback: defaults.manualEyeMeters,
                targetPresentationTimestamp: t + 0.008,
                geometry: geometry,
                calibration: defaults,
                isLiveMode: true
            )
            if i == 119 { eyeAt2s = eye }
            if i == 899 { eyeAt15s = eye }
            if i == 1799 { eyeAt30s = eye }
        }

        XCTAssertEqual(eyeAt2s.x, expectedX, accuracy: 0.003)
        XCTAssertEqual(eyeAt15s.x, expectedX, accuracy: 0.001, "15 s sustained lean must have ZERO chasing drift")
        XCTAssertEqual(eyeAt30s.x, expectedX, accuracy: 0.001, "30 s sustained lean must have ZERO chasing drift")
        XCTAssertEqual(abs(eyeAt30s.x - eyeAt15s.x), 0.0, accuracy: 1e-4)
    }

    @MainActor
    func testLookAwayAndCalmReacquisitionNeverPoisonsSeatedAnchorOrShootsCorner() {
        let geometry = FoldedStageGeometry()
        let predictor = PosePredictor()
        let defaults = CalibrationSettings()
        let resting = PosePredictor.seatedRestingEye(calibration: defaults, geometry: geometry)

        let centerPanel = SIMD3<Float>(-0.040, 0.050, 0.450)
        let (_, centerStage) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: centerPanel,
            geometry: geometry,
            calibration: defaults
        )

        // 1. Lock centered seated anchor over 20 calm frames.
        for i in 0..<20 {
            let t = 30.0 + Double(i) / 60.0
            let sample = EyeSample(
                cameraSpacePosition: centerPanel,
                stageSpacePosition: centerStage,
                timestamp: t,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal",
                rawPanelCameraPosition: centerPanel
            )
            _ = predictor.evaluateEyePosition(
                sample: sample,
                manualFallback: defaults.manualEyeMeters,
                targetPresentationTimestamp: t + 0.008,
                geometry: geometry,
                calibration: defaults,
                isLiveMode: true
            )
        }
        XCTAssertTrue(predictor.isAutoCenterLocked)

        // 2. User looks away up-right at their MacBook -> turned-away frames rejected (isTracked: false)
        //    and eye eases smoothly back to `resting` within 1.5 s.
        for i in 0..<90 {
            let t = 30.40 + Double(i) / 60.0
            let lost = EyeSample(
                cameraSpacePosition: nil,
                stageSpacePosition: resting,
                timestamp: t,
                isTracked: false,
                cameraFPS: 60.0,
                trackingQuality: "Normal"
            )
            _ = predictor.evaluateEyePosition(
                sample: lost,
                manualFallback: defaults.manualEyeMeters,
                targetPresentationTimestamp: t + 0.008,
                geometry: geometry,
                calibration: defaults,
                isLiveMode: true
            )
        }

        // 3. Returning glance triggers a single wild monocular spike (+280 mm up-right) before settling centered.
        //    The 3-frame calm reacquisition gate MUST reject the single-frame spike and NEVER poison the anchor!
        let spikePanel = centerPanel + SIMD3<Float>(0.280, 0.220, -0.100)
        let (_, spikeStage) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: spikePanel,
            geometry: geometry,
            calibration: defaults
        )
        let spikeSample = EyeSample(
            cameraSpacePosition: spikePanel,
            stageSpacePosition: spikeStage,
            timestamp: 32.00,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal",
            rawPanelCameraPosition: spikePanel
        )
        let afterSpike = predictor.evaluateEyePosition(
            sample: spikeSample,
            manualFallback: defaults.manualEyeMeters,
            targetPresentationTimestamp: 32.008,
            geometry: geometry,
            calibration: defaults,
            isLiveMode: true
        )
        XCTAssertFalse(predictor.telemetry.isFaceTracked, "Single-frame return spike must not pass 3-frame calm gate")
        XCTAssertLessThan(simd_distance(afterSpike, resting), 0.005, "Return spike must not shoot eye into corner")

        // 4. Next 3+ calm frames back at `centerPanel` confirm cleanly and return straight to `resting`!
        var settledReturn = afterSpike
        for i in 1...35 {
            let t = 32.00 + Double(i) / 60.0
            let sample = EyeSample(
                cameraSpacePosition: centerPanel,
                stageSpacePosition: centerStage,
                timestamp: t,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal",
                rawPanelCameraPosition: centerPanel
            )
            settledReturn = predictor.evaluateEyePosition(
                sample: sample,
                manualFallback: defaults.manualEyeMeters,
                targetPresentationTimestamp: t + 0.008,
                geometry: geometry,
                calibration: defaults,
                isLiveMode: true
            )
            // Must never drop down onto the 90 mm floor clamp or shoot off sideways!
            XCTAssertGreaterThanOrEqual(settledReturn.y, PosePredictor.cushionMinYMeters)
            XCTAssertLessThan(abs(settledReturn.x - resting.x), 0.010)
        }
        XCTAssertTrue(predictor.telemetry.isFaceTracked)
        XCTAssertEqual(simd_distance(settledReturn, resting), 0.0, accuracy: 0.002)
    }

    func testIsValidFrontFacingFacePoseRejectsTurnedAwayAndDepthSpikes() {
        let midFront = SIMD3<Float>(0.0, 0.0, -0.45)

        // Normal front-facing poses (0°..40° yaw) must be accepted.
        for yawDeg in [Float(0.0), 20.0, 40.0, -40.0] {
            let rad = yawDeg * (.pi / 180.0)
            let fwd = SIMD3<Float>(sin(rad), 0.0, cos(rad))
            XCTAssertTrue(
                ARKitFaceEyeProvider.isValidFrontFacingFacePose(
                    faceForwardInCam: fwd,
                    rawMidInCam: midFront,
                    panelCamDepthMeters: 0.45
                ),
                "Front-facing \(yawDeg)° yaw must be accepted"
            )
        }

        // Turned-away poses (65° yaw, facingDot = cos(65°) ≈ 0.423 < 0.55) must be rejected.
        let yaw65 = Float(65.0) * (.pi / 180.0)
        XCTAssertFalse(
            ARKitFaceEyeProvider.isValidFrontFacingFacePose(
                faceForwardInCam: SIMD3<Float>(sin(yaw65), 0.0, cos(yaw65)),
                rawMidInCam: midFront,
                panelCamDepthMeters: 0.45
            ),
            "65° turned-away face must be rejected"
        )

        // Monocular depth spikes (< 0.18 m or > 1.35 m) and non-finite inputs must be rejected.
        let straightFwd = SIMD3<Float>(0.0, 0.0, 1.0)
        XCTAssertFalse(
            ARKitFaceEyeProvider.isValidFrontFacingFacePose(
                faceForwardInCam: straightFwd,
                rawMidInCam: midFront,
                panelCamDepthMeters: 0.10
            )
        )
        XCTAssertFalse(
            ARKitFaceEyeProvider.isValidFrontFacingFacePose(
                faceForwardInCam: straightFwd,
                rawMidInCam: midFront,
                panelCamDepthMeters: 2.00
            )
        )
        XCTAssertFalse(
            ARKitFaceEyeProvider.isValidFrontFacingFacePose(
                faceForwardInCam: SIMD3<Float>(.nan, 0.0, 1.0),
                rawMidInCam: midFront,
                panelCamDepthMeters: 0.45
            )
        )
    }

    func testErgonomicViewpointCushionLinearInside40mmAndCushionsExtremeExcursions() {
        let resting = SIMD3<Float>(0.0, 0.176, 0.437)

        // Fixed point at resting eye.
        XCTAssertEqual(
            simd_distance(PosePredictor.applyErgonomicViewpointCushion(resting, restingEye: resting), resting),
            0.0,
            accuracy: 1e-6
        )

        // Small leans (±40 mm in X) stay ~98% linear (< 1 mm deviation).
        let smallRight = PosePredictor.applyErgonomicViewpointCushion(
            resting + SIMD3<Float>(0.040, 0.0, 0.0),
            restingEye: resting
        )
        let smallLeft = PosePredictor.applyErgonomicViewpointCushion(
            resting + SIMD3<Float>(-0.040, 0.0, 0.0),
            restingEye: resting
        )
        XCTAssertEqual(smallRight.x, 0.040, accuracy: 0.001)
        XCTAssertEqual(smallLeft.x, -0.040, accuracy: 0.001)

        // Extreme +400 mm X and -200 mm Y excursions cushion smoothly inside ±175 mm X and y >= 125 mm!
        let extremeRightLow = PosePredictor.applyErgonomicViewpointCushion(
            resting + SIMD3<Float>(0.400, -0.200, -0.350),
            restingEye: resting
        )
        XCTAssertLessThan(extremeRightLow.x, PosePredictor.cushionMaxAbsDeltaXMeters)
        XCTAssertGreaterThan(extremeRightLow.x, 0.160)
        XCTAssertGreaterThanOrEqual(extremeRightLow.y, PosePredictor.cushionMinYMeters)
        XCTAssertGreaterThanOrEqual(extremeRightLow.z, PosePredictor.cushionMinZMeters)

        // Extreme -400 mm X, +400 mm Y, +500 mm Z cushion smoothly inside upper bounds.
        let extremeLeftHighFar = PosePredictor.applyErgonomicViewpointCushion(
            resting + SIMD3<Float>(-0.400, 0.400, 0.500),
            restingEye: resting
        )
        XCTAssertGreaterThan(extremeLeftHighFar.x, -PosePredictor.cushionMaxAbsDeltaXMeters)
        XCTAssertLessThanOrEqual(extremeLeftHighFar.y, PosePredictor.cushionMaxYMeters)
        XCTAssertLessThanOrEqual(extremeLeftHighFar.z, PosePredictor.cushionMaxZMeters)
    }

    @MainActor
    func testPhysicalRoomParallaxGainFlipHasZeroVerticalOrHorizontalJumpAtRest() {
        // Replicate an elevated Physical Room tabletop configuration:
        // autoCenterSeated = false, pitch = 28.15°, offsetX = +121.6 mm, hingeOffset = +16.3°, flipX = true,
        // yielding a physical resting stage eye height of ~275 mm (100 mm above hardcoded neutral 175 mm).
        let predictor = PosePredictor()
        var cal = CalibrationSettings()
        cal.autoCenterSeated = false
        cal.flipHorizontalTracking = true
        cal.cameraPitchOffsetDegrees = 28.15
        cal.cameraOffsetMeters = SIMD3<Float>(0.1216, 0.0, 0.0)
        cal.hingeAngleOffsetDegrees = 16.3
        cal.parallaxGain = 1.0

        var geometry = FoldedStageGeometry()
        geometry.hingeAngleDegrees = 119.0
        geometry.cameraPatchNormalizedCenter = SIMD2<Float>(0.063, 0.275) // Left-bezel inner camera occlusion

        // Choose realistic raw panel-camera eye whose Physical Room transform lands near (0, ~0.275, ~0.46) m.
        let restingRawPanel = SIMD3<Float>(0.072, 0.245, 0.435)
        let (_, restingPhysicalStage) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: restingRawPanel,
            geometry: geometry,
            calibration: cal
        )
        XCTAssertEqual(restingPhysicalStage.y, 0.275, accuracy: 0.035, "Test setup should sit near ~275 mm elevation")

        // 1. Settle & lock Physical Room parallax anchor over 20 calm frames at parallaxGain = 1.0.
        var settledRest = SIMD3<Float>.zero
        for i in 0..<20 {
            let t = 40.0 + Double(i) / 60.0
            let sample = EyeSample(
                cameraSpacePosition: restingRawPanel,
                stageSpacePosition: restingPhysicalStage,
                timestamp: t,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal",
                rawPanelCameraPosition: restingRawPanel
            )
            settledRest = predictor.evaluateEyePosition(
                sample: sample,
                manualFallback: cal.manualEyeMeters,
                targetPresentationTimestamp: t + 0.008,
                geometry: geometry,
                calibration: cal,
                isLiveMode: true
            )
        }
        XCTAssertTrue(predictor.isPhysicalParallaxAnchorLocked, "Physical Room parallax anchor must lock after calm settle")

        // 2. Flip Stage 5 parallaxGain 0.95x <-> 1.60x with snapImmediately = true on the same stationary sample:
        //    MUST produce ZERO bird's-eye vertical jump and ZERO horizontal shift at rest!
        let stationarySample = EyeSample(
            cameraSpacePosition: restingRawPanel,
            stageSpacePosition: restingPhysicalStage,
            timestamp: 40.40,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal",
            rawPanelCameraPosition: restingRawPanel
        )
        var cal095 = cal
        cal095.parallaxGain = 0.95
        var cal160 = cal
        cal160.parallaxGain = 1.60

        let eye095 = predictor.evaluateEyePosition(
            sample: stationarySample,
            manualFallback: cal.manualEyeMeters,
            targetPresentationTimestamp: 40.408,
            geometry: geometry,
            calibration: cal095,
            isLiveMode: true,
            snapImmediately: true
        )
        let eye160 = predictor.evaluateEyePosition(
            sample: stationarySample,
            manualFallback: cal.manualEyeMeters,
            targetPresentationTimestamp: 40.416,
            geometry: geometry,
            calibration: cal160,
            isLiveMode: true,
            snapImmediately: true
        )
        XCTAssertEqual(abs(eye160.y - eye095.y), 0.0, accuracy: 1e-4, "Flipping 0.95x <-> 1.60x at rest must have ZERO vertical jump")
        XCTAssertEqual(abs(eye160.x - eye095.x), 0.0, accuracy: 1e-4, "Flipping 0.95x <-> 1.60x at rest must have ZERO horizontal shift")
        XCTAssertEqual(abs(eye160.y - settledRest.y), 0.0, accuracy: 1e-3)

        // 3. Lean sideways +60 mm in stage X at 1.60x vs 0.95x:
        //    1.60x must produce strictly larger lateral X parallax while keeping Y steady (no bird's-eye drift!),
        //    AND holding the +60 mm lean for 20 simulated seconds (1200 frames) causes ZERO chasing drift!
        //    Note: flipHorizontalTracking = true, so -0.060 in rawPanel.x moves +0.060 in stage X.
        let leanRawPanel = restingRawPanel + SIMD3<Float>(-0.060, 0.0, 0.0)
        let (_, leanPhysicalStage) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: leanRawPanel,
            geometry: geometry,
            calibration: cal
        )
        let leanSample = EyeSample(
            cameraSpacePosition: leanRawPanel,
            stageSpacePosition: leanPhysicalStage,
            timestamp: 40.50,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal",
            rawPanelCameraPosition: leanRawPanel
        )
        let lean095 = predictor.evaluateEyePosition(
            sample: leanSample,
            manualFallback: cal.manualEyeMeters,
            targetPresentationTimestamp: 40.508,
            geometry: geometry,
            calibration: cal095,
            isLiveMode: true,
            snapImmediately: true
        )
        let lean160 = predictor.evaluateEyePosition(
            sample: leanSample,
            manualFallback: cal.manualEyeMeters,
            targetPresentationTimestamp: 40.516,
            geometry: geometry,
            calibration: cal160,
            isLiveMode: true,
            snapImmediately: true
        )
        XCTAssertGreaterThan(
            lean160.x - settledRest.x,
            (lean095.x - settledRest.x) + 0.025,
            "1.60x parallaxGain must amplify real sideways movement cleanly over 0.95x"
        )
        XCTAssertEqual(lean160.y, settledRest.y, accuracy: 0.005, "Sideways lean at 1.60x must not cause vertical bird's-eye drift")

        var eyeAt5s = SIMD3<Float>.zero
        var eyeAt20s = SIMD3<Float>.zero
        for i in 0..<1200 {
            let t = 40.60 + Double(i) / 60.0
            let s = EyeSample(
                cameraSpacePosition: leanRawPanel,
                stageSpacePosition: leanPhysicalStage,
                timestamp: t,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal",
                rawPanelCameraPosition: leanRawPanel
            )
            let out = predictor.evaluateEyePosition(
                sample: s,
                manualFallback: cal.manualEyeMeters,
                targetPresentationTimestamp: t + 0.008,
                geometry: geometry,
                calibration: cal160,
                isLiveMode: true
            )
            if i == 299 { eyeAt5s = out }
            if i == 1199 { eyeAt20s = out }
        }
        XCTAssertEqual(abs(eyeAt20s.x - eyeAt5s.x), 0.0, accuracy: 1e-4, "20 s Physical Room lean must have ZERO chasing drift")

        // 4. Changing cameraPitchOffsetDegrees cleanly re-anchors physicalParallaxAnchor to the new resting height!
        var calNewPitch = cal
        calNewPitch.cameraPitchOffsetDegrees = 18.0
        calNewPitch.parallaxGain = 1.0
        let (_, newPitchStage) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: restingRawPanel,
            geometry: geometry,
            calibration: calNewPitch
        )
        XCTAssertGreaterThan(abs(newPitchStage.y - restingPhysicalStage.y), 0.04, "Pitch change must meaningfully shift resting Y")

        var newPitchSettled = SIMD3<Float>.zero
        for i in 0..<20 {
            let t = 65.0 + Double(i) / 60.0
            let s = EyeSample(
                cameraSpacePosition: restingRawPanel,
                stageSpacePosition: newPitchStage,
                timestamp: t,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal",
                rawPanelCameraPosition: restingRawPanel
            )
            newPitchSettled = predictor.evaluateEyePosition(
                sample: s,
                manualFallback: cal.manualEyeMeters,
                targetPresentationTimestamp: t + 0.008,
                geometry: geometry,
                calibration: calNewPitch,
                isLiveMode: true,
                snapImmediately: (i == 0)
            )
        }
        XCTAssertTrue(predictor.isPhysicalParallaxAnchorLocked)
        var calNewPitch095 = calNewPitch
        calNewPitch095.parallaxGain = 0.95
        var calNewPitch160 = calNewPitch
        calNewPitch160.parallaxGain = 1.60
        let reanchoredSample = EyeSample(
            cameraSpacePosition: restingRawPanel,
            stageSpacePosition: newPitchStage,
            timestamp: 65.40,
            isTracked: true,
            cameraFPS: 60.0,
            trackingQuality: "Normal",
            rawPanelCameraPosition: restingRawPanel
        )
        let newEye095 = predictor.evaluateEyePosition(
            sample: reanchoredSample,
            manualFallback: cal.manualEyeMeters,
            targetPresentationTimestamp: 65.408,
            geometry: geometry,
            calibration: calNewPitch095,
            isLiveMode: true,
            snapImmediately: true
        )
        let newEye160 = predictor.evaluateEyePosition(
            sample: reanchoredSample,
            manualFallback: cal.manualEyeMeters,
            targetPresentationTimestamp: 65.416,
            geometry: geometry,
            calibration: calNewPitch160,
            isLiveMode: true,
            snapImmediately: true
        )
        XCTAssertEqual(abs(newEye160.y - newEye095.y), 0.0, accuracy: 1e-4)
        XCTAssertEqual(abs(newEye160.y - newPitchSettled.y), 0.0, accuracy: 1e-3)
    }

    // MARK: - Optical Center-Lock, Zero-Parallax Depth Z, Decoupled X/Y Parallax & Eye Exam Lab Tests

    func testCenterLockAnalyticOffsetProducesZeroWallDriftAcrossLateralHeadSway() {
        let geometry = FoldedStageGeometry() // 119° laptop tabletop fold
        let anchor = SIMD3<Float>(0.0, 0.030, geometry.stagePivot.z)

        // 1. Baseline (centerLock = 0): object sits ~37-45 mm in front of the tilted wall glass,
        //    so swaying ±15 cm laterally produces >10 mm wall drift.
        var unlockedCal = CalibrationSettings()
        unlockedCal.centerLockStrength = 0.0
        let eyeRight = SIMD3<Float>(0.15, 0.21, 0.43)
        let unlockedOffset = PosePredictor.computeStageAnchorOffset(
            eyeStagePos: eyeRight,
            anchorStagePos: anchor,
            geometry: geometry,
            calibration: unlockedCal
        )
        XCTAssertEqual(unlockedOffset, .zero)
        let unlockedDrift = PosePredictor.projectedWallDriftMeters(
            eyeStagePos: eyeRight,
            worldTargetPos: anchor + unlockedOffset,
            geometry: geometry
        )
        XCTAssertLessThan(unlockedDrift.x, -0.010, "Without Center Lock, object in front of glass shifts opposite head by >10 mm")

        // 2. Center Lock = 1.0 across eye.x ∈ [-0.18, +0.18] m (both in front of AND behind glass via depthZ):
        //    projected wall drift X must be 0.000 mm (< 0.01 mm) while preserving >85% of the 3D look-around angle!
        let depthConfigs: [Float] = [0.0, 0.015, -0.025, -0.055]
        for depthZ in depthConfigs {
            var lockedCal = CalibrationSettings()
            lockedCal.centerLockStrength = 1.0
            lockedCal.stageDepthOffsetMeters = depthZ

            for step in -9...9 {
                let eyeX = Float(step) * 0.02 // -0.18 ... +0.18 m
                let eye = SIMD3<Float>(eyeX, 0.19 + 0.02 * sin(Float(step)), 0.42 + 0.02 * cos(Float(step)))
                let offset = PosePredictor.computeStageAnchorOffset(
                    eyeStagePos: eye,
                    anchorStagePos: anchor,
                    geometry: geometry,
                    calibration: lockedCal
                )
                XCTAssertEqual(offset.z, depthZ, accuracy: 1e-6)

                let shiftedTarget = anchor + offset
                let drift = PosePredictor.projectedWallDriftMeters(
                    eyeStagePos: eye,
                    worldTargetPos: shiftedTarget,
                    geometry: geometry
                )
                XCTAssertEqual(
                    drift.x,
                    0.0,
                    accuracy: 1e-5, // < 0.01 mm!
                    "Center Lock 1.0 must eliminate horizontal wall drift (depthZ=\(depthZ), eyeX=\(eyeX))"
                )

                // Verify 3D look-around angle is still strongly preserved (>85% of raw parallax viewing angle).
                if depthZ == 0.0 && abs(eyeX) >= 0.10 {
                    let rawRayAngle = abs(atan2(eye.x - anchor.x, eye.z - anchor.z))
                    let lockedRayAngle = abs(atan2(eye.x - shiftedTarget.x, eye.z - shiftedTarget.z))
                    XCTAssertGreaterThan(
                        lockedRayAngle / rawRayAngle,
                        0.85,
                        "Center Lock must preserve >85% of 3D look-around angle"
                    )
                }
            }
        }

        // 3. Shadow frustum shifted uniformly by stageAnchorOffset keeps shifted target strictly inside Metal NDC.
        let shiftedOffset = SIMD3<Float>(0.022, 0.0, -0.045)
        let shadowVP = StageRenderer.computeShadowViewProjection(geometry: geometry, stageAnchorOffset: shiftedOffset)
        let shiftedWorld = anchor + shiftedOffset
        let clip = shadowVP * SIMD4<Float>(shiftedWorld, 1.0)
        let ndc = SIMD3<Float>(clip.x, clip.y, clip.z) / clip.w
        XCTAssertTrue(abs(ndc.x) < 0.95 && abs(ndc.y) < 0.95 && ndc.z >= 0.0 && ndc.z <= 1.0)
    }

    func testSolveZeroParallaxDepthOffsetZProducesZeroDriftWithoutCenterLock() {
        for hingeDeg: Float in [105.0, 119.0, 132.0] {
            var geometry = FoldedStageGeometry()
            geometry.hingeAngleDegrees = hingeDeg
            let anchor = SIMD3<Float>(0.0, 0.030, geometry.stagePivot.z)

            let solvedDz = PosePredictor.solveZeroParallaxDepthOffsetZ(anchorStagePos: anchor, geometry: geometry)
            XCTAssertGreaterThanOrEqual(solvedDz, PosePredictor.minStageDepthOffsetMeters)
            XCTAssertLessThanOrEqual(solvedDz, PosePredictor.maxStageDepthOffsetMeters)

            var cal = CalibrationSettings()
            cal.centerLockStrength = 0.0
            cal.stageDepthOffsetMeters = solvedDz

            for step in -9...9 {
                let eye = SIMD3<Float>(Float(step) * 0.02, 0.21, 0.44)
                let offset = PosePredictor.computeStageAnchorOffset(
                    eyeStagePos: eye,
                    anchorStagePos: anchor,
                    geometry: geometry,
                    calibration: cal
                )
                XCTAssertEqual(offset.x, 0.0, accuracy: 1e-6, "No dynamic X shift when centerLock == 0")
                let drift = PosePredictor.projectedWallDriftMeters(
                    eyeStagePos: eye,
                    worldTargetPos: anchor + offset,
                    geometry: geometry
                )
                XCTAssertEqual(
                    drift.x,
                    0.0,
                    accuracy: 1e-5,
                    "Solved zero-parallax depth Z must pin object to glass at 0.000 mm drift (hinge=\(hingeDeg)°)"
                )
            }
        }
    }

    @MainActor
    func testDecoupledHorizontalAndVerticalParallaxGainDownToZero() {
        let geometry = FoldedStageGeometry()
        let basePanel = SIMD3<Float>(0.0, 0.02, 0.44)
        let movedPanel = basePanel + SIMD3<Float>(0.050, 0.040, 0.0)

        func measureResponse(gainX: Float, gainY: Float) -> SIMD3<Float> {
            let predictor = PosePredictor()
            var cal = CalibrationSettings()
            cal.autoCenterSeated = true
            cal.cameraPitchOffsetDegrees = 24.0
            cal.parallaxGain = gainX
            cal.verticalParallaxGain = gainY

            let (_, baseStage) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
                eyeInPanelCameraSpace: basePanel,
                geometry: geometry,
                calibration: cal
            )
            let (_, movedStage) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
                eyeInPanelCameraSpace: movedPanel,
                geometry: geometry,
                calibration: cal
            )

            let s0 = EyeSample(
                cameraSpacePosition: basePanel,
                stageSpacePosition: baseStage,
                timestamp: 1.0,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal",
                rawPanelCameraPosition: basePanel
            )
            let rest = predictor.evaluateEyePosition(
                sample: s0,
                manualFallback: cal.manualEyeMeters,
                targetPresentationTimestamp: 1.008,
                geometry: geometry,
                calibration: cal,
                isLiveMode: true,
                snapImmediately: true
            )

            let s1 = EyeSample(
                cameraSpacePosition: movedPanel,
                stageSpacePosition: movedStage,
                timestamp: 1.020,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal",
                rawPanelCameraPosition: movedPanel
            )
            let moved = predictor.evaluateEyePosition(
                sample: s1,
                manualFallback: cal.manualEyeMeters,
                targetPresentationTimestamp: 1.028,
                geometry: geometry,
                calibration: cal,
                isLiveMode: true,
                snapImmediately: true
            )
            return moved - rest
        }

        // Case A: X gain = 0.0 (locked horizontally), Y gain = 1.2 (responsive vertically)
        let deltaZeroX = measureResponse(gainX: 0.0, gainY: 1.2)
        XCTAssertEqual(deltaZeroX.x, 0.0, accuracy: 1e-4, "parallaxGain = 0.0 must suppress horizontal parallax")
        XCTAssertGreaterThan(deltaZeroX.y, 0.025, "verticalParallaxGain = 1.2 must preserve vertical parallax")

        // Case B: X gain = 1.4 (amplified horizontally), Y gain = 0.0 (locked vertically)
        let deltaZeroY = measureResponse(gainX: 1.4, gainY: 0.0)
        XCTAssertGreaterThan(deltaZeroY.x, 0.055, "parallaxGain = 1.4 must amplify horizontal parallax")
        XCTAssertEqual(deltaZeroY.y, 0.0, accuracy: 1e-4, "verticalParallaxGain = 0.0 must suppress vertical parallax")
    }

    @MainActor
    func testPhoropterLabControlsPresetsJumpToStageAndSwayCorrelationAnalyzer() {
        let session = PhoropterSession()
        var initial = CalibrationSettings()
        initial.twelveDataAPIKey = "KEEP-MY-KEY"
        session.begin(from: initial, baselineRawCamMm: SIMD3<Float>(10.0, 20.0, 440.0), initialTab: .lab)
        XCTAssertEqual(session.activeTab, .lab)

        // 1. Direct Lab setters take effect immediately in previewSettings() on .lab / .sway tabs.
        session.setCenterLockStrength(0.85)
        session.setStageDepthOffsetMeters(-0.032)
        session.setLinkParallaxXY(true)
        session.setParallaxGainX(1.25)
        XCTAssertEqual(session.workingSettings.parallaxGain, 1.25, accuracy: 1e-5)
        XCTAssertEqual(session.workingSettings.verticalParallaxGain, 1.25, accuracy: 1e-5)

        session.setParallaxGainY(0.40)
        XCTAssertFalse(session.linkParallaxXY)
        XCTAssertEqual(session.workingSettings.parallaxGain, 1.25, accuracy: 1e-5)
        XCTAssertEqual(session.workingSettings.verticalParallaxGain, 0.40, accuracy: 1e-5)

        session.setRadialDepthScale(1.15)
        session.setCameraPitchDegrees(26.5)
        session.setCameraYawDegrees(-4.0)
        session.setHorizontalOffsetMeters(0.018)
        session.setHingeOffsetDegrees(2.5)
        session.setFlipHorizontal(true)
        session.setLockMirrorBustCenter(false)
        session.setBackWallMode(.coplanar)
        session.setShowExamReticle(false)

        let labPreview = session.previewSettings()
        XCTAssertEqual(labPreview.centerLockStrength, 0.85, accuracy: 1e-5)
        XCTAssertEqual(labPreview.stageDepthOffsetMeters, -0.032, accuracy: 1e-5)
        XCTAssertEqual(labPreview.radialDepthScale, 1.15, accuracy: 1e-5)
        XCTAssertEqual(labPreview.cameraYawOffsetDegrees, -4.0, accuracy: 1e-5)
        XCTAssertEqual(labPreview.seatedTrimXMeters, 0.018, accuracy: 1e-5)
        XCTAssertTrue(labPreview.flipHorizontalTracking)
        XCTAssertFalse(labPreview.lockMirrorBustCenter)
        XCTAssertEqual(labPreview.backWallMode, .coplanar)
        XCTAssertFalse(labPreview.showExamReticle)

        // Hold Before still returns untouched originalSettings even on Lab tab.
        session.selectLens(.original)
        XCTAssertEqual(session.previewSettings(), initial)
        session.selectLens(.lens1)

        // 2. Presets + autoPinToZeroParallaxDepth + undo.
        let geometry = FoldedStageGeometry()
        let anchor = SIMD3<Float>(0.0, 0.030, geometry.stagePivot.z)
        session.applyPreset(.centerLocked, anchorStagePos: anchor, geometry: geometry)
        XCTAssertEqual(session.workingSettings.centerLockStrength, 1.0, accuracy: 1e-5)
        XCTAssertEqual(session.workingSettings.stageDepthOffsetMeters, 0.0, accuracy: 1e-5)
        XCTAssertTrue(session.workingSettings.lockMirrorBustCenter)

        session.applyPreset(.glassPlane, anchorStagePos: anchor, geometry: geometry)
        let expectedGlassZ = PosePredictor.solveZeroParallaxDepthOffsetZ(anchorStagePos: anchor, geometry: geometry)
        XCTAssertEqual(session.workingSettings.stageDepthOffsetMeters, expectedGlassZ, accuracy: 1e-5)
        XCTAssertEqual(session.workingSettings.centerLockStrength, 0.0, accuracy: 1e-5)

        session.applyPreset(.physicalRoom, anchorStagePos: anchor, geometry: geometry)
        XCTAssertFalse(session.workingSettings.autoCenterSeated)
        XCTAssertEqual(session.workingSettings.parallaxGain, 1.0, accuracy: 1e-5)
        XCTAssertEqual(session.workingSettings.verticalParallaxGain, 1.0, accuracy: 1e-5)

        session.autoPinToZeroParallaxDepth(anchorStagePos: anchor, geometry: geometry)
        XCTAssertEqual(session.workingSettings.stageDepthOffsetMeters, expectedGlassZ, accuracy: 1e-5)

        session.applyPreset(.resetDefaults)
        XCTAssertEqual(session.workingSettings.twelveDataAPIKey, "KEEP-MY-KEY", "Defaults preset must preserve user API key")

        // 3. jumpToStage jumps directly to any stage and supports undo.
        session.jumpToStage(.hingeOffset)
        XCTAssertEqual(session.activeTab, .guided)
        XCTAssertEqual(session.stage, .hingeOffset)
        XCTAssertEqual(session.stageIndexDisplay, "8 / 9")
        session.undo()
        XCTAssertEqual(session.activeTab, .lab)

        // 4. Sway Recorder correlation sign (`movesWithHead`), peak drift, and diagnostic report.
        //    4a. Object shifts opposite head (standard in-front-of-glass drift): negative correlation -> movesWithHead = false.
        session.startSwayRecording()
        XCTAssertTrue(session.isRecordingSway)
        for i in -5...5 {
            let headX = Float(i) * 12.0 // -60 ... +60 mm (travel = 120 mm)
            let driftX = -0.25 * headX  // +15 ... -15 mm
            session.ingestLiveTelemetry(headXMm: headX, driftXMm: driftX)
        }
        session.stopSwayRecording()
        XCTAssertFalse(session.isRecordingSway)
        XCTAssertEqual(session.swaySummary.sampleCount, 11)
        XCTAssertEqual(session.swaySummary.headTravelMm, 120.0, accuracy: 1e-3)
        XCTAssertEqual(session.swaySummary.peakAbsDriftXMm, 15.0, accuracy: 1e-3)
        XCTAssertFalse(session.swaySummary.movesWithHead)
        XCTAssertLessThan(session.swaySummary.headDriftCorrelation, -0.99)
        XCTAssertTrue(session.swaySummary.diagnosisLabel.contains("Center Lock"))

        //    4b. Object moves WITH head (inverted Flip X): positive correlation -> movesWithHead = true.
        session.startSwayRecording()
        for i in -5...5 {
            let headX = Float(i) * 12.0
            let driftX = 0.20 * headX
            session.ingestLiveTelemetry(headXMm: headX, driftXMm: driftX)
        }
        XCTAssertTrue(session.swaySummary.movesWithHead)
        XCTAssertGreaterThan(session.swaySummary.headDriftCorrelation, 0.99)
        XCTAssertTrue(session.swaySummary.diagnosisLabel.contains("Flip X"))

        //    4c. Center-locked (<= 2 mm peak drift) -> LOCKED ON CENTER!
        session.startSwayRecording()
        for i in -5...5 {
            let headX = Float(i) * 12.0
            let driftX = Float(i % 2 == 0 ? 0.3 : -0.3)
            session.ingestLiveTelemetry(headXMm: headX, driftXMm: driftX)
        }
        XCTAssertLessThanOrEqual(session.swaySummary.peakAbsDriftXMm, 2.0)
        XCTAssertEqual(session.swaySummary.diagnosisLabel, "LOCKED ON CENTER")

        let report = session.exportFullDiagnosticReport(
            winningStageMm: SIMD3<Float>(0.0, 175.8, 436.7),
            hingeDegrees: 119.0,
            backend: "ARKit Face",
            eyeDistanceCm: 44.0
        )
        XCTAssertTrue(report.contains("[HoloPrescription] v1"))
        XCTAssertTrue(report.contains("[HoloSway]"))
        XCTAssertTrue(report.contains("LOCKED ON CENTER"))
        XCTAssertTrue(report.contains("[HoloRig]"))
    }

    func testLegacyCalibrationSettingsJSONInheritsVerticalParallaxGainAndNewDefaults() throws {
        // Legacy saved prescription with custom parallaxGain = 1.35 and NONE of the 5 new keys.
        let legacyJSON = """
        {
            "parallaxGain": 1.35,
            "cameraPitchOffsetDegrees": 25.0,
            "flipHorizontalTracking": true
        }
        """
        let decoded = try JSONDecoder().decode(CalibrationSettings.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(decoded.parallaxGain, 1.35, accuracy: 1e-5)
        XCTAssertEqual(decoded.verticalParallaxGain, 1.35, accuracy: 1e-5, "Missing verticalParallaxGain must inherit decoded parallaxGain")
        XCTAssertEqual(decoded.centerLockStrength, 0.0, accuracy: 1e-5)
        XCTAssertEqual(decoded.stageDepthOffsetMeters, 0.0, accuracy: 1e-5)
        XCTAssertTrue(decoded.lockMirrorBustCenter)
        XCTAssertTrue(decoded.showExamReticle)

        // Full encode/decode round-trip preserves all new fields cleanly.
        var custom = CalibrationSettings()
        custom.parallaxGain = 0.65
        custom.verticalParallaxGain = 1.15
        custom.centerLockStrength = 0.92
        custom.stageDepthOffsetMeters = -0.041
        custom.lockMirrorBustCenter = false
        custom.showExamReticle = false
        let encoded = try JSONEncoder().encode(custom)
        let roundTripped = try JSONDecoder().decode(CalibrationSettings.self, from: encoded)
        XCTAssertEqual(roundTripped, custom)
    }

    @MainActor
    func testMirrorBustLateralHeadSwayLockRespectsCalibrationSetting() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let geometry = FoldedStageGeometry()
        let content = HoloMirrorContent()
        content.rebuildGeometryIfNeeded(device: device, geometry: geometry)

        var frame = AvatarTrackingFrame.neutral
        frame.isTracked = true
        frame.headTranslationMeters = SIMD3<Float>(0.15, 0.0, 0.0)

        // Default: lockMirrorBustCenter = true -> bust stays centered at X = 0 despite +15 cm head translation.
        var cal = CalibrationSettings()
        XCTAssertTrue(cal.lockMirrorBustCenter)
        content.update(time: 1.0, dt: 1.0 / 60.0, geometry: geometry, calibration: cal, look: .hologram)
        content.applyTrackingFrame(frame, eyeStagePos: SIMD3<Float>(0.0, 0.23, 0.42), time: 1.0)
        let lockedBounds = try XCTUnwrap(content.bustWorldBounds)
        let lockedCenterX = 0.5 * (lockedBounds.min.x + lockedBounds.max.x)
        XCTAssertEqual(lockedCenterX, 0.0, accuracy: 5e-4, "Locked Mirror bust must stay centered at X = 0")

        // Unlocked: lockMirrorBustCenter = false -> subtle +5 mm lateral sway allowed.
        cal.lockMirrorBustCenter = false
        content.update(time: 1.016, dt: 1.0 / 60.0, geometry: geometry, calibration: cal, look: .hologram)
        content.applyTrackingFrame(frame, eyeStagePos: SIMD3<Float>(0.0, 0.23, 0.42), time: 1.016)
        let unlockedBounds = try XCTUnwrap(content.bustWorldBounds)
        let unlockedCenterX = 0.5 * (unlockedBounds.min.x + unlockedBounds.max.x)
        XCTAssertGreaterThan(unlockedCenterX, 0.003, "Unlocked Mirror bust should allow subtle lateral head sway")
    }

    @MainActor
    func testAppStateEyeExamSwayLockLabWrappersThrottledTelemetryAndPersistence() {
        let appState = AppState()
        appState.calibrationStore.reset()
        defer { appState.calibrationStore.reset() }

        // 1. Opening Eye Exam directly on .sway preserves active Mirror object & anchor coordinates.
        appState.setStageMode(.mirror)
        XCTAssertEqual(appState.activeStageAnchorMeters.y, 0.036, accuracy: 1e-6)
        XCTAssertEqual(appState.activeStageAnchorMeters.z, HoloMirrorContent.defaultBustPivotZMeters, accuracy: 1e-6)

        appState.startEyeExam(initialTab: .sway)
        XCTAssertTrue(appState.isPhoropterPresented)
        XCTAssertEqual(appState.phoropterSession.activeTab, .sway)
        XCTAssertEqual(appState.stageMode, .mirror, "Opening Sway Lock tab must keep the user's active subject")

        // 2. Switching preview object to Droid updates activeStageAnchorMeters and respects explicit choice on stage jump.
        appState.setEyeExamPreviewMode(.droid)
        XCTAssertEqual(appState.stageMode, .droid)
        XCTAssertEqual(appState.activeStageAnchorMeters.y, 0.028, accuracy: 1e-6)
        XCTAssertEqual(appState.activeStageAnchorMeters.z, appState.stageGeometry.stagePivot.z, accuracy: 1e-6)

        appState.jumpToPhoropterStage(.hingeOffset)
        XCTAssertEqual(appState.phoropterSession.stage, .hingeOffset)
        XCTAssertEqual(appState.stageMode, .droid, "Explicit user preview object choice must not be overridden on stage jump")

        // 3. Apply Center-Locked preset -> live telemetry throttles (< 55ms skipped) and reports ~0.0 mm drift across ±15cm sway!
        appState.setPhoropterTab(.sway)
        appState.applyPhoropterPreset(.centerLocked)
        XCTAssertTrue(appState.isSnapEyePendingForTest)
        XCTAssertEqual(appState.activeRenderCalibration.centerLockStrength, 1.0, accuracy: 1e-5)

        appState.toggleSwayRecording()
        XCTAssertTrue(appState.phoropterSession.isRecordingSway)

        let anchor = appState.activeStageAnchorMeters
        let settings = appState.activeRenderCalibration
        for step in 0..<10 {
            let eyeX = Float(step - 5) * 0.03 // -150 mm ... +120 mm
            let eye = SIMD3<Float>(eyeX, 0.21, 0.44)
            let offset = PosePredictor.computeStageAnchorOffset(
                eyeStagePos: eye,
                anchorStagePos: anchor,
                geometry: appState.stageGeometry,
                calibration: settings
            )
            // First call at t=1.000 publishes; t=1.020 (< 55ms) is throttled; steps spaced by 0.06s publish!
            appState.updateEyeExamLiveTelemetryIfNeeded(
                eyeStagePos: eye,
                anchorStagePos: anchor,
                stageAnchorOffset: offset,
                timestamp: 1.0 + Double(step) * 0.06
            )
        }
        // Verify < 55ms throttle skips duplicate tick without advancing sampleCount
        let samplesBeforeThrottle = appState.phoropterSession.swaySummary.sampleCount
        XCTAssertEqual(samplesBeforeThrottle, 10)
        appState.updateEyeExamLiveTelemetryIfNeeded(
            eyeStagePos: SIMD3<Float>(0.15, 0.21, 0.44),
            anchorStagePos: anchor,
            stageAnchorOffset: .zero,
            timestamp: 1.0 + 9.0 * 0.06 + 0.02
        )
        XCTAssertEqual(appState.phoropterSession.swaySummary.sampleCount, samplesBeforeThrottle,
            "Telemetry updates within 55 ms throttle window must be skipped")

        XCTAssertLessThan(appState.phoropterSession.swaySummary.peakAbsDriftXMm, 0.05)
        XCTAssertEqual(appState.phoropterSession.swaySummary.diagnosisLabel, "LOCKED ON CENTER")
        XCTAssertFalse(appState.eyeExamDiagnosticsLine.isEmpty)

        // 4. Recenter resets sway summary cleanly; Lab setters + Auto-Pin update workingSettings & persist on Save & Done.
        appState.recenterFromEyeExam()
        XCTAssertFalse(appState.phoropterSession.isRecordingSway)
        XCTAssertEqual(appState.phoropterSession.swaySummary.sampleCount, 0)

        appState.setPhoropterTab(.lab)
        appState.autoPinZeroParallaxDepth()
        let pinnedZ = appState.activeRenderCalibration.stageDepthOffsetMeters
        XCTAssertLessThan(pinnedZ, -0.015)

        appState.setPhoropterParallaxGainX(0.75)
        appState.setPhoropterLinkParallaxXY(false)
        appState.setPhoropterParallaxGainY(0.55)
        appState.setPhoropterShowExamReticle(false)
        XCTAssertFalse(appState.activeRenderCalibration.showExamReticle)

        let report = appState.currentFullEyeExamReport()
        XCTAssertTrue(report.contains("[HoloPrescription] v1"))
        XCTAssertTrue(report.contains("[HoloSway]"))
        XCTAssertTrue(report.contains("[HoloRig]"))

        appState.applyPhoropterAndDismiss()
        XCTAssertFalse(appState.isPhoropterPresented)
        XCTAssertEqual(appState.calibrationStore.settings.centerLockStrength, 1.0, accuracy: 1e-5)
        XCTAssertEqual(appState.calibrationStore.settings.stageDepthOffsetMeters, pinnedZ, accuracy: 1e-5)
        XCTAssertEqual(appState.calibrationStore.settings.parallaxGain, 0.75, accuracy: 1e-5)
        XCTAssertEqual(appState.calibrationStore.settings.verticalParallaxGain, 0.55, accuracy: 1e-5)
    }

    func testStageGridModelMatrixIdentityForCoplanarAndVertical90AndTranslatedForDeepRoom() {
        let offset = SIMD3<Float>(0.025, 0.0, -0.045)

        let coplanarMat = StageRenderer.stageGridModelMatrix(backWallMode: .coplanar, stageAnchorOffset: offset)
        let vertical90Mat = StageRenderer.stageGridModelMatrix(backWallMode: .vertical90, stageAnchorOffset: offset)
        let deepRoomMat = StageRenderer.stageGridModelMatrix(backWallMode: .deepRoom, stageAnchorOffset: offset)

        XCTAssertEqual(coplanarMat, matrix_identity_float4x4, "Coplanar physical panel grid must stay at identity")
        XCTAssertEqual(vertical90Mat, matrix_identity_float4x4, "Vertical90 physical panel grid must stay at identity")
        XCTAssertEqual(deepRoomMat.columns.3.x, offset.x, accuracy: 1e-6)
        XCTAssertEqual(deepRoomMat.columns.3.y, offset.y, accuracy: 1e-6)
        XCTAssertEqual(deepRoomMat.columns.3.z, offset.z, accuracy: 1e-6)
        XCTAssertEqual(deepRoomMat.columns.3.w, 1.0, accuracy: 1e-6)

        // Non-finite offset sanitizes safely to identity even in Deep Room mode.
        let nanMat = StageRenderer.stageGridModelMatrix(
            backWallMode: .deepRoom,
            stageAnchorOffset: SIMD3<Float>(.nan, .infinity, -.infinity)
        )
        XCTAssertEqual(nanMat, matrix_identity_float4x4)
    }

    @MainActor
    func testPhoropterBeginPreservesSavedPitchAndSeatedTrimOnSwayAndLabTabs() {
        let session = PhoropterSession()
        var saved = CalibrationSettings()
        saved.cameraPitchOffsetDegrees = 12.0
        saved.seatedTrimXMeters = 0.025
        saved.centerLockStrength = 0.90

        // Opening `.sway` preserves saved Dial Lab pitch (< 24°) and seated trim X verbatim.
        session.begin(from: saved, baselineRawCamMm: nil, initialTab: .sway)
        XCTAssertEqual(session.workingSettings.cameraPitchOffsetDegrees, 12.0, accuracy: 1e-5)
        XCTAssertEqual(session.workingSettings.seatedTrimXMeters, 0.025, accuracy: 1e-5)
        XCTAssertEqual(session.previewSettings().cameraPitchOffsetDegrees, 12.0, accuracy: 1e-5)
        XCTAssertEqual(session.previewSettings().seatedTrimXMeters, 0.025, accuracy: 1e-5)

        // Opening `.lab` also preserves saved values verbatim.
        session.begin(from: saved, baselineRawCamMm: nil, initialTab: .lab)
        XCTAssertEqual(session.workingSettings.cameraPitchOffsetDegrees, 12.0, accuracy: 1e-5)
        XCTAssertEqual(session.workingSettings.seatedTrimXMeters, 0.025, accuracy: 1e-5)

        // Opening `.guided` retains legacy >= 24° pitch seed & 0.0 seated trim for the A/B walkthrough.
        session.begin(from: saved, baselineRawCamMm: nil, initialTab: .guided)
        XCTAssertEqual(session.workingSettings.cameraPitchOffsetDegrees, 24.0, accuracy: 1e-5)
        XCTAssertEqual(session.workingSettings.seatedTrimXMeters, 0.0, accuracy: 1e-5)
    }

    @MainActor
    func testCalmReacquisitionCountsOnlyDistinctCameraTimestampsAt120Hz() {
        let geometry = FoldedStageGeometry()
        let predictor = PosePredictor()
        let defaults = CalibrationSettings()
        let resting = PosePredictor.seatedRestingEye(calibration: defaults, geometry: geometry)

        let centerPanel = SIMD3<Float>(-0.040, 0.050, 0.450)
        let (_, centerStage) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: centerPanel,
            geometry: geometry,
            calibration: defaults
        )

        // 1. Establish locked seated tracking over 20 calm frames, then lose tracking until settled at resting.
        for i in 0..<20 {
            let t = 80.0 + Double(i) / 60.0
            let sample = EyeSample(
                cameraSpacePosition: centerPanel,
                stageSpacePosition: centerStage,
                timestamp: t,
                isTracked: true,
                cameraFPS: 60.0,
                trackingQuality: "Normal",
                rawPanelCameraPosition: centerPanel
            )
            _ = predictor.evaluateEyePosition(
                sample: sample,
                manualFallback: defaults.manualEyeMeters,
                targetPresentationTimestamp: t + 0.008,
                geometry: geometry,
                calibration: defaults,
                isLiveMode: true
            )
        }
        for i in 0..<90 {
            let t = 80.40 + Double(i) / 60.0
            let lost = EyeSample(
                cameraSpacePosition: nil,
                stageSpacePosition: resting,
                timestamp: t,
                isTracked: false,
                cameraFPS: 30.0,
                trackingQuality: "Normal"
            )
            _ = predictor.evaluateEyePosition(
                sample: lost,
                manualFallback: defaults.manualEyeMeters,
                targetPresentationTimestamp: t + 0.008,
                geometry: geometry,
                calibration: defaults,
                isLiveMode: true
            )
        }
        XCTAssertFalse(predictor.telemetry.isFaceTracked)

        // 2. One bad return sample at 30 Hz evaluated across 4 consecutive 120 Hz display ticks
        //    MUST NEVER advance pendingReacquireCount past 1 or become the accepted viewpoint!
        let badSpikePanel = centerPanel + SIMD3<Float>(0.280, 0.210, -0.110)
        let (_, badSpikeStage) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: badSpikePanel,
            geometry: geometry,
            calibration: defaults
        )
        let singleBadSample = EyeSample(
            cameraSpacePosition: badSpikePanel,
            stageSpacePosition: badSpikeStage,
            timestamp: 82.000,
            isTracked: true,
            cameraFPS: 30.0,
            trackingQuality: "Normal",
            rawPanelCameraPosition: badSpikePanel
        )
        for tick in 1...4 {
            let tDisp = 82.000 + Double(tick) * (1.0 / 120.0)
            let out = predictor.evaluateEyePosition(
                sample: singleBadSample,
                manualFallback: defaults.manualEyeMeters,
                targetPresentationTimestamp: tDisp,
                geometry: geometry,
                calibration: defaults,
                isLiveMode: true
            )
            XCTAssertFalse(
                predictor.telemetry.isFaceTracked,
                "Duplicate 120 Hz tick #\(tick) of the same camera timestamp must not pass the 3-frame calm gate"
            )
            XCTAssertLessThan(
                simd_distance(out, resting),
                0.005,
                "Repeated display ticks of one bad return sample must keep eye calmly at resting"
            )
        }

        // 3. Now deliver 3 distinct calm camera timestamps (with duplicate 120 Hz ticks between them):
        //    only the 3rd distinct camera timestamp confirms reacquisition cleanly!
        let calmReturnPanel = centerPanel + SIMD3<Float>(0.025, 0.0, 0.0)
        let (_, calmReturnStage) = ARKitFaceEyeProvider.transformPanelCameraEyeToStage(
            eyeInPanelCameraSpace: calmReturnPanel,
            geometry: geometry,
            calibration: defaults
        )
        let distinctCamTimestamps: [CFTimeInterval] = [82.040, 82.073, 82.106]
        for (idx, tCam) in distinctCamTimestamps.enumerated() {
            let s = EyeSample(
                cameraSpacePosition: calmReturnPanel,
                stageSpacePosition: calmReturnStage,
                timestamp: tCam,
                isTracked: true,
                cameraFPS: 30.0,
                trackingQuality: "Normal",
                rawPanelCameraPosition: calmReturnPanel
            )
            for subTick in 0..<3 {
                _ = predictor.evaluateEyePosition(
                    sample: s,
                    manualFallback: defaults.manualEyeMeters,
                    targetPresentationTimestamp: tCam + Double(subTick + 1) * (1.0 / 120.0),
                    geometry: geometry,
                    calibration: defaults,
                    isLiveMode: true
                )
                if idx < 2 {
                    XCTAssertFalse(
                        predictor.telemetry.isFaceTracked,
                        "Distinct calm frame #\(idx + 1) (subTick \(subTick)) must still wait for 3rd distinct frame"
                    )
                } else {
                    XCTAssertTrue(
                        predictor.telemetry.isFaceTracked,
                        "3rd distinct calm camera timestamp must confirm reacquisition"
                    )
                }
            }
        }
    }

    @MainActor
    func testDialLabSliderDragAndDiscreteSetterUndoBehavior() {
        let session = PhoropterSession()
        var initial = CalibrationSettings()
        initial.centerLockStrength = 0.0
        initial.stageDepthOffsetMeters = 0.0
        initial.parallaxGain = 0.80
        initial.verticalParallaxGain = 0.80
        session.begin(from: initial, baselineRawCamMm: nil, initialTab: .lab)
        XCTAssertFalse(session.canUndo)

        // 1. No-op drag does not create a spurious Undo entry.
        session.beginSliderEdit()
        session.setCenterLockStrength(0.0)
        session.endSliderEdit()
        XCTAssertFalse(session.canUndo, "Unchanged slider value must not push an undo snapshot")

        // 2. Continuous slider drag coalesces 5 intermediate values into exactly 1 Undo step.
        session.beginSliderEdit()
        for v in [Float(0.20), 0.40, 0.60, 0.80, 0.95] {
            session.setCenterLockStrength(v)
        }
        session.endSliderEdit()
        XCTAssertTrue(session.canUndo, "Dial Lab slider drag must enable Undo in a fresh session")
        XCTAssertEqual(session.workingSettings.centerLockStrength, 0.95, accuracy: 1e-5)

        session.undo()
        XCTAssertEqual(session.workingSettings.centerLockStrength, 0.0, accuracy: 1e-5, "Single Undo must revert entire slider drag")
        XCTAssertFalse(session.canUndo)

        // 3. Discrete stepper/setter edits after a preset push individual snapshots so Undo reverses
        //    ONLY the latest adjustment without jumping past earlier tuning or presets!
        session.applyPreset(.centerLocked)
        XCTAssertEqual(session.workingSettings.centerLockStrength, 1.0, accuracy: 1e-5)
        XCTAssertEqual(session.workingSettings.parallaxGain, 0.85, accuracy: 1e-5)

        session.setStageDepthOffsetMeters(-0.025)
        XCTAssertEqual(session.workingSettings.stageDepthOffsetMeters, -0.025, accuracy: 1e-5)

        session.setParallaxGainX(1.35)
        XCTAssertEqual(session.workingSettings.parallaxGain, 1.35, accuracy: 1e-5)

        // Undo #1: reverts ONLY parallaxGain back to 0.85 while preserving depth (-0.025) and preset (centerLock = 1.0).
        session.undo()
        XCTAssertEqual(session.workingSettings.parallaxGain, 0.85, accuracy: 1e-5)
        XCTAssertEqual(session.workingSettings.stageDepthOffsetMeters, -0.025, accuracy: 1e-5)
        XCTAssertEqual(session.workingSettings.centerLockStrength, 1.0, accuracy: 1e-5)

        // Undo #2: reverts ONLY stageDepthOffsetMeters back to 0.0 while preserving preset (centerLock = 1.0).
        session.undo()
        XCTAssertEqual(session.workingSettings.stageDepthOffsetMeters, 0.0, accuracy: 1e-5)
        XCTAssertEqual(session.workingSettings.centerLockStrength, 1.0, accuracy: 1e-5)

        // Undo #3: reverts the preset back to initial settings.
        session.undo()
        XCTAssertEqual(session.workingSettings.centerLockStrength, 0.0, accuracy: 1e-5)
        XCTAssertEqual(session.workingSettings.parallaxGain, 0.80, accuracy: 1e-5)
        XCTAssertFalse(session.canUndo)
    }
}
