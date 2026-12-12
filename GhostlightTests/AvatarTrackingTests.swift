import Foundation
import simd
import XCTest
@testable import Ghostlight

final class AvatarTrackingTests: XCTestCase {

    // MARK: - 1. ARKit-52 BlendShape Index & Cross-Rig Alias Matching

    func testARKitBlendShapeIndexCountOrderAndCanonicalRoundTrip() {
        XCTAssertEqual(ARKitBlendShapeIndex.allCases.count, 52)
        XCTAssertEqual(AvatarTrackingFrame.blendShapeCount, 52)

        var seenNames = Set<String>()
        for (expectedIdx, shape) in ARKitBlendShapeIndex.allCases.enumerated() {
            XCTAssertEqual(shape.rawValue, expectedIdx, "Contiguous rawValue mismatch for \(shape)")
            XCTAssertFalse(shape.arkitName.isEmpty)
            XCTAssertTrue(seenNames.insert(shape.arkitName).inserted, "Duplicate arkitName: \(shape.arkitName)")
            XCTAssertEqual(
                ARKitBlendShapeIndex.match(morphTargetName: shape.arkitName),
                shape,
                "Canonical ARKit name \(shape.arkitName) must round-trip"
            )
        }
        XCTAssertEqual(ARKitBlendShapeIndex.browDownLeft.rawValue, 0)
        XCTAssertEqual(ARKitBlendShapeIndex.tongueOut.rawValue, 51)
    }

    func testBlendShapeAliasMatchingAcrossARKitICTFaceKitAvaturnAndMetaPerson() {
        // Standard ARKit PascalCase & snake_case
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "EyeBlinkLeft"), .eyeBlinkLeft)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "mouth_lower_down_right"), .mouthLowerDownRight)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "BROW_OUTER_UP_LEFT"), .browOuterUpLeft)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "tongue_out"), .tongueOut)

        // ICT-FaceKit `_L`/`_R` & split-symmetric shapes
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "eyeBlink_L"), .eyeBlinkLeft)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "eyeBlink_R"), .eyeBlinkRight)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "browInnerUp_L"), .browInnerUp)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "browInnerUp_R"), .browInnerUp)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "cheekPuff_L"), .cheekPuff)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "cheekPuff_R"), .cheekPuff)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "jaw_L"), .jawLeft)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "mouth_R"), .mouthRight)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "noseSneer_L"), .noseSneerLeft)

        // Blender `.L`/`.R` and mesh/rig namespaces (Avaturn / Ready Player Me / Maya)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "eyeBlink.L"), .eyeBlinkLeft)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "mouthSmile.R"), .mouthSmileRight)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "Wolf3D_Head.mouthSmileLeft"), .mouthSmileLeft)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "Wolf3D_Head.eyeBlink.L"), .eyeBlinkLeft)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "rig:cheekSquint_R"), .cheekSquintRight)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "bs_jawOpen"), .jawOpen)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "L_eyeWide"), .eyeWideLeft)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "LeftEyeBlink"), .eyeBlinkLeft)

        // Visemes (Avaturn / Ready Player Me / VRM)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "viseme_aa"), .jawOpen)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "viseme_O"), .mouthFunnel)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "viseme_U"), .mouthPucker)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "viseme_PP"), .mouthClose)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "mouthOpen"), .jawOpen)

        // MetaPerson / Character Creator aliases
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "Eye_Blink_L"), .eyeBlinkLeft)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "Brow_Drop_R"), .browDownRight)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "Brow_Raise_Inner_L"), .browInnerUp)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "Mouth_Drop_Lower"), .jawOpen)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "Eye_L_Look_Down"), .eyeLookDownLeft)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "Eye_L_Look_L"), .eyeLookOutLeft)
        XCTAssertEqual(ARKitBlendShapeIndex.match(morphTargetName: "Eye_R_Look_L"), .eyeLookInRight)

        // Unknown / malformed names safely return nil
        XCTAssertNil(ARKitBlendShapeIndex.match(morphTargetName: ""))
        XCTAssertNil(ARKitBlendShapeIndex.match(morphTargetName: "   "))
        XCTAssertNil(ARKitBlendShapeIndex.match(morphTargetName: "completelyUnknownShape_L"))
    }

    func testAvatarTrackingFrameSubscriptAndSanitization() {
        var frame = AvatarTrackingFrame.neutral
        XCTAssertEqual(frame.blendShapes.count, 52)
        XCTAssertEqual(frame[.mouthSmileLeft], 0.0, accuracy: 1e-6)

        frame[.mouthSmileLeft] = 0.72
        frame[.eyeBlinkRight] = 1.50 // clamped to 1.0
        frame[.jawOpen] = -0.35      // clamped to 0.0
        frame[.browInnerUp] = .nan   // sanitized to 0.0

        XCTAssertEqual(frame[.mouthSmileLeft], 0.72, accuracy: 1e-6)
        XCTAssertEqual(frame[.eyeBlinkRight], 1.0, accuracy: 1e-6)
        XCTAssertEqual(frame[.jawOpen], 0.0, accuracy: 1e-6)
        XCTAssertEqual(frame[.browInnerUp], 0.0, accuracy: 1e-6)
    }

    // MARK: - 2. Downward-Gaze Blink De-Biasing Math

    @MainActor
    func testDownwardGazeBlinkDebiasingFormulaAndPipeline() {
        // Rescaled formula: blink_eff = clamp((eyeBlink - 0.30 * eyeLookDown) / max(1 - 0.30 * eyeLookDown, ε), 0, 1)
        XCTAssertEqual(AvatarExpressionFilter.debiasedBlink(rawBlink: 0.25, eyeLookDown: 0.85), 0.0, accuracy: 1e-5)
        XCTAssertEqual(AvatarExpressionFilter.debiasedBlink(rawBlink: 0.90, eyeLookDown: 0.0), 0.90, accuracy: 1e-5)
        XCTAssertEqual(AvatarExpressionFilter.debiasedBlink(rawBlink: 1.0, eyeLookDown: 0.50), 1.0, accuracy: 1e-5, "Full blink must still reach 1.0 while looking down")
        XCTAssertEqual(AvatarExpressionFilter.debiasedBlink(rawBlink: 0.45, eyeLookDown: 0.50), 0.30 / 0.85, accuracy: 1e-5)
        XCTAssertEqual(AvatarExpressionFilter.debiasedBlink(rawBlink: .nan, eyeLookDown: 0.50), 0.0, accuracy: 1e-5)

        // End-to-end inside AvatarExpressionFilter (left looking down with false droop, right genuinely blinking)
        let filter = AvatarExpressionFilter()
        var raw = AvatarTrackingFrame(timestamp: 1.0, isTracked: true, source: .arkitTrueDepth, trackingConfidence: 1.0)
        raw[.eyeBlinkLeft] = 0.24
        raw[.eyeLookDownLeft] = 0.85
        raw[.eyeBlinkRight] = 0.92
        raw[.eyeLookDownRight] = 0.10

        let filtered = filter.filter(raw)
        XCTAssertEqual(filtered[.eyeBlinkLeft], 0.0, accuracy: 1e-4, "Floor-panel downward gaze droop must be eliminated")
        XCTAssertEqual(filtered[.eyeBlinkRight], (0.92 - 0.03) / 0.97, accuracy: 1e-4, "Rescaled genuine blink must match (0.92 - 0.03) / 0.97")
    }

    // MARK: - 3. One-Second Neutral Calibration

    @MainActor
    func testOneSecondNeutralCalibrationSubtractsBlendShapesAndTiltedHeadQuaternion() {
        let filter = AvatarExpressionFilter()
        XCTAssertFalse(filter.isCalibratingNeutral)
        XCTAssertFalse(filter.hasNeutralCalibration)

        filter.beginNeutralCalibration()
        XCTAssertTrue(filter.isCalibratingNeutral)

        // Simulate user resting slightly pitched down (-22° tabletop posture) with resting brow/frown bias.
        let neutralQuat = AvatarExpressionFilter.quaternionFromEulerPitchYawRoll(
            SIMD3<Float>(-22.0 * (.pi / 180.0), 4.0 * (.pi / 180.0), 0.0)
        )
        let neutralTrans = SIMD3<Float>(0.015, -0.020, 0.450)

        var baselineFrame = AvatarTrackingFrame(
            timestamp: 10.0,
            isTracked: true,
            source: .arkitTrueDepth,
            trackingConfidence: 1.0,
            headTranslationMeters: neutralTrans,
            headRotation: neutralQuat
        )
        baselineFrame[.mouthFrownLeft] = 0.18
        baselineFrame[.mouthFrownRight] = 0.16
        baselineFrame[.browDownLeft] = 0.22
        baselineFrame[.mouthSmileLeft] = 0.10

        // Feed 61 frames over 1.000 s at 60 Hz until calibration completes, checking for zero completion snap!
        var preCompletionOut = AvatarTrackingFrame.neutral
        var completionOut = AvatarTrackingFrame.neutral
        for step in 0...60 {
            baselineFrame.timestamp = 10.0 + Double(step) / 60.0
            let out = filter.filter(baselineFrame)
            if step == 59 {
                preCompletionOut = out
            } else if step == 60 {
                completionOut = out
            }
        }

        XCTAssertFalse(filter.isCalibratingNeutral)
        XCTAssertTrue(filter.hasNeutralCalibration)
        XCTAssertEqual(filter.calibrationProgress, 1.0, accuracy: 1e-5)

        // N1: Completing calibration must glide smoothly from the previous displayed pose (no 22° snap!).
        let completionStepRel = simd_inverse(preCompletionOut.headRotation) * completionOut.headRotation
        let completionStepAngle = 2.0 * atan2(simd_length(completionStepRel.imag), abs(completionStepRel.real))
        XCTAssertLessThan(completionStepAngle, 0.12, "Calibration completion must glide smoothly instead of snapping 22° in one frame")
        XCTAssertGreaterThan(completionStepAngle, 0.005, "Calibration completion should begin gliding toward neutral immediately")

        // Over ~1.0 s of holding neutral after calibration, pose & biases converge smoothly to ~0.
        var lastOut = completionOut
        for step in 61...125 {
            baselineFrame.timestamp = 10.0 + Double(step) / 60.0
            lastOut = filter.filter(baselineFrame)
        }

        XCTAssertEqual(lastOut[.mouthFrownLeft], 0.0, accuracy: 1e-2)
        XCTAssertEqual(lastOut[.browDownLeft], 0.0, accuracy: 1e-2)
        XCTAssertEqual(simd_length(lastOut.headTranslationMeters), 0.0, accuracy: 1e-3)
        let residualAngle = 2.0 * atan2(simd_length(lastOut.headRotation.imag), abs(lastOut.headRotation.real))
        XCTAssertEqual(residualAngle, 0.0, accuracy: 0.015)

        // Expressing a strong smile + pure +20° local head yaw around the user's tilted neutral spine.
        let pureYaw = simd_quatf(angle: 20.0 * (.pi / 180.0), axis: SIMD3<Float>(0.0, 1.0, 0.0))
        var expressive = baselineFrame
        expressive.headRotation = simd_normalize(neutralQuat * pureYaw)
        expressive[.mouthSmileLeft] = 0.85 // rescaled: (0.85 - 0.10) / (1.0 - 0.10) = 0.8333

        for step in 1...45 {
            expressive.timestamp = 12.2 + Double(step) / 60.0
            lastOut = filter.filter(expressive)
        }
        let euler = AvatarExpressionFilter.eulerPitchYawRoll(from: lastOut.headRotation)
        XCTAssertEqual(euler.y, 20.0 * (.pi / 180.0), accuracy: 0.03, "Local yaw around tilted spine should stay pure yaw")
        XCTAssertEqual(euler.x, 0.0, accuracy: 0.03, "Pitch cross-coupling should remain ~0")
        XCTAssertEqual(euler.z, 0.0, accuracy: 0.03, "Roll cross-coupling should remain ~0")
        XCTAssertEqual(lastOut[.mouthSmileLeft], 0.75 / 0.90, accuracy: 0.03)

        // Full expression (1.0) over non-zero resting baseline must still reach full 1.0 closure/peak.
        expressive[.mouthSmileLeft] = 1.0
        for step in 46...80 {
            expressive.timestamp = 12.2 + Double(step) / 60.0
            lastOut = filter.filter(expressive)
        }
        XCTAssertEqual(lastOut[.mouthSmileLeft], 1.0, accuracy: 0.02, "Rescaled neutral subtraction must allow full 1.0 expression")

        // Resetting calibration clears stored offsets.
        filter.resetNeutralCalibration()
        XCTAssertFalse(filter.hasNeutralCalibration)
        XCTAssertFalse(filter.isCalibratingNeutral)
    }

    // MARK: - 4. Per-Channel One-Euro Filtering, Eye Clamping & Quaternion SLERP

    @MainActor
    func testPerChannelOneEuroProfilesBlinkPeakPreservationAndBrowJitterSuppression() {
        // Verify exact spec tuning profiles
        let blinkProfile = AvatarExpressionFilter.filterProfile(for: .eyeBlinkLeft)
        XCTAssertEqual(blinkProfile.minCutoff, 10.0, accuracy: 1e-5)
        XCTAssertEqual(blinkProfile.beta, 0.50, accuracy: 1e-5)

        let mouthProfile = AvatarExpressionFilter.filterProfile(for: .jawOpen)
        XCTAssertEqual(mouthProfile.minCutoff, 5.0, accuracy: 1e-5)
        XCTAssertEqual(mouthProfile.beta, 0.15, accuracy: 1e-5)

        let browProfile = AvatarExpressionFilter.filterProfile(for: .browInnerUp)
        XCTAssertEqual(browProfile.minCutoff, 2.5, accuracy: 1e-5)
        XCTAssertEqual(browProfile.beta, 0.05, accuracy: 1e-5)

        let filter = AvatarExpressionFilter()
        var maxBlinkSeen: Float = 0.0
        var browFilteredValues: [Float] = []

        // Feed 60 Hz stream with:
        // - high-frequency ±0.06 alternating jitter on browInnerUp around 0.30
        // - a brisk 133 ms blink pulse peaking at 0.95 around frames 20..28
        for i in 0..<50 {
            let t = Double(i) / 60.0
            let jitter: Float = (i % 2 == 0) ? 0.06 : -0.06
            var blink: Float = 0.0
            if i >= 20 && i <= 28 {
                let phase = Float(i - 20) / 8.0
                blink = 0.95 * sin(.pi * phase)
            }

            var raw = AvatarTrackingFrame(
                timestamp: t,
                isTracked: true,
                source: .arkitTrueDepth,
                trackingConfidence: 1.0,
                leftEyePitchYaw: SIMD2<Float>(1.4, -1.4),  // extreme > ±25° / ±35°
                rightEyePitchYaw: SIMD2<Float>(-1.4, 1.4)
            )
            raw[.eyeBlinkLeft] = blink
            raw[.browInnerUp] = 0.30 + jitter

            let out = filter.filter(raw)
            maxBlinkSeen = max(maxBlinkSeen, out[.eyeBlinkLeft])
            if i >= 10 {
                browFilteredValues.append(out[.browInnerUp])
            }

            // Anatomical eye gaze clamping must always hold (`±25°` pitch, `±35°` yaw).
            XCTAssertLessThanOrEqual(abs(out.leftEyePitchYaw.x), AvatarExpressionFilter.maxEyePitchRadians + 1e-5)
            XCTAssertLessThanOrEqual(abs(out.leftEyePitchYaw.y), AvatarExpressionFilter.maxEyeYawRadians + 1e-5)
            XCTAssertLessThanOrEqual(abs(out.rightEyePitchYaw.x), AvatarExpressionFilter.maxEyePitchRadians + 1e-5)
            XCTAssertLessThanOrEqual(abs(out.rightEyePitchYaw.y), AvatarExpressionFilter.maxEyeYawRadians + 1e-5)
        }

        XCTAssertGreaterThan(maxBlinkSeen, 0.80, "10 Hz / 0.5 beta blink channel must preserve brisk blink peak")

        let browMin = browFilteredValues.min() ?? 0.0
        let browMax = browFilteredValues.max() ?? 1.0
        let browPeakToPeak = browMax - browMin
        XCTAssertLessThan(browPeakToPeak, 0.045, "2.5 Hz / 0.05 beta brow filter must damp 0.12 peak-to-peak 60 Hz jitter")
    }

    func testOneEuroQuaternionFilterHandlesAntipodalSignFlipsSmoothly() {
        var qFilter = OneEuroQuaternionFilter(minCutoff: 1.5, beta: 0.03)
        let target = simd_quatf(angle: 0.45, axis: simd_normalize(SIMD3<Float>(0.2, 1.0, 0.1)))
        let negatedTarget = simd_quatf(vector: -target.vector) // identical SO(3) orientation

        let first = qFilter.filter(quaternion: target, timestamp: 1.0)
        let second = qFilter.filter(quaternion: negatedTarget, timestamp: 1.016)

        // Shortest-arc SLERP between q and -q must have ~0° angular delta.
        let relative = simd_inverse(first) * second
        let angleDelta = 2.0 * atan2(simd_length(relative.imag), abs(relative.real))
        XCTAssertEqual(angleDelta, 0.0, accuracy: 1e-4, "Antipodal quaternion flip must not cause a 360° spin")
    }

    // MARK: - 5. Procedural Torso Spring Stability & 0.25 Hz Breathing

    @MainActor
    func testProceduralTorsoSpringSplitZeroOvershootAndBreathingCycle() {
        // Verify exact 0.25 Hz (4.0 s period) breathing cycle, including at large timestamps.
        XCTAssertEqual(AvatarExpressionFilter.breathingPhase(at: 0.0), 0.0, accuracy: 1e-5)
        XCTAssertEqual(AvatarExpressionFilter.breathingPhase(at: 2.0), 1.0, accuracy: 1e-5)
        XCTAssertEqual(AvatarExpressionFilter.breathingPhase(at: 4.0), 0.0, accuracy: 1e-5)
        XCTAssertEqual(AvatarExpressionFilter.breathingPhase(at: 1_000_002.0), 1.0, accuracy: 1e-4)

        let filter = AvatarExpressionFilter()
        // Initialize at neutral head yaw = 0 at t = 0.
        let neutral = AvatarTrackingFrame(timestamp: 0.0, isTracked: true, source: .arkitTrueDepth, trackingConfidence: 1.0)
        _ = filter.filter(neutral)

        // Step suddenly to +30° yaw (0.5236 rad) and track chest/neck critically damped response.
        let stepYaw: Float = 30.0 * (.pi / 180.0)
        let targetChestYaw = stepYaw * AvatarExpressionFilter.chestRotationShare // 4.5°
        let targetNeckYaw = stepYaw * AvatarExpressionFilter.neckRotationShare   // 9.0°

        var maxChestYaw: Float = -10.0
        var maxNeckYaw: Float = -10.0
        var lastChestYaw: Float = 0.0
        var lastNeckYaw: Float = 0.0

        for step in 1...180 {
            let t = Double(step) / 60.0 // 3.0 seconds
            let raw = AvatarTrackingFrame(
                timestamp: t,
                isTracked: true,
                source: .arkitTrueDepth,
                trackingConfidence: 1.0,
                headTranslationMeters: SIMD3<Float>(0.06, 0.0, 0.04),
                headRotation: simd_quatf(angle: stepYaw, axis: SIMD3<Float>(0.0, 1.0, 0.0))
            )
            let out = filter.filter(raw)
            let split = filter.latestUpperBodySplit

            XCTAssertTrue(out.torsoRotation.x.isFinite && out.torsoRotation.y.isFinite && out.torsoRotation.z.isFinite)
            XCTAssertTrue(out.torsoLeanXZ.x.isFinite && out.torsoLeanXZ.y.isFinite)
            maxChestYaw = max(maxChestYaw, out.torsoRotation.y)
            maxNeckYaw = max(maxNeckYaw, split.neckRotation.y)
            lastChestYaw = out.torsoRotation.y
            lastNeckYaw = split.neckRotation.y
        }

        // Critically damped spring must settle cleanly to 15% / 30% with ZERO overshoot.
        XCTAssertLessThanOrEqual(maxChestYaw, targetChestYaw + 1e-3, "Critically damped chest spring must not overshoot")
        XCTAssertLessThanOrEqual(maxNeckYaw, targetNeckYaw + 1e-3, "Critically damped neck spring must not overshoot")
        XCTAssertEqual(lastChestYaw, targetChestYaw, accuracy: 2e-3)
        XCTAssertEqual(lastNeckYaw, targetNeckYaw, accuracy: 2e-3)

        // Large dt stall (e.g. 1.5 s gap) must remain unconditionally finite and bounded.
        let stalledRaw = AvatarTrackingFrame(
            timestamp: 4.5,
            isTracked: true,
            source: .arkitTrueDepth,
            trackingConfidence: 1.0,
            headRotation: simd_quatf(angle: -stepYaw, axis: SIMD3<Float>(0.0, 1.0, 0.0))
        )
        let stalledOut = filter.filter(stalledRaw)
        XCTAssertTrue(stalledOut.torsoRotation.y.isFinite)
        XCTAssertLessThanOrEqual(abs(stalledOut.torsoRotation.y), stepYaw)
    }

    // MARK: - 6. Graceful Loss-of-Tracking Hold (200 ms) → Smooth Ease (0.6 s)

    @MainActor
    func testLossOfTrackingHoldThenSmoothEaseToNeutral() {
        let filter = AvatarExpressionFilter()
        var tracked = AvatarTrackingFrame(
            timestamp: 5.0,
            isTracked: true,
            source: .arkitTrueDepth,
            trackingConfidence: 1.0,
            headRotation: simd_quatf(angle: 0.40, axis: SIMD3<Float>(0.0, 1.0, 0.0))
        )
        tracked[.mouthSmileLeft] = 0.80
        tracked[.jawOpen] = 0.50

        // Warm up at tracked pose.
        var settled = AvatarTrackingFrame.neutral
        for i in 0..<20 {
            tracked.timestamp = 5.0 + Double(i) / 60.0
            settled = filter.filter(tracked)
        }
        let heldTime = settled.timestamp
        let heldSmile = settled[.mouthSmileLeft]
        XCTAssertGreaterThan(heldSmile, 0.65)

        // +150 ms (inside 200 ms hold): expression & confidence stay held cleanly.
        let holdFrame = filter.filter(AvatarTrackingFrame(timestamp: heldTime + 0.15, isTracked: false, source: .arkitTrueDepth))
        XCTAssertFalse(holdFrame.isTracked)
        XCTAssertEqual(holdFrame[.mouthSmileLeft], heldSmile, accuracy: 1e-4, "Must hold expression during 200 ms hold window")

        // +500 ms (midpoint of 0.6 s ease: 0.30 / 0.60 = 0.50 -> smoothstep = 0.50).
        let midEaseFrame = filter.filter(AvatarTrackingFrame(timestamp: heldTime + 0.50, isTracked: false, source: .arkitTrueDepth))
        XCTAssertEqual(midEaseFrame[.mouthSmileLeft], heldSmile * 0.5, accuracy: 0.03, "Midpoint of 0.6 s ease should be ~50%")
        XCTAssertEqual(midEaseFrame.trackingConfidence, 0.5, accuracy: 0.03)

        // +850 ms (past 200 ms hold + 600 ms ease): fully returned to neutral while breathing continues.
        let fullyEased = filter.filter(AvatarTrackingFrame(timestamp: heldTime + 0.85, isTracked: false, source: .arkitTrueDepth))
        XCTAssertEqual(fullyEased[.mouthSmileLeft], 0.0, accuracy: 1e-4)
        XCTAssertEqual(fullyEased[.jawOpen], 0.0, accuracy: 1e-4)
        XCTAssertEqual(fullyEased.trackingConfidence, 0.0, accuracy: 1e-4)
        let residualAngle = 2.0 * acos(min(abs(fullyEased.headRotation.vector.w), 1.0))
        XCTAssertEqual(residualAngle, 0.0, accuracy: 1e-3)
    }

    // MARK: - 7. Pure-Swift Vision Landmark EAR/MAR/Smile/Brow Synthesis

    func testVisionLandmarkEARMARSmileAndBrowExpressionSynthesis() {
        func makeEye(center: SIMD2<Float>, halfW: Float, halfH: Float, rollRadians: Float = 0.0) -> [SIMD2<Float>] {
            let local: [SIMD2<Float>] = [
                SIMD2<Float>(-halfW, 0.0),
                SIMD2<Float>(-halfW * 0.4, halfH),
                SIMD2<Float>(halfW * 0.4, halfH),
                SIMD2<Float>(halfW, 0.0),
                SIMD2<Float>(halfW * 0.4, -halfH),
                SIMD2<Float>(-halfW * 0.4, -halfH),
            ]
            let c = cos(rollRadians)
            let s = sin(rollRadians)
            return local.map { p in
                center + SIMD2<Float>(c * p.x - s * p.y, s * p.x + c * p.y)
            }
        }

        // EAR open vs closed vs rolled 25°
        let openEye = makeEye(center: SIMD2<Float>(0.31, 0.62), halfW: 0.06, halfH: 0.019)
        let closedEye = makeEye(center: SIMD2<Float>(0.69, 0.62), halfW: 0.06, halfH: 0.004)
        let rolledOpenEye = makeEye(center: SIMD2<Float>(0.31, 0.62), halfW: 0.06, halfH: 0.019, rollRadians: 0.44)

        let openEAR = VisionFaceExpressionSynthesizer.computeEyeAspectRatio(points: openEye)
        let closedEAR = VisionFaceExpressionSynthesizer.computeEyeAspectRatio(points: closedEye)
        let rolledEAR = VisionFaceExpressionSynthesizer.computeEyeAspectRatio(points: rolledOpenEye)

        XCTAssertNotNil(openEAR)
        XCTAssertNotNil(closedEAR)
        XCTAssertEqual(openEAR ?? 0, 0.3167, accuracy: 0.01)
        XCTAssertEqual(closedEAR ?? 1, 0.0667, accuracy: 0.01)
        XCTAssertEqual(rolledEAR ?? 0, openEAR ?? 1, accuracy: 1e-3, "EAR must be invariant to head roll")

        // Full expressive Vision snapshot:
        // - mirrored orientation -> image-left eye = anatomical left (open), image-right eye = anatomical right (closed wink)
        // - wide smiling & open mouth (MAR ~0.38, lifted corners, wide span over IPD = 0.38)
        // - raised eyebrows (gap / IPD ~0.40)
        let outerSmileOpenLips: [SIMD2<Float>] = [
            SIMD2<Float>(0.27, 0.34), // left corner lifted above center (0.26)
            SIMD2<Float>(0.39, 0.36),
            SIMD2<Float>(0.50, 0.37), // top center
            SIMD2<Float>(0.61, 0.36),
            SIMD2<Float>(0.73, 0.34), // right corner lifted (width = 0.46, IPD = 0.38 -> 1.21x)
            SIMD2<Float>(0.61, 0.17),
            SIMD2<Float>(0.50, 0.15), // bottom center (center Y ≈ 0.26)
            SIMD2<Float>(0.39, 0.17),
        ]
        let innerOpenLips: [SIMD2<Float>] = [
            SIMD2<Float>(0.34, 0.27),
            SIMD2<Float>(0.45, 0.35),
            SIMD2<Float>(0.55, 0.35),
            SIMD2<Float>(0.66, 0.27),
            SIMD2<Float>(0.55, 0.17),
            SIMD2<Float>(0.45, 0.17), // inner height = 0.18, MAR = 0.18/0.46 = 0.391 -> jawOpen ≈ 0.60
        ]
        let raisedLeftBrow: [SIMD2<Float>] = [
            SIMD2<Float>(0.24, 0.77),
            SIMD2<Float>(0.31, 0.78),
            SIMD2<Float>(0.38, 0.77),
        ]
        let raisedRightBrow: [SIMD2<Float>] = [
            SIMD2<Float>(0.62, 0.77),
            SIMD2<Float>(0.69, 0.78),
            SIMD2<Float>(0.76, 0.77),
        ]

        let snapshot = VisionLandmarkSnapshot(
            timestamp: 2.5,
            headPositionMeters: SIMD3<Float>(0.01, 0.02, 0.42),
            pitchRadians: 0.12,
            yawRadians: -0.20,
            rollRadians: 0.05,
            leftEyePoints: openEye,
            rightEyePoints: closedEye,
            innerLipPoints: innerOpenLips,
            outerLipPoints: outerSmileOpenLips,
            leftEyebrowPoints: raisedLeftBrow,
            rightEyebrowPoints: raisedRightBrow,
            isMirroredOrientation: true
        )

        let frame = VisionFaceExpressionSynthesizer.synthesizeFrame(from: snapshot)
        XCTAssertEqual(frame.source, .visionLandmarks)
        XCTAssertTrue(frame.isTracked)
        XCTAssertEqual(frame.trackingConfidence, 0.85, accuracy: 1e-4)
        XCTAssertEqual(frame[.eyeBlinkLeft], 0.0, accuracy: 0.05, "Open eye must synthesize ~0 blink")
        XCTAssertGreaterThan(frame[.eyeBlinkRight], 0.90, "Closed eye must synthesize >0.9 blink")
        XCTAssertGreaterThan(frame[.jawOpen], 0.35, "Open inner lips MAR must drive jawOpen")
        XCTAssertGreaterThan(frame[.mouthSmileLeft], 0.50, "Lifted wide mouth corners must drive smileLeft")
        XCTAssertGreaterThan(frame[.mouthSmileRight], 0.50, "Lifted wide mouth corners must drive smileRight")
        XCTAssertGreaterThan(frame[.browInnerUp], 0.60, "Raised brows must drive browInnerUp")
        XCTAssertGreaterThan(frame[.browOuterUpLeft], 0.60, "Raised left brow must drive browOuterUpLeft")

        let euler = AvatarExpressionFilter.eulerPitchYawRoll(from: frame.headRotation)
        XCTAssertEqual(euler.x, 0.12, accuracy: 1e-3)
        XCTAssertEqual(euler.y, 0.20, accuracy: 1e-3) // mirrored flips yaw sign
    }

    // MARK: - 8. ARKit Pose Helpers & Thread-Safe Provider Accessor

    @MainActor
    func testARKitHeadRotationEyePitchYawAndProviderLifecycle() {
        // 1. Neutral upright face in rotated 90° sensor frame (`upInCam = (-1, 0, 0)`):
        //    neutralBasis = [x=(0,1,0), y=(-1,0,0), z=(0,0,1)].
        let rotatedNeutralBasis = simd_float4x4(columns: (
            SIMD4<Float>(0.0, 1.0, 0.0, 0.0),
            SIMD4<Float>(-1.0, 0.0, 0.0, 0.0),
            SIMD4<Float>(0.0, 0.0, 1.0, 0.0),
            SIMD4<Float>(0.0, 0.0, -0.45, 1.0)
        ))
        let qNeutral = ARKitFaceEyeProvider.extractPanelHeadRotation(
            faceInRawCam: rotatedNeutralBasis,
            upInCam: SIMD3<Float>(-1.0, 0.0, 0.0)
        )
        let neutralErr = 2.0 * acos(min(abs(qNeutral.vector.w), 1.0))
        XCTAssertEqual(neutralErr, 0.0, accuracy: 1e-4, "Squarely facing camera must yield identity regardless of sensor rotation")

        // Apply +20° local head yaw around the face's own Y axis in that rotated sensor frame.
        let localYaw = simd_float4x4(simd_quatf(angle: 20.0 * (.pi / 180.0), axis: SIMD3<Float>(0.0, 1.0, 0.0)))
        let qTurned = ARKitFaceEyeProvider.extractPanelHeadRotation(
            faceInRawCam: rotatedNeutralBasis * localYaw,
            upInCam: SIMD3<Float>(-1.0, 0.0, 0.0)
        )
        let turnedEuler = AvatarExpressionFilter.eulerPitchYawRoll(from: qTurned)
        XCTAssertEqual(turnedEuler.y, 20.0 * (.pi / 180.0), accuracy: 1e-3)
        XCTAssertEqual(turnedEuler.x, 0.0, accuracy: 1e-3)
        XCTAssertEqual(turnedEuler.z, 0.0, accuracy: 1e-3)

        // 2. Eye transform gaze extraction (+15° pitch up, -20° yaw)
        let pitchRad: Float = 15.0 * (.pi / 180.0)
        let yawRad: Float = -20.0 * (.pi / 180.0)
        let gazeDir = SIMD3<Float>(
            sin(yawRad) * cos(pitchRad),
            sin(pitchRad),
            cos(yawRad) * cos(pitchRad)
        )
        let eyeMat = simd_float4x4(columns: (
            SIMD4<Float>(1.0, 0.0, 0.0, 0.0),
            SIMD4<Float>(0.0, 1.0, 0.0, 0.0),
            SIMD4<Float>(gazeDir.x, gazeDir.y, gazeDir.z, 0.0),
            SIMD4<Float>(0.0315, 0.025, 0.02, 1.0)
        ))
        let pitchYaw = ARKitFaceEyeProvider.extractEyePitchYaw(eyeTransform: eyeMat)
        XCTAssertEqual(pitchYaw.x, pitchRad, accuracy: 1e-4)
        XCTAssertEqual(pitchYaw.y, yawRad, accuracy: 1e-4)

        // 3. Thread-safe `latestAvatarTrackingFrame()` and teardown cleanup
        let provider = ARKitFaceEyeProvider()
        XCTAssertNil(provider.latestAvatarTrackingFrame())

        var sampleFrame = AvatarTrackingFrame(timestamp: 9.0, isTracked: true, source: .arkitTrueDepth, trackingConfidence: 0.95)
        sampleFrame[.jawOpen] = 0.42
        provider.setAvatarTrackingFrameForTesting(sampleFrame)

        let readBack = provider.latestAvatarTrackingFrame()
        XCTAssertEqual(readBack?.source, .arkitTrueDepth)
        XCTAssertEqual(readBack?[.jawOpen] ?? -1, 0.42, accuracy: 1e-5)

        provider.stop()
        XCTAssertNil(provider.latestAvatarTrackingFrame(), "stop() must clear latestAvatarTrackingFrame()")

        provider.setAvatarTrackingFrameForTesting(sampleFrame)
        provider.handleCaptureSessionStopped(reason: "Test stop")
        XCTAssertNil(provider.latestAvatarTrackingFrame(), "handleCaptureSessionStopped must clear latestAvatarTrackingFrame()")
    }

    // MARK: - 9. Simulator Demo Procedural Driver

    func testAvatarDemoDriverGeneratesAliveBoundedExpressions() {
        let driver = AvatarDemoDriver()
        var maxBlink: Float = 0.0
        var maxJawOpen: Float = 0.0
        var maxSmile: Float = 0.0
        var maxBrow: Float = 0.0
        var maxHeadAngle: Float = 0.0

        // Sweep 12 seconds at 60 Hz (720 frames)
        for step in 0..<720 {
            let t = Double(step) / 60.0
            let frame = driver.frame(at: t)
            XCTAssertEqual(frame.source, .demoProcedural)
            XCTAssertTrue(frame.isTracked)
            XCTAssertEqual(frame.blendShapes.count, 52)
            XCTAssertGreaterThanOrEqual(frame.breathPhase, 0.0)
            XCTAssertLessThanOrEqual(frame.breathPhase, 1.0)

            for w in frame.blendShapes {
                XCTAssertTrue(w.isFinite && w >= 0.0 && w <= 1.0)
            }
            XCTAssertLessThanOrEqual(abs(frame.leftEyePitchYaw.x), AvatarExpressionFilter.maxEyePitchRadians + 1e-5)
            XCTAssertLessThanOrEqual(abs(frame.leftEyePitchYaw.y), AvatarExpressionFilter.maxEyeYawRadians + 1e-5)

            maxBlink = max(maxBlink, frame[.eyeBlinkLeft])
            maxJawOpen = max(maxJawOpen, frame[.jawOpen])
            maxSmile = max(maxSmile, frame[.mouthSmileLeft])
            maxBrow = max(maxBrow, frame[.browInnerUp])
            let headAngle = 2.0 * acos(min(abs(frame.headRotation.vector.w), 1.0))
            maxHeadAngle = max(maxHeadAngle, headAngle)
        }

        XCTAssertGreaterThan(maxBlink, 0.85, "Demo driver should produce realistic full blinks")
        XCTAssertGreaterThan(maxJawOpen, 0.25, "Demo driver should produce speaking mouth motion")
        XCTAssertGreaterThan(maxSmile, 0.25, "Demo driver should produce warm smiles")
        XCTAssertGreaterThan(maxBrow, 0.20, "Demo driver should produce expressive brow lifts")
        XCTAssertGreaterThan(maxHeadAngle, 0.12, "Demo driver should produce organic head motion")
    }

    // MARK: - 10. 84-Byte Wire Quantization Round-Trip

    func testQuantized84ByteWireRoundTripAcrossAllQuaternionQuadrantsAndSources() {
        // Test 4 rotations whose largest quaternion component sits at index 0 (x), 1 (y), 2 (z), 3 (w).
        let testCases: [(AvatarTrackingSource, Bool, simd_quatf)] = [
            (.arkitTrueDepth, true, simd_quatf(angle: 0.35, axis: simd_normalize(SIMD3<Float>(0.2, 0.9, -0.3)))),    // maxIdx = 3 (w)
            (.visionLandmarks, true, simd_quatf(angle: 2.95, axis: simd_normalize(SIMD3<Float>(1.0, 0.1, 0.05)))),   // maxIdx = 0 (x)
            (.demoProcedural, true, simd_quatf(angle: 2.90, axis: simd_normalize(SIMD3<Float>(0.05, 1.0, 0.1)))),    // maxIdx = 1 (y)
            (.idle, false, simd_quatf(angle: 3.00, axis: simd_normalize(SIMD3<Float>(0.1, -0.05, 1.0)))),            // maxIdx = 2 (z)
        ]

        for (caseIdx, (source, tracked, quat)) in testCases.enumerated() {
            var shapes = [Float](repeating: 0.0, count: 52)
            for i in 0..<52 {
                shapes[i] = Float((i * 19 + caseIdx * 7) % 101) / 100.0
            }

            let original = AvatarTrackingFrame(
                timestamp: 12345.6789 + Double(caseIdx),
                isTracked: tracked,
                source: source,
                trackingConfidence: 0.87,
                headTranslationMeters: SIMD3<Float>(-0.0423, 0.0817, 0.4562),
                headRotation: quat,
                leftEyePitchYaw: SIMD2<Float>(0.21, -0.34),
                rightEyePitchYaw: SIMD2<Float>(0.19, -0.31),
                lookAtPoint: SIMD3<Float>(-0.15, 0.09, 0.47),
                blendShapes: shapes,
                torsoRotation: SIMD3<Float>(0.06, -0.14, 0.04),
                torsoLeanXZ: SIMD2<Float>(-0.024, 0.018),
                breathPhase: 0.63
            )

            let encoded = original.encodeQuantized84()
            XCTAssertEqual(encoded.count, 84, "Wire packet must be exactly 84 bytes")

            guard let decoded = AvatarTrackingFrame.decodeQuantized84(encoded) else {
                XCTFail("Failed to decode valid 84-byte packet for case \(caseIdx)")
                return
            }

            XCTAssertEqual(decoded.timestamp, original.timestamp, accuracy: 1e-12)
            XCTAssertEqual(decoded.isTracked, original.isTracked)
            XCTAssertEqual(decoded.source, original.source)
            XCTAssertEqual(decoded.trackingConfidence, original.trackingConfidence, accuracy: 0.005)
            XCTAssertEqual(decoded.breathPhase, original.breathPhase, accuracy: 0.005)

            // Translation precision (< 0.15 mm)
            XCTAssertEqual(decoded.headTranslationMeters.x, original.headTranslationMeters.x, accuracy: 2e-4)
            XCTAssertEqual(decoded.headTranslationMeters.y, original.headTranslationMeters.y, accuracy: 2e-4)
            XCTAssertEqual(decoded.headTranslationMeters.z, original.headTranslationMeters.z, accuracy: 2e-4)

            // Smallest-three quaternion orientation error (< 0.001 rad ≈ 0.06°)
            let dotAbs = min(abs(simd_dot(decoded.headRotation.vector, original.headRotation.vector)), 1.0)
            let angErr = 2.0 * acos(dotAbs)
            XCTAssertLessThan(angErr, 0.001, "Quaternion round-trip error too large for case \(caseIdx): \(angErr) rad")

            // Eye gaze & torso round-trip
            XCTAssertEqual(decoded.leftEyePitchYaw.x, original.leftEyePitchYaw.x, accuracy: 0.01)
            XCTAssertEqual(decoded.leftEyePitchYaw.y, original.leftEyePitchYaw.y, accuracy: 0.01)
            XCTAssertEqual(decoded.rightEyePitchYaw.x, original.rightEyePitchYaw.x, accuracy: 0.01)
            XCTAssertEqual(decoded.rightEyePitchYaw.y, original.rightEyePitchYaw.y, accuracy: 0.01)
            XCTAssertEqual(decoded.torsoRotation.x, original.torsoRotation.x, accuracy: 0.01)
            XCTAssertEqual(decoded.torsoRotation.y, original.torsoRotation.y, accuracy: 0.01)
            XCTAssertEqual(decoded.torsoRotation.z, original.torsoRotation.z, accuracy: 0.01)
            XCTAssertEqual(decoded.torsoLeanXZ.x, original.torsoLeanXZ.x, accuracy: 0.003)
            XCTAssertEqual(decoded.torsoLeanXZ.y, original.torsoLeanXZ.y, accuracy: 0.003)

            // All 52 blendshape channels (< 0.5% step error)
            XCTAssertEqual(decoded.blendShapes.count, 52)
            for i in 0..<52 {
                XCTAssertEqual(decoded.blendShapes[i], original.blendShapes[i], accuracy: 0.005, "Blendshape[\(i)] mismatch")
            }
        }

        // Invalid lengths & corrupted magic bytes must return nil
        XCTAssertNil(AvatarTrackingFrame.decodeQuantized84(Data()))
        XCTAssertNil(AvatarTrackingFrame.decodeQuantized84(Data(repeating: 0, count: 83)))
        XCTAssertNil(AvatarTrackingFrame.decodeQuantized84(Data(repeating: 0, count: 85)))

        var corrupted = AvatarTrackingFrame.neutral.encodeQuantized84()
        corrupted[8] ^= 0b1110_0000 // flip magic bits
        XCTAssertNil(AvatarTrackingFrame.decodeQuantized84(corrupted), "Corrupted magic header must fail decode")
    }

    // MARK: - 11. Audit P2 Regression Tests (Rescaled Blink+Neutral, Zero-Pop Recovery, Calibration Cancel/Gap/Timeout, Uncalibrated Delta, 120 Hz Dedup, Decoupled Gate)

    @MainActor
    func testCombinedDownwardGazeAndNeutralCalibrationStillReachesFullEyeClosure() {
        let filter = AvatarExpressionFilter()
        filter.beginNeutralCalibration(duration: 0.5)

        // User resting looking slightly down (0.50) with a resting eyelid offset (0.32 -> debiased ≈ 0.20).
        var resting = AvatarTrackingFrame(timestamp: 1.0, isTracked: true, source: .arkitTrueDepth, trackingConfidence: 1.0)
        resting[.eyeLookDownLeft] = 0.50
        resting[.eyeBlinkLeft] = 0.32

        for step in 0...35 {
            resting.timestamp = 1.0 + Double(step) / 60.0
            _ = filter.filter(resting)
        }
        XCTAssertTrue(filter.hasNeutralCalibration)

        // Now user performs a full blink (1.0) while still looking down (0.50): must reach ~1.0!
        var fullBlink = resting
        fullBlink[.eyeBlinkLeft] = 1.0
        var lastBlink: Float = 0.0
        for step in 1...15 {
            fullBlink.timestamp = 2.0 + Double(step) / 60.0
            lastBlink = filter.filter(fullBlink)[.eyeBlinkLeft]
        }
        XCTAssertGreaterThan(lastBlink, 0.96, "Eyes must reach full closure even with both downward-gaze de-bias and neutral calibration active")
    }

    @MainActor
    func testRecoveryMidEaseAndPostEaseGlidesWithoutPopping() {
        let filter = AvatarExpressionFilter()
        let yaw35 = simd_quatf(angle: 35.0 * (.pi / 180.0), axis: SIMD3<Float>(0.0, 1.0, 0.0))

        var tracked = AvatarTrackingFrame(
            timestamp: 10.0,
            isTracked: true,
            source: .arkitTrueDepth,
            trackingConfidence: 1.0,
            headRotation: yaw35
        )
        tracked[.mouthSmileLeft] = 0.90

        // Settle tracked pose at 35° yaw and 0.90 smile.
        var settled = AvatarTrackingFrame.neutral
        for i in 0..<40 {
            tracked.timestamp = 10.0 + Double(i) / 60.0
            settled = filter.filter(tracked)
        }
        let lostAt = settled.timestamp

        // 1. Mid-ease recovery at +500 ms (~50% eased back toward neutral).
        let midEase = filter.filter(AvatarTrackingFrame(timestamp: lostAt + 0.50, isTracked: false, source: .arkitTrueDepth))
        let midSmile = midEase[.mouthSmileLeft]
        let midYaw = AvatarExpressionFilter.eulerPitchYawRoll(from: midEase.headRotation).y
        XCTAssertEqual(midSmile, settled[.mouthSmileLeft] * 0.5, accuracy: 0.04)

        var recoverMid = tracked
        recoverMid.timestamp = lostAt + 0.516
        let firstMidRecovery = filter.filter(recoverMid)
        let firstMidYaw = AvatarExpressionFilter.eulerPitchYawRoll(from: firstMidRecovery.headRotation).y

        // Must advance smoothly from mid-ease (not snap straight back to 35° / 0.90!).
        XCTAssertLessThan(abs(firstMidYaw - midYaw), 0.12, "Mid-ease recovery must not pop back to full pre-loss head yaw")
        XCTAssertLessThan(abs(firstMidRecovery[.mouthSmileLeft] - midSmile), 0.25, "Mid-ease recovery must not pop smile")

        // 2. Post-ease recovery: lose tracking for 1.2 s (fully back to neutral), then recover to 35° / 0.90.
        let lostAt2 = firstMidRecovery.timestamp
        let fullyNeutral = filter.filter(AvatarTrackingFrame(timestamp: lostAt2 + 1.20, isTracked: false, source: .arkitTrueDepth))
        XCTAssertEqual(fullyNeutral[.mouthSmileLeft], 0.0, accuracy: 1e-4)

        var recoverPost = tracked
        recoverPost.timestamp = lostAt2 + 1.216
        let firstPostRecovery = filter.filter(recoverPost)
        let postYaw = AvatarExpressionFilter.eulerPitchYawRoll(from: firstPostRecovery.headRotation).y

        // Seeding from neutral ensures the first recovered frame glides gently instead of snapping to 35° (0.61 rad).
        XCTAssertLessThan(postYaw, 0.20, "Post-ease recovery must seed from neutral instead of snapping to 35°")
        XCTAssertLessThan(firstPostRecovery[.mouthSmileLeft], 0.45, "Post-ease recovery must glide smile from neutral")
    }

    @MainActor
    func testNeutralCalibrationCancelPreservesBaselineGapRestartsAndTimeoutCancels() {
        let filter = AvatarExpressionFilter()

        // Step 1: Establish valid baseline A (frown = 0.20).
        filter.beginNeutralCalibration(duration: 0.5)
        var poseA = AvatarTrackingFrame(timestamp: 1.0, isTracked: true, source: .arkitTrueDepth, trackingConfidence: 1.0)
        poseA[.mouthFrownLeft] = 0.20
        for i in 0...35 {
            poseA.timestamp = 1.0 + Double(i) / 60.0
            _ = filter.filter(poseA)
        }
        XCTAssertTrue(filter.hasNeutralCalibration)
        XCTAssertEqual(filter.neutralBlendShapes[ARKitBlendShapeIndex.mouthFrownLeft.rawValue], 0.20, accuracy: 1e-3)

        // Step 2: Start re-calibration with pose B (frown = 0.60), then cancel mid-way -> baseline A must stay intact!
        filter.beginNeutralCalibration(duration: 1.0)
        var poseB = poseA
        poseB[.mouthFrownLeft] = 0.60
        for i in 0..<20 {
            poseB.timestamp = 2.0 + Double(i) / 60.0
            _ = filter.filter(poseB)
        }
        XCTAssertTrue(filter.isCalibratingNeutral)
        filter.cancelNeutralCalibration()
        XCTAssertFalse(filter.isCalibratingNeutral)
        XCTAssertTrue(filter.hasNeutralCalibration, "Cancelling re-calibration must preserve existing baseline")
        XCTAssertEqual(filter.neutralBlendShapes[ARKitBlendShapeIndex.mouthFrownLeft.rawValue], 0.20, accuracy: 1e-3)

        // Step 3: Gap > 0.20 s during calibration must restart clock (never complete prematurely on first sample back).
        filter.beginNeutralCalibration(duration: 1.0)
        for i in 0..<15 {
            poseB.timestamp = 5.0 + Double(i) / 60.0 // 5.00 .. 5.233 s
            _ = filter.filter(poseB)
        }
        // Inject a 0.90 s gap (> 0.20 s) so timestamp jumps past original 5.0 + 1.0 = 6.0 s!
        poseB.timestamp = 6.15
        _ = filter.filter(poseB)
        XCTAssertTrue(filter.isCalibratingNeutral, "Gap > 0.20 s must restart calibration instead of completing on first frame back")
        XCTAssertEqual(filter.calibrationProgress, 0.0, accuracy: 1e-4)

        // Step 4: 3.0 s with no face times out calibration cleanly while preserving prior baseline A.
        filter.cancelNeutralCalibration()
        filter.beginNeutralCalibration(duration: 1.0)
        XCTAssertTrue(filter.isCalibratingNeutral)
        _ = filter.filter(AvatarTrackingFrame(timestamp: 10.0, isTracked: false, source: .arkitTrueDepth))
        XCTAssertTrue(filter.isCalibratingNeutral)
        _ = filter.filter(AvatarTrackingFrame(timestamp: 12.5, isTracked: false, source: .arkitTrueDepth))
        XCTAssertTrue(filter.isCalibratingNeutral)
        _ = filter.filter(AvatarTrackingFrame(timestamp: 13.05, isTracked: false, source: .arkitTrueDepth))
        XCTAssertFalse(filter.isCalibratingNeutral, "Calibration must time out after 3.0 s with no face")
        XCTAssertTrue(filter.hasNeutralCalibration, "Timeout must preserve any previously stored baseline")
        XCTAssertEqual(filter.neutralBlendShapes[ARKitBlendShapeIndex.mouthFrownLeft.rawValue], 0.20, accuracy: 1e-3)
    }

    @MainActor
    func testUncalibratedHeadTranslationEmitsCenteredHighPassDelta() {
        let filter = AvatarExpressionFilter()
        let absolutePanelPos = SIMD3<Float>(0.02, 0.15, 0.42)

        // Before manual calibration, absolute camera-space position (0.02, 0.15, 0.42) must center at ~0 delta.
        let first = filter.filter(AvatarTrackingFrame(
            timestamp: 1.0,
            isTracked: true,
            source: .arkitTrueDepth,
            trackingConfidence: 1.0,
            headTranslationMeters: absolutePanelPos
        ))
        XCTAssertEqual(simd_length(first.headTranslationMeters), 0.0, accuracy: 1e-4, "Uncalibrated lock must emit 0 delta, not pin to clamp corner")
        XCTAssertEqual(simd_length(first.torsoLeanXZ), 0.0, accuracy: 1e-4, "Uncalibrated torsoLeanXZ must start centered, not saturated")

        // Lateral +40 mm sway must emit positive +X delta clearly away from zero.
        var lastOut = first
        for step in 1...12 {
            lastOut = filter.filter(AvatarTrackingFrame(
                timestamp: 1.0 + Double(step) / 60.0,
                isTracked: true,
                source: .arkitTrueDepth,
                trackingConfidence: 1.0,
                headTranslationMeters: absolutePanelPos + SIMD3<Float>(0.04, 0.0, 0.0)
            ))
        }
        XCTAssertGreaterThan(lastOut.headTranslationMeters.x, 0.015, "Uncalibrated high-pass must pass live lateral head sway")
        XCTAssertLessThan(abs(lastOut.headTranslationMeters.z), 0.005, "Steady Z distance (0.42 m) must remain centered near 0")

        // N2: After tracking is lost long enough to complete ease-to-neutral (> 0.8 s), returning at a
        // brand-new seated position (+18 cm right) must re-center cleanly at ~0 delta instead of pinning!
        let lostStart = lastOut.timestamp
        _ = filter.filter(AvatarTrackingFrame(timestamp: lostStart + 1.0, isTracked: false, source: .arkitTrueDepth))
        let newSeatPos = absolutePanelPos + SIMD3<Float>(0.18, -0.05, 0.10)
        var recovered = filter.filter(AvatarTrackingFrame(
            timestamp: lostStart + 1.016,
            isTracked: true,
            source: .arkitTrueDepth,
            trackingConfidence: 1.0,
            headTranslationMeters: newSeatPos
        ))
        XCTAssertLessThan(simd_length(recovered.headTranslationMeters), 0.005, "Returning at a new seat after full ease must re-center uncalibrated baseline")
        for step in 2...15 {
            recovered = filter.filter(AvatarTrackingFrame(
                timestamp: lostStart + 1.0 + Double(step) / 60.0,
                isTracked: true,
                source: .arkitTrueDepth,
                trackingConfidence: 1.0,
                headTranslationMeters: newSeatPos
            ))
        }
        XCTAssertLessThan(simd_length(recovered.headTranslationMeters), 0.002, "New seat must stay centered without 2-3 s clamp pinning")
    }

    @MainActor
    func testDuplicateSensorSamplesAt120HzPreserveFilterStateWhileAdvancingBreathing() {
        let filter = AvatarExpressionFilter()
        var raw = AvatarTrackingFrame(
            timestamp: 2.0,
            isTracked: true,
            source: .arkitTrueDepth,
            trackingConfidence: 1.0,
            headRotation: simd_quatf(angle: 0.25, axis: SIMD3<Float>(0.0, 1.0, 0.0))
        )
        raw[.mouthSmileLeft] = 0.65

        let tick1 = filter.filter(raw, presentationTimestamp: 2.000)
        // Duplicate 60 Hz sensor sample re-evaluated 8.33 ms later on a 120 Hz display tick.
        let tick2 = filter.filter(raw, presentationTimestamp: 2.0083)

        XCTAssertEqual(tick2[.mouthSmileLeft], tick1[.mouthSmileLeft], accuracy: 1e-6, "Duplicate raw timestamp must not re-step One-Euro filter")
        let rotDelta = simd_inverse(tick1.headRotation) * tick2.headRotation
        let angDelta = 2.0 * atan2(simd_length(rotDelta.imag), abs(rotDelta.real))
        XCTAssertEqual(angDelta, 0.0, accuracy: 1e-6)
        XCTAssertNotEqual(tick2.breathPhase, tick1.breathPhase, "Presentation timestamp should still advance breathing smoothly")
    }

    @MainActor
    func testDualDutyGatesAndCaptureInterruptionClearAvatarFrame() {
        // Off-angle head turn (>56°): eye tracking gate rejects it, avatar tracking stays live!
        let offAngle = ARKitFaceEyeProvider.dualDutyTrackingGates(isAnchorTracked: true, isFrontFacing: false)
        XCTAssertFalse(offAngle.eyeTracked, "User's front-facing eye gate must reject off-angle poses")
        XCTAssertTrue(offAngle.avatarTracked, "Avatar path must follow faceAnchor.isTracked independently")

        let frontFacing = ARKitFaceEyeProvider.dualDutyTrackingGates(isAnchorTracked: true, isFrontFacing: true)
        XCTAssertTrue(frontFacing.eyeTracked)
        XCTAssertTrue(frontFacing.avatarTracked)

        let lostAnchor = ARKitFaceEyeProvider.dualDutyTrackingGates(isAnchorTracked: false, isFrontFacing: true)
        XCTAssertFalse(lostAnchor.eyeTracked)
        XCTAssertFalse(lostAnchor.avatarTracked)

        // N4: Confidence curve must be continuous across the 56° (facingDot = 0.55) boundary.
        let confAbove = ARKitFaceEyeProvider.avatarConfidence(facingDot: 0.56)
        let confBelow = ARKitFaceEyeProvider.avatarConfidence(facingDot: 0.54)
        XCTAssertEqual(confAbove - confBelow, 0.02, accuracy: 1e-4, "Confidence must stay continuous across facingDot = 0.55")
        XCTAssertEqual(ARKitFaceEyeProvider.avatarConfidence(facingDot: 0.98), 0.98, accuracy: 1e-4)
        XCTAssertEqual(ARKitFaceEyeProvider.avatarConfidence(facingDot: 0.10), 0.25, accuracy: 1e-4)

        // Capture interruption clears stale live avatar frame so bust never freezes.
        let provider = ARKitFaceEyeProvider()
        provider.setAvatarTrackingFrameForTesting(AvatarTrackingFrame(
            timestamp: 4.0,
            isTracked: true,
            source: .visionLandmarks,
            trackingConfidence: 0.85
        ))
        XCTAssertNotNil(provider.latestAvatarTrackingFrame())
        provider.handleCaptureSessionInterrupted()
        XCTAssertNil(provider.latestAvatarTrackingFrame(), "AVCaptureSession interruption must clear latestAvatarTrackingFrame()")
        XCTAssertEqual(provider.liveDiagnostics.trackingQuality, "Interrupted")
    }

    func testAvatarDemoDriverHasNoPhaseJumpAtTenMinuteBoundary() {
        let driver = AvatarDemoDriver()
        let before = driver.frame(at: 599.99)
        let after = driver.frame(at: 600.01)

        XCTAssertEqual(before[.eyeBlinkLeft], after[.eyeBlinkLeft], accuracy: 0.10, "Blink envelope must be continuous across 600 s")
        XCTAssertEqual(before[.jawOpen], after[.jawOpen], accuracy: 0.10, "Speech envelope must be continuous across 600 s")
        XCTAssertEqual(before[.mouthSmileLeft], after[.mouthSmileLeft], accuracy: 0.05, "Smile wave must be continuous across 600 s")
        let rel = simd_inverse(before.headRotation) * after.headRotation
        let angleDelta = 2.0 * atan2(simd_length(rel.imag), abs(rel.real))
        XCTAssertLessThan(angleDelta, 0.05, "Head rotation must be continuous across 600 s")
    }

    // MARK: - 12. Closed-Mouth MAR Baseline & Bilabial Lip-Seal Suppression Tests

    func testVisionClosedMouthInnerAndOuterMARProduceZeroJawOpenWhileOpenSpeechOpensCrisply() {
        let openLeftEye: [SIMD2<Float>] = [
            SIMD2<Float>(0.25, 0.62), SIMD2<Float>(0.29, 0.64), SIMD2<Float>(0.33, 0.64),
            SIMD2<Float>(0.37, 0.62), SIMD2<Float>(0.33, 0.60), SIMD2<Float>(0.29, 0.60),
        ]
        let openRightEye: [SIMD2<Float>] = [
            SIMD2<Float>(0.63, 0.62), SIMD2<Float>(0.67, 0.64), SIMD2<Float>(0.71, 0.64),
            SIMD2<Float>(0.75, 0.62), SIMD2<Float>(0.71, 0.60), SIMD2<Float>(0.67, 0.60),
        ]

        // 1. Realistic relaxed closed mouth on iPhone Vision at 119° tabletop angle:
        //    outer width = 0.36, inner lip contour height = 0.064 -> inner MAR = 0.178 (inside 0.16..0.19).
        let closedOuterLips: [SIMD2<Float>] = [
            SIMD2<Float>(0.32, 0.28),
            SIMD2<Float>(0.44, 0.34),
            SIMD2<Float>(0.56, 0.34),
            SIMD2<Float>(0.68, 0.28),
            SIMD2<Float>(0.56, 0.218),
            SIMD2<Float>(0.44, 0.218), // outer height = 0.122 -> outer MAR = 0.339
        ]
        let closedInnerLips: [SIMD2<Float>] = [
            SIMD2<Float>(0.36, 0.28),
            SIMD2<Float>(0.45, 0.312),
            SIMD2<Float>(0.55, 0.312),
            SIMD2<Float>(0.64, 0.28),
            SIMD2<Float>(0.55, 0.248),
            SIMD2<Float>(0.45, 0.248), // inner height = 0.064 -> inner MAR = 0.178
        ]

        let closedInnerSnap = VisionLandmarkSnapshot(
            timestamp: 1.0,
            leftEyePoints: openLeftEye,
            rightEyePoints: openRightEye,
            innerLipPoints: closedInnerLips,
            outerLipPoints: closedOuterLips
        )
        let closedInnerFrame = VisionFaceExpressionSynthesizer.synthesizeFrame(from: closedInnerSnap)
        XCTAssertEqual(closedInnerFrame[.jawOpen], 0.0, accuracy: 1e-6, "Closed Vision innerLips (MAR≈0.18) must produce exact jawOpen == 0.0")
        XCTAssertEqual(closedInnerFrame[.mouthClose], 0.25, accuracy: 1e-5, "Closed Vision mouth must assert gentle mouthClose lip seal")
        XCTAssertEqual(closedInnerFrame[.mouthLowerDownLeft], 0.0, accuracy: 1e-6)
        XCTAssertEqual(closedInnerFrame[.mouthLowerDownRight], 0.0, accuracy: 1e-6)
        XCTAssertEqual(closedInnerFrame[.mouthUpperUpLeft], 0.0, accuracy: 1e-6)
        XCTAssertEqual(closedInnerFrame[.mouthUpperUpRight], 0.0, accuracy: 1e-6)

        // 2. Closed Vision outerLips-only fallback (outer MAR = 0.339 < 0.38 baseline) -> exact jawOpen == 0.0!
        let closedOuterOnlySnap = VisionLandmarkSnapshot(
            timestamp: 1.1,
            leftEyePoints: openLeftEye,
            rightEyePoints: openRightEye,
            innerLipPoints: [],
            outerLipPoints: closedOuterLips
        )
        let closedOuterFrame = VisionFaceExpressionSynthesizer.synthesizeFrame(from: closedOuterOnlySnap)
        XCTAssertEqual(closedOuterFrame[.jawOpen], 0.0, accuracy: 1e-6, "Closed Vision outerLips (MAR≈0.34) must produce exact jawOpen == 0.0")
        XCTAssertEqual(closedOuterFrame[.mouthClose], 0.25, accuracy: 1e-5)

        // 3. Genuinely open Vision innerLips (inner height = 0.16, outer width = 0.36 -> MAR = 0.444):
        //    (0.444 - 0.20) / 0.32 = 0.764 > 0.65!
        let wideOpenInnerLips: [SIMD2<Float>] = [
            SIMD2<Float>(0.36, 0.28),
            SIMD2<Float>(0.45, 0.36),
            SIMD2<Float>(0.55, 0.36),
            SIMD2<Float>(0.64, 0.28),
            SIMD2<Float>(0.55, 0.20),
            SIMD2<Float>(0.45, 0.20),
        ]
        let openSnap = VisionLandmarkSnapshot(
            timestamp: 1.2,
            leftEyePoints: openLeftEye,
            rightEyePoints: openRightEye,
            innerLipPoints: wideOpenInnerLips,
            outerLipPoints: closedOuterLips
        )
        let openFrame = VisionFaceExpressionSynthesizer.synthesizeFrame(from: openSnap)
        XCTAssertGreaterThan(openFrame[.jawOpen], 0.65, "Open Vision innerLips (MAR≈0.44) must open jawOpen > 0.65")
        XCTAssertEqual(openFrame[.mouthClose], 0.0, accuracy: 1e-6)
    }

    @MainActor
    func testExpressionFilterRestingJawDeadzoneBilabialLipSealAndFullYawnRange() {
        // Pure helper unit assertions
        XCTAssertEqual(
            AvatarExpressionFilter.gatedJawOpen(rawJawOpen: 0.06, mouthClose: 0.0, mouthPressLeft: 0.0, mouthPressRight: 0.0),
            0.0,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            AvatarExpressionFilter.gatedJawOpen(rawJawOpen: 0.18, mouthClose: 0.28, mouthPressLeft: 0.0, mouthPressRight: 0.0),
            0.0,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            AvatarExpressionFilter.gatedJawOpen(rawJawOpen: 0.16, mouthClose: 0.0, mouthPressLeft: 0.30, mouthPressRight: 0.30),
            0.0,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            AvatarExpressionFilter.gatedJawOpen(rawJawOpen: 1.0, mouthClose: 0.0, mouthPressLeft: 0.0, mouthPressRight: 0.0),
            1.0,
            accuracy: 1e-6
        )

        // End-to-end inside AvatarExpressionFilter
        let filter = AvatarExpressionFilter()

        // 1. Resting ARKit closed-mouth noise (`jawOpen = 0.06`, stray lip noise `0.05`) -> exact 0.0!
        var restingNoise = AvatarTrackingFrame(timestamp: 1.0, isTracked: true, source: .arkitTrueDepth, trackingConfidence: 1.0)
        restingNoise[.jawOpen] = 0.06
        restingNoise[.mouthLowerDownLeft] = 0.05
        restingNoise[.mouthLowerDownRight] = 0.05
        restingNoise[.mouthUpperUpLeft] = 0.04
        restingNoise[.mouthUpperUpRight] = 0.04
        let outResting = filter.filter(restingNoise)
        XCTAssertFalse(restingNoise.isExpressionFiltered, "Raw frames must default isExpressionFiltered to false")
        XCTAssertTrue(outResting.isExpressionFiltered, "AvatarExpressionFilter output must set isExpressionFiltered to true")
        XCTAssertEqual(outResting[.jawOpen], 0.0, accuracy: 1e-6, "Resting jawOpen noise (0.06) must gate cleanly to 0.0")
        XCTAssertEqual(outResting[.mouthLowerDownLeft], 0.0, accuracy: 1e-6, "Stray closed-mouth lower lip noise must gate to 0.0")
        XCTAssertEqual(outResting[.mouthUpperUpLeft], 0.0, accuracy: 1e-6, "Stray closed-mouth upper lip noise must gate to 0.0")

        // 2. Sealed lips with ARKit jaw deflection (`jawOpen = 0.18, mouthClose = 0.28`) -> exact 0.0!
        var bilabial = AvatarTrackingFrame(timestamp: 1.016, isTracked: true, source: .arkitTrueDepth, trackingConfidence: 1.0)
        bilabial[.jawOpen] = 0.18
        bilabial[.mouthClose] = 0.28
        let outBilabial = filter.filter(bilabial)
        XCTAssertTrue(outBilabial.isExpressionFiltered)
        XCTAssertEqual(outBilabial[.jawOpen], 0.0, accuracy: 1e-6, "Bilabial mouthClose (0.28) must suppress jawOpen (0.18) to 0.0")

        // 3. Normal speech (`jawOpen = 0.30, mouthClose = 0.15`) stays open (>= 0.10) without being crushed!
        var speech = AvatarTrackingFrame(timestamp: 1.032, isTracked: true, source: .arkitTrueDepth, trackingConfidence: 1.0)
        speech[.jawOpen] = 0.30
        speech[.mouthClose] = 0.15
        var lastSpeechJaw: Float = 0.0
        for step in 1...25 {
            speech.timestamp = 1.032 + Double(step) / 60.0
            let outSpeech = filter.filter(speech)
            XCTAssertTrue(outSpeech.isExpressionFiltered)
            lastSpeechJaw = outSpeech[.jawOpen]
        }
        XCTAssertGreaterThanOrEqual(lastSpeechJaw, 0.10, "Active speech (jawOpen=0.30, mouthClose=0.15) must remain open")

        // 4. Wide-open yawn (`jawOpen = 1.0, mouthClose = 0.0`) still converges cleanly to 1.0!
        var yawn = AvatarTrackingFrame(timestamp: 1.500, isTracked: true, source: .arkitTrueDepth, trackingConfidence: 1.0)
        yawn[.jawOpen] = 1.0
        var lastYawn: Float = 0.0
        for step in 1...30 {
            yawn.timestamp = 1.500 + Double(step) / 60.0
            lastYawn = filter.filter(yawn)[.jawOpen]
        }
        XCTAssertGreaterThan(lastYawn, 0.96, "Wide-open mouth must still reach ~1.0 despite closed-mouth deadzone")
    }
}
