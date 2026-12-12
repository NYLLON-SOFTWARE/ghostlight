import CoreGraphics
import simd
import XCTest
@testable import Ghostlight

final class PanelProjectionTests: XCTestCase {
    private let angles: [Float] = [90.0, 119.0, 135.0]
    private let eyePositions: [SIMD3<Float>] = [
        SIMD3<Float>(0.0, 0.23, 0.42),
        SIMD3<Float>(-0.14, 0.30, 0.36),
        SIMD3<Float>(0.18, 0.19, 0.50),
        SIMD3<Float>(0.06, 0.36, 0.28),
    ]

    private func projectToNDC(_ point: SIMD3<Float>, result: PanelProjectionResult) -> SIMD3<Float> {
        let clip = result.viewProjectionMatrix * SIMD4<Float>(point, 1.0)
        return SIMD3<Float>(clip.x / clip.w, clip.y / clip.w, clip.z / clip.w)
    }

    private func expectedMetalDepth(distanceAlongNormal s: Float, near: Float, far: Float) -> Float {
        (far / (far - near)) * (1.0 - near / s)
    }

    /// Runs >= 156 numerical checks across 90°, 119°, and 135° and 4 distinct eye positions
    /// verifying panel corners, shared crease alignment, and Metal clip-space depth.
    func testKooimaCornersCreaseContinuityAndMetalDepthAcrossAnglesAndEyes() {
        var checkCount = 0
        let eps: Float = 1e-4

        for angle in angles {
            var geometry = FoldedStageGeometry()
            geometry.hingeAngleDegrees = angle
            let wall = geometry.wallPanel
            let floor = geometry.floorPanel

            for eye in eyePositions {
                let wallProj = PanelProjection.compute(panel: wall, eyePosition: eye)
                let floorProj = PanelProjection.compute(panel: floor, eyePosition: eye)

                // 1. All 4 corners of both panels map to exact NDC [-1, 1] corners (3*4*2*4*2 = 192 checks).
                let wallCorners: [(SIMD3<Float>, Float, Float)] = [
                    (wall.pa, -1.0, -1.0),
                    (wall.pb, 1.0, -1.0),
                    (wall.pc, -1.0, 1.0),
                    (wall.pd, 1.0, 1.0),
                ]
                for (corner, expectedX, expectedY) in wallCorners {
                    let ndc = projectToNDC(corner, result: wallProj)
                    XCTAssertEqual(ndc.x, expectedX, accuracy: eps, "Wall corner X mismatch at \(angle)°")
                    XCTAssertEqual(ndc.y, expectedY, accuracy: eps, "Wall corner Y mismatch at \(angle)°")
                    checkCount += 2
                }

                let floorCorners: [(SIMD3<Float>, Float, Float)] = [
                    (floor.pa, -1.0, -1.0),
                    (floor.pb, 1.0, -1.0),
                    (floor.pc, -1.0, 1.0),
                    (floor.pd, 1.0, 1.0),
                ]
                for (corner, expectedX, expectedY) in floorCorners {
                    let ndc = projectToNDC(corner, result: floorProj)
                    XCTAssertEqual(ndc.x, expectedX, accuracy: eps, "Floor corner X mismatch at \(angle)°")
                    XCTAssertEqual(ndc.y, expectedY, accuracy: eps, "Floor corner Y mismatch at \(angle)°")
                    checkCount += 2
                }

                // 2. Shared hinge/crease points project to identical NDC x, y=-1 (wall), y=+1 (floor),
                //    and exact analytic Metal depth (3*4*5*5 = 300 checks).
                let fractions: [Float] = [-0.5, -0.25, 0.0, 0.25, 0.5]
                let expectedWallCreaseDepth = expectedMetalDepth(
                    distanceAlongNormal: wallProj.eyeDistanceToPlane,
                    near: wallProj.nearPlane,
                    far: wallProj.farPlane
                )
                let expectedFloorCreaseDepth = expectedMetalDepth(
                    distanceAlongNormal: floorProj.eyeDistanceToPlane,
                    near: floorProj.nearPlane,
                    far: floorProj.farPlane
                )

                for frac in fractions {
                    let creasePoint = SIMD3<Float>(frac * geometry.widthMeters, 0.0, 0.0)
                    let wallNDC = projectToNDC(creasePoint, result: wallProj)
                    let floorNDC = projectToNDC(creasePoint, result: floorProj)

                    XCTAssertEqual(wallNDC.x, floorNDC.x, accuracy: eps)
                    XCTAssertEqual(wallNDC.y, -1.0, accuracy: eps)
                    XCTAssertEqual(floorNDC.y, 1.0, accuracy: eps)
                    XCTAssertEqual(wallNDC.z, expectedWallCreaseDepth, accuracy: eps)
                    XCTAssertEqual(floorNDC.z, expectedFloorCreaseDepth, accuracy: eps)
                    checkCount += 5
                }

                // 3. Bisector eye verifies identical Metal depth on BOTH panels at the shared crease.
                let bisectorDir = simd_normalize(geometry.wallNormal + geometry.floorNormal)
                let bisectorEye = SIMD3<Float>(0.02, 0.0, 0.0) + bisectorDir * 0.45
                let biWallProj = PanelProjection.compute(panel: wall, eyePosition: bisectorEye)
                let biFloorProj = PanelProjection.compute(panel: floor, eyePosition: bisectorEye)
                let creaseCenter = SIMD3<Float>(0.015, 0.0, 0.0)
                let biWallNDC = projectToNDC(creaseCenter, result: biWallProj)
                let biFloorNDC = projectToNDC(creaseCenter, result: biFloorProj)
                XCTAssertEqual(biWallNDC.x, biFloorNDC.x, accuracy: eps)
                XCTAssertEqual(biWallNDC.z, biFloorNDC.z, accuracy: eps)
                checkCount += 2
            }
        }

        XCTAssertGreaterThanOrEqual(checkCount, 156)
    }

    func testMetalDepthNearFarAndPopOutVisibilityBetweenEyeAndGlass() {
        let near = PanelProjection.defaultNearPlane // 0.01 m
        let far = PanelProjection.defaultFarPlane   // 4.0 m
        let eps: Float = 1e-4

        for angle in angles {
            var geometry = FoldedStageGeometry()
            geometry.hingeAngleDegrees = angle

            for eye in eyePositions {
                for panel in [geometry.wallPanel, geometry.floorPanel] {
                    let proj = PanelProjection.compute(panel: panel, eyePosition: eye, near: near, far: far)
                    let vn = panel.normal
                    let d = proj.eyeDistanceToPlane

                    // Point at exact near plane (eye - vn * near) -> z_ndc == 0.0
                    let nearPoint = eye - vn * near
                    let nearNDC = projectToNDC(nearPoint, result: proj)
                    XCTAssertEqual(nearNDC.z, 0.0, accuracy: eps)

                    // Point at exact far plane (eye - vn * far) -> z_ndc == 1.0
                    let farPoint = eye - vn * far
                    let farNDC = projectToNDC(farPoint, result: proj)
                    XCTAssertEqual(farNDC.z, 1.0, accuracy: eps)

                    // Points strictly between eye and glass (0.02 m to d - 0.02 m) must be visible: z_ndc ∈ (0, 1).
                    let minPopDist: Float = 0.02
                    let maxPopDist: Float = max(d - 0.02, minPopDist + 0.01)
                    let testDists: [Float] = [
                        minPopDist,
                        0.5 * (minPopDist + maxPopDist),
                        maxPopDist,
                    ]
                    var previousDepth: Float = 0.0
                    for dist in testDists where dist < d {
                        let popPoint = eye - vn * dist
                        let popNDC = projectToNDC(popPoint, result: proj)
                        XCTAssertGreaterThan(popNDC.z, 0.0)
                        XCTAssertLessThan(popNDC.z, 1.0)
                        XCTAssertGreaterThan(popNDC.z, previousDepth)
                        previousDepth = popNDC.z
                    }
                }
            }
        }
    }

    func testCameraToStageRigidRotationWithHingeAngleAndRadialRayScaling() {
        let calibration = CalibrationSettings()

        var geom90 = FoldedStageGeometry()
        geom90.hingeAngleDegrees = 90.0
        geom90.cameraPatchNormalizedCenter = SIMD2<Float>(0.5, 0.05)

        let transform90 = geom90.cameraToStageTransform(calibration: calibration)

        for targetAngle in [Float(119.0), Float(135.0), Float(150.0)] {
            var geomTarget = geom90
            geomTarget.hingeAngleDegrees = targetAngle
            let transformTarget = geomTarget.cameraToStageTransform(calibration: calibration)

            // Rotating from 90° to targetAngle around +X by delta = (90° - targetAngle) in radians
            // maps wallUp(90°)=(0,1,0) -> (0, sin(target), cos(target)) and wallNormal(90°)=(0,0,1) -> (0, -cos(target), sin(target)).
            let deltaRad = (90.0 - targetAngle) * (.pi / 180.0)
            let c = cos(deltaRad)
            let s = sin(deltaRad)
            let rotX = simd_float4x4(columns: (
                SIMD4<Float>(1, 0, 0, 0),
                SIMD4<Float>(0, c, s, 0),
                SIMD4<Float>(0, -s, c, 0),
                SIMD4<Float>(0, 0, 0, 1)
            ))

            let expected = rotX * transform90
            for col in 0..<4 {
                XCTAssertEqual(transformTarget[col].x, expected[col].x, accuracy: 1e-4)
                XCTAssertEqual(transformTarget[col].y, expected[col].y, accuracy: 1e-4)
                XCTAssertEqual(transformTarget[col].z, expected[col].z, accuracy: 1e-4)
                XCTAssertEqual(transformTarget[col].w, expected[col].w, accuracy: 1e-4)
            }
        }

        // Radial ray scaling preserves optical ray direction (x/z, y/z); Z-only scaling would not.
        var geom119 = FoldedStageGeometry()
        geom119.hingeAngleDegrees = 119.0

        var calUnit = CalibrationSettings()
        calUnit.radialDepthScale = 1.0
        var calScaled = CalibrationSettings()
        calScaled.radialDepthScale = 1.35

        // Eye in orientation-aligned ARKit camera-view space (-Z toward user, -X = viewer's right, +Y = up).
        let rawEyeInView = SIMD3<Float>(-0.08, 0.05, -0.40)
        let (panelCam1, _) = ARKitFaceEyeProvider.transformCameraViewEyeToStage(
            eyeInCameraViewSpace: rawEyeInView,
            geometry: geom119,
            calibration: calUnit
        )
        let (panelCamScaled, _) = ARKitFaceEyeProvider.transformCameraViewEyeToStage(
            eyeInCameraViewSpace: rawEyeInView,
            geometry: geom119,
            calibration: calScaled
        )

        // Verify diag(-1, +1, -1) sign alignment: viewer right -> +X, viewer up -> +Y, in front -> +Z.
        XCTAssertEqual(panelCam1.x, 0.08, accuracy: 1e-6)
        XCTAssertEqual(panelCam1.y, 0.05, accuracy: 1e-6)
        XCTAssertEqual(panelCam1.z, 0.40, accuracy: 1e-6)

        // Optical ray ratios (x/z, y/z) are preserved exactly by radial scaling.
        XCTAssertEqual(panelCamScaled.x / panelCamScaled.z, panelCam1.x / panelCam1.z, accuracy: 1e-6)
        XCTAssertEqual(panelCamScaled.y / panelCamScaled.z, panelCam1.y / panelCam1.z, accuracy: 1e-6)
        XCTAssertEqual(simd_length(panelCamScaled), simd_length(panelCam1) * 1.35, accuracy: 1e-5)

        // Contrast with Z-only scaling, which distorts optical ray slope.
        let zOnlyScaled = SIMD3<Float>(panelCam1.x, panelCam1.y, panelCam1.z * 1.35)
        XCTAssertNotEqual(
            zOnlyScaled.x / zOnlyScaled.z,
            panelCam1.x / panelCam1.z,
            accuracy: 1e-3
        )
    }

    func testBendRadiusTangentOffsetReducesToSharpHingeAt180AndIsSymmetric() {
        var sharp = FoldedStageGeometry()
        sharp.creaseModel = .sharpHinge
        sharp.curvedBandWidthMeters = 0.008

        var bend = FoldedStageGeometry()
        bend.creaseModel = .bendRadiusTangent
        bend.curvedBandWidthMeters = 0.008

        // At 180° (flat), bendRadiusTangent reduces identically to sharpHinge with zero NaN.
        sharp.hingeAngleDegrees = 180.0
        bend.hingeAngleDegrees = 180.0
        XCTAssertEqual(bend.bendTangentOffsetMeters, 0.0, accuracy: 1e-7)
        XCTAssertEqual(bend.wallPanel, sharp.wallPanel)
        XCTAssertEqual(bend.floorPanel, sharp.floorPanel)

        // Very near 180° (179.99°): small-angle Taylor guard stays finite and tiny.
        bend.hingeAngleDegrees = 179.99
        XCTAssertTrue(bend.bendTangentOffsetMeters.isFinite)
        XCTAssertGreaterThanOrEqual(bend.bendTangentOffsetMeters, 0.0)
        XCTAssertLessThan(bend.bendTangentOffsetMeters, 1e-7)

        // At 90°, 119°, 135°: outward offset is symmetric for wall and floor and preserves panel sizes.
        for angle in angles {
            sharp.hingeAngleDegrees = angle
            bend.hingeAngleDegrees = angle

            let deltaS = bend.bendTangentOffsetMeters
            XCTAssertGreaterThan(deltaS, 0.0)

            let wallCreaseMid = 0.5 * (bend.wallPanel.pa + bend.wallPanel.pb)
            let floorCreaseMid = 0.5 * (bend.floorPanel.pc + bend.floorPanel.pd)
            XCTAssertEqual(simd_length(wallCreaseMid), deltaS, accuracy: 1e-6)
            XCTAssertEqual(simd_length(floorCreaseMid), deltaS, accuracy: 1e-6)
            XCTAssertEqual(simd_length(wallCreaseMid), simd_length(floorCreaseMid), accuracy: 1e-6)

            XCTAssertEqual(bend.wallPanel.width, sharp.wallPanel.width, accuracy: 1e-6)
            XCTAssertEqual(bend.wallPanel.height, sharp.wallPanel.height, accuracy: 1e-6)
            XCTAssertEqual(bend.floorPanel.width, sharp.floorPanel.width, accuracy: 1e-6)
            XCTAssertEqual(bend.floorPanel.height, sharp.floorPanel.height, accuracy: 1e-6)
        }
    }

    func testReservedRegionsUpdateAndPostureEvaluation() {
        var geometry = FoldedStageGeometry()
        geometry.hingeAngleDegrees = 119.0

        let validRegions = ReservedRegionsSnapshot(
            viewBounds: CGRect(x: 0, y: 0, width: 400, height: 800),
            divisionInsetRect: CGRect(x: 0, y: 380, width: 400, height: 40),
            cameraOcclusionInsetRect: CGRect(x: 180, y: 20, width: 40, height: 24),
            allOcclusionInsetRects: [CGRect(x: 180, y: 20, width: 40, height: 24)]
        )
        // Upright at 119°: gravity in upright panel frame ≈ (0, -sin(119°), -cos(119°)) -> (0, -0.875, -0.485).
        geometry.update(regions: validRegions, gravity: SIMD3<Float>(0.0, -0.875, -0.485))
        XCTAssertEqual(geometry.splitFraction, 0.5, accuracy: 1e-4)
        XCTAssertEqual(geometry.posture, .valid)
        XCTAssertNotNil(geometry.cameraPatchNormalizedCenter)
        XCTAssertEqual(geometry.cameraPatchNormalizedCenter?.y ?? -1, 0.04, accuracy: 1e-3)

        // Camera occlusion in bottom half -> reversedCameraOnFloor.
        let reversedRegions = ReservedRegionsSnapshot(
            viewBounds: CGRect(x: 0, y: 0, width: 400, height: 800),
            divisionInsetRect: CGRect(x: 0, y: 380, width: 400, height: 40),
            cameraOcclusionInsetRect: CGRect(x: 180, y: 740, width: 40, height: 24),
            allOcclusionInsetRects: [CGRect(x: 180, y: 740, width: 40, height: 24)]
        )
        geometry.update(regions: reversedRegions, gravity: nil)
        XCTAssertEqual(geometry.posture, .reversedCameraOnFloor)

        // Camera in top half, but gravity indicates camera half is lying flat on the table -> reversedCameraOnFloor.
        geometry.update(regions: validRegions, gravity: SIMD3<Float>(0.0, -0.04, -0.999))
        XCTAssertEqual(geometry.posture, .reversedCameraOnFloor)

        // Hinge angle > 170° -> flatOrUnfolded.
        geometry.hingeAngleDegrees = 175.0
        geometry.update(regions: validRegions, gravity: SIMD3<Float>(0.0, 0.0, -1.0))
        XCTAssertEqual(geometry.posture, .flatOrUnfolded)
    }

    func testSafeStageEnvelopesAndVirtualBackWall() {
        var geometry = FoldedStageGeometry()
        geometry.hingeAngleDegrees = 119.0

        let sculpture = SafeStageEnvelope.sculpture(for: geometry)
        XCTAssertEqual(sculpture.minBounds.y, 0.0, accuracy: 1e-6)
        XCTAssertEqual(sculpture.maxBounds.y, 0.052, accuracy: 1e-5)
        XCTAssertEqual(sculpture.size.x, 0.052, accuracy: 1e-5)
        XCTAssertEqual(sculpture.size.z, 0.052, accuracy: 1e-5)
        XCTAssertEqual(sculpture.center.z, geometry.stagePivot.z, accuracy: 1e-5)

        let stageWide = SafeStageEnvelope.stageWide(for: geometry)
        XCTAssertEqual(stageWide.minBounds.x, -0.044, accuracy: 1e-5)
        XCTAssertEqual(stageWide.maxBounds.x, 0.044, accuracy: 1e-5)
        XCTAssertEqual(stageWide.minBounds.y, 0.0, accuracy: 1e-6)
        XCTAssertEqual(stageWide.maxBounds.y, 0.046, accuracy: 1e-5)
        XCTAssertEqual(stageWide.minBounds.z, 0.010, accuracy: 1e-5)
        XCTAssertEqual(stageWide.maxBounds.z, 0.056, accuracy: 1e-5)

        // Default backWallMode is `.deepRoom` with recessed virtual backdrop at z = -0.08 m.
        XCTAssertEqual(geometry.backWallMode, .deepRoom)
        let deepBack = geometry.virtualBackWallPanel
        XCTAssertEqual(deepBack.pa.z, -0.08, accuracy: 1e-6)
        XCTAssertEqual(deepBack.normal.z, 1.0, accuracy: 1e-6)
        XCTAssertEqual(deepBack.pc.y, geometry.wallHeightMeters, accuracy: 1e-6)

        geometry.backWallMode = .coplanar
        XCTAssertEqual(geometry.virtualBackWallPanel, geometry.wallPanel)

        geometry.backWallMode = .vertical90
        let vBack = geometry.virtualBackWallPanel
        XCTAssertEqual(vBack.normal.x, 0.0, accuracy: 1e-6)
        XCTAssertEqual(vBack.normal.y, 0.0, accuracy: 1e-6)
        XCTAssertEqual(vBack.normal.z, 1.0, accuracy: 1e-6)
        XCTAssertEqual(vBack.pa.z, 0.0, accuracy: 1e-6)
        XCTAssertEqual(vBack.pc.y, geometry.wallHeightMeters, accuracy: 1e-6)
    }

    func testClosedCoverDisplayUsesSafe119PreviewGeometryAndPosture() {
        var reference119 = FoldedStageGeometry()
        reference119.hingeAngleDegrees = 119.0

        var closed = FoldedStageGeometry()
        closed.hingeAngleDegrees = 0.0

        XCTAssertTrue(closed.isClosedCoverDisplay)
        XCTAssertEqual(closed.posture, .closedCoverDisplay)
        XCTAssertEqual(closed.renderHingeAngleDegrees, 119.0, accuracy: 1e-5)
        XCTAssertLessThan(closed.wallUpDirection.z, 0.0, "Closed cover preview wall must lean back away from viewer")
        XCTAssertEqual(closed.wallPanel, reference119.wallPanel)
        XCTAssertEqual(closed.floorPanel, reference119.floorPanel)

        var offsetCal = CalibrationSettings()
        offsetCal.hingeAngleOffsetDegrees = -5.0
        XCTAssertEqual(closed.effectiveHingeAngleDegrees(calibration: offsetCal), 119.0, accuracy: 1e-5)

        // Updating regions/gravity at 0° keeps `.closedCoverDisplay` posture.
        let regions = ReservedRegionsSnapshot(
            viewBounds: CGRect(x: 0, y: 0, width: 400, height: 800),
            divisionInsetRect: nil,
            cameraOcclusionInsetRect: nil,
            allOcclusionInsetRects: []
        )
        closed.update(regions: regions, gravity: SIMD3<Float>(0.0, -0.875, -0.485))
        XCTAssertEqual(closed.posture, .closedCoverDisplay)

        // Angles in [15°, 75°) clamp rendering safely to 75° (never tilting sharply forward at 60°).
        closed.hingeAngleDegrees = 45.0
        XCTAssertFalse(closed.isClosedCoverDisplay)
        XCTAssertEqual(closed.renderHingeAngleDegrees, 75.0, accuracy: 1e-5)
        XCTAssertEqual(closed.effectiveHingeAngleDegrees(calibration: CalibrationSettings()), 75.0, accuracy: 1e-5)
        XCTAssertEqual(closed.posture, .valid)

        // Returning to 119° renders exact live angle and valid posture.
        closed.hingeAngleDegrees = 119.0
        XCTAssertEqual(closed.renderHingeAngleDegrees, 119.0, accuracy: 1e-5)
        XCTAssertEqual(closed.posture, .valid)

        // > 170° remains `.flatOrUnfolded`.
        closed.hingeAngleDegrees = 175.0
        XCTAssertEqual(closed.posture, .flatOrUnfolded)
    }
}
