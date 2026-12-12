import Foundation
import Metal
import simd

/// Build 1 & Build 2 physical verification stage:
/// - 46 mm wireframe calibration cube planted cleanly at `y = 0` near the crease (`z <= 24 mm`) with smooth turntable rotation
/// - Subtle solid inner calibration core (matte studio box in `.solid`, translucent cyan in `.hologram`)
/// - Long 3D stage-space diagonal crossing the crease from `(-0.042, 0.062, -0.018)` to `(+0.042, 0.004, +0.058)` (rigidly fixed)
/// - Exact 50.0 mm physical ruler drawn on `y = 0.0003` floor glass with 5 mm / 10 mm / end ticks (rigidly fixed)
/// - Toggleable 3D floating pencil-tip crosshair at `(0, 0.026, cubePivot.z)` (`calibration.showPencilTarget`)
@MainActor
final class CalibrationCubeContent: StageContent {
    let id: String = "calibration-cube"
    let title: String = "Calibration"
    let rootNode: StageNode = StageNode(name: "CalibrationRoot", castsShadow: false, receivesReflection: false)

    /// Continuous turntable angle (radians) synced from `AppState`, spinning the 3D calibration cube
    /// in place while keeping the 50 mm physical floor ruler and crease-crossing diagonal fixed.
    var turntableAngle: Float = 0.0

    /// World-space bounds of the rotating 46 mm cube turntable assembly (distinct from the crease-crossing diagonal).
    var rotatingCubeWorldBounds: (min: SIMD3<Float>, max: SIMD3<Float>)? {
        cubeTurntableNode.worldBounds()
    }

    private static let cubeEdgeMeters: Float = 0.046
    private static let cubeRotatedRadiusXZ: Float = (0.046 * 0.5) * Float(2.0).squareRoot() // ~32.53 mm

    private(set) var glowCenterStageXZ: SIMD2<Float> = SIMD2<Float>(0, 0.036)
    let glowRadiusMeters: Float = 0.044
    let accentColor: SIMD3<Float> = SIMD3<Float>(0.24, 0.88, 1.0)

    private let cubeTurntableNode = StageNode(
        name: "CubeTurntablePivot",
        castsShadow: false,
        receivesReflection: false
    )
    private let wireframeCubeNode = StageNode(
        name: "WireframeCube46mm",
        castsShadow: false,
        receivesReflection: false,
        passTag: .wireframe
    )
    private let innerCoreNode = StageNode(
        name: "InnerCalibrationCore",
        castsShadow: true,
        receivesReflection: true,
        passTag: .opaque
    )
    private let diagonalLineNode = StageNode(
        name: "CreaseDiagonalLine",
        castsShadow: false,
        receivesReflection: false,
        passTag: .wireframe
    )
    private let diagonalRodNode = StageNode(
        name: "CreaseDiagonalRod",
        castsShadow: true,
        receivesReflection: true,
        passTag: .opaque
    )
    private let rulerNode = StageNode(
        name: "PhysicalRuler50mm",
        castsShadow: false,
        receivesReflection: false,
        passTag: .wireframe
    )
    private let pencilTargetRoot = StageNode(
        name: "PencilTargetRoot",
        isVisible: false,
        castsShadow: false,
        receivesReflection: false
    )
    private let pencilCrosshairNode = StageNode(
        name: "PencilCrosshairLines",
        castsShadow: false,
        receivesReflection: false,
        passTag: .wireframe
    )
    private let pencilCoreOrbNode = StageNode(
        name: "PencilCrosshairOrb",
        castsShadow: false,
        receivesReflection: false,
        passTag: .opaque
    )
    private let motesNode = StageNode(
        name: "CalibrationMotes",
        castsShadow: false,
        receivesReflection: false,
        passTag: .mote
    )

    private var builtFloorDepth: Float = -1
    private var builtPanelScale: Float = -1
    private var cubePivot: SIMD3<Float> = SIMD3<Float>(0, 0, 0.036)

    init() {
        cubeTurntableNode.children = [innerCoreNode, wireframeCubeNode]
        pencilTargetRoot.children = [pencilCrosshairNode, pencilCoreOrbNode]
        rootNode.children = [
            cubeTurntableNode,
            diagonalRodNode,
            diagonalLineNode,
            rulerNode,
            pencilTargetRoot,
            motesNode
        ]
    }

    private static func safeCubePivot(for geometry: FoldedStageGeometry) -> SIMD3<Float> {
        let minSafeZ = cubeRotatedRadiusXZ + 0.003 // >= 3.0 mm clear of crease at 45° worst-case corner
        let maxSafeZ = max(minSafeZ, geometry.floorDepthMeters - minSafeZ)
        let z = min(max(geometry.stagePivot.z, minSafeZ), maxSafeZ)
        return SIMD3<Float>(geometry.stagePivot.x, 0.0, z)
    }

    func rebuildGeometryIfNeeded(device: MTLDevice, geometry: FoldedStageGeometry) {
        let floorD = geometry.floorDepthMeters
        let scale = geometry.panelScale
        let pivot = Self.safeCubePivot(for: geometry)
        cubePivot = pivot
        glowCenterStageXZ = SIMD2<Float>(pivot.x, pivot.z)

        if abs(floorD - builtFloorDepth) >= 1e-5 || abs(scale - builtPanelScale) >= 1e-5 || wireframeCubeNode.mesh == nil {
            builtFloorDepth = floorD
            builtPanelScale = scale

            buildWireframeCube(device: device)
            buildInnerCore(device: device)
            buildCreaseDiagonal(device: device)
            buildPhysicalRuler50mm(device: device, floorDepth: floorD)
            buildPencilTarget(device: device, pivot: pivot)

            if motesNode.mesh == nil {
                motesNode.mesh = ProceduralPrimitives.makeMotes(device: device, count: 48, seed: 119)
            }
        }

        cubeTurntableNode.localTransform = Self.translationMatrix(cubePivot) * Self.rotationYMatrix(turntableAngle)
    }

    func update(
        time: Float,
        dt: Float,
        geometry: FoldedStageGeometry,
        calibration: CalibrationSettings,
        look: StageLook
    ) {
        let pivot = Self.safeCubePivot(for: geometry)
        cubePivot = pivot
        glowCenterStageXZ = SIMD2<Float>(pivot.x, pivot.z)
        cubeTurntableNode.localTransform = Self.translationMatrix(cubePivot) * Self.rotationYMatrix(turntableAngle)

        pencilTargetRoot.isVisible = calibration.showPencilTarget

        if calibration.showPencilTarget {
            let pulse = 1.0 + 0.14 * sin(time * 4.2)
            let center = SIMD3<Float>(0, 0.026, pivot.z)
            pencilCoreOrbNode.localTransform = Self.translationMatrix(center) * Self.scaleMatrix(SIMD3<Float>(repeating: pulse))
        }

        _ = dt
        _ = look
    }

    /// Always return false so flat-floor drags cleanly orbit the Manual viewpoint in Build 1/2.
    func handleFloorDrag(_ context: StageInteractionContext) -> Bool {
        _ = context
        return false
    }

    // MARK: - Geometry Builders

    private func buildWireframeCube(device: MTLDevice) {
        let edge: Float = 0.046 // 46 mm exact calibration cube (centered at local origin inside cubeTurntableNode)
        let half = edge * 0.5
        let y0: Float = 0.0002 // planted cleanly on y = 0 floor plane
        let y1: Float = y0 + edge

        let x0 = -half
        let x1 = half
        let z0 = -half
        let z1 = half

        let c000 = SIMD3<Float>(x0, y0, z0)
        let c100 = SIMD3<Float>(x1, y0, z0)
        let c101 = SIMD3<Float>(x1, y0, z1)
        let c001 = SIMD3<Float>(x0, y0, z1)

        let c010 = SIMD3<Float>(x0, y1, z0)
        let c110 = SIMD3<Float>(x1, y1, z0)
        let c111 = SIMD3<Float>(x1, y1, z1)
        let c011 = SIMD3<Float>(x0, y1, z1)

        let bottomColor = SIMD4<Float>(0.24, 0.90, 1.00, 1.0)
        let topColor = SIMD4<Float>(0.90, 0.97, 1.00, 1.0)
        let pillarColor = SIMD4<Float>(0.34, 0.96, 0.80, 1.0)
        let crossColor = SIMD4<Float>(0.24, 0.82, 0.96, 0.45)

        var segments: [(SIMD3<Float>, SIMD3<Float>, SIMD4<Float>)] = [
            // Bottom face (planted at y = 0)
            (c000, c100, bottomColor),
            (c100, c101, bottomColor),
            (c101, c001, bottomColor),
            (c001, c000, bottomColor),
            // Top face
            (c010, c110, topColor),
            (c110, c111, topColor),
            (c111, c011, topColor),
            (c011, c010, topColor),
            // Vertical edges
            (c000, c010, pillarColor),
            (c100, c110, pillarColor),
            (c101, c111, pillarColor),
            (c001, c011, pillarColor),
            // Subtle floor footprint center cross
            (SIMD3<Float>(-0.007, y0, 0.0), SIMD3<Float>(0.007, y0, 0.0), crossColor),
            (SIMD3<Float>(0.0, y0, -0.007), SIMD3<Float>(0.0, y0, 0.007), crossColor)
        ]

        // Distinct RGB axis triad (14 mm) at front-left floor corner for unambiguous orientation
        let triadOrigin = c001 + SIMD3<Float>(0, 0.0003, 0)
        let triadLen: Float = 0.014
        segments.append((triadOrigin, triadOrigin + SIMD3<Float>(triadLen, 0, 0), SIMD4<Float>(1.0, 0.34, 0.34, 1.0)))
        segments.append((triadOrigin, triadOrigin + SIMD3<Float>(0, triadLen, 0), SIMD4<Float>(0.26, 0.98, 0.56, 1.0)))
        segments.append((triadOrigin, triadOrigin + SIMD3<Float>(0, 0, -triadLen), SIMD4<Float>(0.36, 0.72, 1.0, 1.0)))

        wireframeCubeNode.mesh = ProceduralPrimitives.makeWireframeLines(device: device, segments: segments, unlit: true)
    }

    private func buildInnerCore(device: MTLDevice) {
        var coreMat = StageMaterial()
        coreMat.baseColor = SIMD4<Float>(0.68, 0.76, 0.84, 1.0)
        coreMat.metallic = 0.28
        coreMat.roughness = 0.34
        coreMat.hologramTint = SIMD3<Float>(0.22, 0.92, 1.0)

        innerCoreNode.mesh = ProceduralPrimitives.makeBox(
            device: device,
            size: SIMD3<Float>(0.028, 0.028, 0.028),
            material: coreMat,
            pivotAtBottom: true
        )
        innerCoreNode.localTransform = matrix_identity_float4x4
    }

    private func buildCreaseDiagonal(device: MTLDevice) {
        // Long 3D diagonal crossing the crease cleanly across 90°, 119°, and 135°, lifted high up the upright wall
        let pStart = SIMD3<Float>(-0.042, 0.062, -0.018)
        let pEnd = SIMD3<Float>(0.042, 0.004, 0.058)
        let gold = SIMD4<Float>(1.0, 0.80, 0.24, 1.0)
        let tipWhite = SIMD4<Float>(1.0, 0.98, 0.90, 1.0)

        // Wireframe centerline + small endpoint cross-ticks
        var segments: [(SIMD3<Float>, SIMD3<Float>, SIMD4<Float>)] = [
            (pStart, pEnd, gold)
        ]
        let tick: Float = 0.003
        for p in [pStart, pEnd] {
            segments.append((p - SIMD3<Float>(tick, 0, 0), p + SIMD3<Float>(tick, 0, 0), tipWhite))
            segments.append((p - SIMD3<Float>(0, tick, 0), p + SIMD3<Float>(0, tick, 0), tipWhite))
            segments.append((p - SIMD3<Float>(0, 0, tick), p + SIMD3<Float>(0, 0, tick), tipWhite))
        }
        diagonalLineNode.mesh = ProceduralPrimitives.makeWireframeLines(device: device, segments: segments, unlit: true)

        // Slender solid amber rod so the diagonal also reads cleanly on fixed tripod camera footage
        let delta = pEnd - pStart
        let length = simd_length(delta)
        var rodMat = StageMaterial()
        rodMat.baseColor = SIMD4<Float>(1.0, 0.76, 0.22, 1.0)
        rodMat.metallic = 0.45
        rodMat.roughness = 0.28
        rodMat.emissive = SIMD3<Float>(0.36, 0.24, 0.04)
        rodMat.hologramTint = SIMD3<Float>(1.0, 0.80, 0.30)

        diagonalRodNode.mesh = ProceduralPrimitives.makeCylinder(
            device: device,
            radius: 0.00055,
            height: length,
            segments: 12,
            material: rodMat,
            pivotAtBottom: true
        )
        diagonalRodNode.localTransform = Self.alignYAxisTransform(from: pStart, to: pEnd)
    }

    private func buildPhysicalRuler50mm(device: MTLDevice, floorDepth: Float) {
        let y: Float = 0.0003
        let zRuler: Float = floorDepth * 0.78
        let halfSpan: Float = 0.025 // 50.0 mm exact (-25 mm to +25 mm)

        let mainColor = SIMD4<Float>(0.96, 0.98, 1.0, 1.0)
        let majorColor = SIMD4<Float>(0.30, 0.95, 1.0, 1.0)
        let minorColor = SIMD4<Float>(0.68, 0.80, 0.88, 0.92)
        let endBarColor = SIMD4<Float>(1.0, 0.78, 0.26, 1.0)

        var segments: [(SIMD3<Float>, SIMD3<Float>, SIMD4<Float>)] = [
            // Exact 50.0 mm baseline
            (SIMD3<Float>(-halfSpan, y, zRuler), SIMD3<Float>(halfSpan, y, zRuler), mainColor)
        ]

        // 5 mm and 10 mm tick marks from -25 mm to +25 mm
        for mm in stride(from: -25, through: 25, by: 5) {
            let x = Float(mm) * 0.001
            let isEnd = abs(mm) == 25
            let isMajor = (mm % 10) == 0
            let halfTickZ: Float = isEnd ? 0.0032 : (isMajor ? 0.0024 : 0.0014)
            let col = isEnd ? endBarColor : (isMajor ? majorColor : minorColor)
            segments.append((
                SIMD3<Float>(x, y, zRuler - halfTickZ),
                SIMD3<Float>(x, y, zRuler + halfTickZ),
                col
            ))
        }

        // Fine 1 mm ticks across the central 10 mm (-5 mm...+5 mm) for precision scale checks
        for mm in -4...4 where mm != 0 {
            let x = Float(mm) * 0.001
            segments.append((
                SIMD3<Float>(x, y, zRuler),
                SIMD3<Float>(x, y, zRuler + 0.0010),
                SIMD4<Float>(0.70, 0.82, 0.90, 0.65)
            ))
        }

        rulerNode.mesh = ProceduralPrimitives.makeWireframeLines(device: device, segments: segments, unlit: true)
    }

    private func buildPencilTarget(device: MTLDevice, pivot: SIMD3<Float>) {
        // Floating 26 mm above floor centered at stagePivot XZ
        let c = SIMD3<Float>(0.0, 0.026, pivot.z)
        let arm: Float = 0.0095

        let xCol = SIMD4<Float>(1.0, 0.30, 0.36, 1.0)
        let yCol = SIMD4<Float>(0.24, 1.0, 0.54, 1.0)
        let zCol = SIMD4<Float>(0.24, 0.88, 1.0, 1.0)
        let dropCol = SIMD4<Float>(0.85, 0.92, 1.0, 0.45)

        let segments: [(SIMD3<Float>, SIMD3<Float>, SIMD4<Float>)] = [
            (c - SIMD3<Float>(arm, 0, 0), c + SIMD3<Float>(arm, 0, 0), xCol),
            (c - SIMD3<Float>(0, arm, 0), c + SIMD3<Float>(0, arm, 0), yCol),
            (c - SIMD3<Float>(0, 0, arm), c + SIMD3<Float>(0, 0, arm), zCol),
            // Vertical plumb line down to y = 0 floor anchor
            (SIMD3<Float>(c.x, 0.0003, c.z), c - SIMD3<Float>(0, arm, 0), dropCol)
        ]
        pencilCrosshairNode.mesh = ProceduralPrimitives.makeWireframeLines(device: device, segments: segments, unlit: true)

        var orbMat = StageMaterial()
        orbMat.baseColor = SIMD4<Float>(1.0, 0.96, 0.84, 1.0)
        orbMat.emissive = SIMD3<Float>(1.0, 0.86, 0.40)
        orbMat.unlit = true
        orbMat.hologramTint = SIMD3<Float>(1.0, 0.90, 0.45)

        pencilCoreOrbNode.mesh = ProceduralPrimitives.makeSphere(
            device: device,
            radius: 0.0014,
            rings: 10,
            segments: 14,
            material: orbMat
        )
        pencilCoreOrbNode.localTransform = Self.translationMatrix(c)
    }

    // MARK: - Matrix Helpers

    private static func translationMatrix(_ t: SIMD3<Float>) -> simd_float4x4 {
        var m = matrix_identity_float4x4
        m.columns.3 = SIMD4<Float>(t.x, t.y, t.z, 1.0)
        return m
    }

    private static func scaleMatrix(_ s: SIMD3<Float>) -> simd_float4x4 {
        simd_float4x4(diagonal: SIMD4<Float>(s.x, s.y, s.z, 1.0))
    }

    private static func rotationYMatrix(_ radians: Float) -> simd_float4x4 {
        let c = cos(radians)
        let s = sin(radians)
        return simd_float4x4(columns: (
            SIMD4<Float>(c, 0, -s, 0),
            SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(s, 0, c, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ))
    }

    private static func alignYAxisTransform(from a: SIMD3<Float>, to b: SIMD3<Float>) -> simd_float4x4 {
        let dir = b - a
        let len = simd_length(dir)
        guard len > 1e-6 else { return translationMatrix(a) }
        let yAxis = dir / len
        let ref: SIMD3<Float> = abs(yAxis.y) < 0.95 ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
        let xAxis = simd_normalize(simd_cross(ref, yAxis))
        let zAxis = simd_cross(xAxis, yAxis)
        return simd_float4x4(columns: (
            SIMD4<Float>(xAxis.x, xAxis.y, xAxis.z, 0),
            SIMD4<Float>(yAxis.x, yAxis.y, yAxis.z, 0),
            SIMD4<Float>(zAxis.x, zAxis.y, zAxis.z, 0),
            SIMD4<Float>(a.x, a.y, a.z, 1)
        ))
    }
}
