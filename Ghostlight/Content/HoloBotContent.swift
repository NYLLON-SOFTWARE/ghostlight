import Foundation
import Metal
import simd

/// Built-in 70.4 mm-tall (at 1.0× zoom) articulated ceramic-white & electric cobalt-blue 3D astromech droid
/// (`id = "holo-droid"`) whose rotated XZ bounding radius stays strictly clear of the crease across every
/// rotation angle `0°...360°` and every `stageScale ∈ [0.55, 1.45]`.
@MainActor
final class HoloBotContent: StageContent {
    static let heroBaseScale: Float = 1.10
    /// Conservative local XZ bounding radius (meters) covering feet, legs, rotated dome AABB, and waving arm.
    private static let baseBoundingRadiusXZ: Float = 0.0252

    let id: String = "holo-droid"
    let title: String = "Holo Droid"
    let rootNode: StageNode = StageNode(name: "HoloDroidRoot", castsShadow: false, receivesReflection: false)

    /// Interactive zoom (`0.55...1.45`) and 360° turntable angle (radians) synced from `AppState`.
    var stageScale: Float = 1.0
    var turntableAngle: Float = 0.0

    private(set) var glowCenterStageXZ: SIMD2<Float> = SIMD2<Float>(0, 0.0305)
    var glowRadiusMeters: Float { 0.044 * min(max(stageScale, 0.55), 1.45) }
    let accentColor: SIMD3<Float> = SIMD3<Float>(0.15, 0.48, 1.0)

    private var stagePivotZ: Float = 0.0305
    private var builtFloorDepth: Float = -1

    // Scene Graph Hierarchy (planted strictly at y = 0, rising to exact 64 mm total height)
    private let turntableNode = StageNode(name: "DroidTurntablePivot", castsShadow: false, receivesReflection: false)
    private let legsAndFeetNode = StageNode(name: "DroidLegsAndFeet", castsShadow: true, receivesReflection: true, passTag: .opaque)
    private let torsoCylinderNode = StageNode(name: "DroidTorsoCylinder", castsShadow: true, receivesReflection: true, passTag: .opaque)
    private let torsoDetailsNode = StageNode(name: "DroidTorsoDetails", castsShadow: true, receivesReflection: true, passTag: .opaque)
    private let headPivotNode = StageNode(name: "DroidHeadPivot", castsShadow: false, receivesReflection: false)
    private let domeMeshNode = StageNode(name: "DroidDome", castsShadow: true, receivesReflection: true, passTag: .opaque)
    private let domeDetailsNode = StageNode(name: "DroidDomeDetails", castsShadow: true, receivesReflection: true, passTag: .opaque)
    private let eyeLensNode = StageNode(name: "DroidRedHoloEye", castsShadow: false, receivesReflection: false, passTag: .opaque)
    private let armPivotNode = StageNode(name: "DroidManipulatorArmPivot", castsShadow: false, receivesReflection: false)
    private let armMeshNode = StageNode(name: "DroidManipulatorArm", castsShadow: true, receivesReflection: true, passTag: .opaque)
    private let motesNode = StageNode(name: "DroidMotes", isVisible: false, castsShadow: false, receivesReflection: false, passTag: .mote)

    init() {
        headPivotNode.children = [domeMeshNode, domeDetailsNode, eyeLensNode]
        headPivotNode.localTransform = Self.translationMatrix(SIMD3<Float>(0, 0.0445, 0))

        armPivotNode.children = [armMeshNode]
        armPivotNode.localTransform = Self.translationMatrix(SIMD3<Float>(0.0100, 0.0315, 0.0108))

        turntableNode.children = [
            legsAndFeetNode,
            torsoCylinderNode,
            torsoDetailsNode,
            headPivotNode,
            armPivotNode
        ]
        turntableNode.localTransform = Self.translationMatrix(SIMD3<Float>(0, 0, stagePivotZ))

        rootNode.children = [turntableNode, motesNode]
    }

    func rebuildGeometryIfNeeded(device: MTLDevice, geometry: FoldedStageGeometry) {
        if legsAndFeetNode.mesh == nil || abs(builtFloorDepth - geometry.floorDepthMeters) >= 1e-5 {
            builtFloorDepth = geometry.floorDepthMeters
            if legsAndFeetNode.mesh == nil {
                buildLegsAndFeet(device: device)
                buildTorso(device: device)
                buildDomeHead(device: device)
                buildManipulatorArm(device: device)
            }
            if motesNode.mesh == nil {
                motesNode.mesh = ProceduralPrimitives.makeMotes(device: device, count: 48, seed: 222)
            }
        }

        applyTurntableTransform(floorDepth: geometry.floorDepthMeters)
    }

    func update(
        time: Float,
        dt: Float,
        geometry: FoldedStageGeometry,
        calibration: CalibrationSettings,
        look: StageLook
    ) {
        _ = dt
        _ = calibration
        applyTurntableTransform(floorDepth: geometry.floorDepthMeters)

        motesNode.isVisible = (look == .hologram)

        // Gentle inquisitive head turn (±22°) with subtle dual-harmonic cadence
        let headYaw = sin(time * 0.95) * 0.34 + sin(time * 2.15 + 0.6) * 0.07
        headPivotNode.localTransform = Self.translationMatrix(SIMD3<Float>(0, 0.0445, 0))
            * Self.rotationYMatrix(headYaw)

        // Subtle friendly manipulator arm wave
        let armPitch = -0.32 + sin(time * 2.8) * 0.24
        let armYaw = 0.16 + cos(time * 1.4) * 0.10
        armPivotNode.localTransform = Self.translationMatrix(SIMD3<Float>(0.0100, 0.0315, 0.0108))
            * Self.rotationYMatrix(armYaw)
            * Self.rotationXMatrix(armPitch)
    }

    func handleFloorDrag(_ context: StageInteractionContext) -> Bool {
        _ = context
        return false
    }

    private func applyTurntableTransform(floorDepth: Float) {
        let desiredScale = min(max(stageScale, 0.55), 1.45) * Self.heroBaseScale
        let clearanceMargin: Float = 0.0028
        let maxSafeRadius = max(0.018, (floorDepth - clearanceMargin * 2.0) * 0.5)
        let maxUniformScale = max(0.55, maxSafeRadius / Self.baseBoundingRadiusXZ)
        let effectiveScale = min(desiredScale, maxUniformScale)
        let scaledRadius = Self.baseBoundingRadiusXZ * effectiveScale

        let minSafePivotZ = scaledRadius + clearanceMargin
        let maxSafePivotZ = max(minSafePivotZ, floorDepth - scaledRadius - clearanceMargin)
        stagePivotZ = min(max(0.023, minSafePivotZ), maxSafePivotZ)
        glowCenterStageXZ = SIMD2<Float>(0, stagePivotZ)

        turntableNode.localTransform = Self.translationMatrix(SIMD3<Float>(0, 0, stagePivotZ))
            * Self.rotationYMatrix(turntableAngle)
            * Self.scaleMatrix(SIMD3<Float>(repeating: effectiveScale))
    }

    // MARK: - Sculpted 3D Parts (Ceramic White + Electric Cobalt Blue + Metallic Silver + Red Lens)

    private func buildLegsAndFeet(device: MTLDevice) {
        var vertices: [StageVertex] = []
        var indices: [UInt32] = []

        let whiteFront = SIMD4<Float>(0.96, 0.97, 0.99, 1.0)
        let whiteSide = SIMD4<Float>(0.76, 0.81, 0.88, 1.0)
        let whiteTop = SIMD4<Float>(0.99, 0.99, 1.00, 1.0)

        let cobaltFront = SIMD4<Float>(0.13, 0.39, 1.00, 1.0)
        let cobaltSide = SIMD4<Float>(0.08, 0.25, 0.78, 1.0)
        let cobaltTop = SIMD4<Float>(0.34, 0.62, 1.00, 1.0)

        let graphiteFront = SIMD4<Float>(0.24, 0.28, 0.35, 1.0)
        let graphiteSide = SIMD4<Float>(0.16, 0.19, 0.25, 1.0)
        let graphiteTop = SIMD4<Float>(0.34, 0.39, 0.46, 1.0)

        // Left & right side legs + planted feet (strictly grounded at y = 0.0)
        for signX: Float in [-1.0, 1.0] {
            let legX = signX * 0.0175

            // Broad planted foot base (y = 0.000 -> 0.0042 m, 9.5 mm W × 20 mm D)
            Self.appendBox(
                center: SIMD3<Float>(legX, 0.0021, 0.0005),
                size: SIMD3<Float>(0.0095, 0.0042, 0.020),
                front: whiteFront, side: whiteSide, top: whiteTop,
                vertices: &vertices, indices: &indices
            )
            // Tapered upper foot wedge (y = 0.0042 -> 0.0076 m)
            Self.appendBox(
                center: SIMD3<Float>(legX, 0.0059, 0.000),
                size: SIMD3<Float>(0.0080, 0.0034, 0.0145),
                front: whiteFront, side: whiteSide, top: whiteTop,
                vertices: &vertices, indices: &indices
            )
            // Cobalt-blue toe trim plate & graphite ankle joint
            Self.appendBox(
                center: SIMD3<Float>(legX, 0.0026, 0.0102),
                size: SIMD3<Float>(0.0068, 0.0026, 0.0014),
                front: cobaltFront, side: cobaltSide, top: cobaltTop,
                vertices: &vertices, indices: &indices
            )
            Self.appendBox(
                center: SIMD3<Float>(legX, 0.0092, 0.0),
                size: SIMD3<Float>(0.0052, 0.0034, 0.0075),
                front: graphiteFront, side: graphiteSide, top: graphiteTop,
                vertices: &vertices, indices: &indices
            )
            // Tall beveled ceramic-white leg column (y = 0.0105 -> 0.0415 m)
            Self.appendBox(
                center: SIMD3<Float>(legX, 0.0260, 0.0),
                size: SIMD3<Float>(0.0072, 0.0310, 0.0105),
                front: whiteFront, side: whiteSide, top: whiteTop,
                vertices: &vertices, indices: &indices
            )
            // Cobalt-blue recessed vertical leg stripe on outer face
            Self.appendBox(
                center: SIMD3<Float>(legX + signX * 0.0035, 0.0255, 0.0),
                size: SIMD3<Float>(0.0010, 0.0220, 0.0042),
                front: cobaltFront, side: cobaltFront, top: cobaltTop,
                vertices: &vertices, indices: &indices
            )
            // Shoulder hub cap connecting leg cleanly to torso (y = 0.035 -> 0.043 m)
            Self.appendBox(
                center: SIMD3<Float>(legX - signX * 0.0018, 0.0385, 0.0),
                size: SIMD3<Float>(0.0076, 0.0092, 0.0118),
                front: whiteFront, side: whiteSide, top: whiteTop,
                vertices: &vertices, indices: &indices
            )
            // Cobalt-blue shoulder medallion
            Self.appendBox(
                center: SIMD3<Float>(legX + signX * 0.0026, 0.0388, 0.0),
                size: SIMD3<Float>(0.0016, 0.0056, 0.0064),
                front: cobaltFront, side: cobaltFront, top: cobaltTop,
                vertices: &vertices, indices: &indices
            )
        }

        // Center stabilizer foot planted at y = 0.0 (front stance support)
        Self.appendBox(
            center: SIMD3<Float>(0, 0.0020, 0.0060),
            size: SIMD3<Float>(0.0105, 0.0040, 0.0115),
            front: whiteFront, side: whiteSide, top: whiteTop,
            vertices: &vertices, indices: &indices
        )
        Self.appendBox(
            center: SIMD3<Float>(0, 0.0068, 0.0030),
            size: SIMD3<Float>(0.0078, 0.0056, 0.0078),
            front: graphiteFront, side: graphiteSide, top: graphiteTop,
            vertices: &vertices, indices: &indices
        )

        var mat = StageMaterial()
        mat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        mat.metallic = 0.14
        mat.roughness = 0.26
        mat.usesVertexColor = true
        mat.hologramTint = accentColor

        legsAndFeetNode.mesh = ProceduralPrimitives.makeMesh(
            device: device,
            vertices: vertices,
            indices: indices,
            primitiveType: .triangle,
            material: mat
        )
    }

    private func buildTorso(device: MTLDevice) {
        // Main satin ceramic-white cylindrical body (y = 0.011 -> 0.0445 m, radius = 14.4 mm)
        var bodyMat = StageMaterial()
        bodyMat.baseColor = SIMD4<Float>(0.96, 0.97, 0.99, 1.0)
        bodyMat.metallic = 0.12
        bodyMat.roughness = 0.24
        bodyMat.hologramTint = accentColor

        torsoCylinderNode.mesh = ProceduralPrimitives.makeCylinder(
            device: device,
            radius: 0.0144,
            height: 0.0335,
            segments: 28,
            material: bodyMat,
            pivotAtBottom: true
        )
        torsoCylinderNode.localTransform = Self.translationMatrix(SIMD3<Float>(0, 0.0110, 0))

        // Vivid electric cobalt-blue chest vents, utility strips, silver neck collar, and dark sensor ports
        var verts: [StageVertex] = []
        var inds: [UInt32] = []

        let cobaltFront = SIMD4<Float>(0.13, 0.39, 1.00, 1.0)
        let cobaltSide = SIMD4<Float>(0.08, 0.24, 0.78, 1.0)
        let cobaltTop = SIMD4<Float>(0.34, 0.62, 1.00, 1.0)

        let silverFront = SIMD4<Float>(0.82, 0.86, 0.92, 1.0)
        let silverSide = SIMD4<Float>(0.62, 0.68, 0.76, 1.0)
        let silverTop = SIMD4<Float>(0.92, 0.95, 0.99, 1.0)

        let darkPort = SIMD4<Float>(0.12, 0.15, 0.20, 1.0)

        // Two iconic horizontal cobalt-blue chest louvers
        Self.appendBox(
            center: SIMD3<Float>(0, 0.0385, 0.0142),
            size: SIMD3<Float>(0.0138, 0.0024, 0.0022),
            front: cobaltFront, side: cobaltSide, top: cobaltTop,
            vertices: &verts, indices: &inds
        )
        Self.appendBox(
            center: SIMD3<Float>(0, 0.0350, 0.0143),
            size: SIMD3<Float>(0.0138, 0.0024, 0.0022),
            front: cobaltFront, side: cobaltSide, top: cobaltTop,
            vertices: &verts, indices: &inds
        )
        // Center vertical cobalt-blue utility column + recessed port bays
        Self.appendBox(
            center: SIMD3<Float>(0, 0.0255, 0.0143),
            size: SIMD3<Float>(0.0054, 0.0128, 0.0018),
            front: cobaltFront, side: cobaltSide, top: cobaltTop,
            vertices: &verts, indices: &inds
        )
        Self.appendBox(
            center: SIMD3<Float>(-0.0068, 0.0270, 0.0132),
            size: SIMD3<Float>(0.0038, 0.0085, 0.0018),
            front: silverFront, side: silverSide, top: silverTop,
            vertices: &verts, indices: &inds
        )
        Self.appendBox(
            center: SIMD3<Float>(0.0068, 0.0270, 0.0132),
            size: SIMD3<Float>(0.0038, 0.0085, 0.0018),
            front: silverFront, side: silverSide, top: silverTop,
            vertices: &verts, indices: &inds
        )
        // Lower belly exhaust vent + brushed silver lower skirt ring
        Self.appendBox(
            center: SIMD3<Float>(0, 0.0160, 0.0139),
            size: SIMD3<Float>(0.0092, 0.0042, 0.0020),
            front: darkPort, side: darkPort, top: silverTop,
            vertices: &verts, indices: &inds
        )
        // Back cobalt panel so spinning 360° looks detailed from every angle
        Self.appendBox(
            center: SIMD3<Float>(0, 0.0280, -0.0142),
            size: SIMD3<Float>(0.0120, 0.0180, 0.0018),
            front: cobaltFront, side: cobaltSide, top: cobaltTop,
            vertices: &verts, indices: &inds
        )
        Self.appendBox(
            center: SIMD3<Float>(0, 0.0280, -0.0148),
            size: SIMD3<Float>(0.0072, 0.0090, 0.0014),
            front: silverFront, side: silverSide, top: silverTop,
            vertices: &verts, indices: &inds
        )

        var detailMat = StageMaterial()
        detailMat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        detailMat.metallic = 0.24
        detailMat.roughness = 0.25
        detailMat.usesVertexColor = true
        detailMat.hologramTint = accentColor

        torsoDetailsNode.mesh = ProceduralPrimitives.makeMesh(
            device: device,
            vertices: verts,
            indices: inds,
            primitiveType: .triangle,
            material: detailMat
        )
    }

    private func buildDomeHead(device: MTLDevice) {
        // Painted ceramic-white & electric cobalt-blue astromech dome (radius = 14.8 mm, rising y = 0 -> 14.8 mm local)
        let radius: Float = 0.0148
        let rings = 14
        let segments = 28

        let domeSilver = SIMD4<Float>(0.88, 0.91, 0.96, 1.0)
        let domeWhite = SIMD4<Float>(0.96, 0.97, 0.99, 1.0)
        let domeCobalt = SIMD4<Float>(0.13, 0.39, 1.00, 1.0)
        let domeNavy = SIMD4<Float>(0.08, 0.24, 0.72, 1.0)

        var vertices: [StageVertex] = []
        var indices: [UInt32] = []

        for r in 0...rings {
            let v = Float(r) / Float(rings)
            // phi = 0 at apex (+Y), pi/2 at equator (y = 0)
            let phi = v * (Float.pi * 0.5)
            let sinPhi = sin(phi)
            let cosPhi = cos(phi)

            for s in 0...segments {
                let u = Float(s) / Float(segments)
                let theta = u * Float.pi * 2.0
                let cosT = cos(theta)
                let sinT = sin(theta)

                let nx = sinPhi * cosT
                let ny = cosPhi
                let nz = sinPhi * sinT
                let normal = SIMD3<Float>(nx, ny, nz)
                let tangent = SIMD4<Float>(-sinT, 0, cosT, 1)

                // Paint iconic cobalt-blue crown ring, front visor band, and segmented equatorial squares
                let color: SIMD4<Float>
                if v < 0.22 {
                    color = domeCobalt
                } else if v > 0.76 && v < 0.92 {
                    let bandSlot = Int(floor(u * 12.0))
                    color = (bandSlot % 2 == 0) ? domeCobalt : domeSilver
                } else if v >= 0.92 {
                    color = domeNavy
                } else if v > 0.35 && v < 0.68 && nz > 0.72 && abs(nx) < 0.42 {
                    color = domeCobalt
                } else {
                    color = (v < 0.50) ? domeWhite : domeSilver
                }

                vertices.append(StageVertex(
                    position: normal * radius,
                    normal: normal,
                    tangent: tangent,
                    uv0: SIMD2<Float>(u, v),
                    color: color
                ))
            }
        }

        let stride = segments + 1
        for r in 0..<rings {
            for s in 0..<segments {
                let a = UInt32(r * stride + s)
                let b = UInt32((r + 1) * stride + s)
                let c = UInt32((r + 1) * stride + s + 1)
                let d = UInt32(r * stride + s + 1)
                indices.append(contentsOf: [a, d, b, d, c, b])
            }
        }

        // Watertight bottom cap disk at y = 0 so looking up beneath the 0.4 mm dome overhang never reveals a hollow gap
        let capCenterIdx = UInt32(vertices.count)
        vertices.append(StageVertex(
            position: SIMD3<Float>(0, 0, 0),
            normal: SIMD3<Float>(0, -1, 0),
            tangent: SIMD4<Float>(1, 0, 0, 1),
            uv0: SIMD2<Float>(0.5, 0.5),
            color: domeNavy
        ))
        let capRingStart = UInt32(vertices.count)
        for s in 0...segments {
            let u = Float(s) / Float(segments)
            let theta = u * Float.pi * 2.0
            vertices.append(StageVertex(
                position: SIMD3<Float>(cos(theta) * radius, 0, sin(theta) * radius),
                normal: SIMD3<Float>(0, -1, 0),
                tangent: SIMD4<Float>(1, 0, 0, 1),
                uv0: SIMD2<Float>(0.5 + 0.5 * cos(theta), 0.5 + 0.5 * sin(theta)),
                color: domeNavy
            ))
        }
        for s in 0..<segments {
            indices.append(contentsOf: [capCenterIdx, capRingStart + UInt32(s), capRingStart + UInt32(s + 1)])
        }

        var domeMat = StageMaterial()
        domeMat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        domeMat.metallic = 0.28
        domeMat.roughness = 0.22
        domeMat.usesVertexColor = true
        domeMat.hologramTint = accentColor

        domeMeshNode.mesh = ProceduralPrimitives.makeMesh(
            device: device,
            vertices: vertices,
            indices: indices,
            primitiveType: .triangle,
            material: domeMat
        )

        // Primary dark optic housing + top periscope sensor turret reaching exact 64.0 mm stage height
        // (headPivot is at y = 44.5 mm -> local y = +19.5 mm = 64.0 mm total!)
        var dVerts: [StageVertex] = []
        var dInds: [UInt32] = []

        let cobaltFront = SIMD4<Float>(0.13, 0.39, 1.00, 1.0)
        let cobaltSide = SIMD4<Float>(0.08, 0.24, 0.76, 1.0)
        let cobaltTop = SIMD4<Float>(0.36, 0.64, 1.00, 1.0)
        let blackOptic = SIMD4<Float>(0.07, 0.08, 0.11, 1.0)
        let silverCap = SIMD4<Float>(0.88, 0.91, 0.96, 1.0)

        // Front primary black optical visor bezel
        Self.appendBox(
            center: SIMD3<Float>(0, 0.0074, 0.0132),
            size: SIMD3<Float>(0.0064, 0.0046, 0.0028),
            front: cobaltFront, side: cobaltSide, top: cobaltTop,
            vertices: &dVerts, indices: &dInds
        )
        Self.appendBox(
            center: SIMD3<Float>(0, 0.0074, 0.0145),
            size: SIMD3<Float>(0.0038, 0.0032, 0.0014),
            front: blackOptic, side: blackOptic, top: blackOptic,
            vertices: &dVerts, indices: &dInds
        )
        // Top sensor periscope turret rising cleanly to y_local = 0.0195 m (64.0 mm total stage height)
        Self.appendBox(
            center: SIMD3<Float>(0.0032, 0.0168, -0.0015),
            size: SIMD3<Float>(0.0036, 0.0054, 0.0036),
            front: silverCap, side: cobaltSide, top: cobaltTop,
            vertices: &dVerts, indices: &dInds
        )
        Self.appendBox(
            center: SIMD3<Float>(-0.0040, 0.0156, 0.0020),
            size: SIMD3<Float>(0.0026, 0.0032, 0.0026),
            front: cobaltFront, side: cobaltSide, top: cobaltTop,
            vertices: &dVerts, indices: &dInds
        )

        var detailsMat = StageMaterial()
        detailsMat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        detailsMat.metallic = 0.35
        detailsMat.roughness = 0.22
        detailsMat.usesVertexColor = true
        detailsMat.hologramTint = accentColor

        domeDetailsNode.mesh = ProceduralPrimitives.makeMesh(
            device: device,
            vertices: dVerts,
            indices: dInds,
            primitiveType: .triangle,
            material: detailsMat
        )

        // Glowing ruby-red holographic projector / status eye beside main visor
        var eyeMat = StageMaterial()
        eyeMat.baseColor = SIMD4<Float>(1.0, 0.16, 0.22, 1.0)
        eyeMat.emissive = SIMD3<Float>(1.0, 0.14, 0.20)
        eyeMat.unlit = true
        eyeMat.hologramTint = SIMD3<Float>(1.0, 0.30, 0.36)

        eyeLensNode.mesh = ProceduralPrimitives.makeSphere(
            device: device,
            radius: 0.0015,
            rings: 10,
            segments: 14,
            material: eyeMat
        )
        eyeLensNode.localTransform = Self.translationMatrix(SIMD3<Float>(0.0048, 0.0034, 0.0138))
    }

    private func buildManipulatorArm(device: MTLDevice) {
        var verts: [StageVertex] = []
        var inds: [UInt32] = []

        let silverFront = SIMD4<Float>(0.88, 0.91, 0.96, 1.0)
        let silverSide = SIMD4<Float>(0.64, 0.70, 0.78, 1.0)
        let cobaltTip = SIMD4<Float>(0.16, 0.56, 1.00, 1.0)
        let cyanGlow = SIMD4<Float>(0.36, 0.96, 1.00, 1.0)

        // Extending arm strut along +Z from pivot (compact so full 360° rotated radius matches foot stance)
        Self.appendBox(
            center: SIMD3<Float>(0, 0, 0.0040),
            size: SIMD3<Float>(0.0020, 0.0020, 0.0080),
            front: silverFront, side: silverSide, top: silverFront,
            vertices: &verts, indices: &inds
        )
        // Articulated claw head
        Self.appendBox(
            center: SIMD3<Float>(0, 0.0004, 0.0088),
            size: SIMD3<Float>(0.0032, 0.0028, 0.0024),
            front: cobaltTip, side: cobaltTip, top: cyanGlow,
            vertices: &verts, indices: &inds
        )

        var mat = StageMaterial()
        mat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        mat.metallic = 0.45
        mat.roughness = 0.22
        mat.usesVertexColor = true
        mat.hologramTint = accentColor

        armMeshNode.mesh = ProceduralPrimitives.makeMesh(
            device: device,
            vertices: verts,
            indices: inds,
            primitiveType: .triangle,
            material: mat
        )
    }

    // MARK: - Geometry & Matrix Helpers

    private static func appendBox(
        center: SIMD3<Float>,
        size: SIMD3<Float>,
        front: SIMD4<Float>,
        side: SIMD4<Float>,
        top: SIMD4<Float>,
        vertices: inout [StageVertex],
        indices: inout [UInt32]
    ) {
        let hx = size.x * 0.5
        let hy = size.y * 0.5
        let hz = size.z * 0.5
        let x0 = center.x - hx, x1 = center.x + hx
        let y0 = center.y - hy, y1 = center.y + hy
        let z0 = center.z - hz, z1 = center.z + hz

        let back = SIMD4<Float>(side.x * 0.92, side.y * 0.92, side.z * 0.96, side.w)
        let bottom = SIMD4<Float>(side.x * 0.72, side.y * 0.72, side.z * 0.76, side.w)

        func quad(_ p0: SIMD3<Float>, _ p1: SIMD3<Float>, _ p2: SIMD3<Float>, _ p3: SIMD3<Float>, n: SIMD3<Float>, c: SIMD4<Float>) {
            let base = UInt32(vertices.count)
            vertices.append(StageVertex(position: p0, normal: n, uv0: SIMD2<Float>(0, 1), color: c))
            vertices.append(StageVertex(position: p1, normal: n, uv0: SIMD2<Float>(1, 1), color: c))
            vertices.append(StageVertex(position: p2, normal: n, uv0: SIMD2<Float>(1, 0), color: c))
            vertices.append(StageVertex(position: p3, normal: n, uv0: SIMD2<Float>(0, 0), color: c))
            indices.append(contentsOf: [base, base + 1, base + 2, base, base + 2, base + 3])
        }

        quad(SIMD3(x0, y0, z1), SIMD3(x1, y0, z1), SIMD3(x1, y1, z1), SIMD3(x0, y1, z1), n: SIMD3(0, 0, 1), c: front)
        quad(SIMD3(x1, y0, z0), SIMD3(x0, y0, z0), SIMD3(x0, y1, z0), SIMD3(x1, y1, z0), n: SIMD3(0, 0, -1), c: back)
        quad(SIMD3(x1, y0, z1), SIMD3(x1, y0, z0), SIMD3(x1, y1, z0), SIMD3(x1, y1, z1), n: SIMD3(1, 0, 0), c: side)
        quad(SIMD3(x0, y0, z0), SIMD3(x0, y0, z1), SIMD3(x0, y1, z1), SIMD3(x0, y1, z0), n: SIMD3(-1, 0, 0), c: side)
        quad(SIMD3(x0, y1, z1), SIMD3(x1, y1, z1), SIMD3(x1, y1, z0), SIMD3(x0, y1, z0), n: SIMD3(0, 1, 0), c: top)
        quad(SIMD3(x0, y0, z0), SIMD3(x1, y0, z0), SIMD3(x1, y0, z1), SIMD3(x0, y0, z1), n: SIMD3(0, -1, 0), c: bottom)
    }

    private static func translationMatrix(_ t: SIMD3<Float>) -> simd_float4x4 {
        var m = matrix_identity_float4x4
        m.columns.3 = SIMD4<Float>(t.x, t.y, t.z, 1.0)
        return m
    }

    private static func scaleMatrix(_ s: SIMD3<Float>) -> simd_float4x4 {
        simd_float4x4(diagonal: SIMD4<Float>(s.x, s.y, s.z, 1.0))
    }

    private static func rotationXMatrix(_ radians: Float) -> simd_float4x4 {
        let c = cos(radians)
        let s = sin(radians)
        return simd_float4x4(columns: (
            SIMD4<Float>(1, 0, 0, 0),
            SIMD4<Float>(0, c, s, 0),
            SIMD4<Float>(0, -s, c, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ))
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
}
