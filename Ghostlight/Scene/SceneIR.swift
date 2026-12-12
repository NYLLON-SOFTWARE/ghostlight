import CoreGraphics
import CoreText
import Foundation
import Metal
import UIKit
import simd

// MARK: - Core Stage Enums & Interaction

enum StageLook: String, CaseIterable, Codable, Sendable {
    case solid
    case hologram

    var displayName: String {
        switch self {
        case .solid: return "Solid"
        case .hologram: return "Hologram"
        }
    }
}

enum StagePassTag: Sendable {
    case stageGrid
    case opaque
    case translucent
    case avatarTransmission
    case wireframe
    case billboard
    case mote
}

enum DragPhase: Sendable {
    case began
    case changed
    case ended
}

struct StageInteractionContext: Sendable {
    let geometry: FoldedStageGeometry
    /// `x ∈ [0, 1]` left→right across floor half; `y ∈ [0, 1]` crease→front edge of floor half.
    let normalizedFloorPoint: SIMD2<Float>
    let normalizedFloorDelta: SIMD2<Float>
    let phase: DragPhase
}

// MARK: - Canonical GPU Vertex Formats

/// Canonical 80-byte vertex layout matching `StageVertex` in `StageShaders.metal` byte-for-byte.
/// Five `SIMD4<Float>` fields guarantee identical 16-byte alignment and 80-byte stride in Swift and MSL.
struct StageVertex: Sendable {
    var position: SIMD4<Float>
    var normal: SIMD4<Float>
    var tangent: SIMD4<Float>
    var uvAndPad: SIMD4<Float>
    var color: SIMD4<Float>

    init(
        position: SIMD4<Float>,
        normal: SIMD4<Float>,
        tangent: SIMD4<Float>,
        uvAndPad: SIMD4<Float>,
        color: SIMD4<Float>
    ) {
        self.position = position
        self.normal = normal
        self.tangent = tangent
        self.uvAndPad = uvAndPad
        self.color = color
    }

    init(
        position: SIMD3<Float>,
        normal: SIMD3<Float> = SIMD3<Float>(0, 1, 0),
        tangent: SIMD4<Float> = SIMD4<Float>(1, 0, 0, 1),
        uv0: SIMD2<Float> = .zero,
        color: SIMD4<Float> = SIMD4<Float>(1, 1, 1, 1)
    ) {
        self.position = SIMD4<Float>(position.x, position.y, position.z, 1.0)
        self.normal = SIMD4<Float>(normal.x, normal.y, normal.z, 0.0)
        self.tangent = tangent
        self.uvAndPad = SIMD4<Float>(uv0.x, uv0.y, 0.0, 0.0)
        self.color = color
    }

    var position3: SIMD3<Float> {
        get { SIMD3<Float>(position.x, position.y, position.z) }
        set { position = SIMD4<Float>(newValue.x, newValue.y, newValue.z, 1.0) }
    }

    var normal3: SIMD3<Float> {
        get { SIMD3<Float>(normal.x, normal.y, normal.z) }
        set { normal = SIMD4<Float>(newValue.x, newValue.y, newValue.z, 0.0) }
    }

    var uv0: SIMD2<Float> {
        get { SIMD2<Float>(uvAndPad.x, uvAndPad.y) }
        set { uvAndPad = SIMD4<Float>(newValue.x, newValue.y, uvAndPad.z, uvAndPad.w) }
    }
}

/// Optional stream-1 skinning vertex layout matching `SkinVertex` in `StageShaders.metal`.
/// `ushort4` (8 bytes, align 8) + 8 bytes padding + `float4` (16 bytes, align 16) = 32 bytes in both Swift & MSL.
struct SkinVertex: Sendable {
    var jointIndices: SIMD4<UInt16>
    var jointWeights: SIMD4<Float>

    init(jointIndices: SIMD4<UInt16> = .zero, jointWeights: SIMD4<Float> = SIMD4<Float>(1, 0, 0, 0)) {
        self.jointIndices = jointIndices
        self.jointWeights = jointWeights
    }
}

// MARK: - Sparse FP16 GPU Morph Targets & Avatar Skeleton Rig

/// 16-byte sparse FP16 morph delta matching `MorphDeltaGPU` in `StageShaders.metal` byte-for-byte.
/// Using scalar `UInt16` IEEE-754 binary16 fields avoids `half3` vector alignment padding mismatches
/// and guarantees an exact 16-byte stride across all Apple Silicon and Simulator architectures.
struct MorphDeltaGPU: Equatable, Sendable {
    /// ARKit blendshape index (`0..<52`).
    var shapeIndex: UInt16
    var pad: UInt16
    var dPosX: UInt16
    var dPosY: UInt16
    var dPosZ: UInt16
    var dNormX: UInt16
    var dNormY: UInt16
    var dNormZ: UInt16

    init(
        shapeIndex: UInt16,
        deltaPosition: SIMD3<Float>,
        deltaNormal: SIMD3<Float> = .zero
    ) {
        self.shapeIndex = shapeIndex
        self.pad = 0
        self.dPosX = Self.floatToHalfBits(deltaPosition.x)
        self.dPosY = Self.floatToHalfBits(deltaPosition.y)
        self.dPosZ = Self.floatToHalfBits(deltaPosition.z)
        self.dNormX = Self.floatToHalfBits(deltaNormal.x)
        self.dNormY = Self.floatToHalfBits(deltaNormal.y)
        self.dNormZ = Self.floatToHalfBits(deltaNormal.z)
    }

    var deltaPosition: SIMD3<Float> {
        SIMD3<Float>(
            Self.halfBitsToFloat(dPosX),
            Self.halfBitsToFloat(dPosY),
            Self.halfBitsToFloat(dPosZ)
        )
    }

    var deltaNormal: SIMD3<Float> {
        SIMD3<Float>(
            Self.halfBitsToFloat(dNormX),
            Self.halfBitsToFloat(dNormY),
            Self.halfBitsToFloat(dNormZ)
        )
    }

    /// Converts a `Float` into IEEE-754 binary16 bit pattern (clamping overflow to `±65504`, mapping non-finite to `0`).
    static func floatToHalfBits(_ value: Float) -> UInt16 {
        guard value.isFinite else { return 0 }
        let clamped = min(max(value, -65504.0), 65504.0)
        #if arch(arm64)
        return Float16(clamped).bitPattern
        #else
        let bits = clamped.bitPattern
        let sign = UInt16((bits >> 16) & 0x8000)
        let exp = Int((bits >> 23) & 0xFF) - 127 + 15
        let frac = bits & 0x007F_FFFF
        if exp <= 0 {
            if exp < -10 { return sign }
            let mant = (frac | 0x0080_0000) >> (14 - exp)
            return sign | UInt16((mant + 1) >> 1)
        } else if exp >= 31 {
            return sign | 0x7BFF
        }
        return sign | UInt16(exp << 10) | UInt16((frac + 0x0000_1000) >> 13)
        #endif
    }

    /// Converts an IEEE-754 binary16 bit pattern back to `Float`.
    static func halfBitsToFloat(_ bits: UInt16) -> Float {
        #if arch(arm64)
        return Float(Float16(bitPattern: bits))
        #else
        let sign = UInt32(bits & 0x8000) << 16
        let exp = Int((bits >> 10) & 0x1F)
        let frac = UInt32(bits & 0x03FF)
        if exp == 0 {
            if frac == 0 { return Float(bitPattern: sign) }
            var m = frac
            var e = -14
            while (m & 0x0400) == 0 {
                m <<= 1
                e -= 1
            }
            m &= 0x03FF
            let fExp = UInt32(e + 127) << 23
            return Float(bitPattern: sign | fExp | (m << 13))
        } else if exp == 31 {
            return Float(bitPattern: sign | 0x7F80_0000 | (frac << 13))
        }
        let fExp = UInt32(exp - 15 + 127) << 23
        return Float(bitPattern: sign | fExp | (frac << 13))
        #endif
    }
}

/// Sparse per-vertex CSR (Compressed Sparse Row) morph target set executed by Pass 0 `deformAvatarMeshKernel`.
/// Each compute thread `vid` iterates `offsets[vid] ..< offsets[vid + 1]` in `deltasBuffer` with zero atomic contention.
final class MorphTargetSet: @unchecked Sendable {
    /// `UInt32` buffer of length `vertexCount + 1` storing start/end indices into `deltasBuffer` per vertex.
    let vertexDeltaOffsets: MTLBuffer
    /// Packed `MorphDeltaGPU` array (16 bytes per non-zero vertex delta), sorted contiguously by vertex index.
    let deltasBuffer: MTLBuffer
    /// Total number of stored sparse `MorphDeltaGPU` entries.
    let deltaCount: Int
    /// Vertex count covered by `vertexDeltaOffsets`.
    let vertexCount: Int
    /// Maps each source mesh morph target index to an `ARKitBlendShapeIndex.rawValue` (`0..<52`), or `-1` if unmatched.
    let arkitChannelMap: [Int]
    /// Count of distinct ARKit channels (`0..<52`) with at least one non-zero vertex delta.
    let matchedChannelCount: Int

    init(
        vertexDeltaOffsets: MTLBuffer,
        deltasBuffer: MTLBuffer,
        deltaCount: Int,
        vertexCount: Int,
        arkitChannelMap: [Int],
        matchedChannelCount: Int
    ) {
        self.vertexDeltaOffsets = vertexDeltaOffsets
        self.deltasBuffer = deltasBuffer
        self.deltaCount = deltaCount
        self.vertexCount = vertexCount
        self.arkitChannelMap = arkitChannelMap
        self.matchedChannelCount = matchedChannelCount
    }

    /// Input descriptor for a single morph target mapped to an ARKit channel (`0..<52`).
    struct TargetInput: Sendable {
        let arkitChannel: Int
        let positionDeltas: [SIMD3<Float>]
        let normalDeltas: [SIMD3<Float>]?

        init(arkitChannel: Int, positionDeltas: [SIMD3<Float>], normalDeltas: [SIMD3<Float>]? = nil) {
            self.arkitChannel = arkitChannel
            self.positionDeltas = positionDeltas
            self.normalDeltas = normalDeltas
        }
    }

    /// Builds a sparse FP16 CSR `MorphTargetSet` from per-target vertex delta arrays using a two-pass
    /// count + prefix-sum + fill layout (avoids `vertexCount` per-vertex heap arrays on large meshes).
    /// Returns `nil` when there are no non-zero deltas above `epsilon`.
    static func build(
        device: MTLDevice,
        vertexCount: Int,
        targets: [TargetInput],
        arkitChannelMap: [Int],
        epsilon: Float = 1e-6
    ) -> MorphTargetSet? {
        guard vertexCount > 0, !targets.isEmpty else { return nil }

        let epsSq = epsilon * epsilon
        var counts = [UInt32](repeating: 0, count: vertexCount)
        var activeChannels: Set<Int> = []

        // Pass 1: count non-zero sparse deltas per vertex
        for target in targets {
            guard target.arkitChannel >= 0 && target.arkitChannel < 52 else { continue }
            let count = min(vertexCount, target.positionDeltas.count)
            let normDeltas = target.normalDeltas

            for vid in 0..<count {
                let rawDP = target.positionDeltas[vid]
                let dp = (rawDP.x.isFinite && rawDP.y.isFinite && rawDP.z.isFinite) ? rawDP : .zero
                let rawDN: SIMD3<Float> = (normDeltas != nil && vid < normDeltas!.count) ? normDeltas![vid] : .zero
                let dn = (rawDN.x.isFinite && rawDN.y.isFinite && rawDN.z.isFinite) ? rawDN : .zero

                if simd_length_squared(dp) > epsSq || simd_length_squared(dn) > epsSq {
                    counts[vid] += 1
                    activeChannels.insert(target.arkitChannel)
                }
            }
        }

        // Prefix sum into CSR offsets array (`vertexCount + 1` entries)
        var offsets = [UInt32](repeating: 0, count: vertexCount + 1)
        var totalDeltas: UInt32 = 0
        for vid in 0..<vertexCount {
            offsets[vid] = totalDeltas
            totalDeltas += counts[vid]
        }
        offsets[vertexCount] = totalDeltas

        guard totalDeltas > 0 else { return nil }

        // Pass 2: scatter packed FP16 deltas directly into contiguous flat array
        var cursors = Array(offsets[0..<vertexCount])
        var flatDeltas = [MorphDeltaGPU](
            repeating: MorphDeltaGPU(shapeIndex: 0, deltaPosition: .zero, deltaNormal: .zero),
            count: Int(totalDeltas)
        )

        for target in targets {
            guard target.arkitChannel >= 0 && target.arkitChannel < 52 else { continue }
            let channelU16 = UInt16(target.arkitChannel)
            let count = min(vertexCount, target.positionDeltas.count)
            let normDeltas = target.normalDeltas

            for vid in 0..<count {
                let rawDP = target.positionDeltas[vid]
                let dp = (rawDP.x.isFinite && rawDP.y.isFinite && rawDP.z.isFinite) ? rawDP : .zero
                let rawDN: SIMD3<Float> = (normDeltas != nil && vid < normDeltas!.count) ? normDeltas![vid] : .zero
                let dn = (rawDN.x.isFinite && rawDN.y.isFinite && rawDN.z.isFinite) ? rawDN : .zero

                if simd_length_squared(dp) > epsSq || simd_length_squared(dn) > epsSq {
                    let dstIdx = Int(cursors[vid])
                    flatDeltas[dstIdx] = MorphDeltaGPU(shapeIndex: channelU16, deltaPosition: dp, deltaNormal: dn)
                    cursors[vid] += 1
                }
            }
        }

        let offsetsBytes = offsets.count * MemoryLayout<UInt32>.stride
        let deltasBytes = flatDeltas.count * MemoryLayout<MorphDeltaGPU>.stride

        guard let offsetsBuffer = offsets.withUnsafeBytes({ raw in
            device.makeBuffer(bytes: raw.baseAddress!, length: offsetsBytes, options: .storageModeShared)
        }) else {
            return nil
        }

        guard let deltasBuffer = flatDeltas.withUnsafeBytes({ raw in
            device.makeBuffer(bytes: raw.baseAddress!, length: deltasBytes, options: .storageModeShared)
        }) else {
            return nil
        }

        return MorphTargetSet(
            vertexDeltaOffsets: offsetsBuffer,
            deltasBuffer: deltasBuffer,
            deltaCount: flatDeltas.count,
            vertexCount: vertexCount,
            arkitChannelMap: arkitChannelMap,
            matchedChannelCount: activeChannels.count
        )
    }
}

/// Semantic skeleton rig metadata for both procedural busts and imported `.glb` Avaturn / MetaPerson / Mixamo avatars.
struct AvatarSkeleton: Sendable {
    var jointNames: [String]
    /// Parent joint index inside `0..<jointCount`, or `-1` for root joints of this skin.
    var parentIndices: [Int]
    /// Inverse bind matrix per joint (mesh-bind space -> joint-local space).
    var inverseBindMatrices: [simd_float4x4]
    /// Rest/bind transform per joint relative to its parent joint (or mesh space when `parentIndices[i] == -1`).
    var localBindTransforms: [simd_float4x4]
    /// Mesh-space global bind transform per joint.
    var globalBindTransforms: [simd_float4x4]

    // Semantic joint indices into `0..<jointCount`
    var hipsIndex: Int?
    var spineIndex: Int?
    var chestIndex: Int?
    var neckIndex: Int?
    var headIndex: Int?
    var jawIndex: Int?
    var leftEyeIndex: Int?
    var rightEyeIndex: Int?

    var jointCount: Int { jointNames.count }

    init(
        jointNames: [String],
        parentIndices: [Int],
        inverseBindMatrices: [simd_float4x4],
        localBindTransforms: [simd_float4x4],
        globalBindTransforms: [simd_float4x4]? = nil,
        hipsIndex: Int? = nil,
        spineIndex: Int? = nil,
        chestIndex: Int? = nil,
        neckIndex: Int? = nil,
        headIndex: Int? = nil,
        jawIndex: Int? = nil,
        leftEyeIndex: Int? = nil,
        rightEyeIndex: Int? = nil
    ) {
        self.jointNames = jointNames
        self.parentIndices = parentIndices
        self.inverseBindMatrices = inverseBindMatrices
        self.localBindTransforms = localBindTransforms
        if let globalBindTransforms, globalBindTransforms.count == jointNames.count {
            self.globalBindTransforms = globalBindTransforms
        } else {
            self.globalBindTransforms = Self.evaluateGlobalTransforms(
                parentIndices: parentIndices,
                localTransforms: localBindTransforms
            )
        }
        self.hipsIndex = hipsIndex
        self.spineIndex = spineIndex
        self.chestIndex = chestIndex
        self.neckIndex = neckIndex
        self.headIndex = headIndex
        self.jawIndex = jawIndex
        self.leftEyeIndex = leftEyeIndex
        self.rightEyeIndex = rightEyeIndex
    }

    /// Evaluates forward kinematics for all joints, returning mesh-space skinning matrices (`global[j] * inverseBind[j]`).
    ///
    /// Rotations and translations in `characterSpaceRotations` / `characterSpaceTranslations` are expressed in
    /// canonical character/mesh space (`+X` left, `+Y` up, `+Z` forward) and automatically conjugated into each
    /// joint's local bind orientation so rigs with arbitrary bone roll (Avaturn, Mixamo, Ready Player Me, Blender)
    /// rotate along the exact intended axes.
    func computeSkinMatrices(
        characterSpaceRotations: [Int: simd_quatf] = [:],
        characterSpaceTranslations: [Int: SIMD3<Float>] = [:]
    ) -> [simd_float4x4] {
        let count = jointCount
        guard count > 0 else { return [] }

        var localAnimated = localBindTransforms
        for (jointIdx, charQuat) in characterSpaceRotations where jointIdx >= 0 && jointIdx < count {
            let bindQuat = Self.extractUnitRotation(from: globalBindTransforms[jointIdx])
            let localQuat = simd_normalize(bindQuat.inverse * charQuat * bindQuat)
            localAnimated[jointIdx] = localAnimated[jointIdx] * simd_float4x4(localQuat)
        }
        for (jointIdx, charDeltaT) in characterSpaceTranslations where jointIdx >= 0 && jointIdx < count {
            let parentIdx = parentIndices[jointIdx]
            let parentRotInv: simd_quatf
            if parentIdx >= 0 && parentIdx < count {
                parentRotInv = Self.extractUnitRotation(from: globalBindTransforms[parentIdx]).inverse
            } else {
                parentRotInv = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
            }
            let localT = parentRotInv.act(charDeltaT)
            localAnimated[jointIdx].columns.3.x += localT.x
            localAnimated[jointIdx].columns.3.y += localT.y
            localAnimated[jointIdx].columns.3.z += localT.z
        }

        let globalAnimated = Self.evaluateGlobalTransforms(
            parentIndices: parentIndices,
            localTransforms: localAnimated
        )

        var skinMatrices = [simd_float4x4](repeating: matrix_identity_float4x4, count: count)
        for i in 0..<count {
            let ibm = i < inverseBindMatrices.count ? inverseBindMatrices[i] : matrix_identity_float4x4
            skinMatrices[i] = globalAnimated[i] * ibm
        }
        return skinMatrices
    }

    /// Returns the bind-pose mesh-space position of joint `index`.
    func bindPosition(of index: Int?) -> SIMD3<Float>? {
        guard let index, index >= 0 && index < globalBindTransforms.count else { return nil }
        let c3 = globalBindTransforms[index].columns.3
        return SIMD3<Float>(c3.x, c3.y, c3.z)
    }

    /// Iterative, cycle-safe forward-kinematics global transform evaluator (zero call-stack recursion
    /// so maliciously deep or cyclic skeletons can never stack-overflow).
    private static func evaluateGlobalTransforms(
        parentIndices: [Int],
        localTransforms: [simd_float4x4]
    ) -> [simd_float4x4] {
        let count = localTransforms.count
        guard count > 0 else { return [] }
        var globals = [simd_float4x4](repeating: matrix_identity_float4x4, count: count)
        var state = [UInt8](repeating: 0, count: count) // 0 = unvisited, 1 = on chain (cycle guard), 2 = done
        var chain: [Int] = []
        chain.reserveCapacity(min(count, 64))

        for startIdx in 0..<count {
            if state[startIdx] == 2 { continue }
            chain.removeAll(keepingCapacity: true)
            var cur = startIdx
            var resolvedParentMat = matrix_identity_float4x4

            while cur >= 0 && cur < count {
                if state[cur] == 2 {
                    resolvedParentMat = globals[cur]
                    break
                }
                if state[cur] == 1 {
                    // Cycle detected — break cleanly at this node
                    resolvedParentMat = matrix_identity_float4x4
                    break
                }
                state[cur] = 1
                chain.append(cur)
                let p = cur < parentIndices.count ? parentIndices[cur] : -1
                if p >= 0 && p < count && p != cur {
                    cur = p
                } else {
                    resolvedParentMat = matrix_identity_float4x4
                    break
                }
            }

            var running = resolvedParentMat
            for idx in chain.reversed() {
                running = running * localTransforms[idx]
                globals[idx] = running
                state[idx] = 2
            }
        }
        return globals
    }

    private static func extractUnitRotation(from m: simd_float4x4) -> simd_quatf {
        var c0 = SIMD3<Float>(m.columns.0.x, m.columns.0.y, m.columns.0.z)
        var c1 = SIMD3<Float>(m.columns.1.x, m.columns.1.y, m.columns.1.z)
        var c2 = SIMD3<Float>(m.columns.2.x, m.columns.2.y, m.columns.2.z)
        let l0 = simd_length(c0)
        let l1 = simd_length(c1)
        let l2 = simd_length(c2)
        guard l0 > 1e-6 && l1 > 1e-6 && l2 > 1e-6 else {
            return simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        }
        c0 /= l0
        c1 = simd_normalize(c1 - c0 * simd_dot(c1, c0))
        c2 = simd_cross(c0, c1)
        let rot = simd_float3x3(columns: (c0, c1, c2))
        let q = simd_quatf(rot)
        return (q.vector.x.isFinite && q.vector.y.isFinite && q.vector.z.isFinite && q.vector.w.isFinite)
            ? simd_normalize(q)
            : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    }
}

/// Star Wars Emperor holographic transmission shader tuning profile attached to avatar materials.
struct HoloTransmissionProfile: Equatable, Sendable {
    /// World-space Y range `[minY, maxY]` (stage meters) over which the lower bust dissolves into scanline light.
    var baseFadeYRange: SIMD2<Float>
    /// Interior core translucency opacity (`0.42...0.62` recommended for crisp readable faces).
    var coreOpacity: Float
    /// Fresnel silhouette rim intensity multiplier (`1.0` default, attenuated for eyes/mouth).
    var rimBoost: Float
    /// Organic transmission flicker & periodic horizontal glitch wave intensity (`0.0...1.0`).
    var glitchIntensity: Float
    /// True for eyeballs, irises, teeth, or oral cavity so Fresnel rim is attenuated and eye contact stays sharp.
    var isEyeOrMouthInterior: Bool

    init(
        baseFadeYRange: SIMD2<Float> = SIMD2<Float>(0.004, 0.014),
        coreOpacity: Float = 0.54,
        rimBoost: Float = 1.0,
        glitchIntensity: Float = 0.26,
        isEyeOrMouthInterior: Bool = false
    ) {
        self.baseFadeYRange = baseFadeYRange
        self.coreOpacity = coreOpacity
        self.rimBoost = rimBoost
        self.glitchIntensity = glitchIntensity
        self.isEyeOrMouthInterior = isEyeOrMouthInterior
    }

    static let emperorSkin = HoloTransmissionProfile(
        baseFadeYRange: SIMD2<Float>(0.004, 0.014),
        coreOpacity: 0.54,
        rimBoost: 1.0,
        glitchIntensity: 0.28,
        isEyeOrMouthInterior: false
    )

    static let emperorEyeOrMouth = HoloTransmissionProfile(
        baseFadeYRange: SIMD2<Float>(0.004, 0.014),
        coreOpacity: 0.64,
        rimBoost: 0.32,
        glitchIntensity: 0.14,
        isEyeOrMouthInterior: true
    )
}

// MARK: - Materials, Meshes & Scene Graph

enum StageAlphaMode: UInt32, Codable, Sendable {
    case opaque = 0
    case mask = 1
    case blend = 2
}

struct StageMaterial: @unchecked Sendable {
    var baseColor: SIMD4<Float> = SIMD4<Float>(0.82, 0.85, 0.90, 1.0)
    var metallic: Float = 0.05
    var roughness: Float = 0.42
    var emissive: SIMD3<Float> = .zero
    var opacity: Float = 1.0
    var alphaMode: StageAlphaMode = .opaque
    var alphaCutoff: Float = 0.5
    var doubleSided: Bool = false
    var usesVertexColor: Bool = false
    var unlit: Bool = false
    var hologramTint: SIMD3<Float>? = nil
    var holoTransmissionProfile: HoloTransmissionProfile? = nil
    var albedoTexture: MTLTexture? = nil
    var normalTexture: MTLTexture? = nil
    var roughnessTexture: MTLTexture? = nil
    var metallicTexture: MTLTexture? = nil
    var emissiveTexture: MTLTexture? = nil

    init(
        baseColor: SIMD4<Float> = SIMD4<Float>(0.82, 0.85, 0.90, 1.0),
        metallic: Float = 0.05,
        roughness: Float = 0.42,
        emissive: SIMD3<Float> = .zero,
        opacity: Float = 1.0,
        alphaMode: StageAlphaMode = .opaque,
        alphaCutoff: Float = 0.5,
        doubleSided: Bool = false,
        usesVertexColor: Bool = false,
        unlit: Bool = false,
        hologramTint: SIMD3<Float>? = nil,
        holoTransmissionProfile: HoloTransmissionProfile? = nil,
        albedoTexture: MTLTexture? = nil,
        normalTexture: MTLTexture? = nil,
        roughnessTexture: MTLTexture? = nil,
        metallicTexture: MTLTexture? = nil,
        emissiveTexture: MTLTexture? = nil
    ) {
        self.baseColor = baseColor
        self.metallic = metallic
        self.roughness = roughness
        self.emissive = emissive
        self.opacity = opacity
        self.alphaMode = alphaMode
        self.alphaCutoff = alphaCutoff
        self.doubleSided = doubleSided
        self.usesVertexColor = usesVertexColor
        self.unlit = unlit
        self.hologramTint = hologramTint
        self.holoTransmissionProfile = holoTransmissionProfile
        self.albedoTexture = albedoTexture
        self.normalTexture = normalTexture
        self.roughnessTexture = roughnessTexture
        self.metallicTexture = metallicTexture
        self.emissiveTexture = emissiveTexture
    }
}

struct StageSubmesh: @unchecked Sendable {
    let indexBuffer: MTLBuffer
    let indexCount: Int
    let indexType: MTLIndexType
    let primitiveType: MTLPrimitiveType
    var material: StageMaterial

    init(
        indexBuffer: MTLBuffer,
        indexCount: Int,
        indexType: MTLIndexType = .uint32,
        primitiveType: MTLPrimitiveType = .triangle,
        material: StageMaterial = StageMaterial()
    ) {
        self.indexBuffer = indexBuffer
        self.indexCount = indexCount
        self.indexType = indexType
        self.primitiveType = primitiveType
        self.material = material
    }
}

final class StageMesh: @unchecked Sendable {
    let vertexBuffer: MTLBuffer
    let vertexCount: Int
    let skinBuffer: MTLBuffer?
    var morphTargetSet: MorphTargetSet?
    /// Output vertex buffer populated by Pass 0 `deformAvatarMeshKernel` (canonical 80-byte `StageVertex` stride).
    var deformedVertexBuffer: MTLBuffer?
    var submeshes: [StageSubmesh]
    let localBoundsMin: SIMD3<Float>
    let localBoundsMax: SIMD3<Float>

    init(
        vertexBuffer: MTLBuffer,
        vertexCount: Int,
        skinBuffer: MTLBuffer? = nil,
        morphTargetSet: MorphTargetSet? = nil,
        deformedVertexBuffer: MTLBuffer? = nil,
        submeshes: [StageSubmesh],
        localBoundsMin: SIMD3<Float>,
        localBoundsMax: SIMD3<Float>
    ) {
        self.vertexBuffer = vertexBuffer
        self.vertexCount = vertexCount
        self.skinBuffer = skinBuffer
        self.morphTargetSet = morphTargetSet
        self.deformedVertexBuffer = deformedVertexBuffer
        self.submeshes = submeshes
        self.localBoundsMin = localBoundsMin
        self.localBoundsMax = localBoundsMax
    }
}

final class StageNode: @unchecked Sendable {
    let id: UUID
    var name: String
    var localTransform: simd_float4x4
    var mesh: StageMesh?
    var children: [StageNode]
    var isVisible: Bool
    var castsShadow: Bool
    var receivesReflection: Bool
    var passTag: StagePassTag
    var jointMatrices: [simd_float4x4]?
    /// 52 ARKit blendshape weights driving Pass 0 sparse FP16 GPU morph deformation.
    var blendshapeWeights: [Float]?
    /// Per-avatar outer-shell depth prepass & back-to-front translucent sorting group identifier.
    var avatarSortGroupID: Int

    init(
        name: String,
        localTransform: simd_float4x4 = matrix_identity_float4x4,
        mesh: StageMesh? = nil,
        children: [StageNode] = [],
        isVisible: Bool = true,
        castsShadow: Bool = true,
        receivesReflection: Bool = true,
        passTag: StagePassTag = .opaque,
        jointMatrices: [simd_float4x4]? = nil,
        blendshapeWeights: [Float]? = nil,
        avatarSortGroupID: Int = 0
    ) {
        self.id = UUID()
        self.name = name
        self.localTransform = localTransform
        self.mesh = mesh
        self.children = children
        self.isVisible = isVisible
        self.castsShadow = castsShadow
        self.receivesReflection = receivesReflection
        self.passTag = passTag
        self.jointMatrices = jointMatrices
        self.blendshapeWeights = blendshapeWeights
        self.avatarSortGroupID = avatarSortGroupID
    }

    func worldBounds(parentTransform: simd_float4x4 = matrix_identity_float4x4) -> (min: SIMD3<Float>, max: SIMD3<Float>)? {
        guard isVisible else { return nil }
        let worldTransform = parentTransform * localTransform

        var hasBounds = false
        var minPt = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var maxPt = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)

        if let mesh, mesh.vertexCount > 0 {
            let bMin = mesh.localBoundsMin
            let bMax = mesh.localBoundsMax
            let corners: [SIMD3<Float>] = [
                SIMD3<Float>(bMin.x, bMin.y, bMin.z),
                SIMD3<Float>(bMax.x, bMin.y, bMin.z),
                SIMD3<Float>(bMin.x, bMax.y, bMin.z),
                SIMD3<Float>(bMax.x, bMax.y, bMin.z),
                SIMD3<Float>(bMin.x, bMin.y, bMax.z),
                SIMD3<Float>(bMax.x, bMin.y, bMax.z),
                SIMD3<Float>(bMin.x, bMax.y, bMax.z),
                SIMD3<Float>(bMax.x, bMax.y, bMax.z)
            ]
            for corner in corners {
                let transformed = worldTransform * SIMD4<Float>(corner.x, corner.y, corner.z, 1.0)
                let p = SIMD3<Float>(transformed.x, transformed.y, transformed.z)
                if p.x.isFinite && p.y.isFinite && p.z.isFinite {
                    minPt = simd_min(minPt, p)
                    maxPt = simd_max(maxPt, p)
                    hasBounds = true
                }
            }
        }

        for child in children {
            if let childBounds = child.worldBounds(parentTransform: worldTransform) {
                minPt = simd_min(minPt, childBounds.min)
                maxPt = simd_max(maxPt, childBounds.max)
                hasBounds = true
            }
        }

        return hasBounds ? (minPt, maxPt) : nil
    }
}

// MARK: - StageContent Protocol

@MainActor
protocol StageContent: AnyObject {
    var id: String { get }
    var title: String { get }
    var rootNode: StageNode { get }
    var glowCenterStageXZ: SIMD2<Float> { get }
    var glowRadiusMeters: Float { get }
    var accentColor: SIMD3<Float> { get }

    func rebuildGeometryIfNeeded(device: MTLDevice, geometry: FoldedStageGeometry)
    func update(time: Float, dt: Float, geometry: FoldedStageGeometry, calibration: CalibrationSettings, look: StageLook)
    func handleFloorDrag(_ context: StageInteractionContext) -> Bool
}

// MARK: - Procedural Primitives

enum ProceduralPrimitives {
    static func makeMesh(
        device: MTLDevice,
        vertices: [StageVertex],
        indices: [UInt32],
        primitiveType: MTLPrimitiveType = .triangle,
        material: StageMaterial = StageMaterial()
    ) -> StageMesh? {
        guard !vertices.isEmpty, !indices.isEmpty else { return nil }

        var minPt = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var maxPt = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for v in vertices {
            let p = v.position3
            minPt = simd_min(minPt, p)
            maxPt = simd_max(maxPt, p)
        }

        let vLength = vertices.count * MemoryLayout<StageVertex>.stride
        let iLength = indices.count * MemoryLayout<UInt32>.stride

        guard let vBuf = vertices.withUnsafeBytes({ raw in
            device.makeBuffer(bytes: raw.baseAddress!, length: vLength, options: .storageModeShared)
        }) else {
            return nil
        }

        guard let iBuf = indices.withUnsafeBytes({ raw in
            device.makeBuffer(bytes: raw.baseAddress!, length: iLength, options: .storageModeShared)
        }) else {
            return nil
        }

        let submesh = StageSubmesh(
            indexBuffer: iBuf,
            indexCount: indices.count,
            indexType: .uint32,
            primitiveType: primitiveType,
            material: material
        )

        return StageMesh(
            vertexBuffer: vBuf,
            vertexCount: vertices.count,
            skinBuffer: nil,
            submeshes: [submesh],
            localBoundsMin: minPt,
            localBoundsMax: maxPt
        )
    }

    static func makeBox(
        device: MTLDevice,
        size: SIMD3<Float>,
        material: StageMaterial = StageMaterial(),
        pivotAtBottom: Bool = true
    ) -> StageMesh? {
        let hx = size.x * 0.5
        let hz = size.z * 0.5
        let yMin: Float = pivotAtBottom ? 0.0 : -size.y * 0.5
        let yMax: Float = pivotAtBottom ? size.y : size.y * 0.5

        var vertices: [StageVertex] = []
        var indices: [UInt32] = []
        vertices.reserveCapacity(24)
        indices.reserveCapacity(36)

        func addFace(
            _ p0: SIMD3<Float>,
            _ p1: SIMD3<Float>,
            _ p2: SIMD3<Float>,
            _ p3: SIMD3<Float>,
            normal: SIMD3<Float>,
            tangent: SIMD4<Float>
        ) {
            let base = UInt32(vertices.count)
            vertices.append(StageVertex(position: p0, normal: normal, tangent: tangent, uv0: SIMD2<Float>(0, 1)))
            vertices.append(StageVertex(position: p1, normal: normal, tangent: tangent, uv0: SIMD2<Float>(1, 1)))
            vertices.append(StageVertex(position: p2, normal: normal, tangent: tangent, uv0: SIMD2<Float>(1, 0)))
            vertices.append(StageVertex(position: p3, normal: normal, tangent: tangent, uv0: SIMD2<Float>(0, 0)))
            indices.append(contentsOf: [base, base + 1, base + 2, base, base + 2, base + 3])
        }

        // Front (+Z)
        addFace(
            SIMD3<Float>(-hx, yMin, hz),
            SIMD3<Float>(hx, yMin, hz),
            SIMD3<Float>(hx, yMax, hz),
            SIMD3<Float>(-hx, yMax, hz),
            normal: SIMD3<Float>(0, 0, 1),
            tangent: SIMD4<Float>(1, 0, 0, 1)
        )
        // Back (-Z)
        addFace(
            SIMD3<Float>(hx, yMin, -hz),
            SIMD3<Float>(-hx, yMin, -hz),
            SIMD3<Float>(-hx, yMax, -hz),
            SIMD3<Float>(hx, yMax, -hz),
            normal: SIMD3<Float>(0, 0, -1),
            tangent: SIMD4<Float>(-1, 0, 0, 1)
        )
        // Right (+X)
        addFace(
            SIMD3<Float>(hx, yMin, hz),
            SIMD3<Float>(hx, yMin, -hz),
            SIMD3<Float>(hx, yMax, -hz),
            SIMD3<Float>(hx, yMax, hz),
            normal: SIMD3<Float>(1, 0, 0),
            tangent: SIMD4<Float>(0, 0, -1, 1)
        )
        // Left (-X)
        addFace(
            SIMD3<Float>(-hx, yMin, -hz),
            SIMD3<Float>(-hx, yMin, hz),
            SIMD3<Float>(-hx, yMax, hz),
            SIMD3<Float>(-hx, yMax, -hz),
            normal: SIMD3<Float>(-1, 0, 0),
            tangent: SIMD4<Float>(0, 0, 1, 1)
        )
        // Top (+Y)
        addFace(
            SIMD3<Float>(-hx, yMax, hz),
            SIMD3<Float>(hx, yMax, hz),
            SIMD3<Float>(hx, yMax, -hz),
            SIMD3<Float>(-hx, yMax, -hz),
            normal: SIMD3<Float>(0, 1, 0),
            tangent: SIMD4<Float>(1, 0, 0, 1)
        )
        // Bottom (-Y)
        addFace(
            SIMD3<Float>(-hx, yMin, -hz),
            SIMD3<Float>(hx, yMin, -hz),
            SIMD3<Float>(hx, yMin, hz),
            SIMD3<Float>(-hx, yMin, hz),
            normal: SIMD3<Float>(0, -1, 0),
            tangent: SIMD4<Float>(1, 0, 0, 1)
        )

        return makeMesh(device: device, vertices: vertices, indices: indices, primitiveType: .triangle, material: material)
    }

    static func makeCylinder(
        device: MTLDevice,
        radius: Float,
        height: Float,
        segments: Int = 20,
        material: StageMaterial = StageMaterial(),
        pivotAtBottom: Bool = true
    ) -> StageMesh? {
        let segs = max(6, segments)
        let yMin: Float = pivotAtBottom ? 0.0 : -height * 0.5
        let yMax: Float = pivotAtBottom ? height : height * 0.5

        var vertices: [StageVertex] = []
        var indices: [UInt32] = []

        // Side wall
        let sideBase = UInt32(vertices.count)
        for i in 0...segs {
            let u = Float(i) / Float(segs)
            let theta = u * Float.pi * 2.0
            let c = cos(theta)
            let s = sin(theta)
            let normal = SIMD3<Float>(c, 0, s)
            let tangent = SIMD4<Float>(-s, 0, c, 1)

            vertices.append(StageVertex(
                position: SIMD3<Float>(radius * c, yMin, radius * s),
                normal: normal,
                tangent: tangent,
                uv0: SIMD2<Float>(u, 1.0)
            ))
            vertices.append(StageVertex(
                position: SIMD3<Float>(radius * c, yMax, radius * s),
                normal: normal,
                tangent: tangent,
                uv0: SIMD2<Float>(u, 0.0)
            ))
        }

        for i in 0..<segs {
            let i0 = sideBase + UInt32(i * 2)
            let i1 = i0 + 1
            let i2 = i0 + 2
            let i3 = i0 + 3
            // Outward CCW when viewed from outside (+normal): (bottom_i, top_i, bottom_next)
            // Let's verify: angle increases from +X toward +Z (clockwise around +Y),
            // so moving +theta goes left when looking at the outside from +normal!
            // Thus (i0 -> i2) is left, (i0 -> i1) is up, cross(left, up) = -normal!
            // Therefore CCW outward is (i0, i1, i3) and (i0, i3, i2).
            indices.append(contentsOf: [i0, i1, i3, i0, i3, i2])
        }

        // Top cap (+Y)
        let topCenterIdx = UInt32(vertices.count)
        vertices.append(StageVertex(
            position: SIMD3<Float>(0, yMax, 0),
            normal: SIMD3<Float>(0, 1, 0),
            tangent: SIMD4<Float>(1, 0, 0, 1),
            uv0: SIMD2<Float>(0.5, 0.5)
        ))
        let topRingBase = UInt32(vertices.count)
        for i in 0...segs {
            let theta = (Float(i) / Float(segs)) * Float.pi * 2.0
            let c = cos(theta)
            let s = sin(theta)
            vertices.append(StageVertex(
                position: SIMD3<Float>(radius * c, yMax, radius * s),
                normal: SIMD3<Float>(0, 1, 0),
                tangent: SIMD4<Float>(1, 0, 0, 1),
                uv0: SIMD2<Float>(0.5 + 0.5 * c, 0.5 + 0.5 * s)
            ))
        }
        for i in 0..<segs {
            // Viewed from +Y: +X to +Z is clockwise, so CCW is (center, next, cur)
            indices.append(contentsOf: [topCenterIdx, topRingBase + UInt32(i + 1), topRingBase + UInt32(i)])
        }

        // Bottom cap (-Y)
        let botCenterIdx = UInt32(vertices.count)
        vertices.append(StageVertex(
            position: SIMD3<Float>(0, yMin, 0),
            normal: SIMD3<Float>(0, -1, 0),
            tangent: SIMD4<Float>(1, 0, 0, 1),
            uv0: SIMD2<Float>(0.5, 0.5)
        ))
        let botRingBase = UInt32(vertices.count)
        for i in 0...segs {
            let theta = (Float(i) / Float(segs)) * Float.pi * 2.0
            let c = cos(theta)
            let s = sin(theta)
            vertices.append(StageVertex(
                position: SIMD3<Float>(radius * c, yMin, radius * s),
                normal: SIMD3<Float>(0, -1, 0),
                tangent: SIMD4<Float>(1, 0, 0, 1),
                uv0: SIMD2<Float>(0.5 + 0.5 * c, 0.5 - 0.5 * s)
            ))
        }
        for i in 0..<segs {
            // Viewed from -Y: +X to +Z is CCW -> (center, cur, next)
            indices.append(contentsOf: [botCenterIdx, botRingBase + UInt32(i), botRingBase + UInt32(i + 1)])
        }

        return makeMesh(device: device, vertices: vertices, indices: indices, primitiveType: .triangle, material: material)
    }

    static func makeSphere(
        device: MTLDevice,
        radius: Float,
        rings: Int = 14,
        segments: Int = 20,
        material: StageMaterial = StageMaterial()
    ) -> StageMesh? {
        let rCount = max(4, rings)
        let sCount = max(6, segments)

        var vertices: [StageVertex] = []
        var indices: [UInt32] = []
        vertices.reserveCapacity((rCount + 1) * (sCount + 1))

        for r in 0...rCount {
            let v = Float(r) / Float(rCount)
            let phi = v * Float.pi // 0 at top (+Y), pi at bottom (-Y)
            let sinPhi = sin(phi)
            let cosPhi = cos(phi)

            for s in 0...sCount {
                let u = Float(s) / Float(sCount)
                let theta = u * Float.pi * 2.0
                let sinTheta = sin(theta)
                let cosTheta = cos(theta)

                let nx = sinPhi * cosTheta
                let ny = cosPhi
                let nz = sinPhi * sinTheta
                let normal = SIMD3<Float>(nx, ny, nz)
                let tangent = SIMD4<Float>(-sinTheta, 0, cosTheta, 1)

                vertices.append(StageVertex(
                    position: normal * radius,
                    normal: normal,
                    tangent: tangent,
                    uv0: SIMD2<Float>(u, v)
                ))
            }
        }

        let stride = sCount + 1
        for r in 0..<rCount {
            for s in 0..<sCount {
                let a = UInt32(r * stride + s)
                let b = UInt32((r + 1) * stride + s)
                let c = UInt32((r + 1) * stride + s + 1)
                let d = UInt32(r * stride + s + 1)
                // Outward CCW: (a, d, c) and (a, c, b)
                // Verify at equator (phi = pi/2, theta = 0): normal = (+1, 0, 0)
                // a→b is down (-Y), a→d is +theta (+Z).
                // cross(a→d (+Z), a→b (-Y)) = (+1, 0, 0) = +normal! So (a, d, b) and (d, c, b)!
                indices.append(contentsOf: [a, d, b, d, c, b])
            }
        }

        return makeMesh(device: device, vertices: vertices, indices: indices, primitiveType: .triangle, material: material)
    }

    static func makeWireframeLines(
        device: MTLDevice,
        segments: [(SIMD3<Float>, SIMD3<Float>, SIMD4<Float>)],
        unlit: Bool = true
    ) -> StageMesh? {
        guard !segments.isEmpty else { return nil }

        var vertices: [StageVertex] = []
        var indices: [UInt32] = []
        vertices.reserveCapacity(segments.count * 2)
        indices.reserveCapacity(segments.count * 2)

        for (p0, p1, color) in segments {
            let idx0 = UInt32(vertices.count)
            vertices.append(StageVertex(position: p0, normal: SIMD3<Float>(0, 1, 0), uv0: .zero, color: color))
            vertices.append(StageVertex(position: p1, normal: SIMD3<Float>(0, 1, 0), uv0: SIMD2<Float>(1, 0), color: color))
            indices.append(idx0)
            indices.append(idx0 + 1)
        }

        var mat = StageMaterial()
        mat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        mat.usesVertexColor = true
        mat.unlit = unlit
        mat.doubleSided = true

        return makeMesh(device: device, vertices: vertices, indices: indices, primitiveType: .line, material: mat)
    }

    /// Sculpted beveled 3D extruded price ribbon for Holo Stocks.
    /// Builds a watertight 6-facet chamfered ribbon with a bright top crest and clean end caps.
    static func makeExtrudedRibbon(
        device: MTLDevice,
        points: [SIMD3<Float>],
        thicknessZ: Float,
        thicknessY: Float,
        color: SIMD4<Float>,
        crestColor: SIMD4<Float>,
        material: StageMaterial = StageMaterial()
    ) -> StageMesh? {
        guard points.count >= 2 else { return nil }

        let n = points.count
        let hz = max(thicknessZ * 0.5, 0.00025)
        let hy = max(thicknessY * 0.5, 0.00025)
        let bevelZ = hz * 0.62
        let bevelY = hy * 0.55

        // Compute smooth XY ribbon up-vectors perpendicular to local curve tangent
        var upVectors: [SIMD3<Float>] = []
        upVectors.reserveCapacity(n)
        for i in 0..<n {
            let prev = points[max(0, i - 1)]
            let next = points[min(n - 1, i + 1)]
            var tangent = next - prev
            tangent.z = 0
            let len = simd_length(tangent)
            if len < 1e-6 {
                upVectors.append(SIMD3<Float>(0, 1, 0))
            } else {
                tangent /= len
                var up = SIMD3<Float>(-tangent.y, tangent.x, 0)
                if up.y < 0 { up = -up }
                upVectors.append(simd_normalize(up))
            }
        }

        // 6-point CCW cross section around each centerline point when looking along +X (direction of travel):
        // Let +Z be front (toward viewer), -Z be back, +up be crest, -up be spine.
        // Cross-section profile offsets in (upCoeff, zOffset) and colors:
        let frontCol = color
        let bottomCol = SIMD4<Float>(color.x * 0.68, color.y * 0.68, color.z * 0.72, color.w)
        let backCol = SIMD4<Float>(color.x * 0.84, color.y * 0.84, color.z * 0.88, color.w)

        // Ring vertices ordered around cross section (6 corners):
        // 0: top-back     (+hy, -bevelZ)
        // 1: top-front    (+hy, +bevelZ)
        // 2: mid-front-hi (+bevelY, +hz) -> simplified clean 6-gon:
        //    0: (+hy, -bevelZ)   top-back
        //    1: (+hy, +bevelZ)   top-front
        //    2: (0,   +hz)       front-mid
        //    3: (-hy, +bevelZ)   bot-front
        //    4: (-hy, -bevelZ)   bot-back
        //    5: (0,   -hz)       back-mid
        let profileOffsets: [(Float, Float, SIMD4<Float>)] = [
            (hy, -bevelZ, crestColor),
            (hy, bevelZ, crestColor),
            (0.0, hz, frontCol),
            (-hy, bevelZ, bottomCol),
            (-hy, -bevelZ, bottomCol),
            (0.0, -hz, backCol)
        ]
        // Slightly emphasize upper bevel by lifting mid-points subtly toward bevelY? Keep symmetric hex for crisp chamfer.
        _ = bevelY

        let ringCount = profileOffsets.count
        var rings: [[SIMD3<Float>]] = []
        rings.reserveCapacity(n)
        for i in 0..<n {
            let p = points[i]
            let up = upVectors[i]
            var ring: [SIMD3<Float>] = []
            ring.reserveCapacity(ringCount)
            for (uOff, zOff, _) in profileOffsets {
                ring.append(p + up * uOff + SIMD3<Float>(0, 0, zOff))
            }
            rings.append(ring)
        }

        var vertices: [StageVertex] = []
        var indices: [UInt32] = []

        // Emit faceted strips with crisp per-face normals so bevels catch studio specular highlights
        for face in 0..<ringCount {
            let nextFace = (face + 1) % ringCount
            let cA = profileOffsets[face].2
            let cB = profileOffsets[nextFace].2
            let faceColor = (cA + cB) * 0.5
            // Give top crest facet full crestColor
            let useColor = (face == 0) ? crestColor : faceColor

            for i in 0..<(n - 1) {
                let p00 = rings[i][face]
                let p01 = rings[i][nextFace]
                let p10 = rings[i + 1][face]
                let p11 = rings[i + 1][nextFace]

                // Compute outward face normal:
                // Along +X (p00 -> p10), moving face -> nextFace around cross-section goes CW when viewed from +X:
                // e.g. face 0: p00 = (+hy, -bevelZ), p01 = (+hy, +bevelZ) -> (p01 - p00) = +Z
                // (p10 - p00) = +X. cross(+Z, +X) = +Y (outward!).
                let edgeAcross = p01 - p00
                let edgeAlong = p10 - p00
                let rawNormal = simd_cross(edgeAcross, edgeAlong)
                let normalLen = simd_length(rawNormal)
                let normal = normalLen > 1e-7 ? (rawNormal / normalLen) : SIMD3<Float>(0, 1, 0)
                let tangLen = simd_length(edgeAlong)
                let tangDir = tangLen > 1e-7 ? (edgeAlong / tangLen) : SIMD3<Float>(1, 0, 0)
                let tangent = SIMD4<Float>(tangDir.x, tangDir.y, tangDir.z, 1)

                let u0 = Float(i) / Float(n - 1)
                let u1 = Float(i + 1) / Float(n - 1)
                let v0 = Float(face) / Float(ringCount)
                let v1 = Float(face + 1) / Float(ringCount)

                let base = UInt32(vertices.count)
                vertices.append(StageVertex(position: p00, normal: normal, tangent: tangent, uv0: SIMD2<Float>(u0, v0), color: useColor))
                vertices.append(StageVertex(position: p01, normal: normal, tangent: tangent, uv0: SIMD2<Float>(u0, v1), color: useColor))
                vertices.append(StageVertex(position: p11, normal: normal, tangent: tangent, uv0: SIMD2<Float>(u1, v1), color: useColor))
                vertices.append(StageVertex(position: p10, normal: normal, tangent: tangent, uv0: SIMD2<Float>(u1, v0), color: useColor))

                // CCW for normal = cross(p01 - p00, p10 - p00): (p00, p01, p11) and (p00, p11, p10)
                indices.append(contentsOf: [base, base + 1, base + 2, base, base + 2, base + 3])
            }
        }

        // Start cap (facing -tangent)
        do {
            let center = points[0]
            let tanDir = simd_normalize(points[1] - points[0])
            let capNormal = -tanDir
            let capBase = UInt32(vertices.count)
            vertices.append(StageVertex(position: center, normal: capNormal, uv0: SIMD2<Float>(0.5, 0.5), color: color))
            for k in 0..<ringCount {
                vertices.append(StageVertex(position: rings[0][k], normal: capNormal, uv0: .zero, color: profileOffsets[k].2))
            }
            for k in 0..<ringCount {
                let cur = capBase + 1 + UInt32(k)
                let nxt = capBase + 1 + UInt32((k + 1) % ringCount)
                // Viewed from -X, face 0->1 goes from -Z to +Z (CCW around -X!)
                indices.append(contentsOf: [capBase, cur, nxt])
            }
        }

        // End cap (facing +tangent)
        do {
            let center = points[n - 1]
            let tanDir = simd_normalize(points[n - 1] - points[n - 2])
            let capNormal = tanDir
            let capBase = UInt32(vertices.count)
            vertices.append(StageVertex(position: center, normal: capNormal, uv0: SIMD2<Float>(0.5, 0.5), color: crestColor))
            for k in 0..<ringCount {
                vertices.append(StageVertex(position: rings[n - 1][k], normal: capNormal, uv0: .zero, color: profileOffsets[k].2))
            }
            for k in 0..<ringCount {
                let cur = capBase + 1 + UInt32(k)
                let nxt = capBase + 1 + UInt32((k + 1) % ringCount)
                indices.append(contentsOf: [capBase, nxt, cur])
            }
        }

        var mat = material
        mat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        mat.usesVertexColor = true

        return makeMesh(device: device, vertices: vertices, indices: indices, primitiveType: .triangle, material: mat)
    }

    /// Translucent glowing vertical curtain dropping from the price ribbon to `floorY`.
    static func makeAreaCurtain(
        device: MTLDevice,
        points: [SIMD3<Float>],
        floorY: Float,
        topColor: SIMD4<Float>,
        bottomColor: SIMD4<Float>
    ) -> StageMesh? {
        guard points.count >= 2 else { return nil }

        let n = points.count
        var vertices: [StageVertex] = []
        var indices: [UInt32] = []
        vertices.reserveCapacity(n * 2)
        indices.reserveCapacity((n - 1) * 6)

        for i in 0..<n {
            let p = points[i]
            let u = Float(i) / Float(n - 1)
            let topPos = p
            let botPos = SIMD3<Float>(p.x, floorY, p.z)
            let normal = SIMD3<Float>(0, 0, 1)

            vertices.append(StageVertex(position: botPos, normal: normal, uv0: SIMD2<Float>(u, 1.0), color: bottomColor))
            vertices.append(StageVertex(position: topPos, normal: normal, uv0: SIMD2<Float>(u, 0.0), color: topColor))
        }

        for i in 0..<(n - 1) {
            let b0 = UInt32(i * 2)
            let t0 = b0 + 1
            let b1 = b0 + 2
            let t1 = b0 + 3
            indices.append(contentsOf: [b0, b1, t1, b0, t1, t0])
        }

        var mat = StageMaterial()
        mat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        mat.opacity = 1.0
        mat.doubleSided = true
        mat.usesVertexColor = true
        mat.unlit = true

        return makeMesh(device: device, vertices: vertices, indices: indices, primitiveType: .triangle, material: mat)
    }

    static func makeBillboardQuad(
        device: MTLDevice,
        width: Float,
        height: Float,
        texture: MTLTexture
    ) -> StageMesh? {
        let hw = width * 0.5
        let hh = height * 0.5
        let normal = SIMD3<Float>(0, 0, 1)
        let tangent = SIMD4<Float>(1, 0, 0, 1)

        // Top-down Metal/UIKit texture coordinates: (0,0) top-left, (1,1) bottom-right
        let vertices: [StageVertex] = [
            StageVertex(position: SIMD3<Float>(-hw, -hh, 0), normal: normal, tangent: tangent, uv0: SIMD2<Float>(0, 1)),
            StageVertex(position: SIMD3<Float>(hw, -hh, 0), normal: normal, tangent: tangent, uv0: SIMD2<Float>(1, 1)),
            StageVertex(position: SIMD3<Float>(hw, hh, 0), normal: normal, tangent: tangent, uv0: SIMD2<Float>(1, 0)),
            StageVertex(position: SIMD3<Float>(-hw, hh, 0), normal: normal, tangent: tangent, uv0: SIMD2<Float>(0, 0))
        ]
        let indices: [UInt32] = [0, 1, 2, 0, 2, 3]

        var mat = StageMaterial()
        mat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        mat.opacity = 1.0
        mat.doubleSided = true
        mat.unlit = true
        mat.albedoTexture = texture

        return makeMesh(device: device, vertices: vertices, indices: indices, primitiveType: .triangle, material: mat)
    }

    /// Floating depth motes distributed across the folded stage volume to reinforce parallax depth cues.
    static func makeMotes(
        device: MTLDevice,
        count: Int = 70,
        seed: UInt64 = 42
    ) -> StageMesh? {
        guard count > 0 else { return nil }

        var state = seed == 0 ? 0x9E37_79B9_7F4A_7C15 : seed
        func nextUnitFloat() -> Float {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z = z ^ (z >> 31)
            return Float(z & 0x00FF_FFFF) / Float(0x0100_0000)
        }

        var vertices: [StageVertex] = []
        var indices: [UInt32] = []
        vertices.reserveCapacity(count)
        indices.reserveCapacity(count)

        for i in 0..<count {
            let x = (nextUnitFloat() * 2.0 - 1.0) * 0.048
            let y = 0.005 + nextUnitFloat() * 0.052
            let z = 0.006 + nextUnitFloat() * 0.058

            let phase = nextUnitFloat() * Float.pi * 2.0
            let sizeScale = 0.7 + nextUnitFloat() * 0.9
            let driftSpeed = 0.35 + nextUnitFloat() * 0.65
            let brightness = 0.45 + nextUnitFloat() * 0.55

            vertices.append(StageVertex(
                position: SIMD3<Float>(x, y, z),
                normal: SIMD3<Float>(driftSpeed, 1.0, 0.0),
                tangent: SIMD4<Float>(1, 0, 0, 1),
                uv0: SIMD2<Float>(phase, sizeScale),
                color: SIMD4<Float>(brightness, brightness, brightness, 0.55 + 0.35 * brightness)
            ))
            indices.append(UInt32(i))
        }

        var mat = StageMaterial()
        mat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        mat.usesVertexColor = true
        mat.unlit = true
        mat.doubleSided = true

        return makeMesh(device: device, vertices: vertices, indices: indices, primitiveType: .point, material: mat)
    }

    /// High-DPI crisp translucent badge texture rendered with CoreText / CoreGraphics.
    static func makeTextTexture(
        device: MTLDevice,
        title: String,
        subtitle: String?,
        accentColor: UIColor,
        widthPx: Int = 512,
        heightPx: Int = 160
    ) -> MTLTexture? {
        let w = max(64, widthPx)
        let h = max(32, heightPx)
        let size = CGSize(width: w, height: h)

        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        format.opaque = false
        format.preferredRange = .standard

        let renderer = UIGraphicsImageRenderer(size: size, format: format)
        let image = renderer.image { ctx in
            let cg = ctx.cgContext
            let rect = CGRect(origin: .zero, size: size)
            cg.clear(rect)

            // Sleek dark translucent glass plate with rounded corners + subtle accent rim
            let insetRect = rect.insetBy(dx: 4, dy: 4)
            let cornerRadius = min(insetRect.height * 0.28, 28.0)
            let platePath = UIBezierPath(roundedRect: insetRect, cornerRadius: cornerRadius)

            UIColor(red: 0.03, green: 0.05, blue: 0.08, alpha: 0.80).setFill()
            platePath.fill()

            accentColor.withAlphaComponent(0.65).setStroke()
            platePath.lineWidth = 3.0
            platePath.stroke()

            // Subtle left accent bar inside pill
            let barWidth: CGFloat = 8.0
            let barRect = CGRect(
                x: insetRect.minX + 16,
                y: insetRect.minY + 18,
                width: barWidth,
                height: insetRect.height - 36
            )
            let barPath = UIBezierPath(roundedRect: barRect, cornerRadius: 4.0)
            accentColor.setFill()
            barPath.fill()

            let textLeft = barRect.maxX + 18
            let textWidth = insetRect.maxX - textLeft - 18

            let hasSubtitle = (subtitle != nil && !(subtitle?.isEmpty ?? true))

            let titleFontSize: CGFloat = hasSubtitle ? CGFloat(h) * 0.34 : CGFloat(h) * 0.44
            let titleFont = UIFont.monospacedDigitSystemFont(ofSize: titleFontSize, weight: .bold)
            let titleParagraph = NSMutableParagraphStyle()
            titleParagraph.lineBreakMode = .byTruncatingTail

            let titleAttrs: [NSAttributedString.Key: Any] = [
                .font: titleFont,
                .foregroundColor: UIColor(white: 0.98, alpha: 1.0),
                .paragraphStyle: titleParagraph
            ]

            let titleNS = title as NSString
            let titleBounding = titleNS.boundingRect(
                with: CGSize(width: textWidth, height: CGFloat(h)),
                options: [.usesLineFragmentOrigin, .usesFontLeading],
                attributes: titleAttrs,
                context: nil
            )

            if let subtitle, hasSubtitle {
                let subFontSize = CGFloat(h) * 0.22
                let subFont = UIFont.monospacedDigitSystemFont(ofSize: subFontSize, weight: .semibold)
                let subAttrs: [NSAttributedString.Key: Any] = [
                    .font: subFont,
                    .foregroundColor: accentColor,
                    .paragraphStyle: titleParagraph
                ]
                let subNS = subtitle as NSString
                let subBounding = subNS.boundingRect(
                    with: CGSize(width: textWidth, height: CGFloat(h)),
                    options: [.usesLineFragmentOrigin, .usesFontLeading],
                    attributes: subAttrs,
                    context: nil
                )

                let spacing: CGFloat = 4.0
                let totalH = titleBounding.height + spacing + subBounding.height
                let startY = (CGFloat(h) - totalH) * 0.5

                titleNS.draw(
                    in: CGRect(x: textLeft, y: startY, width: textWidth, height: titleBounding.height + 4),
                    withAttributes: titleAttrs
                )
                subNS.draw(
                    in: CGRect(x: textLeft, y: startY + titleBounding.height + spacing, width: textWidth, height: subBounding.height + 4),
                    withAttributes: subAttrs
                )
            } else {
                let startY = (CGFloat(h) - titleBounding.height) * 0.5
                titleNS.draw(
                    in: CGRect(x: textLeft, y: startY, width: textWidth, height: titleBounding.height + 4),
                    withAttributes: titleAttrs
                )
            }
        }

        guard let cgImage = image.cgImage else { return nil }

        let bytesPerRow = w * 4
        var rawBytes = [UInt8](repeating: 0, count: bytesPerRow * h)
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue

        guard let bitmapCtx = CGContext(
            data: &rawBytes,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            return nil
        }

        bitmapCtx.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))

        // Unpremultiply so standard `.sourceAlpha` / `.oneMinusSourceAlpha` blending has zero dark edge fringes
        for idx in stride(from: 0, to: rawBytes.count, by: 4) {
            let a = rawBytes[idx + 3]
            if a > 0 && a < 255 {
                let invA = 255.0 / Float(a)
                rawBytes[idx] = UInt8(min(255, Int(Float(rawBytes[idx]) * invA + 0.5)))
                rawBytes[idx + 1] = UInt8(min(255, Int(Float(rawBytes[idx + 1]) * invA + 0.5)))
                rawBytes[idx + 2] = UInt8(min(255, Int(Float(rawBytes[idx + 2]) * invA + 0.5)))
            }
        }

        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm_srgb,
            width: w,
            height: h,
            mipmapped: false
        )
        desc.usage = [.shaderRead]
        desc.storageMode = .shared

        guard let texture = device.makeTexture(descriptor: desc) else { return nil }
        rawBytes.withUnsafeBytes { ptr in
            texture.replace(
                region: MTLRegionMake2D(0, 0, w, h),
                mipmapLevel: 0,
                withBytes: ptr.baseAddress!,
                bytesPerRow: bytesPerRow
            )
        }
        return texture
    }
}
