import Foundation
import Metal
import QuartzCore
import simd

// MARK: - GPU Uniform Structs (byte-for-byte matching StageShaders.metal)

private struct FrameUniformsGPU {
    var viewProjection: simd_float4x4
    var lightViewProjection: simd_float4x4
    var eyeStagePos: SIMD4<Float>
    var lightDirAndIntensity: SIMD4<Float>
    var accentAndLook: SIMD4<Float>
    var glowCenterAndParams: SIMD4<Float>
    var stageDims: SIMD4<Float>
    var roomParams: SIMD4<Float>
}

private struct ObjectUniformsGPU {
    var modelMatrix: simd_float4x4
    var normalMatrix: simd_float4x4
    var baseColor: SIMD4<Float>
    var emissiveAndOpacity: SIMD4<Float>
    var pbrParams: SIMD4<Float>
    var hologramTintAndFlags: SIMD4<Float>
    var materialFlags: SIMD4<UInt32>
    var holoTransmissionParams: SIMD4<Float>
    var holoTransmissionExtra: SIMD4<Float>
}

private struct DeformParamsGPU {
    var vertexCount: UInt32
    var jointCount: UInt32
    var hasMorphs: UInt32
    var hasSkinning: UInt32
}

private enum MaterialFlagBits {
    static let usesVertexColor: UInt32 = 1 << 0
    static let unlit: UInt32           = 1 << 1
    static let hasAlbedoTex: UInt32    = 1 << 2
    static let hasNormalTex: UInt32    = 1 << 3
    static let hasRoughnessTex: UInt32 = 1 << 4
    static let hasMetallicTex: UInt32  = 1 << 5
    static let hasEmissiveTex: UInt32  = 1 << 6
    static let stageGridFloor: UInt32    = 1 << 7
    static let stageGridWall: UInt32     = 1 << 8
    static let clipBelowFadeMinY: UInt32 = 1 << 9
    static let alphaMask: UInt32         = 1 << 10
}

// MARK: - Flattened Draw Item

private struct RenderDrawItem {
    let mesh: StageMesh
    let submesh: StageSubmesh
    let worldMatrix: simd_float4x4
    let normalMatrix: simd_float4x4
    let worldCenter: SIMD3<Float>
    let castsShadow: Bool
    let receivesReflection: Bool
    let passTag: StagePassTag
    let jointMatrices: [simd_float4x4]?
    let avatarSortGroupID: Int
    let usesPreDeformedBuffer: Bool
}

private struct DeformMeshTask {
    let mesh: StageMesh
    let blendshapeWeights: [Float]?
    let jointMatrices: [simd_float4x4]?
}

// MARK: - Stage Renderer Initialization Errors

enum StageRendererInitError: LocalizedError, Sendable {
    case commandQueueUnavailable
    case shaderLibraryUnavailable(details: String)
    case missingShaderFunction(name: String)
    case pipelineCreationFailed(name: String, underlyingError: String)
    case depthStencilCreationFailed(name: String)
    case samplerCreationFailed(name: String)
    case textureCreationFailed(name: String)

    var errorDescription: String? {
        switch self {
        case .commandQueueUnavailable:
            return "Unable to create a Metal command queue on this GPU."
        case .shaderLibraryUnavailable(let details):
            return "Unable to load or compile Metal stage shaders: \(details)"
        case .missingShaderFunction(let name):
            return "Required Metal shader function '\(name)' was not found in the shader library."
        case .pipelineCreationFailed(let name, let underlyingError):
            return "Failed to build Metal render pipeline '\(name)': \(underlyingError)"
        case .depthStencilCreationFailed(let name):
            return "Failed to create Metal depth-stencil state '\(name)'."
        case .samplerCreationFailed(let name):
            return "Failed to create Metal sampler state '\(name)'."
        case .textureCreationFailed(let name):
            return "Failed to allocate Metal texture '\(name)'."
        }
    }
}

// MARK: - Dual-Viewport Metal Stage Renderer

@MainActor
final class StageRenderer {
    let device: MTLDevice
    let commandQueue: MTLCommandQueue

    // Pass 0 GPU compute deformation pipeline (sparse FP16 morph targets + DQS skinning)
    private let deformAvatarMeshPipeline: MTLComputePipelineState

    // Render pipeline states (static + skinned variants where applicable)
    private let shadowPipelineStatic: MTLRenderPipelineState
    private let shadowPipelineSkinned: MTLRenderPipelineState
    private let shadowMaskPipelineStatic: MTLRenderPipelineState
    private let shadowMaskPipelineSkinned: MTLRenderPipelineState
    private let stageGridPipeline: MTLRenderPipelineState
    private let solidOpaquePipelineStatic: MTLRenderPipelineState
    private let solidOpaquePipelineSkinned: MTLRenderPipelineState
    private let solidTranslucentPipelineStatic: MTLRenderPipelineState
    private let solidTranslucentPipelineSkinned: MTLRenderPipelineState
    private let solidReflectionPipelineStatic: MTLRenderPipelineState
    private let solidReflectionPipelineSkinned: MTLRenderPipelineState
    private let hologramDepthPipelineStatic: MTLRenderPipelineState
    private let hologramDepthPipelineSkinned: MTLRenderPipelineState
    private let hologramColorPipelineStatic: MTLRenderPipelineState
    private let hologramColorPipelineSkinned: MTLRenderPipelineState
    private let avatarDepthPrepassPipelineStatic: MTLRenderPipelineState
    private let avatarDepthPrepassPipelineSkinned: MTLRenderPipelineState
    private let avatarTransmissionPipelineStatic: MTLRenderPipelineState
    private let avatarTransmissionPipelineSkinned: MTLRenderPipelineState
    private let wireframePipeline: MTLRenderPipelineState
    private let billboardPipeline: MTLRenderPipelineState
    private let motePipeline: MTLRenderPipelineState

    // Triple-buffered dynamic GPU buffers for arbitrary-size joint palettes (>=256 joints) and 52-channel morph weights
    private static let inFlightRingSlots = 3
    private var frameRingIndex: Int = 0
    private var jointPaletteBuffers: [MTLBuffer]
    private var jointPaletteOffset: Int = 0
    private var blendshapeWeightsBuffers: [MTLBuffer]
    private var blendshapeWeightsOffset: Int = 0

    // Fallback dummy buffers bound when a compute deformation pass omits optional streams
    private let dummySkinBuffer: MTLBuffer
    private let dummyMorphOffsetsBuffer: MTLBuffer
    private let dummyMorphDeltasBuffer: MTLBuffer
    private let dummyJointBuffer: MTLBuffer
    private let zeroBlendshapeWeightsBuffer: MTLBuffer

    // Depth stencil states
    private let depthWriteLess: MTLDepthStencilState
    private let depthWriteLessEqual: MTLDepthStencilState
    private let depthReadOnlyLessEqual: MTLDepthStencilState

    // Samplers & 1x1 fallback textures
    private let linearSampler: MTLSamplerState
    private let clampSampler: MTLSamplerState
    private let shadowSampler: MTLSamplerState
    private let whiteSRGBTexture: MTLTexture
    private let whiteLinearTexture: MTLTexture
    private let flatNormalTexture: MTLTexture

    // Shadow map (1024x1024 depth32Float)
    private let shadowMapTexture: MTLTexture
    private let shadowMapSize: Int = 1024

    // Dynamic drawable-matched depth buffer
    private var depthTexture: MTLTexture?
    private var depthTextureWidth: Int = 0
    private var depthTextureHeight: Int = 0

    // Cached stage floor, back wall, and curved-band overlay meshes
    private var cachedGeometryKey: FoldedStageGeometry?
    private var floorQuadMesh: StageMesh?
    private var wallQuadMesh: StageMesh?
    private var curvedBandOverlayMesh: StageMesh?

    // Key light direction (stage-space unit vector pointing TOWARD bright overhead front-right softbox)
    nonisolated static let defaultKeyLightDirection = simd_normalize(SIMD3<Float>(0.28, 0.90, 0.42))
    private let keyLightDirection = StageRenderer.defaultKeyLightDirection

    init(device: MTLDevice) throws {
        self.device = device
        guard let queue = device.makeCommandQueue() else {
            throw StageRendererInitError.commandQueueUnavailable
        }
        self.commandQueue = queue

        let library = try Self.loadShaderLibrary(device: device)

        // Function-constant specialized vertex functions (static vs skinned)
        let stageVertStatic = try Self.makeSpecializedFunction(library: library, name: "stageVertex", hasSkinning: false)
        let stageVertSkinned = try Self.makeSpecializedFunction(library: library, name: "stageVertex", hasSkinning: true)
        let shadowVertStatic = try Self.makeSpecializedFunction(library: library, name: "shadowVertex", hasSkinning: false)
        let shadowVertSkinned = try Self.makeSpecializedFunction(library: library, name: "shadowVertex", hasSkinning: true)
        let shadowMaskVertStatic = try Self.makeSpecializedFunction(library: library, name: "shadowMaskVertex", hasSkinning: false)
        let shadowMaskVertSkinned = try Self.makeSpecializedFunction(library: library, name: "shadowMaskVertex", hasSkinning: true)

        func requireFunction(_ name: String) throws -> MTLFunction {
            guard let fn = library.makeFunction(name: name) else {
                throw StageRendererInitError.missingShaderFunction(name: name)
            }
            return fn
        }

        let deformKernel = try requireFunction("deformAvatarMeshKernel")
        do {
            self.deformAvatarMeshPipeline = try device.makeComputePipelineState(function: deformKernel)
        } catch {
            throw StageRendererInitError.pipelineCreationFailed(
                name: "deformAvatarMeshKernel",
                underlyingError: error.localizedDescription
            )
        }

        let shadowMaskFrag = try requireFunction("shadowMaskFragment")
        let stageGridFrag = try requireFunction("stageGridFragment")
        let solidFrag = try requireFunction("solidFragment")
        let holoDepthFrag = try requireFunction("hologramDepthFragment")
        let holoColorFrag = try requireFunction("hologramFragment")
        let avatarDepthFrag = try requireFunction("avatarTransmissionDepthFragment")
        let holoTransmissionFrag = try requireFunction("holoTransmissionFragment")
        let wireframeFrag = try requireFunction("wireframeFragment")
        let billboardFrag = try requireFunction("billboardFragment")
        let moteVert = try requireFunction("moteVertex")
        let moteFrag = try requireFunction("moteFragment")

        self.shadowPipelineStatic = try Self.makeShadowPipeline(device: device, name: "shadowStatic", vertex: shadowVertStatic)
        self.shadowPipelineSkinned = try Self.makeShadowPipeline(device: device, name: "shadowSkinned", vertex: shadowVertSkinned)
        self.shadowMaskPipelineStatic = try Self.makeShadowPipeline(device: device, name: "shadowMaskStatic", vertex: shadowMaskVertStatic, fragment: shadowMaskFrag)
        self.shadowMaskPipelineSkinned = try Self.makeShadowPipeline(device: device, name: "shadowMaskSkinned", vertex: shadowMaskVertSkinned, fragment: shadowMaskFrag)

        self.stageGridPipeline = try Self.makeColorPipeline(
            device: device,
            name: "stageGrid",
            vertex: stageVertStatic,
            fragment: stageGridFrag,
            blendMode: .opaque
        )

        self.solidOpaquePipelineStatic = try Self.makeColorPipeline(
            device: device,
            name: "solidOpaqueStatic",
            vertex: stageVertStatic,
            fragment: solidFrag,
            blendMode: .opaque
        )
        self.solidOpaquePipelineSkinned = try Self.makeColorPipeline(
            device: device,
            name: "solidOpaqueSkinned",
            vertex: stageVertSkinned,
            fragment: solidFrag,
            blendMode: .opaque
        )

        self.solidTranslucentPipelineStatic = try Self.makeColorPipeline(
            device: device,
            name: "solidTranslucentStatic",
            vertex: stageVertStatic,
            fragment: solidFrag,
            blendMode: .alpha
        )
        self.solidTranslucentPipelineSkinned = try Self.makeColorPipeline(
            device: device,
            name: "solidTranslucentSkinned",
            vertex: stageVertSkinned,
            fragment: solidFrag,
            blendMode: .alpha
        )

        self.solidReflectionPipelineStatic = try Self.makeColorPipeline(
            device: device,
            name: "solidReflectionStatic",
            vertex: stageVertStatic,
            fragment: solidFrag,
            blendMode: .premultipliedAlpha
        )
        self.solidReflectionPipelineSkinned = try Self.makeColorPipeline(
            device: device,
            name: "solidReflectionSkinned",
            vertex: stageVertSkinned,
            fragment: solidFrag,
            blendMode: .premultipliedAlpha
        )

        self.hologramDepthPipelineStatic = try Self.makeColorPipeline(
            device: device,
            name: "hologramDepthStatic",
            vertex: stageVertStatic,
            fragment: holoDepthFrag,
            blendMode: .depthOnly
        )
        self.hologramDepthPipelineSkinned = try Self.makeColorPipeline(
            device: device,
            name: "hologramDepthSkinned",
            vertex: stageVertSkinned,
            fragment: holoDepthFrag,
            blendMode: .depthOnly
        )

        self.hologramColorPipelineStatic = try Self.makeColorPipeline(
            device: device,
            name: "hologramColorStatic",
            vertex: stageVertStatic,
            fragment: holoColorFrag,
            blendMode: .additiveAlpha
        )
        self.hologramColorPipelineSkinned = try Self.makeColorPipeline(
            device: device,
            name: "hologramColorSkinned",
            vertex: stageVertSkinned,
            fragment: holoColorFrag,
            blendMode: .additiveAlpha
        )

        self.avatarDepthPrepassPipelineStatic = try Self.makeColorPipeline(
            device: device,
            name: "avatarDepthPrepassStatic",
            vertex: stageVertStatic,
            fragment: avatarDepthFrag,
            blendMode: .depthOnly
        )
        self.avatarDepthPrepassPipelineSkinned = try Self.makeColorPipeline(
            device: device,
            name: "avatarDepthPrepassSkinned",
            vertex: stageVertSkinned,
            fragment: avatarDepthFrag,
            blendMode: .depthOnly
        )

        self.avatarTransmissionPipelineStatic = try Self.makeColorPipeline(
            device: device,
            name: "avatarTransmissionStatic",
            vertex: stageVertStatic,
            fragment: holoTransmissionFrag,
            blendMode: .premultipliedAlpha
        )
        self.avatarTransmissionPipelineSkinned = try Self.makeColorPipeline(
            device: device,
            name: "avatarTransmissionSkinned",
            vertex: stageVertSkinned,
            fragment: holoTransmissionFrag,
            blendMode: .premultipliedAlpha
        )

        self.wireframePipeline = try Self.makeColorPipeline(
            device: device,
            name: "wireframe",
            vertex: stageVertStatic,
            fragment: wireframeFrag,
            blendMode: .alpha
        )

        self.billboardPipeline = try Self.makeColorPipeline(
            device: device,
            name: "billboard",
            vertex: stageVertStatic,
            fragment: billboardFrag,
            blendMode: .alpha
        )

        self.motePipeline = try Self.makeColorPipeline(
            device: device,
            name: "motes",
            vertex: moteVert,
            fragment: moteFrag,
            blendMode: .additiveAlpha
        )

        // Depth stencil states
        let dsWriteLessDesc = MTLDepthStencilDescriptor()
        dsWriteLessDesc.depthCompareFunction = .less
        dsWriteLessDesc.isDepthWriteEnabled = true

        let dsWriteLessEqDesc = MTLDepthStencilDescriptor()
        dsWriteLessEqDesc.depthCompareFunction = .lessEqual
        dsWriteLessEqDesc.isDepthWriteEnabled = true

        let dsReadOnlyDesc = MTLDepthStencilDescriptor()
        dsReadOnlyDesc.depthCompareFunction = .lessEqual
        dsReadOnlyDesc.isDepthWriteEnabled = false

        guard let dsWL = device.makeDepthStencilState(descriptor: dsWriteLessDesc) else {
            throw StageRendererInitError.depthStencilCreationFailed(name: "depthWriteLess")
        }
        guard let dsWLE = device.makeDepthStencilState(descriptor: dsWriteLessEqDesc) else {
            throw StageRendererInitError.depthStencilCreationFailed(name: "depthWriteLessEqual")
        }
        guard let dsRO = device.makeDepthStencilState(descriptor: dsReadOnlyDesc) else {
            throw StageRendererInitError.depthStencilCreationFailed(name: "depthReadOnlyLessEqual")
        }
        self.depthWriteLess = dsWL
        self.depthWriteLessEqual = dsWLE
        self.depthReadOnlyLessEqual = dsRO

        // Samplers
        let linDesc = MTLSamplerDescriptor()
        linDesc.minFilter = .linear
        linDesc.magFilter = .linear
        linDesc.mipFilter = .linear
        linDesc.sAddressMode = .repeat
        linDesc.tAddressMode = .repeat
        linDesc.maxAnisotropy = 4

        let clampDesc = MTLSamplerDescriptor()
        clampDesc.minFilter = .linear
        clampDesc.magFilter = .linear
        clampDesc.mipFilter = .notMipmapped
        clampDesc.sAddressMode = .clampToEdge
        clampDesc.tAddressMode = .clampToEdge

        let shadSampDesc = MTLSamplerDescriptor()
        shadSampDesc.minFilter = .linear
        shadSampDesc.magFilter = .linear
        shadSampDesc.mipFilter = .notMipmapped
        shadSampDesc.sAddressMode = .clampToEdge
        shadSampDesc.tAddressMode = .clampToEdge
        shadSampDesc.compareFunction = .lessEqual

        guard let linSamp = device.makeSamplerState(descriptor: linDesc) else {
            throw StageRendererInitError.samplerCreationFailed(name: "linearSampler")
        }
        guard let clampSamp = device.makeSamplerState(descriptor: clampDesc) else {
            throw StageRendererInitError.samplerCreationFailed(name: "clampSampler")
        }
        guard let shadSamp = device.makeSamplerState(descriptor: shadSampDesc) else {
            throw StageRendererInitError.samplerCreationFailed(name: "shadowSampler")
        }
        self.linearSampler = linSamp
        self.clampSampler = clampSamp
        self.shadowSampler = shadSamp

        // 1x1 fallback textures
        guard let wSRGB = Self.makeSolid1x1Texture(device: device, pixelFormat: .rgba8Unorm_srgb, rgba: [255, 255, 255, 255]) else {
            throw StageRendererInitError.textureCreationFailed(name: "whiteSRGBFallback")
        }
        guard let wLin = Self.makeSolid1x1Texture(device: device, pixelFormat: .rgba8Unorm, rgba: [255, 255, 255, 255]) else {
            throw StageRendererInitError.textureCreationFailed(name: "whiteLinearFallback")
        }
        guard let fNorm = Self.makeSolid1x1Texture(device: device, pixelFormat: .rgba8Unorm, rgba: [128, 128, 255, 255]) else {
            throw StageRendererInitError.textureCreationFailed(name: "flatNormalFallback")
        }
        self.whiteSRGBTexture = wSRGB
        self.whiteLinearTexture = wLin
        self.flatNormalTexture = fNorm

        // 1024x1024 Shadow Map
        let shadowDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: shadowMapSize,
            height: shadowMapSize,
            mipmapped: false
        )
        shadowDesc.usage = [.renderTarget, .shaderRead]
        shadowDesc.storageMode = .private
        guard let shadowTex = device.makeTexture(descriptor: shadowDesc) else {
            throw StageRendererInitError.textureCreationFailed(name: "shadowMap1024")
        }
        self.shadowMapTexture = shadowTex

        // Triple-buffered shared joint palette buffers (initial 512 joints = 32 KB per ring slot; grows dynamically)
        let initialJointCapacityBytes = 512 * MemoryLayout<simd_float4x4>.stride
        let initialWeightsCapacityBytes = 32 * 256
        var jointRings: [MTLBuffer] = []
        var weightRings: [MTLBuffer] = []
        for slot in 0..<Self.inFlightRingSlots {
            guard let jBuf = device.makeBuffer(length: initialJointCapacityBytes, options: .storageModeShared) else {
                throw StageRendererInitError.pipelineCreationFailed(
                    name: "jointPaletteBuffer[\(slot)]",
                    underlyingError: "Failed to allocate shared joint palette buffer."
                )
            }
            jBuf.label = "JointPaletteRing[\(slot)]"
            jointRings.append(jBuf)

            guard let wBuf = device.makeBuffer(length: initialWeightsCapacityBytes, options: .storageModeShared) else {
                throw StageRendererInitError.pipelineCreationFailed(
                    name: "blendshapeWeightsBuffer[\(slot)]",
                    underlyingError: "Failed to allocate shared blendshape weights buffer."
                )
            }
            wBuf.label = "BlendshapeWeightsRing[\(slot)]"
            weightRings.append(wBuf)
        }
        self.jointPaletteBuffers = jointRings
        self.blendshapeWeightsBuffers = weightRings

        var dummySkin = SkinVertex()
        var dummyOffsets: [UInt32] = [0, 0]
        var dummyDelta = MorphDeltaGPU(shapeIndex: 0, deltaPosition: .zero, deltaNormal: .zero)
        var dummyJoint = matrix_identity_float4x4
        var zeroWeights = [Float](repeating: 0.0, count: 64)

        guard let dSkin = device.makeBuffer(bytes: &dummySkin, length: MemoryLayout<SkinVertex>.stride, options: .storageModeShared),
              let dOff = device.makeBuffer(bytes: &dummyOffsets, length: dummyOffsets.count * MemoryLayout<UInt32>.stride, options: .storageModeShared),
              let dDelta = device.makeBuffer(bytes: &dummyDelta, length: MemoryLayout<MorphDeltaGPU>.stride, options: .storageModeShared),
              let dJoint = device.makeBuffer(bytes: &dummyJoint, length: MemoryLayout<simd_float4x4>.stride, options: .storageModeShared),
              let zWeights = device.makeBuffer(bytes: &zeroWeights, length: 256, options: .storageModeShared)
        else {
            throw StageRendererInitError.pipelineCreationFailed(
                name: "deformDummyBuffers",
                underlyingError: "Failed to allocate fallback compute buffers."
            )
        }
        self.dummySkinBuffer = dSkin
        self.dummyMorphOffsetsBuffer = dOff
        self.dummyMorphDeltasBuffer = dDelta
        self.dummyJointBuffer = dJoint
        self.zeroBlendshapeWeightsBuffer = zWeights
    }

    // MARK: - Defensive Rendering Safety Helpers

    /// Computes a strictly in-bounds integer viewport split row even if `splitFraction` is NaN, infinite, or extreme.
    nonisolated static func safeViewportSplitPixel(splitFraction: Float, textureHeight: Int) -> Int {
        guard textureHeight > 2 else { return max(1, textureHeight / 2) }
        let safeFraction = splitFraction.isFinite ? min(max(Double(splitFraction), 0.15), 0.85) : 0.5
        let rawPx = Int((safeFraction * Double(textureHeight)).rounded())
        return max(1, min(textureHeight - 1, rawPx))
    }

    /// Returns true when a material must be routed to the alpha-blended translucent draw pass in Solid mode:
    /// - `.blend` ALWAYS uses translucent alpha blending (even when `baseColor.w == 1` with partial texture alpha).
    /// - `.mask` stays in the opaque cutout depth-writing pass unless `opacity < 0.99`.
    /// - `.opaque` preserves legacy procedural/ModelIO translucency when `opacity < 0.99` or `baseColor.w < 0.99`.
    nonisolated static func requiresTranslucentBlend(for material: StageMaterial) -> Bool {
        switch material.alphaMode {
        case .blend:
            return true
        case .mask:
            return material.opacity < 0.99
        case .opaque:
            return material.opacity < 0.99 || material.baseColor.w < 0.99
        }
    }

    /// Computes a finite squared distance between two 3D points so back-to-front sorting always obeys strict weak ordering.
    nonisolated static func finiteDistanceSquared(from a: SIMD3<Float>, to b: SIMD3<Float>) -> Float {
        let d = simd_length_squared(a - b)
        return d.isFinite ? d : 0.0
    }

    static func canUseVertexShaderSkinning(
        for mesh: StageMesh,
        jointMatrices: [simd_float4x4]?,
        usesPreDeformedBuffer: Bool
    ) -> Bool {
        !usesPreDeformedBuffer && hasValidSkinning(for: mesh, jointMatrices: jointMatrices)
    }

    private static func isItemVertexShaderSkinned(_ item: RenderDrawItem) -> Bool {
        canUseVertexShaderSkinning(
            for: item.mesh,
            jointMatrices: item.jointMatrices,
            usesPreDeformedBuffer: item.usesPreDeformedBuffer
        )
    }

    private static func activeVertexBuffer(for item: RenderDrawItem) -> MTLBuffer {
        if item.usesPreDeformedBuffer, let deformed = item.mesh.deformedVertexBuffer {
            return deformed
        }
        return item.mesh.vertexBuffer
    }

    private static func alignUp(_ value: Int, to alignment: Int) -> Int {
        (value + (alignment - 1)) & ~(alignment - 1)
    }

    private func advanceFrameRingBuffers() {
        frameRingIndex = (frameRingIndex + 1) % Self.inFlightRingSlots
        jointPaletteOffset = 0
        blendshapeWeightsOffset = 0
    }

    /// Writes `joints` into the current frame's triple-buffered shared `MTLBuffer` slice (supporting >=256 joints with zero `setVertexBytes` 4 KB cap).
    private func allocateJointPaletteSlice(_ joints: [simd_float4x4]) -> (buffer: MTLBuffer, offset: Int)? {
        guard !joints.isEmpty else { return nil }
        let byteCount = joints.count * MemoryLayout<simd_float4x4>.stride
        let alignedOffset = Self.alignUp(jointPaletteOffset, to: 256)

        var ringBuf = jointPaletteBuffers[frameRingIndex]
        let writeOffset: Int
        if alignedOffset + byteCount <= ringBuf.length {
            writeOffset = alignedOffset
        } else {
            let newCapacity = max(ringBuf.length * 2, Self.alignUp(byteCount, to: 4096))
            guard let grown = device.makeBuffer(length: newCapacity, options: .storageModeShared) else {
                return nil
            }
            grown.label = "JointPaletteRing[\(frameRingIndex)]"
            jointPaletteBuffers[frameRingIndex] = grown
            ringBuf = grown
            writeOffset = 0
        }

        joints.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                memcpy(ringBuf.contents().advanced(by: writeOffset), base, byteCount)
            }
        }
        jointPaletteOffset = writeOffset + byteCount
        return (ringBuf, writeOffset)
    }

    /// Writes up to 52 ARKit blendshape weights into a 256-byte-aligned slice of the current frame's shared weight buffer.
    private func allocateBlendshapeWeightsSlice(_ weights: [Float]?) -> (buffer: MTLBuffer, offset: Int) {
        guard let weights, !weights.isEmpty else {
            return (zeroBlendshapeWeightsBuffer, 0)
        }
        let sliceBytes = 256 // 52 floats = 208 bytes, padded to 256-byte Metal buffer alignment
        let alignedOffset = Self.alignUp(blendshapeWeightsOffset, to: 256)

        var ringBuf = blendshapeWeightsBuffers[frameRingIndex]
        let writeOffset: Int
        if alignedOffset + sliceBytes <= ringBuf.length {
            writeOffset = alignedOffset
        } else {
            let newCapacity = max(ringBuf.length * 2, sliceBytes * 16)
            guard let grown = device.makeBuffer(length: newCapacity, options: .storageModeShared) else {
                return (zeroBlendshapeWeightsBuffer, 0)
            }
            grown.label = "BlendshapeWeightsRing[\(frameRingIndex)]"
            blendshapeWeightsBuffers[frameRingIndex] = grown
            ringBuf = grown
            writeOffset = 0
        }

        let dst = ringBuf.contents().advanced(by: writeOffset).assumingMemoryBound(to: Float.self)
        let copyCount = min(weights.count, 52)
        for i in 0..<copyCount {
            let w = weights[i]
            dst[i] = w.isFinite ? w : 0.0
        }
        for i in copyCount..<64 {
            dst[i] = 0.0
        }
        blendshapeWeightsOffset = writeOffset + sliceBytes
        return (ringBuf, writeOffset)
    }

    private func bindJointMatrices(_ joints: [simd_float4x4], to encoder: MTLRenderCommandEncoder) {
        guard let slice = allocateJointPaletteSlice(joints) else { return }
        encoder.setVertexBuffer(slice.buffer, offset: slice.offset, index: 4)
    }

    private func ensureDeformedVertexBuffer(for mesh: StageMesh) -> MTLBuffer? {
        let requiredBytes = mesh.vertexCount * MemoryLayout<StageVertex>.stride
        guard requiredBytes > 0 else { return nil }
        if let existing = mesh.deformedVertexBuffer, existing.length >= requiredBytes {
            return existing
        }
        guard let buffer = device.makeBuffer(length: requiredBytes, options: .storageModeShared) else {
            return nil
        }
        buffer.label = "DeformedStageVertices(\(mesh.vertexCount))"
        mesh.deformedVertexBuffer = buffer
        return buffer
    }

    private static func hasValidMorphTargets(for mesh: StageMesh) -> Bool {
        guard let morphSet = mesh.morphTargetSet,
              morphSet.deltaCount > 0,
              morphSet.vertexCount == mesh.vertexCount,
              mesh.vertexCount > 0
        else {
            return false
        }
        let requiredOffsetsBytes = (mesh.vertexCount + 1) * MemoryLayout<UInt32>.stride
        let requiredDeltasBytes = morphSet.deltaCount * MemoryLayout<MorphDeltaGPU>.stride
        return morphSet.vertexDeltaOffsets.length >= requiredOffsetsBytes
            && morphSet.deltasBuffer.length >= requiredDeltasBytes
    }

    private static func hasValidSkinning(for mesh: StageMesh, jointMatrices: [simd_float4x4]?) -> Bool {
        guard let skinBuf = mesh.skinBuffer,
              let joints = jointMatrices,
              !joints.isEmpty,
              mesh.vertexCount > 0
        else {
            return false
        }
        let requiredSkinBytes = mesh.vertexCount * MemoryLayout<SkinVertex>.stride
        return skinBuf.length >= requiredSkinBytes
    }

    private func encodeDeformationPass(commandBuffer: MTLCommandBuffer, tasks: [DeformMeshTask]) {
        guard !tasks.isEmpty else { return }
        guard let computeEncoder = commandBuffer.makeComputeCommandEncoder() else { return }
        computeEncoder.label = "AvatarMorphSkinPass0"
        computeEncoder.setComputePipelineState(deformAvatarMeshPipeline)

        let threadsPerGroup = max(1, min(deformAvatarMeshPipeline.maxTotalThreadsPerThreadgroup, 256))

        for task in tasks {
            let mesh = task.mesh
            guard mesh.vertexCount > 0, let deformedBuffer = ensureDeformedVertexBuffer(for: mesh) else { continue }

            let morphSet = mesh.morphTargetSet
            let hasMorphs = Self.hasValidMorphTargets(for: mesh)
            let hasSkinning = Self.hasValidSkinning(for: mesh, jointMatrices: task.jointMatrices)

            let weightsSlice = allocateBlendshapeWeightsSlice(hasMorphs ? task.blendshapeWeights : nil)
            let jointsSlice: (buffer: MTLBuffer, offset: Int)
            let jointCount: UInt32
            if hasSkinning, let joints = task.jointMatrices, let slice = allocateJointPaletteSlice(joints) {
                jointsSlice = slice
                jointCount = UInt32(joints.count)
            } else {
                jointsSlice = (dummyJointBuffer, 0)
                jointCount = 0
            }

            var params = DeformParamsGPU(
                vertexCount: UInt32(mesh.vertexCount),
                jointCount: jointCount,
                hasMorphs: hasMorphs ? 1 : 0,
                hasSkinning: (hasSkinning && jointCount > 0) ? 1 : 0
            )

            computeEncoder.setBuffer(mesh.vertexBuffer, offset: 0, index: 0)
            computeEncoder.setBuffer(deformedBuffer, offset: 0, index: 1)
            computeEncoder.setBuffer(hasSkinning ? (mesh.skinBuffer ?? dummySkinBuffer) : dummySkinBuffer, offset: 0, index: 2)
            computeEncoder.setBuffer(hasMorphs ? (morphSet?.vertexDeltaOffsets ?? dummyMorphOffsetsBuffer) : dummyMorphOffsetsBuffer, offset: 0, index: 3)
            computeEncoder.setBuffer(hasMorphs ? (morphSet?.deltasBuffer ?? dummyMorphDeltasBuffer) : dummyMorphDeltasBuffer, offset: 0, index: 4)
            computeEncoder.setBuffer(weightsSlice.buffer, offset: weightsSlice.offset, index: 5)
            computeEncoder.setBuffer(jointsSlice.buffer, offset: jointsSlice.offset, index: 6)
            computeEncoder.setBytes(&params, length: MemoryLayout<DeformParamsGPU>.stride, index: 7)

            let groupCount = (mesh.vertexCount + threadsPerGroup - 1) / threadsPerGroup
            computeEncoder.dispatchThreadgroups(
                MTLSize(width: groupCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: threadsPerGroup, height: 1, depth: 1)
            )
        }

        computeEncoder.endEncoding()
    }

    /// Executes Pass 0 GPU morph + DQS deformation synchronously for every deformable mesh under `rootNode`.
    /// Intended for unit tests and offline verification of `StageMesh.deformedVertexBuffer`.
    @discardableResult
    func runDeformationPassNow(for rootNode: StageNode) -> Bool {
        advanceFrameRingBuffers()

        var opaqueItems: [RenderDrawItem] = []
        var translucentItems: [RenderDrawItem] = []
        var avatarTransmissionItems: [RenderDrawItem] = []
        var wireframeItems: [RenderDrawItem] = []
        var billboardItems: [RenderDrawItem] = []
        var moteItems: [RenderDrawItem] = []
        var shadowCasters: [RenderDrawItem] = []
        var deformTasks: [DeformMeshTask] = []
        var seenDeformMeshes: Set<ObjectIdentifier> = []

        collectDrawItems(
            node: rootNode,
            parentTransform: matrix_identity_float4x4,
            opaque: &opaqueItems,
            translucent: &translucentItems,
            avatarTransmission: &avatarTransmissionItems,
            wireframe: &wireframeItems,
            billboard: &billboardItems,
            mote: &moteItems,
            shadowCasters: &shadowCasters,
            deformTasks: &deformTasks,
            seenDeformMeshes: &seenDeformMeshes
        )

        guard !deformTasks.isEmpty, let commandBuffer = commandQueue.makeCommandBuffer() else {
            return false
        }
        commandBuffer.label = "HoloAvatarDeformPassSync"
        encodeDeformationPass(commandBuffer: commandBuffer, tasks: deformTasks)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        return commandBuffer.status == .completed
    }

    // MARK: - Main Frame Render Entry

    func render(
        drawable: CAMetalDrawable,
        geometry: FoldedStageGeometry,
        eyeStagePos: SIMD3<Float>,
        look: StageLook,
        content: StageContent,
        calibration: CalibrationSettings,
        time: Float,
        dt: Float,
        stageAnchorOffset: SIMD3<Float> = .zero,
        onPresented: @escaping @Sendable (CFTimeInterval) -> Void
    ) {
        _ = dt
        let colorTex = drawable.texture
        let texWidth = colorTex.width
        let texHeight = colorTex.height
        guard texWidth > 2, texHeight > 2 else { return }

        ensureDepthTexture(width: texWidth, height: texHeight)
        guard let depthTexture else { return }

        content.rebuildGeometryIfNeeded(device: device, geometry: geometry)
        rebuildStageQuadsIfNeeded(geometry: geometry)
        advanceFrameRingBuffers()

        let safeStageOffset = SIMD3<Float>(
            stageAnchorOffset.x.isFinite ? stageAnchorOffset.x : 0.0,
            stageAnchorOffset.y.isFinite ? stageAnchorOffset.y : 0.0,
            stageAnchorOffset.z.isFinite ? stageAnchorOffset.z : 0.0
        )
        let stageOffsetMatrix = Self.translationMatrix(safeStageOffset)

        // Flatten scene graph once per frame (uniformly translated by stageAnchorOffset across wall & floor)
        var opaqueItems: [RenderDrawItem] = []
        var translucentItems: [RenderDrawItem] = []
        var avatarTransmissionItems: [RenderDrawItem] = []
        var wireframeItems: [RenderDrawItem] = []
        var billboardItems: [RenderDrawItem] = []
        var moteItems: [RenderDrawItem] = []
        var shadowCasters: [RenderDrawItem] = []
        var deformTasks: [DeformMeshTask] = []
        var seenDeformMeshes: Set<ObjectIdentifier> = []

        collectDrawItems(
            node: content.rootNode,
            parentTransform: stageOffsetMatrix,
            opaque: &opaqueItems,
            translucent: &translucentItems,
            avatarTransmission: &avatarTransmissionItems,
            wireframe: &wireframeItems,
            billboard: &billboardItems,
            mote: &moteItems,
            shadowCasters: &shadowCasters,
            deformTasks: &deformTasks,
            seenDeformMeshes: &seenDeformMeshes
        )

        // Sort translucent and billboard items back-to-front relative to active eye (NaN-safe strict weak ordering)
        translucentItems.sort {
            Self.finiteDistanceSquared(from: $0.worldCenter, to: eyeStagePos) >
                Self.finiteDistanceSquared(from: $1.worldCenter, to: eyeStagePos)
        }
        billboardItems.sort {
            Self.finiteDistanceSquared(from: $0.worldCenter, to: eyeStagePos) >
                Self.finiteDistanceSquared(from: $1.worldCenter, to: eyeStagePos)
        }

        // Group `.avatarTransmission` submeshes by `avatarSortGroupID` and sort groups back-to-front from `eyeStagePos`
        let sortedAvatarGroups = Self.sortAvatarGroupsBackToFront(
            items: avatarTransmissionItems,
            eyeStagePos: eyeStagePos
        )

        let lightVP = computeLightViewProjection(geometry: geometry, stageAnchorOffset: safeStageOffset)

        guard let commandBuffer = commandQueue.makeCommandBuffer() else { return }
        commandBuffer.label = "GhostlightFrame"

        // ------------------------------------------------------------------
        // PASS 0: GPU Compute Sparse FP16 Morph Targets + DQS Skinning (ONCE per frame)
        // ------------------------------------------------------------------
        encodeDeformationPass(commandBuffer: commandBuffer, tasks: deformTasks)

        // ------------------------------------------------------------------
        // PASS 1: 1024x1024 Directional Shadow Map Pass
        // ------------------------------------------------------------------
        let shadowPassDesc = MTLRenderPassDescriptor()
        shadowPassDesc.depthAttachment.texture = shadowMapTexture
        shadowPassDesc.depthAttachment.loadAction = .clear
        shadowPassDesc.depthAttachment.storeAction = .store
        shadowPassDesc.depthAttachment.clearDepth = 1.0

        if let shadowEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: shadowPassDesc) {
            shadowEncoder.label = "DirectionalShadowPass"
            shadowEncoder.setViewport(MTLViewport(
                originX: 0,
                originY: 0,
                width: Double(shadowMapSize),
                height: Double(shadowMapSize),
                znear: 0.0,
                zfar: 1.0
            ))
            shadowEncoder.setDepthStencilState(depthWriteLess)
            shadowEncoder.setFrontFacing(.counterClockwise)
            shadowEncoder.setDepthBias(1.0, slopeScale: 1.4, clamp: 0.008)

            var shadowFrameUniforms = makeFrameUniforms(
                viewProjection: lightVP,
                lightViewProjection: lightVP,
                eyeStagePos: eyeStagePos,
                geometry: geometry,
                content: content,
                look: look,
                time: time,
                isFloorPanel: false,
                stageAnchorOffset: safeStageOffset
            )
            shadowEncoder.setVertexBytes(&shadowFrameUniforms, length: MemoryLayout<FrameUniformsGPU>.stride, index: 2)
            shadowEncoder.setFragmentSamplerState(linearSampler, index: 0)

            for item in shadowCasters {
                guard item.submesh.primitiveType == .triangle else { continue }
                let isSkinned = Self.isItemVertexShaderSkinned(item)
                let isAlphaMasked = (item.submesh.material.alphaMode == .mask)
                if isAlphaMasked {
                    shadowEncoder.setRenderPipelineState(isSkinned ? shadowMaskPipelineSkinned : shadowMaskPipelineStatic)
                } else {
                    shadowEncoder.setRenderPipelineState(isSkinned ? shadowPipelineSkinned : shadowPipelineStatic)
                }
                shadowEncoder.setCullMode(item.submesh.material.doubleSided ? .none : .back)

                var objUniforms = makeObjectUniforms(
                    modelMatrix: item.worldMatrix,
                    normalMatrix: item.normalMatrix,
                    material: item.submesh.material,
                    reflectionOpacity: 0.0,
                    extraFlags: 0
                )
                shadowEncoder.setVertexBuffer(Self.activeVertexBuffer(for: item), offset: 0, index: 0)
                if isSkinned, let skinBuf = item.mesh.skinBuffer, let joints = item.jointMatrices {
                    shadowEncoder.setVertexBuffer(skinBuf, offset: 0, index: 1)
                    bindJointMatrices(joints, to: shadowEncoder)
                }
                shadowEncoder.setVertexBytes(&objUniforms, length: MemoryLayout<ObjectUniformsGPU>.stride, index: 3)
                if isAlphaMasked {
                    shadowEncoder.setFragmentBytes(&objUniforms, length: MemoryLayout<ObjectUniformsGPU>.stride, index: 3)
                    shadowEncoder.setFragmentTexture(item.submesh.material.albedoTexture ?? whiteSRGBTexture, index: 0)
                }

                shadowEncoder.drawIndexedPrimitives(
                    type: .triangle,
                    indexCount: item.submesh.indexCount,
                    indexType: item.submesh.indexType,
                    indexBuffer: item.submesh.indexBuffer,
                    indexBufferOffset: 0
                )
            }
            shadowEncoder.endEncoding()
        }

        // ------------------------------------------------------------------
        // PASS 2: Single Render Encoder — Dual Off-Axis Panel Viewports
        // ------------------------------------------------------------------
        let mainPassDesc = MTLRenderPassDescriptor()
        mainPassDesc.colorAttachments[0].texture = colorTex
        mainPassDesc.colorAttachments[0].loadAction = .clear
        mainPassDesc.colorAttachments[0].storeAction = .store
        mainPassDesc.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)

        mainPassDesc.depthAttachment.texture = depthTexture
        mainPassDesc.depthAttachment.loadAction = .clear
        mainPassDesc.depthAttachment.storeAction = .dontCare
        mainPassDesc.depthAttachment.clearDepth = 1.0

        if let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: mainPassDesc) {
            encoder.label = "DualViewportStagePass"
            encoder.setFrontFacing(.counterClockwise)

            // Shared fragment samplers & shadow map across both viewports
            encoder.setFragmentSamplerState(linearSampler, index: 0)
            encoder.setFragmentSamplerState(clampSampler, index: 1)
            encoder.setFragmentSamplerState(shadowSampler, index: 2)
            encoder.setFragmentTexture(shadowMapTexture, index: 5)

            // Exact disjoint integer-aligned viewport/scissor slices along geometry.splitFraction (NaN-safe)
            let splitPx = Self.safeViewportSplitPixel(splitFraction: geometry.splitFraction, textureHeight: texHeight)

            let panelSlices: [(panel: PanelQuad, x: Int, y: Int, w: Int, h: Int, isFloor: Bool)] = [
                (geometry.wallPanel, 0, 0, texWidth, splitPx, false),
                (geometry.floorPanel, 0, splitPx, texWidth, texHeight - splitPx, true)
            ]

            let mirrorMatrix = simd_float4x4(diagonal: SIMD4<Float>(1, -1, 1, 1))

            // Pre-partition avatar items once per frame (outside dual-viewport slice loop) to avoid per-slice allocations
            var solidOpaqueAvatarItems: [RenderDrawItem] = []
            var solidTranslucentAvatarItems: [RenderDrawItem] = []
            if look == .solid && !avatarTransmissionItems.isEmpty {
                solidOpaqueAvatarItems.reserveCapacity(avatarTransmissionItems.count)
                for item in avatarTransmissionItems {
                    if Self.requiresTranslucentBlend(for: item.submesh.material) {
                        solidTranslucentAvatarItems.append(item)
                    } else {
                        solidOpaqueAvatarItems.append(item)
                    }
                }
                solidTranslucentAvatarItems.sort {
                    Self.finiteDistanceSquared(from: $0.worldCenter, to: eyeStagePos) >
                        Self.finiteDistanceSquared(from: $1.worldCenter, to: eyeStagePos)
                }
            }

            for slice in panelSlices {
                guard slice.w > 0 && slice.h > 0 else { continue }

                encoder.setViewport(MTLViewport(
                    originX: Double(slice.x),
                    originY: Double(slice.y),
                    width: Double(slice.w),
                    height: Double(slice.h),
                    znear: 0.0,
                    zfar: 1.0
                ))
                encoder.setScissorRect(MTLScissorRect(
                    x: slice.x,
                    y: slice.y,
                    width: slice.w,
                    height: slice.h
                ))

                let proj = PanelProjection.compute(panel: slice.panel, eyePosition: eyeStagePos)
                var frameUniforms = makeFrameUniforms(
                    viewProjection: proj.viewProjectionMatrix,
                    lightViewProjection: lightVP,
                    eyeStagePos: eyeStagePos,
                    geometry: geometry,
                    content: content,
                    look: look,
                    time: time,
                    isFloorPanel: slice.isFloor,
                    stageAnchorOffset: safeStageOffset
                )
                encoder.setVertexBytes(&frameUniforms, length: MemoryLayout<FrameUniformsGPU>.stride, index: 2)
                encoder.setFragmentBytes(&frameUniforms, length: MemoryLayout<FrameUniformsGPU>.stride, index: 2)

                // 1. Dotted Stage Wall & Floor
                // In Deep Room mode, omit the coplanar wall and render the extended receding floor across BOTH
                // viewports. When floor reflections are active in Solid mode, draw the floor grid with depthWrite OFF
                // first so mirrored reflections (at y < 0) composite over the floor and write depth behind real geometry.
                let isDeepRoom = (geometry.backWallMode == .deepRoom)
                let renderReflectionsInSlice = (look == .solid && (slice.isFloor || isDeepRoom))

                if !isDeepRoom, let wallMesh = wallQuadMesh {
                    drawStageGridMesh(
                        encoder: encoder,
                        mesh: wallMesh,
                        modelMatrix: matrix_identity_float4x4,
                        depthState: depthWriteLess,
                        extraFlag: MaterialFlagBits.stageGridWall
                    )
                }
                if let floorMesh = floorQuadMesh {
                    let floorDepthState = renderReflectionsInSlice ? depthReadOnlyLessEqual : depthWriteLess
                    let floorGridModel = Self.stageGridModelMatrix(
                        backWallMode: geometry.backWallMode,
                        stageAnchorOffset: safeStageOffset
                    )
                    drawStageGridMesh(
                        encoder: encoder,
                        mesh: floorMesh,
                        modelMatrix: floorGridModel,
                        depthState: floorDepthState,
                        extraFlag: MaterialFlagBits.stageGridFloor
                    )
                }

                // 2. Clipped Fading Floor Mirror Reflection Pass (Solid mode: floor panel, plus receding Deep Room floor)
                if renderReflectionsInSlice {
                    encoder.setDepthStencilState(depthWriteLess)
                    for item in opaqueItems where item.receivesReflection && item.submesh.primitiveType == .triangle {
                        let reflectedModel = mirrorMatrix * item.worldMatrix
                        let reflectedNormal = Self.normalMatrix(for: reflectedModel)
                        let isSkinned = Self.isItemVertexShaderSkinned(item)
                        encoder.setRenderPipelineState(isSkinned ? solidReflectionPipelineSkinned : solidReflectionPipelineStatic)
                        // Mirroring along Y flips triangle winding, so invert cull mode
                        encoder.setCullMode(item.submesh.material.doubleSided ? .none : .front)

                        drawItem(
                            encoder: encoder,
                            item: item,
                            modelMatrix: reflectedModel,
                            normalMatrix: reflectedNormal,
                            reflectionOpacity: 0.24
                        )
                    }
                    for item in avatarTransmissionItems where item.receivesReflection && item.submesh.primitiveType == .triangle {
                        let reflectedModel = mirrorMatrix * item.worldMatrix
                        let reflectedNormal = Self.normalMatrix(for: reflectedModel)
                        let isSkinned = Self.isItemVertexShaderSkinned(item)
                        encoder.setRenderPipelineState(isSkinned ? solidReflectionPipelineSkinned : solidReflectionPipelineStatic)
                        encoder.setCullMode(item.submesh.material.doubleSided ? .none : .front)

                        drawItem(
                            encoder: encoder,
                            item: item,
                            modelMatrix: reflectedModel,
                            normalMatrix: reflectedNormal,
                            reflectionOpacity: 0.24,
                            extraFlags: MaterialFlagBits.clipBelowFadeMinY
                        )
                    }
                }

                // 3. Primary Scene Content
                switch look {
                case .solid:
                    // 3a. Solid Opaque PBR (also renders opaque `.avatarTransmission` busts clipped cleanly at `fadeMinY`)
                    encoder.setDepthStencilState(depthWriteLess)
                    for item in opaqueItems {
                        let isSkinned = Self.isItemVertexShaderSkinned(item)
                        encoder.setRenderPipelineState(isSkinned ? solidOpaquePipelineSkinned : solidOpaquePipelineStatic)
                        encoder.setCullMode(item.submesh.material.doubleSided ? .none : .back)
                        drawItem(
                            encoder: encoder,
                            item: item,
                            modelMatrix: item.worldMatrix,
                            normalMatrix: item.normalMatrix,
                            reflectionOpacity: 0.0
                        )
                    }
                    for item in solidOpaqueAvatarItems {
                        let isSkinned = Self.isItemVertexShaderSkinned(item)
                        encoder.setRenderPipelineState(isSkinned ? solidOpaquePipelineSkinned : solidOpaquePipelineStatic)
                        encoder.setCullMode(item.submesh.material.doubleSided ? .none : .back)
                        drawItem(
                            encoder: encoder,
                            item: item,
                            modelMatrix: item.worldMatrix,
                            normalMatrix: item.normalMatrix,
                            reflectionOpacity: 0.0,
                            extraFlags: MaterialFlagBits.clipBelowFadeMinY
                        )
                    }

                    // 3b. Translucent Solid / Glowing Curtains
                    encoder.setDepthStencilState(depthReadOnlyLessEqual)
                    for item in translucentItems {
                        let isSkinned = Self.isItemVertexShaderSkinned(item)
                        encoder.setRenderPipelineState(isSkinned ? solidTranslucentPipelineSkinned : solidTranslucentPipelineStatic)
                        encoder.setCullMode(item.submesh.material.doubleSided ? .none : .back)
                        drawItem(
                            encoder: encoder,
                            item: item,
                            modelMatrix: item.worldMatrix,
                            normalMatrix: item.normalMatrix,
                            reflectionOpacity: 0.0
                        )
                    }
                    for item in solidTranslucentAvatarItems {
                        let isSkinned = Self.isItemVertexShaderSkinned(item)
                        encoder.setRenderPipelineState(isSkinned ? solidTranslucentPipelineSkinned : solidTranslucentPipelineStatic)
                        encoder.setCullMode(item.submesh.material.doubleSided ? .none : .back)
                        drawItem(
                            encoder: encoder,
                            item: item,
                            modelMatrix: item.worldMatrix,
                            normalMatrix: item.normalMatrix,
                            reflectionOpacity: 0.0,
                            extraFlags: MaterialFlagBits.clipBelowFadeMinY
                        )
                    }

                case .hologram:
                    // 3a. Hologram Pass 1 — Depth Prepass (eliminates messy internal back-face overdraw)
                    encoder.setDepthStencilState(depthWriteLess)
                    for item in opaqueItems where item.submesh.primitiveType == .triangle {
                        let isSkinned = Self.isItemVertexShaderSkinned(item)
                        encoder.setRenderPipelineState(isSkinned ? hologramDepthPipelineSkinned : hologramDepthPipelineStatic)
                        encoder.setCullMode(item.submesh.material.doubleSided ? .none : .back)
                        drawItem(
                            encoder: encoder,
                            item: item,
                            modelMatrix: item.worldMatrix,
                            normalMatrix: item.normalMatrix,
                            reflectionOpacity: 0.0
                        )
                    }

                    // 3b. Hologram Pass 2 — Volumetric Fresnel + Crease-Continuous 3D Scanlines
                    encoder.setDepthStencilState(depthReadOnlyLessEqual)
                    for item in opaqueItems where item.submesh.primitiveType == .triangle {
                        let isSkinned = Self.isItemVertexShaderSkinned(item)
                        encoder.setRenderPipelineState(isSkinned ? hologramColorPipelineSkinned : hologramColorPipelineStatic)
                        encoder.setCullMode(item.submesh.material.doubleSided ? .none : .back)
                        drawItem(
                            encoder: encoder,
                            item: item,
                            modelMatrix: item.worldMatrix,
                            normalMatrix: item.normalMatrix,
                            reflectionOpacity: 0.0
                        )
                    }

                    // 3c. Star Wars Emperor Live Hologram Avatars — Per-Avatar Outer-Shell Depth Prepass + Premultiplied Transmission
                    // Drawn BEFORE translucent projector cone so the cone's front wall composites cleanly in front of the bust
                    // while the back wall is properly depth-occluded by the bust's outer shell.
                    for groupItems in sortedAvatarGroups {
                        encoder.setDepthStencilState(depthWriteLess)
                        for item in groupItems where item.submesh.primitiveType == .triangle {
                            let isSkinned = Self.isItemVertexShaderSkinned(item)
                            encoder.setRenderPipelineState(isSkinned ? avatarDepthPrepassPipelineSkinned : avatarDepthPrepassPipelineStatic)
                            encoder.setCullMode(item.submesh.material.doubleSided ? .none : .back)
                            drawItem(
                                encoder: encoder,
                                item: item,
                                modelMatrix: item.worldMatrix,
                                normalMatrix: item.normalMatrix,
                                reflectionOpacity: 0.0
                            )
                        }

                        encoder.setDepthStencilState(depthReadOnlyLessEqual)
                        for item in groupItems where item.submesh.primitiveType == .triangle {
                            let isSkinned = Self.isItemVertexShaderSkinned(item)
                            encoder.setRenderPipelineState(isSkinned ? avatarTransmissionPipelineSkinned : avatarTransmissionPipelineStatic)
                            encoder.setCullMode(item.submesh.material.doubleSided ? .none : .back)
                            drawItem(
                                encoder: encoder,
                                item: item,
                                modelMatrix: item.worldMatrix,
                                normalMatrix: item.normalMatrix,
                                reflectionOpacity: 0.0
                            )
                        }
                    }

                    // 3d. Translucent Elements (Area Curtains / Scrub Planes / Floor Holo-Projector Emitter Rings & Beam Cone)
                    encoder.setDepthStencilState(depthReadOnlyLessEqual)
                    for item in translucentItems {
                        let isSkinned = Self.isItemVertexShaderSkinned(item)
                        if item.submesh.material.unlit {
                            encoder.setRenderPipelineState(isSkinned ? solidTranslucentPipelineSkinned : solidTranslucentPipelineStatic)
                        } else {
                            encoder.setRenderPipelineState(isSkinned ? hologramColorPipelineSkinned : hologramColorPipelineStatic)
                        }
                        encoder.setCullMode(item.submesh.material.doubleSided ? .none : .back)
                        drawItem(
                            encoder: encoder,
                            item: item,
                            modelMatrix: item.worldMatrix,
                            normalMatrix: item.normalMatrix,
                            reflectionOpacity: 0.0
                        )
                    }
                }

                // 4. Wireframe Lines (Calibration Cube, Crease Diagonal, 50mm Ruler, Price Rails, Pencil Target)
                if !wireframeItems.isEmpty {
                    encoder.setRenderPipelineState(wireframePipeline)
                    encoder.setDepthStencilState(depthReadOnlyLessEqual)
                    encoder.setCullMode(.none)
                    for item in wireframeItems {
                        drawItem(
                            encoder: encoder,
                            item: item,
                            modelMatrix: item.worldMatrix,
                            normalMatrix: item.normalMatrix,
                            reflectionOpacity: 0.0
                        )
                    }
                }

                // 5. Crisp 3D Floating Billboards (CoreText High-DPI Header & Peak Pins)
                if !billboardItems.isEmpty {
                    encoder.setRenderPipelineState(billboardPipeline)
                    encoder.setDepthStencilState(depthReadOnlyLessEqual)
                    encoder.setCullMode(.none)
                    for item in billboardItems {
                        drawItem(
                            encoder: encoder,
                            item: item,
                            modelMatrix: item.worldMatrix,
                            normalMatrix: item.normalMatrix,
                            reflectionOpacity: 0.0
                        )
                    }
                }

                // 6. Floating Ambient Depth Motes
                if !moteItems.isEmpty {
                    encoder.setRenderPipelineState(motePipeline)
                    encoder.setDepthStencilState(depthReadOnlyLessEqual)
                    encoder.setCullMode(.none)
                    for item in moteItems {
                        drawItem(
                            encoder: encoder,
                            item: item,
                            modelMatrix: item.worldMatrix,
                            normalMatrix: item.normalMatrix,
                            reflectionOpacity: 0.0
                        )
                    }
                }

                // 7. Optional Curved-Band Boundary Overlay Lines (Calibration stage only)
                if calibration.showCurvedBandOverlay && content.id == "calibration-cube",
                   let bandMesh = curvedBandOverlayMesh,
                   let sub = bandMesh.submeshes.first {
                    encoder.setRenderPipelineState(wireframePipeline)
                    encoder.setDepthStencilState(depthReadOnlyLessEqual)
                    encoder.setCullMode(.none)
                    var objUniforms = makeObjectUniforms(
                        modelMatrix: matrix_identity_float4x4,
                        normalMatrix: matrix_identity_float4x4,
                        material: sub.material,
                        reflectionOpacity: 0.0,
                        extraFlags: 0
                    )
                    encoder.setVertexBuffer(bandMesh.vertexBuffer, offset: 0, index: 0)
                    encoder.setVertexBytes(&objUniforms, length: MemoryLayout<ObjectUniformsGPU>.stride, index: 3)
                    encoder.setFragmentBytes(&objUniforms, length: MemoryLayout<ObjectUniformsGPU>.stride, index: 3)
                    encoder.drawIndexedPrimitives(
                        type: sub.primitiveType,
                        indexCount: sub.indexCount,
                        indexType: sub.indexType,
                        indexBuffer: sub.indexBuffer,
                        indexBufferOffset: 0
                    )
                }
            }

            encoder.endEncoding()
        }

        #if targetEnvironment(simulator)
        commandBuffer.addCompletedHandler { _ in
            onPresented(CACurrentMediaTime())
        }
        #else
        drawable.addPresentedHandler { presented in
            onPresented(presented.presentedTime)
        }
        #endif
        commandBuffer.present(drawable)
        commandBuffer.commit()
    }

    // MARK: - Scene Traversal & Drawing Helpers

    private static func sortAvatarGroupsBackToFront(
        items: [RenderDrawItem],
        eyeStagePos: SIMD3<Float>
    ) -> [[RenderDrawItem]] {
        guard !items.isEmpty else { return [] }
        var grouped: [Int: [RenderDrawItem]] = [:]
        for item in items {
            grouped[item.avatarSortGroupID, default: []].append(item)
        }
        var groupsWithDist: [(groupID: Int, distSq: Float, items: [RenderDrawItem])] = []
        groupsWithDist.reserveCapacity(grouped.count)
        for (groupID, groupItems) in grouped {
            var sumCenter = SIMD3<Float>.zero
            for it in groupItems {
                sumCenter += it.worldCenter
            }
            let avgCenter = sumCenter / Float(max(groupItems.count, 1))
            let distSq = finiteDistanceSquared(from: avgCenter, to: eyeStagePos)
            groupsWithDist.append((groupID, distSq, groupItems))
        }
        groupsWithDist.sort { a, b in
            if a.distSq != b.distSq {
                return a.distSq > b.distSq
            }
            return a.groupID < b.groupID
        }
        return groupsWithDist.map(\.items)
    }

    private func collectDrawItems(
        node: StageNode,
        parentTransform: simd_float4x4,
        opaque: inout [RenderDrawItem],
        translucent: inout [RenderDrawItem],
        avatarTransmission: inout [RenderDrawItem],
        wireframe: inout [RenderDrawItem],
        billboard: inout [RenderDrawItem],
        mote: inout [RenderDrawItem],
        shadowCasters: inout [RenderDrawItem],
        deformTasks: inout [DeformMeshTask],
        seenDeformMeshes: inout Set<ObjectIdentifier>
    ) {
        guard node.isVisible else { return }
        let worldMatrix = parentTransform * node.localTransform

        if let mesh = node.mesh, mesh.vertexCount > 0 {
            let needsDeform = Self.hasValidMorphTargets(for: mesh)
                || Self.hasValidSkinning(for: mesh, jointMatrices: node.jointMatrices)
            if needsDeform {
                let meshKey = ObjectIdentifier(mesh)
                if seenDeformMeshes.insert(meshKey).inserted {
                    deformTasks.append(DeformMeshTask(
                        mesh: mesh,
                        blendshapeWeights: node.blendshapeWeights,
                        jointMatrices: node.jointMatrices
                    ))
                }
            }

            let nMat = Self.normalMatrix(for: worldMatrix)
            let localCenter = mesh.localBoundsMin * 0.5 + mesh.localBoundsMax * 0.5
            let wc4 = worldMatrix * SIMD4<Float>(localCenter.x, localCenter.y, localCenter.z, 1.0)
            let worldCenter = SIMD3<Float>(wc4.x, wc4.y, wc4.z)

            for submesh in mesh.submeshes where submesh.indexCount > 0 {
                let item = RenderDrawItem(
                    mesh: mesh,
                    submesh: submesh,
                    worldMatrix: worldMatrix,
                    normalMatrix: nMat,
                    worldCenter: worldCenter,
                    castsShadow: node.castsShadow,
                    receivesReflection: node.receivesReflection,
                    passTag: node.passTag,
                    jointMatrices: node.jointMatrices,
                    avatarSortGroupID: node.avatarSortGroupID,
                    usesPreDeformedBuffer: needsDeform
                )

                if node.castsShadow && submesh.primitiveType == .triangle &&
                    submesh.material.alphaMode != .blend &&
                    (node.passTag == .opaque || node.passTag == .avatarTransmission)
                {
                    shadowCasters.append(item)
                }

                switch node.passTag {
                case .stageGrid:
                    opaque.append(item)
                case .opaque:
                    if Self.requiresTranslucentBlend(for: submesh.material) {
                        translucent.append(item)
                    } else {
                        opaque.append(item)
                    }
                case .translucent:
                    translucent.append(item)
                case .avatarTransmission:
                    avatarTransmission.append(item)
                case .wireframe:
                    wireframe.append(item)
                case .billboard:
                    billboard.append(item)
                case .mote:
                    mote.append(item)
                }
            }
        }

        for child in node.children {
            collectDrawItems(
                node: child,
                parentTransform: worldMatrix,
                opaque: &opaque,
                translucent: &translucent,
                avatarTransmission: &avatarTransmission,
                wireframe: &wireframe,
                billboard: &billboard,
                mote: &mote,
                shadowCasters: &shadowCasters,
                deformTasks: &deformTasks,
                seenDeformMeshes: &seenDeformMeshes
            )
        }
    }

    private func drawStageGridMesh(
        encoder: MTLRenderCommandEncoder,
        mesh: StageMesh,
        modelMatrix: simd_float4x4,
        depthState: MTLDepthStencilState,
        extraFlag: UInt32
    ) {
        guard let submesh = mesh.submeshes.first else { return }
        encoder.setRenderPipelineState(stageGridPipeline)
        encoder.setDepthStencilState(depthState)
        encoder.setCullMode(.none)

        var objUniforms = makeObjectUniforms(
            modelMatrix: modelMatrix,
            normalMatrix: matrix_identity_float4x4,
            material: submesh.material,
            reflectionOpacity: 0.0,
            extraFlags: extraFlag
        )
        encoder.setVertexBuffer(mesh.vertexBuffer, offset: 0, index: 0)
        encoder.setVertexBytes(&objUniforms, length: MemoryLayout<ObjectUniformsGPU>.stride, index: 3)
        encoder.setFragmentBytes(&objUniforms, length: MemoryLayout<ObjectUniformsGPU>.stride, index: 3)
        encoder.drawIndexedPrimitives(
            type: submesh.primitiveType,
            indexCount: submesh.indexCount,
            indexType: submesh.indexType,
            indexBuffer: submesh.indexBuffer,
            indexBufferOffset: 0
        )
    }

    private func drawItem(
        encoder: MTLRenderCommandEncoder,
        item: RenderDrawItem,
        modelMatrix: simd_float4x4,
        normalMatrix: simd_float4x4,
        reflectionOpacity: Float,
        extraFlags: UInt32 = 0
    ) {
        let material = item.submesh.material
        var objUniforms = makeObjectUniforms(
            modelMatrix: modelMatrix,
            normalMatrix: normalMatrix,
            material: material,
            reflectionOpacity: reflectionOpacity,
            extraFlags: extraFlags
        )

        encoder.setVertexBuffer(Self.activeVertexBuffer(for: item), offset: 0, index: 0)
        if Self.isItemVertexShaderSkinned(item), let skinBuf = item.mesh.skinBuffer, let joints = item.jointMatrices {
            encoder.setVertexBuffer(skinBuf, offset: 0, index: 1)
            bindJointMatrices(joints, to: encoder)
        }
        encoder.setVertexBytes(&objUniforms, length: MemoryLayout<ObjectUniformsGPU>.stride, index: 3)
        encoder.setFragmentBytes(&objUniforms, length: MemoryLayout<ObjectUniformsGPU>.stride, index: 3)

        encoder.setFragmentTexture(material.albedoTexture ?? whiteSRGBTexture, index: 0)
        encoder.setFragmentTexture(material.normalTexture ?? flatNormalTexture, index: 1)
        encoder.setFragmentTexture(material.roughnessTexture ?? whiteLinearTexture, index: 2)
        encoder.setFragmentTexture(material.metallicTexture ?? whiteLinearTexture, index: 3)
        encoder.setFragmentTexture(material.emissiveTexture ?? whiteSRGBTexture, index: 4)

        encoder.drawIndexedPrimitives(
            type: item.submesh.primitiveType,
            indexCount: item.submesh.indexCount,
            indexType: item.submesh.indexType,
            indexBuffer: item.submesh.indexBuffer,
            indexBufferOffset: 0
        )
    }

    // MARK: - Uniform & Matrix Builders

    private func makeFrameUniforms(
        viewProjection: simd_float4x4,
        lightViewProjection: simd_float4x4,
        eyeStagePos: SIMD3<Float>,
        geometry: FoldedStageGeometry,
        content: StageContent,
        look: StageLook,
        time: Float,
        isFloorPanel: Bool,
        stageAnchorOffset: SIMD3<Float> = .zero
    ) -> FrameUniformsGPU {
        let accent = content.accentColor
        let glowXZ = content.glowCenterStageXZ + SIMD2<Float>(stageAnchorOffset.x, stageAnchorOffset.z)
        let isDeepRoom = (geometry.backWallMode == .deepRoom)
        return FrameUniformsGPU(
            viewProjection: viewProjection,
            lightViewProjection: lightViewProjection,
            eyeStagePos: SIMD4<Float>(eyeStagePos.x, eyeStagePos.y, eyeStagePos.z, time),
            lightDirAndIntensity: SIMD4<Float>(keyLightDirection.x, keyLightDirection.y, keyLightDirection.z, look == .solid ? 0.84 : 0.70),
            accentAndLook: SIMD4<Float>(accent.x, accent.y, accent.z, look == .hologram ? 1.0 : 0.0),
            glowCenterAndParams: SIMD4<Float>(glowXZ.x, glowXZ.y, max(content.glowRadiusMeters, 0.015), isFloorPanel ? 1.0 : 0.0),
            stageDims: SIMD4<Float>(geometry.widthMeters, geometry.wallHeightMeters, geometry.floorDepthMeters, geometry.curvedBandWidthMeters),
            roomParams: SIMD4<Float>(isDeepRoom ? 1.0 : 0.0, isDeepRoom ? 0.0 : 1.0, 0.0, 0.0)
        )
    }

    private func makeObjectUniforms(
        modelMatrix: simd_float4x4,
        normalMatrix: simd_float4x4,
        material: StageMaterial,
        reflectionOpacity: Float,
        extraFlags: UInt32
    ) -> ObjectUniformsGPU {
        var flags: UInt32 = extraFlags
        if material.usesVertexColor { flags |= MaterialFlagBits.usesVertexColor }
        if material.unlit { flags |= MaterialFlagBits.unlit }
        if material.albedoTexture != nil { flags |= MaterialFlagBits.hasAlbedoTex }
        if material.normalTexture != nil { flags |= MaterialFlagBits.hasNormalTex }
        if material.roughnessTexture != nil { flags |= MaterialFlagBits.hasRoughnessTex }
        if material.metallicTexture != nil { flags |= MaterialFlagBits.hasMetallicTex }
        if material.emissiveTexture != nil { flags |= MaterialFlagBits.hasEmissiveTex }
        if material.alphaMode == .mask { flags |= MaterialFlagBits.alphaMask }

        let safeAlphaCutoff: Float = material.alphaCutoff.isFinite
            ? min(max(material.alphaCutoff, 0.0), 1.0)
            : 0.5
        let holoTint = material.hologramTint ?? SIMD3<Float>(0.18, 0.88, 1.0)
        let hasHoloTint: Float = material.hologramTint != nil ? 1.0 : 0.0
        let txProfile = material.holoTransmissionProfile ?? .emperorSkin

        return ObjectUniformsGPU(
            modelMatrix: modelMatrix,
            normalMatrix: normalMatrix,
            baseColor: material.baseColor,
            emissiveAndOpacity: SIMD4<Float>(material.emissive.x, material.emissive.y, material.emissive.z, material.opacity),
            pbrParams: SIMD4<Float>(material.metallic, material.roughness, reflectionOpacity, safeAlphaCutoff),
            hologramTintAndFlags: SIMD4<Float>(holoTint.x, holoTint.y, holoTint.z, hasHoloTint),
            materialFlags: SIMD4<UInt32>(flags, 0, 0, 0),
            holoTransmissionParams: SIMD4<Float>(
                txProfile.baseFadeYRange.x,
                txProfile.baseFadeYRange.y,
                txProfile.coreOpacity,
                txProfile.rimBoost
            ),
            holoTransmissionExtra: SIMD4<Float>(
                txProfile.glitchIntensity,
                txProfile.isEyeOrMouthInterior ? 1.0 : 0.0,
                0.0,
                0.0
            )
        )
    }

    private func computeLightViewProjection(
        geometry: FoldedStageGeometry,
        stageAnchorOffset: SIMD3<Float> = .zero
    ) -> simd_float4x4 {
        Self.computeShadowViewProjection(
            geometry: geometry,
            lightDirection: keyLightDirection,
            stageAnchorOffset: stageAnchorOffset
        )
    }

    private nonisolated static func translationMatrix(_ t: SIMD3<Float>) -> simd_float4x4 {
        simd_float4x4(columns: (
            SIMD4<Float>(1, 0, 0, 0),
            SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(0, 0, 1, 0),
            SIMD4<Float>(t.x, t.y, t.z, 1)
        ))
    }

    /// Returns the world model matrix for the stage floor/wall grid quad:
    /// - `.deepRoom` translates the oversized receding floor uniformly by `stageAnchorOffset` so dots stay
    ///   planted under the shifted hero with zero front-bezel clipping.
    /// - `.coplanar` and `.vertical90` physical panel quads stay pinned at identity so they never shear
    ///   off the display bezels or double-shift `in.uv`-space floor glow.
    nonisolated static func stageGridModelMatrix(
        backWallMode: BackWallMode,
        stageAnchorOffset: SIMD3<Float>
    ) -> simd_float4x4 {
        guard backWallMode == .deepRoom else {
            return matrix_identity_float4x4
        }
        let safeOffset = SIMD3<Float>(
            stageAnchorOffset.x.isFinite ? stageAnchorOffset.x : 0.0,
            stageAnchorOffset.y.isFinite ? stageAnchorOffset.y : 0.0,
            stageAnchorOffset.z.isFinite ? stageAnchorOffset.z : 0.0
        )
        return translationMatrix(safeOffset)
    }

    /// Computes a tightly fitted 1024×1024 directional orthographic shadow matrix guaranteed to enclose
    /// towering 70–77 mm (and up to 1.45× zoomed ≈ 112 mm) sculptures planted near the crease (`z = 19–22 mm`)
    /// plus their cast shadows across the floor and tilted upright wall:
    /// `x ∈ [-0.080, 0.080]`, `y ∈ [-0.010, 0.120]`, `z ∈ [-0.068, 0.095]` (scaled by `max(panelScale, 1.0)`),
    /// shifted uniformly by `stageAnchorOffset` so Center-Lock and Stage Depth Z never clip shadows.
    nonisolated static func computeShadowViewProjection(
        geometry: FoldedStageGeometry,
        lightDirection: SIMD3<Float> = defaultKeyLightDirection,
        stageAnchorOffset: SIMD3<Float> = .zero
    ) -> simd_float4x4 {
        let dir = simd_length_squared(lightDirection) > 1e-6 ? simd_normalize(lightDirection) : defaultKeyLightDirection
        let scale = max(geometry.panelScale, 1.0)
        let safeOffset = SIMD3<Float>(
            stageAnchorOffset.x.isFinite ? stageAnchorOffset.x : 0.0,
            stageAnchorOffset.y.isFinite ? stageAnchorOffset.y : 0.0,
            stageAnchorOffset.z.isFinite ? stageAnchorOffset.z : 0.0
        )
        let boxMin = SIMD3<Float>(-0.080 * scale, -0.010 * scale, -0.068 * scale) + safeOffset
        let boxMax = SIMD3<Float>(0.080 * scale, 0.120 * scale, 0.095 * scale) + safeOffset

        let target = 0.5 * (boxMin + boxMax)
        let lightPos = target + dir * (0.32 * scale)

        let upHint = abs(dir.y) > 0.98 ? SIMD3<Float>(0, 0, -1) : SIMD3<Float>(0, 1, 0)
        let forward = simd_normalize(target - lightPos)
        let right = simd_normalize(simd_cross(forward, upHint))
        let up = simd_cross(right, forward)

        // Right-handed lookAt view matrix
        let view = simd_float4x4(columns: (
            SIMD4<Float>(right.x, up.x, -forward.x, 0),
            SIMD4<Float>(right.y, up.y, -forward.y, 0),
            SIMD4<Float>(right.z, up.z, -forward.z, 0),
            SIMD4<Float>(-simd_dot(right, lightPos), -simd_dot(up, lightPos), simd_dot(forward, lightPos), 1)
        ))

        // Project all 8 world-space stage bounding corners into light view space for an exact zero-clipping fit
        let corners: [SIMD3<Float>] = [
            SIMD3<Float>(boxMin.x, boxMin.y, boxMin.z),
            SIMD3<Float>(boxMax.x, boxMin.y, boxMin.z),
            SIMD3<Float>(boxMin.x, boxMax.y, boxMin.z),
            SIMD3<Float>(boxMax.x, boxMax.y, boxMin.z),
            SIMD3<Float>(boxMin.x, boxMin.y, boxMax.z),
            SIMD3<Float>(boxMax.x, boxMin.y, boxMax.z),
            SIMD3<Float>(boxMin.x, boxMax.y, boxMax.z),
            SIMD3<Float>(boxMax.x, boxMax.y, boxMax.z)
        ]

        var minX = Float.greatestFiniteMagnitude
        var maxX = -Float.greatestFiniteMagnitude
        var minY = Float.greatestFiniteMagnitude
        var maxY = -Float.greatestFiniteMagnitude
        var minDepth = Float.greatestFiniteMagnitude
        var maxDepth = -Float.greatestFiniteMagnitude

        for c in corners {
            let v = view * SIMD4<Float>(c.x, c.y, c.z, 1.0)
            minX = min(minX, v.x)
            maxX = max(maxX, v.x)
            minY = min(minY, v.y)
            maxY = max(maxY, v.y)
            let depth = -v.z // Forward in right-handed eye space is -Z
            minDepth = min(minDepth, depth)
            maxDepth = max(maxDepth, depth)
        }

        let padXY: Float = 0.004 * scale
        let l = minX - padXY
        let r = maxX + padXY
        let b = minY - padXY
        let t = maxY + padXY
        let n = max(0.01, minDepth - 0.015 * scale)
        let f = max(n + 0.05, maxDepth + 0.015 * scale)

        // Right-handed Metal orthographic projection (z_ndc ∈ [0, 1])
        let ortho = simd_float4x4(columns: (
            SIMD4<Float>(2.0 / (r - l), 0, 0, 0),
            SIMD4<Float>(0, 2.0 / (t - b), 0, 0),
            SIMD4<Float>(0, 0, -1.0 / (f - n), 0),
            SIMD4<Float>(-(r + l) / (r - l), -(t + b) / (t - b), -n / (f - n), 1)
        ))

        return ortho * view
    }

    private static func normalMatrix(for m: simd_float4x4) -> simd_float4x4 {
        let upper = simd_float3x3(
            SIMD3<Float>(m.columns.0.x, m.columns.0.y, m.columns.0.z),
            SIMD3<Float>(m.columns.1.x, m.columns.1.y, m.columns.1.z),
            SIMD3<Float>(m.columns.2.x, m.columns.2.y, m.columns.2.z)
        )
        let det = simd_determinant(upper)
        let invTranspose: simd_float3x3 = abs(det) > 1e-8 ? simd_transpose(simd_inverse(upper)) : matrix_identity_float3x3
        return simd_float4x4(columns: (
            SIMD4<Float>(invTranspose.columns.0, 0),
            SIMD4<Float>(invTranspose.columns.1, 0),
            SIMD4<Float>(invTranspose.columns.2, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ))
    }

    // MARK: - Stage Quad & Curved-Band Overlay Generation

    private func rebuildStageQuadsIfNeeded(geometry: FoldedStageGeometry) {
        if cachedGeometryKey == geometry && floorQuadMesh != nil && wallQuadMesh != nil {
            return
        }
        cachedGeometryKey = geometry

        let halfW = geometry.widthMeters * 0.5
        let floor = geometry.floorPanel
        let fNormal = floor.normal

        if geometry.backWallMode == .deepRoom {
            // Deep Room floor: extends seamlessly past the crease (z = 0) deep behind the upper glass
            // so both viewports render the receding dotted floor with full 3D motion parallax.
            let scale = max(geometry.panelScale, 1.0)
            let deepHalfW = max(0.30 * scale, halfW)
            let deepMinZ = -0.26 * scale
            // Oversize frontZ by +90 mm so negative stageDepthOffsetMeters (down to -65 mm) never pulls the
            // quad edge inside the physical floor bezel before the shader's smooth frontFade runs.
            let frontZ = floor.pa.z + 0.09 * scale
            let floorVertices: [StageVertex] = [
                StageVertex(position: SIMD3<Float>(-deepHalfW, 0.0, frontZ), normal: fNormal, uv0: SIMD2<Float>(-deepHalfW, frontZ)),
                StageVertex(position: SIMD3<Float>(deepHalfW, 0.0, frontZ), normal: fNormal, uv0: SIMD2<Float>(deepHalfW, frontZ)),
                StageVertex(position: SIMD3<Float>(deepHalfW, 0.0, deepMinZ), normal: fNormal, uv0: SIMD2<Float>(deepHalfW, deepMinZ)),
                StageVertex(position: SIMD3<Float>(-deepHalfW, 0.0, deepMinZ), normal: fNormal, uv0: SIMD2<Float>(-deepHalfW, deepMinZ))
            ]
            floorQuadMesh = ProceduralPrimitives.makeMesh(
                device: device,
                vertices: floorVertices,
                indices: [0, 1, 2, 0, 2, 3],
                primitiveType: .triangle
            )
        } else {
            // Physical floor panel quad: uv = (x_meters, z_from_crease_meters)
            let fDepth = geometry.floorDepthMeters
            let floorVertices: [StageVertex] = [
                StageVertex(position: floor.pa, normal: fNormal, uv0: SIMD2<Float>(-halfW, fDepth)),
                StageVertex(position: floor.pb, normal: fNormal, uv0: SIMD2<Float>(halfW, fDepth)),
                StageVertex(position: floor.pd, normal: fNormal, uv0: SIMD2<Float>(halfW, 0.0)),
                StageVertex(position: floor.pc, normal: fNormal, uv0: SIMD2<Float>(-halfW, 0.0))
            ]
            floorQuadMesh = ProceduralPrimitives.makeMesh(
                device: device,
                vertices: floorVertices,
                indices: [0, 1, 2, 0, 2, 3],
                primitiveType: .triangle
            )
        }

        // Virtual back wall quad: uv = (x_meters, s_from_crease_meters)
        let wall = geometry.virtualBackWallPanel
        let wNormal = wall.normal
        let wHeight = wall.height
        let wallVertices: [StageVertex] = [
            StageVertex(position: wall.pa, normal: wNormal, uv0: SIMD2<Float>(-halfW, 0.0)),
            StageVertex(position: wall.pb, normal: wNormal, uv0: SIMD2<Float>(halfW, 0.0)),
            StageVertex(position: wall.pd, normal: wNormal, uv0: SIMD2<Float>(halfW, wHeight)),
            StageVertex(position: wall.pc, normal: wNormal, uv0: SIMD2<Float>(-halfW, wHeight))
        ]
        wallQuadMesh = ProceduralPrimitives.makeMesh(
            device: device,
            vertices: wallVertices,
            indices: [0, 1, 2, 0, 2, 3],
            primitiveType: .triangle
        )

        // Subtle curved-band exclusion markers just outside the fold crease on floor and wall
        let bandHalf = max(geometry.curvedBandWidthMeters * 0.5, 0.002)
        let bandColor = SIMD4<Float>(0.98, 0.72, 0.24, 0.45)
        let creaseColor = SIMD4<Float>(0.30, 0.85, 1.0, 0.25)

        let wallUp = geometry.wallUpDirection
        let wallLift = geometry.wallNormal * 0.00025
        let wallBandBase = geometry.wallPanel.pa + wallUp * bandHalf + wallLift
        let wallBandEnd = geometry.wallPanel.pb + wallUp * bandHalf + wallLift

        let floorBandZ = geometry.floorPanel.pc.z + bandHalf
        let floorBandL = SIMD3<Float>(-halfW, 0.00025, floorBandZ)
        let floorBandR = SIMD3<Float>(halfW, 0.00025, floorBandZ)

        var bandSegments: [(SIMD3<Float>, SIMD3<Float>, SIMD4<Float>)] = []
        // Dashed subtle horizontal guide lines
        let dashCount = 18
        for i in 0..<dashCount where i % 2 == 0 {
            let t0 = Float(i) / Float(dashCount)
            let t1 = Float(i + 1) / Float(dashCount)
            bandSegments.append((simd_mix(floorBandL, floorBandR, SIMD3<Float>(repeating: t0)),
                                 simd_mix(floorBandL, floorBandR, SIMD3<Float>(repeating: t1)),
                                 bandColor))
            bandSegments.append((simd_mix(wallBandBase, wallBandEnd, SIMD3<Float>(repeating: t0)),
                                 simd_mix(wallBandBase, wallBandEnd, SIMD3<Float>(repeating: t1)),
                                 bandColor))
        }
        // Subtle center crease hairline
        bandSegments.append((
            SIMD3<Float>(-halfW * 0.92, 0.0002, 0.0),
            SIMD3<Float>(halfW * 0.92, 0.0002, 0.0),
            creaseColor
        ))

        curvedBandOverlayMesh = ProceduralPrimitives.makeWireframeLines(device: device, segments: bandSegments)
    }

    // MARK: - Dynamic Depth Texture Management

    private func ensureDepthTexture(width: Int, height: Int) {
        if depthTexture != nil && depthTextureWidth == width && depthTextureHeight == height {
            return
        }
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        desc.usage = [.renderTarget]
        desc.storageMode = .private
        depthTexture = device.makeTexture(descriptor: desc)
        depthTextureWidth = width
        depthTextureHeight = height
    }

    // MARK: - Pipeline & Library Factory Helpers

    private enum PipelineBlendMode {
        case opaque
        case alpha
        case premultipliedAlpha
        case additiveAlpha
        case depthOnly
    }

    private static func loadShaderLibrary(device: MTLDevice) throws -> MTLLibrary {
        if let defaultLib = device.makeDefaultLibrary(),
           defaultLib.functionNames.contains("stageVertex") {
            return defaultLib
        }

        // Fallback: runtime-compile StageShaders.metal bundled as a resource
        let shaderURL = Bundle.main.url(forResource: "StageShaders", withExtension: "metal")
            ?? Bundle(for: StageRenderer.self).url(forResource: "StageShaders", withExtension: "metal")

        guard let url = shaderURL else {
            throw StageRendererInitError.shaderLibraryUnavailable(
                details: "Default metallib has no 'stageVertex' function and StageShaders.metal was not found in app bundle."
            )
        }

        let source: String
        do {
            source = try String(contentsOf: url, encoding: .utf8)
        } catch {
            throw StageRendererInitError.shaderLibraryUnavailable(
                details: "Could not read StageShaders.metal: \(error.localizedDescription)"
            )
        }

        do {
            return try device.makeLibrary(source: source, options: nil)
        } catch {
            throw StageRendererInitError.shaderLibraryUnavailable(
                details: "Metal shader compilation failed: \(error.localizedDescription)"
            )
        }
    }

    private static func makeSpecializedFunction(
        library: MTLLibrary,
        name: String,
        hasSkinning: Bool
    ) throws -> MTLFunction {
        var flag = hasSkinning
        let constants = MTLFunctionConstantValues()
        constants.setConstantValue(&flag, type: .bool, index: 0)
        do {
            return try library.makeFunction(name: name, constantValues: constants)
        } catch {
            throw StageRendererInitError.missingShaderFunction(name: "\(name)(kHasSkinning=\(hasSkinning)): \(error.localizedDescription)")
        }
    }

    private static func makeShadowPipeline(
        device: MTLDevice,
        name: String,
        vertex: MTLFunction,
        fragment: MTLFunction? = nil
    ) throws -> MTLRenderPipelineState {
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = vertex
        desc.fragmentFunction = fragment
        desc.colorAttachments[0].pixelFormat = .invalid
        desc.depthAttachmentPixelFormat = .depth32Float
        do {
            return try device.makeRenderPipelineState(descriptor: desc)
        } catch {
            throw StageRendererInitError.pipelineCreationFailed(name: name, underlyingError: error.localizedDescription)
        }
    }

    private static func makeColorPipeline(
        device: MTLDevice,
        name: String,
        vertex: MTLFunction,
        fragment: MTLFunction,
        blendMode: PipelineBlendMode
    ) throws -> MTLRenderPipelineState {
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = vertex
        desc.fragmentFunction = fragment
        desc.depthAttachmentPixelFormat = .depth32Float

        let colorAtt = desc.colorAttachments[0]!
        colorAtt.pixelFormat = .bgra8Unorm_srgb

        switch blendMode {
        case .opaque:
            colorAtt.isBlendingEnabled = false
        case .depthOnly:
            colorAtt.isBlendingEnabled = false
            colorAtt.writeMask = []
        case .alpha:
            colorAtt.isBlendingEnabled = true
            colorAtt.rgbBlendOperation = .add
            colorAtt.alphaBlendOperation = .add
            colorAtt.sourceRGBBlendFactor = .sourceAlpha
            colorAtt.destinationRGBBlendFactor = .oneMinusSourceAlpha
            colorAtt.sourceAlphaBlendFactor = .one
            colorAtt.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        case .premultipliedAlpha:
            colorAtt.isBlendingEnabled = true
            colorAtt.rgbBlendOperation = .add
            colorAtt.alphaBlendOperation = .add
            colorAtt.sourceRGBBlendFactor = .one
            colorAtt.destinationRGBBlendFactor = .oneMinusSourceAlpha
            colorAtt.sourceAlphaBlendFactor = .one
            colorAtt.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        case .additiveAlpha:
            colorAtt.isBlendingEnabled = true
            colorAtt.rgbBlendOperation = .add
            colorAtt.alphaBlendOperation = .add
            colorAtt.sourceRGBBlendFactor = .sourceAlpha
            colorAtt.destinationRGBBlendFactor = .one
            colorAtt.sourceAlphaBlendFactor = .one
            colorAtt.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        }

        do {
            return try device.makeRenderPipelineState(descriptor: desc)
        } catch {
            throw StageRendererInitError.pipelineCreationFailed(name: name, underlyingError: error.localizedDescription)
        }
    }

    private static func makeSolid1x1Texture(
        device: MTLDevice,
        pixelFormat: MTLPixelFormat,
        rgba: [UInt8]
    ) -> MTLTexture? {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: 1,
            height: 1,
            mipmapped: false
        )
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: desc) else { return nil }
        rgba.withUnsafeBytes { ptr in
            tex.replace(
                region: MTLRegionMake2D(0, 0, 1, 1),
                mipmapLevel: 0,
                withBytes: ptr.baseAddress!,
                bytesPerRow: 4
            )
        }
        return tex
    }
}
