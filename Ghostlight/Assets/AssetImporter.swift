import CoreGraphics
import Foundation
import Metal
import MetalKit
import ModelIO
import simd

// MARK: - Importer Protocol & Errors

enum AssetImportError: LocalizedError, Sendable {
    case unsupportedFormat(String)
    case loadFailed(String)
    case emptyAsset

    var errorDescription: String? {
        switch self {
        case .unsupportedFormat(let ext):
            return "Unsupported 3D asset format: .\(ext)"
        case .loadFailed(let reason):
            return "Failed to import 3D asset: \(reason)"
        case .emptyAsset:
            return "The selected 3D file contains no renderable geometry."
        }
    }
}

protocol AssetImporter: Sendable {
    var supportedExtensions: Set<String> { get }
    func importAsset(url: URL, device: MTLDevice) async throws -> (root: StageNode, upAxis: AssetUpAxis, triangleCount: Int)
    func importAsset(
        url: URL,
        packageRootURL: URL?,
        device: MTLDevice
    ) async throws -> (root: StageNode, upAxis: AssetUpAxis, triangleCount: Int)
}

extension AssetImporter {
    func importAsset(
        url: URL,
        packageRootURL: URL?,
        device: MTLDevice
    ) async throws -> (root: StageNode, upAxis: AssetUpAxis, triangleCount: Int) {
        _ = packageRootURL
        return try await importAsset(url: url, device: device)
    }
}

// MARK: - Thread-Safe MTLDevice Box for Swift 6 Concurrency

private struct SendableDeviceBox: @unchecked Sendable {
    let device: MTLDevice
}

// MARK: - Native ModelIO Importer (.usdz, .usd, .usda, .usdc, .obj, .stl, .ply, .abc)

final class ModelIOImporter: AssetImporter {
    let supportedExtensions: Set<String> = ["usdz", "usd", "usda", "usdc", "obj", "stl", "ply", "abc"]

    init() {}

    func importAsset(
        url: URL,
        device: MTLDevice
    ) async throws -> (root: StageNode, upAxis: AssetUpAxis, triangleCount: Int) {
        let ext = url.pathExtension.lowercased()
        guard supportedExtensions.contains(ext) else {
            throw AssetImportError.unsupportedFormat(ext)
        }

        let deviceBox = SendableDeviceBox(device: device)

        return try await Task.detached(priority: .userInitiated) {
            try Self.loadSynchronously(url: url, ext: ext, device: deviceBox.device)
        }.value
    }

    private static func loadSynchronously(
        url: URL,
        ext: String,
        device: MTLDevice
    ) throws -> (root: StageNode, upAxis: AssetUpAxis, triangleCount: Int) {
        let allocator = MTKMeshBufferAllocator(device: device)
        let asset = MDLAsset(url: url, vertexDescriptor: nil, bufferAllocator: allocator)

        guard asset.count > 0 else {
            throw AssetImportError.emptyAsset
        }

        // Resolve embedded USDZ and sidecar MTL/OBJ textures into MDLTextureSampler
        asset.loadTextures()

        // Respect explicit Z-up metadata on USD assets, otherwise use format-aware default
        let upAxis: AssetUpAxis
        if abs(asset.upAxis.z) > 0.9 && abs(asset.upAxis.y) < 0.2 {
            upAxis = .zUp
        } else {
            upAxis = StageNormalizer.defaultUpAxis(forFileExtension: ext)
        }

        let textureLoader = MTKTextureLoader(device: device)
        var textureCache: [ObjectIdentifier: MTLTexture] = [:]
        var totalTriangles = 0

        let rootName = url.deletingPathExtension().lastPathComponent
        let rootNode = StageNode(
            name: rootName.isEmpty ? "ImportedAsset" : rootName,
            localTransform: matrix_identity_float4x4,
            castsShadow: false,
            receivesReflection: false
        )

        let forceSmoothNormals = (ext == "stl")

        // Pre-pass across the entire hierarchy in Double to detect extreme finite coordinates (> 1e9 or Float overflow).
        // When triggered, ONE shared whole-model Double normalization is applied to all meshes' world-space vertices so
        // multi-part layouts, relative offsets, orientations, and size ratios are preserved identically.
        let sharedNormalization = computeSharedWorldNormalizationIfNeeded(for: asset)

        for i in 0..<asset.count {
            let topObject = asset.object(at: i)
            if let child = convertObject(
                topObject,
                parentWorldTransformD: matrix_identity_double4x4,
                sharedNormalization: sharedNormalization,
                device: device,
                textureLoader: textureLoader,
                textureCache: &textureCache,
                forceSmoothNormals: forceSmoothNormals,
                totalTriangles: &totalTriangles
            ) {
                rootNode.children.append(child)
            }
        }

        guard totalTriangles > 0 else {
            throw AssetImportError.emptyAsset
        }

        return (rootNode, upAxis, totalTriangles)
    }

    private struct SharedWorldNormalization {
        let centerD: SIMD3<Double>
        let invScaleD: Double
    }

    private static func toDoubleMatrix(_ m: simd_float4x4) -> simd_double4x4 {
        let cols = [m.columns.0, m.columns.1, m.columns.2, m.columns.3]
        for c in cols {
            if !c.x.isFinite || !c.y.isFinite || !c.z.isFinite || !c.w.isFinite {
                return matrix_identity_double4x4
            }
        }
        return simd_double4x4(columns: (
            SIMD4<Double>(Double(m.columns.0.x), Double(m.columns.0.y), Double(m.columns.0.z), Double(m.columns.0.w)),
            SIMD4<Double>(Double(m.columns.1.x), Double(m.columns.1.y), Double(m.columns.1.z), Double(m.columns.1.w)),
            SIMD4<Double>(Double(m.columns.2.x), Double(m.columns.2.y), Double(m.columns.2.z), Double(m.columns.2.w)),
            SIMD4<Double>(Double(m.columns.3.x), Double(m.columns.3.y), Double(m.columns.3.z), Double(m.columns.3.w))
        ))
    }

    private static func computeSharedWorldNormalizationIfNeeded(for asset: MDLAsset) -> SharedWorldNormalization? {
        var globalMinD = SIMD3<Double>(repeating: .greatestFiniteMagnitude)
        var globalMaxD = SIMD3<Double>(repeating: -.greatestFiniteMagnitude)
        var hasFiniteVertex = false

        func accumulate(_ object: MDLObject, parentWorldD: simd_double4x4) {
            let localD = object.transform.map { toDoubleMatrix($0.matrix) } ?? matrix_identity_double4x4
            let worldD = parentWorldD * localD

            if let mdlMesh = object as? MDLMesh,
               mdlMesh.vertexCount > 0,
               let posData = mdlMesh.vertexAttributeData(forAttributeNamed: MDLVertexAttributePosition, as: .float3)
            {
                let posPtr = posData.dataStart
                let posStride = posData.stride
                for i in 0..<mdlMesh.vertexCount {
                    let p = posPtr.advanced(by: i * posStride).assumingMemoryBound(to: SIMD3<Float>.self).pointee
                    guard p.x.isFinite && p.y.isFinite && p.z.isFinite else { continue }
                    let wp4 = worldD * SIMD4<Double>(Double(p.x), Double(p.y), Double(p.z), 1.0)
                    let wp = SIMD3<Double>(wp4.x, wp4.y, wp4.z)
                    if wp.x.isFinite && wp.y.isFinite && wp.z.isFinite {
                        globalMinD = simd_min(globalMinD, wp)
                        globalMaxD = simd_max(globalMaxD, wp)
                        hasFiniteVertex = true
                    }
                }
            }

            for child in object.children.objects {
                accumulate(child, parentWorldD: worldD)
            }
        }

        for i in 0..<asset.count {
            accumulate(asset.object(at: i), parentWorldD: matrix_identity_double4x4)
        }

        guard hasFiniteVertex else { return nil }

        let spanD = globalMaxD - globalMinD
        let maxAbsCoord = max(
            max(abs(globalMinD.x), abs(globalMaxD.x)),
            max(max(abs(globalMinD.y), abs(globalMaxD.y)), max(abs(globalMinD.z), abs(globalMaxD.z)))
        )
        let maxSpanD = max(spanD.x, max(spanD.y, spanD.z))

        let floatBoundsFinite =
            Float(globalMinD.x).isFinite && Float(globalMinD.y).isFinite && Float(globalMinD.z).isFinite &&
            Float(globalMaxD.x).isFinite && Float(globalMaxD.y).isFinite && Float(globalMaxD.z).isFinite &&
            Float(spanD.x).isFinite && Float(spanD.y).isFinite && Float(spanD.z).isFinite

        guard maxAbsCoord > 1e9 || maxSpanD > 1e9 || !floatBoundsFinite else {
            return nil
        }

        let centerD = globalMinD + spanD * 0.5
        let invScaleD = maxSpanD > 1e-12 ? (2.0 / maxSpanD) : 1.0
        return SharedWorldNormalization(centerD: centerD, invScaleD: invScaleD)
    }

    private static func convertObject(
        _ object: MDLObject,
        parentWorldTransformD: simd_double4x4,
        sharedNormalization: SharedWorldNormalization?,
        device: MTLDevice,
        textureLoader: MTKTextureLoader,
        textureCache: inout [ObjectIdentifier: MTLTexture],
        forceSmoothNormals: Bool,
        totalTriangles: inout Int
    ) -> StageNode? {
        let localTransform: simd_float4x4
        if let transform = object.transform {
            localTransform = transform.matrix
        } else {
            localTransform = matrix_identity_float4x4
        }

        let worldTransformD = parentWorldTransformD * toDoubleMatrix(localTransform)

        let nodeName = object.name.isEmpty ? "Node" : object.name
        // When shared world-space normalization is active, vertices are baked into the shared normalized world frame,
        // so node.localTransform becomes identity to prevent double-transforming parts.
        let node = StageNode(
            name: nodeName,
            localTransform: sharedNormalization != nil ? matrix_identity_float4x4 : localTransform,
            mesh: nil,
            children: [],
            isVisible: true,
            castsShadow: true,
            receivesReflection: true,
            passTag: .opaque
        )

        if let mdlMesh = object as? MDLMesh {
            let (stageMesh, triCount) = convertMesh(
                mdlMesh,
                worldTransformD: worldTransformD,
                sharedNormalization: sharedNormalization,
                device: device,
                textureLoader: textureLoader,
                textureCache: &textureCache,
                forceSmoothNormals: forceSmoothNormals
            )
            node.mesh = stageMesh
            totalTriangles += triCount
        }

        for childObject in object.children.objects {
            if let childNode = convertObject(
                childObject,
                parentWorldTransformD: worldTransformD,
                sharedNormalization: sharedNormalization,
                device: device,
                textureLoader: textureLoader,
                textureCache: &textureCache,
                forceSmoothNormals: forceSmoothNormals,
                totalTriangles: &totalTriangles
            ) {
                node.children.append(childNode)
            }
        }

        if node.mesh == nil && node.children.isEmpty {
            return nil
        }
        return node
    }

    private static func convertMesh(
        _ mdlMesh: MDLMesh,
        worldTransformD: simd_double4x4,
        sharedNormalization: SharedWorldNormalization?,
        device: MTLDevice,
        textureLoader: MTKTextureLoader,
        textureCache: inout [ObjectIdentifier: MTLTexture],
        forceSmoothNormals: Bool
    ) -> (StageMesh?, Int) {
        let vertexCount = mdlMesh.vertexCount
        guard vertexCount > 0 else { return (nil, 0) }

        guard let posData = mdlMesh.vertexAttributeData(forAttributeNamed: MDLVertexAttributePosition, as: .float3) else {
            return (nil, 0)
        }

        let normData = mdlMesh.vertexAttributeData(forAttributeNamed: MDLVertexAttributeNormal, as: .float3)
        let tangData = mdlMesh.vertexAttributeData(forAttributeNamed: MDLVertexAttributeTangent, as: .float4)
        let uvData = mdlMesh.vertexAttributeData(forAttributeNamed: MDLVertexAttributeTextureCoordinate, as: .float2)
        let colData = mdlMesh.vertexAttributeData(forAttributeNamed: MDLVertexAttributeColor, as: .float4)

        var positions = [SIMD3<Float>](repeating: .zero, count: vertexCount)
        var minPt = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var maxPt = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)

        let posPtr = posData.dataStart
        let posStride = posData.stride

        // Upper 3x3 world transform & inverse-transpose used only when baking shared world-space normalization.
        let worldUpper3D = simd_double3x3(
            SIMD3<Double>(worldTransformD.columns.0.x, worldTransformD.columns.0.y, worldTransformD.columns.0.z),
            SIMD3<Double>(worldTransformD.columns.1.x, worldTransformD.columns.1.y, worldTransformD.columns.1.z),
            SIMD3<Double>(worldTransformD.columns.2.x, worldTransformD.columns.2.y, worldTransformD.columns.2.z)
        )
        let worldDetD = simd_determinant(worldUpper3D)
        let worldNormal3D: simd_double3x3 = (abs(worldDetD) > 1e-18 && worldDetD.isFinite)
            ? simd_transpose(simd_inverse(worldUpper3D))
            : matrix_identity_double3x3
        let flipMirroredWinding = (sharedNormalization != nil && worldDetD < 0.0)

        for i in 0..<vertexCount {
            let p = posPtr.advanced(by: i * posStride).assumingMemoryBound(to: SIMD3<Float>.self).pointee
            let safeP = (p.x.isFinite && p.y.isFinite && p.z.isFinite) ? p : .zero

            let outP: SIMD3<Float>
            if let sharedNorm = sharedNormalization {
                let wp4 = worldTransformD * SIMD4<Double>(Double(safeP.x), Double(safeP.y), Double(safeP.z), 1.0)
                let normD = (SIMD3<Double>(wp4.x, wp4.y, wp4.z) - sharedNorm.centerD) * sharedNorm.invScaleD
                let normF = SIMD3<Float>(Float(normD.x), Float(normD.y), Float(normD.z))
                outP = (normF.x.isFinite && normF.y.isFinite && normF.z.isFinite) ? normF : .zero
            } else {
                outP = safeP
            }

            positions[i] = outP
            minPt = simd_min(minPt, outP)
            maxPt = simd_max(maxPt, outP)
        }

        // Extract triangulated UInt32 indices per submesh first so we can run crease-preserving normal smoothing
        guard let mdlSubmeshes = mdlMesh.submeshes as? [MDLSubmesh], !mdlSubmeshes.isEmpty else {
            return (nil, 0)
        }

        var submeshIndices: [([UInt32], MDLSubmesh)] = []
        var allTriangleIndices: [UInt32] = []
        submeshIndices.reserveCapacity(mdlSubmeshes.count)

        for sub in mdlSubmeshes {
            var tris = extractTriangulatedIndices(from: sub, maxVertexCount: vertexCount)
            if flipMirroredWinding {
                for t in stride(from: 0, to: tris.count, by: 3) {
                    tris.swapAt(t + 1, t + 2)
                }
            }
            if !tris.isEmpty {
                submeshIndices.append((tris, sub))
                allTriangleIndices.append(contentsOf: tris)
            }
        }

        guard !allTriangleIndices.isEmpty else { return (nil, 0) }

        // Determine vertex normals (smooth faceted STL or missing/degenerate normals)
        var normals = [SIMD3<Float>](repeating: SIMD3<Float>(0, 1, 0), count: vertexCount)
        var hasValidNormals = false
        if !forceSmoothNormals, let normData {
            let nPtr = normData.dataStart
            let nStride = normData.stride
            var validCount = 0
            for i in 0..<vertexCount {
                let n = nPtr.advanced(by: i * nStride).assumingMemoryBound(to: SIMD3<Float>.self).pointee
                let len = simd_length(n)
                if len > 1e-5 && len.isFinite {
                    if sharedNormalization != nil {
                        let nd = worldNormal3D * SIMD3<Double>(Double(n.x), Double(n.y), Double(n.z))
                        let ndLen = simd_length(nd)
                        if ndLen > 1e-12 && ndLen.isFinite {
                            let unitD = nd / ndLen
                            normals[i] = SIMD3<Float>(Float(unitD.x), Float(unitD.y), Float(unitD.z))
                            validCount += 1
                        }
                    } else {
                        normals[i] = n / len
                        validCount += 1
                    }
                }
            }
            hasValidNormals = (validCount > vertexCount / 2)
        }

        if !hasValidNormals {
            normals = StageNormalizer.computeSmoothNormals(
                positions: positions,
                indices: allTriangleIndices,
                creaseCosineThreshold: 0.64
            )
        }

        // UVs
        var uvs = [SIMD2<Float>](repeating: .zero, count: vertexCount)
        if let uvData {
            let uPtr = uvData.dataStart
            let uStride = uvData.stride
            for i in 0..<vertexCount {
                let uv = uPtr.advanced(by: i * uStride).assumingMemoryBound(to: SIMD2<Float>.self).pointee
                if uv.x.isFinite && uv.y.isFinite {
                    // ModelIO UVs are bottom-left origin; flip V to match Metal top-left sampling
                    uvs[i] = SIMD2<Float>(uv.x, 1.0 - uv.y)
                }
            }
        }

        // Vertex colors (for .ply / vertex-colored models)
        var colors = [SIMD4<Float>](repeating: SIMD4<Float>(1, 1, 1, 1), count: vertexCount)
        var hasNonWhiteVertexColor = false
        if let colData {
            let cPtr = colData.dataStart
            let cStride = colData.stride
            for i in 0..<vertexCount {
                let c = cPtr.advanced(by: i * cStride).assumingMemoryBound(to: SIMD4<Float>.self).pointee
                if c.x.isFinite && c.y.isFinite && c.z.isFinite && c.w.isFinite {
                    colors[i] = c
                    if abs(c.x - 1.0) > 0.01 || abs(c.y - 1.0) > 0.01 || abs(c.z - 1.0) > 0.01 {
                        hasNonWhiteVertexColor = true
                    }
                }
            }
        }

        // Tangents
        var tangents = [SIMD4<Float>](repeating: SIMD4<Float>(1, 0, 0, 1), count: vertexCount)
        let tangentHandednessSign: Float = flipMirroredWinding ? -1.0 : 1.0
        if let tangData {
            let tPtr = tangData.dataStart
            let tStride = tangData.stride
            for i in 0..<vertexCount {
                let t = tPtr.advanced(by: i * tStride).assumingMemoryBound(to: SIMD4<Float>.self).pointee
                let xyz = SIMD3<Float>(t.x, t.y, t.z)
                let len = simd_length(xyz)
                if len > 1e-5 && len.isFinite {
                    if sharedNormalization != nil {
                        let td = worldUpper3D * SIMD3<Double>(Double(xyz.x), Double(xyz.y), Double(xyz.z))
                        let tdLen = simd_length(td)
                        if tdLen > 1e-12 && tdLen.isFinite {
                            let unitT = td / tdLen
                            let w = (t.w < 0 ? -1.0 : 1.0) * tangentHandednessSign
                            tangents[i] = SIMD4<Float>(Float(unitT.x), Float(unitT.y), Float(unitT.z), w)
                        } else {
                            tangents[i] = fallbackTangent(for: normals[i])
                        }
                    } else {
                        let normT = xyz / len
                        tangents[i] = SIMD4<Float>(normT.x, normT.y, normT.z, t.w < 0 ? -1.0 : 1.0)
                    }
                } else {
                    tangents[i] = fallbackTangent(for: normals[i])
                }
            }
        } else {
            for i in 0..<vertexCount {
                tangents[i] = fallbackTangent(for: normals[i])
            }
        }

        // Assemble canonical 80-byte StageVertex buffer
        var vertices: [StageVertex] = []
        vertices.reserveCapacity(vertexCount)
        for i in 0..<vertexCount {
            vertices.append(StageVertex(
                position: positions[i],
                normal: normals[i],
                tangent: tangents[i],
                uv0: uvs[i],
                color: colors[i]
            ))
        }

        let vLength = vertices.count * MemoryLayout<StageVertex>.stride
        guard let vertexBuffer = vertices.withUnsafeBytes({ raw in
            device.makeBuffer(bytes: raw.baseAddress!, length: vLength, options: .storageModeShared)
        }) else {
            return (nil, 0)
        }

        var stageSubmeshes: [StageSubmesh] = []
        var meshTriangleCount = 0

        for (triIndices, mdlSubmesh) in submeshIndices {
            let iLength = triIndices.count * MemoryLayout<UInt32>.stride
            guard let indexBuffer = triIndices.withUnsafeBytes({ raw in
                device.makeBuffer(bytes: raw.baseAddress!, length: iLength, options: .storageModeShared)
            }) else {
                continue
            }

            var mat = convertMaterial(
                mdlSubmesh.material,
                textureLoader: textureLoader,
                textureCache: &textureCache
            )
            if hasNonWhiteVertexColor {
                mat.usesVertexColor = true
            }

            stageSubmeshes.append(StageSubmesh(
                indexBuffer: indexBuffer,
                indexCount: triIndices.count,
                indexType: .uint32,
                primitiveType: .triangle,
                material: mat
            ))
            meshTriangleCount += triIndices.count / 3
        }

        guard !stageSubmeshes.isEmpty else { return (nil, 0) }

        let stageMesh = StageMesh(
            vertexBuffer: vertexBuffer,
            vertexCount: vertexCount,
            skinBuffer: nil,
            submeshes: stageSubmeshes,
            localBoundsMin: minPt,
            localBoundsMax: maxPt
        )
        return (stageMesh, meshTriangleCount)
    }

    private static func extractTriangulatedIndices(from submesh: MDLSubmesh, maxVertexCount: Int) -> [UInt32] {
        let count = submesh.indexCount
        guard count >= 3 else { return [] }

        let map = submesh.indexBuffer.map()
        let rawPtr = map.bytes

        var rawIndices = [UInt32]()
        rawIndices.reserveCapacity(count)

        switch submesh.indexType {
        case .uInt8:
            let typed = rawPtr.assumingMemoryBound(to: UInt8.self)
            for i in 0..<count { rawIndices.append(UInt32(typed[i])) }
        case .uInt16:
            let typed = rawPtr.assumingMemoryBound(to: UInt16.self)
            for i in 0..<count { rawIndices.append(UInt32(typed[i])) }
        case .uInt32:
            let typed = rawPtr.assumingMemoryBound(to: UInt32.self)
            for i in 0..<count { rawIndices.append(typed[i]) }
        case .invalid:
            return []
        @unknown default:
            return []
        }

        let maxIdx = UInt32(max(0, maxVertexCount - 1))

        switch submesh.geometryType {
        case .triangles:
            let triIndicesCount = (rawIndices.count / 3) * 3
            var out: [UInt32] = []
            out.reserveCapacity(triIndicesCount)
            for i in stride(from: 0, to: triIndicesCount, by: 3) {
                let a = min(rawIndices[i], maxIdx)
                let b = min(rawIndices[i + 1], maxIdx)
                let c = min(rawIndices[i + 2], maxIdx)
                if a != b && b != c && a != c {
                    out.append(contentsOf: [a, b, c])
                }
            }
            return out

        case .triangleStrips:
            var out: [UInt32] = []
            out.reserveCapacity(max(0, (rawIndices.count - 2) * 3))
            for i in 0..<(rawIndices.count - 2) {
                let a = min(rawIndices[i], maxIdx)
                let b = min(rawIndices[i + 1], maxIdx)
                let c = min(rawIndices[i + 2], maxIdx)
                guard a != b && b != c && a != c else { continue }
                if i % 2 == 0 {
                    out.append(contentsOf: [a, b, c])
                } else {
                    out.append(contentsOf: [a, c, b])
                }
            }
            return out

        case .quads:
            let quadCount = rawIndices.count / 4
            var out: [UInt32] = []
            out.reserveCapacity(quadCount * 6)
            for q in 0..<quadCount {
                let a = min(rawIndices[q * 4], maxIdx)
                let b = min(rawIndices[q * 4 + 1], maxIdx)
                let c = min(rawIndices[q * 4 + 2], maxIdx)
                let d = min(rawIndices[q * 4 + 3], maxIdx)
                out.append(contentsOf: [a, b, c, a, c, d])
            }
            return out

        case .variableTopology:
            guard let topology = submesh.topology,
                  let faceCountsBuf = topology.faceCount > 0 ? topology.faceTopology : nil
            else {
                return []
            }
            let faceCountsMap = faceCountsBuf.map()
            let faceCountsPtr = faceCountsMap.bytes.assumingMemoryBound(to: UInt8.self)
            var out: [UInt32] = []
            var cursor = 0
            for f in 0..<topology.faceCount {
                let vertsInFace = Int(faceCountsPtr[f])
                guard vertsInFace >= 3, cursor + vertsInFace <= rawIndices.count else {
                    cursor += vertsInFace
                    continue
                }
                let rootIdx = min(rawIndices[cursor], maxIdx)
                for k in 1..<(vertsInFace - 1) {
                    let b = min(rawIndices[cursor + k], maxIdx)
                    let c = min(rawIndices[cursor + k + 1], maxIdx)
                    out.append(contentsOf: [rootIdx, b, c])
                }
                cursor += vertsInFace
            }
            return out

        default:
            return []
        }
    }

    private static func convertMaterial(
        _ mdlMaterial: MDLMaterial?,
        textureLoader: MTKTextureLoader,
        textureCache: inout [ObjectIdentifier: MTLTexture]
    ) -> StageMaterial {
        var mat = StageMaterial()
        guard let mdlMaterial else { return mat }

        mat.doubleSided = (mdlMaterial.materialFace == .doubleSided)

        // Base color (albedo): load texture as sRGB
        if let prop = mdlMaterial.property(with: .baseColor) {
            if let tex = loadTexture(from: prop, sRGB: true, loader: textureLoader, cache: &textureCache) {
                mat.albedoTexture = tex
                mat.baseColor = SIMD4<Float>(1, 1, 1, 1)
            } else if let rgba = readColor4(from: prop) {
                mat.baseColor = rgba
            }
        }

        // Metallic: load texture as linear (SRGB = false)
        if let prop = mdlMaterial.property(with: .metallic) {
            if let tex = loadTexture(from: prop, sRGB: false, loader: textureLoader, cache: &textureCache) {
                mat.metallicTexture = tex
                mat.metallic = 1.0
            } else if let scalar = readScalar(from: prop) {
                mat.metallic = min(max(scalar, 0.0), 1.0)
            }
        }

        // Roughness: load texture as linear (SRGB = false)
        if let prop = mdlMaterial.property(with: .roughness) {
            if let tex = loadTexture(from: prop, sRGB: false, loader: textureLoader, cache: &textureCache) {
                mat.roughnessTexture = tex
                mat.roughness = 1.0
            } else if let scalar = readScalar(from: prop) {
                mat.roughness = min(max(scalar, 0.05), 0.98)
            }
        }

        // Normal map: load texture as linear (SRGB = false)
        if let prop = mdlMaterial.property(with: .tangentSpaceNormal) ?? mdlMaterial.property(with: .bump) {
            if let tex = loadTexture(from: prop, sRGB: false, loader: textureLoader, cache: &textureCache) {
                mat.normalTexture = tex
            }
        }

        // Emissive: load texture as sRGB
        if let prop = mdlMaterial.property(with: .emission) {
            if let tex = loadTexture(from: prop, sRGB: true, loader: textureLoader, cache: &textureCache) {
                mat.emissiveTexture = tex
                mat.emissive = SIMD3<Float>(1, 1, 1)
            } else if let rgba = readColor4(from: prop) {
                mat.emissive = SIMD3<Float>(rgba.x, rgba.y, rgba.z)
            }
        }

        // Opacity
        if let prop = mdlMaterial.property(with: .opacity), let scalar = readScalar(from: prop) {
            mat.opacity = min(max(scalar, 0.0), 1.0)
        }

        return mat
    }

    private static func loadTexture(
        from property: MDLMaterialProperty,
        sRGB: Bool,
        loader: MTKTextureLoader,
        cache: inout [ObjectIdentifier: MTLTexture]
    ) -> MTLTexture? {
        guard property.type == .texture,
              let sampler = property.textureSamplerValue,
              let mdlTexture = sampler.texture
        else {
            return nil
        }

        let key = ObjectIdentifier(mdlTexture)
        if let cached = cache[key] {
            return cached
        }

        let options: [MTKTextureLoader.Option: Any] = [
            .SRGB: sRGB,
            .generateMipmaps: true,
            .textureUsage: NSNumber(value: MTLTextureUsage.shaderRead.rawValue),
            .textureStorageMode: NSNumber(value: MTLStorageMode.shared.rawValue)
        ]

        if let tex = try? loader.newTexture(texture: mdlTexture, options: options) {
            cache[key] = tex
            return tex
        }
        return nil
    }

    private static func readColor4(from property: MDLMaterialProperty) -> SIMD4<Float>? {
        switch property.type {
        case .float4:
            return property.float4Value
        case .float3:
            let v = property.float3Value
            return SIMD4<Float>(v.x, v.y, v.z, 1.0)
        case .color:
            guard let cgColor = property.color else { return nil }
            let srgbSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
            let converted = cgColor.converted(to: srgbSpace, intent: .defaultIntent, options: nil) ?? cgColor
            guard let comps = converted.components else { return nil }
            if comps.count >= 4 {
                return SIMD4<Float>(Float(comps[0]), Float(comps[1]), Float(comps[2]), Float(comps[3]))
            } else if comps.count == 3 {
                return SIMD4<Float>(Float(comps[0]), Float(comps[1]), Float(comps[2]), 1.0)
            } else if comps.count == 2 {
                let g = Float(comps[0])
                return SIMD4<Float>(g, g, g, Float(comps[1]))
            } else if comps.count == 1 {
                let g = Float(comps[0])
                return SIMD4<Float>(g, g, g, 1.0)
            }
            return nil
        case .float:
            let g = property.floatValue
            return SIMD4<Float>(g, g, g, 1.0)
        default:
            return nil
        }
    }

    private static func readScalar(from property: MDLMaterialProperty) -> Float? {
        switch property.type {
        case .float:
            return property.floatValue
        case .float3:
            return property.float3Value.x
        case .float4:
            return property.float4Value.x
        case .color:
            return readColor4(from: property)?.x
        default:
            return nil
        }
    }

    private static func fallbackTangent(for normal: SIMD3<Float>) -> SIMD4<Float> {
        let up = abs(normal.y) < 0.99 ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
        let t = simd_normalize(simd_cross(up, normal))
        return SIMD4<Float>(t.x, t.y, t.z, 1.0)
    }
}

// MARK: - Extensible Asset Importer Registry

final class AssetImporterRegistry: @unchecked Sendable {
    static let shared = AssetImporterRegistry()

    private let lock = NSLock()
    private var importers: [any AssetImporter]

    init(importers: [any AssetImporter] = [GLBAvatarImporter(), ModelIOImporter()]) {
        self.importers = importers
    }

    /// Registers an additional importer (e.g. a future `GLTFKit2` or `ThreeMF` importer).
    /// Newly registered importers take priority over earlier ones for overlapping extensions.
    func register(_ importer: any AssetImporter) {
        lock.lock()
        defer { lock.unlock() }
        importers.insert(importer, at: 0)
    }

    var supportedExtensions: Set<String> {
        lock.lock()
        defer { lock.unlock() }
        return importers.reduce(into: Set<String>()) { result, imp in
            result.formUnion(imp.supportedExtensions)
        }
    }

    func importer(forExtension ext: String) -> (any AssetImporter)? {
        let clean = ext.trimmingCharacters(in: CharacterSet(charactersIn: ". \t\n")).lowercased()
        lock.lock()
        defer { lock.unlock() }
        return importers.first { $0.supportedExtensions.contains(clean) }
    }

    func importAsset(
        url: URL,
        packageRootURL: URL? = nil,
        device: MTLDevice
    ) async throws -> (root: StageNode, upAxis: AssetUpAxis, triangleCount: Int) {
        let ext = url.pathExtension.lowercased()
        guard let importer = importer(forExtension: ext) else {
            throw AssetImportError.unsupportedFormat(ext)
        }
        return try await importer.importAsset(url: url, packageRootURL: packageRootURL, device: device)
    }
}
