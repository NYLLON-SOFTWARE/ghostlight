import Compression
import CoreGraphics
import Foundation
import ImageIO
import Metal
import simd

// MARK: - Loaded Rigged Avatar Metadata

/// Describes a single renderable mesh node produced by `GLBAvatarImporter`, linking it to its skin and shader classification.
struct LoadedAvatarPart: @unchecked Sendable {
    let node: StageNode
    let skinIndex: Int?
    let isEyeOrMouthInterior: Bool
    let hasMorphTargets: Bool
    let matchedMorphChannels: Int
}

/// Complete rigged avatar asset imported from a `.glb` or `.gltf` file, preserving skeleton hierarchy,
/// semantic facial/upper-body joints, sparse FP16 ARKit-52 morph targets, and decoded PBR textures.
struct LoadedAvatarAsset: @unchecked Sendable {
    let name: String
    let rootNode: StageNode
    let parts: [LoadedAvatarPart]
    let skeletons: [AvatarSkeleton]
    let totalTriangles: Int
    let matchedMorphChannels: Int
    let localBoundsMin: SIMD3<Float>
    let localBoundsMax: SIMD3<Float>

    /// Returns the skeleton with the strongest head/face semantic coverage (or the first available skin).
    var primarySkeleton: AvatarSkeleton? {
        skeletons.max { lhs, rhs in
            Self.semanticScore(lhs) < Self.semanticScore(rhs)
        }
    }

    private static func semanticScore(_ skel: AvatarSkeleton) -> Int {
        var score = 0
        if skel.headIndex != nil { score += 4 }
        if skel.neckIndex != nil { score += 3 }
        if skel.chestIndex != nil || skel.spineIndex != nil { score += 2 }
        if skel.jawIndex != nil { score += 2 }
        if skel.leftEyeIndex != nil { score += 2 }
        if skel.rightEyeIndex != nil { score += 2 }
        return score * 1000 + skel.jointCount
    }
}

// MARK: - Thread-Safe MTLDevice Wrapper

private struct GLBSendableDeviceBox: @unchecked Sendable {
    let device: MTLDevice
}

// MARK: - Zero-Dependency Native glTF 2.0 (.glb / .gltf) Avatar Importer

/// Native zero-dependency Swift 6 glTF 2.0 (`.glb` and `.gltf`) importer supporting:
/// - Embedded GLB binary chunks, `data:` base64 URIs, and sandboxed relative `.bin`/image files
/// - Full PBR vertex attributes (`POSITION`, `NORMAL`, `TANGENT`, `TEXCOORD_0`, `COLOR_0`, `JOINTS_0`, `WEIGHTS_0`)
/// - Skeletal `skins` with `inverseBindMatrices`, full node hierarchy, and semantic joint auto-detection
///   (Avaturn, MetaPerson, Ready Player Me, Mixamo, VRM, ICT-FaceKit)
/// - Named ARKit-52 morph targets compiled into sparse FP16 CSR GPU `MorphTargetSet` buffers (including glTF sparse accessors)
/// - Embedded PNG / JPEG / WebP texture decoding via `ImageIO` (`CGImageSourceCreateWithData`)
final class GLBAvatarImporter: AssetImporter {
    let supportedExtensions: Set<String> = ["glb", "gltf"]

    init() {}

    func importAsset(
        url: URL,
        device: MTLDevice
    ) async throws -> (root: StageNode, upAxis: AssetUpAxis, triangleCount: Int) {
        try await importAsset(url: url, packageRootURL: nil, device: device)
    }

    func importAsset(
        url: URL,
        packageRootURL: URL?,
        device: MTLDevice
    ) async throws -> (root: StageNode, upAxis: AssetUpAxis, triangleCount: Int) {
        let ext = url.pathExtension.lowercased()
        guard supportedExtensions.contains(ext) else {
            throw AssetImportError.unsupportedFormat(ext)
        }
        let deviceBox = GLBSendableDeviceBox(device: device)
        let loaded = try await Task.detached(priority: .userInitiated) {
            try Self.loadRiggedAvatar(from: url, packageRootURL: packageRootURL, device: deviceBox.device)
        }.value
        return (loaded.rootNode, .yUp, loaded.totalTriangles)
    }

    /// Directly loads a rigged avatar `.glb` or `.gltf` file from disk, returning full skeleton & morph target metadata.
    /// Pass `packageRootURL` when loading a nested `.gltf` inside a staged package directory (e.g. `models/avatar.gltf`
    /// referencing `../buffers/avatar.bin`) so relative URIs resolve from the `.gltf` folder while containment is enforced
    /// strictly against `packageRootURL`.
    static func loadRiggedAvatar(
        from url: URL,
        packageRootURL: URL? = nil,
        device: MTLDevice
    ) throws -> LoadedAvatarAsset {
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw AssetImportError.loadFailed("Unable to read '\(url.lastPathComponent)': \(error.localizedDescription)")
        }
        let name = url.deletingPathExtension().lastPathComponent
        return try loadRiggedAvatar(
            from: data,
            baseURL: url.deletingLastPathComponent(),
            packageRootURL: packageRootURL,
            name: name.isEmpty ? "Avatar" : name,
            device: device
        )
    }

    /// Directly loads a rigged avatar from raw `.glb` binary or `.gltf` JSON bytes.
    static func loadRiggedAvatar(
        from data: Data,
        baseURL: URL?,
        packageRootURL: URL? = nil,
        name: String,
        device: MTLDevice
    ) throws -> LoadedAvatarAsset {
        let (jsonData, embeddedBin) = try extractGLTFPayloads(from: data)

        let doc: GLTFDocument
        do {
            doc = try JSONDecoder().decode(GLTFDocument.self, from: jsonData)
        } catch {
            throw AssetImportError.loadFailed("Invalid glTF JSON payload: \(error.localizedDescription)")
        }

        if let required = doc.extensionsRequired,
           required.contains("KHR_draco_mesh_compression")
        {
            throw AssetImportError.loadFailed(Self.dracoUnsupportedMessage)
        }

        let buffers = try resolveBuffers(
            doc: doc,
            embeddedBin: embeddedBin,
            baseURL: baseURL,
            packageRootURL: packageRootURL
        )
        let reader = GLTFAccessorReader(doc: doc, buffers: buffers)
        let textureLoader = GLTFTextureDecoder(
            doc: doc,
            buffers: buffers,
            baseURL: baseURL,
            packageRootURL: packageRootURL,
            device: device
        )

        let gltfNodes = doc.nodes ?? []
        let nodeCount = gltfNodes.count

        // Build parent map & local/world transforms across the glTF node graph
        var nodeParents = [Int](repeating: -1, count: nodeCount)
        var nodeLocals = [simd_float4x4](repeating: matrix_identity_float4x4, count: nodeCount)
        for i in 0..<nodeCount {
            nodeLocals[i] = gltfNodes[i].localMatrix()
            if let children = gltfNodes[i].children {
                for c in children where c >= 0 && c < nodeCount {
                    nodeParents[c] = i
                }
            }
        }

        var nodeWorlds = [simd_float4x4](repeating: matrix_identity_float4x4, count: nodeCount)
        var visited = [UInt8](repeating: 0, count: nodeCount)
        var chain: [Int] = []
        chain.reserveCapacity(min(nodeCount, 64))

        // Iterative cycle-safe world-transform resolution (cannot stack-overflow on deep or cyclic node graphs)
        for startIdx in 0..<nodeCount {
            if visited[startIdx] == 2 { continue }
            chain.removeAll(keepingCapacity: true)
            var cur = startIdx
            var resolvedParent = matrix_identity_float4x4

            while cur >= 0 && cur < nodeCount {
                if visited[cur] == 2 {
                    resolvedParent = nodeWorlds[cur]
                    break
                }
                if visited[cur] == 1 {
                    resolvedParent = matrix_identity_float4x4
                    break
                }
                visited[cur] = 1
                chain.append(cur)
                let p = nodeParents[cur]
                if p >= 0 && p < nodeCount && p != cur {
                    cur = p
                } else {
                    resolvedParent = matrix_identity_float4x4
                    break
                }
            }

            var running = resolvedParent
            for idx in chain.reversed() {
                running = running * nodeLocals[idx]
                nodeWorlds[idx] = running
                visited[idx] = 2
            }
        }

        // Parse skins into semantic `AvatarSkeleton` instances
        let gltfSkins = doc.skins ?? []
        var skeletons: [AvatarSkeleton] = []
        skeletons.reserveCapacity(gltfSkins.count)

        for skin in gltfSkins {
            let skeleton = try buildSkeleton(
                skin: skin,
                gltfNodes: gltfNodes,
                nodeParents: nodeParents,
                nodeWorlds: nodeWorlds,
                reader: reader
            )
            skeletons.append(skeleton)
        }

        // Pre-compute rest skin matrices per skeleton so imported assets render cleanly in bind pose immediately
        let restSkinPalettes: [[simd_float4x4]] = skeletons.map { $0.computeSkinMatrices() }

        // Determine active scene roots
        let rootIndices: [Int]
        if let scenes = doc.scenes, !scenes.isEmpty {
            let sceneIdx = min(max(doc.scene ?? 0, 0), scenes.count - 1)
            rootIndices = scenes[sceneIdx].nodes ?? []
        } else {
            rootIndices = (0..<nodeCount).filter { nodeParents[$0] == -1 }
        }

        let rootNode = StageNode(
            name: name.isEmpty ? "GLBAvatar" : name,
            localTransform: matrix_identity_float4x4,
            castsShadow: false,
            receivesReflection: false
        )

        var parts: [LoadedAvatarPart] = []
        var totalTriangles = 0
        var matchedARKitChannels: Set<Int> = []
        var globalMin = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var globalMax = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        var hasBounds = false

        func accumulateBounds(minPt: SIMD3<Float>, maxPt: SIMD3<Float>, transform: simd_float4x4) {
            let corners: [SIMD3<Float>] = [
                SIMD3<Float>(minPt.x, minPt.y, minPt.z),
                SIMD3<Float>(maxPt.x, minPt.y, minPt.z),
                SIMD3<Float>(minPt.x, maxPt.y, minPt.z),
                SIMD3<Float>(maxPt.x, maxPt.y, minPt.z),
                SIMD3<Float>(minPt.x, minPt.y, maxPt.z),
                SIMD3<Float>(maxPt.x, minPt.y, maxPt.z),
                SIMD3<Float>(minPt.x, maxPt.y, maxPt.z),
                SIMD3<Float>(maxPt.x, maxPt.y, maxPt.z)
            ]
            for c in corners {
                let wp = transform * SIMD4<Float>(c.x, c.y, c.z, 1.0)
                let p = SIMD3<Float>(wp.x, wp.y, wp.z)
                if p.x.isFinite && p.y.isFinite && p.z.isFinite {
                    globalMin = simd_min(globalMin, p)
                    globalMax = simd_max(globalMax, p)
                    hasBounds = true
                }
            }
        }

        var converted = [Bool](repeating: false, count: nodeCount)
        let maxHierarchyDepth = 512

        func convertNode(_ gltfNodeIdx: Int, parentWorld: simd_float4x4, depth: Int) throws -> StageNode? {
            guard gltfNodeIdx >= 0 && gltfNodeIdx < nodeCount, depth <= maxHierarchyDepth else { return nil }
            // Cycle & shared-DAG guard: prevent stack overflow or exponential duplication on malformed glTF graphs
            guard !converted[gltfNodeIdx] else { return nil }
            converted[gltfNodeIdx] = true

            let gNode = gltfNodes[gltfNodeIdx]
            let nodeName = gNode.name ?? "Node_\(gltfNodeIdx)"
            let localMat = nodeLocals[gltfNodeIdx]
            let worldMat = parentWorld * localMat

            // Preserve `localMat` on `stageNode` unconditionally so child nodes and unskinned primitives retain their
            // node transform; skinned primitives are attached directly to `rootNode` with identity per glTF §3.7.3.1.
            let stageNode = StageNode(
                name: nodeName,
                localTransform: localMat,
                castsShadow: false,
                receivesReflection: false
            )

            if let meshIdx = gNode.mesh,
               let gltfMeshes = doc.meshes,
               meshIdx >= 0 && meshIdx < gltfMeshes.count
            {
                let gltfMesh = gltfMeshes[meshIdx]
                let meshName = gltfMesh.name ?? nodeName
                let skinIdx: Int? = (gNode.skin != nil && gNode.skin! >= 0 && gNode.skin! < skeletons.count) ? gNode.skin : nil
                let skinPalette: [simd_float4x4]? = skinIdx.map { restSkinPalettes[$0] }

                for (primIdx, primitive) in gltfMesh.primitives.enumerated() {
                    guard let built = try buildPrimitiveMesh(
                        primitive: primitive,
                        mesh: gltfMesh,
                        doc: doc,
                        reader: reader,
                        textureLoader: textureLoader,
                        restSkinPalette: skinPalette,
                        device: device
                    ) else {
                        continue
                    }

                    let primName = gltfMesh.primitives.count > 1 ? "\(meshName)_prim\(primIdx)" : meshName
                    let materialName = primitive.material.flatMap { idx in
                        (doc.materials != nil && idx >= 0 && idx < doc.materials!.count) ? doc.materials![idx].name : nil
                    } ?? ""
                    let isEyeOrMouth = Self.classifyEyeOrMouthInterior(
                        nodeName: nodeName,
                        meshName: meshName,
                        materialName: materialName
                    )

                    let hasMorphs = (built.mesh.morphTargetSet != nil)
                    if let morphSet = built.mesh.morphTargetSet {
                        for ch in morphSet.arkitChannelMap where ch >= 0 && ch < 52 {
                            matchedARKitChannels.insert(ch)
                        }
                    }

                    let isSkinnedPrim = (skinIdx != nil && built.mesh.skinBuffer != nil)
                    let isBlendMaterial = (built.mesh.submeshes.first?.material.alphaMode == .blend)
                    let primNode = StageNode(
                        name: primName,
                        localTransform: matrix_identity_float4x4,
                        mesh: built.mesh,
                        castsShadow: !isBlendMaterial,
                        receivesReflection: true,
                        passTag: isBlendMaterial ? .translucent : .opaque,
                        jointMatrices: isSkinnedPrim ? skinPalette : nil,
                        blendshapeWeights: hasMorphs ? [Float](repeating: 0.0, count: 52) : nil,
                        avatarSortGroupID: 0
                    )

                    if isSkinnedPrim {
                        // Per glTF 2.0 §3.7.3.1, skinned meshes use scene-space joint transforms directly;
                        // attach at rootNode so ancestor transforms (e.g. scaled Armature parents) are never double-applied.
                        // `built.mesh.localBoundsMin/Max` already stores the CPU-LBS rest-pose scene-space AABB!
                        rootNode.children.append(primNode)
                        accumulateBounds(
                            minPt: built.mesh.localBoundsMin,
                            maxPt: built.mesh.localBoundsMax,
                            transform: matrix_identity_float4x4
                        )
                    } else {
                        stageNode.children.append(primNode)
                        accumulateBounds(
                            minPt: built.mesh.localBoundsMin,
                            maxPt: built.mesh.localBoundsMax,
                            transform: worldMat
                        )
                    }
                    totalTriangles += built.triangleCount

                    parts.append(LoadedAvatarPart(
                        node: primNode,
                        skinIndex: isSkinnedPrim ? skinIdx : nil,
                        isEyeOrMouthInterior: isEyeOrMouth,
                        hasMorphTargets: hasMorphs,
                        matchedMorphChannels: built.mesh.morphTargetSet?.matchedChannelCount ?? 0
                    ))
                }
            }

            if let children = gNode.children {
                for childIdx in children {
                    if let childStageNode = try convertNode(childIdx, parentWorld: worldMat, depth: depth + 1) {
                        stageNode.children.append(childStageNode)
                    }
                }
            }

            if stageNode.mesh == nil && stageNode.children.isEmpty {
                return nil
            }
            return stageNode
        }

        for rootIdx in rootIndices {
            if let child = try convertNode(rootIdx, parentWorld: matrix_identity_float4x4, depth: 0) {
                rootNode.children.append(child)
            }
        }

        // Fallback: if scene had no root nodes referencing meshes, scan any standalone mesh nodes
        if parts.isEmpty, let meshes = doc.meshes, !meshes.isEmpty {
            for (idx, gNode) in gltfNodes.enumerated() where gNode.mesh != nil {
                if let child = try convertNode(idx, parentWorld: matrix_identity_float4x4, depth: 0) {
                    rootNode.children.append(child)
                }
            }
        }

        guard totalTriangles > 0, !parts.isEmpty else {
            throw AssetImportError.emptyAsset
        }

        let finalMin = hasBounds ? globalMin : SIMD3<Float>(-0.5, 0, -0.5)
        let finalMax = hasBounds ? globalMax : SIMD3<Float>(0.5, 1, 0.5)

        return LoadedAvatarAsset(
            name: name.isEmpty ? "GLBAvatar" : name,
            rootNode: rootNode,
            parts: parts,
            skeletons: skeletons,
            totalTriangles: totalTriangles,
            matchedMorphChannels: matchedARKitChannels.count,
            localBoundsMin: finalMin,
            localBoundsMax: finalMax
        )
    }

    // MARK: - GLB Container Unpacking

    private static let dracoUnsupportedMessage =
        "This .glb avatar uses Draco mesh compression (KHR_draco_mesh_compression), which is not supported. Please re-export the avatar as an uncompressed .glb (disable Draco compression in Blender, Avaturn, or Ready Player Me)."

    private static func extractGLTFPayloads(from rawData: Data) throws -> (json: Data, bin: Data?) {
        // Rebase slice so index 0 is always valid even when callers pass a Data subslice
        let data = rawData.startIndex == 0 ? rawData : Data(rawData)
        guard !data.isEmpty else {
            throw AssetImportError.emptyAsset
        }

        // Check 12-byte GLB header magic: 0x46546C67 ("glTF" in little-endian)
        if data.count >= 12 {
            let magic = readLittleEndianUInt32(data, offset: 0)
            if magic == 0x4654_6C67 {
                let version = readLittleEndianUInt32(data, offset: 4)
                guard version == 2 else {
                    throw AssetImportError.loadFailed("Unsupported GLB version \(version); glTF 2.0 is required.")
                }
                let totalLength = Int(readLittleEndianUInt32(data, offset: 8))
                guard totalLength >= 12 && totalLength <= data.count else {
                    throw AssetImportError.loadFailed("Corrupted GLB header length (\(totalLength) bytes vs \(data.count) file bytes).")
                }

                var jsonChunk: Data?
                var binChunk: Data?
                var cursor = 12

                while cursor + 8 <= totalLength {
                    let chunkLength = Int(readLittleEndianUInt32(data, offset: cursor))
                    let chunkType = readLittleEndianUInt32(data, offset: cursor + 4)
                    cursor += 8

                    let (chunkEnd, overflow) = cursor.addingReportingOverflow(chunkLength)
                    guard chunkLength >= 0 && !overflow && chunkEnd <= totalLength else {
                        throw AssetImportError.loadFailed("Corrupted GLB chunk length at offset \(cursor - 8).")
                    }

                    let slice = Data(data[cursor..<chunkEnd])
                    if chunkType == 0x4E4F_534A { // "JSON"
                        if jsonChunk == nil { jsonChunk = slice }
                    } else if chunkType == 0x004E_4942 { // "BIN\0"
                        if binChunk == nil { binChunk = slice }
                    }
                    cursor = chunkEnd
                }

                guard let jsonChunk else {
                    throw AssetImportError.loadFailed("GLB file is missing its JSON chunk.")
                }
                return (jsonChunk, binChunk)
            }
        }

        // Plain .gltf JSON file
        return (data, nil)
    }

    private static func readLittleEndianUInt32(_ data: Data, offset: Int) -> UInt32 {
        let b0 = UInt32(data[offset])
        let b1 = UInt32(data[offset + 1]) << 8
        let b2 = UInt32(data[offset + 2]) << 16
        let b3 = UInt32(data[offset + 3]) << 24
        return b0 | b1 | b2 | b3
    }

    // MARK: - Buffer & Safe URI Resolution

    private static func resolveBuffers(
        doc: GLTFDocument,
        embeddedBin: Data?,
        baseURL: URL?,
        packageRootURL: URL?
    ) throws -> [Data] {
        guard let gltfBuffers = doc.buffers else {
            return embeddedBin.map { [$0] } ?? []
        }

        var result: [Data] = []
        result.reserveCapacity(gltfBuffers.count)

        for (index, buf) in gltfBuffers.enumerated() {
            if let uri = buf.uri, !uri.isEmpty {
                if let decoded = decodeDataURI(uri) {
                    result.append(decoded)
                } else if let resolved = resolveSafeRelativeURL(
                    uri: uri,
                    baseURL: baseURL,
                    packageRootURL: packageRootURL
                ),
                          let fileData = try? Data(contentsOf: resolved)
                {
                    result.append(fileData)
                } else {
                    throw AssetImportError.loadFailed("Unable to resolve external glTF buffer URI '\(uri)'.")
                }
            } else if index == 0, let embeddedBin {
                result.append(embeddedBin)
            } else {
                result.append(Data())
            }
        }
        return result
    }

    fileprivate static func decodeDataURI(_ uri: String) -> Data? {
        guard uri.hasPrefix("data:"),
              let commaIdx = uri.firstIndex(of: ",")
        else {
            return nil
        }
        let meta = uri[..<commaIdx]
        let payload = String(uri[uri.index(after: commaIdx)...])
        if meta.contains(";base64") {
            return Data(base64Encoded: payload, options: .ignoreUnknownCharacters)
        }
        return payload.removingPercentEncoding?.data(using: .utf8)
    }

    fileprivate static func resolveSafeRelativeURL(
        uri: String,
        baseURL: URL?,
        packageRootURL: URL? = nil
    ) -> URL? {
        guard let baseURL else { return nil }
        let decodedPath = (uri.removingPercentEncoding ?? uri).replacingOccurrences(of: "\\", with: "/")
        guard !decodedPath.isEmpty,
              !decodedPath.hasPrefix("/"),
              !decodedPath.contains("://")
        else {
            return nil
        }
        let canonicalBase = baseURL.standardizedFileURL.resolvingSymlinksInPath()
        let canonicalRoot = (packageRootURL ?? baseURL).standardizedFileURL.resolvingSymlinksInPath()

        let basePath = canonicalBase.path.hasSuffix("/") && canonicalBase.path.count > 1
            ? String(canonicalBase.path.dropLast())
            : canonicalBase.path
        let rootPath = canonicalRoot.path.hasSuffix("/") && canonicalRoot.path.count > 1
            ? String(canonicalRoot.path.dropLast())
            : canonicalRoot.path
        let rootPrefix = rootPath == "/" ? "/" : (rootPath + "/")

        // Only expand containment to `packageRootURL` when `baseURL` itself lives inside (or equals) `packageRootURL`.
        let effectiveRootPrefix: String
        if basePath == rootPath || basePath.hasPrefix(rootPrefix) {
            effectiveRootPrefix = rootPrefix
        } else {
            effectiveRootPrefix = basePath == "/" ? "/" : (basePath + "/")
        }

        let candidate = canonicalBase.appendingPathComponent(decodedPath).standardizedFileURL.resolvingSymlinksInPath()
        guard candidate.path.hasPrefix(effectiveRootPrefix) else {
            return nil
        }
        return candidate
    }

    // MARK: - Skin & Semantic Skeleton Construction

    private static func buildSkeleton(
        skin: GLTFSkin,
        gltfNodes: [GLTFNode],
        nodeParents: [Int],
        nodeWorlds: [simd_float4x4],
        reader: GLTFAccessorReader
    ) throws -> AvatarSkeleton {
        let jointNodeIndices = skin.joints
        let count = jointNodeIndices.count

        var nodeToJointIndex: [Int: Int] = [:]
        nodeToJointIndex.reserveCapacity(count)
        for (jIdx, nodeIdx) in jointNodeIndices.enumerated() {
            nodeToJointIndex[nodeIdx] = jIdx
        }

        var jointNames: [String] = []
        var parentIndices = [Int](repeating: -1, count: count)
        var globalBinds = [simd_float4x4](repeating: matrix_identity_float4x4, count: count)
        jointNames.reserveCapacity(count)

        for (jIdx, nodeIdx) in jointNodeIndices.enumerated() {
            let name = (nodeIdx >= 0 && nodeIdx < gltfNodes.count) ? (gltfNodes[nodeIdx].name ?? "Joint_\(jIdx)") : "Joint_\(jIdx)"
            jointNames.append(name)

            if nodeIdx >= 0 && nodeIdx < nodeWorlds.count {
                globalBinds[jIdx] = nodeWorlds[nodeIdx]
            }

            // Walk ancestors to find the nearest parent node that is also a joint in this skin
            var ancestor = (nodeIdx >= 0 && nodeIdx < nodeParents.count) ? nodeParents[nodeIdx] : -1
            var guardSteps = 0
            while ancestor >= 0 && ancestor < nodeParents.count && guardSteps < gltfNodes.count {
                if let parentJointIdx = nodeToJointIndex[ancestor], parentJointIdx != jIdx {
                    parentIndices[jIdx] = parentJointIdx
                    break
                }
                ancestor = nodeParents[ancestor]
                guardSteps += 1
            }
        }

        // Read inverse bind matrices (defaults to identity per glTF 2.0 spec when omitted)
        var inverseBinds = [simd_float4x4](repeating: matrix_identity_float4x4, count: count)
        if let ibmAccessor = skin.inverseBindMatrices {
            let decoded = try reader.readMat4Array(accessorIndex: ibmAccessor)
            for i in 0..<min(count, decoded.count) {
                inverseBinds[i] = decoded[i]
            }
        }

        // Derive local bind transforms relative to parent joint so FK reproduces exact glTF rest pose
        var localBinds = [simd_float4x4](repeating: matrix_identity_float4x4, count: count)
        for i in 0..<count {
            let p = parentIndices[i]
            if p >= 0 && p < count {
                let pWorld = globalBinds[p]
                let det = simd_determinant(pWorld)
                if det.isFinite && abs(det) > 1e-10 {
                    localBinds[i] = simd_inverse(pWorld) * globalBinds[i]
                } else {
                    localBinds[i] = globalBinds[i]
                }
            } else {
                localBinds[i] = globalBinds[i]
            }
        }

        let semantic = AvatarJointClassifier.classify(jointNames: jointNames)

        return AvatarSkeleton(
            jointNames: jointNames,
            parentIndices: parentIndices,
            inverseBindMatrices: inverseBinds,
            localBindTransforms: localBinds,
            globalBindTransforms: globalBinds,
            hipsIndex: semantic.hips,
            spineIndex: semantic.spine,
            chestIndex: semantic.chest,
            neckIndex: semantic.neck,
            headIndex: semantic.head,
            jawIndex: semantic.jaw,
            leftEyeIndex: semantic.leftEye,
            rightEyeIndex: semantic.rightEye
        )
    }

    // MARK: - Primitive Geometry, Morph Targets & Material Builder

    private struct BuiltPrimitive {
        let mesh: StageMesh
        let triangleCount: Int
    }

    private static func buildPrimitiveMesh(
        primitive: GLTFPrimitive,
        mesh: GLTFMesh,
        doc: GLTFDocument,
        reader: GLTFAccessorReader,
        textureLoader: GLTFTextureDecoder,
        restSkinPalette: [simd_float4x4]?,
        device: MTLDevice
    ) throws -> BuiltPrimitive? {
        // Check Draco on primitive
        if primitive.extensions?.hasDraco == true {
            if let posAccIdx = primitive.attributes["POSITION"],
               let accessors = doc.accessors,
               posAccIdx >= 0 && posAccIdx < accessors.count,
               accessors[posAccIdx].bufferView == nil && accessors[posAccIdx].sparse == nil
            {
                throw AssetImportError.loadFailed(Self.dracoUnsupportedMessage)
            }
            if primitive.attributes["POSITION"] == nil {
                throw AssetImportError.loadFailed(Self.dracoUnsupportedMessage)
            }
        }

        guard let posAccessorIdx = primitive.attributes["POSITION"] else {
            return nil
        }

        let mode = primitive.mode ?? 4 // 4 = TRIANGLES
        guard mode == 4 || mode == 5 || mode == 6 else {
            return nil
        }

        let positions = try reader.readVec3Array(accessorIndex: posAccessorIdx)
        let vertexCount = positions.count
        guard vertexCount > 0 else { return nil }

        // Decode & triangulate indices
        let rawIndices: [UInt32]
        if let idxAccessor = primitive.indices {
            rawIndices = try reader.readIndexArray(accessorIndex: idxAccessor)
        } else {
            rawIndices = (0..<vertexCount).map { UInt32($0) }
        }

        let triIndices = triangulate(rawIndices: rawIndices, mode: mode, vertexCount: vertexCount)
        guard triIndices.count >= 3 else { return nil }

        // Normals (read or compute smooth crease-preserving normals)
        var normals: [SIMD3<Float>]
        if let normAccessor = primitive.attributes["NORMAL"] {
            let decoded = try reader.readVec3Array(accessorIndex: normAccessor)
            normals = (0..<vertexCount).map { i in
                if i < decoded.count {
                    let n = decoded[i]
                    let len = simd_length(n)
                    if len > 1e-6 && len.isFinite {
                        return n / len
                    }
                }
                return SIMD3<Float>(0, 1, 0)
            }
        } else {
            normals = StageNormalizer.computeSmoothNormals(
                positions: positions,
                indices: triIndices,
                creaseCosineThreshold: 0.64
            )
        }

        // UVs (glTF 2.0 UV origin is top-left, identical to Metal — no V flip!)
        var uvs = [SIMD2<Float>](repeating: .zero, count: vertexCount)
        if let uvAccessor = primitive.attributes["TEXCOORD_0"] {
            let decoded = try reader.readVec2Array(accessorIndex: uvAccessor)
            for i in 0..<min(vertexCount, decoded.count) {
                let uv = decoded[i]
                if uv.x.isFinite && uv.y.isFinite {
                    uvs[i] = uv
                }
            }
        }

        // Vertex Colors
        var colors = [SIMD4<Float>](repeating: SIMD4<Float>(1, 1, 1, 1), count: vertexCount)
        var hasVertexColor = false
        if let colorAccessor = primitive.attributes["COLOR_0"] {
            let decoded = try reader.readVec4Array(accessorIndex: colorAccessor)
            for i in 0..<min(vertexCount, decoded.count) {
                let c = decoded[i]
                if c.x.isFinite && c.y.isFinite && c.z.isFinite && c.w.isFinite {
                    colors[i] = c
                    hasVertexColor = true
                }
            }
        }

        // Tangents (read glTF 2.0 §3.7.2.1 VEC4 TANGENT or generate matching MikkT-style UV tangents directly from
        // glTF TEXCOORD_0). Both paths enforce Gram-Schmidt orthogonality against `N` and share the identical
        // glTF 2.0 convention: `B = cross(N, T) * tangent.w` aligned directly with `+dP/dv`.
        var tangents: [SIMD4<Float>]
        if let tangAccessor = primitive.attributes["TANGENT"] {
            let decoded = try reader.readVec4Array(accessorIndex: tangAccessor)
            tangents = (0..<vertexCount).map { i in
                if i < decoded.count {
                    let t = decoded[i]
                    let n = normals[i]
                    let rawXYZ = SIMD3<Float>(t.x, t.y, t.z)
                    let ortho = rawXYZ - n * simd_dot(n, rawXYZ)
                    let len = simd_length(ortho)
                    if len > 1e-6 && len.isFinite {
                        let unit = ortho / len
                        return SIMD4<Float>(unit.x, unit.y, unit.z, t.w < 0 ? -1.0 : 1.0)
                    }
                }
                return Self.fallbackTangent(for: normals[i])
            }
        } else {
            tangents = Self.computeTangents(
                positions: positions,
                normals: normals,
                uvs: uvs,
                indices: triIndices
            )
        }

        // Assemble canonical 80-byte StageVertex array & local AABB
        var vertices: [StageVertex] = []
        vertices.reserveCapacity(vertexCount)
        var minPt = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var maxPt = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)

        for i in 0..<vertexCount {
            let rawP = positions[i]
            let p = (rawP.x.isFinite && rawP.y.isFinite && rawP.z.isFinite) ? rawP : .zero
            minPt = simd_min(minPt, p)
            maxPt = simd_max(maxPt, p)
            vertices.append(StageVertex(
                position: p,
                normal: normals[i],
                tangent: tangents[i],
                uv0: uvs[i],
                color: colors[i]
            ))
        }

        let vBytes = vertices.count * MemoryLayout<StageVertex>.stride
        guard let vertexBuffer = vertices.withUnsafeBytes({ raw in
            device.makeBuffer(bytes: raw.baseAddress!, length: vBytes, options: .storageModeShared)
        }) else {
            return nil
        }

        let iBytes = triIndices.count * MemoryLayout<UInt32>.stride
        guard let indexBuffer = triIndices.withUnsafeBytes({ raw in
            device.makeBuffer(bytes: raw.baseAddress!, length: iBytes, options: .storageModeShared)
        }) else {
            return nil
        }

        // Optional Skinning Stream (`JOINTS_0` + `WEIGHTS_0`)
        var skinBuffer: MTLBuffer? = nil
        if let jointsAcc = primitive.attributes["JOINTS_0"],
           let weightsAcc = primitive.attributes["WEIGHTS_0"]
        {
            let jIndices = try reader.readJointIndices4Array(accessorIndex: jointsAcc)
            let jWeights = try reader.readVec4Array(accessorIndex: weightsAcc)
            let paletteCount = restSkinPalette?.count ?? Int(UInt16.max)
            var skinVerts: [SkinVertex] = []
            skinVerts.reserveCapacity(vertexCount)

            var skinnedMin = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
            var skinnedMax = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
            var hasSkinnedBounds = false

            for i in 0..<vertexCount {
                var ji = i < jIndices.count ? jIndices[i] : .zero
                var w = i < jWeights.count ? jWeights[i] : SIMD4<Float>(1, 0, 0, 0)
                w = SIMD4<Float>(
                    w.x.isFinite ? max(w.x, 0) : 0,
                    w.y.isFinite ? max(w.y, 0) : 0,
                    w.z.isFinite ? max(w.z, 0) : 0,
                    w.w.isFinite ? max(w.w, 0) : 0
                )

                // Zero out-of-range joint influences so neither compute nor vertex skinning can read OOB or bind to last joint
                if paletteCount > 0 {
                    if Int(ji.x) >= paletteCount { ji.x = 0; w.x = 0 }
                    if Int(ji.y) >= paletteCount { ji.y = 0; w.y = 0 }
                    if Int(ji.z) >= paletteCount { ji.z = 0; w.z = 0 }
                    if Int(ji.w) >= paletteCount { ji.w = 0; w.w = 0 }
                }

                let sum = w.x + w.y + w.z + w.w
                if sum > 1e-6 {
                    w /= sum
                } else {
                    ji = .zero
                    w = SIMD4<Float>(1, 0, 0, 0)
                }
                skinVerts.append(SkinVertex(jointIndices: ji, jointWeights: w))

                // CPU-LBS rest-pose bounds so skinned primitives attached to rootNode carry exact scene-space bounds
                if let palette = restSkinPalette, !palette.isEmpty {
                    let p4 = vertices[i].position
                    let m0 = palette[min(Int(ji.x), palette.count - 1)]
                    let m1 = palette[min(Int(ji.y), palette.count - 1)]
                    let m2 = palette[min(Int(ji.z), palette.count - 1)]
                    let m3 = palette[min(Int(ji.w), palette.count - 1)]
                    let sp4 = (m0 * p4) * w.x + (m1 * p4) * w.y + (m2 * p4) * w.z + (m3 * p4) * w.w
                    let sp = SIMD3<Float>(sp4.x, sp4.y, sp4.z)
                    if sp.x.isFinite && sp.y.isFinite && sp.z.isFinite {
                        skinnedMin = simd_min(skinnedMin, sp)
                        skinnedMax = simd_max(skinnedMax, sp)
                        hasSkinnedBounds = true
                    }
                }
            }

            if hasSkinnedBounds {
                minPt = skinnedMin
                maxPt = skinnedMax
            }

            let sBytes = skinVerts.count * MemoryLayout<SkinVertex>.stride
            skinBuffer = skinVerts.withUnsafeBytes { raw in
                device.makeBuffer(bytes: raw.baseAddress!, length: sBytes, options: .storageModeShared)
            }
        }

        // Optional Named Morph Targets -> Sparse FP16 CSR `MorphTargetSet`
        // Merges complementary opposite-side split targets mapped to a shared bilateral ARKit channel
        // (e.g. `browInnerUp_L` + `browInnerUp_R` -> `browInnerUp`, `cheekPuff_L` + `cheekPuff_R` -> `cheekPuff`)
        // while deduplicating true alias duplicates (`mouthSmileLeft` vs `mouthSmile_L`, or duplicate same-side/bilateral shapes).
        var morphTargetSet: MorphTargetSet? = nil
        if let primTargets = primitive.targets, !primTargets.isEmpty {
            let targetNames = primitive.extras?.targetNames ?? mesh.extras?.targetNames ?? []
            var arkitChannelMap: [Int] = []
            arkitChannelMap.reserveCapacity(primTargets.count)

            struct MergedChannelState {
                var hasBilateral: Bool = false
                var hasLeft: Bool = false
                var hasRight: Bool = false
                var positionDeltas: [SIMD3<Float>]
                var normalDeltas: [SIMD3<Float>]?
            }

            var channelOrder: [Int] = []
            var mergedByChannel: [Int: MergedChannelState] = [:]

            for (tIdx, targetDict) in primTargets.enumerated() {
                let name = tIdx < targetNames.count ? targetNames[tIdx] : ""
                guard let matched = ARKitBlendShapeIndex.match(morphTargetName: name),
                      let posDeltaAcc = targetDict["POSITION"]
                else {
                    arkitChannelMap.append(-1)
                    continue
                }

                let channel = matched.rawValue
                let isBilateralChannel = Self.isBilateralARKitChannel(matched)
                let targetSide: MorphTargetSide = isBilateralChannel
                    ? Self.detectMorphTargetSide(morphTargetName: name)
                    : .bilateral

                if let existing = mergedByChannel[channel] {
                    // Decide whether this target is a complementary opposite-side split or a duplicate alias.
                    let isComplementarySplit: Bool
                    if isBilateralChannel {
                        switch targetSide {
                        case .left:
                            isComplementarySplit = !existing.hasBilateral && !existing.hasLeft
                        case .right:
                            isComplementarySplit = !existing.hasBilateral && !existing.hasRight
                        case .bilateral:
                            isComplementarySplit = false
                        }
                    } else {
                        isComplementarySplit = false
                    }

                    guard isComplementarySplit else {
                        arkitChannelMap.append(-1)
                        continue
                    }

                    let posDeltas = try reader.readVec3Array(accessorIndex: posDeltaAcc)
                    var normDeltas: [SIMD3<Float>]? = nil
                    if let normDeltaAcc = targetDict["NORMAL"] {
                        normDeltas = try reader.readVec3Array(accessorIndex: normDeltaAcc)
                    }

                    var updated = existing
                    if targetSide == .left { updated.hasLeft = true }
                    if targetSide == .right { updated.hasRight = true }
                    let posCount = min(updated.positionDeltas.count, posDeltas.count)
                    if posDeltas.count > updated.positionDeltas.count {
                        updated.positionDeltas.append(contentsOf: repeatElement(.zero, count: posDeltas.count - updated.positionDeltas.count))
                    }
                    for v in 0..<posCount {
                        let d = posDeltas[v]
                        if d.x.isFinite && d.y.isFinite && d.z.isFinite {
                            updated.positionDeltas[v] += d
                        }
                    }
                    if posDeltas.count > posCount {
                        for v in posCount..<posDeltas.count {
                            let d = posDeltas[v]
                            updated.positionDeltas[v] = (d.x.isFinite && d.y.isFinite && d.z.isFinite) ? d : .zero
                        }
                    }

                    if let nd = normDeltas {
                        if updated.normalDeltas == nil {
                            updated.normalDeltas = [SIMD3<Float>](repeating: .zero, count: max(vertexCount, nd.count))
                        } else if nd.count > updated.normalDeltas!.count {
                            updated.normalDeltas!.append(contentsOf: repeatElement(.zero, count: nd.count - updated.normalDeltas!.count))
                        }
                        for v in 0..<nd.count {
                            let d = nd[v]
                            if d.x.isFinite && d.y.isFinite && d.z.isFinite {
                                updated.normalDeltas![v] += d
                            }
                        }
                    }

                    mergedByChannel[channel] = updated
                    arkitChannelMap.append(channel)
                } else {
                    let posDeltas = try reader.readVec3Array(accessorIndex: posDeltaAcc)
                    var normDeltas: [SIMD3<Float>]? = nil
                    if let normDeltaAcc = targetDict["NORMAL"] {
                        normDeltas = try reader.readVec3Array(accessorIndex: normDeltaAcc)
                    }

                    var state = MergedChannelState(
                        hasBilateral: targetSide == .bilateral,
                        hasLeft: targetSide == .left,
                        hasRight: targetSide == .right,
                        positionDeltas: posDeltas,
                        normalDeltas: normDeltas
                    )
                    if !isBilateralChannel {
                        state.hasBilateral = true
                    }
                    mergedByChannel[channel] = state
                    channelOrder.append(channel)
                    arkitChannelMap.append(channel)
                }
            }

            let inputs: [MorphTargetSet.TargetInput] = channelOrder.compactMap { channel in
                guard let state = mergedByChannel[channel] else { return nil }
                return MorphTargetSet.TargetInput(
                    arkitChannel: channel,
                    positionDeltas: state.positionDeltas,
                    normalDeltas: state.normalDeltas
                )
            }

            morphTargetSet = MorphTargetSet.build(
                device: device,
                vertexCount: vertexCount,
                targets: inputs,
                arkitChannelMap: arkitChannelMap
            )
        }

        // Material & Embedded Textures
        var stageMaterial = StageMaterial()
        if let matIdx = primitive.material,
           let materials = doc.materials,
           matIdx >= 0 && matIdx < materials.count
        {
            stageMaterial = buildMaterial(materials[matIdx], textureLoader: textureLoader)
        }
        if hasVertexColor {
            stageMaterial.usesVertexColor = true
        }

        let submesh = StageSubmesh(
            indexBuffer: indexBuffer,
            indexCount: triIndices.count,
            indexType: .uint32,
            primitiveType: .triangle,
            material: stageMaterial
        )

        let stageMesh = StageMesh(
            vertexBuffer: vertexBuffer,
            vertexCount: vertexCount,
            skinBuffer: skinBuffer,
            morphTargetSet: morphTargetSet,
            deformedVertexBuffer: nil,
            submeshes: [submesh],
            localBoundsMin: minPt,
            localBoundsMax: maxPt
        )

        return BuiltPrimitive(mesh: stageMesh, triangleCount: triIndices.count / 3)
    }

    private static func buildMaterial(
        _ mat: GLTFMaterial,
        textureLoader: GLTFTextureDecoder
    ) -> StageMaterial {
        var out = StageMaterial()
        out.doubleSided = mat.doubleSided ?? false

        if let pbr = mat.pbrMetallicRoughness {
            if let f = pbr.baseColorFactor, f.count >= 4 {
                out.baseColor = SIMD4<Float>(f[0], f[1], f[2], f[3])
            } else {
                out.baseColor = SIMD4<Float>(1, 1, 1, 1)
            }
            out.metallic = min(max(pbr.metallicFactor ?? 1.0, 0.0), 1.0)
            out.roughness = min(max(pbr.roughnessFactor ?? 1.0, 0.05), 0.98)

            if let texInfo = pbr.baseColorTexture {
                out.albedoTexture = textureLoader.loadTexture(textureIndex: texInfo.index, sRGB: true)
            }
            if let mrTexInfo = pbr.metallicRoughnessTexture,
               let mrTex = textureLoader.loadTexture(textureIndex: mrTexInfo.index, sRGB: false)
            {
                // StageShaders.metal samples roughness from .g and metallic from .b (exact glTF ORM packing)
                out.roughnessTexture = mrTex
                out.metallicTexture = mrTex
            }
        }

        if let normInfo = mat.normalTexture {
            out.normalTexture = textureLoader.loadTexture(textureIndex: normInfo.index, sRGB: false)
        }

        if let emFactor = mat.emissiveFactor, emFactor.count >= 3 {
            out.emissive = SIMD3<Float>(emFactor[0], emFactor[1], emFactor[2])
        }
        if let emInfo = mat.emissiveTexture {
            // Per glTF 2.0 spec, emissiveFactor defaults to [0, 0, 0]; preserve authored factor instead of forcing white
            out.emissiveTexture = textureLoader.loadTexture(textureIndex: emInfo.index, sRGB: true)
        }

        let rawAlphaMode = mat.alphaMode?.uppercased() ?? "OPAQUE"
        switch rawAlphaMode {
        case "MASK":
            out.alphaMode = .mask
            let cutoff = mat.alphaCutoff ?? 0.5
            out.alphaCutoff = cutoff.isFinite ? min(max(cutoff, 0.0), 1.0) : 0.5
        case "BLEND":
            out.alphaMode = .blend
            out.alphaCutoff = 0.5
        default:
            // Per glTF 2.0 §3.9.4, OPAQUE (default when omitted) ignores alpha and renders fully opaque.
            out.alphaMode = .opaque
            out.alphaCutoff = 0.5
            out.opacity = 1.0
            out.baseColor.w = 1.0
        }

        return out
    }

    private enum MorphTargetSide: Equatable {
        case bilateral
        case left
        case right
    }

    private static func isBilateralARKitChannel(_ shape: ARKitBlendShapeIndex) -> Bool {
        let name = shape.arkitName
        return !name.hasSuffix("Left") && !name.hasSuffix("Right")
    }

    private static func detectMorphTargetSide(morphTargetName: String) -> MorphTargetSide {
        var current = morphTargetName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !current.isEmpty else { return .bilateral }

        // Strip Maya/FBX/mesh namespaces while preserving Blender `.L`/`.R` side suffixes.
        if let sepIdx = current.lastIndex(where: { $0 == ":" || $0 == "/" }) {
            let next = current.index(after: sepIdx)
            if next < current.endIndex {
                current = String(current[next...])
            }
        }
        if let dotIdx = current.lastIndex(of: ".") {
            let suffix = String(current[current.index(after: dotIdx)...]).lowercased()
            let isSideSuffix = (suffix == "l" || suffix == "r" || suffix == "left" || suffix == "right")
            if !isSideSuffix && !suffix.isEmpty {
                current = String(current[current.index(after: dotIdx)...])
            } else if isSideSuffix, let prevDotIdx = current[..<dotIdx].lastIndex(of: ".") {
                let next = current.index(after: prevDotIdx)
                if next < current.endIndex {
                    current = String(current[next...])
                }
            }
        }

        let lowerWorking = current.lowercased()
        let removablePrefixes = ["blendshape_", "shapekey_", "arkit_", "morph_", "ctrl_", "bs_"]
        for prefix in removablePrefixes where lowerWorking.hasPrefix(prefix) {
            current = String(current.dropFirst(prefix.count))
            break
        }

        let tokens = current
            .split(whereSeparator: { $0 == "_" || $0 == "-" || $0 == "." || $0.isWhitespace })
            .map { String($0).lowercased() }
            .filter { !$0.isEmpty }

        let hasLeftToken = (tokens.last == "l" || tokens.last == "left" || tokens.first == "l" || tokens.first == "left")
        let hasRightToken = (tokens.last == "r" || tokens.last == "right" || tokens.first == "r" || tokens.first == "right")
        if hasLeftToken && !hasRightToken { return .left }
        if hasRightToken && !hasLeftToken { return .right }

        let collapsed = tokens.joined().filter { $0.isLetter || $0.isNumber }
        let hasLeftWord = collapsed.hasSuffix("left") || collapsed.hasPrefix("left")
        let hasRightWord = collapsed.hasSuffix("right") || collapsed.hasPrefix("right")
        if hasLeftWord && !hasRightWord { return .left }
        if hasRightWord && !hasLeftWord { return .right }

        return .bilateral
    }

    private static func triangulate(rawIndices: [UInt32], mode: Int, vertexCount: Int) -> [UInt32] {
        guard vertexCount > 0 else { return [] }
        let limit = UInt32(vertexCount)
        var out: [UInt32] = []

        switch mode {
        case 4: // TRIANGLES
            let triCount = (rawIndices.count / 3) * 3
            out.reserveCapacity(triCount)
            for i in stride(from: 0, to: triCount, by: 3) {
                let a = rawIndices[i]
                let b = rawIndices[i + 1]
                let c = rawIndices[i + 2]
                if a < limit && b < limit && c < limit && a != b && b != c && a != c {
                    out.append(contentsOf: [a, b, c])
                }
            }
        case 5: // TRIANGLE_STRIP
            guard rawIndices.count >= 3 else { return [] }
            out.reserveCapacity((rawIndices.count - 2) * 3)
            for i in 0..<(rawIndices.count - 2) {
                let a = rawIndices[i]
                let b = rawIndices[i + 1]
                let c = rawIndices[i + 2]
                guard a < limit && b < limit && c < limit && a != b && b != c && a != c else { continue }
                if i % 2 == 0 {
                    out.append(contentsOf: [a, b, c])
                } else {
                    out.append(contentsOf: [a, c, b])
                }
            }
        case 6: // TRIANGLE_FAN
            guard rawIndices.count >= 3 else { return [] }
            let root = rawIndices[0]
            guard root < limit else { return [] }
            out.reserveCapacity((rawIndices.count - 2) * 3)
            for i in 1..<(rawIndices.count - 1) {
                let b = rawIndices[i]
                let c = rawIndices[i + 1]
                if b < limit && c < limit && root != b && b != c && root != c {
                    out.append(contentsOf: [root, b, c])
                }
            }
        default:
            break
        }
        return out
    }

    private static func computeTangents(
        positions: [SIMD3<Float>],
        normals: [SIMD3<Float>],
        uvs: [SIMD2<Float>],
        indices: [UInt32]
    ) -> [SIMD4<Float>] {
        let count = positions.count
        var tan1 = [SIMD3<Float>](repeating: .zero, count: count)
        var tan2 = [SIMD3<Float>](repeating: .zero, count: count)

        for i in stride(from: 0, to: indices.count - 2, by: 3) {
            let i0 = Int(indices[i])
            let i1 = Int(indices[i + 1])
            let i2 = Int(indices[i + 2])
            guard i0 < count && i1 < count && i2 < count else { continue }

            let p0 = positions[i0]
            let p1 = positions[i1]
            let p2 = positions[i2]
            let w0 = uvs[i0]
            let w1 = uvs[i1]
            let w2 = uvs[i2]

            let e1 = p1 - p0
            let e2 = p2 - p0
            // Use glTF 2.0 TEXCOORD_0 deltas directly per §3.7.2.1 so computed tangents match explicit glTF `TANGENT`
            // attributes byte-for-byte (`T` along `+dP/du`, `B = cross(N, T) * tangent.w` along `+dP/dv`).
            let du1 = w1.x - w0.x
            let dv1 = w1.y - w0.y
            let du2 = w2.x - w0.x
            let dv2 = w2.y - w0.y

            let det = du1 * dv2 - du2 * dv1
            guard abs(det) > 1e-8 && det.isFinite else { continue }
            let invDet = 1.0 / det

            let sdir = (e1 * dv2 - e2 * dv1) * invDet
            let tdir = (e2 * du1 - e1 * du2) * invDet
            if sdir.x.isFinite && sdir.y.isFinite && sdir.z.isFinite {
                tan1[i0] += sdir
                tan1[i1] += sdir
                tan1[i2] += sdir
            }
            if tdir.x.isFinite && tdir.y.isFinite && tdir.z.isFinite {
                tan2[i0] += tdir
                tan2[i1] += tdir
                tan2[i2] += tdir
            }
        }

        var result = [SIMD4<Float>](repeating: SIMD4<Float>(1, 0, 0, 1), count: count)
        for i in 0..<count {
            let n = normals[i]
            let t = tan1[i]
            let ortho = t - n * simd_dot(n, t)
            let len = simd_length(ortho)
            if len > 1e-6 && len.isFinite {
                let unitT = ortho / len
                // Standard glTF 2.0 MikkTSpace handedness: `B = cross(N, T) * w` aligns with `+dP/dv` (`tan2`).
                let handedness: Float = simd_dot(simd_cross(n, unitT), tan2[i]) < 0.0 ? -1.0 : 1.0
                result[i] = SIMD4<Float>(unitT.x, unitT.y, unitT.z, handedness)
            } else {
                result[i] = fallbackTangent(for: n)
            }
        }
        return result
    }

    private static func fallbackTangent(for normal: SIMD3<Float>) -> SIMD4<Float> {
        let up = abs(normal.y) < 0.99 ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
        let crossV = simd_cross(up, normal)
        let len = simd_length(crossV)
        let unit = (len > 1e-6 && len.isFinite) ? (crossV / len) : SIMD3<Float>(1, 0, 0)
        return SIMD4<Float>(unit.x, unit.y, unit.z, 1.0)
    }

    private static func classifyEyeOrMouthInterior(nodeName: String, meshName: String, materialName: String) -> Bool {
        let combined = "\(nodeName) \(meshName) \(materialName)".lowercased()
        let keywords = [
            "eye", "iris", "pupil", "cornea", "sclera", "eyeball",
            "teeth", "tooth", "tongue", "mouth", "gum", "oral", "lash"
        ]
        // Avoid misclassifying "eyebrow" / "eyelid" skin strips as eyeballs
        if combined.contains("eyebrow") || combined.contains("brow") || combined.contains("eyelid") {
            return false
        }
        return keywords.contains { combined.contains($0) }
    }
}

// MARK: - Semantic Avatar Joint Classifier (Avaturn, MetaPerson, Mixamo, Ready Player Me, VRM, ICT-FaceKit)

private enum AvatarJointClassifier {
    struct Result {
        var hips: Int?
        var spine: Int?
        var chest: Int?
        var neck: Int?
        var head: Int?
        var jaw: Int?
        var leftEye: Int?
        var rightEye: Int?
    }

    static func classify(jointNames: [String]) -> Result {
        var result = Result()

        func normalize(_ raw: String) -> String {
            var s = raw.lowercased()
            // Strip common rig namespace prefixes
            if let colon = s.lastIndex(of: ":") {
                s = String(s[s.index(after: colon)...])
            }
            if let pipe = s.lastIndex(of: "|") {
                s = String(s[s.index(after: pipe)...])
            }
            let prefixes = ["mixamorig_", "mixamorig", "cc_base_", "bip01_", "bip001_", "valvebiped_", "def-", "def_", "j_bip_c_", "j_adj_l_", "j_adj_r_", "j_adj_c_"]
            for p in prefixes where s.hasPrefix(p) {
                s = String(s.dropFirst(p.count))
            }
            return s.trimmingCharacters(in: .whitespacesAndNewlines)
        }

        func tokens(_ norm: String) -> [String] {
            norm.components(separatedBy: CharacterSet.alphanumerics.inverted).filter { !$0.isEmpty }
        }

        func isEndBone(_ norm: String, toks: [String]) -> Bool {
            norm.hasSuffix("_end") || norm.hasSuffix("end") && norm.contains("top") || toks.contains("end") || toks.contains("nub")
        }

        for (idx, rawName) in jointNames.enumerated() {
            let norm = normalize(rawName)
            let toks = tokens(norm)
            guard !isEndBone(norm, toks: toks) else { continue }

            // Left / Right Eye
            let hasEye = norm.contains("eye") && !norm.contains("eyebrow") && !norm.contains("eyelid") && !norm.contains("eyelash")
            if hasEye {
                let isLeft = norm.contains("left") || norm.hasSuffix("_l") || norm.hasSuffix(".l") || norm.hasPrefix("l_") || toks.contains("l") || toks.contains("left")
                let isRight = norm.contains("right") || norm.hasSuffix("_r") || norm.hasSuffix(".r") || norm.hasPrefix("r_") || toks.contains("r") || toks.contains("right")
                if isLeft && !isRight && result.leftEye == nil {
                    result.leftEye = idx
                    continue
                }
                if isRight && !isLeft && result.rightEye == nil {
                    result.rightEye = idx
                    continue
                }
            }

            // Jaw
            if result.jaw == nil && (toks.contains("jaw") || norm == "jawroot" || norm.contains("jaw")) {
                result.jaw = idx
                continue
            }

            // Head (avoid "headtop", "forehead", "headgear")
            if result.head == nil && (norm == "head" || toks == ["head"] || norm == "head_01" || norm == "head1" || norm == "c_head" || (toks.contains("head") && !norm.contains("top") && !norm.contains("fore") && !norm.contains("gear") && !norm.contains("band"))) {
                result.head = idx
                continue
            }

            // Neck
            if result.neck == nil && (norm == "neck" || toks.contains("neck")) {
                result.neck = idx
                continue
            }

            // Chest / Upper Spine (spine2 / spine3 / chest / upperchest / torso)
            if norm.contains("chest") || norm.contains("torso") || norm == "spine2" || norm == "spine_02" || norm == "spine02" || norm == "spine3" || norm == "spine_03" {
                result.chest = idx
                continue
            }

            // Spine (spine / spine1 / spine_01 / waist)
            if result.spine == nil && (norm == "spine" || norm == "spine1" || norm == "spine_01" || norm == "spine01" || toks.contains("spine") || toks.contains("waist")) {
                result.spine = idx
                continue
            }

            // Hips / Pelvis
            if result.hips == nil && (toks.contains("hips") || toks.contains("hip") || toks.contains("pelvis")) {
                result.hips = idx
                continue
            }
        }

        if result.chest == nil {
            result.chest = result.spine ?? result.hips
        }
        return result
    }
}

// MARK: - glTF 2.0 JSON Schema Models

private struct GLTFDocument: Decodable {
    let extensionsRequired: [String]?
    let extensionsUsed: [String]?
    let scene: Int?
    let scenes: [GLTFScene]?
    let nodes: [GLTFNode]?
    let meshes: [GLTFMesh]?
    let skins: [GLTFSkin]?
    let materials: [GLTFMaterial]?
    let textures: [GLTFTexture]?
    let images: [GLTFImage]?
    let buffers: [GLTFBuffer]?
    let bufferViews: [GLTFBufferView]?
    let accessors: [GLTFAccessor]?
}

private struct GLTFScene: Decodable {
    let name: String?
    let nodes: [Int]?
}

private struct GLTFNode: Decodable {
    let name: String?
    let children: [Int]?
    let mesh: Int?
    let skin: Int?
    let matrix: [Float]?
    let translation: [Float]?
    let rotation: [Float]?
    let scale: [Float]?

    func localMatrix() -> simd_float4x4 {
        if let m = matrix, m.count == 16, m.allSatisfy(\.isFinite) {
            return simd_float4x4(columns: (
                SIMD4<Float>(m[0], m[1], m[2], m[3]),
                SIMD4<Float>(m[4], m[5], m[6], m[7]),
                SIMD4<Float>(m[8], m[9], m[10], m[11]),
                SIMD4<Float>(m[12], m[13], m[14], m[15])
            ))
        }

        var tMat = matrix_identity_float4x4
        if let t = translation, t.count >= 3, t[0].isFinite, t[1].isFinite, t[2].isFinite {
            tMat.columns.3 = SIMD4<Float>(t[0], t[1], t[2], 1.0)
        }

        var rMat = matrix_identity_float4x4
        if let r = rotation, r.count >= 4, r[0].isFinite, r[1].isFinite, r[2].isFinite, r[3].isFinite {
            let q = simd_quatf(ix: r[0], iy: r[1], iz: r[2], r: r[3])
            let len = simd_length(q.vector)
            if len > 1e-6 {
                rMat = simd_float4x4(simd_normalize(q))
            }
        }

        var sMat = matrix_identity_float4x4
        if let s = scale, s.count >= 3, s[0].isFinite, s[1].isFinite, s[2].isFinite {
            sMat = simd_float4x4(diagonal: SIMD4<Float>(s[0], s[1], s[2], 1.0))
        }

        return tMat * rMat * sMat
    }
}

private struct GLTFExtras: Decodable {
    let targetNames: [String]?
}

private struct GLTFMesh: Decodable {
    let name: String?
    let primitives: [GLTFPrimitive]
    let extras: GLTFExtras?
}

private struct GLTFPrimitiveExtensions: Decodable {
    let hasDraco: Bool

    private enum CodingKeys: String, CodingKey {
        case draco = "KHR_draco_mesh_compression"
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.hasDraco = container.contains(.draco)
    }
}

private struct GLTFPrimitive: Decodable {
    let attributes: [String: Int]
    let indices: Int?
    let material: Int?
    let mode: Int?
    let targets: [[String: Int]]?
    let extras: GLTFExtras?
    let extensions: GLTFPrimitiveExtensions?
}

private struct GLTFSkin: Decodable {
    let name: String?
    let inverseBindMatrices: Int?
    let skeleton: Int?
    let joints: [Int]
}

private struct GLTFMaterial: Decodable {
    let name: String?
    let pbrMetallicRoughness: GLTFPBRMetallicRoughness?
    let normalTexture: GLTFTextureInfo?
    let emissiveTexture: GLTFTextureInfo?
    let emissiveFactor: [Float]?
    let alphaMode: String?
    let alphaCutoff: Float?
    let doubleSided: Bool?
}

private struct GLTFPBRMetallicRoughness: Decodable {
    let baseColorFactor: [Float]?
    let baseColorTexture: GLTFTextureInfo?
    let metallicFactor: Float?
    let roughnessFactor: Float?
    let metallicRoughnessTexture: GLTFTextureInfo?
}

private struct GLTFTextureInfo: Decodable {
    let index: Int
}

private struct GLTFTexture: Decodable {
    let source: Int?
}

private struct GLTFImage: Decodable {
    let uri: String?
    let mimeType: String?
    let bufferView: Int?
}

private struct GLTFBuffer: Decodable {
    let uri: String?
    let byteLength: Int
}

private struct GLTFBufferView: Decodable {
    let buffer: Int
    let byteOffset: Int?
    let byteLength: Int
    let byteStride: Int?
}

private struct GLTFAccessorSparseIndices: Decodable {
    let bufferView: Int
    let byteOffset: Int?
    let componentType: Int
}

private struct GLTFAccessorSparseValues: Decodable {
    let bufferView: Int
    let byteOffset: Int?
}

private struct GLTFAccessorSparse: Decodable {
    let count: Int
    let indices: GLTFAccessorSparseIndices
    let values: GLTFAccessorSparseValues
}

private struct GLTFAccessor: Decodable {
    let bufferView: Int?
    let byteOffset: Int?
    let componentType: Int
    let normalized: Bool?
    let count: Int
    let type: String
    let sparse: GLTFAccessorSparse?
}

// MARK: - Bounds-Checked glTF Accessor Reader (Interleaved + Normalized + Sparse Support)

private struct GLTFAccessorReader {
    let doc: GLTFDocument
    let buffers: [Data]

    private static func componentByteSize(_ componentType: Int) -> Int? {
        switch componentType {
        case 5120, 5121: return 1 // BYTE / UNSIGNED_BYTE
        case 5122, 5123: return 2 // SHORT / UNSIGNED_SHORT
        case 5125, 5126: return 4 // UNSIGNED_INT / FLOAT
        default: return nil
        }
    }

    private static func elementComponentCount(_ type: String) -> Int? {
        switch type {
        case "SCALAR": return 1
        case "VEC2": return 2
        case "VEC3": return 3
        case "VEC4": return 4
        case "MAT4": return 16
        default: return nil
        }
    }

    private func accessor(at index: Int) throws -> GLTFAccessor {
        guard let accessors = doc.accessors, index >= 0 && index < accessors.count else {
            throw AssetImportError.loadFailed("glTF accessor index \(index) is out of bounds.")
        }
        return accessors[index]
    }

    private static let maxAccessorElements = 1 << 24
    private static let maxBufferViewlessElements = 1 << 20

    private func bufferViewSlice(
        bufferViewIndex: Int,
        additionalOffset: Int
    ) throws -> (data: Data, baseOffset: Int, endOffset: Int, byteStride: Int?) {
        guard let views = doc.bufferViews, bufferViewIndex >= 0 && bufferViewIndex < views.count else {
            throw AssetImportError.loadFailed("glTF bufferView index \(bufferViewIndex) is out of bounds.")
        }
        let view = views[bufferViewIndex]
        guard view.buffer >= 0 && view.buffer < buffers.count else {
            throw AssetImportError.loadFailed("glTF buffer index \(view.buffer) is out of bounds.")
        }
        let viewStart = view.byteOffset ?? 0
        guard viewStart >= 0, view.byteLength >= 0, additionalOffset >= 0 else {
            throw AssetImportError.loadFailed("glTF bufferView \(bufferViewIndex) has negative offset or length.")
        }
        if let stride = view.byteStride, stride < 0 {
            throw AssetImportError.loadFailed("glTF bufferView \(bufferViewIndex) has negative byteStride.")
        }
        let (viewEnd, endOverflow) = viewStart.addingReportingOverflow(view.byteLength)
        let (start, startOverflow) = viewStart.addingReportingOverflow(additionalOffset)
        let data = buffers[view.buffer]
        guard !endOverflow, !startOverflow, viewEnd <= data.count, start <= viewEnd else {
            throw AssetImportError.loadFailed("glTF bufferView \(bufferViewIndex) exceeds buffer bounds.")
        }
        return (data, start, viewEnd, view.byteStride)
    }

    private static func validateStridedRange(
        baseOffset: Int,
        endOffset: Int,
        count: Int,
        stride: Int,
        elemBytes: Int,
        label: String
    ) throws {
        guard count >= 0, stride >= elemBytes, elemBytes > 0 else {
            throw AssetImportError.loadFailed("\(label) has invalid count or stride.")
        }
        guard count > 0 else { return }
        let (spanBytes, mulOverflow) = (count - 1).multipliedReportingOverflow(by: stride)
        let (lastStart, add1Overflow) = baseOffset.addingReportingOverflow(spanBytes)
        let (lastEnd, add2Overflow) = lastStart.addingReportingOverflow(elemBytes)
        guard !mulOverflow, !add1Overflow, !add2Overflow, lastEnd <= endOffset else {
            throw AssetImportError.loadFailed("\(label) overruns its bufferView.")
        }
    }

    private static func readComponentAsFloat(
        data: Data,
        offset: Int,
        componentType: Int,
        normalized: Bool
    ) -> Float {
        switch componentType {
        case 5126: // FLOAT
            let bits = readUInt32LE(data, offset: offset)
            return Float(bitPattern: bits)
        case 5121: // UNSIGNED_BYTE
            let v = data[offset]
            return normalized ? (Float(v) / 255.0) : Float(v)
        case 5120: // BYTE
            let v = Int8(bitPattern: data[offset])
            return normalized ? max(Float(v) / 127.0, -1.0) : Float(v)
        case 5123: // UNSIGNED_SHORT
            let v = readUInt16LE(data, offset: offset)
            return normalized ? (Float(v) / 65535.0) : Float(v)
        case 5122: // SHORT
            let v = Int16(bitPattern: readUInt16LE(data, offset: offset))
            return normalized ? max(Float(v) / 32767.0, -1.0) : Float(v)
        case 5125: // UNSIGNED_INT
            let v = readUInt32LE(data, offset: offset)
            return Float(v)
        default:
            return 0.0
        }
    }

    private static func readComponentAsUInt32(data: Data, offset: Int, componentType: Int) -> UInt32 {
        switch componentType {
        case 5121: return UInt32(data[offset])
        case 5123: return UInt32(readUInt16LE(data, offset: offset))
        case 5125: return readUInt32LE(data, offset: offset)
        case 5120: return UInt32(max(0, Int(Int8(bitPattern: data[offset]))))
        case 5122: return UInt32(max(0, Int(Int16(bitPattern: readUInt16LE(data, offset: offset)))))
        default: return 0
        }
    }

    private static func readUInt16LE(_ data: Data, offset: Int) -> UInt16 {
        UInt16(data[offset]) | (UInt16(data[offset + 1]) << 8)
    }

    private static func readUInt32LE(_ data: Data, offset: Int) -> UInt32 {
        UInt32(data[offset])
            | (UInt32(data[offset + 1]) << 8)
            | (UInt32(data[offset + 2]) << 16)
            | (UInt32(data[offset + 3]) << 24)
    }

    /// Reads flattened float components (`count * componentCount`), applying any `accessor.sparse` overlay.
    /// Validates all counts, offsets, strides, and overflow bounds strictly BEFORE allocating output buffers.
    private func readFloats(accessorIndex: Int, expectedComponents: Int? = nil) throws -> (values: [Float], components: Int) {
        let acc = try accessor(at: accessorIndex)
        guard acc.count >= 0 else {
            throw AssetImportError.loadFailed("glTF accessor \(accessorIndex) has negative count \(acc.count).")
        }
        guard let compSize = Self.componentByteSize(acc.componentType),
              let compCount = Self.elementComponentCount(acc.type)
        else {
            throw AssetImportError.loadFailed("Unsupported glTF accessor format (\(acc.type), componentType=\(acc.componentType)).")
        }
        if let expected = expectedComponents, compCount != expected {
            throw AssetImportError.loadFailed("Expected glTF accessor with \(expected) components, found \(acc.type).")
        }

        let elemBytes = compSize * compCount
        let maxCount = (acc.bufferView == nil) ? Self.maxBufferViewlessElements : Self.maxAccessorElements
        let (totalFloats, totalOverflow) = acc.count.multipliedReportingOverflow(by: compCount)
        guard acc.count <= maxCount, !totalOverflow, totalFloats <= Self.maxAccessorElements * 4 else {
            throw AssetImportError.loadFailed("glTF accessor \(accessorIndex) count (\(acc.count)) exceeds safe limit.")
        }

        // Validate base bufferView slice bounds BEFORE allocating output array
        let baseSlice: (data: Data, baseOffset: Int, endOffset: Int, byteStride: Int?)?
        let baseStride: Int
        if let bvIdx = acc.bufferView {
            let slice = try bufferViewSlice(bufferViewIndex: bvIdx, additionalOffset: acc.byteOffset ?? 0)
            let stride = max(slice.byteStride ?? elemBytes, elemBytes)
            try Self.validateStridedRange(
                baseOffset: slice.baseOffset,
                endOffset: slice.endOffset,
                count: acc.count,
                stride: stride,
                elemBytes: elemBytes,
                label: "glTF accessor \(accessorIndex)"
            )
            baseSlice = slice
            baseStride = stride
        } else {
            baseSlice = nil
            baseStride = elemBytes
        }

        // Validate optional sparse accessor bounds BEFORE allocating output array
        var sparseSlices: (
            count: Int,
            idxCompType: Int,
            idxSlice: (data: Data, baseOffset: Int, endOffset: Int, byteStride: Int?),
            idxStride: Int,
            valSlice: (data: Data, baseOffset: Int, endOffset: Int, byteStride: Int?),
            valStride: Int
        )? = nil
        if let sparse = acc.sparse {
            guard sparse.count >= 0 && sparse.count <= acc.count else {
                throw AssetImportError.loadFailed("glTF sparse accessor \(accessorIndex) has invalid count \(sparse.count) (accessor count=\(acc.count)).")
            }
            if sparse.count > 0 {
                guard let idxCompSize = Self.componentByteSize(sparse.indices.componentType) else {
                    throw AssetImportError.loadFailed("Unsupported sparse index componentType \(sparse.indices.componentType).")
                }
                let idxSlice = try bufferViewSlice(
                    bufferViewIndex: sparse.indices.bufferView,
                    additionalOffset: sparse.indices.byteOffset ?? 0
                )
                let valSlice = try bufferViewSlice(
                    bufferViewIndex: sparse.values.bufferView,
                    additionalOffset: sparse.values.byteOffset ?? 0
                )
                let idxStride = max(idxSlice.byteStride ?? idxCompSize, idxCompSize)
                let valStride = max(valSlice.byteStride ?? elemBytes, elemBytes)
                try Self.validateStridedRange(
                    baseOffset: idxSlice.baseOffset,
                    endOffset: idxSlice.endOffset,
                    count: sparse.count,
                    stride: idxStride,
                    elemBytes: idxCompSize,
                    label: "glTF sparse indices \(accessorIndex)"
                )
                try Self.validateStridedRange(
                    baseOffset: valSlice.baseOffset,
                    endOffset: valSlice.endOffset,
                    count: sparse.count,
                    stride: valStride,
                    elemBytes: elemBytes,
                    label: "glTF sparse values \(accessorIndex)"
                )
                sparseSlices = (sparse.count, sparse.indices.componentType, idxSlice, idxStride, valSlice, valStride)
            }
        }

        let normalized = acc.normalized ?? false
        var out = [Float](repeating: 0.0, count: totalFloats)

        if let slice = baseSlice {
            for i in 0..<acc.count {
                let rowOff = slice.baseOffset + i * baseStride
                for c in 0..<compCount {
                    out[i * compCount + c] = Self.readComponentAsFloat(
                        data: slice.data,
                        offset: rowOff + c * compSize,
                        componentType: acc.componentType,
                        normalized: normalized
                    )
                }
            }
        }

        if let sp = sparseSlices {
            for k in 0..<sp.count {
                let targetIdx = Int(Self.readComponentAsUInt32(
                    data: sp.idxSlice.data,
                    offset: sp.idxSlice.baseOffset + k * sp.idxStride,
                    componentType: sp.idxCompType
                ))
                guard targetIdx >= 0 && targetIdx < acc.count else { continue }
                let vOff = sp.valSlice.baseOffset + k * sp.valStride
                for c in 0..<compCount {
                    out[targetIdx * compCount + c] = Self.readComponentAsFloat(
                        data: sp.valSlice.data,
                        offset: vOff + c * compSize,
                        componentType: acc.componentType,
                        normalized: normalized
                    )
                }
            }
        }

        return (out, compCount)
    }

    func readVec2Array(accessorIndex: Int) throws -> [SIMD2<Float>] {
        let (vals, comps) = try readFloats(accessorIndex: accessorIndex, expectedComponents: 2)
        let count = vals.count / comps
        return (0..<count).map { i in SIMD2<Float>(vals[i * 2], vals[i * 2 + 1]) }
    }

    func readVec3Array(accessorIndex: Int) throws -> [SIMD3<Float>] {
        let (vals, comps) = try readFloats(accessorIndex: accessorIndex, expectedComponents: 3)
        let count = vals.count / comps
        return (0..<count).map { i in SIMD3<Float>(vals[i * 3], vals[i * 3 + 1], vals[i * 3 + 2]) }
    }

    func readVec4Array(accessorIndex: Int) throws -> [SIMD4<Float>] {
        let (vals, comps) = try readFloats(accessorIndex: accessorIndex)
        guard comps == 3 || comps == 4 else {
            throw AssetImportError.loadFailed("Expected VEC3 or VEC4 accessor, got \(comps) components.")
        }
        let count = vals.count / comps
        if comps == 4 {
            return (0..<count).map { i in
                SIMD4<Float>(vals[i * 4], vals[i * 4 + 1], vals[i * 4 + 2], vals[i * 4 + 3])
            }
        } else {
            return (0..<count).map { i in
                SIMD4<Float>(vals[i * 3], vals[i * 3 + 1], vals[i * 3 + 2], 1.0)
            }
        }
    }

    func readMat4Array(accessorIndex: Int) throws -> [simd_float4x4] {
        let (vals, comps) = try readFloats(accessorIndex: accessorIndex, expectedComponents: 16)
        let count = vals.count / comps
        return (0..<count).map { i in
            let b = i * 16
            return simd_float4x4(columns: (
                SIMD4<Float>(vals[b + 0], vals[b + 1], vals[b + 2], vals[b + 3]),
                SIMD4<Float>(vals[b + 4], vals[b + 5], vals[b + 6], vals[b + 7]),
                SIMD4<Float>(vals[b + 8], vals[b + 9], vals[b + 10], vals[b + 11]),
                SIMD4<Float>(vals[b + 12], vals[b + 13], vals[b + 14], vals[b + 15])
            ))
        }
    }

    func readIndexArray(accessorIndex: Int) throws -> [UInt32] {
        let acc = try accessor(at: accessorIndex)
        guard acc.count >= 0, acc.count <= Self.maxAccessorElements else {
            throw AssetImportError.loadFailed("glTF index accessor \(accessorIndex) has invalid count \(acc.count).")
        }
        guard acc.type == "SCALAR",
              let compSize = Self.componentByteSize(acc.componentType),
              let bvIdx = acc.bufferView
        else {
            throw AssetImportError.loadFailed("Invalid glTF index accessor \(accessorIndex).")
        }
        let slice = try bufferViewSlice(bufferViewIndex: bvIdx, additionalOffset: acc.byteOffset ?? 0)
        let stride = max(slice.byteStride ?? compSize, compSize)
        try Self.validateStridedRange(
            baseOffset: slice.baseOffset,
            endOffset: slice.endOffset,
            count: acc.count,
            stride: stride,
            elemBytes: compSize,
            label: "glTF index accessor \(accessorIndex)"
        )

        var out: [UInt32] = []
        out.reserveCapacity(acc.count)
        for i in 0..<acc.count {
            out.append(Self.readComponentAsUInt32(
                data: slice.data,
                offset: slice.baseOffset + i * stride,
                componentType: acc.componentType
            ))
        }
        return out
    }

    func readJointIndices4Array(accessorIndex: Int) throws -> [SIMD4<UInt16>] {
        let acc = try accessor(at: accessorIndex)
        guard acc.count >= 0, acc.count <= Self.maxAccessorElements else {
            throw AssetImportError.loadFailed("glTF JOINTS_0 accessor \(accessorIndex) has invalid count \(acc.count).")
        }
        guard acc.type == "VEC4",
              let compSize = Self.componentByteSize(acc.componentType),
              let bvIdx = acc.bufferView
        else {
            throw AssetImportError.loadFailed("Invalid glTF JOINTS_0 accessor \(accessorIndex).")
        }
        let elemBytes = compSize * 4
        let slice = try bufferViewSlice(bufferViewIndex: bvIdx, additionalOffset: acc.byteOffset ?? 0)
        let stride = max(slice.byteStride ?? elemBytes, elemBytes)
        try Self.validateStridedRange(
            baseOffset: slice.baseOffset,
            endOffset: slice.endOffset,
            count: acc.count,
            stride: stride,
            elemBytes: elemBytes,
            label: "glTF JOINTS_0 accessor \(accessorIndex)"
        )

        var out: [SIMD4<UInt16>] = []
        out.reserveCapacity(acc.count)
        for i in 0..<acc.count {
            let row = slice.baseOffset + i * stride
            let j0 = UInt16(min(Self.readComponentAsUInt32(data: slice.data, offset: row + 0 * compSize, componentType: acc.componentType), UInt32(UInt16.max)))
            let j1 = UInt16(min(Self.readComponentAsUInt32(data: slice.data, offset: row + 1 * compSize, componentType: acc.componentType), UInt32(UInt16.max)))
            let j2 = UInt16(min(Self.readComponentAsUInt32(data: slice.data, offset: row + 2 * compSize, componentType: acc.componentType), UInt32(UInt16.max)))
            let j3 = UInt16(min(Self.readComponentAsUInt32(data: slice.data, offset: row + 3 * compSize, componentType: acc.componentType), UInt32(UInt16.max)))
            out.append(SIMD4<UInt16>(j0, j1, j2, j3))
        }
        return out
    }
}

// MARK: - Embedded PNG / JPEG / WebP Texture Decoder (ImageIO -> MTLTexture)

private final class GLTFTextureDecoder {
    private let doc: GLTFDocument
    private let buffers: [Data]
    private let baseURL: URL?
    private let packageRootURL: URL?
    private let device: MTLDevice
    private var cache: [String: MTLTexture] = [:]

    init(doc: GLTFDocument, buffers: [Data], baseURL: URL?, packageRootURL: URL? = nil, device: MTLDevice) {
        self.doc = doc
        self.buffers = buffers
        self.baseURL = baseURL
        self.packageRootURL = packageRootURL
        self.device = device
    }

    func loadTexture(textureIndex: Int, sRGB: Bool) -> MTLTexture? {
        guard let textures = doc.textures, textureIndex >= 0 && textureIndex < textures.count,
              let sourceIdx = textures[textureIndex].source,
              let images = doc.images, sourceIdx >= 0 && sourceIdx < images.count
        else {
            return nil
        }

        let cacheKey = "\(sourceIdx)_\(sRGB ? "srgb" : "lin")"
        if let cached = cache[cacheKey] {
            return cached
        }

        guard let imgData = resolveImageData(images[sourceIdx]) else {
            return nil
        }

        guard let texture = decodeMTLTexture(from: imgData, sRGB: sRGB) else {
            return nil
        }
        cache[cacheKey] = texture
        return texture
    }

    private func resolveImageData(_ image: GLTFImage) -> Data? {
        if let bvIdx = image.bufferView,
           let views = doc.bufferViews,
           bvIdx >= 0 && bvIdx < views.count
        {
            let view = views[bvIdx]
            guard view.buffer >= 0 && view.buffer < buffers.count else { return nil }
            let buf = buffers[view.buffer]
            let start = view.byteOffset ?? 0
            guard start >= 0, view.byteLength >= 0 else { return nil }
            let (end, overflow) = start.addingReportingOverflow(view.byteLength)
            guard !overflow && end <= buf.count else { return nil }
            return Data(buf[start..<end])
        }

        if let uri = image.uri, !uri.isEmpty {
            if let decoded = GLBAvatarImporter.decodeDataURI(uri) {
                return decoded
            }
            if let fileURL = GLBAvatarImporter.resolveSafeRelativeURL(
                uri: uri,
                baseURL: baseURL,
                packageRootURL: packageRootURL
            ) {
                return try? Data(contentsOf: fileURL)
            }
        }
        return nil
    }

    private func decodeMTLTexture(from data: Data, sRGB: Bool) -> MTLTexture? {
        let maxDim = 2048

        // Direct PNG decode for linear data maps (normal / metallicRoughness ORM):
        // iOS ImageIO premultiplies RGBA8 PNGs inside CGImageSourceCreateImageAtIndex (zeroing RGB wherever
        // alpha == 0) and may apply ICC/gAMA transforms. Decoding 8-bit non-interlaced RGB/RGBA PNGs directly
        // via Apple's built-in Compression framework guarantees bit-exact linear channels on both iOS and macOS.
        if !sRGB, let direct = Self.decodeLinear8BitPNGDirectly(from: data, maxDim: maxDim) {
            return makeMTLTexture(width: direct.width, height: direct.height, rgba: direct.rgba, sRGB: false)
        }

        guard let imageSource = CGImageSourceCreateWithData(data as CFData, nil) else {
            return nil
        }

        // Inspect pixel dimensions first; only invoke thumbnail downscaler when > 2048 px so <= 2048 px
        // straight-alpha PNGs avoid thumbnail premultiplication.
        var needsDownscale = false
        if let props = CGImageSourceCopyPropertiesAtIndex(imageSource, 0, nil) as? [CFString: Any],
           let pw = props[kCGImagePropertyPixelWidth] as? Int,
           let ph = props[kCGImagePropertyPixelHeight] as? Int
        {
            needsDownscale = max(pw, ph) > maxDim
        }

        let cgImage: CGImage
        if needsDownscale {
            let thumbOptions: [CFString: Any] = [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceThumbnailMaxPixelSize: maxDim,
                kCGImageSourceCreateThumbnailWithTransform: false,
                kCGImageSourceShouldCacheImmediately: false
            ]
            guard let thumb = CGImageSourceCreateThumbnailAtIndex(imageSource, 0, thumbOptions as CFDictionary)
                ?? CGImageSourceCreateImageAtIndex(imageSource, 0, nil)
            else {
                return nil
            }
            cgImage = thumb
        } else {
            guard let full = CGImageSourceCreateImageAtIndex(imageSource, 0, nil) else {
                return nil
            }
            cgImage = full
        }

        let w = min(max(cgImage.width, 1), maxDim)
        let h = min(max(cgImage.height, 1), maxDim)
        guard w > 0 && h > 0 else { return nil }

        let bytesPerRow = w * 4
        var rawBytes = [UInt8](repeating: 0, count: bytesPerRow * h)

        // Direct straight-byte fast path for linear data maps (normal / metallicRoughness ORM):
        // copies raw 8-bit RGBA/RGBX provider bytes directly without CGContext color-matching or alpha premultiplication.
        var copiedLinearDirectly = false
        if !sRGB,
           w == cgImage.width,
           h == cgImage.height,
           cgImage.bitsPerComponent == 8,
           cgImage.bitsPerPixel == 32,
           (cgImage.alphaInfo == .last || cgImage.alphaInfo == .noneSkipLast),
           (cgImage.bitmapInfo.rawValue & CGBitmapInfo.byteOrderMask.rawValue) != CGBitmapInfo.byteOrder32Little.rawValue,
           let srcCFData = cgImage.dataProvider?.data
        {
            let srcLen = CFDataGetLength(srcCFData)
            let srcBPR = cgImage.bytesPerRow
            if srcBPR >= bytesPerRow, srcLen >= (h - 1) * srcBPR + bytesPerRow,
               let srcPtr = CFDataGetBytePtr(srcCFData)
            {
                rawBytes.withUnsafeMutableBytes { dstRaw in
                    guard let dstBase = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
                    for row in 0..<h {
                        memcpy(dstBase.advanced(by: row * bytesPerRow), srcPtr.advanced(by: row * srcBPR), bytesPerRow)
                    }
                }
                for idx in stride(from: 3, to: rawBytes.count, by: 4) {
                    rawBytes[idx] = 255
                }
                copiedLinearDirectly = true
            }
        }

        if !copiedLinearDirectly {
            let drawImage: CGImage
            let ctx: CGContext
            if sRGB {
                drawImage = cgImage
                let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
                let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
                guard let srgbCtx = CGContext(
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
                ctx = srgbCtx
            } else {
                // For linear data maps (normal / metallicRoughness ORM), rewrap straight-alpha CGImages as
                // non-alpha (`noneSkipLast` / `noneSkipFirst`) so RGB channels survive intact when alpha == 0.
                drawImage = Self.rewrapWithoutAlphaIfStraight(cgImage)
                let bitmapInfo = CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.noneSkipLast.rawValue
                let preferredSpace: CGColorSpace = {
                    if let cs = drawImage.colorSpace, cs.model == .rgb {
                        return cs
                    }
                    return CGColorSpaceCreateDeviceRGB()
                }()
                if let linCtx = CGContext(
                    data: &rawBytes,
                    width: w,
                    height: h,
                    bitsPerComponent: 8,
                    bytesPerRow: bytesPerRow,
                    space: preferredSpace,
                    bitmapInfo: bitmapInfo
                ) {
                    ctx = linCtx
                } else if let fallbackCtx = CGContext(
                    data: &rawBytes,
                    width: w,
                    height: h,
                    bitsPerComponent: 8,
                    bytesPerRow: bytesPerRow,
                    space: CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: bitmapInfo
                ) {
                    ctx = fallbackCtx
                } else {
                    return nil
                }
            }

            ctx.interpolationQuality = .high
            ctx.setBlendMode(.copy)
            ctx.draw(drawImage, in: CGRect(x: 0, y: 0, width: w, height: h))

            if sRGB {
                // Unpremultiply straight-alpha albedo pixels (transparent alpha==0 stays (0,0,0,0))
                for idx in stride(from: 0, to: rawBytes.count, by: 4) {
                    let a = rawBytes[idx + 3]
                    if a > 0 && a < 255 {
                        let invA = 255.0 / Float(a)
                        rawBytes[idx] = UInt8(min(255, Int(Float(rawBytes[idx]) * invA + 0.5)))
                        rawBytes[idx + 1] = UInt8(min(255, Int(Float(rawBytes[idx + 1]) * invA + 0.5)))
                        rawBytes[idx + 2] = UInt8(min(255, Int(Float(rawBytes[idx + 2]) * invA + 0.5)))
                    }
                }
            } else {
                // Ensure deterministic opaque alpha channel on linear data maps
                for idx in stride(from: 3, to: rawBytes.count, by: 4) {
                    rawBytes[idx] = 255
                }
            }
        }

        return makeMTLTexture(width: w, height: h, rgba: rawBytes, sRGB: sRGB)
    }

    private func makeMTLTexture(width w: Int, height h: Int, rgba rawBytes: [UInt8], sRGB: Bool) -> MTLTexture? {
        let bytesPerRow = w * 4
        guard w > 0 && h > 0 && rawBytes.count >= bytesPerRow * h else { return nil }

        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: sRGB ? .rgba8Unorm_srgb : .rgba8Unorm,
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

    /// Zero-dependency direct decoder for 8-bit non-interlaced RGB/RGBA PNGs used by linear PBR data maps
    /// (normal, metallicRoughness, occlusion). Preserves exact straight RGB bytes even when `alpha == 0`
    /// and ignores color-profile chunks (`gAMA`, `iCCP`, `sRGB`), returning `nil` to fall back to ImageIO
    /// for non-PNG, >maxDim, interlaced, 16-bit, or palette-indexed inputs.
    private static func decodeLinear8BitPNGDirectly(
        from data: Data,
        maxDim: Int
    ) -> (width: Int, height: Int, rgba: [UInt8])? {
        // 8-byte signature + 25-byte IHDR chunk minimum
        guard data.count >= 33 else { return nil }

        var width = 0
        var height = 0
        var bpp = 0
        var hasIHDR = false
        var idatBytes: [UInt8] = []
        let maxCompressedBytes = 64 * 1024 * 1024

        let parsedChunks: Bool = data.withUnsafeBytes { raw in
            guard raw.count >= 33 else { return false }
            // PNG signature: 89 50 4E 47 0D 0A 1A 0A
            guard raw[0] == 0x89, raw[1] == 0x50, raw[2] == 0x4E, raw[3] == 0x47,
                  raw[4] == 0x0D, raw[5] == 0x0A, raw[6] == 0x1A, raw[7] == 0x0A
            else {
                return false
            }

            var offset = 8
            while true {
                let (headerEnd, ovH) = offset.addingReportingOverflow(8)
                guard !ovH && headerEnd <= raw.count else { return false }

                let chunkLenU32 = readBE32(raw, at: offset)
                guard chunkLenU32 <= 0x7FFF_FFFF else { return false }
                let chunkLen = Int(chunkLenU32)

                let (dataEnd, ovD) = headerEnd.addingReportingOverflow(chunkLen)
                let (nextOffset, ovN) = dataEnd.addingReportingOverflow(4) // 4-byte CRC
                guard !ovD && !ovN && nextOffset <= raw.count else { return false }

                let chunkType = readBE32(raw, at: offset + 4)
                switch chunkType {
                case 0x4948_4452: // "IHDR"
                    guard !hasIHDR && chunkLen == 13 else { return false }
                    let wU32 = readBE32(raw, at: headerEnd)
                    let hU32 = readBE32(raw, at: headerEnd + 4)
                    let bitDepth = raw[headerEnd + 8]
                    let colorType = raw[headerEnd + 9]
                    let compression = raw[headerEnd + 10]
                    let filter = raw[headerEnd + 11]
                    let interlace = raw[headerEnd + 12]

                    guard wU32 >= 1 && hU32 >= 1,
                          Int(wU32) <= maxDim && Int(hU32) <= maxDim,
                          bitDepth == 8,
                          colorType == 6 || colorType == 2,
                          compression == 0 && filter == 0 && interlace == 0
                    else {
                        return false
                    }
                    width = Int(wU32)
                    height = Int(hU32)
                    bpp = (colorType == 6) ? 4 : 3
                    hasIHDR = true

                case 0x4944_4154: // "IDAT"
                    guard hasIHDR else { return false }
                    let (newCount, ovC) = idatBytes.count.addingReportingOverflow(chunkLen)
                    guard !ovC && newCount <= maxCompressedBytes else { return false }
                    if chunkLen > 0, let base = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) {
                        idatBytes.append(contentsOf: UnsafeBufferPointer(start: base.advanced(by: headerEnd), count: chunkLen))
                    }

                case 0x4945_4E44: // "IEND"
                    return hasIHDR && !idatBytes.isEmpty

                default:
                    break
                }

                offset = nextOffset
            }
        }

        guard parsedChunks, hasIHDR, idatBytes.count >= 6 else { return nil }

        // Validate RFC 1950 zlib header (DEFLATE method 8, no preset dictionary, FCHECK mod 31 == 0)
        let cmf = idatBytes[0]
        let flg = idatBytes[1]
        guard (cmf & 0x0F) == 8,
              (cmf >> 4) <= 7,
              (flg & 0x20) == 0,
              (Int(cmf) * 256 + Int(flg)) % 31 == 0
        else {
            return nil
        }

        let (rowBytes, ov1) = width.multipliedReportingOverflow(by: bpp)
        let (scanlineLen, ov2) = rowBytes.addingReportingOverflow(1)
        let (expectedLen, ov3) = scanlineLen.multipliedReportingOverflow(by: height)
        let (rgbaCount, ov4) = (width * 4).multipliedReportingOverflow(by: height)
        guard !ov1 && !ov2 && !ov3 && !ov4 && expectedLen > 0 && rgbaCount > 0 else { return nil }

        // Decompress raw DEFLATE payload (strip 2-byte zlib header + 4-byte Adler32 trailer)
        let deflateCount = idatBytes.count - 6
        var inflated = [UInt8](repeating: 0, count: expectedLen + 1)
        let decodedCount: Int = idatBytes.withUnsafeBufferPointer { srcBuf in
            guard let srcBase = srcBuf.baseAddress else { return 0 }
            return inflated.withUnsafeMutableBufferPointer { dstBuf in
                guard let dstBase = dstBuf.baseAddress else { return 0 }
                return compression_decode_buffer(
                    dstBase,
                    expectedLen + 1,
                    srcBase.advanced(by: 2),
                    deflateCount,
                    nil,
                    COMPRESSION_ZLIB
                )
            }
        }
        guard decodedCount == expectedLen else { return nil }
        inflated.removeLast()

        // Verify RFC 1950 Adler-32 trailer
        let adlerOffset = idatBytes.count - 4
        let storedAdler = (UInt32(idatBytes[adlerOffset]) << 24)
            | (UInt32(idatBytes[adlerOffset + 1]) << 16)
            | (UInt32(idatBytes[adlerOffset + 2]) << 8)
            | UInt32(idatBytes[adlerOffset + 3])
        guard computeAdler32(inflated) == storedAdler else { return nil }

        // Reconstruct PNG scanline filters (0=None, 1=Sub, 2=Up, 3=Average, 4=Paeth)
        var prevRow = [UInt8](repeating: 0, count: rowBytes)
        var currRow = [UInt8](repeating: 0, count: rowBytes)
        var rgba = [UInt8](repeating: 255, count: rgbaCount)

        for y in 0..<height {
            let filterType = inflated[y * scanlineLen]
            let srcBase = y * scanlineLen + 1

            switch filterType {
            case 0: // None
                for x in 0..<rowBytes {
                    currRow[x] = inflated[srcBase + x]
                }
            case 1: // Sub
                for x in 0..<rowBytes {
                    let left: UInt8 = x >= bpp ? currRow[x - bpp] : 0
                    currRow[x] = inflated[srcBase + x] &+ left
                }
            case 2: // Up
                for x in 0..<rowBytes {
                    currRow[x] = inflated[srcBase + x] &+ prevRow[x]
                }
            case 3: // Average
                for x in 0..<rowBytes {
                    let a = x >= bpp ? Int(currRow[x - bpp]) : 0
                    let b = Int(prevRow[x])
                    currRow[x] = inflated[srcBase + x] &+ UInt8((a + b) >> 1)
                }
            case 4: // Paeth
                for x in 0..<rowBytes {
                    let a = x >= bpp ? Int(currRow[x - bpp]) : 0
                    let b = Int(prevRow[x])
                    let c = x >= bpp ? Int(prevRow[x - bpp]) : 0
                    currRow[x] = inflated[srcBase + x] &+ paethPredictor(a, b, c)
                }
            default:
                return nil
            }

            let dstRowBase = y * width * 4
            if bpp == 4 {
                for px in 0..<width {
                    let s = px * 4
                    let d = dstRowBase + s
                    rgba[d] = currRow[s]
                    rgba[d + 1] = currRow[s + 1]
                    rgba[d + 2] = currRow[s + 2]
                    rgba[d + 3] = 255
                }
            } else {
                for px in 0..<width {
                    let s = px * 3
                    let d = dstRowBase + px * 4
                    rgba[d] = currRow[s]
                    rgba[d + 1] = currRow[s + 1]
                    rgba[d + 2] = currRow[s + 2]
                    rgba[d + 3] = 255
                }
            }

            swap(&prevRow, &currRow)
        }

        return (width, height, rgba)
    }

    private static func readBE32(_ raw: UnsafeRawBufferPointer, at offset: Int) -> UInt32 {
        (UInt32(raw[offset]) << 24)
            | (UInt32(raw[offset + 1]) << 16)
            | (UInt32(raw[offset + 2]) << 8)
            | UInt32(raw[offset + 3])
    }

    private static func paethPredictor(_ a: Int, _ b: Int, _ c: Int) -> UInt8 {
        let p = a + b - c
        let pa = abs(p - a)
        let pb = abs(p - b)
        let pc = abs(p - c)
        if pa <= pb && pa <= pc {
            return UInt8(truncatingIfNeeded: a)
        } else if pb <= pc {
            return UInt8(truncatingIfNeeded: b)
        } else {
            return UInt8(truncatingIfNeeded: c)
        }
    }

    private static func computeAdler32(_ bytes: [UInt8]) -> UInt32 {
        let mod: UInt32 = 65521
        var s1: UInt32 = 1
        var s2: UInt32 = 0
        var i = 0
        let n = bytes.count
        while i < n {
            let chunkEnd = min(i + 5552, n)
            while i < chunkEnd {
                s1 &+= UInt32(bytes[i])
                s2 &+= s1
                i += 1
            }
            s1 %= mod
            s2 %= mod
        }
        return (s2 << 16) | s1
    }

    private static func rewrapWithoutAlphaIfStraight(_ image: CGImage) -> CGImage {
        let replacementAlpha: CGImageAlphaInfo?
        switch image.alphaInfo {
        case .last, .premultipliedLast:
            replacementAlpha = .noneSkipLast
        case .first, .premultipliedFirst:
            replacementAlpha = .noneSkipFirst
        default:
            replacementAlpha = nil
        }
        guard let replacementAlpha,
              let rawCFData = image.dataProvider?.data,
              let materializedProvider = CGDataProvider(data: rawCFData),
              let colorSpace = image.colorSpace
        else {
            return image
        }
        let nonAlphaMask = image.bitmapInfo.rawValue & ~CGBitmapInfo.alphaInfoMask.rawValue
        let newBitmapInfo = CGBitmapInfo(rawValue: nonAlphaMask | replacementAlpha.rawValue)
        return CGImage(
            width: image.width,
            height: image.height,
            bitsPerComponent: image.bitsPerComponent,
            bitsPerPixel: image.bitsPerPixel,
            bytesPerRow: image.bytesPerRow,
            space: colorSpace,
            bitmapInfo: newBitmapInfo,
            provider: materializedProvider,
            decode: image.decode,
            shouldInterpolate: image.shouldInterpolate,
            intent: image.renderingIntent
        ) ?? image
    }
}
