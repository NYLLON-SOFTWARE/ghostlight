import ImageIO
import Metal
import UIKit
import UniformTypeIdentifiers
import XCTest
import simd
@testable import Ghostlight

final class HoloAvatarPipelineTests: XCTestCase {

    // MARK: - Helpers: Synthetic Spec-Compliant GLB Builder

    private func makeTiny2x2PNGData() -> Data {
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        let renderer = UIGraphicsImageRenderer(size: CGSize(width: 2, height: 2), format: format)
        let image = renderer.image { ctx in
            UIColor(red: 0.25, green: 0.75, blue: 1.0, alpha: 1.0).setFill()
            ctx.fill(CGRect(x: 0, y: 0, width: 2, height: 2))
        }
        return image.pngData() ?? Data()
    }

    private func appendUInt32LE(_ value: UInt32, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private func appendUInt16LE(_ value: UInt16, to data: inout Data) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private func appendFloatLE(_ value: Float, to data: inout Data) {
        appendUInt32LE(value.bitPattern, to: &data)
    }

    private func pad4(_ data: inout Data, byte: UInt8) {
        while data.count % 4 != 0 {
            data.append(byte)
        }
    }

    private func packGLB(jsonObject: [String: Any], binChunk: Data) throws -> Data {
        var jsonData = try JSONSerialization.data(withJSONObject: jsonObject, options: [])
        pad4(&jsonData, byte: 0x20) // glTF 2.0 spec: JSON chunk padded with ASCII spaces (0x20)

        var paddedBin = binChunk
        pad4(&paddedBin, byte: 0x00) // glTF 2.0 spec: BIN chunk padded with zeros (0x00)

        let totalLength = 12 + 8 + jsonData.count + (paddedBin.isEmpty ? 0 : (8 + paddedBin.count))
        var glb = Data()
        glb.reserveCapacity(totalLength)

        // 12-byte GLB header: magic "glTF", version 2, total byte length
        appendUInt32LE(0x4654_6C67, to: &glb)
        appendUInt32LE(2, to: &glb)
        appendUInt32LE(UInt32(totalLength), to: &glb)

        // JSON chunk
        appendUInt32LE(UInt32(jsonData.count), to: &glb)
        appendUInt32LE(0x4E4F_534A, to: &glb)
        glb.append(jsonData)

        // BIN chunk
        if !paddedBin.isEmpty {
            appendUInt32LE(UInt32(paddedBin.count), to: &glb)
            appendUInt32LE(0x004E_4942, to: &glb)
            glb.append(paddedBin)
        }

        return glb
    }

    /// Builds a complete synthetic rigged & morphable `.glb` avatar in memory with:
    /// - 4 vertices (2 triangles): POSITION, NORMAL, TEXCOORD_0, JOINTS_0 (UInt8), WEIGHTS_0 (Float32), indices (UInt16)
    /// - 4-joint skin hierarchy (`Chest` -> `Neck` -> `Head` -> `LeftEye`) with non-identity `inverseBindMatrices`
    /// - 5 named morph targets in `mesh.extras.targetNames`:
    ///   `["eyeBlinkLeft", "jawOpen", "mouthSmileLeft", "browInnerUp_L", "unmappedCustomShape"]`
    /// - Embedded 2×2 PNG baseColorTexture
    private func buildSyntheticRiggedAvatarGLB() throws -> (data: Data, expectedIBMs: [simd_float4x4]) {
        var bin = Data()
        var bufferViews: [[String: Any]] = []
        var accessors: [[String: Any]] = []

        func addBufferView(_ bytes: Data) -> Int {
            pad4(&bin, byte: 0x00)
            let offset = bin.count
            bin.append(bytes)
            let idx = bufferViews.count
            bufferViews.append([
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": bytes.count
            ])
            return idx
        }

        func addVec3Accessor(_ vectors: [SIMD3<Float>]) -> Int {
            var bytes = Data()
            var minV = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
            var maxV = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
            for v in vectors {
                appendFloatLE(v.x, to: &bytes)
                appendFloatLE(v.y, to: &bytes)
                appendFloatLE(v.z, to: &bytes)
                minV = simd_min(minV, v)
                maxV = simd_max(maxV, v)
            }
            let bv = addBufferView(bytes)
            let idx = accessors.count
            accessors.append([
                "bufferView": bv,
                "componentType": 5126,
                "count": vectors.count,
                "type": "VEC3",
                "min": [minV.x, minV.y, minV.z],
                "max": [maxV.x, maxV.y, maxV.z]
            ])
            return idx
        }

        func addVec2Accessor(_ vectors: [SIMD2<Float>]) -> Int {
            var bytes = Data()
            for v in vectors {
                appendFloatLE(v.x, to: &bytes)
                appendFloatLE(v.y, to: &bytes)
            }
            let bv = addBufferView(bytes)
            let idx = accessors.count
            accessors.append([
                "bufferView": bv,
                "componentType": 5126,
                "count": vectors.count,
                "type": "VEC2"
            ])
            return idx
        }

        func addVec4FloatAccessor(_ vectors: [SIMD4<Float>]) -> Int {
            var bytes = Data()
            for v in vectors {
                appendFloatLE(v.x, to: &bytes)
                appendFloatLE(v.y, to: &bytes)
                appendFloatLE(v.z, to: &bytes)
                appendFloatLE(v.w, to: &bytes)
            }
            let bv = addBufferView(bytes)
            let idx = accessors.count
            accessors.append([
                "bufferView": bv,
                "componentType": 5126,
                "count": vectors.count,
                "type": "VEC4"
            ])
            return idx
        }

        func addJointsU8Accessor(_ joints: [SIMD4<UInt8>]) -> Int {
            var bytes = Data()
            for j in joints {
                bytes.append(contentsOf: [j.x, j.y, j.z, j.w])
            }
            let bv = addBufferView(bytes)
            let idx = accessors.count
            accessors.append([
                "bufferView": bv,
                "componentType": 5121,
                "count": joints.count,
                "type": "VEC4"
            ])
            return idx
        }

        func addIndicesU16Accessor(_ inds: [UInt16]) -> Int {
            var bytes = Data()
            for v in inds { appendUInt16LE(v, to: &bytes) }
            let bv = addBufferView(bytes)
            let idx = accessors.count
            accessors.append([
                "bufferView": bv,
                "componentType": 5123,
                "count": inds.count,
                "type": "SCALAR"
            ])
            return idx
        }

        func addMat4Accessor(_ matrices: [simd_float4x4]) -> Int {
            var bytes = Data()
            for m in matrices {
                for col in [m.columns.0, m.columns.1, m.columns.2, m.columns.3] {
                    appendFloatLE(col.x, to: &bytes)
                    appendFloatLE(col.y, to: &bytes)
                    appendFloatLE(col.z, to: &bytes)
                    appendFloatLE(col.w, to: &bytes)
                }
            }
            let bv = addBufferView(bytes)
            let idx = accessors.count
            accessors.append([
                "bufferView": bv,
                "componentType": 5126,
                "count": matrices.count,
                "type": "MAT4"
            ])
            return idx
        }

        // Base quad geometry (head-sized bust patch in meters)
        let positions: [SIMD3<Float>] = [
            SIMD3<Float>(-0.10, 0.00, 0.00),
            SIMD3<Float>( 0.10, 0.00, 0.00),
            SIMD3<Float>( 0.10, 0.30, 0.00),
            SIMD3<Float>(-0.10, 0.30, 0.00)
        ]
        let normals: [SIMD3<Float>] = [
            SIMD3<Float>(0, 0, 1),
            SIMD3<Float>(0, 0, 1),
            SIMD3<Float>(0, 0, 1),
            SIMD3<Float>(0, 0, 1)
        ]
        let uvs: [SIMD2<Float>] = [
            SIMD2<Float>(0, 1),
            SIMD2<Float>(1, 1),
            SIMD2<Float>(1, 0),
            SIMD2<Float>(0, 0)
        ]
        let joints: [SIMD4<UInt8>] = [
            SIMD4<UInt8>(0, 1, 0, 0),
            SIMD4<UInt8>(0, 1, 0, 0),
            SIMD4<UInt8>(2, 1, 0, 0),
            SIMD4<UInt8>(2, 3, 0, 0)
        ]
        let weights: [SIMD4<Float>] = [
            SIMD4<Float>(0.75, 0.25, 0.0, 0.0),
            SIMD4<Float>(0.75, 0.25, 0.0, 0.0),
            SIMD4<Float>(0.90, 0.10, 0.0, 0.0),
            SIMD4<Float>(0.85, 0.15, 0.0, 0.0)
        ]
        let indices: [UInt16] = [0, 1, 2, 0, 2, 3]

        let posAcc = addVec3Accessor(positions)
        let normAcc = addVec3Accessor(normals)
        let uvAcc = addVec2Accessor(uvs)
        let jointsAcc = addJointsU8Accessor(joints)
        let weightsAcc = addVec4FloatAccessor(weights)
        let idxAcc = addIndicesU16Accessor(indices)

        // 4 joints: Chest (0,0.05,0) -> Neck (0,0.12,0) -> Head (0,0.20,0) -> LeftEye (0.03,0.24,0.05)
        let jointPositions: [SIMD3<Float>] = [
            SIMD3<Float>(0.0, 0.05, 0.0),
            SIMD3<Float>(0.0, 0.12, 0.0),
            SIMD3<Float>(0.0, 0.20, 0.0),
            SIMD3<Float>(0.03, 0.24, 0.05)
        ]
        let ibms: [simd_float4x4] = jointPositions.map { p in
            var m = matrix_identity_float4x4
            m.columns.3 = SIMD4<Float>(-p.x, -p.y, -p.z, 1.0)
            return m
        }
        let ibmAcc = addMat4Accessor(ibms)

        // 5 named morph targets (4 ARKit-52 matches including ICT alias `browInnerUp_L`, 1 unmapped)
        let blinkPosAcc = addVec3Accessor([.zero, .zero, SIMD3<Float>(0, -0.02, 0.01), .zero])
        let blinkNormAcc = addVec3Accessor([.zero, .zero, SIMD3<Float>(0, -0.1, 0), .zero])
        let jawPosAcc = addVec3Accessor([SIMD3<Float>(0, -0.04, 0.0), SIMD3<Float>(0, -0.04, 0.0), .zero, .zero])
        let jawNormAcc = addVec3Accessor([SIMD3<Float>(0, -0.05, 0), SIMD3<Float>(0, -0.05, 0), .zero, .zero])
        let smilePosAcc = addVec3Accessor([.zero, SIMD3<Float>(0.015, 0.02, 0.0), .zero, .zero])
        let browPosAcc = addVec3Accessor([.zero, .zero, .zero, SIMD3<Float>(0, 0.03, 0.0)])
        let unmappedPosAcc = addVec3Accessor([SIMD3<Float>(0.05, 0, 0), .zero, .zero, .zero])

        // Embedded 2x2 PNG image
        let pngData = makeTiny2x2PNGData()
        let imgBV = addBufferView(pngData)

        let json: [String: Any] = [
            "asset": ["version": "2.0", "generator": "GhostlightTest"],
            "scene": 0,
            "scenes": [["nodes": [0, 1]]],
            "nodes": [
                // Node 0: Skinned Avatar Mesh
                ["name": "Wolf3D_Head", "mesh": 0, "skin": 0],
                // Node 1: Chest (joint 0)
                ["name": "mixamorig:Spine2", "translation": [0.0, 0.05, 0.0], "children": [2]],
                // Node 2: Neck (joint 1)
                ["name": "mixamorig:Neck", "translation": [0.0, 0.07, 0.0], "children": [3]],
                // Node 3: Head (joint 2)
                ["name": "mixamorig:Head", "translation": [0.0, 0.08, 0.0], "children": [4]],
                // Node 4: LeftEye (joint 3)
                ["name": "LeftEye", "translation": [0.03, 0.04, 0.05]]
            ],
            "skins": [[
                "name": "AvatarRig",
                "inverseBindMatrices": ibmAcc,
                "joints": [1, 2, 3, 4]
            ]],
            "meshes": [[
                "name": "HeadMesh",
                "extras": [
                    "targetNames": [
                        "eyeBlinkLeft",
                        "jawOpen",
                        "mouthSmileLeft",
                        "browInnerUp_L",
                        "unmappedCustomShape"
                    ]
                ],
                "primitives": [[
                    "attributes": [
                        "POSITION": posAcc,
                        "NORMAL": normAcc,
                        "TEXCOORD_0": uvAcc,
                        "JOINTS_0": jointsAcc,
                        "WEIGHTS_0": weightsAcc
                    ],
                    "indices": idxAcc,
                    "material": 0,
                    "targets": [
                        ["POSITION": blinkPosAcc, "NORMAL": blinkNormAcc],
                        ["POSITION": jawPosAcc, "NORMAL": jawNormAcc],
                        ["POSITION": smilePosAcc],
                        ["POSITION": browPosAcc],
                        ["POSITION": unmappedPosAcc]
                    ]
                ]]
            ]],
            "materials": [[
                "name": "AvatarSkinMat",
                "pbrMetallicRoughness": [
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": ["index": 0],
                    "metallicFactor": 0.05,
                    "roughnessFactor": 0.55
                ]
            ]],
            "textures": [["source": 0]],
            "images": [["bufferView": imgBV, "mimeType": "image/png"]],
            "buffers": [["byteLength": bin.count]],
            "bufferViews": bufferViews,
            "accessors": accessors
        ]

        let glbData = try packGLB(jsonObject: json, binChunk: bin)
        return (glbData, ibms)
    }

    // MARK: - 1. MorphDeltaGPU Byte-Alignment & FP16 Packing

    func testMorphDeltaGPUStructLayoutAndHalfPrecisionRoundTrip() {
        // Must match MSL `struct MorphDeltaGPU` byte-for-byte: 16 bytes, 2-byte aligned, exact field offsets
        XCTAssertEqual(MemoryLayout<MorphDeltaGPU>.size, 16)
        XCTAssertEqual(MemoryLayout<MorphDeltaGPU>.stride, 16)
        XCTAssertEqual(MemoryLayout<MorphDeltaGPU>.alignment, 2)
        XCTAssertEqual(MemoryLayout<MorphDeltaGPU>.offset(of: \.shapeIndex), 0)
        XCTAssertEqual(MemoryLayout<MorphDeltaGPU>.offset(of: \.pad), 2)
        XCTAssertEqual(MemoryLayout<MorphDeltaGPU>.offset(of: \.dPosX), 4)
        XCTAssertEqual(MemoryLayout<MorphDeltaGPU>.offset(of: \.dPosY), 6)
        XCTAssertEqual(MemoryLayout<MorphDeltaGPU>.offset(of: \.dPosZ), 8)
        XCTAssertEqual(MemoryLayout<MorphDeltaGPU>.offset(of: \.dNormX), 10)
        XCTAssertEqual(MemoryLayout<MorphDeltaGPU>.offset(of: \.dNormY), 12)
        XCTAssertEqual(MemoryLayout<MorphDeltaGPU>.offset(of: \.dNormZ), 14)

        let delta = MorphDeltaGPU(
            shapeIndex: UInt16(ARKitBlendShapeIndex.jawOpen.rawValue),
            deltaPosition: SIMD3<Float>(0.0125, -0.025, 0.004),
            deltaNormal: SIMD3<Float>(-0.25, 0.50, 0.125)
        )
        XCTAssertEqual(delta.shapeIndex, UInt16(ARKitBlendShapeIndex.jawOpen.rawValue))
        XCTAssertEqual(delta.deltaPosition.x, 0.0125, accuracy: 2e-4)
        XCTAssertEqual(delta.deltaPosition.y, -0.025, accuracy: 2e-4)
        XCTAssertEqual(delta.deltaPosition.z, 0.004, accuracy: 2e-4)
        XCTAssertEqual(delta.deltaNormal.x, -0.25, accuracy: 5e-4)
        XCTAssertEqual(delta.deltaNormal.y, 0.50, accuracy: 5e-4)
        XCTAssertEqual(delta.deltaNormal.z, 0.125, accuracy: 5e-4)

        // Non-finite floats sanitize cleanly to zero
        XCTAssertEqual(MorphDeltaGPU.floatToHalfBits(.nan), 0)
        XCTAssertEqual(MorphDeltaGPU.floatToHalfBits(.infinity), 0)
        XCTAssertEqual(MorphDeltaGPU.floatToHalfBits(-.infinity), 0)
    }

    // MARK: - 2. Synthetic GLB Importer Verification (Vertices, Skins, IBMs, Morph Targets, Embedded PNG)

    func testGLBAvatarImporterParsesSyntheticGLBWithSkinMorphsAndTexture() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        // Verify GLBAvatarImporter is registered in AssetImporterRegistry.shared
        XCTAssertTrue(AssetImporterRegistry.shared.supportedExtensions.contains("glb"))
        XCTAssertTrue(AssetImporterRegistry.shared.supportedExtensions.contains("gltf"))

        let (glbData, expectedIBMs) = try buildSyntheticRiggedAvatarGLB()

        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("SyntheticAvatar-\(UUID().uuidString).glb")
        defer { try? FileManager.default.removeItem(at: tempURL) }
        try glbData.write(to: tempURL)

        // Load directly via loadRiggedAvatar
        let loaded = try GLBAvatarImporter.loadRiggedAvatar(from: tempURL, device: device)
        XCTAssertEqual(loaded.totalTriangles, 2)
        XCTAssertEqual(loaded.parts.count, 1)
        XCTAssertEqual(loaded.skeletons.count, 1)
        XCTAssertEqual(loaded.matchedMorphChannels, 4, "4 of 5 targets match ARKit-52 including browInnerUp_L")

        // Verify skeleton hierarchy, semantic joint auto-detection, and inverse bind matrices
        let skel = try XCTUnwrap(loaded.primarySkeleton)
        XCTAssertEqual(skel.jointCount, 4)
        XCTAssertEqual(skel.parentIndices, [-1, 0, 1, 2])
        XCTAssertEqual(skel.chestIndex, 0)
        XCTAssertEqual(skel.neckIndex, 1)
        XCTAssertEqual(skel.headIndex, 2)
        XCTAssertEqual(skel.leftEyeIndex, 3)

        for j in 0..<4 {
            let actualT = skel.inverseBindMatrices[j].columns.3
            let expectedT = expectedIBMs[j].columns.3
            XCTAssertEqual(actualT.x, expectedT.x, accuracy: 1e-5)
            XCTAssertEqual(actualT.y, expectedT.y, accuracy: 1e-5)
            XCTAssertEqual(actualT.z, expectedT.z, accuracy: 1e-5)
        }

        // Verify mesh vertices, skin buffer, embedded 2x2 PNG texture, and sparse FP16 MorphTargetSet
        let part = try XCTUnwrap(loaded.parts.first)
        let mesh = try XCTUnwrap(part.node.mesh)
        XCTAssertEqual(mesh.vertexCount, 4)
        XCTAssertNotNil(mesh.skinBuffer)

        let submesh = try XCTUnwrap(mesh.submeshes.first)
        XCTAssertEqual(submesh.indexCount, 6)
        let albedoTex = try XCTUnwrap(submesh.material.albedoTexture, "Embedded 2x2 PNG texture should decode into MTLTexture")
        XCTAssertEqual(albedoTex.width, 2)
        XCTAssertEqual(albedoTex.height, 2)
        XCTAssertEqual(albedoTex.pixelFormat, .rgba8Unorm_srgb)

        let morphSet = try XCTUnwrap(mesh.morphTargetSet)
        XCTAssertEqual(morphSet.vertexCount, 4)
        XCTAssertEqual(morphSet.matchedChannelCount, 4)
        XCTAssertEqual(morphSet.arkitChannelMap, [
            ARKitBlendShapeIndex.eyeBlinkLeft.rawValue,
            ARKitBlendShapeIndex.jawOpen.rawValue,
            ARKitBlendShapeIndex.mouthSmileLeft.rawValue,
            ARKitBlendShapeIndex.browInnerUp.rawValue,
            -1
        ])
        // Expected 5 sparse non-zero vertex deltas total:
        // v0: jawOpen; v1: jawOpen + mouthSmileLeft; v2: eyeBlinkLeft; v3: browInnerUp
        XCTAssertEqual(morphSet.deltaCount, 5)
        let offsetsPtr = morphSet.vertexDeltaOffsets.contents().assumingMemoryBound(to: UInt32.self)
        XCTAssertEqual([offsetsPtr[0], offsetsPtr[1], offsetsPtr[2], offsetsPtr[3], offsetsPtr[4]], [0, 1, 3, 4, 5])

        // Also verify generic AssetImporterRegistry async path succeeds
        let imported = try await AssetImporterRegistry.shared.importAsset(url: tempURL, device: device)
        XCTAssertEqual(imported.upAxis, .yUp)
        XCTAssertEqual(imported.triangleCount, 2)
    }

    func testDracoCompressedGLBThrowsClearUserFriendlyError() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        let dracoJSON: [String: Any] = [
            "asset": ["version": "2.0"],
            "extensionsRequired": ["KHR_draco_mesh_compression"],
            "extensionsUsed": ["KHR_draco_mesh_compression"],
            "meshes": []
        ]
        let dracoGLB = try packGLB(jsonObject: dracoJSON, binChunk: Data())

        XCTAssertThrowsError(try GLBAvatarImporter.loadRiggedAvatar(
            from: dracoGLB,
            baseURL: nil,
            name: "DracoTest",
            device: device
        )) { error in
            let desc = error.localizedDescription.lowercased()
            XCTAssertTrue(desc.contains("draco"), "Error should mention Draco compression: \(desc)")
            XCTAssertTrue(desc.contains("uncompressed"), "Error should instruct user to export uncompressed .glb: \(desc)")
        }
    }

    // MARK: - 3. HoloMirrorContent Staging Bounds, Live Tracking Response & Hot-Swap

    @MainActor
    func testHoloMirrorContentCreaseHorizonBoundsTrackingAndHotSwap() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        let geometry = FoldedStageGeometry()
        let content = HoloMirrorContent()
        content.rebuildGeometryIfNeeded(device: device, geometry: geometry)

        XCTAssertEqual(content.id, "holo-mirror")
        XCTAssertEqual(content.activeAvatarName, "Holo Bust")
        XCTAssertFalse(content.hasCustomAvatar)
        XCTAssertEqual(content.jointCount, 6)
        XCTAssertGreaterThanOrEqual(content.morphTargetCount, 25)

        // Verify crease-horizon-safe bust bounds:
        // Lower chest dissolves across y ∈ [4 mm, 14 mm], crown rises to ~64 mm, safely clear of crease (z > 0)
        let bounds = try XCTUnwrap(content.bustWorldBounds)
        XCTAssertEqual(bounds.min.y, HoloMirrorContent.bustBaseYMeters, accuracy: 0.0015)
        XCTAssertEqual(bounds.max.y, HoloMirrorContent.bustCrownYMeters, accuracy: 0.0020)
        XCTAssertGreaterThan(bounds.min.z, 0.004, "Bust must stay clear of the z=0 physical crease")
        XCTAssertLessThan(bounds.max.z, geometry.floorDepthMeters - 0.010, "Bust must stay clear of front bezel")
        XCTAssertGreaterThan(bounds.max.y - bounds.min.y, 0.050, "Bust should span full ~60 mm heroic height")

        // Verify neutral vs live animated tracking frame mutates blendshapeWeights & jointMatrices cleanly
        func collectAvatarNodes(_ node: StageNode, out: inout [StageNode]) {
            if node.passTag == .avatarTransmission, node.mesh != nil {
                out.append(node)
            }
            for c in node.children { collectAvatarNodes(c, out: &out) }
        }

        var avatarNodes: [StageNode] = []
        collectAvatarNodes(content.rootNode, out: &avatarNodes)
        XCTAssertEqual(avatarNodes.count, 4, "Built-in bust has skin, left eye, right eye, and oral cavity/teeth")

        let skinNode = try XCTUnwrap(avatarNodes.first { $0.mesh?.morphTargetSet != nil })
        let restJoints = try XCTUnwrap(skinNode.jointMatrices)
        XCTAssertEqual(restJoints.count, 6)

        var frame = AvatarTrackingFrame.neutral
        frame.isTracked = true
        frame.source = .arkitTrueDepth
        frame.trackingConfidence = 0.96
        frame.headRotation = simd_quatf(angle: 0.32, axis: SIMD3<Float>(0, 1, 0))
            * simd_quatf(angle: -0.14, axis: SIMD3<Float>(1, 0, 0))
        frame.leftEyePitchYaw = SIMD2<Float>(0.08, -0.15)
        frame.rightEyePitchYaw = SIMD2<Float>(0.08, -0.15)
        frame[.jawOpen] = 0.78
        frame[.eyeBlinkLeft] = 0.92
        frame[.mouthSmileLeft] = 0.65

        content.applyTrackingFrame(frame, eyeStagePos: SIMD3<Float>(0.02, 0.23, 0.40), time: 1.5)

        let updatedWeights = try XCTUnwrap(skinNode.blendshapeWeights)
        XCTAssertEqual(updatedWeights.count, 52)
        // Default Mirror mode (`isMirrored == true`) swaps L<->R blendshapes like a live Animoji mirror
        XCTAssertTrue(content.isMirrored)
        XCTAssertEqual(updatedWeights[ARKitBlendShapeIndex.jawOpen.rawValue], 0.78, accuracy: 1e-4)
        XCTAssertEqual(updatedWeights[ARKitBlendShapeIndex.eyeBlinkRight.rawValue], 0.92, accuracy: 1e-4)
        XCTAssertEqual(updatedWeights[ARKitBlendShapeIndex.mouthSmileRight.rawValue], 0.65, accuracy: 1e-4)
        XCTAssertEqual(updatedWeights[ARKitBlendShapeIndex.eyeBlinkLeft.rawValue], 0.0, accuracy: 1e-4)

        // Disabling mirror mode maps channels anatomically 1:1
        content.isMirrored = false
        content.applyTrackingFrame(frame, eyeStagePos: SIMD3<Float>(0.02, 0.23, 0.40), time: 1.6)
        let unmirroredWeights = try XCTUnwrap(skinNode.blendshapeWeights)
        XCTAssertEqual(unmirroredWeights[ARKitBlendShapeIndex.eyeBlinkLeft.rawValue], 0.92, accuracy: 1e-4)
        XCTAssertEqual(unmirroredWeights[ARKitBlendShapeIndex.mouthSmileLeft.rawValue], 0.65, accuracy: 1e-4)
        content.isMirrored = true
        content.applyTrackingFrame(frame, eyeStagePos: SIMD3<Float>(0.02, 0.23, 0.40), time: 1.7)

        let animatedJoints = try XCTUnwrap(skinNode.jointMatrices)
        XCTAssertEqual(animatedJoints.count, 6)
        // Head joint (index 2) and Jaw joint (index 3) must diverge meaningfully from rest pose
        let headDiff = simd_length(animatedJoints[2].columns.0 - restJoints[2].columns.0)
            + simd_length(animatedJoints[2].columns.2 - restJoints[2].columns.2)
        XCTAssertGreaterThan(headDiff, 0.10, "Head joint matrix must rotate in response to headRotation")
        let jawDiff = simd_length(animatedJoints[3].columns.1 - restJoints[3].columns.1)
        XCTAssertGreaterThan(jawDiff, 0.10, "Jaw joint matrix must hinge open in response to jawOpen")

        // Verify custom `.glb` hot-swap + reset back to built-in bust
        let (glbData, _) = try buildSyntheticRiggedAvatarGLB()
        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("MirrorHotSwap-\(UUID().uuidString).glb")
        defer { try? FileManager.default.removeItem(at: tempURL) }
        try glbData.write(to: tempURL)

        try content.loadCustomAvatar(from: tempURL, device: device)
        XCTAssertTrue(content.hasCustomAvatar)
        XCTAssertEqual(content.jointCount, 4)
        XCTAssertEqual(content.morphTargetCount, 4)

        content.resetToBuiltInBust()
        XCTAssertFalse(content.hasCustomAvatar)
        XCTAssertEqual(content.activeAvatarName, "Holo Bust")
        XCTAssertEqual(content.jointCount, 6)
    }

    // MARK: - 4. StageRenderer Pass 0 GPU Compute Morph + DQS Skinning & >64-Joint Palette Test

    @MainActor
    func testStageRendererPass0ComputeDeformationMorphAndDQSSkinning() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        let renderer = try StageRenderer(device: device)

        // Build a 1-triangle mesh with 128-joint skeleton (>64 joints exceeds Metal's 4 KB setVertexBytes cap!)
        // Vertex 0 is weighted 100% to joint 120 and has a jawOpen morph delta of (0, -0.05, 0.02)
        let baseVerts: [StageVertex] = [
            StageVertex(position: SIMD3<Float>(0.10, 0.20, 0.00), normal: SIMD3<Float>(0, 0, 1), tangent: SIMD4<Float>(1, 0, 0, 1)),
            StageVertex(position: SIMD3<Float>(0.20, 0.20, 0.00), normal: SIMD3<Float>(0, 0, 1), tangent: SIMD4<Float>(1, 0, 0, 1)),
            StageVertex(position: SIMD3<Float>(0.10, 0.30, 0.00), normal: SIMD3<Float>(0, 0, 1), tangent: SIMD4<Float>(1, 0, 0, 1))
        ]
        let indices: [UInt32] = [0, 1, 2]
        let skinVerts: [SkinVertex] = [
            SkinVertex(jointIndices: SIMD4<UInt16>(120, 0, 0, 0), jointWeights: SIMD4<Float>(1, 0, 0, 0)),
            SkinVertex(jointIndices: SIMD4<UInt16>(0, 0, 0, 0), jointWeights: SIMD4<Float>(1, 0, 0, 0)),
            SkinVertex(jointIndices: SIMD4<UInt16>(0, 0, 0, 0), jointWeights: SIMD4<Float>(1, 0, 0, 0))
        ]

        let vBuf = try XCTUnwrap(baseVerts.withUnsafeBytes {
            device.makeBuffer(bytes: $0.baseAddress!, length: baseVerts.count * MemoryLayout<StageVertex>.stride, options: .storageModeShared)
        })
        let iBuf = try XCTUnwrap(indices.withUnsafeBytes {
            device.makeBuffer(bytes: $0.baseAddress!, length: indices.count * MemoryLayout<UInt32>.stride, options: .storageModeShared)
        })
        let sBuf = try XCTUnwrap(skinVerts.withUnsafeBytes {
            device.makeBuffer(bytes: $0.baseAddress!, length: skinVerts.count * MemoryLayout<SkinVertex>.stride, options: .storageModeShared)
        })

        let morphDeltaPos = SIMD3<Float>(0.0, -0.05, 0.02)
        let morphSet = try XCTUnwrap(MorphTargetSet.build(
            device: device,
            vertexCount: 3,
            targets: [
                MorphTargetSet.TargetInput(
                    arkitChannel: ARKitBlendShapeIndex.jawOpen.rawValue,
                    positionDeltas: [morphDeltaPos, .zero, .zero],
                    normalDeltas: [.zero, .zero, .zero]
                )
            ],
            arkitChannelMap: [ARKitBlendShapeIndex.jawOpen.rawValue]
        ))

        let mesh = StageMesh(
            vertexBuffer: vBuf,
            vertexCount: 3,
            skinBuffer: sBuf,
            morphTargetSet: morphSet,
            deformedVertexBuffer: nil,
            submeshes: [StageSubmesh(indexBuffer: iBuf, indexCount: 3)],
            localBoundsMin: SIMD3<Float>(0.1, 0.2, 0.0),
            localBoundsMax: SIMD3<Float>(0.2, 0.3, 0.0)
        )

        // 128-joint palette: joint 120 applies +90° rotation around +Y plus translation (0.05, 0.0, 0.0)
        var palette = [simd_float4x4](repeating: matrix_identity_float4x4, count: 128)
        let rotY90 = simd_quatf(angle: Float.pi * 0.5, axis: SIMD3<Float>(0, 1, 0))
        var j120 = simd_float4x4(rotY90)
        j120.columns.3 = SIMD4<Float>(0.05, 0.0, 0.0, 1.0)
        palette[120] = j120

        var weights = [Float](repeating: 0.0, count: 52)
        weights[ARKitBlendShapeIndex.jawOpen.rawValue] = 1.0

        let node = StageNode(
            name: "Rig128DeformTest",
            mesh: mesh,
            passTag: .avatarTransmission,
            jointMatrices: palette,
            blendshapeWeights: weights,
            avatarSortGroupID: 1
        )

        let ran = renderer.runDeformationPassNow(for: node)
        XCTAssertTrue(ran, "Pass 0 GPU compute deformation must complete cleanly for 128-joint + morph mesh")

        let deformedBuf = try XCTUnwrap(mesh.deformedVertexBuffer)
        let outPtr = deformedBuf.contents().assumingMemoryBound(to: StageVertex.self)

        // Expected vertex 0: morphed = (0.10, 0.15, 0.02), rotated +90° around Y => (0.02, 0.15, -0.10), + (0.05, 0, 0) => (0.07, 0.15, -0.10)
        let v0 = outPtr[0]
        XCTAssertEqual(v0.position.x, 0.07, accuracy: 2e-3)
        XCTAssertEqual(v0.position.y, 0.15, accuracy: 2e-3)
        XCTAssertEqual(v0.position.z, -0.10, accuracy: 2e-3)

        // Expected normal 0: (0, 0, 1) rotated +90° around Y => (+1, 0, 0), unit length & orthogonal to tangent
        let n0 = v0.normal3
        let t0 = SIMD3<Float>(v0.tangent.x, v0.tangent.y, v0.tangent.z)
        XCTAssertEqual(n0.x, 1.0, accuracy: 2e-3)
        XCTAssertEqual(n0.y, 0.0, accuracy: 2e-3)
        XCTAssertEqual(n0.z, 0.0, accuracy: 2e-3)
        XCTAssertEqual(simd_length(n0), 1.0, accuracy: 1e-3)
        XCTAssertEqual(simd_dot(n0, t0), 0.0, accuracy: 1e-3)

        // Also run Pass 0 across the full procedural HoloMirrorContent bust with live tracking applied
        let mirror = HoloMirrorContent()
        mirror.rebuildGeometryIfNeeded(device: device, geometry: FoldedStageGeometry())
        var exprFrame = AvatarTrackingFrame.neutral
        exprFrame.isTracked = true
        exprFrame.headRotation = simd_quatf(angle: 0.25, axis: SIMD3<Float>(0, 1, 0))
        exprFrame[.jawOpen] = 0.85
        exprFrame[.mouthSmileLeft] = 0.80
        mirror.applyTrackingFrame(exprFrame, eyeStagePos: SIMD3<Float>(0, 0.23, 0.42), time: 0.5)

        XCTAssertTrue(renderer.runDeformationPassNow(for: mirror.rootNode))

        // Verify every vertex in the bust's deformedVertexBuffer is strictly finite and visibly deformed from base
        func findSkinMesh(_ node: StageNode) -> StageMesh? {
            if let m = node.mesh, m.morphTargetSet != nil { return m }
            for c in node.children {
                if let found = findSkinMesh(c) { return found }
            }
            return nil
        }

        let bustMesh = try XCTUnwrap(findSkinMesh(mirror.rootNode))
        let bustBasePtr = bustMesh.vertexBuffer.contents().assumingMemoryBound(to: StageVertex.self)
        let bustDefPtr = try XCTUnwrap(bustMesh.deformedVertexBuffer).contents().assumingMemoryBound(to: StageVertex.self)

        var maxDisplacement: Float = 0.0
        for i in 0..<bustMesh.vertexCount {
            let p = bustDefPtr[i].position3
            let n = bustDefPtr[i].normal3
            XCTAssertTrue(p.x.isFinite && p.y.isFinite && p.z.isFinite, "Deformed vertex \(i) position must be finite")
            XCTAssertTrue(n.x.isFinite && n.y.isFinite && n.z.isFinite, "Deformed vertex \(i) normal must be finite")
            maxDisplacement = max(maxDisplacement, simd_length(p - bustBasePtr[i].position3))
        }
        XCTAssertGreaterThan(maxDisplacement, 0.002, "Pass 0 morph + DQS must visibly deform the sculpted bust")
    }

    // MARK: - 5. AppState Mirror Mode, Live/Demo Routing, Neutral Calibration & GLB Persistence

    @MainActor
    func testAppStateMirrorModeWiringCalibrationAndGLBPersistence() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        // Verify supported3DAssetTypes includes .glb, .gltf, and .bin
        let supportedTypes = GhostlightRootView.supported3DAssetTypes
        for ext in ["glb", "gltf", "bin"] {
            if let ut = UTType(filenameExtension: ext) {
                XCTAssertTrue(supportedTypes.contains(ut), "supported3DAssetTypes must include .\(ext)")
            }
        }

        let fm = FileManager.default
        let tempRoot = fm.temporaryDirectory.appendingPathComponent("HoloMirrorAppStateTest-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tempRoot) }
        try fm.createDirectory(at: tempRoot, withIntermediateDirectories: true)

        let mirrorDir = tempRoot.appendingPathComponent("MirrorAvatars", isDirectory: true)
        let assetLibDir = tempRoot.appendingPathComponent("AssetLibrary", isDirectory: true)

        let appState = AppState(mirrorAvatarsDirectory: mirrorDir)
        appState.adjustTurntable(deltaRadians: 0.75)
        appState.isAutoRotateEnabled = true
        appState.look = .solid

        // Switching to .mirror disables auto-rotate, faces bust forward, prefers .hologram, and activates HoloMirrorContent
        appState.setStageMode(.mirror)
        XCTAssertEqual(appState.activeContent.id, "holo-mirror")
        XCTAssertFalse(appState.isAutoRotateEnabled)
        XCTAssertEqual(appState.turntableAngle, 0.0, accuracy: 1e-6)
        XCTAssertEqual(appState.liveTurntableAngle, 0.0, accuracy: 1e-6)
        XCTAssertEqual(appState.look, .hologram)

        // User can still toggle between .solid and .hologram while in Mirror mode
        appState.toggleLook()
        XCTAssertEqual(appState.look, .solid)
        appState.toggleLook()
        XCTAssertEqual(appState.look, .hologram)

        // Build procedural bust geometry and verify Demo fallback runs immediately in Simulator
        appState.holoMirrorContent.rebuildGeometryIfNeeded(device: device, geometry: appState.stageGeometry)
        appState.stepMirrorTracking(
            eyeStagePos: SIMD3<Float>(0.0, 0.23, 0.42),
            presentationTimestamp: 2.0,
            animationTime: 2.0
        )
        XCTAssertEqual(appState.mirrorTrackingSource, .demoProcedural)
        XCTAssertEqual(appState.mirrorAvatarName, "Holo Bust")
        XCTAssertFalse(appState.mirrorHasCustomAvatar)
        XCTAssertEqual(appState.mirrorJointCount, 6)
        XCTAssertGreaterThanOrEqual(appState.mirrorMorphTargetCount, 25)

        // Verify live injected frame + 1-second neutral calibration end-to-end
        var liveFrame = AvatarTrackingFrame.neutral
        liveFrame.timestamp = 10.0
        liveFrame.isTracked = true
        liveFrame.source = .arkitTrueDepth
        liveFrame.trackingConfidence = 0.98
        liveFrame[.mouthSmileLeft] = 0.30
        appState.arkitEyeProvider.setAvatarTrackingFrameForTesting(liveFrame)

        appState.stepMirrorTracking(
            eyeStagePos: SIMD3<Float>(0.0, 0.23, 0.42),
            presentationTimestamp: 10.0,
            animationTime: 10.0
        )
        XCTAssertEqual(appState.mirrorTrackingSource, .arkitTrueDepth)

        appState.calibrateMirrorNeutral()
        XCTAssertTrue(appState.isCalibratingMirrorNeutral)
        for step in 1...65 {
            var sample = liveFrame
            sample.timestamp = 10.0 + Double(step) * 0.02
            appState.arkitEyeProvider.setAvatarTrackingFrameForTesting(sample)
            appState.stepMirrorTracking(
                eyeStagePos: SIMD3<Float>(0.0, 0.23, 0.42),
                presentationTimestamp: sample.timestamp,
                animationTime: Float(sample.timestamp)
            )
        }
        XCTAssertFalse(appState.isCalibratingMirrorNeutral)
        XCTAssertTrue(appState.hasMirrorNeutralCalibration)
        appState.resetMirrorNeutralCalibration()
        XCTAssertFalse(appState.hasMirrorNeutralCalibration)
        appState.arkitEyeProvider.setAvatarTrackingFrameForTesting(nil)

        // Import synthetic .glb avatar -> persists under MirrorAvatars/ & updates published metadata
        let (glbData, _) = try buildSyntheticRiggedAvatarGLB()
        let glbURL = tempRoot.appendingPathComponent("TestEmperor.glb")
        try glbData.write(to: glbURL)

        try await appState.loadAndInstallMirrorAvatar(from: [glbURL])
        XCTAssertEqual(appState.stageMode, .mirror)
        XCTAssertTrue(appState.mirrorHasCustomAvatar)
        XCTAssertEqual(appState.mirrorAvatarName, "TestEmperor")
        XCTAssertEqual(appState.mirrorJointCount, 4)
        XCTAssertEqual(appState.mirrorMorphTargetCount, 4)
        XCTAssertTrue(fm.fileExists(atPath: mirrorDir.appendingPathComponent("active.json").path))

        // Also verify ImportedAssetLibrary imports .glb cleanly in Assets mode
        let assetLibrary = ImportedAssetLibrary(storageDirectory: assetLibDir)
        let assetRecord = try await assetLibrary.importFile(at: glbURL, device: device)
        XCTAssertEqual(assetRecord.fileExtension, "glb")
        XCTAssertEqual(assetRecord.triangleCount, 2)

        // Delete source .glb, create a fresh AppState pointing to mirrorDir, and verify persisted avatar restores
        try fm.removeItem(at: glbURL)
        let relaunchedState = AppState(mirrorAvatarsDirectory: mirrorDir)
        for _ in 0..<40 where !relaunchedState.mirrorHasCustomAvatar {
            try await Task.sleep(nanoseconds: 25_000_000)
        }
        XCTAssertTrue(relaunchedState.mirrorHasCustomAvatar, "Persisted Mirror .glb avatar must restore across launches")
        XCTAssertEqual(relaunchedState.mirrorAvatarName, "TestEmperor")

        // Reset to built-in bust clears custom avatar & removes persisted manifest
        relaunchedState.resetMirrorToBuiltInBust()
        XCTAssertFalse(relaunchedState.mirrorHasCustomAvatar)
        XCTAssertEqual(relaunchedState.mirrorAvatarName, "Holo Bust")
        XCTAssertFalse(fm.fileExists(atPath: mirrorDir.appendingPathComponent("active.json").path))
    }

    // MARK: - 6. Regression Tests: Eye Pitch Sign, Mirror Policy, Crease Horizon, Mouth Aperture & Breath Phase

    @MainActor
    func testEyePitchUpLooksUpAndMirrorPolicyReflectsYawAndEyes() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        let content = HoloMirrorContent()
        content.rebuildGeometryIfNeeded(device: device, geometry: FoldedStageGeometry())

        func findNode(named target: String, in node: StageNode) -> StageNode? {
            if node.name == target { return node }
            for c in node.children {
                if let found = findNode(named: target, in: c) { return found }
            }
            return nil
        }

        let leftEyeNode = try XCTUnwrap(findNode(named: "BustLeftEyeball", in: content.rootNode))
        let eyeAhead = SIMD3<Float>(0.0, 0.0468, 0.42)

        // +pitch = looking UP (upstream ARKit/Vision/Demo convention) -> eye bone forward (+Z) must tilt toward +Y!
        var lookUpFrame = AvatarTrackingFrame.neutral
        lookUpFrame.isTracked = true
        lookUpFrame.leftEyePitchYaw = SIMD2<Float>(0.30, 0.0)
        lookUpFrame.rightEyePitchYaw = SIMD2<Float>(0.30, 0.0)
        content.applyTrackingFrame(lookUpFrame, eyeStagePos: eyeAhead, time: 0.5)

        let upJoints = try XCTUnwrap(leftEyeNode.jointMatrices)
        let leftEyeUpFwd = SIMD3<Float>(upJoints[4].columns.2.x, upJoints[4].columns.2.y, upJoints[4].columns.2.z)
        let rightEyeUpFwd = SIMD3<Float>(upJoints[5].columns.2.x, upJoints[5].columns.2.y, upJoints[5].columns.2.z)
        XCTAssertGreaterThan(leftEyeUpFwd.y, 0.18, "+pitch gaze must tilt left eye bone forward toward +Y (up)")
        XCTAssertGreaterThan(rightEyeUpFwd.y, 0.18, "+pitch gaze must tilt right eye bone forward toward +Y (up)")

        // -pitch = looking DOWN -> eye bone forward (+Z) must tilt toward -Y!
        var lookDownFrame = AvatarTrackingFrame.neutral
        lookDownFrame.isTracked = true
        lookDownFrame.leftEyePitchYaw = SIMD2<Float>(-0.30, 0.0)
        lookDownFrame.rightEyePitchYaw = SIMD2<Float>(-0.30, 0.0)
        content.applyTrackingFrame(lookDownFrame, eyeStagePos: eyeAhead, time: 0.6)

        let downJoints = try XCTUnwrap(leftEyeNode.jointMatrices)
        let leftEyeDownFwd = SIMD3<Float>(downJoints[4].columns.2.x, downJoints[4].columns.2.y, downJoints[4].columns.2.z)
        XCTAssertLessThan(leftEyeDownFwd.y, -0.18, "-pitch gaze must tilt eye bone forward toward -Y (down)")

        // Mirror policy: positive ARKit yaw (user turning toward screen-left) must rotate mirrored avatar nose toward -X (screen-left)
        var turnLeftFrame = AvatarTrackingFrame.neutral
        turnLeftFrame.isTracked = true
        turnLeftFrame.headRotation = simd_quatf(angle: 0.35, axis: SIMD3<Float>(0, 1, 0))
        content.isMirrored = true
        content.applyTrackingFrame(turnLeftFrame, eyeStagePos: eyeAhead, time: 0.7)
        let mirroredHeadFwd = try XCTUnwrap(leftEyeNode.jointMatrices)[2].columns.2
        XCTAssertLessThan(mirroredHeadFwd.x, -0.15, "Mirrored head must turn toward screen-left (-X) on +yaw")

        content.isMirrored = false
        content.applyTrackingFrame(turnLeftFrame, eyeStagePos: eyeAhead, time: 0.8)
        let unmirroredHeadFwd = try XCTUnwrap(leftEyeNode.jointMatrices)[2].columns.2
        XCTAssertGreaterThan(unmirroredHeadFwd.x, 0.15, "Unmirrored head must turn toward +X on +yaw")
    }

    @MainActor
    func testCreaseHorizonClearanceAcrossAllScalesAndFullNodDown() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        let geometry = FoldedStageGeometry()
        let content = HoloMirrorContent()
        let eyePos = SIMD3<Float>(0.0, 0.23, 0.42)
        // Crease horizon ray from neutral eye (0, 0.23, 0.42) through crease (0, 0, 0): y = (0.23 / 0.42) * z ≈ 0.5476 * z
        let horizonSlope: Float = eyePos.y / eyePos.z

        // Local chin landmark on built-in bust (y = 27.8 mm, z = 12.4 mm)
        let chinLocal = SIMD4<Float>(0.0, 0.0278, 0.0124, 1.0)

        func findHeadSkinNode(in node: StageNode) -> StageNode? {
            if node.name == "BustHeadAndShoulders" { return node }
            for c in node.children {
                if let f = findHeadSkinNode(in: c) { return f }
            }
            return nil
        }

        func worldTransform(of target: StageNode, from node: StageNode, parent: simd_float4x4 = matrix_identity_float4x4) -> simd_float4x4? {
            let cur = parent * node.localTransform
            if node === target { return cur }
            for c in node.children {
                if let found = worldTransform(of: target, from: c, parent: cur) {
                    return found
                }
            }
            return nil
        }

        for scale: Float in [0.55, 0.80, 1.00, 1.45] {
            content.stageScale = scale
            content.rebuildGeometryIfNeeded(device: device, geometry: geometry)

            // Apply full downward nod (+30° Rx pitch) and max downward translation sway (-2.5 mm clamp)
            var nodFrame = AvatarTrackingFrame.neutral
            nodFrame.isTracked = true
            nodFrame.headRotation = simd_quatf(angle: 0.52, axis: SIMD3<Float>(1, 0, 0))
            nodFrame.headTranslationMeters = SIMD3<Float>(0.0, -0.10, 0.0)
            content.applyTrackingFrame(nodFrame, eyeStagePos: eyePos, time: 1.0)

            let skinNode = try XCTUnwrap(findHeadSkinNode(in: content.rootNode))
            let headJointMat = try XCTUnwrap(skinNode.jointMatrices)[2]
            let skinWorldMat = try XCTUnwrap(worldTransform(of: skinNode, from: content.rootNode))
            let chinWorld = skinWorldMat * (headJointMat * chinLocal)

            let horizonY = horizonSlope * chinWorld.z
            XCTAssertGreaterThan(
                chinWorld.y,
                horizonY,
                "At scale=\(scale) with -30° nod & -2.5mm sway, chin y=\(chinWorld.y) must stay strictly above crease horizon \(horizonY)"
            )
        }
    }

    @MainActor
    func testProceduralBustWatertightClosedMouthSplitSeamLipSealGatingAndBreathPhase() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        let content = HoloMirrorContent()
        content.rebuildGeometryIfNeeded(device: device, geometry: FoldedStageGeometry())

        func findNode(named target: String, in node: StageNode) -> StageNode? {
            if node.name == target { return node }
            for c in node.children {
                if let found = findNode(named: target, in: c) { return found }
            }
            return nil
        }

        let skinNode = try XCTUnwrap(findNode(named: "BustHeadAndShoulders", in: content.rootNode))
        let skinMesh = try XCTUnwrap(skinNode.mesh)
        let sub = try XCTUnwrap(skinMesh.submeshes.first)
        let vPtr = skinMesh.vertexBuffer.contents().assumingMemoryBound(to: StageVertex.self)
        let sPtr = try XCTUnwrap(skinMesh.skinBuffer).contents().assumingMemoryBound(to: SkinVertex.self)
        let iPtr = sub.indexBuffer.contents().assumingMemoryBound(to: UInt32.self)

        // (a) Verify watertight split-seam closed mouth at rest (jawOpen == 0.0):
        //     Identify coincident upper-lip seam (0% jaw) & lower-lip seam (>=50% jaw) pairs across mouth center.
        var upperSeamIndices: [Int] = []
        var lowerSeamIndices: [Int] = []
        var minClosedLipZ: Float = .greatestFiniteMagnitude

        for idx in 0..<skinMesh.vertexCount {
            let p = vPtr[idx].position3
            guard p.z > 0.008 && abs(p.x) < 0.0025 && abs(p.y - 0.0342) < 0.00015 else { continue }
            minClosedLipZ = min(minClosedLipZ, p.z)
            let sv = sPtr[idx]
            // Procedural bust skin layout: (chest=0, neck=1, head=2, jaw=3) -> jaw weight is sv.jointWeights.w
            if sv.jointWeights.w > 0.5 {
                lowerSeamIndices.append(idx)
            } else if sv.jointWeights.w < 0.01 && sv.jointWeights.z > 0.8 {
                upperSeamIndices.append(idx)
            }
        }

        XCTAssertGreaterThanOrEqual(upperSeamIndices.count, 3, "Expected >=3 upper-lip split-seam vertices across mouth center")
        XCTAssertEqual(upperSeamIndices.count, lowerSeamIndices.count, "Upper and lower lip split-seam counts must match")

        var matchedPairs: [(upper: Int, lower: Int)] = []
        var maxRestVerticalGap: Float = 0.0
        for uIdx in upperSeamIndices {
            let up = vPtr[uIdx].position3
            let closestLower = try XCTUnwrap(lowerSeamIndices.min {
                simd_distance(up, vPtr[$0].position3) < simd_distance(up, vPtr[$1].position3)
            })
            let lp = vPtr[closestLower].position3
            maxRestVerticalGap = max(maxRestVerticalGap, abs(up.y - lp.y))
            XCTAssertLessThan(simd_distance(up, lp), 0.0001, "Coincident split-seam lips must meet cleanly at rest")
            matchedPairs.append((upper: uIdx, lower: closestLower))
        }
        XCTAssertLessThan(maxRestVerticalGap, 0.0001, "Closed mouth rest vertical gap must be < 0.1 mm (watertight)")

        // Verify NO triangle bridges upper-lip seam directly to lower-lip seam inside the mouth split
        let upperSet = Set(upperSeamIndices)
        let lowerSet = Set(lowerSeamIndices)
        var bridgingTriangles = 0
        for t in stride(from: 0, to: sub.indexCount, by: 3) {
            let tri = [Int(iPtr[t]), Int(iPtr[t + 1]), Int(iPtr[t + 2])]
            let touchesUpper = tri.contains { upperSet.contains($0) }
            let touchesLower = tri.contains { lowerSet.contains($0) }
            if touchesUpper && touchesLower {
                bridgingTriangles += 1
            }
        }
        XCTAssertEqual(bridgingTriangles, 0, "Split mouth seam must not have triangles bridging upper-lip to lower-lip inside mouth width")

        // Verify oral cavity & teeth sit strictly behind closed lips at rest and couple to Jaw joint (3)
        let mouthNode = try XCTUnwrap(findNode(named: "BustOralCavityAndTeeth", in: content.rootNode))
        let mouthMesh = try XCTUnwrap(mouthNode.mesh)
        XCTAssertLessThan(
            mouthMesh.localBoundsMax.z,
            minClosedLipZ - 0.0010,
            "Teeth arches (maxZ=\(mouthMesh.localBoundsMax.z)) must sit strictly behind closed lip seam (z=\(minClosedLipZ))"
        )
        XCTAssertLessThan(mouthMesh.localBoundsMin.y, 0.0295, "Oral cavity must extend low enough to avoid gap at jawOpen=1")
        let mouthSkinPtr = try XCTUnwrap(mouthMesh.skinBuffer).contents().assumingMemoryBound(to: SkinVertex.self)
        var hasJawWeightedCavityVertex = false
        for i in 0..<mouthMesh.vertexCount {
            let sv = mouthSkinPtr[i]
            if (sv.jointIndices.x == 3 && sv.jointWeights.x > 0.5) || (sv.jointIndices.y == 3 && sv.jointWeights.y > 0.5) {
                hasJawWeightedCavityVertex = true
                break
            }
        }
        XCTAssertTrue(hasJawWeightedCavityVertex, "Lower oral cavity / lower teeth must be weighted to Jaw joint")

        // (b) Verify jawOpen == 1.0 parts the split-seam by >= 2.0 mm in Pass 0 GPU compute deformation
        //     without pulling the coincident upper-lip seam downward!
        let renderer = try StageRenderer(device: device)
        let eye = SIMD3<Float>(0, 0.23, 0.42)
        var openFrame = AvatarTrackingFrame.neutral
        openFrame.isTracked = true
        openFrame[.jawOpen] = 1.0
        content.applyTrackingFrame(openFrame, eyeStagePos: eye, time: 0.0)

        XCTAssertTrue(renderer.runDeformationPassNow(for: content.rootNode), "Pass 0 compute deformation must succeed on procedural bust")

        let defPtr = try XCTUnwrap(skinMesh.deformedVertexBuffer).contents().assumingMemoryBound(to: StageVertex.self)
        var maxMouthParting: Float = 0.0
        for pair in matchedPairs {
            let restUpper = vPtr[pair.upper].position3
            let defUpper = defPtr[pair.upper].position3
            let defLower = defPtr[pair.lower].position3
            XCTAssertLessThan(
                abs(defUpper.y - restUpper.y),
                0.0003,
                "Upper-lip seam must remain anchored to Head on jawOpen (must not drag down with lower lip)"
            )
            maxMouthParting = max(maxMouthParting, defUpper.y - defLower.y)
        }
        XCTAssertGreaterThanOrEqual(
            maxMouthParting,
            0.0020,
            "At jawOpen=1.0, split-seam lips must part cleanly by >= 2.0 mm (got \(maxMouthParting * 1000.0) mm)"
        )

        // (c) Verify lip-seal gating: mouthClose & mouthPress suppress stray jawOpen, lip-parting morphs, and jawOpenRad!
        var neutralFrame = AvatarTrackingFrame.neutral
        neutralFrame.isTracked = true
        content.applyTrackingFrame(neutralFrame, eyeStagePos: eye, time: 0.0)
        let restJawMatrix = try XCTUnwrap(skinNode.jointMatrices?[3])

        func matrixMaxDiff(_ a: simd_float4x4, _ b: simd_float4x4) -> Float {
            var d: Float = 0
            for col in 0..<4 {
                d = max(d, simd_reduce_max(simd_abs(a[col] - b[col])))
            }
            return d
        }

        // Case 1: mouthClose seals stray resting jawOpen & lip-parting noise while preserving mouthClose for .glb morphs
        var sealedByMouthClose = AvatarTrackingFrame.neutral
        sealedByMouthClose.isTracked = true
        sealedByMouthClose[.jawOpen] = 0.16
        sealedByMouthClose[.mouthClose] = 0.28
        sealedByMouthClose[.mouthLowerDownLeft] = 0.22
        sealedByMouthClose[.mouthUpperUpRight] = 0.18
        content.applyTrackingFrame(sealedByMouthClose, eyeStagePos: eye, time: 0.1)

        let closeWeights = try XCTUnwrap(skinNode.blendshapeWeights)
        XCTAssertEqual(closeWeights[ARKitBlendShapeIndex.jawOpen.rawValue], 0.0, accuracy: 1e-5, "mouthClose must suppress stray jawOpen to 0")
        XCTAssertEqual(closeWeights[ARKitBlendShapeIndex.mouthClose.rawValue], 0.28, accuracy: 1e-5, "mouthClose itself must stay intact for .glb counter-morphs")
        XCTAssertEqual(closeWeights[ARKitBlendShapeIndex.mouthLowerDownLeft.rawValue], 0.0, accuracy: 1e-4, "Sealed lips must suppress stray mouthLowerDown")
        XCTAssertEqual(closeWeights[ARKitBlendShapeIndex.mouthLowerDownRight.rawValue], 0.0, accuracy: 1e-4, "Sealed lips must suppress mirrored mouthLowerDown")
        XCTAssertEqual(closeWeights[ARKitBlendShapeIndex.mouthUpperUpLeft.rawValue], 0.0, accuracy: 1e-4, "Sealed lips must suppress mirrored mouthUpperUp")
        XCTAssertEqual(closeWeights[ARKitBlendShapeIndex.mouthUpperUpRight.rawValue], 0.0, accuracy: 1e-4, "Sealed lips must suppress stray mouthUpperUp")
        let sealedCloseJawMatrix = try XCTUnwrap(skinNode.jointMatrices?[3])
        XCTAssertLessThan(matrixMaxDiff(restJawMatrix, sealedCloseJawMatrix), 1e-5, "mouthClose lip seal must hold jaw joint closed (jawOpenRad == 0)")

        // Case 2: mouthPressLeft/Right suppresses stray low jawOpen (< 0.25), while expressive speech (>= 0.25) is not crushed
        var sealedByPress = AvatarTrackingFrame.neutral
        sealedByPress.isTracked = true
        sealedByPress[.jawOpen] = 0.12
        sealedByPress[.mouthPressLeft] = 0.30
        sealedByPress[.mouthPressRight] = 0.30
        content.applyTrackingFrame(sealedByPress, eyeStagePos: eye, time: 0.2)

        let pressWeights = try XCTUnwrap(skinNode.blendshapeWeights)
        XCTAssertEqual(pressWeights[ARKitBlendShapeIndex.jawOpen.rawValue], 0.0, accuracy: 1e-5, "mouthPress must suppress stray jawOpen < 0.25 to 0")
        let sealedPressJawMatrix = try XCTUnwrap(skinNode.jointMatrices?[3])
        XCTAssertLessThan(matrixMaxDiff(restJawMatrix, sealedPressJawMatrix), 1e-5, "mouthPress lip seal must hold jaw joint closed")

        var rawExpressivePress = AvatarTrackingFrame.neutral
        rawExpressivePress.isTracked = true
        rawExpressivePress[.jawOpen] = 0.40
        rawExpressivePress[.mouthPressLeft] = 0.25
        rawExpressivePress[.mouthPressRight] = 0.25
        content.applyTrackingFrame(rawExpressivePress, eyeStagePos: eye, time: 0.25)
        let rawExpressiveWeights = try XCTUnwrap(skinNode.blendshapeWeights)
        XCTAssertEqual(
            rawExpressiveWeights[ARKitBlendShapeIndex.jawOpen.rawValue],
            0.40,
            accuracy: 1e-5,
            "Unfiltered expressive speech (jawOpen >= 0.25) must not be attenuated by mouthPress"
        )

        // Case 3: End-to-end AvatarExpressionFilter -> HoloMirrorContent pipeline must NOT double-attenuate live speech!
        func feedFilteredFrame(
            jawOpen: Float,
            mouthClose: Float = 0.0,
            mouthPress: Float = 0.0,
            mouthLowerDown: Float = 0.0,
            mouthUpperUp: Float = 0.0
        ) throws -> (appliedJawOpen: Float, lowerDown: Float, upperUp: Float, headMatrix: simd_float4x4, jawMatrix: simd_float4x4) {
            let filter = AvatarExpressionFilter()
            var latestFiltered = AvatarTrackingFrame.neutral
            for step in 0..<25 {
                let ts = 1.0 + Double(step) * (1.0 / 60.0)
                var raw = AvatarTrackingFrame.neutral
                raw.timestamp = ts
                raw.isTracked = true
                raw.source = .arkitTrueDepth
                raw[.jawOpen] = jawOpen
                raw[.mouthClose] = mouthClose
                raw[.mouthPressLeft] = mouthPress
                raw[.mouthPressRight] = mouthPress
                raw[.mouthLowerDownLeft] = mouthLowerDown
                raw[.mouthLowerDownRight] = mouthLowerDown
                raw[.mouthUpperUpLeft] = mouthUpperUp
                raw[.mouthUpperUpRight] = mouthUpperUp
                latestFiltered = filter.filter(raw)
            }
            XCTAssertTrue(latestFiltered.isExpressionFiltered, "AvatarExpressionFilter output must carry isExpressionFiltered == true")
            content.applyTrackingFrame(latestFiltered, eyeStagePos: eye, time: Float(latestFiltered.timestamp))
            let w = try XCTUnwrap(skinNode.blendshapeWeights)
            let hm = try XCTUnwrap(skinNode.jointMatrices?[2])
            let jm = try XCTUnwrap(skinNode.jointMatrices?[3])
            return (
                w[ARKitBlendShapeIndex.jawOpen.rawValue],
                w[ARKitBlendShapeIndex.mouthLowerDownLeft.rawValue],
                w[ARKitBlendShapeIndex.mouthUpperUpLeft.rawValue],
                hm,
                jm
            )
        }

        // (3a) Active live speech (jawOpen=0.30, mouthClose=0.15) stays open >= 0.10 without double-subtraction
        let speechWithClose = try feedFilteredFrame(jawOpen: 0.30, mouthClose: 0.15)
        XCTAssertGreaterThanOrEqual(
            speechWithClose.appliedJawOpen,
            0.10,
            "Filtered live speech (jawOpen=0.30, mouthClose=0.15) must stay open >= 0.10 without double-attenuation"
        )
        XCTAssertGreaterThan(matrixMaxDiff(speechWithClose.headMatrix, speechWithClose.jawMatrix), 0.01, "Live speech must rotate jaw joint relative to head")

        // (3b) Expressive speech (jawOpen=0.40, mouthPress=0.25) stays open >= 0.30
        let speechWithPress = try feedFilteredFrame(jawOpen: 0.40, mouthPress: 0.25)
        XCTAssertGreaterThanOrEqual(
            speechWithPress.appliedJawOpen,
            0.30,
            "Filtered expressive speech (jawOpen=0.40, mouthPress=0.25) must stay open >= 0.30"
        )

        // (3c) Sealed closed-mouth frame (jawOpen=0.18, mouthClose=0.28) seals cleanly to 0.0 + suppresses stray lip-parting
        let filteredSealed = try feedFilteredFrame(jawOpen: 0.18, mouthClose: 0.28, mouthLowerDown: 0.20, mouthUpperUp: 0.18)
        XCTAssertEqual(filteredSealed.appliedJawOpen, 0.0, accuracy: 1e-5, "Filtered sealed lips (jawOpen=0.18, mouthClose=0.28) must seal to 0.0")
        XCTAssertEqual(filteredSealed.lowerDown, 0.0, accuracy: 1e-4, "Filtered sealed lips must suppress stray mouthLowerDown")
        XCTAssertEqual(filteredSealed.upperUp, 0.0, accuracy: 1e-4, "Filtered sealed lips must suppress stray mouthUpperUp")
        XCTAssertLessThan(matrixMaxDiff(filteredSealed.headMatrix, filteredSealed.jawMatrix), 1e-5, "Filtered sealed lips must keep jaw joint locked to head (jawOpenRad == 0)")

        // (d) Verify normalized [0, 1] breathPhase uses 2*pi periodicity: phase=0.25 peaks higher than phase=0.75
        var inhale = AvatarTrackingFrame.neutral
        inhale.isTracked = true
        inhale.breathPhase = 0.25
        content.applyTrackingFrame(inhale, eyeStagePos: eye, time: 1.0)
        let inhaleBounds = try XCTUnwrap(content.bustWorldBounds)

        var exhale = AvatarTrackingFrame.neutral
        exhale.isTracked = true
        exhale.breathPhase = 0.75
        content.applyTrackingFrame(exhale, eyeStagePos: eye, time: 1.0)
        let exhaleBounds = try XCTUnwrap(content.bustWorldBounds)

        XCTAssertGreaterThan(inhaleBounds.min.y, exhaleBounds.min.y + 0.0005, "breathPhase=0.25 (sin=+1) must sit higher than 0.75 (sin=-1)")
    }

    // MARK: - 7. Regression Tests: Malicious GLB Security, Importer Correctness & Data Textures

    func testGLBImporterRejectsCyclicGraphsAndMalformedAccessorCountsWithoutCrashing() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        // (a) Self-referencing & mutual node cycle must never stack-overflow
        let cyclicJSON: [String: Any] = [
            "asset": ["version": "2.0"],
            "scene": 0,
            "scenes": [["nodes": [0]]],
            "nodes": [
                ["name": "A", "children": [1, 0]],
                ["name": "B", "children": [0]]
            ],
            "meshes": []
        ]
        let cyclicGLB = try packGLB(jsonObject: cyclicJSON, binChunk: Data())
        XCTAssertThrowsError(try GLBAvatarImporter.loadRiggedAvatar(from: cyclicGLB, baseURL: nil, name: "Cyclic", device: device))

        // (b) Negative accessor count must throw cleanly instead of trapping Array(repeating:count:)
        let negCountJSON: [String: Any] = [
            "asset": ["version": "2.0"],
            "scene": 0,
            "scenes": [["nodes": [0]]],
            "nodes": [["mesh": 0]],
            "meshes": [["primitives": [["attributes": ["POSITION": 0]]]]],
            "buffers": [["byteLength": 16]],
            "bufferViews": [["buffer": 0, "byteOffset": 0, "byteLength": 16]],
            "accessors": [["bufferView": 0, "componentType": 5126, "count": -5, "type": "VEC3"]]
        ]
        let negGLB = try packGLB(jsonObject: negCountJSON, binChunk: Data(repeating: 0, count: 16))
        XCTAssertThrowsError(try GLBAvatarImporter.loadRiggedAvatar(from: negGLB, baseURL: nil, name: "NegCount", device: device))

        // (c) Overflowing accessor count must throw BEFORE allocating gigabytes of memory
        let hugeCountJSON: [String: Any] = [
            "asset": ["version": "2.0"],
            "scene": 0,
            "scenes": [["nodes": [0]]],
            "nodes": [["mesh": 0]],
            "meshes": [["primitives": [["attributes": ["POSITION": 0]]]]],
            "buffers": [["byteLength": 16]],
            "bufferViews": [["buffer": 0, "byteOffset": 0, "byteLength": 16]],
            "accessors": [["bufferView": 0, "componentType": 5126, "count": 900_000_000, "type": "VEC3"]]
        ]
        let hugeGLB = try packGLB(jsonObject: hugeCountJSON, binChunk: Data(repeating: 0, count: 16))
        XCTAssertThrowsError(try GLBAvatarImporter.loadRiggedAvatar(from: hugeGLB, baseURL: nil, name: "HugeCount", device: device))
    }

    func testGLBImporterFixesTangentHandednessDuplicateMorphsOOBJointsEmissiveRestBoundsAndLinearNormalMap() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        // Helper encoding exact raw RGBA8 bytes into a valid PNG (avoids iOS PNG encoder premultiplying alpha==0 RGB!)
        func makeStraightRGBAPNG(width: Int, height: Int, rgba: [UInt8], useFilters: Bool = false) -> Data {
            func appendBE32(_ v: UInt32, to d: inout Data) {
                var be = v.bigEndian
                withUnsafeBytes(of: &be) { d.append(contentsOf: $0) }
            }
            func crc32(_ bytes: Data) -> UInt32 {
                var crc: UInt32 = 0xFFFF_FFFF
                for b in bytes {
                    crc ^= UInt32(b)
                    for _ in 0..<8 {
                        crc = (crc & 1) != 0 ? (0xEDB8_8320 ^ (crc >> 1)) : (crc >> 1)
                    }
                }
                return ~crc
            }
            func adler32(_ bytes: Data) -> UInt32 {
                var a: UInt32 = 1
                var b: UInt32 = 0
                for byte in bytes {
                    a = (a + UInt32(byte)) % 65521
                    b = (b + a) % 65521
                }
                return (b << 16) | a
            }
            func paeth(_ a: Int, _ b: Int, _ c: Int) -> UInt8 {
                let p = a + b - c
                let pa = abs(p - a), pb = abs(p - b), pc = abs(p - c)
                if pa <= pb && pa <= pc { return UInt8(truncatingIfNeeded: a) }
                if pb <= pc { return UInt8(truncatingIfNeeded: b) }
                return UInt8(truncatingIfNeeded: c)
            }
            func makeChunk(_ type: String, payload: Data) -> Data {
                var chunk = Data()
                appendBE32(UInt32(payload.count), to: &chunk)
                var typeAndPayload = Data(type.utf8)
                typeAndPayload.append(payload)
                chunk.append(typeAndPayload)
                appendBE32(crc32(typeAndPayload), to: &chunk)
                return chunk
            }

            var png = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
            var ihdr = Data()
            appendBE32(UInt32(width), to: &ihdr)
            appendBE32(UInt32(height), to: &ihdr)
            ihdr.append(contentsOf: [8, 6, 0, 0, 0]) // 8-bit RGBA, standard deflate/filter/non-interlaced
            png.append(makeChunk("IHDR", payload: ihdr))

            let rowBytes = width * 4
            var scanlines = Data()
            for row in 0..<height {
                let start = row * rowBytes
                if !useFilters {
                    scanlines.append(0) // filter type 0 (None)
                    scanlines.append(contentsOf: rgba[start..<(start + rowBytes)])
                } else if row == 0 {
                    scanlines.append(1) // filter type 1 (Sub)
                    for x in 0..<rowBytes {
                        let left: UInt8 = x >= 4 ? rgba[start + x - 4] : 0
                        scanlines.append(rgba[start + x] &- left)
                    }
                } else {
                    scanlines.append(4) // filter type 4 (Paeth)
                    let prevStart = (row - 1) * rowBytes
                    for x in 0..<rowBytes {
                        let a = x >= 4 ? Int(rgba[start + x - 4]) : 0
                        let b = Int(rgba[prevStart + x])
                        let c = x >= 4 ? Int(rgba[prevStart + x - 4]) : 0
                        scanlines.append(rgba[start + x] &- paeth(a, b, c))
                    }
                }
            }
            let n = UInt16(scanlines.count)
            let nInv = ~n
            var zlib = Data([0x78, 0x01, 0x01, UInt8(n & 0xFF), UInt8(n >> 8), UInt8(nInv & 0xFF), UInt8(nInv >> 8)])
            zlib.append(scanlines)
            appendBE32(adler32(scanlines), to: &zlib)
            png.append(makeChunk("IDAT", payload: zlib))
            png.append(makeChunk("IEND", payload: Data()))
            return png
        }

        // Linear normal map PNG with alpha == 0 + Sub/Paeth scanline filters -> distinct RGB values must survive decode!
        let alphaZeroNormalPNG = makeStraightRGBAPNG(width: 2, height: 2, rgba: [
            128, 128, 255, 0,    64, 192, 250, 0,
            100, 150, 200, 0,   200,  50, 128, 0
        ], useFilters: true)
        // sRGB albedo PNG with transparent alpha == 0 pixels + one opaque pixel -> transparent alpha must stay 0!
        let transparentAlbedoPNG = makeStraightRGBAPNG(width: 2, height: 2, rgba: [
            200, 100, 50, 0,    64, 192, 255, 255,
            0, 0, 0, 0,         255, 128, 64, 128
        ])

        var bin = Data()
        var bufferViews: [[String: Any]] = []
        var accessors: [[String: Any]] = []

        func addBV(_ bytes: Data) -> Int {
            pad4(&bin, byte: 0)
            let off = bin.count
            bin.append(bytes)
            let idx = bufferViews.count
            bufferViews.append(["buffer": 0, "byteOffset": off, "byteLength": bytes.count])
            return idx
        }
        func addVec3(_ arr: [SIMD3<Float>]) -> Int {
            var d = Data()
            for v in arr { appendFloatLE(v.x, to: &d); appendFloatLE(v.y, to: &d); appendFloatLE(v.z, to: &d) }
            let bv = addBV(d)
            let idx = accessors.count
            accessors.append(["bufferView": bv, "componentType": 5126, "count": arr.count, "type": "VEC3"])
            return idx
        }
        func addVec2(_ arr: [SIMD2<Float>]) -> Int {
            var d = Data()
            for v in arr { appendFloatLE(v.x, to: &d); appendFloatLE(v.y, to: &d) }
            let bv = addBV(d)
            let idx = accessors.count
            accessors.append(["bufferView": bv, "componentType": 5126, "count": arr.count, "type": "VEC2"])
            return idx
        }
        func addVec4(_ arr: [SIMD4<Float>]) -> Int {
            var d = Data()
            for v in arr { appendFloatLE(v.x, to: &d); appendFloatLE(v.y, to: &d); appendFloatLE(v.z, to: &d); appendFloatLE(v.w, to: &d) }
            let bv = addBV(d)
            let idx = accessors.count
            accessors.append(["bufferView": bv, "componentType": 5126, "count": arr.count, "type": "VEC4"])
            return idx
        }
        func addJoints(_ arr: [SIMD4<UInt8>]) -> Int {
            var d = Data()
            for j in arr { d.append(contentsOf: [j.x, j.y, j.z, j.w]) }
            let bv = addBV(d)
            let idx = accessors.count
            accessors.append(["bufferView": bv, "componentType": 5121, "count": arr.count, "type": "VEC4"])
            return idx
        }
        func addIdx(_ arr: [UInt16]) -> Int {
            var d = Data()
            for v in arr { appendUInt16LE(v, to: &d) }
            let bv = addBV(d)
            let idx = accessors.count
            accessors.append(["bufferView": bv, "componentType": 5123, "count": arr.count, "type": "SCALAR"])
            return idx
        }
        func addMat4(_ arr: [simd_float4x4]) -> Int {
            var d = Data()
            for m in arr {
                for c in [m.columns.0, m.columns.1, m.columns.2, m.columns.3] {
                    appendFloatLE(c.x, to: &d); appendFloatLE(c.y, to: &d); appendFloatLE(c.z, to: &d); appendFloatLE(c.w, to: &d)
                }
            }
            let bv = addBV(d)
            let idx = accessors.count
            accessors.append(["bufferView": bv, "componentType": 5126, "count": arr.count, "type": "MAT4"])
            return idx
        }

        // Centimeter-scale mesh (100 units tall) under a 0.01-scaled Armature parent -> rest-pose bounds must be 1.0 unit tall!
        let positions: [SIMD3<Float>] = [
            SIMD3<Float>(0, 0, 0),
            SIMD3<Float>(100, 0, 0),
            SIMD3<Float>(100, 100, 0),
            SIMD3<Float>(0, 100, 0)
        ]
        let normals = [SIMD3<Float>](repeating: SIMD3<Float>(0, 0, 1), count: 4)
        // Standard glTF top-down UV: (0,1) bottom-left -> (1,1) bottom-right -> (1,0) top-right -> (0,0) top-left
        let uvs: [SIMD2<Float>] = [SIMD2(0, 1), SIMD2(1, 1), SIMD2(1, 0), SIMD2(0, 0)]
        // Joint 99 is out of range (skin has 1 joint) and must be zeroed & remaining weight renormalized to joint 0!
        let joints: [SIMD4<UInt8>] = [
            SIMD4(0, 99, 0, 0),
            SIMD4(0, 99, 0, 0),
            SIMD4(0, 99, 0, 0),
            SIMD4(0, 99, 0, 0)
        ]
        let weights: [SIMD4<Float>] = [
            SIMD4(0.5, 0.5, 0, 0),
            SIMD4(0.5, 0.5, 0, 0),
            SIMD4(0.5, 0.5, 0, 0),
            SIMD4(0.5, 0.5, 0, 0)
        ]
        let posAcc = addVec3(positions)
        let normAcc = addVec3(normals)
        let uvAcc = addVec2(uvs)
        let jAcc = addJoints(joints)
        let wAcc = addVec4(weights)
        let iAcc = addIdx([0, 1, 2, 0, 2, 3])
        let ibmAcc = addMat4([matrix_identity_float4x4])

        // Two alias targets mapping to the SAME ARKit channel (.mouthSmileLeft) -> second must be de-duplicated!
        let dSmile1 = addVec3([SIMD3(0, 1, 0), .zero, .zero, .zero])
        let dSmile2 = addVec3([SIMD3(0, 2, 0), .zero, .zero, .zero])
        let normTexBV = addBV(alphaZeroNormalPNG)
        let albedoTexBV = addBV(transparentAlbedoPNG)

        let json: [String: Any] = [
            "asset": ["version": "2.0"],
            "scene": 0,
            "scenes": [["nodes": [0]]],
            "nodes": [
                // Node 0: 0.01-scaled Armature parent
                ["name": "Armature", "scale": [0.01, 0.01, 0.01], "children": [1, 2]],
                // Node 1: Joint 0 inherits 0.01 scale -> rest skin matrix scales 100cm vertices to 1.0m!
                ["name": "Head"],
                // Node 2: Skinned mesh
                ["name": "MeshNode", "mesh": 0, "skin": 0]
            ],
            "skins": [["joints": [1], "inverseBindMatrices": ibmAcc]],
            "meshes": [[
                "name": "TestHead",
                "extras": ["targetNames": ["mouthSmileLeft", "mouthSmile_L"]],
                "primitives": [[
                    "attributes": [
                        "POSITION": posAcc, "NORMAL": normAcc, "TEXCOORD_0": uvAcc,
                        "JOINTS_0": jAcc, "WEIGHTS_0": wAcc
                    ],
                    "indices": iAcc,
                    "material": 0,
                    "targets": [["POSITION": dSmile1], ["POSITION": dSmile2]]
                ]]
            ]],
            "materials": [[
                "name": "Mat",
                "pbrMetallicRoughness": [
                    "baseColorTexture": ["index": 1]
                ],
                "normalTexture": ["index": 0],
                "emissiveTexture": ["index": 0] // emissiveFactor intentionally omitted -> must stay [0,0,0]!
            ]],
            "textures": [["source": 0], ["source": 1]],
            "images": [
                ["bufferView": normTexBV, "mimeType": "image/png"],
                ["bufferView": albedoTexBV, "mimeType": "image/png"]
            ],
            "buffers": [["byteLength": bin.count]],
            "bufferViews": bufferViews,
            "accessors": accessors
        ]

        let rawGLB = try packGLB(jsonObject: json, binChunk: bin)
        // Verify non-zero startIndex Data subslice works identically
        var padded = Data([0xDE, 0xAD, 0xBE, 0xEF])
        padded.append(rawGLB)
        let subslice = padded[4..<(4 + rawGLB.count)]

        let loaded = try GLBAvatarImporter.loadRiggedAvatar(from: subslice, baseURL: nil, name: "EdgeTest", device: device)
        let part = try XCTUnwrap(loaded.parts.first)
        let mesh = try XCTUnwrap(part.node.mesh)

        // 1. CPU-LBS rest-pose bounds reflect 0.01 Armature scale (100 * 0.01 = 1.0, NOT 100.0!)
        XCTAssertEqual(mesh.localBoundsMax.x, 1.0, accuracy: 1e-3)
        XCTAssertEqual(mesh.localBoundsMax.y, 1.0, accuracy: 1e-3)
        XCTAssertEqual(loaded.localBoundsMax.y, 1.0, accuracy: 1e-3)

        // 2. Generated tangent handedness (glTF 2.0 §3.7.2.1 MikkTSpace on raw TEXCOORD_0):
        //    N=(0,0,1), T=+dP/du=(+1,0,0), tan2=+dP/dv=(0,-1,0), cross(N,T)=(0,+1,0) -> dot < 0 -> w == -1.0
        //    so B = cross(N, T) * w == (0,-1,0) == +dP/dv, matching explicit glTF TANGENT exports identically!
        let vPtr = mesh.vertexBuffer.contents().assumingMemoryBound(to: StageVertex.self)
        XCTAssertEqual(vPtr[0].tangent.x, 1.0, accuracy: 1e-3)
        XCTAssertEqual(vPtr[0].tangent.w, -1.0, accuracy: 1e-3, "Bitangent cross(N,T)*w must align with +dP/dv (-Y) per glTF 2.0 §3.7.2.1")

        // 3. Out-of-range JOINTS_0 (99) zeroed and weight renormalized to joint 0 = 1.0
        let sPtr = try XCTUnwrap(mesh.skinBuffer).contents().assumingMemoryBound(to: SkinVertex.self)
        XCTAssertEqual(sPtr[0].jointIndices.x, 0)
        XCTAssertEqual(sPtr[0].jointIndices.y, 0)
        XCTAssertEqual(sPtr[0].jointWeights.x, 1.0, accuracy: 1e-5)
        XCTAssertEqual(sPtr[0].jointWeights.y, 0.0, accuracy: 1e-5)

        // 4. Duplicate ARKit alias target de-duplicated (1 delta on v0 instead of 2)
        let morphSet = try XCTUnwrap(mesh.morphTargetSet)
        XCTAssertEqual(morphSet.matchedChannelCount, 1)
        XCTAssertEqual(morphSet.deltaCount, 1, "Duplicate ARKit channel alias must be skipped, not summed twice")
        XCTAssertEqual(morphSet.arkitChannelMap, [ARKitBlendShapeIndex.mouthSmileLeft.rawValue, -1])

        // 5. Emissive texture with absent emissiveFactor preserves glTF spec default (0, 0, 0),
        //    linear normal map preserves RGB=(128,128,255) despite alpha==0, and transparent sRGB albedo preserves alpha==0!
        let mat = try XCTUnwrap(mesh.submeshes.first?.material)
        XCTAssertEqual(mat.emissive, .zero)

        let normalTex = try XCTUnwrap(mat.normalTexture)
        XCTAssertEqual(normalTex.pixelFormat, .rgba8Unorm)
        var normPixels = [UInt8](repeating: 0, count: 2 * 2 * 4)
        normalTex.getBytes(&normPixels, bytesPerRow: 2 * 4, from: MTLRegionMake2D(0, 0, 2, 2), mipmapLevel: 0)
        XCTAssertEqual(normPixels[0], 128, "Linear normal map (0,0) R must survive alpha==0 without premultiply/white-composite")
        XCTAssertEqual(normPixels[1], 128, "Linear normal map (0,0) G must survive alpha==0 without premultiply/white-composite")
        XCTAssertEqual(normPixels[2], 255, "Linear normal map (0,0) B must survive alpha==0 without premultiply/white-composite")
        XCTAssertEqual(normPixels[3], 255, "Linear normal map alpha must normalize to 255")
        XCTAssertEqual([normPixels[4], normPixels[5], normPixels[6]], [64, 192, 250], "Sub-filtered pixel (1,0) must unfilter accurately")
        XCTAssertEqual([normPixels[8], normPixels[9], normPixels[10]], [100, 150, 200], "Paeth-filtered pixel (0,1) must unfilter accurately")
        XCTAssertEqual([normPixels[12], normPixels[13], normPixels[14]], [200, 50, 128], "Paeth-filtered pixel (1,1) must unfilter accurately")

        let albedoTex = try XCTUnwrap(mat.albedoTexture)
        XCTAssertEqual(albedoTex.pixelFormat, .rgba8Unorm_srgb)
        var albedoPixels = [UInt8](repeating: 255, count: 2 * 2 * 4)
        albedoTex.getBytes(&albedoPixels, bytesPerRow: 2 * 4, from: MTLRegionMake2D(0, 0, 2, 2), mipmapLevel: 0)
        XCTAssertEqual(albedoPixels[3], 0, "Transparent sRGB albedo pixel (0,0) must keep alpha==0 (not composite over opaque white)")
        XCTAssertEqual(albedoPixels[7], 255, "Opaque sRGB albedo pixel (1,0) must keep alpha==255")
        XCTAssertEqual(albedoPixels[11], 0, "Transparent sRGB albedo pixel (0,1) must keep alpha==0")
    }

    // MARK: - 8. Regression Tests: GPU Antipodal DQS, Uniform-Scale DQS, Cofactor LBS & Buffer Safety

    @MainActor
    func testStageRendererPass0AntipodalDQSCofactorLBSAndBufferValidation() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        let renderer = try StageRenderer(device: device)

        // 300 vertices (non-multiple of 256 threadgroup size!) exercising:
        // - v0: 2-influence antipodal DQS (joint 0 = +90° Y, joint 1 = +90° Y, weights 0.5/0.5)
        // - v1: uniform-scale DQS (joint 2 = 2x scale + 90° Y)
        // - v2: mirrored non-uniform-scale LBS fallback (joint 3 = diag(-2, 1, 1)) -> checks cofactor normal & tangent.w flip!
        // - v299: multi-delta CSR morph check (jawOpen=0.5 + browInnerUp=0.8)
        let vertCount = 300
        var verts = [StageVertex](repeating: StageVertex(
            position: SIMD3<Float>(1.0, 0.0, 0.0),
            normal: simd_normalize(SIMD3<Float>(1.0, 1.0, 0.0)),
            tangent: SIMD4<Float>(0.0, 0.0, 1.0, 1.0)
        ), count: vertCount)
        verts[299] = StageVertex(position: SIMD3<Float>(0, 0, 0), normal: SIMD3<Float>(0, 0, 1), tangent: SIMD4<Float>(1, 0, 0, 1))

        var skins = [SkinVertex](repeating: SkinVertex(
            jointIndices: SIMD4<UInt16>(0, 0, 0, 0),
            jointWeights: SIMD4<Float>(1, 0, 0, 0)
        ), count: vertCount)
        skins[0] = SkinVertex(jointIndices: SIMD4<UInt16>(0, 1, 0, 0), jointWeights: SIMD4<Float>(0.5, 0.5, 0, 0))
        skins[1] = SkinVertex(jointIndices: SIMD4<UInt16>(2, 0, 0, 0), jointWeights: SIMD4<Float>(1, 0, 0, 0))
        skins[2] = SkinVertex(jointIndices: SIMD4<UInt16>(3, 0, 0, 0), jointWeights: SIMD4<Float>(1, 0, 0, 0))
        skins[299] = SkinVertex(jointIndices: SIMD4<UInt16>(4, 0, 0, 0), jointWeights: SIMD4<Float>(1, 0, 0, 0))

        var jawD = [SIMD3<Float>](repeating: .zero, count: vertCount)
        var browD = [SIMD3<Float>](repeating: .zero, count: vertCount)
        jawD[299] = SIMD3<Float>(0.0, -0.10, 0.0)
        browD[299] = SIMD3<Float>(0.0, 0.0, 0.05)

        let morphSet = try XCTUnwrap(MorphTargetSet.build(
            device: device,
            vertexCount: vertCount,
            targets: [
                MorphTargetSet.TargetInput(arkitChannel: ARKitBlendShapeIndex.jawOpen.rawValue, positionDeltas: jawD),
                MorphTargetSet.TargetInput(arkitChannel: ARKitBlendShapeIndex.browInnerUp.rawValue, positionDeltas: browD)
            ],
            arkitChannelMap: [ARKitBlendShapeIndex.jawOpen.rawValue, ARKitBlendShapeIndex.browInnerUp.rawValue]
        ))

        let vBuf = try XCTUnwrap(verts.withUnsafeBytes {
            device.makeBuffer(bytes: $0.baseAddress!, length: verts.count * MemoryLayout<StageVertex>.stride, options: .storageModeShared)
        })
        let sBuf = try XCTUnwrap(skins.withUnsafeBytes {
            device.makeBuffer(bytes: $0.baseAddress!, length: skins.count * MemoryLayout<SkinVertex>.stride, options: .storageModeShared)
        })
        let indices: [UInt32] = [0, 1, 2]
        let iBuf = try XCTUnwrap(indices.withUnsafeBytes {
            device.makeBuffer(bytes: $0.baseAddress!, length: indices.count * MemoryLayout<UInt32>.stride, options: .storageModeShared)
        })

        let mesh = StageMesh(
            vertexBuffer: vBuf,
            vertexCount: vertCount,
            skinBuffer: sBuf,
            morphTargetSet: morphSet,
            deformedVertexBuffer: nil,
            submeshes: [StageSubmesh(indexBuffer: iBuf, indexCount: 3)],
            localBoundsMin: SIMD3<Float>(-1, -1, -1),
            localBoundsMax: SIMD3<Float>(1, 1, 1)
        )

        let rotYPos175 = simd_float4x4(simd_quatf(angle: 175.0 * .pi / 180.0, axis: SIMD3<Float>(0, 1, 0)))
        let rotYNeg175 = simd_float4x4(simd_quatf(angle: -175.0 * .pi / 180.0, axis: SIMD3<Float>(0, 1, 0)))
        let rotY90 = simd_float4x4(simd_quatf(angle: Float.pi * 0.5, axis: SIMD3<Float>(0, 1, 0)))
        let rotY90Scale2 = rotY90 * simd_float4x4(diagonal: SIMD4<Float>(2, 2, 2, 1))
        let mirroredNonUniform = simd_float4x4(diagonal: SIMD4<Float>(-2, 1, 1, 1))
        let palette: [simd_float4x4] = [rotYPos175, rotYNeg175, rotY90Scale2, mirroredNonUniform, matrix_identity_float4x4]

        var weights = [Float](repeating: 0, count: 52)
        weights[ARKitBlendShapeIndex.jawOpen.rawValue] = 0.5
        weights[ARKitBlendShapeIndex.browInnerUp.rawValue] = 0.8

        let node = StageNode(
            name: "DQSLBSComprehensiveTest",
            mesh: mesh,
            passTag: .avatarTransmission,
            jointMatrices: palette,
            blendshapeWeights: weights
        )

        XCTAssertTrue(renderer.runDeformationPassNow(for: node))
        let outPtr = try XCTUnwrap(mesh.deformedVertexBuffer).contents().assumingMemoryBound(to: StageVertex.self)

        // v0: 50/50 blend of +175° and -175° around Y has antipodal quaternions (dot < 0);
        // with antipodality alignment it averages to 180° around Y: (1,0,0) -> (-1,0,0) (without alignment it would collapse to +1!)
        XCTAssertEqual(outPtr[0].position.x, -1.0, accuracy: 3e-3, "Antipodal DQS blend of ±175° Y must produce 180° rotation")
        XCTAssertEqual(outPtr[0].position.z, 0.0, accuracy: 3e-3)

        // v1: (1,0,0) scaled 2x + rotated +90° Y => (0,0,-2), unit normal preserved
        XCTAssertEqual(outPtr[1].position.z, -2.0, accuracy: 2e-3)
        XCTAssertEqual(simd_length(outPtr[1].normal3), 1.0, accuracy: 2e-3)

        // v2: mirrored non-uniform LBS diag(-2, 1, 1):
        //   pos (1,0,0) -> (-2,0,0)
        //   inv-transpose of diag(-2,1,1) is diag(-0.5, 1, 1), so normal (1,1,0)/sqrt(2) -> (-0.5, 1, 0) normalized!
        //   and tangent.w flips to -1.0!
        XCTAssertEqual(outPtr[2].position.x, -2.0, accuracy: 2e-3)
        let expectedMirroredN = simd_normalize(SIMD3<Float>(-0.5, 1.0, 0.0))
        XCTAssertEqual(outPtr[2].normal.x, expectedMirroredN.x, accuracy: 3e-3)
        XCTAssertEqual(outPtr[2].normal.y, expectedMirroredN.y, accuracy: 3e-3)
        XCTAssertEqual(outPtr[2].tangent.w, -1.0, accuracy: 1e-4, "Mirrored joint LBS must flip tangent handedness")

        // v299 (beyond 256 threadgroup boundary!): 0.5*(0,-0.10,0) + 0.8*(0,0,0.05) = (0, -0.05, +0.04)
        XCTAssertEqual(outPtr[299].position.y, -0.05, accuracy: 2e-3)
        XCTAssertEqual(outPtr[299].position.z, 0.04, accuracy: 2e-3)

        // Buffer bounds validation: undersized skinBuffer + mismatched morphTargetSet.vertexCount must NOT dispatch OOB
        var tinySkin = SkinVertex()
        let undersizedSkinBuf = try XCTUnwrap(device.makeBuffer(bytes: &tinySkin, length: MemoryLayout<SkinVertex>.stride, options: .storageModeShared))
        let mismatchedMorph = try XCTUnwrap(MorphTargetSet.build(
            device: device,
            vertexCount: 1,
            targets: [MorphTargetSet.TargetInput(arkitChannel: 0, positionDeltas: [SIMD3(0, 1, 0)])],
            arkitChannelMap: [0]
        ))
        let badMesh = StageMesh(
            vertexBuffer: vBuf,
            vertexCount: vertCount,
            skinBuffer: undersizedSkinBuf,
            morphTargetSet: mismatchedMorph,
            submeshes: [StageSubmesh(indexBuffer: iBuf, indexCount: 3)],
            localBoundsMin: .zero,
            localBoundsMax: .one
        )
        let badNode = StageNode(name: "MismatchedStreams", mesh: badMesh, jointMatrices: palette, blendshapeWeights: weights)
        XCTAssertFalse(renderer.runDeformationPassNow(for: badNode), "Mismatched morph/skin buffers must be rejected safely before GPU dispatch")
        XCTAssertFalse(
            StageRenderer.canUseVertexShaderSkinning(for: badMesh, jointMatrices: palette, usesPreDeformedBuffer: false),
            "Undersized skinBuffer must ALSO be rejected on the vertex-shader fallback path to prevent GPU OOB reads"
        )
        XCTAssertTrue(
            StageRenderer.canUseVertexShaderSkinning(for: mesh, jointMatrices: palette, usesPreDeformedBuffer: false),
            "Valid sized skinBuffer must remain allowed when not pre-deformed"
        )
        XCTAssertFalse(
            StageRenderer.canUseVertexShaderSkinning(for: mesh, jointMatrices: palette, usesPreDeformedBuffer: true),
            "Pre-deformed mesh must never double-skin in the vertex shader"
        )

        // Also assert pure jawOpen morph + jaw joint deformation on the built-in bust with identity head rotation
        let mirror = HoloMirrorContent()
        mirror.rebuildGeometryIfNeeded(device: device, geometry: FoldedStageGeometry())
        var jawOnly = AvatarTrackingFrame.neutral
        jawOnly.isTracked = true
        jawOnly[.jawOpen] = 1.0
        mirror.applyTrackingFrame(jawOnly, eyeStagePos: SIMD3<Float>(0, 0.0468, 0.42), time: 0.5)
        XCTAssertTrue(renderer.runDeformationPassNow(for: mirror.rootNode))

        func findBustSkinMesh(_ n: StageNode) -> StageMesh? {
            if n.name == "BustHeadAndShoulders" { return n.mesh }
            for c in n.children { if let m = findBustSkinMesh(c) { return m } }
            return nil
        }
        let bustSkin = try XCTUnwrap(findBustSkinMesh(mirror.rootNode))
        let baseP = bustSkin.vertexBuffer.contents().assumingMemoryBound(to: StageVertex.self)
        let defP = try XCTUnwrap(bustSkin.deformedVertexBuffer).contents().assumingMemoryBound(to: StageVertex.self)
        var maxChinDrop: Float = 0.0
        for i in 0..<bustSkin.vertexCount {
            let bp = baseP[i].position3
            if bp.z > 0.008 && abs(bp.x) < 0.006 && bp.y > 0.027 && bp.y < 0.034 {
                maxChinDrop = max(maxChinDrop, bp.y - defP[i].position3.y)
            }
        }
        XCTAssertGreaterThan(maxChinDrop, 0.002, "jawOpen=1.0 with identity head pose must drop chin/lower-lip vertices downward")
    }

    // MARK: - 9. GLB & Mirror Regression Tests (AlphaMode/Cutoff, Package Root URIs, Split Morphs, Tangent Equivalence)

    @MainActor
    func testGLBAlphaModeBlendAndMaskPreservationAndRendererRouting() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        var bin = Data()
        var bufferViews: [[String: Any]] = []
        var accessors: [[String: Any]] = []

        func addBV(_ bytes: Data) -> Int {
            pad4(&bin, byte: 0)
            let off = bin.count
            bin.append(bytes)
            let idx = bufferViews.count
            bufferViews.append(["buffer": 0, "byteOffset": off, "byteLength": bytes.count])
            return idx
        }
        func addVec3(_ arr: [SIMD3<Float>]) -> Int {
            var d = Data()
            for v in arr { appendFloatLE(v.x, to: &d); appendFloatLE(v.y, to: &d); appendFloatLE(v.z, to: &d) }
            let bv = addBV(d)
            let idx = accessors.count
            accessors.append(["bufferView": bv, "componentType": 5126, "count": arr.count, "type": "VEC3"])
            return idx
        }
        func addIdx(_ arr: [UInt16]) -> Int {
            var d = Data()
            for v in arr { appendUInt16LE(v, to: &d) }
            let bv = addBV(d)
            let idx = accessors.count
            accessors.append(["bufferView": bv, "componentType": 5123, "count": arr.count, "type": "SCALAR"])
            return idx
        }

        let posAcc = addVec3([SIMD3(0, 0, 0), SIMD3(1, 0, 0), SIMD3(0, 1, 0)])
        let normAcc = addVec3([SIMD3(0, 0, 1), SIMD3(0, 0, 1), SIMD3(0, 0, 1)])
        let idxAcc = addIdx([0, 1, 2])
        let texBV = addBV(makeTiny2x2PNGData())

        let json: [String: Any] = [
            "asset": ["version": "2.0"],
            "scene": 0,
            "scenes": [["nodes": [0]]],
            "nodes": [["name": "HairAndFace", "mesh": 0]],
            "meshes": [[
                "name": "AlphaModesMesh",
                "primitives": [
                    ["attributes": ["POSITION": posAcc, "NORMAL": normAcc], "indices": idxAcc, "material": 0],
                    ["attributes": ["POSITION": posAcc, "NORMAL": normAcc], "indices": idxAcc, "material": 1],
                    ["attributes": ["POSITION": posAcc, "NORMAL": normAcc], "indices": idxAcc, "material": 2]
                ]
            ]],
            "materials": [
                [
                    "name": "HairCardBlend",
                    "alphaMode": "BLEND",
                    "pbrMetallicRoughness": [
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "baseColorTexture": ["index": 0]
                    ]
                ],
                [
                    "name": "LashCutoutMask",
                    "alphaMode": "MASK",
                    "alphaCutoff": 0.35,
                    "pbrMetallicRoughness": [
                        "baseColorFactor": [0.9, 0.9, 0.9, 0.8],
                        "baseColorTexture": ["index": 0]
                    ]
                ],
                [
                    "name": "SkinOpaque",
                    "alphaMode": "OPAQUE",
                    "pbrMetallicRoughness": [
                        "baseColorFactor": [0.8, 0.6, 0.5, 0.25]
                    ]
                ]
            ],
            "textures": [["source": 0]],
            "images": [["bufferView": texBV, "mimeType": "image/png"]],
            "buffers": [["byteLength": bin.count]],
            "bufferViews": bufferViews,
            "accessors": accessors
        ]

        let glb = try packGLB(jsonObject: json, binChunk: bin)
        let loaded = try GLBAvatarImporter.loadRiggedAvatar(from: glb, baseURL: nil, name: "AlphaModes", device: device)
        XCTAssertEqual(loaded.parts.count, 3)

        let blendPart = loaded.parts[0]
        let blendMat = try XCTUnwrap(blendPart.node.mesh?.submeshes.first?.material)
        XCTAssertEqual(blendMat.alphaMode, .blend, "glTF BLEND must be preserved in StageMaterial")
        XCTAssertEqual(blendMat.baseColor.w, 1.0, accuracy: 1e-5)
        XCTAssertEqual(blendMat.opacity, 1.0, accuracy: 1e-5)
        XCTAssertEqual(blendPart.node.passTag, .translucent, "BLEND primitive must route to translucent pass even when baseColorFactor.a == 1")
        XCTAssertFalse(blendPart.node.castsShadow, "BLEND primitive should not cast solid opaque shadow")
        XCTAssertTrue(
            StageRenderer.requiresTranslucentBlend(for: blendMat),
            "StageRenderer must route BLEND materials to translucent blending even when baseColor.w == 1 and opacity == 1"
        )

        let maskPart = loaded.parts[1]
        let maskMat = try XCTUnwrap(maskPart.node.mesh?.submeshes.first?.material)
        XCTAssertEqual(maskMat.alphaMode, .mask, "glTF MASK must be preserved in StageMaterial")
        XCTAssertEqual(maskMat.alphaCutoff, 0.35, accuracy: 1e-5, "glTF alphaCutoff must be preserved")
        XCTAssertEqual(maskPart.node.passTag, .opaque, "MASK cutout primitive stays in depth-writing opaque pass")
        XCTAssertTrue(maskPart.node.castsShadow)
        XCTAssertFalse(
            StageRenderer.requiresTranslucentBlend(for: maskMat),
            "MASK cutout material must stay in opaque pass (not translucent blended) even when baseColor.w < 1"
        )

        let opaquePart = loaded.parts[2]
        let opaqueMat = try XCTUnwrap(opaquePart.node.mesh?.submeshes.first?.material)
        XCTAssertEqual(opaqueMat.alphaMode, .opaque)
        XCTAssertEqual(opaqueMat.baseColor.w, 1.0, accuracy: 1e-5)
        XCTAssertEqual(opaqueMat.opacity, 1.0, accuracy: 1e-5)
        XCTAssertFalse(StageRenderer.requiresTranslucentBlend(for: opaqueMat))

        // Verify StageRenderer compiles updated StageShaders.metal (including shadowMaskVertex / shadowMaskFragment & kFlagAlphaMask)
        _ = try StageRenderer(device: device)
    }

    @MainActor
    func testNestedGLTFPackageRootAllowsParentSiblingURIsAndBlocksEscapes() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        let fm = FileManager.default
        let tempRoot = fm.temporaryDirectory.appendingPathComponent("HoloNestedGLTF_\(UUID().uuidString)", isDirectory: true)
        let packageRoot = tempRoot.appendingPathComponent("avatar_pkg", isDirectory: true)
        let modelsDir = packageRoot.appendingPathComponent("models", isDirectory: true)
        let buffersDir = packageRoot.appendingPathComponent("buffers", isDirectory: true)
        let texturesDir = packageRoot.appendingPathComponent("textures", isDirectory: true)
        let libraryStorage = tempRoot.appendingPathComponent("LibraryStorage", isDirectory: true)

        try fm.createDirectory(at: modelsDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: buffersDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: texturesDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tempRoot) }

        // Build binary buffer containing 1 triangle (3 float3 positions + 3 uint16 indices)
        var binData = Data()
        for v in [SIMD3<Float>(0, 0, 0), SIMD3<Float>(0.5, 0, 0), SIMD3<Float>(0, 0.5, 0)] {
            appendFloatLE(v.x, to: &binData)
            appendFloatLE(v.y, to: &binData)
            appendFloatLE(v.z, to: &binData)
        }
        let idxOffset = binData.count
        for idx: UInt16 in [0, 1, 2] {
            appendUInt16LE(idx, to: &binData)
        }

        let binURL = buffersDir.appendingPathComponent("avatar.bin", isDirectory: false)
        let texURL = texturesDir.appendingPathComponent("albedo.png", isDirectory: false)
        let outsideBinURL = tempRoot.appendingPathComponent("outside.bin", isDirectory: false)
        try binData.write(to: binURL)
        try makeTiny2x2PNGData().write(to: texURL)
        try binData.write(to: outsideBinURL)

        func makeGLTFJSON(bufferURI: String, imageURI: String) throws -> Data {
            let obj: [String: Any] = [
                "asset": ["version": "2.0"],
                "scene": 0,
                "scenes": [["nodes": [0]]],
                "nodes": [["name": "NestedRoot", "mesh": 0]],
                "meshes": [[
                    "name": "NestedMesh",
                    "primitives": [[
                        "attributes": ["POSITION": 0],
                        "indices": 1,
                        "material": 0
                    ]]
                ]],
                "materials": [[
                    "name": "NestedMat",
                    "pbrMetallicRoughness": [
                        "baseColorTexture": ["index": 0]
                    ]
                ]],
                "textures": [["source": 0]],
                "images": [["uri": imageURI]],
                "buffers": [["uri": bufferURI, "byteLength": binData.count]],
                "bufferViews": [
                    ["buffer": 0, "byteOffset": 0, "byteLength": 36],
                    ["buffer": 0, "byteOffset": idxOffset, "byteLength": 6]
                ],
                "accessors": [
                    ["bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"],
                    ["bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"]
                ]
            ]
            return try JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted])
        }

        let validGLTFURL = modelsDir.appendingPathComponent("avatar.gltf", isDirectory: false)
        try makeGLTFJSON(bufferURI: "../buffers/avatar.bin", imageURI: "../textures/albedo.png").write(to: validGLTFURL)

        // (a) Direct load with `packageRootURL` succeeds for BOTH buffer and texture in parent sibling directories!
        let loaded = try GLBAvatarImporter.loadRiggedAvatar(
            from: validGLTFURL,
            packageRootURL: packageRoot,
            device: device
        )
        XCTAssertEqual(loaded.totalTriangles, 1)
        let loadedMat = try XCTUnwrap(loaded.parts.first?.node.mesh?.submeshes.first?.material)
        XCTAssertNotNil(loadedMat.albedoTexture, "Texture at '../textures/albedo.png' inside packageRootURL must load cleanly")

        // (b) End-to-end folder import + reload via ImportedAssetLibrary succeeds cleanly!
        let library = ImportedAssetLibrary(registry: AssetImporterRegistry(), storageDirectory: libraryStorage)
        let record = try await library.importFiles(at: [packageRoot], device: device)
        XCTAssertEqual(record.triangleCount, 1)
        let reloaded = try await library.loadContent(for: record, device: device)
        XCTAssertNotNil(reloaded.rootNode.worldBounds(), "Reloaded nested .gltf package from library must have valid geometry")

        // (c) Without `packageRootURL`, traversing above `models/` stays strictly blocked!
        XCTAssertThrowsError(
            try GLBAvatarImporter.loadRiggedAvatar(from: validGLTFURL, device: device),
            "Default containment without packageRootURL must still block '../' traversal above glTF directory"
        )

        // (d) Even WITH `packageRootURL`, escaping outside `packageRootURL` (`../../outside.bin`) MUST be rejected!
        let escapeGLTFURL = modelsDir.appendingPathComponent("escape.gltf", isDirectory: false)
        try makeGLTFJSON(bufferURI: "../../outside.bin", imageURI: "../textures/albedo.png").write(to: escapeGLTFURL)
        XCTAssertThrowsError(
            try GLBAvatarImporter.loadRiggedAvatar(from: escapeGLTFURL, packageRootURL: packageRoot, device: device),
            "URI escaping packageRootURL ('../../outside.bin') must be strictly rejected even when target file exists"
        )
    }

    @MainActor
    func testBilateralSplitMorphTargetsMergeBothSidesWhileDeduplicatingAliases() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        func buildMorphGLB(targetNames: [String], deltas: [[SIMD3<Float>]]) throws -> Data {
            var bin = Data()
            var bufferViews: [[String: Any]] = []
            var accessors: [[String: Any]] = []

            func addBV(_ bytes: Data) -> Int {
                pad4(&bin, byte: 0)
                let off = bin.count
                bin.append(bytes)
                let idx = bufferViews.count
                bufferViews.append(["buffer": 0, "byteOffset": off, "byteLength": bytes.count])
                return idx
            }
            func addVec3(_ arr: [SIMD3<Float>]) -> Int {
                var d = Data()
                for v in arr { appendFloatLE(v.x, to: &d); appendFloatLE(v.y, to: &d); appendFloatLE(v.z, to: &d) }
                let bv = addBV(d)
                let idx = accessors.count
                accessors.append(["bufferView": bv, "componentType": 5126, "count": arr.count, "type": "VEC3"])
                return idx
            }
            func addIdx(_ arr: [UInt16]) -> Int {
                var d = Data()
                for v in arr { appendUInt16LE(v, to: &d) }
                let bv = addBV(d)
                let idx = accessors.count
                accessors.append(["bufferView": bv, "componentType": 5123, "count": arr.count, "type": "SCALAR"])
                return idx
            }

            let positions: [SIMD3<Float>] = [
                SIMD3(-0.02, 0.04, 0.01), // v0: left brow / left mouth
                SIMD3( 0.02, 0.04, 0.01), // v1: right brow
                SIMD3(-0.03, 0.02, 0.01), // v2: left cheek
                SIMD3( 0.03, 0.02, 0.01)  // v3: right cheek
            ]
            let normals = [SIMD3<Float>](repeating: SIMD3(0, 0, 1), count: 4)
            let posAcc = addVec3(positions)
            let normAcc = addVec3(normals)
            let idxAcc = addIdx([0, 1, 2, 1, 3, 2])
            let targetDicts: [[String: Int]] = deltas.map { ["POSITION": addVec3($0)] }

            let json: [String: Any] = [
                "asset": ["version": "2.0"],
                "scene": 0,
                "scenes": [["nodes": [0]]],
                "nodes": [["name": "Face", "mesh": 0]],
                "meshes": [[
                    "name": "FaceMesh",
                    "extras": ["targetNames": targetNames],
                    "primitives": [[
                        "attributes": ["POSITION": posAcc, "NORMAL": normAcc],
                        "indices": idxAcc,
                        "targets": targetDicts
                    ]]
                ]],
                "buffers": [["byteLength": bin.count]],
                "bufferViews": bufferViews,
                "accessors": accessors
            ]
            return try packGLB(jsonObject: json, binChunk: bin)
        }

        // Case 1: Complementary L+R splits on bilateral channels (`browInnerUp_L`+`browInnerUp_R`, `cheekPuff_L`+`cheekPuff_R`)
        // alongside a duplicate left split (`browInnerUpLeft`) and duplicate sided alias (`mouthSmileLeft` + `mouthSmile_L`).
        let splitGLB = try buildMorphGLB(
            targetNames: [
                "browInnerUp_L",
                "browInnerUp_R",
                "browInnerUpLeft",   // duplicate left split -> must be skipped
                "cheekPuff_L",
                "cheekPuff_R",
                "mouthSmileLeft",
                "mouthSmile_L"       // duplicate sided alias -> must be skipped
            ],
            deltas: [
                [SIMD3(0, 0.01, 0), .zero, .zero, .zero],  // browInnerUp_L -> v0
                [.zero, SIMD3(0, 0.01, 0), .zero, .zero],  // browInnerUp_R -> v1
                [SIMD3(0, 0.05, 0), .zero, .zero, .zero],  // duplicate left -> skipped
                [.zero, .zero, SIMD3(-0.02, 0, 0), .zero], // cheekPuff_L -> v2
                [.zero, .zero, .zero, SIMD3(0.02, 0, 0)],  // cheekPuff_R -> v3
                [SIMD3(0, 0, 0.03), .zero, .zero, .zero],  // mouthSmileLeft -> v0
                [SIMD3(0, 0, 0.09), .zero, .zero, .zero]   // duplicate alias -> skipped
            ]
        )

        let loaded = try GLBAvatarImporter.loadRiggedAvatar(from: splitGLB, baseURL: nil, name: "SplitMorphs", device: device)
        let part = try XCTUnwrap(loaded.parts.first)
        let mesh = try XCTUnwrap(part.node.mesh)
        let morphSet = try XCTUnwrap(mesh.morphTargetSet)

        XCTAssertEqual(morphSet.matchedChannelCount, 3)
        XCTAssertEqual(morphSet.arkitChannelMap, [
            ARKitBlendShapeIndex.browInnerUp.rawValue,
            ARKitBlendShapeIndex.browInnerUp.rawValue,
            -1,
            ARKitBlendShapeIndex.cheekPuff.rawValue,
            ARKitBlendShapeIndex.cheekPuff.rawValue,
            ARKitBlendShapeIndex.mouthSmileLeft.rawValue,
            -1
        ])

        // Execute Pass 0 GPU deformation and assert BOTH sides deform while duplicates do not double-apply!
        let renderer = try StageRenderer(device: device)
        var weights = [Float](repeating: 0, count: 52)
        weights[ARKitBlendShapeIndex.browInnerUp.rawValue] = 1.0
        weights[ARKitBlendShapeIndex.cheekPuff.rawValue] = 1.0
        weights[ARKitBlendShapeIndex.mouthSmileLeft.rawValue] = 1.0
        part.node.blendshapeWeights = weights

        XCTAssertTrue(renderer.runDeformationPassNow(for: loaded.rootNode))
        let basePtr = mesh.vertexBuffer.contents().assumingMemoryBound(to: StageVertex.self)
        let defPtr = try XCTUnwrap(mesh.deformedVertexBuffer).contents().assumingMemoryBound(to: StageVertex.self)

        XCTAssertEqual(defPtr[0].position.y - basePtr[0].position.y, 0.01, accuracy: 1e-3, "Left brow must lift once (duplicate browInnerUpLeft skipped)")
        XCTAssertEqual(defPtr[1].position.y - basePtr[1].position.y, 0.01, accuracy: 1e-3, "Right brow must ALSO lift under shared browInnerUp")
        XCTAssertEqual(defPtr[2].position.x - basePtr[2].position.x, -0.02, accuracy: 1e-3, "Left cheek puff must remain active")
        XCTAssertEqual(defPtr[3].position.x - basePtr[3].position.x, 0.02, accuracy: 1e-3, "Right cheek puff must ALSO remain active")
        XCTAssertEqual(defPtr[0].position.z - basePtr[0].position.z, 0.03, accuracy: 1e-3, "Duplicate mouthSmile_L alias must not double-apply")

        // Case 2: Unified bilateral target followed by split targets -> splits must be skipped to prevent double-apply
        let unifiedFirstGLB = try buildMorphGLB(
            targetNames: ["browInnerUp", "browInnerUp_L", "browInnerUp_R"],
            deltas: [
                [SIMD3(0, 0.01, 0), SIMD3(0, 0.01, 0), .zero, .zero],
                [SIMD3(0, 0.01, 0), .zero, .zero, .zero],
                [.zero, SIMD3(0, 0.01, 0), .zero, .zero]
            ]
        )
        let unifiedLoaded = try GLBAvatarImporter.loadRiggedAvatar(from: unifiedFirstGLB, baseURL: nil, name: "UnifiedFirst", device: device)
        let unifiedMorph = try XCTUnwrap(unifiedLoaded.parts.first?.node.mesh?.morphTargetSet)
        XCTAssertEqual(unifiedMorph.arkitChannelMap, [ARKitBlendShapeIndex.browInnerUp.rawValue, -1, -1])
    }

    func testGLBExplicitTangentAndComputedTangentMatchAcrossStandardAndMirroredUVs() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        // Three front-facing quads (+Z normal) verifying glTF 2.0 §3.7.2.1 MikkTSpace handedness (`B = cross(N, T) * w == +dP/dv`):
        // - Island A (verts 0..3): standard top-left glTF UVs (0,1)->(1,1)->(1,0)->(0,0) -> T=(+1,0,0), +dP/dv=(0,-1,0), w=-1.0
        // - Island B (verts 4..7): U-mirrored glTF UVs        (1,1)->(0,1)->(0,0)->(1,0) -> T=(-1,0,0), +dP/dv=(0,-1,0), w=+1.0
        // - Island C (verts 8..11): V-flipped glTF UVs        (0,0)->(1,0)->(1,1)->(0,1) -> T=(+1,0,0), +dP/dv=(0,+1,0), w=+1.0
        let positions: [SIMD3<Float>] = [
            // Island A (standard top-left glTF UV)
            SIMD3(0, 0, 0), SIMD3(1, 0, 0), SIMD3(1, 1, 0), SIMD3(0, 1, 0),
            // Island B (U-mirrored UV)
            SIMD3(2, 0, 0), SIMD3(3, 0, 0), SIMD3(3, 1, 0), SIMD3(2, 1, 0),
            // Island C (V-flipped UV)
            SIMD3(4, 0, 0), SIMD3(5, 0, 0), SIMD3(5, 1, 0), SIMD3(4, 1, 0)
        ]
        let normals = [SIMD3<Float>](repeating: SIMD3(0, 0, 1), count: 12)
        let uvs: [SIMD2<Float>] = [
            // Island A: standard glTF top-down (0,1) bottom-left -> (1,0) top-right
            SIMD2(0, 1), SIMD2(1, 1), SIMD2(1, 0), SIMD2(0, 0),
            // Island B: U-mirrored (1,1) bottom-left -> (0,0) top-right
            SIMD2(1, 1), SIMD2(0, 1), SIMD2(0, 0), SIMD2(1, 0),
            // Island C: V-flipped (0,0) bottom-left -> (1,1) top-right
            SIMD2(0, 0), SIMD2(1, 0), SIMD2(1, 1), SIMD2(0, 1)
        ]
        let explicitTangents: [SIMD4<Float>] = [
            SIMD4( 1, 0, 0, -1), SIMD4( 1, 0, 0, -1), SIMD4( 1, 0, 0, -1), SIMD4( 1, 0, 0, -1),
            SIMD4(-1, 0, 0,  1), SIMD4(-1, 0, 0,  1), SIMD4(-1, 0, 0,  1), SIMD4(-1, 0, 0,  1),
            SIMD4( 1, 0, 0,  1), SIMD4( 1, 0, 0,  1), SIMD4( 1, 0, 0,  1), SIMD4( 1, 0, 0,  1)
        ]
        let expectedBitangentY: [Float] = [
            -1, -1, -1, -1,
            -1, -1, -1, -1,
             1,  1,  1,  1
        ]
        let indices: [UInt16] = [
            0, 1, 2, 0, 2, 3,
            4, 5, 6, 4, 6, 7,
            8, 9, 10, 8, 10, 11
        ]

        func buildQuadGLB(includeTangents: Bool) throws -> Data {
            var bin = Data()
            var bufferViews: [[String: Any]] = []
            var accessors: [[String: Any]] = []

            func addBV(_ bytes: Data) -> Int {
                pad4(&bin, byte: 0)
                let off = bin.count
                bin.append(bytes)
                let idx = bufferViews.count
                bufferViews.append(["buffer": 0, "byteOffset": off, "byteLength": bytes.count])
                return idx
            }
            func addVec3(_ arr: [SIMD3<Float>]) -> Int {
                var d = Data()
                for v in arr { appendFloatLE(v.x, to: &d); appendFloatLE(v.y, to: &d); appendFloatLE(v.z, to: &d) }
                let bv = addBV(d)
                let idx = accessors.count
                accessors.append(["bufferView": bv, "componentType": 5126, "count": arr.count, "type": "VEC3"])
                return idx
            }
            func addVec2(_ arr: [SIMD2<Float>]) -> Int {
                var d = Data()
                for v in arr { appendFloatLE(v.x, to: &d); appendFloatLE(v.y, to: &d) }
                let bv = addBV(d)
                let idx = accessors.count
                accessors.append(["bufferView": bv, "componentType": 5126, "count": arr.count, "type": "VEC2"])
                return idx
            }
            func addVec4(_ arr: [SIMD4<Float>]) -> Int {
                var d = Data()
                for v in arr { appendFloatLE(v.x, to: &d); appendFloatLE(v.y, to: &d); appendFloatLE(v.z, to: &d); appendFloatLE(v.w, to: &d) }
                let bv = addBV(d)
                let idx = accessors.count
                accessors.append(["bufferView": bv, "componentType": 5126, "count": arr.count, "type": "VEC4"])
                return idx
            }
            func addIdx(_ arr: [UInt16]) -> Int {
                var d = Data()
                for v in arr { appendUInt16LE(v, to: &d) }
                let bv = addBV(d)
                let idx = accessors.count
                accessors.append(["bufferView": bv, "componentType": 5123, "count": arr.count, "type": "SCALAR"])
                return idx
            }

            var attrs: [String: Int] = [
                "POSITION": addVec3(positions),
                "NORMAL": addVec3(normals),
                "TEXCOORD_0": addVec2(uvs)
            ]
            if includeTangents {
                attrs["TANGENT"] = addVec4(explicitTangents)
            }
            let idxAcc = addIdx(indices)

            let json: [String: Any] = [
                "asset": ["version": "2.0"],
                "scene": 0,
                "scenes": [["nodes": [0]]],
                "nodes": [["name": "TangentQuad", "mesh": 0]],
                "meshes": [[
                    "name": "TangentQuadMesh",
                    "primitives": [["attributes": attrs, "indices": idxAcc]]
                ]],
                "buffers": [["byteLength": bin.count]],
                "bufferViews": bufferViews,
                "accessors": accessors
            ]
            return try packGLB(jsonObject: json, binChunk: bin)
        }

        let withTangents = try GLBAvatarImporter.loadRiggedAvatar(
            from: buildQuadGLB(includeTangents: true),
            baseURL: nil,
            name: "WithTangent",
            device: device
        )
        let withoutTangents = try GLBAvatarImporter.loadRiggedAvatar(
            from: buildQuadGLB(includeTangents: false),
            baseURL: nil,
            name: "WithoutTangent",
            device: device
        )

        let meshExplicit = try XCTUnwrap(withTangents.parts.first?.node.mesh)
        let meshComputed = try XCTUnwrap(withoutTangents.parts.first?.node.mesh)
        XCTAssertEqual(meshExplicit.vertexCount, 12)
        XCTAssertEqual(meshComputed.vertexCount, 12)

        let ptrE = meshExplicit.vertexBuffer.contents().assumingMemoryBound(to: StageVertex.self)
        let ptrC = meshComputed.vertexBuffer.contents().assumingMemoryBound(to: StageVertex.self)

        let mapN = simd_normalize(SIMD3<Float>(0.25, 0.65, 0.72))

        for i in 0..<12 {
            let te = ptrE[i].tangent
            let tc = ptrC[i].tangent
            XCTAssertEqual(tc.x, te.x, accuracy: 1e-4, "Vertex \(i) computed tangent.x must match explicit glTF TANGENT")
            XCTAssertEqual(tc.y, te.y, accuracy: 1e-4, "Vertex \(i) computed tangent.y must match explicit glTF TANGENT")
            XCTAssertEqual(tc.z, te.z, accuracy: 1e-4, "Vertex \(i) computed tangent.z must match explicit glTF TANGENT")
            XCTAssertEqual(tc.w, te.w, accuracy: 1e-4, "Vertex \(i) computed tangent handedness must match explicit glTF TANGENT")

            // Verify exact StageShaders.metal TBN reconstruction produces identical bitangent (+dP/dv) and normal in both exports
            let n = ptrC[i].normal3
            let tE = SIMD3<Float>(te.x, te.y, te.z)
            let bE = simd_cross(n, tE) * (te.w < 0 ? -1.0 : 1.0)
            let nE = simd_normalize(tE * mapN.x + bE * mapN.y + n * mapN.z)

            let tC = SIMD3<Float>(tc.x, tc.y, tc.z)
            let bC = simd_cross(n, tC) * (tc.w < 0 ? -1.0 : 1.0)
            let nC = simd_normalize(tC * mapN.x + bC * mapN.y + n * mapN.z)

            XCTAssertEqual(bC.y, expectedBitangentY[i], accuracy: 1e-4, "Reconstructed bitangent must align with +dP/dv on vertex \(i)")
            XCTAssertLessThan(simd_distance(nC, nE), 1e-4, "Normal-mapped surface normal must be identical with or without explicit TANGENT")
        }
    }
}
