import Metal
import UIKit
import XCTest
import simd
@testable import Ghostlight

final class StageNormalizerTests: XCTestCase {

    // MARK: - Helpers

    private func transformAABB(
        minPt: SIMD3<Float>,
        maxPt: SIMD3<Float>,
        by matrix: simd_float4x4
    ) -> (min: SIMD3<Float>, max: SIMD3<Float>) {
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

        var outMin = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var outMax = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for c in corners {
            let v = matrix * SIMD4<Float>(c.x, c.y, c.z, 1.0)
            let p = SIMD3<Float>(v.x, v.y, v.z)
            outMin = simd_min(outMin, p)
            outMax = simd_max(outMax, p)
        }
        return (outMin, outMax)
    }

    private func makeTinyPNGData(color: UIColor) -> Data {
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        let renderer = UIGraphicsImageRenderer(size: CGSize(width: 4, height: 4), format: format)
        let image = renderer.image { ctx in
            color.setFill()
            ctx.fill(CGRect(x: 0, y: 0, width: 4, height: 4))
        }
        return image.pngData() ?? Data()
    }

    // MARK: - Format-Aware Up-Axis Defaults

    func testDefaultUpAxisByExtension() {
        XCTAssertEqual(StageNormalizer.defaultUpAxis(forFileExtension: "stl"), .zUp)
        XCTAssertEqual(StageNormalizer.defaultUpAxis(forFileExtension: ".STL"), .zUp)
        XCTAssertEqual(StageNormalizer.defaultUpAxis(forFileExtension: "3mf"), .zUp)
        XCTAssertEqual(StageNormalizer.defaultUpAxis(forFileExtension: ".3MF"), .zUp)

        for yUpExt in ["usdz", "usd", "usda", "usdc", "obj", "ply", "abc", "glb", "gltf"] {
            XCTAssertEqual(
                StageNormalizer.defaultUpAxis(forFileExtension: yUpExt),
                .yUp,
                "Expected .\(yUpExt) to default to Y-up"
            )
        }
    }

    // MARK: - Y-Up Normalization (Grounding, XZ Centering, Envelope Fit, Aspect Preservation)

    func testYUpNormalizationGroundsCentersAndFitsEnvelope() {
        let geometry = FoldedStageGeometry()
        let envelope = SafeStageEnvelope.sculpture(for: geometry)

        let testCases: [(SIMD3<Float>, SIMD3<Float>, String)] = [
            // Large floating off-center CAD object
            (SIMD3<Float>(10.0, 25.0, -40.0), SIMD3<Float>(30.0, 65.0, -20.0), "LargeFloatingTall"),
            // Underground wide slab
            (SIMD3<Float>(-200.0, -50.0, -30.0), SIMD3<Float>(200.0, -10.0, 30.0), "UndergroundWideSlab"),
            // Microscopic millimeter object
            (SIMD3<Float>(-0.0005, 0.0002, -0.0008), SIMD3<Float>(0.0005, 0.0012, 0.0004), "MicroscopicObject"),
            // Deep narrow needle along Z
            (SIMD3<Float>(-2.0, -5.0, 100.0), SIMD3<Float>(2.0, 5.0, 300.0), "DeepZNeedle")
        ]

        for (bMin, bMax, label) in testCases {
            let transform = StageNormalizer.computeNormalizationTransform(
                boundsMin: bMin,
                boundsMax: bMax,
                upAxis: .yUp,
                envelope: envelope
            )
            let result = transformAABB(minPt: bMin, maxPt: bMax, by: transform)
            let eps: Float = 1e-4

            // Grounded strictly at floor y = 0 (envelope.minBounds.y)
            XCTAssertEqual(result.min.y, envelope.minBounds.y, accuracy: eps, "\(label): min.y must sit on floor")

            // Centered in XZ on envelope.center
            let resCenterX = 0.5 * (result.min.x + result.max.x)
            let resCenterZ = 0.5 * (result.min.z + result.max.z)
            XCTAssertEqual(resCenterX, envelope.center.x, accuracy: eps, "\(label): X must be centered")
            XCTAssertEqual(resCenterZ, envelope.center.z, accuracy: eps, "\(label): Z must be centered")

            // Strictly contained inside SafeStageEnvelope
            XCTAssertGreaterThanOrEqual(result.min.x, envelope.minBounds.x - eps, "\(label): min.x out of envelope")
            XCTAssertLessThanOrEqual(result.max.x, envelope.maxBounds.x + eps, "\(label): max.x out of envelope")
            XCTAssertGreaterThanOrEqual(result.min.y, envelope.minBounds.y - eps, "\(label): min.y out of envelope")
            XCTAssertLessThanOrEqual(result.max.y, envelope.maxBounds.y + eps, "\(label): max.y out of envelope")
            XCTAssertGreaterThanOrEqual(result.min.z, envelope.minBounds.z - eps, "\(label): min.z out of envelope")
            XCTAssertLessThanOrEqual(result.max.z, envelope.maxBounds.z + eps, "\(label): max.z out of envelope")

            // At least one axis fills the envelope snugly (optimal uniform scale)
            let resSize = result.max - result.min
            let fillRatios = resSize / envelope.size
            let maxFill = max(fillRatios.x, max(fillRatios.y, fillRatios.z))
            XCTAssertEqual(maxFill, 1.0, accuracy: 1e-3, "\(label): should fill tightest envelope axis")

            // Aspect ratio preserved identically (uniform scale)
            let origSize = bMax - bMin
            let scaleX = resSize.x / origSize.x
            let scaleY = resSize.y / origSize.y
            let scaleZ = resSize.z / origSize.z
            XCTAssertEqual(scaleX, scaleY, accuracy: 1e-4, "\(label): non-uniform X/Y scale")
            XCTAssertEqual(scaleY, scaleZ, accuracy: 1e-4, "\(label): non-uniform Y/Z scale")

            // Preserves right-handedness (positive determinant)
            let upper = simd_float3x3(
                SIMD3<Float>(transform.columns.0.x, transform.columns.0.y, transform.columns.0.z),
                SIMD3<Float>(transform.columns.1.x, transform.columns.1.y, transform.columns.1.z),
                SIMD3<Float>(transform.columns.2.x, transform.columns.2.y, transform.columns.2.z)
            )
            XCTAssertGreaterThan(simd_determinant(upper), 0.0, "\(label): must remain right-handed")
        }
    }

    // MARK: - Z-Up Rotation & Normalization (STL / 3MF)

    func testZUpRotationMapsZToYAndGroundsCleanly() {
        let geometry = FoldedStageGeometry()
        let envelope = SafeStageEnvelope.stageWide(for: geometry)

        // Tall Z-up STL sculpture: width (X) = 20, depth (Y) = 10, height (Z) = 100 starting at z = 15
        let bMin = SIMD3<Float>(-10.0, -5.0, 15.0)
        let bMax = SIMD3<Float>(10.0, 5.0, 115.0)

        let transform = StageNormalizer.computeNormalizationTransform(
            boundsMin: bMin,
            boundsMax: bMax,
            upAxis: .zUp,
            envelope: envelope
        )

        let result = transformAABB(minPt: bMin, maxPt: bMax, by: transform)
        let resSize = result.max - result.min
        let eps: Float = 1e-4

        // After -90 deg X rotation, old Z (100) becomes new Y height, old X (20) stays X, old Y (10) becomes new Z
        XCTAssertGreaterThan(resSize.y, resSize.x * 4.5, "Old Z height must map to vertical +Y axis")
        XCTAssertEqual(resSize.y / resSize.x, 5.0, accuracy: 1e-3)
        XCTAssertEqual(resSize.x / resSize.z, 2.0, accuracy: 1e-3)

        // Verify the base point (0, 0, 15) maps to floor y = 0 and tip (0, 0, 115) maps to top y > 0
        let baseWorld = transform * SIMD4<Float>(0, 0, 15, 1)
        let tipWorld = transform * SIMD4<Float>(0, 0, 115, 1)
        XCTAssertEqual(baseWorld.y, 0.0, accuracy: eps, "Old +Z minimum must land on floor y = 0")
        XCTAssertEqual(tipWorld.y, resSize.y, accuracy: eps, "Old +Z maximum must point straight up to +Y")

        // Strictly inside envelope & centered in XZ
        XCTAssertEqual(0.5 * (result.min.x + result.max.x), envelope.center.x, accuracy: eps)
        XCTAssertEqual(0.5 * (result.min.z + result.max.z), envelope.center.z, accuracy: eps)
        XCTAssertLessThanOrEqual(result.max.y, envelope.maxBounds.y + eps)
        XCTAssertLessThanOrEqual(result.max.x, envelope.maxBounds.x + eps)
        XCTAssertLessThanOrEqual(result.max.z, envelope.maxBounds.z + eps)

        // Determinant positive (no mirroring)
        let upper = simd_float3x3(
            SIMD3<Float>(transform.columns.0.x, transform.columns.0.y, transform.columns.0.z),
            SIMD3<Float>(transform.columns.1.x, transform.columns.1.y, transform.columns.1.z),
            SIMD3<Float>(transform.columns.2.x, transform.columns.2.y, transform.columns.2.z)
        )
        XCTAssertGreaterThan(simd_determinant(upper), 0.0)
    }

    // MARK: - Crease-Preserving Normal Smoothing

    func testSmoothNormalsKeepCube90DegreeCornersSharp() {
        // Build an unindexed 36-vertex STL-style unit cube (each triangle owns unique vertex indices)
        let corners: [SIMD3<Float>] = [
            SIMD3<Float>(0, 0, 0), // 0
            SIMD3<Float>(1, 0, 0), // 1
            SIMD3<Float>(1, 1, 0), // 2
            SIMD3<Float>(0, 1, 0), // 3
            SIMD3<Float>(0, 0, 1), // 4
            SIMD3<Float>(1, 0, 1), // 5
            SIMD3<Float>(1, 1, 1), // 6
            SIMD3<Float>(0, 1, 1)  // 7
        ]

        // 12 outward CCW triangles (2 per face) with expected face normals
        let faces: [(Int, Int, Int, SIMD3<Float>)] = [
            // Front (+Z)
            (4, 5, 6, SIMD3<Float>(0, 0, 1)),
            (4, 6, 7, SIMD3<Float>(0, 0, 1)),
            // Back (-Z)
            (1, 0, 3, SIMD3<Float>(0, 0, -1)),
            (1, 3, 2, SIMD3<Float>(0, 0, -1)),
            // Right (+X)
            (5, 1, 2, SIMD3<Float>(1, 0, 0)),
            (5, 2, 6, SIMD3<Float>(1, 0, 0)),
            // Left (-X)
            (0, 4, 7, SIMD3<Float>(-1, 0, 0)),
            (0, 7, 3, SIMD3<Float>(-1, 0, 0)),
            // Top (+Y)
            (7, 6, 2, SIMD3<Float>(0, 1, 0)),
            (7, 2, 3, SIMD3<Float>(0, 1, 0)),
            // Bottom (-Y)
            (0, 1, 5, SIMD3<Float>(0, -1, 0)),
            (0, 5, 4, SIMD3<Float>(0, -1, 0))
        ]

        var positions: [SIMD3<Float>] = []
        var indices: [UInt32] = []
        var expected: [SIMD3<Float>] = []

        for (a, b, c, n) in faces {
            let base = UInt32(positions.count)
            positions.append(contentsOf: [corners[a], corners[b], corners[c]])
            indices.append(contentsOf: [base, base + 1, base + 2])
            expected.append(contentsOf: [n, n, n])
        }

        let computed = StageNormalizer.computeSmoothNormals(
            positions: positions,
            indices: indices,
            creaseCosineThreshold: 0.64
        )

        XCTAssertEqual(computed.count, positions.count)
        for i in 0..<computed.count {
            XCTAssertEqual(computed[i].x, expected[i].x, accuracy: 1e-4, "Vertex \(i) X normal should stay sharp")
            XCTAssertEqual(computed[i].y, expected[i].y, accuracy: 1e-4, "Vertex \(i) Y normal should stay sharp")
            XCTAssertEqual(computed[i].z, expected[i].z, accuracy: 1e-4, "Vertex \(i) Z normal should stay sharp")
        }
    }

    func testSmoothNormalsBlendCurvedSurfaceAcrossUnindexedSTLSeam() {
        // Two equal-area triangles meeting along the Y axis bent by 20 degrees (cos 20° ≈ 0.94 >= 0.64)
        // Stored as unindexed STL soup (6 distinct vertices, shared seam at x = 0 duplicated!)
        let bendRad: Float = 20.0 * (.pi / 180.0)

        let t0a = SIMD3<Float>(-1, 0, 0)
        let t0b = SIMD3<Float>(0, 0, 0)
        let t0c = SIMD3<Float>(0, 1, 0)

        let t1a = SIMD3<Float>(0, 0, 0)
        let t1b = SIMD3<Float>(cos(bendRad), 0, -sin(bendRad))
        let t1c = SIMD3<Float>(0, 1, 0)

        let positions = [t0a, t0b, t0c, t1a, t1b, t1c]
        let indices: [UInt32] = [0, 1, 2, 3, 4, 5]

        let normals = StageNormalizer.computeSmoothNormals(
            positions: positions,
            indices: indices,
            creaseCosineThreshold: 0.64
        )

        let n0 = SIMD3<Float>(0, 0, 1)
        let n1 = SIMD3<Float>(sin(bendRad), 0, cos(bendRad))
        let bisector = simd_normalize(n0 + n1)

        XCTAssertEqual(simd_dot(normals[0], n0), 1.0, accuracy: 1e-4)
        XCTAssertEqual(simd_dot(normals[4], n1), 1.0, accuracy: 1e-4)

        for seamIdx in [1, 2, 3, 5] {
            XCTAssertEqual(normals[seamIdx].x, bisector.x, accuracy: 1e-4, "Seam vertex \(seamIdx) should smooth")
            XCTAssertEqual(normals[seamIdx].y, bisector.y, accuracy: 1e-4, "Seam vertex \(seamIdx) should smooth")
            XCTAssertEqual(normals[seamIdx].z, bisector.z, accuracy: 1e-4, "Seam vertex \(seamIdx) should smooth")
        }
    }

    func testSmoothNormalsRespectCreaseThresholdBoundary() {
        let bendRad: Float = 60.0 * (.pi / 180.0)
        let positions: [SIMD3<Float>] = [
            SIMD3<Float>(-1, 0, 0),
            SIMD3<Float>(0, 0, 0),
            SIMD3<Float>(0, 1, 0),
            SIMD3<Float>(0, 0, 0),
            SIMD3<Float>(cos(bendRad), 0, -sin(bendRad)),
            SIMD3<Float>(0, 1, 0)
        ]
        let indices: [UInt32] = [0, 1, 2, 3, 4, 5]

        let n0 = SIMD3<Float>(0, 0, 1)
        let n1 = SIMD3<Float>(sin(bendRad), 0, cos(bendRad))
        let bisector = simd_normalize(n0 + n1)

        let sharpNormals = StageNormalizer.computeSmoothNormals(
            positions: positions,
            indices: indices,
            creaseCosineThreshold: 0.64
        )
        XCTAssertEqual(simd_dot(sharpNormals[1], n0), 1.0, accuracy: 1e-4, "60 deg crease must stay sharp at 0.64")
        XCTAssertEqual(simd_dot(sharpNormals[3], n1), 1.0, accuracy: 1e-4, "60 deg crease must stay sharp at 0.64")

        let smoothNormals = StageNormalizer.computeSmoothNormals(
            positions: positions,
            indices: indices,
            creaseCosineThreshold: 0.40
        )
        XCTAssertEqual(simd_dot(smoothNormals[1], bisector), 1.0, accuracy: 1e-4, "60 deg bend should smooth at 0.40")
        XCTAssertEqual(simd_dot(smoothNormals[3], bisector), 1.0, accuracy: 1e-4, "60 deg bend should smooth at 0.40")
    }

    func testSmoothNormalsHandleEmptyAndDegenerateInputsSafely() {
        XCTAssertTrue(StageNormalizer.computeSmoothNormals(positions: [], indices: []).isEmpty)

        let degenPositions = [SIMD3<Float>(0, 0, 0), SIMD3<Float>(1, 0, 0), SIMD3<Float>(2, 0, 0)]
        let degenNormals = StageNormalizer.computeSmoothNormals(positions: degenPositions, indices: [0, 1, 2])
        XCTAssertEqual(degenNormals.count, 3)
        for n in degenNormals {
            XCTAssertTrue(n.x.isFinite && n.y.isFinite && n.z.isFinite)
            XCTAssertEqual(simd_length(n), 1.0, accuracy: 1e-4)
        }
    }

    // MARK: - Regression #1 [P1 Security]: Crafted Huge Finite Coordinates Never Trap or Overflow

    func testSmoothNormalsAndNormalizationHandleExtremeCraftedCoordinatesWithoutTrapping() {
        // Case A: Huge offset with unit triangle extent (previously trapped Int64 conversion!)
        let offsetPositions: [SIMD3<Float>] = [
            SIMD3<Float>(1e20, 0, 0),
            SIMD3<Float>(1e20, 1, 0),
            SIMD3<Float>(1e20, 0, 1)
        ]
        let offsetNormals = StageNormalizer.computeSmoothNormals(
            positions: offsetPositions,
            indices: [0, 1, 2]
        )
        XCTAssertEqual(offsetNormals.count, 3)
        for n in offsetNormals {
            XCTAssertTrue(n.x.isFinite && n.y.isFinite && n.z.isFinite)
            XCTAssertEqual(n.x, 1.0, accuracy: 1e-4, "Triangle in YZ plane at x=1e20 must have +X normal")
            XCTAssertEqual(n.y, 0.0, accuracy: 1e-4)
            XCTAssertEqual(n.z, 0.0, accuracy: 1e-4)
        }

        // Case B: Extreme ±1e38 span coordinates (would overflow Float32 subtraction & cross product!)
        let extremePositions: [SIMD3<Float>] = [
            SIMD3<Float>(-1e38, -1e38, -1e38),
            SIMD3<Float>(1e38, -1e38, -1e38),
            SIMD3<Float>(-1e38, 1e38, -1e38)
        ]
        let extremeNormals = StageNormalizer.computeSmoothNormals(
            positions: extremePositions,
            indices: [0, 1, 2]
        )
        XCTAssertEqual(extremeNormals.count, 3)
        for n in extremeNormals {
            XCTAssertTrue(n.x.isFinite && n.y.isFinite && n.z.isFinite)
            XCTAssertEqual(n.x, 0.0, accuracy: 1e-4)
            XCTAssertEqual(n.y, 0.0, accuracy: 1e-4)
            XCTAssertEqual(n.z, 1.0, accuracy: 1e-4, "Extreme ±1e38 XY triangle must yield finite +Z normal")
        }

        // Normalization transform must also remain strictly finite on extreme ±1e38 bounds
        let env = SafeStageEnvelope.sculpture(for: FoldedStageGeometry())
        let extremeTransform = StageNormalizer.computeNormalizationTransform(
            boundsMin: SIMD3<Float>(-1e38, -1e38, -1e38),
            boundsMax: SIMD3<Float>(1e38, 1e38, 1e38),
            upAxis: .zUp,
            envelope: env
        )
        for col in [extremeTransform.columns.0, extremeTransform.columns.1, extremeTransform.columns.2, extremeTransform.columns.3] {
            XCTAssertTrue(col.x.isFinite && col.y.isFinite && col.z.isFinite && col.w.isFinite)
        }
    }

    // MARK: - Regression #4 [P1]: OBJ+MTL+Texture & USDA Companion Preservation Across Restart

    @MainActor
    func testImportedAssetLibraryPreservesOBJAndUSDACompanionsAcrossReload() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        let fm = FileManager.default
        let tempRoot = fm.temporaryDirectory.appendingPathComponent("GhostlightCompanionTest-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tempRoot) }

        let libDir = tempRoot.appendingPathComponent("Library", isDirectory: true)
        let objSourceDir = tempRoot.appendingPathComponent("SourceOBJ", isDirectory: true)
        let objTexturesDir = objSourceDir.appendingPathComponent("textures", isDirectory: true)
        try fm.createDirectory(at: objTexturesDir, withIntermediateDirectories: true)

        // Secret file outside SourceOBJ to verify path-traversal ("../outside.png") is rejected
        let outsideSecretURL = tempRoot.appendingPathComponent("outside_secret.png")
        try makeTinyPNGData(color: .red).write(to: outsideSecretURL)

        let albedoURL = objTexturesDir.appendingPathComponent("albedo.png")
        let normalURL = objTexturesDir.appendingPathComponent("normal.png")
        try makeTinyPNGData(color: .cyan).write(to: albedoURL)
        try makeTinyPNGData(color: .blue).write(to: normalURL)

        let mtlText = """
        newmtl TestMat
        Kd 0.9 0.9 0.9
        map_Kd textures/albedo.png
        map_bump -bm 1.0 textures/normal.png
        map_Ks ../outside_secret.png
        """
        try mtlText.write(to: objSourceDir.appendingPathComponent("sculpture.mtl"), atomically: true, encoding: .utf8)

        let objText = """
        mtllib sculpture.mtl
        v 0 0 0
        v 1 0 0
        v 0 1 0
        vt 0 0
        vt 1 0
        vt 0 1
        usemtl TestMat
        f 1/1 2/2 3/3
        """
        let objURL = objSourceDir.appendingPathComponent("sculpture.obj")
        try objText.write(to: objURL, atomically: true, encoding: .utf8)

        let library = ImportedAssetLibrary(storageDirectory: libDir)
        let objRecord = try await library.importFile(at: objURL, device: device)

        // Verify companion files staged inside per-asset folder & traversal rejected
        let objFolder = try XCTUnwrap(library.assetFolderURL(for: objRecord))
        XCTAssertTrue(fm.fileExists(atPath: objFolder.appendingPathComponent("sculpture.obj").path))
        XCTAssertTrue(fm.fileExists(atPath: objFolder.appendingPathComponent("sculpture.mtl").path))
        XCTAssertTrue(fm.fileExists(atPath: objFolder.appendingPathComponent("textures/albedo.png").path))
        XCTAssertTrue(fm.fileExists(atPath: objFolder.appendingPathComponent("textures/normal.png").path))
        XCTAssertFalse(fm.fileExists(atPath: objFolder.appendingPathComponent("outside_secret.png").path))

        // Delete original source directory to prove library is completely self-contained
        try fm.removeItem(at: objSourceDir)

        // Now test USDA with nested sublayer + relative texture companion
        let usdSourceDir = tempRoot.appendingPathComponent("SourceUSDA", isDirectory: true)
        let usdTexDir = usdSourceDir.appendingPathComponent("tex", isDirectory: true)
        try fm.createDirectory(at: usdTexDir, withIntermediateDirectories: true)
        try makeTinyPNGData(color: .green).write(to: usdTexDir.appendingPathComponent("base.png"))

        let sublayerText = """
        #usda 1.0
        (
            upAxis = "Y"
        )
        def Scope "Materials" {
            asset textureRef = @tex/base.png@
            asset traversalRef = @../outside_secret.png@
        }
        """
        try sublayerText.write(to: usdSourceDir.appendingPathComponent("sublayer.usda"), atomically: true, encoding: .utf8)

        let mainUSDAText = """
        #usda 1.0
        (
            upAxis = "Y"
            subLayers = [
                @./sublayer.usda@
            ]
        )
        def Mesh "Tri" {
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        }
        """
        let usdaURL = usdSourceDir.appendingPathComponent("scene.usda")
        try mainUSDAText.write(to: usdaURL, atomically: true, encoding: .utf8)

        let usdaRecord = try await library.importFile(at: usdaURL, device: device)
        let usdaFolder = try XCTUnwrap(library.assetFolderURL(for: usdaRecord))
        XCTAssertTrue(fm.fileExists(atPath: usdaFolder.appendingPathComponent("scene.usda").path))
        XCTAssertTrue(fm.fileExists(atPath: usdaFolder.appendingPathComponent("sublayer.usda").path))
        XCTAssertTrue(fm.fileExists(atPath: usdaFolder.appendingPathComponent("tex/base.png").path))
        XCTAssertFalse(fm.fileExists(atPath: usdaFolder.appendingPathComponent("outside_secret.png").path))

        try fm.removeItem(at: usdSourceDir)

        // Simulate full app restart with a fresh ImportedAssetLibrary instance
        let reloaded = ImportedAssetLibrary(storageDirectory: libDir)
        XCTAssertEqual(reloaded.records.count, 2)

        let reloadedOBJRecord = try XCTUnwrap(reloaded.records.first { $0.id == objRecord.id })
        let objContent = try await reloaded.loadContent(for: reloadedOBJRecord, device: device)
        XCTAssertEqual(objContent.title, "sculpture")

        // Verify textures survived restart on reloaded OBJ mesh
        var foundAlbedoTexture = false
        func inspectTextures(_ node: StageNode) {
            if let mesh = node.mesh {
                for sub in mesh.submeshes where sub.material.albedoTexture != nil {
                    foundAlbedoTexture = true
                }
            }
            for child in node.children { inspectTextures(child) }
        }
        inspectTextures(objContent.rootNode)
        XCTAssertTrue(foundAlbedoTexture, "Reloaded OBJ should still resolve its staged MTL albedo texture after restart")

        let reloadedUSDARecord = try XCTUnwrap(reloaded.records.first { $0.id == usdaRecord.id })
        let usdaContent = try await reloaded.loadContent(for: reloadedUSDARecord, device: device)
        XCTAssertEqual(usdaContent.title, "scene")

        // Verify delete removes the entire per-asset companion folder
        try reloaded.delete(reloadedOBJRecord)
        XCTAssertFalse(fm.fileExists(atPath: objFolder.path), "Deleting asset must remove its entire companion folder")
        XCTAssertEqual(reloaded.records.count, 1)
    }

    // MARK: - Regression #7 [P2]: Manifest Write Failure Rolls Back Both Memory & Disk

    @MainActor
    func testManifestWriteFailureRollsBackImportAndDeleteCleanly() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        let fm = FileManager.default
        let tempRoot = fm.temporaryDirectory.appendingPathComponent("GhostlightManifestFail-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tempRoot) }

        let libDir = tempRoot.appendingPathComponent("Library", isDirectory: true)
        let srcDir = tempRoot.appendingPathComponent("Source", isDirectory: true)
        try fm.createDirectory(at: libDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: srcDir, withIntermediateDirectories: true)

        let objURL = srcDir.appendingPathComponent("tri.obj")
        try "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n".write(to: objURL, atomically: true, encoding: .utf8)

        // 1. Block manifest.json write by placing a directory at manifest.json (deterministically fails write)
        let manifestBlocker = libDir.appendingPathComponent("manifest.json", isDirectory: true)
        try fm.createDirectory(at: manifestBlocker, withIntermediateDirectories: true)

        let library = ImportedAssetLibrary(storageDirectory: libDir)
        do {
            _ = try await library.importFile(at: objURL, device: device)
            XCTFail("Expected importFile to throw when manifest.json cannot be persisted")
        } catch {
            // Expected error propagated to caller
        }

        // Verify rollback: records stays empty and no orphaned staged asset folder remains on disk
        XCTAssertTrue(library.records.isEmpty, "In-memory records must roll back when manifest write fails")
        let remainingItems = try fm.contentsOfDirectory(atPath: libDir.path)
        XCTAssertEqual(remainingItems, ["manifest.json"], "Staged asset folder must be cleaned up on manifest write failure")

        // 2. Remove blocker, import cleanly, then block manifest again and verify delete rolls back without removing files
        try fm.removeItem(at: manifestBlocker)
        let record = try await library.importFile(at: objURL, device: device)
        let stagedFolder = try XCTUnwrap(library.assetFolderURL(for: record))
        XCTAssertTrue(fm.fileExists(atPath: stagedFolder.path))

        try fm.removeItem(at: libDir.appendingPathComponent("manifest.json"))
        try fm.createDirectory(at: manifestBlocker, withIntermediateDirectories: true)

        XCTAssertThrowsError(try library.delete(record))
        XCTAssertEqual(library.records, [record], "Failed delete must restore in-memory records")
        XCTAssertTrue(fm.fileExists(atPath: stagedFolder.path), "Failed delete must NOT remove staged files on disk")
    }

    // MARK: - Regression #8 [P2]: Throwing StageRenderer Init & Diagnostic Error Descriptions

    @MainActor
    func testThrowingStageRendererInitSucceedsAndErrorDescriptionsAreClear() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        let renderer = try StageRenderer(device: device)
        XCTAssertTrue(renderer.device === device)

        // Verify all StageRendererInitError cases provide non-empty user-readable descriptions
        let sampleErrors: [StageRendererInitError] = [
            .commandQueueUnavailable,
            .shaderLibraryUnavailable(details: "missing metallib"),
            .missingShaderFunction(name: "stageVertex"),
            .pipelineCreationFailed(name: "solidOpaque", underlyingError: "unsupported format"),
            .depthStencilCreationFailed(name: "depthWriteLess"),
            .samplerCreationFailed(name: "linearSampler"),
            .textureCreationFailed(name: "shadowMap1024")
        ]
        for err in sampleErrors {
            XCTAssertFalse((err.errorDescription ?? "").isEmpty, "Error \(err) must have clear errorDescription")
        }
    }

    // MARK: - Regression (Re-Review #1 [P1]): Multi-Part Large-Coordinate Model Layout Preservation

    func testMultiPartModelAtLargeCoordinatesPreservesRelativeLayoutAndScaleRatio() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        let fm = FileManager.default
        let tempDir = fm.temporaryDirectory.appendingPathComponent("GhostlightMultiPartLarge-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tempDir) }
        try fm.createDirectory(at: tempDir, withIntermediateDirectories: true)

        // Two distinct Mesh nodes translated to x = 1e10 (> 1e9 threshold):
        // - BasePart at (1e10, 0, 0) spanning [-1, 1]^3 (size 2x2x2)
        // - TopPart at (1e10, 4, 0) spanning [-0.5, 0.5]^3 (size 1x1x1)
        let usda = """
        #usda 1.0
        (
            upAxis = "Y"
        )
        def Xform "Root" {
            def Mesh "BasePart" {
                double3 xformOp:translate = (10000000000.0, 0.0, 0.0)
                uniform token[] xformOpOrder = ["xformOp:translate"]
                int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
                int[] faceVertexIndices = [
                    0, 1, 2, 3,
                    4, 5, 6, 7,
                    0, 4, 5, 1,
                    2, 6, 7, 3,
                    1, 5, 6, 2,
                    0, 3, 7, 4
                ]
                point3f[] points = [
                    (-1, -1,  1), ( 1, -1,  1), ( 1,  1,  1), (-1,  1,  1),
                    (-1, -1, -1), ( 1, -1, -1), ( 1,  1, -1), (-1,  1, -1)
                ]
            }
            def Mesh "TopPart" {
                double3 xformOp:translate = (10000000000.0, 4.0, 0.0)
                uniform token[] xformOpOrder = ["xformOp:translate"]
                int[] faceVertexCounts = [4, 4, 4, 4, 4, 4]
                int[] faceVertexIndices = [
                    0, 1, 2, 3,
                    4, 5, 6, 7,
                    0, 4, 5, 1,
                    2, 6, 7, 3,
                    1, 5, 6, 2,
                    0, 3, 7, 4
                ]
                point3f[] points = [
                    (-0.5, -0.5,  0.5), ( 0.5, -0.5,  0.5), ( 0.5,  0.5,  0.5), (-0.5,  0.5,  0.5),
                    (-0.5, -0.5, -0.5), ( 0.5, -0.5, -0.5), ( 0.5,  0.5, -0.5), (-0.5,  0.5, -0.5)
                ]
            }
        }
        """

        let usdaURL = tempDir.appendingPathComponent("two_part_large.usda")
        try usda.write(to: usdaURL, atomically: true, encoding: .utf8)

        let importer = ModelIOImporter()
        let imported = try await importer.importAsset(url: usdaURL, device: device)

        func findNode(named target: String, in node: StageNode) -> StageNode? {
            if node.name == target && node.mesh != nil {
                return node
            }
            for child in node.children {
                if let match = findNode(named: target, in: child) {
                    return match
                }
            }
            return nil
        }

        let baseNode = try XCTUnwrap(findNode(named: "BasePart", in: imported.root), "BasePart mesh should exist")
        let topNode = try XCTUnwrap(findNode(named: "TopPart", in: imported.root), "TopPart mesh should exist")

        let baseBounds = try XCTUnwrap(baseNode.worldBounds())
        let topBounds = try XCTUnwrap(topNode.worldBounds())

        let baseSize = baseBounds.max - baseBounds.min
        let topSize = topBounds.max - topBounds.min
        let baseCenter = 0.5 * (baseBounds.min + baseBounds.max)
        let topCenter = 0.5 * (topBounds.min + topBounds.max)

        // Verify exact 2:1 scale ratio across all 3 axes (proves one shared scale, not independent per-mesh rescaling)
        XCTAssertGreaterThan(baseSize.x, 0.1)
        XCTAssertGreaterThan(topSize.x, 0.05)
        XCTAssertEqual(baseSize.x / topSize.x, 2.0, accuracy: 1e-3, "X scale ratio 2:1 must be preserved")
        XCTAssertEqual(baseSize.y / topSize.y, 2.0, accuracy: 1e-3, "Y scale ratio 2:1 must be preserved")
        XCTAssertEqual(baseSize.z / topSize.z, 2.0, accuracy: 1e-3, "Z scale ratio 2:1 must be preserved")

        // Verify exact relative position offset: TopPart is +4 units above BasePart (2x BasePart's size of 2) with 0 XZ drift
        let offset = topCenter - baseCenter
        XCTAssertEqual(offset.x, 0.0, accuracy: 1e-3, "Relative X offset must remain 0")
        XCTAssertEqual(offset.z, 0.0, accuracy: 1e-3, "Relative Z offset must remain 0")
        XCTAssertEqual(offset.y / baseSize.y, 2.0, accuracy: 1e-3, "Relative Y offset (4 / 2 = 2.0) must be preserved")
    }

    // MARK: - Regression (Re-Review #2 [P1] & #3 [P2]): Folder Import, Multi-File Import & Off-MainActor Staging

    @MainActor
    func testImportFilesSupportsFolderMultiFileAndStagesOffMainThread() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        let fm = FileManager.default
        let tempRoot = fm.temporaryDirectory.appendingPathComponent("GhostlightImportFilesTest-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tempRoot) }

        let libDir = tempRoot.appendingPathComponent("Library", isDirectory: true)
        let outsideSecretURL = tempRoot.appendingPathComponent("outside_secret.png")
        try fm.createDirectory(at: libDir, withIntermediateDirectories: true)
        try makeTinyPNGData(color: .red).write(to: outsideSecretURL)

        // Thread-safe flag collector to verify staging NEVER runs on MainActor / main thread
        final class ThreadFlagRecorder: @unchecked Sendable {
            private let lock = NSLock()
            private var flags: [Bool] = []
            func record(_ isMain: Bool) {
                lock.lock()
                flags.append(isMain)
                lock.unlock()
            }
            var snapshot: [Bool] {
                lock.lock()
                defer { lock.unlock() }
                return flags
            }
        }
        let threadRecorder = ThreadFlagRecorder()

        let library = ImportedAssetLibrary(storageDirectory: libDir)
        library.onStagingStarted = { isMain in
            threadRecorder.record(isMain)
        }

        // (a) Folder import: ShipFolder/{models/ship.obj, materials/ship.mtl, textures/albedo.png}
        // where ship.obj references ../materials/ship.mtl -> ../textures/albedo.png, plus symlink escape test!
        let shipFolder = tempRoot.appendingPathComponent("ShipFolder", isDirectory: true)
        let shipModelsDir = shipFolder.appendingPathComponent("models", isDirectory: true)
        let shipMatsDir = shipFolder.appendingPathComponent("materials", isDirectory: true)
        let shipTexDir = shipFolder.appendingPathComponent("textures", isDirectory: true)
        try fm.createDirectory(at: shipModelsDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: shipMatsDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: shipTexDir, withIntermediateDirectories: true)

        try makeTinyPNGData(color: .cyan).write(to: shipTexDir.appendingPathComponent("albedo.png"))
        let shipMTL = """
        newmtl HullMat
        Kd 1.0 1.0 1.0
        map_Kd ../textures/albedo.png
        """
        try shipMTL.write(to: shipMatsDir.appendingPathComponent("ship.mtl"), atomically: true, encoding: .utf8)

        let shipOBJ = """
        mtllib ../materials/ship.mtl
        v 0 0 0
        v 1 0 0
        v 0 1 0
        vt 0 0
        vt 1 0
        vt 0 1
        usemtl HullMat
        f 1/1 2/2 3/3
        """
        try shipOBJ.write(to: shipModelsDir.appendingPathComponent("ship.obj"), atomically: true, encoding: .utf8)

        // Symlink inside ShipFolder pointing outside ShipFolder must be rejected
        try fm.createSymbolicLink(
            at: shipFolder.appendingPathComponent("escape.png"),
            withDestinationURL: outsideSecretURL
        )

        let folderRecord = try await library.importFiles(at: [shipFolder], device: device)
        let stagedShipFolder = try XCTUnwrap(library.assetFolderURL(for: folderRecord))
        XCTAssertTrue(fm.fileExists(atPath: stagedShipFolder.appendingPathComponent("models/ship.obj").path))
        XCTAssertTrue(fm.fileExists(atPath: stagedShipFolder.appendingPathComponent("materials/ship.mtl").path))
        XCTAssertTrue(fm.fileExists(atPath: stagedShipFolder.appendingPathComponent("textures/albedo.png").path))
        XCTAssertFalse(fm.fileExists(atPath: stagedShipFolder.appendingPathComponent("escape.png").path))

        // Delete original folder to confirm complete self-containment
        try fm.removeItem(at: shipFolder)

        // (b) Multi-file selection: [objURL, mtlURL, texURL]
        let multiDir = tempRoot.appendingPathComponent("MultiPick", isDirectory: true)
        try fm.createDirectory(at: multiDir, withIntermediateDirectories: true)
        let multiTexURL = multiDir.appendingPathComponent("hull.png")
        let multiMtlURL = multiDir.appendingPathComponent("hull.mtl")
        let multiObjURL = multiDir.appendingPathComponent("hull.obj")

        try makeTinyPNGData(color: .magenta).write(to: multiTexURL)
        try "newmtl MultiMat\nKd 1 1 1\nmap_Kd hull.png\n".write(to: multiMtlURL, atomically: true, encoding: .utf8)
        try "mtllib hull.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl MultiMat\nf 1/1 2/2 3/3\n"
            .write(to: multiObjURL, atomically: true, encoding: .utf8)

        let multiRecord = try await library.importFiles(at: [multiObjURL, multiMtlURL, multiTexURL], device: device)
        try fm.removeItem(at: multiDir)

        // (c) Verify both staging calls executed strictly OFF the main thread
        let recordedThreads = threadRecorder.snapshot
        XCTAssertEqual(recordedThreads.count, 2)
        XCTAssertTrue(recordedThreads.allSatisfy { !$0 }, "File staging & companion discovery must execute off MainActor")

        // (d) Simulate app restart & confirm both folder-imported and multi-file-imported assets load with textures intact
        let reloaded = ImportedAssetLibrary(storageDirectory: libDir)
        XCTAssertEqual(reloaded.records.count, 2)

        func hasAlbedoTexture(_ node: StageNode) -> Bool {
            if let mesh = node.mesh, mesh.submeshes.contains(where: { $0.material.albedoTexture != nil }) {
                return true
            }
            return node.children.contains { hasAlbedoTexture($0) }
        }

        let reloadedFolderRec = try XCTUnwrap(reloaded.records.first { $0.id == folderRecord.id })
        let folderContent = try await reloaded.loadContent(for: reloadedFolderRec, device: device)
        XCTAssertTrue(hasAlbedoTexture(folderContent.rootNode), "Folder-imported OBJ must keep ../materials -> ../textures albedo across reload")

        let reloadedMultiRec = try XCTUnwrap(reloaded.records.first { $0.id == multiRecord.id })
        let multiContent = try await reloaded.loadContent(for: reloadedMultiRec, device: device)
        XCTAssertTrue(hasAlbedoTexture(multiContent.rootNode), "Multi-file-imported OBJ must keep companion albedo texture across reload")
    }

    // MARK: - Regression (Re-Review Round 3 [P1]): Selected Scene Beats Nested Supporting Layer

    @MainActor
    func testMultiSelectionPrefersExplicitlySelectedSceneAndFolderRelativeDepthOverNestedLayer() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        let fm = FileManager.default
        let tempRoot = fm.temporaryDirectory.appendingPathComponent("GhostlightScenePrecedence-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tempRoot) }

        let libDir = tempRoot.appendingPathComponent("Library", isDirectory: true)
        try fm.createDirectory(at: libDir, withIntermediateDirectories: true)

        let minimalLayerUSD = """
        #usda 1.0
        (
            upAxis = "Y"
        )
        def Mesh "LayerMesh" {
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        }
        """

        // Case 1: User selects [scene.usda, layersFolder] where layers/geometry.usd ranks higher by extension (.usd > .usda)
        let projectDir = tempRoot.appendingPathComponent("SceneProject", isDirectory: true)
        let layersDir = projectDir.appendingPathComponent("layers", isDirectory: true)
        try fm.createDirectory(at: layersDir, withIntermediateDirectories: true)

        let geometryUSDURL = layersDir.appendingPathComponent("geometry.usd")
        try minimalLayerUSD.write(to: geometryUSDURL, atomically: true, encoding: .utf8)

        let sceneUSDA = """
        #usda 1.0
        (
            upAxis = "Y"
            subLayers = [
                @./layers/geometry.usd@
            ]
        )
        def Mesh "SceneRootMesh" {
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(0, 0, 0), (2, 0, 0), (0, 2, 0)]
        }
        """
        let sceneURL = projectDir.appendingPathComponent("scene.usda")
        try sceneUSDA.write(to: sceneURL, atomically: true, encoding: .utf8)

        let library = ImportedAssetLibrary(storageDirectory: libDir)
        let selectedRecord = try await library.importFiles(at: [sceneURL, layersDir], device: device)

        // Explicitly selected scene.usda MUST win over nested layers/geometry.usd
        XCTAssertEqual(selectedRecord.name, "scene", "Explicitly selected scene.usda must beat nested layers/geometry.usd")
        XCTAssertEqual(selectedRecord.fileExtension, "usda")
        XCTAssertTrue(selectedRecord.fileName.hasSuffix("/scene.usda"), "Primary model path should point to scene.usda")

        let stagedFolder = try XCTUnwrap(library.assetFolderURL(for: selectedRecord))
        XCTAssertTrue(fm.fileExists(atPath: stagedFolder.appendingPathComponent("scene.usda").path))
        XCTAssertTrue(fm.fileExists(atPath: stagedFolder.appendingPathComponent("layers/geometry.usd").path))

        // Delete source and verify reload still loads scene.usda cleanly
        try fm.removeItem(at: projectDir)
        let reloaded = ImportedAssetLibrary(storageDirectory: libDir)
        let reloadedScene = try XCTUnwrap(reloaded.records.first { $0.id == selectedRecord.id })
        let content = try await reloaded.loadContent(for: reloadedScene, device: device)
        XCTAssertEqual(content.title, "scene")

        // Case 2: Multi-folder selection [sceneFolder, extraFolder] preserves folder-relative depth ranking
        // so shallow sceneFolder/root.usda beats deeper extraFolder/nested/geometry.usd even though .usd > .usda
        let multiFolderRoot = tempRoot.appendingPathComponent("MultiFolders", isDirectory: true)
        let sceneFolder = multiFolderRoot.appendingPathComponent("ScenePack", isDirectory: true)
        let extraFolder = multiFolderRoot.appendingPathComponent("ExtraLayers", isDirectory: true)
        let nestedLayerDir = extraFolder.appendingPathComponent("nested", isDirectory: true)
        try fm.createDirectory(at: sceneFolder, withIntermediateDirectories: true)
        try fm.createDirectory(at: nestedLayerDir, withIntermediateDirectories: true)

        try minimalLayerUSD.write(to: sceneFolder.appendingPathComponent("root.usda"), atomically: true, encoding: .utf8)
        try minimalLayerUSD.write(to: nestedLayerDir.appendingPathComponent("geometry.usd"), atomically: true, encoding: .utf8)

        let folderRecord = try await library.importFiles(at: [sceneFolder, extraFolder], device: device)
        XCTAssertEqual(folderRecord.name, "root", "Shallower folder-relative root.usda must beat deeper nested/geometry.usd")
        XCTAssertEqual(folderRecord.fileExtension, "usda")
    }

    // MARK: - Defensive Launch Hardening Checks (Viewport Split, NaN-Safe Sort, Pre-Window MetalStageView)

    @MainActor
    func testStageRendererSafetyHelpersAndMetalStageViewPreWindowLifecycle() {
        let texHeight = 2670
        let splitInputs: [Float] = [.nan, .infinity, -.infinity, -10.0, 0.0, 0.14, 0.5, 0.86, 1.0, 99.0]
        for frac in splitInputs {
            let splitPx = StageRenderer.safeViewportSplitPixel(splitFraction: frac, textureHeight: texHeight)
            XCTAssertGreaterThanOrEqual(splitPx, 1, "Split pixel must leave >=1 px for wall panel (input \(frac))")
            XCTAssertLessThanOrEqual(splitPx, texHeight - 1, "Split pixel must leave >=1 px for floor panel (input \(frac))")
        }
        XCTAssertEqual(StageRenderer.safeViewportSplitPixel(splitFraction: .nan, textureHeight: texHeight), texHeight / 2)
        XCTAssertEqual(StageRenderer.safeViewportSplitPixel(splitFraction: 0.5, textureHeight: texHeight), texHeight / 2)

        // NaN/Inf distance sorting must obey strict weak ordering and never trap
        let eye = SIMD3<Float>(0, 0.23, 0.42)
        var centers: [SIMD3<Float>] = [
            SIMD3<Float>(0, 0, 0.01),
            SIMD3<Float>(.nan, 0, 0),
            SIMD3<Float>(0, 0, 0.05),
            SIMD3<Float>(.infinity, 0, 0),
            SIMD3<Float>(0, 0, -0.05),
            SIMD3<Float>(0, -.infinity, 0)
        ]
        centers.sort {
            StageRenderer.finiteDistanceSquared(from: $0, to: eye) >
                StageRenderer.finiteDistanceSquared(from: $1, to: eye)
        }
        XCTAssertEqual(centers.count, 6)
        XCTAssertEqual(StageRenderer.finiteDistanceSquared(from: SIMD3<Float>(.nan, 0, 0), to: eye), 0.0)
        XCTAssertEqual(StageRenderer.finiteDistanceSquared(from: SIMD3<Float>(.infinity, 0, 0), to: eye), 0.0)

        // Expanded shadow frustum must enclose towering 70-77 mm (and up to 1.45x zoomed = ~112 mm) sculptures
        // planted close to the crease (z = 19-22 mm) plus shadows across the tilted wall without clipping
        let shadowVP = StageRenderer.computeShadowViewProjection(geometry: FoldedStageGeometry())
        let shadowTestCorners: [SIMD3<Float>] = [
            SIMD3<Float>(-0.080, -0.010, -0.068),
            SIMD3<Float>(0.080, -0.010, -0.068),
            SIMD3<Float>(-0.080, 0.120, -0.068),
            SIMD3<Float>(0.080, 0.120, -0.068),
            SIMD3<Float>(-0.080, -0.010, 0.095),
            SIMD3<Float>(0.080, -0.010, 0.095),
            SIMD3<Float>(-0.080, 0.120, 0.095),
            SIMD3<Float>(0.080, 0.120, 0.095)
        ]
        for corner in shadowTestCorners {
            let clip = shadowVP * SIMD4<Float>(corner.x, corner.y, corner.z, 1.0)
            let ndc = SIMD3<Float>(clip.x, clip.y, clip.z) / clip.w
            XCTAssertGreaterThanOrEqual(ndc.x, -1.0, "Shadow frustum clipped X on \(corner)")
            XCTAssertLessThanOrEqual(ndc.x, 1.0, "Shadow frustum clipped X on \(corner)")
            XCTAssertGreaterThanOrEqual(ndc.y, -1.0, "Shadow frustum clipped Y on \(corner)")
            XCTAssertLessThanOrEqual(ndc.y, 1.0, "Shadow frustum clipped Y on \(corner)")
            XCTAssertGreaterThan(ndc.z, 0.0, "Shadow frustum clipped near Z on \(corner)")
            XCTAssertLessThan(ndc.z, 1.0, "Shadow frustum clipped far Z on \(corner)")
        }

        // Pre-window MetalStageView must safely skip reservedRegions and displayLink creation
        let view = MetalStageView(device: MTLCreateSystemDefaultDevice())
        var callbackCount = 0
        view.onReservedRegionsChanged = { _ in callbackCount += 1 }
        view.bounds = CGRect(x: 0, y: 0, width: 390, height: 844)
        view.refreshReservedRegions()
        view.startDisplayLinkIfNeeded()
        XCTAssertEqual(callbackCount, 0, "Pre-window refreshReservedRegions must not emit before window attachment")
    }

    // MARK: - Canonical GPU Vertex Layout Checks

    func testVertexStructStridesMatchMetalLayout() {
        XCTAssertEqual(MemoryLayout<StageVertex>.stride, 80, "StageVertex must be exactly 80 bytes matching StageShaders.metal")
        XCTAssertEqual(MemoryLayout<StageVertex>.alignment, 16)
        XCTAssertEqual(MemoryLayout<SkinVertex>.stride, 32, "SkinVertex must be exactly 32 bytes matching StageShaders.metal")
        XCTAssertEqual(MemoryLayout<SkinVertex>.alignment, 16)
    }
}
