import Foundation
import simd

enum AssetUpAxis: String, Codable, Equatable, Sendable {
    case yUp
    case zUp
}

enum StageNormalizer {
    /// Determines the canonical up-axis convention by file extension.
    /// CAD / 3D-printing formats (`.stl`, `.3mf`) are Z-up; USD / OBJ / PLY / Alembic / glTF are Y-up.
    static func defaultUpAxis(forFileExtension ext: String) -> AssetUpAxis {
        let normalized = ext.trimmingCharacters(in: CharacterSet(charactersIn: ". \t\n")).lowercased()
        switch normalized {
        case "stl", "3mf":
            return .zUp
        default:
            return .yUp
        }
    }

    /// Computes a pure normalization matrix (`T * S * R`) that:
    /// 1. Rotates Z-up meshes by `-90°` around the X axis so `+Z` maps to `+Y` (preserving right-handedness).
    /// 2. Uniformly scales the mesh to fit strictly within `envelope.size` along all axes.
    /// 3. Centers the mesh horizontally in XZ on `envelope.center` and grounds its bottom at `envelope.minBounds.y` (`0.0`).
    ///
    /// Performs bounds, extent, scale, and center arithmetic in `Double` so extreme finite `Float` bounds
    /// (such as `±1e38` or `1e20`-offset coordinates) cannot overflow to infinity or NaN.
    static func computeNormalizationTransform(
        boundsMin: SIMD3<Float>,
        boundsMax: SIMD3<Float>,
        upAxis: AssetUpAxis,
        envelope: SafeStageEnvelope
    ) -> simd_float4x4 {
        let safeMin = SIMD3<Double>(
            boundsMin.x.isFinite ? Double(boundsMin.x) : 0.0,
            boundsMin.y.isFinite ? Double(boundsMin.y) : 0.0,
            boundsMin.z.isFinite ? Double(boundsMin.z) : 0.0
        )
        let safeMax = SIMD3<Double>(
            boundsMax.x.isFinite ? Double(boundsMax.x) : 0.0,
            boundsMax.y.isFinite ? Double(boundsMax.y) : 0.0,
            boundsMax.z.isFinite ? Double(boundsMax.z) : 0.0
        )

        let minPt = simd_min(safeMin, safeMax)
        let maxPt = simd_max(safeMin, safeMax)

        let rotation: simd_float4x4
        let rotMin: SIMD3<Double>
        let rotMax: SIMD3<Double>

        switch upAxis {
        case .yUp:
            rotation = matrix_identity_float4x4
            rotMin = minPt
            rotMax = maxPt
        case .zUp:
            // -90 deg around X: (x, y, z) -> (x, z, -y)
            rotation = simd_float4x4(columns: (
                SIMD4<Float>(1, 0, 0, 0),
                SIMD4<Float>(0, 0, -1, 0),
                SIMD4<Float>(0, 1, 0, 0),
                SIMD4<Float>(0, 0, 0, 1)
            ))
            rotMin = SIMD3<Double>(minPt.x, minPt.z, -maxPt.y)
            rotMax = SIMD3<Double>(maxPt.x, maxPt.z, -minPt.y)
        }

        let extent = rotMax - rotMin
        let envMin = SIMD3<Double>(Double(envelope.minBounds.x), Double(envelope.minBounds.y), Double(envelope.minBounds.z))
        let envCenter = SIMD3<Double>(Double(envelope.center.x), Double(envelope.center.y), Double(envelope.center.z))
        let envSize = simd_max(
            SIMD3<Double>(Double(envelope.size.x), Double(envelope.size.y), Double(envelope.size.z)),
            SIMD3<Double>(repeating: 1e-4)
        )
        let maxExtent = max(extent.x, max(extent.y, extent.z))

        let scaleD: Double
        if maxExtent < 1e-7 || !maxExtent.isFinite {
            scaleD = 1.0
        } else {
            let sx = extent.x > 1e-7 ? envSize.x / extent.x : Double.greatestFiniteMagnitude
            let sy = extent.y > 1e-7 ? envSize.y / extent.y : Double.greatestFiniteMagnitude
            let sz = extent.z > 1e-7 ? envSize.z / extent.z : Double.greatestFiniteMagnitude
            let candidate = min(sx, min(sy, sz))
            scaleD = (candidate.isFinite && candidate > 0.0) ? candidate : 1.0
        }

        let rotCenterX = rotMin.x + 0.5 * extent.x
        let rotCenterZ = rotMin.z + 0.5 * extent.z
        let rotMinY = rotMin.y

        let txD = envCenter.x - scaleD * rotCenterX
        let tyD = envMin.y - scaleD * rotMinY
        let tzD = envCenter.z - scaleD * rotCenterZ

        let scaleF = Float(scaleD)
        let safeScale: Float = (scaleF.isFinite && scaleF > 0) ? scaleF : Float.leastNormalMagnitude
        let tx = Float(txD)
        let ty = Float(tyD)
        let tz = Float(tzD)
        let translation = SIMD3<Float>(
            tx.isFinite ? tx : Float(envCenter.x),
            ty.isFinite ? ty : Float(envMin.y),
            tz.isFinite ? tz : Float(envCenter.z)
        )

        let tMat = simd_float4x4(columns: (
            SIMD4<Float>(1, 0, 0, 0),
            SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(0, 0, 1, 0),
            SIMD4<Float>(translation.x, translation.y, translation.z, 1)
        ))
        let sMat = simd_float4x4(diagonal: SIMD4<Float>(safeScale, safeScale, safeScale, 1))

        return tMat * sMat * rotation
    }

    /// Computes crease-preserving smooth vertex normals (~50° default threshold: `cos(50°) ≈ 0.64`).
    /// Works identically on both indexed meshes and unindexed triangle soups (such as raw `.stl` files)
    /// by spatially bucketing coincident vertex positions while rejecting edges sharper than the crease threshold.
    ///
    /// All bounds, diagonal, origin-relative quantization, and face-normal cross products execute in `Double`
    /// with explicit range clamping before `Int64` conversion so crafted large finite coordinates (e.g. `1e20` or `±1e38`)
    /// can never overflow or trap.
    static func computeSmoothNormals(
        positions: [SIMD3<Float>],
        indices: [UInt32],
        creaseCosineThreshold: Float = 0.64
    ) -> [SIMD3<Float>] {
        let vertexCount = positions.count
        guard vertexCount > 0 else { return [] }

        let fallback = SIMD3<Float>(0, 1, 0)
        let fallbackD = SIMD3<Double>(0, 1, 0)
        let triCount = indices.count / 3
        guard triCount > 0 else {
            return Array(repeating: fallback, count: vertexCount)
        }

        // Convert positions to Double and compute bounding box in Double to avoid Float overflow on ±1e38 meshes.
        var positionsD = [SIMD3<Double>](repeating: .zero, count: vertexCount)
        var validPos = [Bool](repeating: false, count: vertexCount)
        var bMinD = SIMD3<Double>(repeating: .greatestFiniteMagnitude)
        var bMaxD = SIMD3<Double>(repeating: -.greatestFiniteMagnitude)
        var hasFinitePosition = false

        for i in 0..<vertexCount {
            let p = positions[i]
            if p.x.isFinite && p.y.isFinite && p.z.isFinite {
                let pd = SIMD3<Double>(Double(p.x), Double(p.y), Double(p.z))
                positionsD[i] = pd
                validPos[i] = true
                bMinD = simd_min(bMinD, pd)
                bMaxD = simd_max(bMaxD, pd)
                hasFinitePosition = true
            }
        }

        guard hasFinitePosition else {
            return Array(repeating: fallback, count: vertexCount)
        }

        let spanD = bMaxD - bMinD
        let diagD = max(simd_length(spanD), 1e-4)
        let cellSizeD = max(diagD * 1e-5, 1e-6)
        let invCellSizeD = 1.0 / cellSizeD
        // Normalize area weights by diag^2 so Double accumulation stays O(1) even for ±1e38 triangles.
        let invAreaScaleD = 1.0 / max(diagD * diagD, 1e-24)

        struct PositionKey: Hashable {
            let x: Int64
            let y: Int64
            let z: Int64
        }

        @inline(__always)
        func safeInt64Coord(_ value: Double) -> Int64 {
            guard value.isFinite else { return 0 }
            // 2^52 is exactly representable in IEEE-754 Double and strictly within Int64 bounds.
            let maxSafe = 4_503_599_627_370_496.0
            let clamped = min(max(value.rounded(), -maxSafe), maxSafe)
            return Int64(clamped)
        }

        @inline(__always)
        func quantize(_ pd: SIMD3<Double>) -> PositionKey {
            // Subtract bMinD FIRST so huge offsets (e.g. x = 1e20 with unit extent) stay near 0 before scaling.
            let rel = (pd - bMinD) * invCellSizeD
            return PositionKey(
                x: safeInt64Coord(rel.x),
                y: safeInt64Coord(rel.y),
                z: safeInt64Coord(rel.z)
            )
        }

        var faceWeightedNormals = [SIMD3<Double>](repeating: .zero, count: triCount)
        var faceUnitNormals = [SIMD3<Double>](repeating: fallbackD, count: triCount)
        var faceValid = [Bool](repeating: false, count: triCount)

        var directTriangles = [[Int]](repeating: [], count: vertexCount)
        var spatialTriangles: [PositionKey: [Int]] = [:]
        spatialTriangles.reserveCapacity(vertexCount)

        for t in 0..<triCount {
            let i0 = Int(indices[t * 3])
            let i1 = Int(indices[t * 3 + 1])
            let i2 = Int(indices[t * 3 + 2])
            guard i0 < vertexCount, i1 < vertexCount, i2 < vertexCount,
                  validPos[i0], validPos[i1], validPos[i2]
            else {
                continue
            }

            let p0 = positionsD[i0]
            let p1 = positionsD[i1]
            let p2 = positionsD[i2]
            let crossD = simd_cross(p1 - p0, p2 - p0)
            let lenD = simd_length(crossD)

            if lenD > 0.0 && lenD.isFinite {
                let unitD = crossD / lenD
                if unitD.x.isFinite && unitD.y.isFinite && unitD.z.isFinite {
                    let scaledWeight = crossD * invAreaScaleD
                    faceWeightedNormals[t] = (scaledWeight.x.isFinite && scaledWeight.y.isFinite && scaledWeight.z.isFinite)
                        ? scaledWeight
                        : unitD
                    faceUnitNormals[t] = unitD
                    faceValid[t] = true
                }
            }

            directTriangles[i0].append(t)
            directTriangles[i1].append(t)
            directTriangles[i2].append(t)

            let k0 = quantize(p0)
            let k1 = quantize(p1)
            let k2 = quantize(p2)
            spatialTriangles[k0, default: []].append(t)
            if k1 != k0 {
                spatialTriangles[k1, default: []].append(t)
            }
            if k2 != k0 && k2 != k1 {
                spatialTriangles[k2, default: []].append(t)
            }
        }

        let thresholdD = Double(creaseCosineThreshold)
        var result = [SIMD3<Float>](repeating: fallback, count: vertexCount)

        for v in 0..<vertexCount {
            guard validPos[v] else {
                result[v] = fallback
                continue
            }

            let ownTris = directTriangles[v].filter { faceValid[$0] }
            guard let firstTri = ownTris.first else {
                result[v] = fallback
                continue
            }

            let refNormal: SIMD3<Double>
            var ownHasSharpCrease = false
            if ownTris.count == 1 {
                refNormal = faceUnitNormals[firstTri]
            } else {
                let firstUnit = faceUnitNormals[firstTri]
                var sumOwn = SIMD3<Double>.zero
                for t in ownTris {
                    if simd_dot(faceUnitNormals[t], firstUnit) < thresholdD {
                        ownHasSharpCrease = true
                    }
                    sumOwn += faceWeightedNormals[t]
                }
                let lenOwn = simd_length(sumOwn)
                refNormal = (lenOwn > 1e-30 && lenOwn.isFinite) ? (sumOwn / lenOwn) : firstUnit
            }

            if ownHasSharpCrease {
                result[v] = SIMD3<Float>(Float(refNormal.x), Float(refNormal.y), Float(refNormal.z))
                continue
            }

            let key = quantize(positionsD[v])
            guard let neighbors = spatialTriangles[key] else {
                result[v] = SIMD3<Float>(Float(refNormal.x), Float(refNormal.y), Float(refNormal.z))
                continue
            }

            var accum = SIMD3<Double>.zero
            for t in neighbors where faceValid[t] {
                if simd_dot(faceUnitNormals[t], refNormal) >= thresholdD {
                    accum += faceWeightedNormals[t]
                }
            }

            let accumLen = simd_length(accum)
            let finalD = (accumLen > 1e-30 && accumLen.isFinite) ? (accum / accumLen) : refNormal
            let outF = SIMD3<Float>(Float(finalD.x), Float(finalD.y), Float(finalD.z))
            result[v] = (outF.x.isFinite && outF.y.isFinite && outF.z.isFinite) ? outF : fallback
        }

        return result
    }
}
