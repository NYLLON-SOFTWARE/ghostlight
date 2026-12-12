import Foundation
import simd

/// Computed off-axis camera matrices for a single display panel in Metal clip space (`z ∈ [0, 1]`).
struct PanelProjectionResult: Equatable, Sendable {
    let viewMatrix: simd_float4x4
    let projectionMatrix: simd_float4x4

    var viewProjectionMatrix: simd_float4x4 {
        projectionMatrix * viewMatrix
    }

    let eyeDistanceToPlane: Float
    let nearPlane: Float
    let farPlane: Float
}

/// Kooima generalized off-axis perspective projection for arbitrary physical 3D screen quads,
/// outputting right-handed Metal NDC (`x, y ∈ [-1, 1]`, `z ∈ [0, 1]`, `w_clip = -z_cam`).
enum PanelProjection {
    static let defaultNearPlane: Float = 0.01
    static let defaultFarPlane: Float = 4.0

    static func compute(
        panel: PanelQuad,
        eyePosition: SIMD3<Float>,
        near: Float = defaultNearPlane,
        far: Float = defaultFarPlane
    ) -> PanelProjectionResult {
        let vr = panel.right
        let vu = panel.up
        let vn = panel.normal

        let va = panel.pa - eyePosition
        let vb = panel.pb - eyePosition
        let vc = panel.pc - eyePosition

        // Perpendicular distance from eye to screen plane along +vn, guarded against divide-by-zero.
        let d = max(-simd_dot(va, vn), 1e-4)

        let n = max(near, 1e-4)
        let f = max(far, n + 1e-3)

        let l = simd_dot(vr, va) * n / d
        let r = simd_dot(vr, vb) * n / d
        let b = simd_dot(vu, va) * n / d
        let t = simd_dot(vu, vc) * n / d

        let rl = max(r - l, 1e-6)
        let tb = max(t - b, 1e-6)
        let fn = f - n

        // Right-handed view matrix transforming stage space into panel-aligned eye space:
        // x_cam = dot(vr, p - pe), y_cam = dot(vu, p - pe), z_cam = dot(vn, p - pe).
        let viewMatrix = simd_float4x4(columns: (
            SIMD4<Float>(vr.x, vu.x, vn.x, 0.0),
            SIMD4<Float>(vr.y, vu.y, vn.y, 0.0),
            SIMD4<Float>(vr.z, vu.z, vn.z, 0.0),
            SIMD4<Float>(
                -simd_dot(vr, eyePosition),
                -simd_dot(vu, eyePosition),
                -simd_dot(vn, eyePosition),
                1.0
            )
        ))

        // Right-handed Metal off-axis perspective frustum (z_ndc ∈ [0, 1], w_clip = -z_cam).
        let projectionMatrix = simd_float4x4(columns: (
            SIMD4<Float>((2.0 * n) / rl, 0.0, 0.0, 0.0),
            SIMD4<Float>(0.0, (2.0 * n) / tb, 0.0, 0.0),
            SIMD4<Float>((r + l) / rl, (t + b) / tb, -f / fn, -1.0),
            SIMD4<Float>(0.0, 0.0, -(f * n) / fn, 0.0)
        ))

        return PanelProjectionResult(
            viewMatrix: viewMatrix,
            projectionMatrix: projectionMatrix,
            eyeDistanceToPlane: d,
            nearPlane: n,
            farPlane: f
        )
    }

    /// Clamps a candidate eye position in stage meters so the viewpoint always maintains safe
    /// clearance above the tabletop floor plane, in front of the upright wall plane, within
    /// a sane lateral cone, and within `maxDistanceMeters` of `stagePivot`.
    static func clampEyePosition(
        _ eye: SIMD3<Float>,
        geometry: FoldedStageGeometry,
        minFloorClearanceMeters: Float = 0.090,
        minWallClearanceMeters: Float = 0.140,
        maxDistanceMeters: Float = 1.20
    ) -> SIMD3<Float> {
        let fallback = SIMD3<Float>(0.0, 0.23, 0.42)
        var p = (eye.x.isFinite && eye.y.isFinite && eye.z.isFinite) ? eye : fallback

        let floorMin = max(minFloorClearanceMeters, 0.01)
        let wallMin = max(minWallClearanceMeters, 0.01)
        let maxDist = max(maxDistanceMeters, max(floorMin, wallMin) + 0.10)

        let pivot = geometry.stagePivot
        let wallPanel = geometry.wallPanel
        let wallOrigin = wallPanel.pa
        let wallNormal = geometry.wallNormal

        // 1. Clamp radial distance from stagePivot first so extreme outliers stay bounded.
        let toEye = p - pivot
        let radialDist = simd_length(toEye)
        if radialDist > maxDist && radialDist > 1e-6 {
            p = pivot + toEye * (maxDist / radialDist)
        }

        // 2. Enforce sane lateral cone relative to forward/vertical standoff to avoid extreme grazing shear.
        let forwardReach = max(p.z - pivot.z, 0.15)
        let verticalReach = max(p.y, floorMin)
        let lateralLimit = min(maxDist * 0.85, max(0.35, hypot(forwardReach, verticalReach) * 1.75))
        p.x = min(max(p.x, -lateralLimit), lateralLimit)

        // 3. Enforce floor clearance: eye.y >= minFloorClearanceMeters.
        if p.y < floorMin {
            p.y = floorMin
        }

        // 4. Enforce upright wall plane clearance: dot(wallNormal, eye - wallOrigin) >= minWallClearanceMeters.
        let wallDistance = simd_dot(wallNormal, p - wallOrigin)
        if wallDistance < wallMin {
            p += wallNormal * (wallMin - wallDistance)
        }

        // 5. If hinge < 90° caused wall push to dip slightly below floor clearance, resolve both planes analytically.
        if p.y < floorMin {
            p.y = floorMin
            let remainingWall = wallMin - simd_dot(wallNormal, p - wallOrigin)
            if remainingWall > 0.0 {
                if wallNormal.z > 1e-4 {
                    p.z += remainingWall / wallNormal.z
                } else {
                    p.y += remainingWall / max(wallNormal.y, 1e-4)
                }
            }
        }

        // 6. Final radial guard if plane pushes somehow exceeded maxDist (interpolating safely in valid half-space).
        let postOffset = p - pivot
        let postDist = simd_length(postOffset)
        if postDist > maxDist && postDist > 1e-6 {
            // Pull horizontally toward pivot.x first while preserving plane clearances.
            let yzDistSq = postOffset.y * postOffset.y + postOffset.z * postOffset.z
            let maxXSq = max(maxDist * maxDist - yzDistSq, 0.0)
            let maxX = sqrt(maxXSq)
            if abs(p.x - pivot.x) > maxX {
                p.x = pivot.x + (p.x >= pivot.x ? maxX : -maxX)
            }
            let afterXOffset = p - pivot
            let afterXDist = simd_length(afterXOffset)
            if afterXDist > maxDist && afterXDist > 1e-6 {
                let scaled = pivot + afterXOffset * (maxDist / afterXDist)
                if scaled.y >= floorMin && simd_dot(wallNormal, scaled - wallOrigin) >= wallMin {
                    p = scaled
                }
            }
        }

        return p
    }
}
