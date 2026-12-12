import CoreGraphics
import Foundation
import simd

enum CreaseModel: String, CaseIterable, Codable, Sendable {
    case sharpHinge
    case bendRadiusTangent
}

enum BackWallMode: String, CaseIterable, Codable, Sendable {
    case deepRoom
    case coplanar
    case vertical90
}

enum TabletopPosture: Equatable, Sendable {
    case valid
    case reversedCameraOnFloor
    case flatOrUnfolded
    case closedCoverDisplay
    case unknown
}

/// A physical rectangular display panel defined in right-handed stage meters.
///
/// Corners follow Kooima's generalized projection convention:
/// - `pa`: bottom-left of the panel viewport (maps to NDC `(-1, -1)`)
/// - `pb`: bottom-right of the panel viewport (maps to NDC `(+1, -1)`)
/// - `pc`: top-left of the panel viewport (maps to NDC `(-1, +1)`)
/// - `pd`: top-right of the panel viewport (`pb + (pc - pa)`, maps to NDC `(+1, +1)`)
struct PanelQuad: Equatable, Sendable {
    let pa: SIMD3<Float>
    let pb: SIMD3<Float>
    let pc: SIMD3<Float>
    /// Normalized top-down UIKit/Metal viewport fraction in `[0, 1] × [0, 1]`.
    let normalizedViewport: CGRect

    var pd: SIMD3<Float> {
        pb + (pc - pa)
    }

    var width: Float {
        simd_length(pb - pa)
    }

    var height: Float {
        simd_length(pc - pa)
    }

    var right: SIMD3<Float> {
        let edge = pb - pa
        let len = simd_length(edge)
        return len > 1e-6 ? edge / len : SIMD3<Float>(1, 0, 0)
    }

    var up: SIMD3<Float> {
        let edge = pc - pa
        let len = simd_length(edge)
        return len > 1e-6 ? edge / len : SIMD3<Float>(0, 1, 0)
    }

    var normal: SIMD3<Float> {
        let n = simd_cross(right, up)
        let len = simd_length(n)
        return len > 1e-6 ? n / len : SIMD3<Float>(0, 0, 1)
    }

    var center: SIMD3<Float> {
        0.5 * (pa + pd)
    }
}

/// Safe 3D stage volume (in right-handed stage meters) that clears display bezels,
/// the fold crease, and upper camera/Dynamic Island `.occlusion` regions.
struct SafeStageEnvelope: Equatable, Sendable {
    let minBounds: SIMD3<Float>
    let maxBounds: SIMD3<Float>

    var center: SIMD3<Float> {
        0.5 * (minBounds + maxBounds)
    }

    var size: SIMD3<Float> {
        maxBounds - minBounds
    }

    /// ~52 mm cube centered on `stagePivot`, planted on `y = 0`, clear of bezels and upper `.occlusion`.
    static func sculpture(for geometry: FoldedStageGeometry) -> SafeStageEnvelope {
        let pivot = geometry.stagePivot
        let maxHalfX = max(geometry.widthMeters * 0.5 - 0.008, 0.010)
        let halfX = min(0.026, maxHalfX)

        let maxY = min(0.052, max(geometry.wallHeightMeters * 0.72, 0.020))

        let availBackZ = max(pivot.z - 0.006, 0.010)
        let availFrontZ = max(geometry.floorDepthMeters - pivot.z - 0.008, 0.010)
        let halfZ = min(0.026, min(availBackZ, availFrontZ))

        let minBounds = SIMD3<Float>(pivot.x - halfX, 0.0, pivot.z - halfZ)
        let maxBounds = SIMD3<Float>(pivot.x + halfX, maxY, pivot.z + halfZ)
        return SafeStageEnvelope(minBounds: minBounds, maxBounds: maxBounds)
    }

    /// Wide stage envelope (`x ∈ [-0.044, 0.044]`, `y ∈ [0, 0.046]`, `z ∈ [0.010, 0.056]` clamped to panel bounds).
    static func stageWide(for geometry: FoldedStageGeometry) -> SafeStageEnvelope {
        let maxHalfX = max(geometry.widthMeters * 0.5 - 0.008, 0.012)
        let halfX = min(0.044, maxHalfX)

        let maxY = min(0.046, max(geometry.wallHeightMeters * 0.68, 0.020))

        let minZ = min(0.010, max(geometry.floorDepthMeters * 0.20, 0.004))
        let maxZ = min(0.056, max(geometry.floorDepthMeters - 0.010, minZ + 0.010))

        let minBounds = SIMD3<Float>(-halfX, 0.0, minZ)
        let maxBounds = SIMD3<Float>(halfX, maxY, maxZ)
        return SafeStageEnvelope(minBounds: minBounds, maxBounds: maxBounds)
    }
}

/// Snapshot of system-reported `.division` and `.occlusion` reserved regions in view points,
/// already inset by each region's `margins`.
struct ReservedRegionsSnapshot: Equatable, Sendable {
    var viewBounds: CGRect = .zero
    var divisionInsetRect: CGRect? = nil
    var cameraOcclusionInsetRect: CGRect? = nil
    var allOcclusionInsetRects: [CGRect] = []
}

/// Physical and optical geometry of the folded iPhone Duo tabletop stage.
///
/// Stage coordinate system (right-handed, meters):
/// - Origin `(0, 0, 0)` at the center of the virtual hinge crease.
/// - `+X`: right along the crease (viewer's right).
/// - `+Y`: straight up perpendicular to the flat tabletop floor panel.
/// - `+Z`: forward along the floor panel toward the viewer.
struct FoldedStageGeometry: Equatable, Sendable {
    /// Physical unfolded width in meters: `1878 px / 430 ppi * 0.0254 m/in`.
    static let defaultPhysicalWidthMeters: Float = 0.11093
    /// Physical unfolded total height in meters: `2670 px / 430 ppi * 0.0254 m/in`.
    static let defaultPhysicalTotalHeightMeters: Float = 0.15772
    /// Angles below this threshold indicate the Duo is folded shut on its outer cover display.
    static let closedCoverThresholdDegrees: Float = 15.0
    /// Minimum active rendering angle so steep acute folds never tilt the back wall forward into stage geometry.
    static let minimumActiveHingeAngleDegrees: Float = 75.0
    /// Safe preview rendering angle used when closed on the cover display (`< 15°`).
    static let closedCoverPreviewAngleDegrees: Float = 119.0

    /// Interior hinge angle in degrees (`0°` = closed cover screen, `90°` = L-shape, `119°` = laptop tabletop, `180°` = flat).
    var hingeAngleDegrees: Float = 119.0 {
        didSet {
            if hingeAngleDegrees < Self.closedCoverThresholdDegrees {
                posture = .closedCoverDisplay
            } else if hingeAngleDegrees > 170.0 {
                posture = .flatOrUnfolded
            } else if posture == .closedCoverDisplay || posture == .flatOrUnfolded {
                posture = .valid
            }
        }
    }
    var panelScale: Float = 1.0
    var creaseModel: CreaseModel = .sharpHinge
    var backWallMode: BackWallMode = .deepRoom
    /// Split fraction from the top of the view, derived from `divisionInsetRect.midY / viewBounds.height`.
    var splitFraction: Float = 0.5
    var curvedBandWidthMeters: Float = 0.008
    /// Normalized top-down `[0, 1] × [0, 1]` center of the active camera `.occlusion` patch.
    var cameraPatchNormalizedCenter: SIMD2<Float>? = nil
    var posture: TabletopPosture = .valid

    /// True when the hardware hinge is folded shut (`< 15°`) on the outer cover display.
    var isClosedCoverDisplay: Bool {
        hingeAngleDegrees < Self.closedCoverThresholdDegrees
    }

    /// Safe rendering hinge angle in degrees:
    /// - `< 15°` (closed cover screen): falls back to safe `119°` preview geometry (wall leans back cleanly).
    /// - `15°..<75°`: clamps to `75°` so the wall never leans sharply forward into stage geometry.
    /// - `75°...180°`: renders at the live angle (clamped `<= 180°`).
    var renderHingeAngleDegrees: Float {
        if hingeAngleDegrees < Self.closedCoverThresholdDegrees {
            return Self.closedCoverPreviewAngleDegrees
        }
        return min(max(hingeAngleDegrees, Self.minimumActiveHingeAngleDegrees), 180.0)
    }

    /// Applies the user's hinge angle calibration offset and clamps to `[75°, 180°]`,
    /// returning the safe `119°` preview angle when closed on the cover display (`< 15°`).
    func effectiveHingeAngleDegrees(calibration: CalibrationSettings) -> Float {
        if hingeAngleDegrees < Self.closedCoverThresholdDegrees {
            return Self.closedCoverPreviewAngleDegrees
        }
        return min(
            max(hingeAngleDegrees + calibration.hingeAngleOffsetDegrees, Self.minimumActiveHingeAngleDegrees),
            180.0
        )
    }

    /// Clamped interior hinge angle in radians used for stage geometry rendering.
    var hingeAngleRadians: Float {
        renderHingeAngleDegrees * (.pi / 180.0)
    }

    var widthMeters: Float {
        Self.defaultPhysicalWidthMeters * panelScale
    }

    var wallHeightMeters: Float {
        Self.defaultPhysicalTotalHeightMeters * panelScale * splitFraction
    }

    var floorDepthMeters: Float {
        Self.defaultPhysicalTotalHeightMeters * panelScale * (1.0 - splitFraction)
    }

    /// Unit vector pointing from the crease upward along the upright wall panel.
    /// At `119°`, `sin > 0` and `cos < 0`, tilting up (`+Y`) and back (`-Z`) away from the viewer.
    var wallUpDirection: SIMD3<Float> {
        let theta = hingeAngleRadians
        return SIMD3<Float>(0.0, sin(theta), cos(theta))
    }

    /// Unit normal of the upright wall panel pointing toward the viewer (`+Z`, and `+Y` when `theta > 90°`).
    var wallNormal: SIMD3<Float> {
        let theta = hingeAngleRadians
        return SIMD3<Float>(0.0, -cos(theta), sin(theta))
    }

    var floorNormal: SIMD3<Float> {
        SIMD3<Float>(0.0, 1.0, 0.0)
    }

    var stagePivot: SIMD3<Float> {
        SIMD3<Float>(0.0, 0.0, floorDepthMeters * 0.42)
    }

    /// Outward tangent-offset shift `deltaS(theta) = (L/2) * (tan(alpha/2)/(alpha/2) - 1)`
    /// where `alpha = pi - theta` for `.bendRadiusTangent`, smoothly zero as `alpha -> 0`.
    var bendTangentOffsetMeters: Float {
        guard creaseModel == .bendRadiusTangent else { return 0.0 }
        let theta = hingeAngleRadians
        let alpha = max(Float.pi - theta, 0.0)
        let halfAlpha = min(alpha * 0.5, Float.pi * 0.49)
        let ratioMinusOne: Float
        if halfAlpha < 1e-3 {
            // Taylor series: tan(u)/u - 1 = u^2/3 + 2*u^4/15 + ...
            let u2 = halfAlpha * halfAlpha
            ratioMinusOne = (u2 / 3.0) + (2.0 * u2 * u2 / 15.0)
        } else {
            ratioMinusOne = (tan(halfAlpha) / halfAlpha) - 1.0
        }
        return (curvedBandWidthMeters * 0.5) * max(ratioMinusOne, 0.0)
    }

    /// Upright upper panel (top viewport `y ∈ [0, splitFraction]`).
    var wallPanel: PanelQuad {
        let halfW = widthMeters * 0.5
        let wallUp = wallUpDirection
        let deltaS = bendTangentOffsetMeters
        let baseShift = wallUp * deltaS
        let topShift = wallUp * (deltaS + wallHeightMeters)

        return PanelQuad(
            pa: SIMD3<Float>(-halfW, 0.0, 0.0) + baseShift,
            pb: SIMD3<Float>(halfW, 0.0, 0.0) + baseShift,
            pc: SIMD3<Float>(-halfW, 0.0, 0.0) + topShift,
            normalizedViewport: CGRect(x: 0.0, y: 0.0, width: 1.0, height: Double(splitFraction))
        )
    }

    /// Flat tabletop lower panel (bottom viewport `y ∈ [splitFraction, 1]`).
    /// `vr = (+1, 0, 0)`, `vu = (0, 0, -1)`, `vn = cross(vr, vu) = (0, +1, 0)`.
    var floorPanel: PanelQuad {
        let halfW = widthMeters * 0.5
        let deltaS = bendTangentOffsetMeters
        let frontZ = deltaS + floorDepthMeters
        let creaseZ = deltaS

        return PanelQuad(
            pa: SIMD3<Float>(-halfW, 0.0, frontZ),
            pb: SIMD3<Float>(halfW, 0.0, frontZ),
            pc: SIMD3<Float>(-halfW, 0.0, creaseZ),
            normalizedViewport: CGRect(
                x: 0.0,
                y: Double(splitFraction),
                width: 1.0,
                height: Double(1.0 - splitFraction)
            )
        )
    }

    /// Returns a recessed vertical backdrop at `z = -0.08 m` for `.deepRoom`,
    /// `wallPanel` for `.coplanar`, or a vertical 90° virtual back wall at `z = 0` for `.vertical90`.
    var virtualBackWallPanel: PanelQuad {
        switch backWallMode {
        case .deepRoom:
            let halfW = widthMeters * 0.5
            return PanelQuad(
                pa: SIMD3<Float>(-halfW, 0.0, -0.08),
                pb: SIMD3<Float>(halfW, 0.0, -0.08),
                pc: SIMD3<Float>(-halfW, wallHeightMeters, -0.08),
                normalizedViewport: wallPanel.normalizedViewport
            )
        case .coplanar:
            return wallPanel
        case .vertical90:
            let halfW = widthMeters * 0.5
            return PanelQuad(
                pa: SIMD3<Float>(-halfW, 0.0, 0.0),
                pb: SIMD3<Float>(halfW, 0.0, 0.0),
                pc: SIMD3<Float>(-halfW, wallHeightMeters, 0.0),
                normalizedViewport: wallPanel.normalizedViewport
            )
        }
    }

    /// Rigid transform mapping panel-aligned camera coordinates
    /// (`+X` screen-right, `+Y` screen-up, `+Z` out of upright screen toward viewer)
    /// into right-handed stage meters. Rotates rigidly with the upright wall panel as the hinge angle changes.
    func cameraToStageTransform(calibration: CalibrationSettings) -> simd_float4x4 {
        let panel = wallPanel
        let right = panel.right
        let up = panel.up
        let normal = panel.normal

        // Locate camera lens on the upright wall panel from `.occlusion` patch or top-center fallback.
        let u: Float
        let vFromCrease: Float
        if let patch = cameraPatchNormalizedCenter {
            u = min(max(patch.x, 0.0), 1.0)
            let safeSplit = max(splitFraction, 1e-4)
            vFromCrease = min(max(1.0 - (patch.y / safeSplit), 0.0), 1.0)
        } else {
            // Default fallback near top-center of upright display (~6 mm below top edge).
            u = 0.5
            vFromCrease = 0.92
        }

        let panelLensPoint = panel.pa + right * (u * panel.width) + up * (vFromCrease * panel.height)
        let offset = calibration.cameraOffsetMeters
        let origin = panelLensPoint + right * offset.x + up * offset.y + normal * offset.z

        // Panel basis columns: (right, wallUpDirection, wallNormal), right-handed orthonormal.
        let panelBasis = simd_float3x3(columns: (right, up, normal))

        let yawRad = calibration.cameraYawOffsetDegrees * (.pi / 180.0)
        let pitchRad = calibration.cameraPitchOffsetDegrees * (.pi / 180.0)

        let cy = cos(yawRad)
        let sy = sin(yawRad)
        let yawMatrix = simd_float3x3(columns: (
            SIMD3<Float>(cy, 0.0, -sy),
            SIMD3<Float>(0.0, 1.0, 0.0),
            SIMD3<Float>(sy, 0.0, cy)
        ))

        let cp = cos(pitchRad)
        let sp = sin(pitchRad)
        let pitchMatrix = simd_float3x3(columns: (
            SIMD3<Float>(1.0, 0.0, 0.0),
            SIMD3<Float>(0.0, cp, sp),
            SIMD3<Float>(0.0, -sp, cp)
        ))

        let rotation = panelBasis * yawMatrix * pitchMatrix

        return simd_float4x4(columns: (
            SIMD4<Float>(rotation.columns.0, 0.0),
            SIMD4<Float>(rotation.columns.1, 0.0),
            SIMD4<Float>(rotation.columns.2, 0.0),
            SIMD4<Float>(origin, 1.0)
        ))
    }

    /// Updates split fraction, curved crease band width, camera patch center, and tabletop posture
    /// from system reserved-region geometry and optional CoreMotion gravity.
    mutating func update(regions: ReservedRegionsSnapshot, gravity: SIMD3<Float>?) {
        let bounds = regions.viewBounds
        if bounds.height > 1.0 {
            if let division = regions.divisionInsetRect {
                let rawSplit = Float((division.midY - bounds.minY) / bounds.height)
                splitFraction = min(max(rawSplit, 0.25), 0.75)

                let bandFraction = Float(max(division.height, 0.0) / bounds.height)
                if bandFraction > 0.001 {
                    let meters = bandFraction * Self.defaultPhysicalTotalHeightMeters * panelScale
                    curvedBandWidthMeters = min(max(meters, 0.002), 0.030)
                }
            }

            if bounds.width > 1.0,
               let camRect = regions.cameraOcclusionInsetRect ?? regions.allOcclusionInsetRects.first
            {
                let nx = Float((camRect.midX - bounds.minX) / bounds.width)
                let ny = Float((camRect.midY - bounds.minY) / bounds.height)
                cameraPatchNormalizedCenter = SIMD2<Float>(
                    min(max(nx, 0.0), 1.0),
                    min(max(ny, 0.0), 1.0)
                )
            }
        }

        posture = evaluatePosture(gravity: gravity)
    }

    private func evaluatePosture(gravity: SIMD3<Float>?) -> TabletopPosture {
        if hingeAngleDegrees < Self.closedCoverThresholdDegrees {
            return .closedCoverDisplay
        }

        if hingeAngleDegrees > 170.0 {
            return .flatOrUnfolded
        }

        if let camCenter = cameraPatchNormalizedCenter, camCenter.y > splitFraction + 0.02 {
            return .reversedCameraOnFloor
        }

        if let g = gravity {
            let len = simd_length(g)
            if len > 0.1 {
                let gn = g / len
                // If the camera half is lying flat on the table (gravity nearly perpendicular to its screen
                // with negligible vertical-along-screen component) while the device is folded, the device is reversed.
                if abs(gn.z) > 0.92 && abs(gn.y) < 0.28 && abs(gn.x) < 0.28 {
                    return .reversedCameraOnFloor
                }
            }
        }

        return .valid
    }
}
