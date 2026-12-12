import CoreFoundation
import Foundation
import simd

#if canImport(ARKit) && !targetEnvironment(simulator)
import ARKit
#endif

// MARK: - ARKit 52 BlendShape Index & Cross-Rig Alias Matcher

/// Canonical 52 ARKit facial blendshape channels (`0...51`), shared byte-for-byte between
/// the tracking engine (Track A) and GPU morph/skinning renderer (Track B).
enum ARKitBlendShapeIndex: Int, CaseIterable, Sendable {
    // Brows (5)
    case browDownLeft = 0
    case browDownRight
    case browInnerUp
    case browOuterUpLeft
    case browOuterUpRight

    // Cheeks (3)
    case cheekPuff
    case cheekSquintLeft
    case cheekSquintRight

    // Eyes (14)
    case eyeBlinkLeft
    case eyeBlinkRight
    case eyeLookDownLeft
    case eyeLookDownRight
    case eyeLookInLeft
    case eyeLookInRight
    case eyeLookOutLeft
    case eyeLookOutRight
    case eyeLookUpLeft
    case eyeLookUpRight
    case eyeSquintLeft
    case eyeSquintRight
    case eyeWideLeft
    case eyeWideRight

    // Jaw (4)
    case jawForward
    case jawLeft
    case jawRight
    case jawOpen

    // Mouth (23)
    case mouthClose
    case mouthDimpleLeft
    case mouthDimpleRight
    case mouthFrownLeft
    case mouthFrownRight
    case mouthFunnel
    case mouthLeft
    case mouthLowerDownLeft
    case mouthLowerDownRight
    case mouthPressLeft
    case mouthPressRight
    case mouthPucker
    case mouthRight
    case mouthRollLower
    case mouthRollUpper
    case mouthShrugLower
    case mouthShrugUpper
    case mouthSmileLeft
    case mouthSmileRight
    case mouthStretchLeft
    case mouthStretchRight
    case mouthUpperUpLeft
    case mouthUpperUpRight

    // Nose (2)
    case noseSneerLeft
    case noseSneerRight

    // Tongue (1)
    case tongueOut

    /// Exact camelCase Apple ARKit blendshape identifier (e.g. `"mouthSmileLeft"`).
    var arkitName: String {
        switch self {
        case .browDownLeft: return "browDownLeft"
        case .browDownRight: return "browDownRight"
        case .browInnerUp: return "browInnerUp"
        case .browOuterUpLeft: return "browOuterUpLeft"
        case .browOuterUpRight: return "browOuterUpRight"
        case .cheekPuff: return "cheekPuff"
        case .cheekSquintLeft: return "cheekSquintLeft"
        case .cheekSquintRight: return "cheekSquintRight"
        case .eyeBlinkLeft: return "eyeBlinkLeft"
        case .eyeBlinkRight: return "eyeBlinkRight"
        case .eyeLookDownLeft: return "eyeLookDownLeft"
        case .eyeLookDownRight: return "eyeLookDownRight"
        case .eyeLookInLeft: return "eyeLookInLeft"
        case .eyeLookInRight: return "eyeLookInRight"
        case .eyeLookOutLeft: return "eyeLookOutLeft"
        case .eyeLookOutRight: return "eyeLookOutRight"
        case .eyeLookUpLeft: return "eyeLookUpLeft"
        case .eyeLookUpRight: return "eyeLookUpRight"
        case .eyeSquintLeft: return "eyeSquintLeft"
        case .eyeSquintRight: return "eyeSquintRight"
        case .eyeWideLeft: return "eyeWideLeft"
        case .eyeWideRight: return "eyeWideRight"
        case .jawForward: return "jawForward"
        case .jawLeft: return "jawLeft"
        case .jawRight: return "jawRight"
        case .jawOpen: return "jawOpen"
        case .mouthClose: return "mouthClose"
        case .mouthDimpleLeft: return "mouthDimpleLeft"
        case .mouthDimpleRight: return "mouthDimpleRight"
        case .mouthFrownLeft: return "mouthFrownLeft"
        case .mouthFrownRight: return "mouthFrownRight"
        case .mouthFunnel: return "mouthFunnel"
        case .mouthLeft: return "mouthLeft"
        case .mouthLowerDownLeft: return "mouthLowerDownLeft"
        case .mouthLowerDownRight: return "mouthLowerDownRight"
        case .mouthPressLeft: return "mouthPressLeft"
        case .mouthPressRight: return "mouthPressRight"
        case .mouthPucker: return "mouthPucker"
        case .mouthRight: return "mouthRight"
        case .mouthRollLower: return "mouthRollLower"
        case .mouthRollUpper: return "mouthRollUpper"
        case .mouthShrugLower: return "mouthShrugLower"
        case .mouthShrugUpper: return "mouthShrugUpper"
        case .mouthSmileLeft: return "mouthSmileLeft"
        case .mouthSmileRight: return "mouthSmileRight"
        case .mouthStretchLeft: return "mouthStretchLeft"
        case .mouthStretchRight: return "mouthStretchRight"
        case .mouthUpperUpLeft: return "mouthUpperUpLeft"
        case .mouthUpperUpRight: return "mouthUpperUpRight"
        case .noseSneerLeft: return "noseSneerLeft"
        case .noseSneerRight: return "noseSneerRight"
        case .tongueOut: return "tongueOut"
        }
    }

    #if canImport(ARKit) && !targetEnvironment(simulator)
    /// Strongly-typed Apple ARKit `ARFaceAnchor.BlendShapeLocation` key.
    var arkitLocation: ARFaceAnchor.BlendShapeLocation {
        switch self {
        case .browDownLeft: return .browDownLeft
        case .browDownRight: return .browDownRight
        case .browInnerUp: return .browInnerUp
        case .browOuterUpLeft: return .browOuterUpLeft
        case .browOuterUpRight: return .browOuterUpRight
        case .cheekPuff: return .cheekPuff
        case .cheekSquintLeft: return .cheekSquintLeft
        case .cheekSquintRight: return .cheekSquintRight
        case .eyeBlinkLeft: return .eyeBlinkLeft
        case .eyeBlinkRight: return .eyeBlinkRight
        case .eyeLookDownLeft: return .eyeLookDownLeft
        case .eyeLookDownRight: return .eyeLookDownRight
        case .eyeLookInLeft: return .eyeLookInLeft
        case .eyeLookInRight: return .eyeLookInRight
        case .eyeLookOutLeft: return .eyeLookOutLeft
        case .eyeLookOutRight: return .eyeLookOutRight
        case .eyeLookUpLeft: return .eyeLookUpLeft
        case .eyeLookUpRight: return .eyeLookUpRight
        case .eyeSquintLeft: return .eyeSquintLeft
        case .eyeSquintRight: return .eyeSquintRight
        case .eyeWideLeft: return .eyeWideLeft
        case .eyeWideRight: return .eyeWideRight
        case .jawForward: return .jawForward
        case .jawLeft: return .jawLeft
        case .jawRight: return .jawRight
        case .jawOpen: return .jawOpen
        case .mouthClose: return .mouthClose
        case .mouthDimpleLeft: return .mouthDimpleLeft
        case .mouthDimpleRight: return .mouthDimpleRight
        case .mouthFrownLeft: return .mouthFrownLeft
        case .mouthFrownRight: return .mouthFrownRight
        case .mouthFunnel: return .mouthFunnel
        case .mouthLeft: return .mouthLeft
        case .mouthLowerDownLeft: return .mouthLowerDownLeft
        case .mouthLowerDownRight: return .mouthLowerDownRight
        case .mouthPressLeft: return .mouthPressLeft
        case .mouthPressRight: return .mouthPressRight
        case .mouthPucker: return .mouthPucker
        case .mouthRight: return .mouthRight
        case .mouthRollLower: return .mouthRollLower
        case .mouthRollUpper: return .mouthRollUpper
        case .mouthShrugLower: return .mouthShrugLower
        case .mouthShrugUpper: return .mouthShrugUpper
        case .mouthSmileLeft: return .mouthSmileLeft
        case .mouthSmileRight: return .mouthSmileRight
        case .mouthStretchLeft: return .mouthStretchLeft
        case .mouthStretchRight: return .mouthStretchRight
        case .mouthUpperUpLeft: return .mouthUpperUpLeft
        case .mouthUpperUpRight: return .mouthUpperUpRight
        case .noseSneerLeft: return .noseSneerLeft
        case .noseSneerRight: return .noseSneerRight
        case .tongueOut: return .tongueOut
        }
    }
    #endif

    /// Matches morph target / blendshape names across standard ARKit (camelCase/PascalCase/snake_case),
    /// ICT-FaceKit (`_L`/`_R` & split symmetric shapes like `browInnerUp_L`, `cheekPuff_L`),
    /// Avaturn T2 / Ready Player Me (`Wolf3D_Head.mouthSmileLeft`, `viseme_aa`),
    /// MetaPerson / Character Creator (`Eye_Blink_L`, `Brow_Drop_L`, `Mouth_Drop_Lower`), and Blender `.L`/`.R`.
    static func match(morphTargetName: String) -> ARKitBlendShapeIndex? {
        let trimmed = morphTargetName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }

        // Build candidate strings: strip mesh/rig namespace prefix (e.g. `Wolf3D_Head.eyeBlinkLeft`
        // or `rig:mouthSmile_R`) while preserving Blender `.L`/`.R` side suffixes.
        var candidates: [String] = []
        candidates.reserveCapacity(3)

        let namespaceStripped = stripNamespacePrefix(trimmed)
        if namespaceStripped != trimmed {
            candidates.append(namespaceStripped)
        }
        candidates.append(trimmed)

        for candidate in candidates {
            if let hit = matchSingleCandidate(candidate) {
                return hit
            }
        }
        return nil
    }

    // MARK: - Normalization & Lookup Table

    private static let lookupTable: [String: ARKitBlendShapeIndex] = {
        var table: [String: ARKitBlendShapeIndex] = [:]
        table.reserveCapacity(128)

        // All 52 canonical ARKit keys (lowercased alphanumeric).
        for shape in ARKitBlendShapeIndex.allCases {
            table[shape.arkitName.lowercased()] = shape
        }

        // ICT-FaceKit & split-symmetric variants (`browInnerUp_L`/`_R`, `cheekPuff_L`/`_R`, etc.).
        let splitSymmetric: [(String, ARKitBlendShapeIndex)] = [
            ("browinnerupleft", .browInnerUp),
            ("browinnerupright", .browInnerUp),
            ("cheekpuffleft", .cheekPuff),
            ("cheekpuffright", .cheekPuff),
            ("jawforwardleft", .jawForward),
            ("jawforwardright", .jawForward),
            ("jawopenleft", .jawOpen),
            ("jawopenright", .jawOpen),
            ("mouthcloseleft", .mouthClose),
            ("mouthcloseright", .mouthClose),
            ("mouthfunnelleft", .mouthFunnel),
            ("mouthfunnelright", .mouthFunnel),
            ("mouthpuckerleft", .mouthPucker),
            ("mouthpuckerright", .mouthPucker),
            ("mouthrolllowerleft", .mouthRollLower),
            ("mouthrolllowerright", .mouthRollLower),
            ("mouthrollupperleft", .mouthRollUpper),
            ("mouthrollupperright", .mouthRollUpper),
            ("mouthshruglowerleft", .mouthShrugLower),
            ("mouthshruglowerright", .mouthShrugLower),
            ("mouthshrugupperleft", .mouthShrugUpper),
            ("mouthshrugupperright", .mouthShrugUpper),
            ("tongueoutleft", .tongueOut),
            ("tongueoutright", .tongueOut),
        ]

        // Avaturn / Ready Player Me / Oculus / VRM viseme aliases (symmetric mouth targets).
        let visemeAliases: [(String, ARKitBlendShapeIndex)] = [
            ("visemeaa", .jawOpen),
            ("vrcvaa", .jawOpen),
            ("mouthopen", .jawOpen),
            ("jawdrop", .jawOpen),
            ("visemeo", .mouthFunnel),
            ("visemeoh", .mouthFunnel),
            ("vrcvo", .mouthFunnel),
            ("vrcvoh", .mouthFunnel),
            ("moutho", .mouthFunnel),
            ("visemeu", .mouthPucker),
            ("visemeou", .mouthPucker),
            ("vrcvu", .mouthPucker),
            ("vrcvou", .mouthPucker),
            ("mouthu", .mouthPucker),
            ("visemepp", .mouthClose),
            ("visemembp", .mouthClose),
            ("vrcvpp", .mouthClose),
            ("mouthlipstogether", .mouthClose),
            ("visemeff", .mouthRollLower),
            ("visemefv", .mouthRollLower),
            ("vrcvff", .mouthRollLower),
        ]

        // MetaPerson / Reallusion CC4 / AvatarSDK common rig naming conventions.
        let rigAliases: [(String, ARKitBlendShapeIndex)] = [
            ("browdropleft", .browDownLeft),
            ("browdropright", .browDownRight),
            ("browlowerleft", .browDownLeft),
            ("browlowerright", .browDownRight),
            ("browraiseinner", .browInnerUp),
            ("browraiseinnerleft", .browInnerUp),
            ("browraiseinnerright", .browInnerUp),
            ("browraiseouterleft", .browOuterUpLeft),
            ("browraiseouterright", .browOuterUpRight),
            ("cheekblow", .cheekPuff),
            ("cheekblowleft", .cheekPuff),
            ("cheekblowright", .cheekPuff),
            ("cheekraiseleft", .cheekSquintLeft),
            ("cheekraiseright", .cheekSquintRight),
            ("mouthdroplower", .jawOpen),
            ("mouthdropleft", .mouthLowerDownLeft),
            ("mouthdropright", .mouthLowerDownRight),
            ("mouthcornerpullleft", .mouthSmileLeft),
            ("mouthcornerpullright", .mouthSmileRight),
            ("mouthcornerdepressleft", .mouthFrownLeft),
            ("mouthcornerdepressright", .mouthFrownRight),
            ("eyellookdown", .eyeLookDownLeft),
            ("eyerlookdown", .eyeLookDownRight),
            ("eyellookup", .eyeLookUpLeft),
            ("eyerlookup", .eyeLookUpRight),
            ("eyellookin", .eyeLookInLeft),
            ("eyerlookin", .eyeLookInRight),
            ("eyellookout", .eyeLookOutLeft),
            ("eyerlookout", .eyeLookOutRight),
            // Character Creator Eye_L_Look_L (outward for left eye) / Eye_L_Look_R (inward for left eye).
            ("eyellookl", .eyeLookOutLeft),
            ("eyellookr", .eyeLookInLeft),
            ("eyerlookl", .eyeLookInRight),
            ("eyerlookr", .eyeLookOutRight),
            ("eyelblink", .eyeBlinkLeft),
            ("eyerblink", .eyeBlinkRight),
            ("eyelwide", .eyeWideLeft),
            ("eyerwide", .eyeWideRight),
            ("eyelsquint", .eyeSquintLeft),
            ("eyersquint", .eyeSquintRight),
            ("nosescrunchleft", .noseSneerLeft),
            ("nosescrunchright", .noseSneerRight),
        ]

        for (key, value) in splitSymmetric + visemeAliases + rigAliases {
            table[key] = value
        }
        return table
    }()

    private static func stripNamespacePrefix(_ raw: String) -> String {
        var current = raw
        // Strip path or Maya/FBX namespace prefixes separated by `/` or `:`.
        if let sepIdx = current.lastIndex(where: { $0 == ":" || $0 == "/" }) {
            let next = current.index(after: sepIdx)
            if next < current.endIndex {
                current = String(current[next...])
            }
        }
        // Strip mesh prefix separated by `.` UNLESS the trailing component is a Blender side tag (`.L`/`.R`).
        if let dotIdx = current.lastIndex(of: ".") {
            let suffix = String(current[current.index(after: dotIdx)...])
            let lowerSuffix = suffix.lowercased()
            let isSideSuffix = (lowerSuffix == "l" || lowerSuffix == "r" || lowerSuffix == "left" || lowerSuffix == "right")
            if !isSideSuffix && !suffix.isEmpty {
                current = suffix
            } else if isSideSuffix, let prevDotIdx = current[..<dotIdx].lastIndex(of: ".") {
                let next = current.index(after: prevDotIdx)
                if next < current.endIndex {
                    current = String(current[next...])
                }
            }
        }
        return current
    }

    private static func matchSingleCandidate(_ candidate: String) -> ARKitBlendShapeIndex? {
        // Strip common leading prefixes (`bs_`, `arkit_`, `blendshape_`, `morph_`, `shapekey_`, `ctrl_`).
        var working = candidate
        let lowerWorking = working.lowercased()
        let removablePrefixes = ["blendshape_", "shapekey_", "arkit_", "morph_", "ctrl_", "bs_"]
        for prefix in removablePrefixes where lowerWorking.hasPrefix(prefix) {
            working = String(working.dropFirst(prefix.count))
            break
        }

        // Tokenize on `_`, `-`, `.`, and whitespace so `_L`/`_R` and `L_`/`R_` expand cleanly
        // without corrupting internal `l`/`r` letters in words like `Roll` or `Lower`.
        let rawTokens = working
            .split(whereSeparator: { $0 == "_" || $0 == "-" || $0 == "." || $0.isWhitespace })
            .map { String($0).lowercased() }
            .filter { !$0.isEmpty }

        guard !rawTokens.isEmpty else { return nil }

        // 1. Direct alphanumeric collapse (handles camelCase, PascalCase, snake_case, and CC4 Eye_L_Look_Down).
        let directCollapsed = rawTokens.joined().filter { $0.isLetter || $0.isNumber }
        if let hit = lookupTable[directCollapsed] {
            return hit
        }

        // 2. Expand trailing or leading single-letter side tokens (`_L`, `_R`, `.L`, `.R`, `L_`, `R_`).
        var expandedTokens = rawTokens
        if expandedTokens.count >= 2 {
            if let last = expandedTokens.last {
                if last == "l" {
                    expandedTokens[expandedTokens.count - 1] = "left"
                } else if last == "r" {
                    expandedTokens[expandedTokens.count - 1] = "right"
                }
            }
            if let first = expandedTokens.first, first == "l" || first == "r" {
                let side = (first == "l") ? "left" : "right"
                expandedTokens.removeFirst()
                expandedTokens.append(side)
            }
        }

        let expandedCollapsed = expandedTokens.joined().filter { $0.isLetter || $0.isNumber }
        if let hit = lookupTable[expandedCollapsed] {
            return hit
        }

        // 3. Move leading `left`/`right` token or camelCase prefix to the suffix (e.g. `LeftEyeBlink` -> `eyeblinkleft`).
        if expandedCollapsed.hasPrefix("left") && expandedCollapsed.count > 4 {
            let moved = String(expandedCollapsed.dropFirst(4)) + "left"
            if let hit = lookupTable[moved] {
                return hit
            }
        } else if expandedCollapsed.hasPrefix("right") && expandedCollapsed.count > 5 {
            let moved = String(expandedCollapsed.dropFirst(5)) + "right"
            if let hit = lookupTable[moved] {
                return hit
            }
        }

        // 4. Handle camelCase + trailing `Left`/`Right` separated by an inner `L`/`R` token (e.g. `eye_l_blink`).
        if rawTokens.count >= 3 {
            var side: String?
            var filtered: [String] = []
            filtered.reserveCapacity(rawTokens.count)
            for token in rawTokens {
                if side == nil && (token == "l" || token == "left") {
                    side = "left"
                } else if side == nil && (token == "r" || token == "right") {
                    side = "right"
                } else {
                    filtered.append(token)
                }
            }
            if let side {
                let reordered = (filtered.joined() + side).filter { $0.isLetter || $0.isNumber }
                if let hit = lookupTable[reordered] {
                    return hit
                }
            }
        }

        return nil
    }
}

// MARK: - Tracking Source & Per-Frame Avatar Driving Signal

/// Origin of an `AvatarTrackingFrame`.
enum AvatarTrackingSource: String, Sendable {
    case arkitTrueDepth
    case visionLandmarks
    case demoProcedural
    case idle
}

/// Self-contained per-frame facial expression, eye gaze, head pose, and procedural upper-body
/// driving signal shared between Track A (tracking/filtering) and Track B (GPU avatar rendering).
struct AvatarTrackingFrame: Sendable {
    static let blendShapeCount = 52
    static let quantizedByteCount = 84

    var timestamp: CFTimeInterval
    var isTracked: Bool
    var source: AvatarTrackingSource
    var trackingConfidence: Float
    var headTranslationMeters: SIMD3<Float>
    var headRotation: simd_quatf
    /// Left eye `(pitch, yaw)` in radians (`+pitch` up, `+yaw` toward face `+X`).
    var leftEyePitchYaw: SIMD2<Float>
    /// Right eye `(pitch, yaw)` in radians (`+pitch` up, `+yaw` toward face `+X`).
    var rightEyePitchYaw: SIMD2<Float>
    /// 3D gaze target point in face-local meters (`+Z` forward out of face).
    var lookAtPoint: SIMD3<Float>
    /// Normalized ARKit-52 blendshape coefficients (always length 52, values in `[0, 1]`).
    var blendShapes: [Float]
    /// Procedural upper-body/chest rotation `(pitch, yaw, roll)` in radians.
    var torsoRotation: SIMD3<Float>
    /// Procedural upper-body lean `(leanX, leanZ)` in meters.
    var torsoLeanXZ: SIMD2<Float>
    /// Continuous `0.25 Hz` breathing phase in `[0, 1]`.
    var breathPhase: Float
    /// `true` once `AvatarExpressionFilter` has already applied closed-mouth deadzone, bilabial lip-seal
    /// gating, and blink de-biasing, preventing downstream renderers from double-attenuating `jawOpen`.
    var isExpressionFiltered: Bool

    init(
        timestamp: CFTimeInterval = 0.0,
        isTracked: Bool = false,
        source: AvatarTrackingSource = .idle,
        trackingConfidence: Float = 0.0,
        headTranslationMeters: SIMD3<Float> = .zero,
        headRotation: simd_quatf = simd_quatf(ix: 0.0, iy: 0.0, iz: 0.0, r: 1.0),
        leftEyePitchYaw: SIMD2<Float> = .zero,
        rightEyePitchYaw: SIMD2<Float> = .zero,
        lookAtPoint: SIMD3<Float> = SIMD3<Float>(0.0, 0.0, 0.5),
        blendShapes: [Float] = [Float](repeating: 0.0, count: AvatarTrackingFrame.blendShapeCount),
        torsoRotation: SIMD3<Float> = .zero,
        torsoLeanXZ: SIMD2<Float> = .zero,
        breathPhase: Float = 0.0,
        isExpressionFiltered: Bool = false
    ) {
        self.timestamp = timestamp.isFinite ? timestamp : 0.0
        self.isTracked = isTracked
        self.source = source
        self.trackingConfidence = Self.clampUnit(trackingConfidence)
        self.headTranslationMeters = Self.finiteOrZero(headTranslationMeters)
        self.headRotation = Self.safeNormalizedQuaternion(headRotation)
        self.leftEyePitchYaw = Self.finiteOrZero(leftEyePitchYaw)
        self.rightEyePitchYaw = Self.finiteOrZero(rightEyePitchYaw)
        self.lookAtPoint = Self.finiteOrFallback(lookAtPoint, fallback: SIMD3<Float>(0.0, 0.0, 0.5))
        self.blendShapes = Self.normalizedBlendShapes(blendShapes)
        self.torsoRotation = Self.finiteOrZero(torsoRotation)
        self.torsoLeanXZ = Self.finiteOrZero(torsoLeanXZ)
        self.breathPhase = Self.clampUnit(breathPhase)
        self.isExpressionFiltered = isExpressionFiltered
    }

    static let neutral = AvatarTrackingFrame()

    subscript(_ shape: ARKitBlendShapeIndex) -> Float {
        get {
            let idx = shape.rawValue
            guard idx >= 0, idx < blendShapes.count else { return 0.0 }
            let val = blendShapes[idx]
            return val.isFinite ? min(max(val, 0.0), 1.0) : 0.0
        }
        set {
            if blendShapes.count != Self.blendShapeCount {
                blendShapes = Self.normalizedBlendShapes(blendShapes)
            }
            let idx = shape.rawValue
            guard idx >= 0, idx < Self.blendShapeCount else { return }
            blendShapes[idx] = Self.clampUnit(newValue)
        }
    }

    /// Smooth linear + SLERP interpolation between two frames (`t ∈ [0, 1]`), useful for
    /// 60 Hz → 120 Hz display presentation and graceful loss-of-tracking ease-to-neutral.
    static func interpolate(from a: AvatarTrackingFrame, to b: AvatarTrackingFrame, t: Float) -> AvatarTrackingFrame {
        let u = clampUnit(t)
        var blendedShapes = [Float](repeating: 0.0, count: blendShapeCount)
        let countA = a.blendShapes.count
        let countB = b.blendShapes.count
        for i in 0..<blendShapeCount {
            let va = i < countA ? a.blendShapes[i] : 0.0
            let vb = i < countB ? b.blendShapes[i] : 0.0
            blendedShapes[i] = clampUnit(va + (vb - va) * u)
        }

        // Align quaternion hemisphere before SLERP so interpolation always takes the shortest arc.
        let qa = safeNormalizedQuaternion(a.headRotation)
        var qb = safeNormalizedQuaternion(b.headRotation)
        if simd_dot(qa.vector, qb.vector) < 0.0 {
            qb = simd_quatf(vector: -qb.vector)
        }
        let blendedRot = safeNormalizedQuaternion(simd_slerp(qa, qb, u))

        return AvatarTrackingFrame(
            timestamp: a.timestamp + (b.timestamp - a.timestamp) * Double(u),
            isTracked: u < 0.5 ? a.isTracked : b.isTracked,
            source: u < 0.5 ? a.source : b.source,
            trackingConfidence: a.trackingConfidence + (b.trackingConfidence - a.trackingConfidence) * u,
            headTranslationMeters: simd_mix(a.headTranslationMeters, b.headTranslationMeters, SIMD3<Float>(repeating: u)),
            headRotation: blendedRot,
            leftEyePitchYaw: simd_mix(a.leftEyePitchYaw, b.leftEyePitchYaw, SIMD2<Float>(repeating: u)),
            rightEyePitchYaw: simd_mix(a.rightEyePitchYaw, b.rightEyePitchYaw, SIMD2<Float>(repeating: u)),
            lookAtPoint: simd_mix(a.lookAtPoint, b.lookAtPoint, SIMD3<Float>(repeating: u)),
            blendShapes: blendedShapes,
            torsoRotation: simd_mix(a.torsoRotation, b.torsoRotation, SIMD3<Float>(repeating: u)),
            torsoLeanXZ: simd_mix(a.torsoLeanXZ, b.torsoLeanXZ, SIMD2<Float>(repeating: u)),
            breathPhase: a.breathPhase + (b.breathPhase - a.breathPhase) * u,
            isExpressionFiltered: u < 0.5 ? a.isExpressionFiltered : b.isExpressionFiltered
        )
    }

    // MARK: - 84-Byte Compact Wire Quantization (Future Conferencing Ready)

    // Wire format layout (exact 84 bytes, little-endian):
    // [0..<8]   timestamp (Double IEEE-754 bitPattern)                      =  8 B
    // [8]       flags: bits[7..5]=0b101 magic, bits[4..3]=quatMaxIdx,
    //                  bit[2]=isTracked, bits[1..0]=sourceCode              =  1 B
    // [9]       trackingConfidence (UInt8, [0,1] -> [0,255])                =  1 B
    // [10]      breathPhase        (UInt8, [0,1] -> [0,255])                =  1 B
    // [11..<17] headTranslationMeters (3 × Int16, 0.1 mm LSB, ±3.2767 m)    =  6 B
    // [17..<23] headRotation smallest-three (3 × Int16, ±1/sqrt(2))         =  6 B
    // [23..<25] leftEyePitchYaw  (2 × Int8, ±1.0 rad)                       =  2 B
    // [25..<27] rightEyePitchYaw (2 × Int8, ±1.0 rad)                       =  2 B
    // [27..<30] torsoRotation    (3 × Int8, ±1.0 rad)                       =  3 B
    // [30..<32] torsoLeanXZ      (2 × Int8, ±0.25 m)                        =  2 B
    // [32..<84] blendShapes[0..<52] (52 × UInt8, [0,1] -> [0,255])          = 52 B
    // Total = 8 + 1 + 1 + 1 + 6 + 6 + 2 + 2 + 3 + 2 + 52                    = 84 B
    // Note: `lookAtPoint` is omitted on the wire to hit the 84-byte budget and is
    // deterministically reconstructed on decode at a nominal 0.5 m gaze depth from
    // the quantized `leftEyePitchYaw` and `rightEyePitchYaw` angles.

    private static let wireMagicMask: UInt8 = 0b1110_0000
    private static let wireMagicValue: UInt8 = 0b1010_0000
    private static let invSqrt2: Float = 0.7071067811865476
    private static let translationScaleToInt16: Float = 10_000.0 // 0.1 mm per LSB
    private static let angleMaxRadiansInt8: Float = 1.0
    private static let torsoLeanMaxMetersInt8: Float = 0.25

    func encodeQuantized84() -> Data {
        var bytes = [UInt8]()
        bytes.reserveCapacity(Self.quantizedByteCount)

        // [0..<8] timestamp
        let tsBits = (timestamp.isFinite ? timestamp : 0.0).bitPattern
        appendLittleEndian(tsBits, to: &bytes)

        // Smallest-three unit quaternion encoding
        let q = Self.safeNormalizedQuaternion(headRotation)
        var comps: [Float] = [q.vector.x, q.vector.y, q.vector.z, q.vector.w]
        var maxIdx = 0
        var maxAbs = abs(comps[0])
        for i in 1..<4 {
            let a = abs(comps[i])
            if a > maxAbs {
                maxAbs = a
                maxIdx = i
            }
        }
        if comps[maxIdx] < 0.0 {
            for i in 0..<4 { comps[i] = -comps[i] }
        }

        // [8] flags
        let sourceCode: UInt8
        switch source {
        case .idle: sourceCode = 0
        case .arkitTrueDepth: sourceCode = 1
        case .visionLandmarks: sourceCode = 2
        case .demoProcedural: sourceCode = 3
        }
        let trackedBit: UInt8 = isTracked ? 0b0000_0100 : 0
        let quatIdxBits: UInt8 = UInt8(maxIdx & 0x03) << 3
        let flags: UInt8 = Self.wireMagicValue | quatIdxBits | trackedBit | sourceCode
        bytes.append(flags)

        // [9] trackingConfidence, [10] breathPhase
        bytes.append(Self.quantizeUnitToUInt8(trackingConfidence))
        bytes.append(Self.quantizeUnitToUInt8(breathPhase))

        // [11..<17] headTranslationMeters (3 × Int16 in 0.1 mm units)
        appendLittleEndian(Self.quantizeSignedToInt16(headTranslationMeters.x * Self.translationScaleToInt16), to: &bytes)
        appendLittleEndian(Self.quantizeSignedToInt16(headTranslationMeters.y * Self.translationScaleToInt16), to: &bytes)
        appendLittleEndian(Self.quantizeSignedToInt16(headTranslationMeters.z * Self.translationScaleToInt16), to: &bytes)

        // [17..<23] headRotation smallest-three (3 × Int16 mapped from [-1/sqrt(2), +1/sqrt(2)])
        for i in 0..<4 where i != maxIdx {
            let normalized = min(max(comps[i] / Self.invSqrt2, -1.0), 1.0)
            let q16 = Self.quantizeSignedToInt16(normalized * 32_767.0)
            appendLittleEndian(q16, to: &bytes)
        }

        // [23..<27] eye pitch/yaw (4 × Int8 over ±1.0 rad)
        bytes.append(Self.quantizeSymmetricToInt8Byte(leftEyePitchYaw.x, maxAbs: Self.angleMaxRadiansInt8))
        bytes.append(Self.quantizeSymmetricToInt8Byte(leftEyePitchYaw.y, maxAbs: Self.angleMaxRadiansInt8))
        bytes.append(Self.quantizeSymmetricToInt8Byte(rightEyePitchYaw.x, maxAbs: Self.angleMaxRadiansInt8))
        bytes.append(Self.quantizeSymmetricToInt8Byte(rightEyePitchYaw.y, maxAbs: Self.angleMaxRadiansInt8))

        // [27..<30] torsoRotation (3 × Int8 over ±1.0 rad)
        bytes.append(Self.quantizeSymmetricToInt8Byte(torsoRotation.x, maxAbs: Self.angleMaxRadiansInt8))
        bytes.append(Self.quantizeSymmetricToInt8Byte(torsoRotation.y, maxAbs: Self.angleMaxRadiansInt8))
        bytes.append(Self.quantizeSymmetricToInt8Byte(torsoRotation.z, maxAbs: Self.angleMaxRadiansInt8))

        // [30..<32] torsoLeanXZ (2 × Int8 over ±0.25 m)
        bytes.append(Self.quantizeSymmetricToInt8Byte(torsoLeanXZ.x, maxAbs: Self.torsoLeanMaxMetersInt8))
        bytes.append(Self.quantizeSymmetricToInt8Byte(torsoLeanXZ.y, maxAbs: Self.torsoLeanMaxMetersInt8))

        // [32..<84] blendShapes (52 × UInt8)
        let shapes = Self.normalizedBlendShapes(blendShapes)
        for i in 0..<Self.blendShapeCount {
            bytes.append(Self.quantizeUnitToUInt8(shapes[i]))
        }

        return Data(bytes)
    }

    static func decodeQuantized84(_ data: Data) -> AvatarTrackingFrame? {
        guard data.count == quantizedByteCount else { return nil }
        return data.withUnsafeBytes { rawBuf -> AvatarTrackingFrame? in
            guard let base = rawBuf.baseAddress else { return nil }
            let ptr = base.assumingMemoryBound(to: UInt8.self)

            let flags = ptr[8]
            guard (flags & wireMagicMask) == wireMagicValue else { return nil }

            let tsBits = readUInt64LE(ptr, offset: 0)
            let timestamp = Double(bitPattern: tsBits)
            guard timestamp.isFinite else { return nil }

            let source: AvatarTrackingSource
            switch flags & 0b0000_0011 {
            case 1: source = .arkitTrueDepth
            case 2: source = .visionLandmarks
            case 3: source = .demoProcedural
            default: source = .idle
            }
            let isTracked = (flags & 0b0000_0100) != 0
            let maxIdx = Int((flags >> 3) & 0x03)

            let trackingConfidence = Float(ptr[9]) / 255.0
            let breathPhase = Float(ptr[10]) / 255.0

            let tx = Float(readInt16LE(ptr, offset: 11)) / translationScaleToInt16
            let ty = Float(readInt16LE(ptr, offset: 13)) / translationScaleToInt16
            let tz = Float(readInt16LE(ptr, offset: 15)) / translationScaleToInt16
            let headTranslation = SIMD3<Float>(tx, ty, tz)

            // Reconstruct unit quaternion from smallest-three
            let qA = (Float(readInt16LE(ptr, offset: 17)) / 32_767.0) * invSqrt2
            let qB = (Float(readInt16LE(ptr, offset: 19)) / 32_767.0) * invSqrt2
            let qC = (Float(readInt16LE(ptr, offset: 21)) / 32_767.0) * invSqrt2
            let sumSq = qA * qA + qB * qB + qC * qC
            let largest = sqrt(max(0.0, 1.0 - sumSq))
            var comps: [Float] = [0, 0, 0, 0]
            let smalls = [qA, qB, qC]
            var smallCursor = 0
            for i in 0..<4 {
                if i == maxIdx {
                    comps[i] = largest
                } else {
                    comps[i] = smalls[smallCursor]
                    smallCursor += 1
                }
            }
            let headRot = safeNormalizedQuaternion(
                simd_quatf(ix: comps[0], iy: comps[1], iz: comps[2], r: comps[3])
            )

            let leftEye = SIMD2<Float>(
                dequantizeSymmetricInt8Byte(ptr[23], maxAbs: angleMaxRadiansInt8),
                dequantizeSymmetricInt8Byte(ptr[24], maxAbs: angleMaxRadiansInt8)
            )
            let rightEye = SIMD2<Float>(
                dequantizeSymmetricInt8Byte(ptr[25], maxAbs: angleMaxRadiansInt8),
                dequantizeSymmetricInt8Byte(ptr[26], maxAbs: angleMaxRadiansInt8)
            )
            let avgPitch = 0.5 * (leftEye.x + rightEye.x)
            let avgYaw = 0.5 * (leftEye.y + rightEye.y)
            let lookAt = SIMD3<Float>(
                sin(avgYaw) * cos(avgPitch),
                sin(avgPitch),
                cos(avgYaw) * cos(avgPitch)
            ) * 0.5

            let torsoRot = SIMD3<Float>(
                dequantizeSymmetricInt8Byte(ptr[27], maxAbs: angleMaxRadiansInt8),
                dequantizeSymmetricInt8Byte(ptr[28], maxAbs: angleMaxRadiansInt8),
                dequantizeSymmetricInt8Byte(ptr[29], maxAbs: angleMaxRadiansInt8)
            )
            let torsoLean = SIMD2<Float>(
                dequantizeSymmetricInt8Byte(ptr[30], maxAbs: torsoLeanMaxMetersInt8),
                dequantizeSymmetricInt8Byte(ptr[31], maxAbs: torsoLeanMaxMetersInt8)
            )

            var blendShapes = [Float](repeating: 0.0, count: blendShapeCount)
            for i in 0..<blendShapeCount {
                blendShapes[i] = Float(ptr[32 + i]) / 255.0
            }

            return AvatarTrackingFrame(
                timestamp: timestamp,
                isTracked: isTracked,
                source: source,
                trackingConfidence: trackingConfidence,
                headTranslationMeters: headTranslation,
                headRotation: headRot,
                leftEyePitchYaw: leftEye,
                rightEyePitchYaw: rightEye,
                lookAtPoint: lookAt,
                blendShapes: blendShapes,
                torsoRotation: torsoRot,
                torsoLeanXZ: torsoLean,
                breathPhase: breathPhase
            )
        }
    }

    // MARK: - Internal Helpers

    private static func clampUnit(_ value: Float) -> Float {
        guard value.isFinite else { return 0.0 }
        return min(max(value, 0.0), 1.0)
    }

    private static func finiteOrZero(_ v: SIMD2<Float>) -> SIMD2<Float> {
        SIMD2<Float>(v.x.isFinite ? v.x : 0.0, v.y.isFinite ? v.y : 0.0)
    }

    private static func finiteOrZero(_ v: SIMD3<Float>) -> SIMD3<Float> {
        SIMD3<Float>(
            v.x.isFinite ? v.x : 0.0,
            v.y.isFinite ? v.y : 0.0,
            v.z.isFinite ? v.z : 0.0
        )
    }

    private static func finiteOrFallback(_ v: SIMD3<Float>, fallback: SIMD3<Float>) -> SIMD3<Float> {
        (v.x.isFinite && v.y.isFinite && v.z.isFinite) ? v : fallback
    }

    private static func safeNormalizedQuaternion(_ q: simd_quatf) -> simd_quatf {
        let v = q.vector
        guard v.x.isFinite, v.y.isFinite, v.z.isFinite, v.w.isFinite else {
            return simd_quatf(ix: 0.0, iy: 0.0, iz: 0.0, r: 1.0)
        }
        let lenSq = simd_length_squared(v)
        guard lenSq > 1e-8 else {
            return simd_quatf(ix: 0.0, iy: 0.0, iz: 0.0, r: 1.0)
        }
        return simd_normalize(q)
    }

    private static func normalizedBlendShapes(_ input: [Float]) -> [Float] {
        var result = [Float](repeating: 0.0, count: blendShapeCount)
        let n = min(input.count, blendShapeCount)
        for i in 0..<n {
            result[i] = clampUnit(input[i])
        }
        return result
    }

    private static func quantizeUnitToUInt8(_ value: Float) -> UInt8 {
        let clamped = clampUnit(value)
        return UInt8(min(max((clamped * 255.0).rounded(), 0.0), 255.0))
    }

    private static func quantizeSignedToInt16(_ scaled: Float) -> Int16 {
        guard scaled.isFinite else { return 0 }
        let clamped = min(max(scaled.rounded(), -32_767.0), 32_767.0)
        return Int16(clamped)
    }

    private static func quantizeSymmetricToInt8Byte(_ value: Float, maxAbs: Float) -> UInt8 {
        guard value.isFinite, maxAbs > 0 else { return 0 }
        let normalized = min(max(value / maxAbs, -1.0), 1.0)
        let s = Int8(min(max((normalized * 127.0).rounded(), -127.0), 127.0))
        return UInt8(bitPattern: s)
    }

    private static func dequantizeSymmetricInt8Byte(_ byte: UInt8, maxAbs: Float) -> Float {
        let s = Int8(bitPattern: byte)
        return (Float(s) / 127.0) * maxAbs
    }

    private func appendLittleEndian(_ value: UInt64, to bytes: inout [UInt8]) {
        var v = value.littleEndian
        withUnsafeBytes(of: &v) { raw in
            bytes.append(contentsOf: raw)
        }
    }

    private func appendLittleEndian(_ value: Int16, to bytes: inout [UInt8]) {
        var v = value.littleEndian
        withUnsafeBytes(of: &v) { raw in
            bytes.append(contentsOf: raw)
        }
    }

    private static func readUInt64LE(_ ptr: UnsafePointer<UInt8>, offset: Int) -> UInt64 {
        var result: UInt64 = 0
        for i in 0..<8 {
            result |= UInt64(ptr[offset + i]) << (UInt64(i) * 8)
        }
        return result
    }

    private static func readInt16LE(_ ptr: UnsafePointer<UInt8>, offset: Int) -> Int16 {
        let lo = UInt16(ptr[offset])
        let hi = UInt16(ptr[offset + 1]) << 8
        return Int16(bitPattern: lo | hi)
    }
}
