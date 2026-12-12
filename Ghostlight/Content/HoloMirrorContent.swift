import CoreGraphics
import Foundation
import Metal
import simd

// MARK: - Star Wars Live Hologram Mirror Content

/// Live Star Wars Emperor holographic mirror stage (`id = "holo-mirror"`).
///
/// Hosts either the built-in anatomically sculpted, ARKit-52 morphable & DQS-rigged holographic bust
/// or any user-imported `.glb`/`.gltf` rigged avatar (Avaturn, MetaPerson, Ready Player Me, Mixamo),
/// staged strictly above the `119°` crease horizon (`chin > 22 mm`, lower chest dissolving cleanly across
/// `y ∈ [4, 14] mm` into a luminous floor holo-projector emitter ring).
@MainActor
final class HoloMirrorContent: StageContent {
    // Crease-horizon safe bust staging constants (right-handed stage meters)
    nonisolated static let bustBaseYMeters: Float = 0.004
    nonisolated static let bustFadeTopYMeters: Float = 0.014
    nonisolated static let bustCrownYMeters: Float = 0.064
    nonisolated static let defaultBustPivotZMeters: Float = 0.026
    nonisolated static let defaultAvatarSortGroupID: Int = 100

    // StageContent protocol properties
    let id: String = "holo-mirror"
    let title: String = "Holo Mirror"
    let rootNode: StageNode = StageNode(name: "HoloMirrorRoot", castsShadow: false, receivesReflection: false)

    var stageScale: Float = 1.0
    var turntableAngle: Float = 0.0
    /// When `true` (default), reflects head yaw/roll, eye yaw, and L/R blendshapes & eyes like a live Animoji mirror.
    var isMirrored: Bool = true
    /// When `true` (default), locks the bust horizontally onto the floor projector ring so lateral head translation
    /// never slides the bust sideways off-center (gentle vertical breathing & depth sway remain intact).
    var lockLateralHeadSway: Bool = true

    private(set) var glowCenterStageXZ: SIMD2<Float> = SIMD2<Float>(0.0, HoloMirrorContent.defaultBustPivotZMeters)
    var glowRadiusMeters: Float { 0.034 * clampedScale }
    let accentColor: SIMD3<Float> = SIMD3<Float>(0.20, 0.72, 1.0)

    // Public observable/inspectable avatar metadata
    private(set) var activeAvatarName: String = "Holo Bust"
    private(set) var morphTargetCount: Int = 0
    private(set) var jointCount: Int = 0
    private(set) var hasCustomAvatar: Bool = false
    private(set) var lastTrackingSource: AvatarTrackingSource = .idle

    // Scene graph hierarchy
    private let stageAnchorNode = StageNode(name: "MirrorStageAnchor", castsShadow: false, receivesReflection: false)
    private let bustPlacementNode = StageNode(name: "MirrorBustPlacement", castsShadow: false, receivesReflection: false)
    private let emitterRingsNode = StageNode(name: "HoloEmitterRings", castsShadow: false, receivesReflection: false, passTag: .translucent)
    private let projectorConeNode = StageNode(name: "HoloProjectorCone", castsShadow: false, receivesReflection: false, passTag: .translucent)
    private let motesNode = StageNode(name: "MirrorHoloMotes", isVisible: true, castsShadow: false, receivesReflection: false, passTag: .mote)

    // Active avatar assets (built-in procedural bust + optional user `.glb` hot-swap)
    private var builtInAsset: LoadedAvatarAsset?
    private var activeAsset: LoadedAvatarAsset?
    private var activeAvatarNormalization: simd_float4x4 = matrix_identity_float4x4
    private var activeBustBaseFadeRange: SIMD2<Float> = SIMD2<Float>(bustBaseYMeters, bustFadeTopYMeters)
    private var cachedDevice: MTLDevice?
    private var bustPivotZ: Float = defaultBustPivotZMeters
    private var builtFloorDepth: Float = -1

    // Live animation state & 120 Hz reusable scratch buffers (minimizes per-frame heap churn)
    private var lastAppliedFrame: AvatarTrackingFrame = .neutral
    private var lastAppliedEyePos: SIMD3<Float> = SIMD3<Float>(0.0, 0.23, 0.42)
    private var hasReceivedExternalTrackingFrame: Bool = false
    private var trackedOffsetMeters: SIMD3<Float> = .zero
    private var scratchWeights = [Float](repeating: 0.0, count: AvatarTrackingFrame.blendShapeCount)
    private var scratchRotations: [Int: simd_quatf] = [:]
    private var scratchPalettes: [[simd_float4x4]] = []

    /// Static L↔R ARKit-52 index mirror map used when `isMirrored == true`.
    private static let mirroredBlendShapeMap: [Int] = {
        var map = Array(0..<AvatarTrackingFrame.blendShapeCount)
        let pairs: [(ARKitBlendShapeIndex, ARKitBlendShapeIndex)] = [
            (.browDownLeft, .browDownRight),
            (.browOuterUpLeft, .browOuterUpRight),
            (.cheekSquintLeft, .cheekSquintRight),
            (.eyeBlinkLeft, .eyeBlinkRight),
            (.eyeLookDownLeft, .eyeLookDownRight),
            (.eyeLookInLeft, .eyeLookInRight),
            (.eyeLookOutLeft, .eyeLookOutRight),
            (.eyeLookUpLeft, .eyeLookUpRight),
            (.eyeSquintLeft, .eyeSquintRight),
            (.eyeWideLeft, .eyeWideRight),
            (.jawLeft, .jawRight),
            (.mouthDimpleLeft, .mouthDimpleRight),
            (.mouthFrownLeft, .mouthFrownRight),
            (.mouthLeft, .mouthRight),
            (.mouthLowerDownLeft, .mouthLowerDownRight),
            (.mouthPressLeft, .mouthPressRight),
            (.mouthSmileLeft, .mouthSmileRight),
            (.mouthStretchLeft, .mouthStretchRight),
            (.mouthUpperUpLeft, .mouthUpperUpRight),
            (.noseSneerLeft, .noseSneerRight)
        ]
        for (l, r) in pairs {
            map[l.rawValue] = r.rawValue
            map[r.rawValue] = l.rawValue
        }
        return map
    }()

    private var clampedScale: Float {
        min(max(stageScale.isFinite ? stageScale : 1.0, 0.55), 1.45)
    }

    /// Automatic vertical lift applied when zoomed below 1.0× so the bust's chin always stays strictly
    /// above the 119° crease horizon (`y > 0.548 * z`) even at minimum scale (0.55×) + full nod-down.
    private var bustVerticalLiftMeters: Float {
        max(0.0, 0.0278 * (1.0 - clampedScale))
    }

    /// Current stage-space world bounds of the active bust (excluding floor projector rings/motes).
    var bustWorldBounds: (min: SIMD3<Float>, max: SIMD3<Float>)? {
        bustPlacementNode.worldBounds(parentTransform: rootNode.localTransform * stageAnchorNode.localTransform)
    }

    init() {
        stageAnchorNode.children = [
            emitterRingsNode,
            projectorConeNode,
            bustPlacementNode
        ]
        stageAnchorNode.localTransform = Self.translationMatrix(SIMD3<Float>(0, 0, bustPivotZ))
        rootNode.children = [stageAnchorNode, motesNode]
    }

    // MARK: - StageContent Lifecycle

    func rebuildGeometryIfNeeded(device: MTLDevice, geometry: FoldedStageGeometry) {
        cachedDevice = device

        if builtInAsset == nil {
            let built = ProceduralHoloBustBuilder.build(device: device)
            builtInAsset = built
            if activeAsset == nil {
                installAvatarAsset(built, isCustom: false)
            }
        }

        if emitterRingsNode.mesh == nil {
            emitterRingsNode.mesh = Self.buildEmitterRingsMesh(device: device)
        }
        if projectorConeNode.mesh == nil {
            projectorConeNode.mesh = Self.buildProjectorConeMesh(device: device)
        }
        if motesNode.mesh == nil {
            motesNode.mesh = ProceduralPrimitives.makeMotes(device: device, count: 56, seed: 777)
        }

        if abs(builtFloorDepth - geometry.floorDepthMeters) >= 1e-5 {
            builtFloorDepth = geometry.floorDepthMeters
        }
        updateStageTransforms(floorDepth: geometry.floorDepthMeters)
    }

    func update(
        time: Float,
        dt: Float,
        geometry: FoldedStageGeometry,
        calibration: CalibrationSettings,
        look: StageLook
    ) {
        _ = dt
        lockLateralHeadSway = calibration.lockMirrorBustCenter
        if lockLateralHeadSway && trackedOffsetMeters.x != 0.0 {
            trackedOffsetMeters.x = 0.0
            updateBustPlacementTransform()
        }
        updateStageTransforms(floorDepth: geometry.floorDepthMeters)

        // Show luminous emitter beam & motes in Hologram mode; keep subtle emitter base visible in Solid mode
        projectorConeNode.isVisible = (look == .hologram)
        motesNode.isVisible = (look == .hologram)

        // Subtle rotation of the floor emitter ring and projector beam
        emitterRingsNode.localTransform = Self.rotationYMatrix(time * 0.14)
        projectorConeNode.localTransform = Self.rotationYMatrix(-time * 0.08)

        // Keep gentle organic idle breathing/blinking alive if no live tracking frame has arrived yet
        if !hasReceivedExternalTrackingFrame {
            var idle = AvatarTrackingFrame.neutral
            idle.source = .idle
            // Normalized [0, 1] 0.25 Hz breath phase matching AvatarExpressionFilter & AvatarDemoDriver
            let rawPhase = (time * 0.25).truncatingRemainder(dividingBy: 1.0)
            idle.breathPhase = rawPhase < 0.0 ? (rawPhase + 1.0) : rawPhase
            idle.torsoRotation = SIMD3<Float>(sin(idle.breathPhase * Float.pi * 2.0) * 0.012, 0.0, 0.0)
            idle.headRotation = simd_quatf(angle: sin(time * 0.55) * 0.06, axis: SIMD3<Float>(0, 1, 0))
                * simd_quatf(angle: sin(time * 0.82) * 0.03, axis: SIMD3<Float>(1, 0, 0))
            // Natural periodic blink every ~4.2 s
            let blinkPhase = time.truncatingRemainder(dividingBy: 4.2)
            let blinkVal: Float = (blinkPhase > 3.95) ? sin(((blinkPhase - 3.95) / 0.25) * Float.pi) : 0.0
            idle[.eyeBlinkLeft] = blinkVal
            idle[.eyeBlinkRight] = blinkVal
            applyTrackingFrameInternal(idle, eyeStagePos: lastAppliedEyePos, time: time)
        }
    }

    func handleFloorDrag(_ context: StageInteractionContext) -> Bool {
        _ = context
        return false
    }

    // MARK: - Live Avatar Tracking & Mutual Eye Contact

    /// Applies a live `AvatarTrackingFrame` (52 ARKit blendshapes + head/eye/torso pose) to the active avatar,
    /// blending subtle mutual eye contact toward `eyeStagePos` when the user looks forward.
    func applyTrackingFrame(_ frame: AvatarTrackingFrame, eyeStagePos: SIMD3<Float>, time: Float) {
        hasReceivedExternalTrackingFrame = true
        lastAppliedFrame = frame
        lastAppliedEyePos = eyeStagePos
        lastTrackingSource = frame.source
        applyTrackingFrameInternal(frame, eyeStagePos: eyeStagePos, time: time)
    }

    private func applyTrackingFrameInternal(_ frame: AvatarTrackingFrame, eyeStagePos: SIMD3<Float>, time: Float) {
        guard let asset = activeAsset else { return }

        let mirrored = isMirrored
        let mirrorSign: Float = mirrored ? -1.0 : 1.0

        // 1. Sanitize, clamp & mirror 52 ARKit blendshape weights in-place (reusing scratchWeights)
        for i in 0..<AvatarTrackingFrame.blendShapeCount {
            scratchWeights[i] = 0.0
        }
        let copyCount = min(frame.blendShapes.count, AvatarTrackingFrame.blendShapeCount)
        let mirrorMap = Self.mirroredBlendShapeMap
        for i in 0..<copyCount {
            let w = frame.blendShapes[i]
            let clamped = w.isFinite ? min(max(w, 0.0), 1.0) : 0.0
            let dst = mirrored ? mirrorMap[i] : i
            scratchWeights[dst] = clamped
        }

        // 1b. Lip-seal gating (applies to BOTH built-in bust AND imported .glb avatars):
        // When `frame.isExpressionFiltered` is true, `AvatarExpressionFilter` already applied the resting
        // closed-mouth deadzone and bilabial lip-seal attenuation once — skip subtracting a second time so
        // normal speech is never double-attenuated. When false (raw/unfiltered frames), apply lip-seal gating
        // once with `mouthPressAvg` guarded to `rawJawOpen < 0.25` (matching `AvatarExpressionFilter`).
        // Always keep `mouthClose` intact for imported .glb counter-closing morphs, and idempotently suppress
        // stray lip-parting morphs whenever `effectiveJawOpen <= 1e-4 && lipSeal > 0.05`.
        let jawOpenIndex = ARKitBlendShapeIndex.jawOpen.rawValue
        let rawJawOpen = scratchWeights[jawOpenIndex]
        let mouthCloseWeight = scratchWeights[ARKitBlendShapeIndex.mouthClose.rawValue]
        let mouthPressAvg = 0.5 * (
            scratchWeights[ARKitBlendShapeIndex.mouthPressLeft.rawValue]
            + scratchWeights[ARKitBlendShapeIndex.mouthPressRight.rawValue]
        )
        let activePressSeal: Float = (rawJawOpen < 0.25) ? mouthPressAvg : 0.0
        let rawLipSeal = max(mouthCloseWeight, activePressSeal)
        let effectiveJawOpen: Float
        if frame.isExpressionFiltered {
            effectiveJawOpen = rawJawOpen
        } else if rawLipSeal > 0.05 {
            effectiveJawOpen = max(0.0, rawJawOpen - rawLipSeal * 0.85)
            scratchWeights[jawOpenIndex] = effectiveJawOpen
        } else {
            effectiveJawOpen = rawJawOpen
        }

        let lipSeal = max(mouthCloseWeight, mouthPressAvg)
        let smileAvg = 0.5 * (
            scratchWeights[ARKitBlendShapeIndex.mouthSmileLeft.rawValue]
            + scratchWeights[ARKitBlendShapeIndex.mouthSmileRight.rawValue]
        )
        if effectiveJawOpen <= 1e-4 && lipSeal > 0.05 && smileAvg < AvatarExpressionFilter.toothySmileThreshold {
            let sealRatio = min(max((lipSeal - 0.05) / 0.20, 0.0), 1.0)
            let keepFactor = 1.0 - sealRatio
            scratchWeights[ARKitBlendShapeIndex.mouthLowerDownLeft.rawValue] *= keepFactor
            scratchWeights[ARKitBlendShapeIndex.mouthLowerDownRight.rawValue] *= keepFactor
            scratchWeights[ARKitBlendShapeIndex.mouthUpperUpLeft.rawValue] *= keepFactor
            scratchWeights[ARKitBlendShapeIndex.mouthUpperUpRight.rawValue] *= keepFactor
        }

        // 2. Clamp subtle head translation sway & normalized [0, 1] breathing lift so bust stays centered & above crease horizon
        let rawT = frame.headTranslationMeters
        let safeT = SIMD3<Float>(
            lockLateralHeadSway ? 0.0 : (rawT.x.isFinite ? min(max(rawT.x * 0.055, -0.005), 0.005) : 0.0),
            rawT.y.isFinite ? min(max(rawT.y * 0.045, -0.0025), 0.0035) : 0.0,
            rawT.z.isFinite ? min(max(rawT.z * 0.045, -0.004), 0.004) : 0.0
        )
        let rawBreathPhase: Float = frame.breathPhase.isFinite
            ? frame.breathPhase
            : (time * 0.25).truncatingRemainder(dividingBy: 1.0)
        let breathLift = sin(rawBreathPhase * Float.pi * 2.0) * 0.00045
        trackedOffsetMeters = SIMD3<Float>(safeT.x, safeT.y + breathLift, safeT.z)
        updateBustPlacementTransform()

        // 3. Decompose & clamp head orientation (yaw ±42°, pitch ±30°, roll ±25°); negate yaw/roll when mirrored
        let headEuler = Self.clampedEulerYXZ(from: frame.headRotation)
        let headYaw = headEuler.y * mirrorSign
        let headPitch = headEuler.x
        let headRoll = headEuler.z * mirrorSign

        // Upstream `AvatarExpressionFilter` already embeds torso yaw split & breathing pitch in `frame.torsoRotation`;
        // avoid double-counting torso yaw or breathing pitch when supplied.
        let rawTorsoYaw = frame.torsoRotation.y.isFinite ? min(max(frame.torsoRotation.y * mirrorSign, -0.25), 0.25) : 0.0
        let torsoYaw = abs(rawTorsoYaw) > 1e-5 ? rawTorsoYaw : (headYaw * 0.15)
        let torsoPitch = frame.torsoRotation.x.isFinite ? min(max(frame.torsoRotation.x, -0.18), 0.18) : 0.0
        let torsoRoll = frame.torsoRotation.z.isFinite ? min(max(frame.torsoRotation.z * mirrorSign, -0.18), 0.18) : 0.0

        // 4. Compute dynamic mutual eye-contact target in up-positive pitch space (+pitch = up, matching ARKit/Vision/Demo!)
        let bustEyeWorldPos = SIMD3<Float>(0.0, 0.0465 * clampedScale + bustVerticalLiftMeters, bustPivotZ) + trackedOffsetMeters
        let toViewer = eyeStagePos - bustEyeWorldPos
        let toViewerLen = simd_length(toViewer)
        var contactPitchUp: Float = 0.0
        var contactYaw: Float = 0.0
        if toViewerLen > 0.02 && toViewerLen.isFinite {
            let dir = toViewer / toViewerLen
            // Undo turntable & head rotation so eye gaze aims cleanly into viewer's real eyes
            let totalYaw = turntableAngle + headYaw
            let invHeadQ = simd_quatf(angle: -headPitch, axis: SIMD3<Float>(1, 0, 0))
                * simd_quatf(angle: -totalYaw, axis: SIMD3<Float>(0, 1, 0))
            let localDir = invHeadQ.act(dir)
            contactYaw = atan2(localDir.x, max(localDir.z, 0.05))
            // Up-positive convention: +Y -> positive pitch
            contactPitchUp = atan2(localDir.y, max(sqrt(localDir.x * localDir.x + localDir.z * localDir.z), 0.05))
        }

        // Blend tracked eye gaze (up-positive pitch) with subtle mutual eye contact when looking roughly forward
        func blendedEyeGaze(_ tracked: SIMD2<Float>) -> SIMD2<Float> {
            let tPitchUp = tracked.x.isFinite ? tracked.x : 0.0
            let tYaw = tracked.y.isFinite ? tracked.y : 0.0
            let forwardness = max(0.0, 1.0 - (hypot(tPitchUp, tYaw) / 0.32))
            let mutualWeight: Float = 0.42 * forwardness
            let pitchUp = min(max(tPitchUp * (1.0 - mutualWeight) + contactPitchUp * mutualWeight, -0.34), 0.34)
            let yaw = min(max(tYaw * (1.0 - mutualWeight) + contactYaw * mutualWeight, -0.44), 0.44)
            return SIMD2<Float>(pitchUp, yaw)
        }

        // In mirror mode, swap left/right eye streams and negate eye yaw so looking screen-left aims the avatar's eyes screen-left
        let trackedLeftEye = mirrored
            ? SIMD2<Float>(frame.rightEyePitchYaw.x, -frame.rightEyePitchYaw.y)
            : frame.leftEyePitchYaw
        let trackedRightEye = mirrored
            ? SIMD2<Float>(frame.leftEyePitchYaw.x, -frame.leftEyePitchYaw.y)
            : frame.rightEyePitchYaw

        let leftEyeGaze = blendedEyeGaze(trackedLeftEye)
        let rightEyeGaze = blendedEyeGaze(trackedRightEye)

        // 5. Evaluate FK skinning matrices for every skeleton in the avatar
        let jawOpenRad = effectiveJawOpen * 0.36
        let jawYawRad = (scratchWeights[ARKitBlendShapeIndex.jawLeft.rawValue] - scratchWeights[ARKitBlendShapeIndex.jawRight.rawValue]) * 0.11

        scratchPalettes.removeAll(keepingCapacity: true)
        if scratchPalettes.capacity < asset.skeletons.count {
            scratchPalettes.reserveCapacity(asset.skeletons.count)
        }

        for skeleton in asset.skeletons {
            scratchRotations.removeAll(keepingCapacity: true)

            let chestTarget = skeleton.chestIndex ?? skeleton.spineIndex
            if let chestIdx = chestTarget {
                scratchRotations[chestIdx] = Self.quatFromYXZ(yaw: torsoYaw, pitch: torsoPitch, roll: torsoRoll)
            }

            if let neckIdx = skeleton.neckIndex, let headIdx = skeleton.headIndex {
                scratchRotations[neckIdx] = Self.quatFromYXZ(
                    yaw: headYaw * 0.34,
                    pitch: headPitch * 0.34,
                    roll: headRoll * 0.30
                )
                scratchRotations[headIdx] = Self.quatFromYXZ(
                    yaw: headYaw * 0.48,
                    pitch: headPitch * 0.66,
                    roll: headRoll * 0.70
                )
            } else if let headIdx = skeleton.headIndex {
                scratchRotations[headIdx] = Self.quatFromYXZ(
                    yaw: headYaw * 0.82,
                    pitch: headPitch,
                    roll: headRoll
                )
            } else if let neckIdx = skeleton.neckIndex {
                scratchRotations[neckIdx] = Self.quatFromYXZ(
                    yaw: headYaw * 0.82,
                    pitch: headPitch,
                    roll: headRoll
                )
            }

            if let jawIdx = skeleton.jawIndex {
                scratchRotations[jawIdx] = Self.quatFromYXZ(yaw: jawYawRad, pitch: jawOpenRad, roll: 0.0)
            }
            // Right-handed Rx(+θ) rotates +Z downward toward -Y; negate up-positive `gaze.x` so +pitch looks UP (+Y)!
            if let leftEyeIdx = skeleton.leftEyeIndex {
                scratchRotations[leftEyeIdx] = Self.quatFromYXZ(yaw: leftEyeGaze.y, pitch: -leftEyeGaze.x, roll: 0.0)
            }
            if let rightEyeIdx = skeleton.rightEyeIndex {
                scratchRotations[rightEyeIdx] = Self.quatFromYXZ(yaw: rightEyeGaze.y, pitch: -rightEyeGaze.x, roll: 0.0)
            }

            scratchPalettes.append(skeleton.computeSkinMatrices(characterSpaceRotations: scratchRotations))
        }

        // 6. Modulate subtle transmission glitch if live tracking confidence dips
        let confidence = frame.trackingConfidence.isFinite ? min(max(frame.trackingConfidence, 0.0), 1.0) : 1.0
        let signalGlitchBoost: Float = frame.isTracked ? (1.0 - confidence) * 0.42 : 0.14
        let fadeRange = activeBustBaseFadeRange

        for part in asset.parts {
            if part.hasMorphTargets {
                part.node.blendshapeWeights = scratchWeights
            }
            if let skinIdx = part.skinIndex, skinIdx < scratchPalettes.count {
                part.node.jointMatrices = scratchPalettes[skinIdx]
            }
            if let mesh = part.node.mesh {
                for idx in mesh.submeshes.indices {
                    var profile = part.isEyeOrMouthInterior
                        ? HoloTransmissionProfile.emperorEyeOrMouth
                        : HoloTransmissionProfile.emperorSkin
                    profile.baseFadeYRange = fadeRange
                    profile.glitchIntensity = min(profile.glitchIntensity + signalGlitchBoost, 0.92)
                    mesh.submeshes[idx].material.holoTransmissionProfile = profile
                }
            }
        }
    }

    // MARK: - Custom .glb Avatar Hot-Swap

    /// Loads a user-selected `.glb` or `.gltf` avatar from disk and hot-swaps it onto the live Mirror stage.
    func loadCustomAvatar(from url: URL, packageRootURL: URL? = nil, device: MTLDevice) throws {
        cachedDevice = device
        let loaded = try GLBAvatarImporter.loadRiggedAvatar(
            from: url,
            packageRootURL: packageRootURL,
            device: device
        )
        installAvatarAsset(loaded, isCustom: true)
    }

    /// Hot-swaps an already-loaded `LoadedAvatarAsset` onto the live Mirror stage.
    func loadCustomAvatar(from asset: LoadedAvatarAsset) {
        installAvatarAsset(asset, isCustom: true)
    }

    /// Restores the built-in anatomically sculpted Star Wars Holo Bust.
    func resetToBuiltInBust(device: MTLDevice? = nil) {
        if let device {
            cachedDevice = device
        }
        if let builtInAsset {
            installAvatarAsset(builtInAsset, isCustom: false)
        } else if let dev = cachedDevice {
            let built = ProceduralHoloBustBuilder.build(device: dev)
            builtInAsset = built
            installAvatarAsset(built, isCustom: false)
        } else {
            activeAsset = nil
            hasCustomAvatar = false
            activeAvatarName = "Holo Bust"
            morphTargetCount = 0
            jointCount = 0
            bustPlacementNode.children = []
        }
    }

    private func installAvatarAsset(_ asset: LoadedAvatarAsset, isCustom: Bool) {
        activeAsset = asset
        hasCustomAvatar = isCustom
        activeAvatarName = asset.name
        morphTargetCount = asset.matchedMorphChannels
        jointCount = asset.primarySkeleton?.jointCount ?? asset.skeletons.map(\.jointCount).max() ?? 0

        // Configure every part for Star Wars Emperor `.avatarTransmission` pass + per-avatar depth prepass group
        for part in asset.parts {
            part.node.passTag = .avatarTransmission
            part.node.avatarSortGroupID = Self.defaultAvatarSortGroupID
            part.node.castsShadow = true
            part.node.receivesReflection = true

            if let mesh = part.node.mesh {
                let profile: HoloTransmissionProfile = part.isEyeOrMouthInterior ? .emperorEyeOrMouth : .emperorSkin
                for idx in mesh.submeshes.indices {
                    mesh.submeshes[idx].material.holoTransmissionProfile = profile
                }
            }
        }

        // Compute crease-horizon-safe bust framing transform (`y ∈ [4 mm, 64 mm]`, chin strictly > 22 mm!)
        activeAvatarNormalization = Self.computeBustFramingTransform(for: asset, isCustom: isCustom)

        bustPlacementNode.children = [asset.rootNode]
        updateBustPlacementTransform()

        // Immediately apply latest tracking pose so the new avatar starts posed & responsive
        applyTrackingFrameInternal(lastAppliedFrame, eyeStagePos: lastAppliedEyePos, time: 0.0)
    }

    /// Recognizes full-body humanoid rigs (including T-pose avatars whose outstretched arms make
    /// `width ≈ height` and fail simple height/width aspect heuristics) by inspecting skeleton
    /// head-to-body joint geometry alongside bounding-box proportions.
    static func isFullBodyRig(
        asset: LoadedAvatarAsset,
        skeleton: AvatarSkeleton,
        headPos: SIMD3<Float>
    ) -> Bool {
        let bMin = asset.localBoundsMin
        let bMax = asset.localBoundsMax
        let safeHeight = max(bMax.y - bMin.y, 1e-4)
        let safeWidth = max(bMax.x - bMin.x, 1e-4)

        // 1. Classic narrow A-pose / standing full-body bounding box
        if safeHeight / safeWidth >= 2.2 {
            return true
        }

        // 2. Pose-invariant skeleton check for T-pose / wide-stance full-body rigs:
        //    Head sits high in the mesh (>= 68% of mesh height lies below the head joint)
        //    AND the skeleton contains lower-body / spine structure extending well below the head.
        let headRelativeY = (headPos.y - bMin.y) / safeHeight
        guard headRelativeY >= 0.68 else {
            return false
        }

        var minJointY = headPos.y
        var hasLowerBodyJoint = false
        for idx in 0..<skeleton.jointCount {
            guard let pos = skeleton.bindPosition(of: idx) else { continue }
            minJointY = min(minJointY, pos.y)

            let dropBelowHead = headPos.y - pos.y
            guard dropBelowHead >= 0.22 * safeHeight else { continue }

            if idx == skeleton.hipsIndex || idx == skeleton.spineIndex {
                hasLowerBodyJoint = true
                continue
            }

            let lower = skeleton.jointNames[idx].lowercased()
            if lower.contains("hip") || lower.contains("pelvis")
                || lower.contains("leg") || lower.contains("thigh")
                || lower.contains("knee") || lower.contains("shin")
                || lower.contains("calf") || lower.contains("foot")
                || lower.contains("ankle") || lower.contains("toe")
            {
                hasLowerBodyJoint = true
            }
        }

        let jointSpanBelowHead = (headPos.y - minJointY) / safeHeight
        if jointSpanBelowHead >= 0.50 {
            return true
        }

        // Catch full-body rigs whose lowest bone is Hips/Pelvis at mid-body while leg geometry reaches bMin.y
        if hasLowerBodyJoint {
            if let hipsPos = skeleton.bindPosition(of: skeleton.hipsIndex) {
                let belowHipsFraction = (hipsPos.y - bMin.y) / safeHeight
                if belowHipsFraction >= 0.22 {
                    return true
                }
            }
            let crownFraction = (bMax.y - headPos.y) / safeHeight
            if crownFraction <= 0.22 && jointSpanBelowHead >= 0.30 {
                return true
            }
        }

        return false
    }

    /// Computes a uniform transform that places either the built-in bust or an imported `.glb` (bust OR full-body!)
    /// squarely over the floor emitter with chest base at `y = 4 mm` and head crown at `y = 64 mm`,
    /// guaranteeing the chin, mouth, and eyes sit strictly above the `119°` crease horizon (`y > 22 mm`).
    static func computeBustFramingTransform(for asset: LoadedAvatarAsset, isCustom: Bool) -> simd_float4x4 {
        if !isCustom {
            // Procedural bust is natively authored in exact stage meters: y ∈ [0.004, 0.064], centered at x = 0, z = 0
            return matrix_identity_float4x4
        }

        let bMin = asset.localBoundsMin
        let bMax = asset.localBoundsMax
        let size = bMax - bMin
        let safeHeight = max(size.y, 1e-4)
        let safeWidth = max(size.x, 1e-4)

        let targetBaseY = bustBaseYMeters
        let targetHeight = bustCrownYMeters - bustBaseYMeters // 60 mm
        let targetMaxWidth: Float = 0.056

        // Detect full-body rigged avatars (both A-pose and wide T-pose!) and frame their upper head-and-shoulders bust!
        if let skel = asset.primarySkeleton {
            let explicitHeadPos = skel.bindPosition(of: skel.headIndex)
            let anchorHeadPos = explicitHeadPos ?? skel.bindPosition(of: skel.neckIndex)
            if let headPos = anchorHeadPos,
               Self.isFullBodyRig(asset: asset, skeleton: skel, headPos: headPos)
            {
                let crownY = bMax.y
                let crownToAnchor = max(crownY - headPos.y, 0.0)
                let headFactor: Float = (explicitHeadPos != nil) ? 1.95 : 1.15
                let headHeightApprox = max(crownToAnchor * headFactor, safeHeight * 0.11)
                let bustBottomY = max(bMin.y, crownY - headHeightApprox * 2.45)
                let bustSpanY = max(crownY - bustBottomY, 1e-4)

                let scale = targetHeight / bustSpanY
                let centerX = headPos.x
                let centerZ = headPos.z

                let t = SIMD3<Float>(
                    -centerX * scale,
                    targetBaseY - bustBottomY * scale,
                    -centerZ * scale
                )
                return translationMatrix(t) * scaleMatrix(SIMD3<Float>(repeating: scale))
            }
        }

        // Half-body / bust / head `.glb` model: fit uniformly into `[4 mm, 64 mm]` height & `<= 56 mm` width
        let scaleY = targetHeight / safeHeight
        let scaleX = targetMaxWidth / safeWidth
        let scale = min(scaleY, scaleX)

        let centerX = 0.5 * (bMin.x + bMax.x)
        let centerZ = 0.5 * (bMin.z + bMax.z)
        // Pin crown close to `bustCrownYMeters` if width-constrained so the face stays well above the crease horizon!
        let scaledHeight = safeHeight * scale
        let placedBaseY = max(targetBaseY, bustCrownYMeters - scaledHeight)

        let t = SIMD3<Float>(
            -centerX * scale,
            placedBaseY - bMin.y * scale,
            -centerZ * scale
        )
        return translationMatrix(t) * scaleMatrix(SIMD3<Float>(repeating: scale))
    }

    // MARK: - Stage Anchor & Crease Clearance

    private func updateStageTransforms(floorDepth: Float) {
        let safeFloorDepth = max(floorDepth, 0.045)
        let margin: Float = 0.022 * clampedScale
        bustPivotZ = min(max(Self.defaultBustPivotZMeters, margin), max(margin, safeFloorDepth - 0.018))
        glowCenterStageXZ = SIMD2<Float>(0.0, bustPivotZ)

        stageAnchorNode.localTransform = Self.translationMatrix(SIMD3<Float>(0.0, 0.0, bustPivotZ))
            * Self.scaleMatrix(SIMD3<Float>(repeating: clampedScale))

        let liftY = bustVerticalLiftMeters
        activeBustBaseFadeRange = SIMD2<Float>(
            Self.bustBaseYMeters * clampedScale + liftY,
            Self.bustFadeTopYMeters * clampedScale + liftY
        )
        updateBustPlacementTransform()
    }

    private func updateBustPlacementTransform() {
        let invScale = 1.0 / max(clampedScale, 0.1)
        let worldOffset = SIMD3<Float>(
            trackedOffsetMeters.x,
            trackedOffsetMeters.y + bustVerticalLiftMeters,
            trackedOffsetMeters.z
        )
        let localOffset = worldOffset * invScale
        bustPlacementNode.localTransform = Self.translationMatrix(localOffset)
            * Self.rotationYMatrix(turntableAngle)
            * activeAvatarNormalization
    }

    // MARK: - Floor Holo-Projector Emitter Rings & Volumetric Beam Cone

    private static func buildEmitterRingsMesh(device: MTLDevice) -> StageMesh? {
        var vertices: [StageVertex] = []
        var indices: [UInt32] = []

        func appendRing(innerR: Float, outerR: Float, y: Float, segments: Int, color: SIMD4<Float>) {
            let base = UInt32(vertices.count)
            let normal = SIMD3<Float>(0, 1, 0)
            for i in 0...segments {
                let u = Float(i) / Float(segments)
                let theta = u * Float.pi * 2.0
                let c = cos(theta)
                let s = sin(theta)
                vertices.append(StageVertex(position: SIMD3<Float>(innerR * c, y, innerR * s), normal: normal, uv0: SIMD2<Float>(u, 0), color: color))
                vertices.append(StageVertex(position: SIMD3<Float>(outerR * c, y, outerR * s), normal: normal, uv0: SIMD2<Float>(u, 1), color: color))
            }
            for i in 0..<segments {
                let i0 = base + UInt32(i * 2)
                let i1 = i0 + 1
                let i2 = i0 + 2
                let i3 = i0 + 3
                // Viewed from +Y: +theta goes CW from +X to +Z, so CCW outward (+Y) is (i0, i2, i3) & (i0, i3, i1)
                indices.append(contentsOf: [i0, i2, i3, i0, i3, i1])
            }
        }

        let coreCyan = SIMD4<Float>(0.36, 0.90, 1.00, 0.72)
        let midCyan = SIMD4<Float>(0.20, 0.72, 1.00, 0.48)
        let outerCyan = SIMD4<Float>(0.16, 0.62, 0.98, 0.34)
        let discGlow = SIMD4<Float>(0.18, 0.68, 1.00, 0.16)

        appendRing(innerR: 0.0005, outerR: 0.0110, y: 0.00035, segments: 48, color: discGlow)
        appendRing(innerR: 0.0112, outerR: 0.0124, y: 0.00045, segments: 56, color: coreCyan)
        appendRing(innerR: 0.0175, outerR: 0.0185, y: 0.00045, segments: 64, color: midCyan)
        appendRing(innerR: 0.0235, outerR: 0.0247, y: 0.00045, segments: 64, color: coreCyan)
        appendRing(innerR: 0.0278, outerR: 0.0285, y: 0.00040, segments: 64, color: outerCyan)

        // 8 radial emitter calibration ticks between ring 2 & ring 3
        let tickCount = 8
        let tickColor = SIMD4<Float>(0.55, 0.94, 1.0, 0.64)
        for k in 0..<tickCount {
            let theta = (Float(k) / Float(tickCount)) * Float.pi * 2.0
            let dir = SIMD3<Float>(cos(theta), 0, sin(theta))
            let perp = SIMD3<Float>(-sin(theta), 0, cos(theta)) * 0.00045
            let pIn = dir * 0.0190 + SIMD3<Float>(0, 0.00048, 0)
            let pOut = dir * 0.0230 + SIMD3<Float>(0, 0.00048, 0)

            let base = UInt32(vertices.count)
            vertices.append(StageVertex(position: pIn - perp, normal: SIMD3<Float>(0, 1, 0), color: tickColor))
            vertices.append(StageVertex(position: pOut - perp, normal: SIMD3<Float>(0, 1, 0), color: tickColor))
            vertices.append(StageVertex(position: pOut + perp, normal: SIMD3<Float>(0, 1, 0), color: tickColor))
            vertices.append(StageVertex(position: pIn + perp, normal: SIMD3<Float>(0, 1, 0), color: tickColor))
            indices.append(contentsOf: [base, base + 2, base + 1, base, base + 3, base + 2])
        }

        var mat = StageMaterial()
        mat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        mat.usesVertexColor = true
        mat.unlit = true
        mat.doubleSided = true
        mat.emissive = SIMD3<Float>(0.10, 0.35, 0.55)

        return ProceduralPrimitives.makeMesh(
            device: device,
            vertices: vertices,
            indices: indices,
            primitiveType: .triangle,
            material: mat
        )
    }

    private static func buildProjectorConeMesh(device: MTLDevice) -> StageMesh? {
        let segments = 48
        let botY: Float = 0.0006
        let topY: Float = 0.0285
        let botR: Float = 0.0238
        let topR: Float = 0.0315

        var vertices: [StageVertex] = []
        var indices: [UInt32] = []
        vertices.reserveCapacity((segments + 1) * 2)

        for i in 0...segments {
            let u = Float(i) / Float(segments)
            let theta = u * Float.pi * 2.0
            let c = cos(theta)
            let s = sin(theta)
            let normal = simd_normalize(SIMD3<Float>(c, 0.25, s))
            // Subtle beam-ray vertical modulation
            let rayMod = 0.72 + 0.28 * pow(0.5 + 0.5 * sin(theta * 8.0), 2.0)

            let botColor = SIMD4<Float>(0.24, 0.80, 1.00, 0.14 * rayMod)
            let topColor = SIMD4<Float>(0.28, 0.84, 1.00, 0.0)

            vertices.append(StageVertex(position: SIMD3<Float>(botR * c, botY, botR * s), normal: normal, uv0: SIMD2<Float>(u, 1), color: botColor))
            vertices.append(StageVertex(position: SIMD3<Float>(topR * c, topY, topR * s), normal: normal, uv0: SIMD2<Float>(u, 0), color: topColor))
        }

        for i in 0..<segments {
            let i0 = UInt32(i * 2)
            let i1 = i0 + 1
            let i2 = i0 + 2
            let i3 = i0 + 3
            indices.append(contentsOf: [i0, i1, i3, i0, i3, i2])
        }

        var mat = StageMaterial()
        mat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        mat.usesVertexColor = true
        mat.unlit = true
        mat.doubleSided = true

        return ProceduralPrimitives.makeMesh(
            device: device,
            vertices: vertices,
            indices: indices,
            primitiveType: .triangle,
            material: mat
        )
    }

    // MARK: - Math & Orientation Helpers

    private static func clampedEulerYXZ(from q: simd_quatf) -> SIMD3<Float> {
        let v = q.vector
        guard v.x.isFinite && v.y.isFinite && v.z.isFinite && v.w.isFinite && simd_length_squared(v) > 1e-6 else {
            return .zero
        }
        let uq = simd_normalize(q)
        let m = simd_float3x3(uq)
        // Extract YXZ Euler angles safely: forward = m.columns.2, up = m.columns.1
        let sinPitch = min(max(-m.columns.2.y, -1.0), 1.0)
        let pitch = asin(sinPitch)
        let yaw = atan2(m.columns.2.x, m.columns.2.z)
        let roll = atan2(m.columns.0.y, m.columns.1.y)

        return SIMD3<Float>(
            min(max(pitch.isFinite ? pitch : 0.0, -0.52), 0.52), // ±30° pitch
            min(max(yaw.isFinite ? yaw : 0.0, -0.73), 0.73),     // ±42° yaw
            min(max(roll.isFinite ? roll : 0.0, -0.44), 0.44)    // ±25° roll
        )
    }

    private static func quatFromYXZ(yaw: Float, pitch: Float, roll: Float) -> simd_quatf {
        let qY = simd_quatf(angle: yaw, axis: SIMD3<Float>(0, 1, 0))
        let qX = simd_quatf(angle: pitch, axis: SIMD3<Float>(1, 0, 0))
        let qZ = simd_quatf(angle: roll, axis: SIMD3<Float>(0, 0, 1))
        return simd_normalize(qY * qX * qZ)
    }

    private static func translationMatrix(_ t: SIMD3<Float>) -> simd_float4x4 {
        var m = matrix_identity_float4x4
        m.columns.3 = SIMD4<Float>(t.x, t.y, t.z, 1.0)
        return m
    }

    private static func scaleMatrix(_ s: SIMD3<Float>) -> simd_float4x4 {
        simd_float4x4(diagonal: SIMD4<Float>(s.x, s.y, s.z, 1.0))
    }

    private static func rotationYMatrix(_ radians: Float) -> simd_float4x4 {
        let c = cos(radians)
        let s = sin(radians)
        return simd_float4x4(columns: (
            SIMD4<Float>(c, 0, -s, 0),
            SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(s, 0, c, 0),
            SIMD4<Float>(0, 0, 0, 1)
        ))
    }
}

// MARK: - Built-In Anatomically Sculpted Star Wars Holo Bust Builder

/// Constructs a genuinely sculpted, anatomically proportioned human hologram bust (cranium, brow ridge,
/// orbital sockets, sculpted nose bridge & tip, cheekbones, lips, jawline, sternocleidomastoid neck, draped
/// Star Wars collar & shoulders) + separate articulated eyeballs with high-contrast iris/pupil textures +
/// teeth & dark oral cavity sock + 6-joint `AvatarSkeleton` + 31 wired sparse FP16 ARKit blendshapes.
enum ProceduralHoloBustBuilder {
    // Joint indices matching the 6-joint skeleton
    private static let chestJoint: Int = 0
    private static let neckJoint: Int = 1
    private static let headJoint: Int = 2
    private static let jawJoint: Int = 3
    private static let leftEyeJoint: Int = 4
    private static let rightEyeJoint: Int = 5

    // Key anatomical landmarks (local stage meters, bust y ∈ [0.004, 0.064], facing +Z)
    private static let leftEyeCenter = SIMD3<Float>(0.0056, 0.0468, 0.0098)
    private static let rightEyeCenter = SIMD3<Float>(-0.0056, 0.0468, 0.0098)
    private static let eyeballRadius: Float = 0.00235
    private static let mouthCenterY: Float = 0.0342
    private static let mouthSplitHalfWidth: Float = 0.0038

    private enum LipSeamRole {
        case normal
        case upperLipSeam
        case lowerLipSeam
    }

    static func build(device: MTLDevice) -> LoadedAvatarAsset {
        let skeleton = buildSkeleton()
        let restMatrices = skeleton.computeSkinMatrices()

        let (skinMesh, skinTriangles) = buildSculptedBustSkinMesh(device: device)
        let eyeTexture = makeHighContrastEyeTexture(device: device)
        let (leftEyeMesh, leftEyeTris) = buildEyeballMesh(
            device: device,
            center: leftEyeCenter,
            jointIndex: UInt16(leftEyeJoint),
            texture: eyeTexture
        )
        let (rightEyeMesh, rightEyeTris) = buildEyeballMesh(
            device: device,
            center: rightEyeCenter,
            jointIndex: UInt16(rightEyeJoint),
            texture: eyeTexture
        )
        let (mouthMesh, mouthTris) = buildMouthInteriorAndTeethMesh(device: device)

        let root = StageNode(name: "ProceduralHoloBust", castsShadow: false, receivesReflection: false)
        var parts: [LoadedAvatarPart] = []

        if let skinMesh {
            let skinNode = StageNode(
                name: "BustHeadAndShoulders",
                mesh: skinMesh,
                castsShadow: true,
                receivesReflection: true,
                passTag: .avatarTransmission,
                jointMatrices: restMatrices,
                blendshapeWeights: [Float](repeating: 0.0, count: AvatarTrackingFrame.blendShapeCount),
                avatarSortGroupID: HoloMirrorContent.defaultAvatarSortGroupID
            )
            root.children.append(skinNode)
            parts.append(LoadedAvatarPart(
                node: skinNode,
                skinIndex: 0,
                isEyeOrMouthInterior: false,
                hasMorphTargets: skinMesh.morphTargetSet != nil,
                matchedMorphChannels: skinMesh.morphTargetSet?.matchedChannelCount ?? 0
            ))
        }

        if let leftEyeMesh {
            let leftEyeNode = StageNode(
                name: "BustLeftEyeball",
                mesh: leftEyeMesh,
                castsShadow: false,
                receivesReflection: false,
                passTag: .avatarTransmission,
                jointMatrices: restMatrices,
                blendshapeWeights: nil,
                avatarSortGroupID: HoloMirrorContent.defaultAvatarSortGroupID
            )
            root.children.append(leftEyeNode)
            parts.append(LoadedAvatarPart(
                node: leftEyeNode,
                skinIndex: 0,
                isEyeOrMouthInterior: true,
                hasMorphTargets: false,
                matchedMorphChannels: 0
            ))
        }

        if let rightEyeMesh {
            let rightEyeNode = StageNode(
                name: "BustRightEyeball",
                mesh: rightEyeMesh,
                castsShadow: false,
                receivesReflection: false,
                passTag: .avatarTransmission,
                jointMatrices: restMatrices,
                blendshapeWeights: nil,
                avatarSortGroupID: HoloMirrorContent.defaultAvatarSortGroupID
            )
            root.children.append(rightEyeNode)
            parts.append(LoadedAvatarPart(
                node: rightEyeNode,
                skinIndex: 0,
                isEyeOrMouthInterior: true,
                hasMorphTargets: false,
                matchedMorphChannels: 0
            ))
        }

        if let mouthMesh {
            let mouthNode = StageNode(
                name: "BustOralCavityAndTeeth",
                mesh: mouthMesh,
                castsShadow: false,
                receivesReflection: false,
                passTag: .avatarTransmission,
                jointMatrices: restMatrices,
                blendshapeWeights: nil,
                avatarSortGroupID: HoloMirrorContent.defaultAvatarSortGroupID
            )
            root.children.append(mouthNode)
            parts.append(LoadedAvatarPart(
                node: mouthNode,
                skinIndex: 0,
                isEyeOrMouthInterior: true,
                hasMorphTargets: false,
                matchedMorphChannels: 0
            ))
        }

        let boundsMin = skinMesh?.localBoundsMin ?? SIMD3<Float>(-0.024, 0.004, -0.015)
        let boundsMax = skinMesh?.localBoundsMax ?? SIMD3<Float>(0.024, 0.064, 0.018)

        return LoadedAvatarAsset(
            name: "Holo Bust",
            rootNode: root,
            parts: parts,
            skeletons: [skeleton],
            totalTriangles: skinTriangles + leftEyeTris + rightEyeTris + mouthTris,
            matchedMorphChannels: skinMesh?.morphTargetSet?.matchedChannelCount ?? 0,
            localBoundsMin: boundsMin,
            localBoundsMax: boundsMax
        )
    }

    // MARK: - 6-Joint Anatomical Bust Skeleton

    private static func buildSkeleton() -> AvatarSkeleton {
        let jointPositions: [SIMD3<Float>] = [
            SIMD3<Float>(0.0, 0.0100, -0.0010), // 0: Chest
            SIMD3<Float>(0.0, 0.0220, -0.0010), // 1: Neck
            SIMD3<Float>(0.0, 0.0365, -0.0002), // 2: Head
            SIMD3<Float>(0.0, 0.0368, 0.0020),  // 3: Jaw
            leftEyeCenter,                      // 4: LeftEye
            rightEyeCenter                      // 5: RightEye
        ]
        let names = ["Chest", "Neck", "Head", "Jaw", "LeftEye", "RightEye"]
        let parents = [-1, 0, 1, 2, 2, 2]

        var globalBinds: [simd_float4x4] = []
        var inverseBinds: [simd_float4x4] = []
        var localBinds: [simd_float4x4] = []

        for i in 0..<jointPositions.count {
            let p = jointPositions[i]
            var g = matrix_identity_float4x4
            g.columns.3 = SIMD4<Float>(p.x, p.y, p.z, 1.0)
            globalBinds.append(g)

            var inv = matrix_identity_float4x4
            inv.columns.3 = SIMD4<Float>(-p.x, -p.y, -p.z, 1.0)
            inverseBinds.append(inv)

            let parentIdx = parents[i]
            let localOffset = parentIdx >= 0 ? (p - jointPositions[parentIdx]) : p
            var loc = matrix_identity_float4x4
            loc.columns.3 = SIMD4<Float>(localOffset.x, localOffset.y, localOffset.z, 1.0)
            localBinds.append(loc)
        }

        return AvatarSkeleton(
            jointNames: names,
            parentIndices: parents,
            inverseBindMatrices: inverseBinds,
            localBindTransforms: localBinds,
            globalBindTransforms: globalBinds,
            hipsIndex: nil,
            spineIndex: chestJoint,
            chestIndex: chestJoint,
            neckIndex: neckJoint,
            headIndex: headJoint,
            jawIndex: jawJoint,
            leftEyeIndex: leftEyeJoint,
            rightEyeIndex: rightEyeJoint
        )
    }

    // MARK: - Anatomically Sculpted Head, Neck & Shoulders Shell + 31 ARKit Morph Targets

    private static func buildSculptedBustSkinMesh(device: MTLDevice) -> (StageMesh?, Int) {
        let rows = 76
        let cols = 64
        let yMin: Float = HoloMirrorContent.bustBaseYMeters  // 0.004 m
        let yMax: Float = HoloMirrorContent.bustCrownYMeters // 0.064 m

        // Compute monotonic vertical ring heights and snap the closest face row exactly onto `mouthCenterY`
        // so the closed mouth uses a watertight split-seam (coincident upper & lower lip vertices at rest).
        var rowYs = [Float](repeating: 0, count: rows + 1)
        for r in 0...rows {
            let v = Float(r) / Float(rows)
            if v < 0.25 {
                let t = v / 0.25
                rowYs[r] = yMin + t * (0.0255 - yMin)
            } else if v < 0.85 {
                let t = (v - 0.25) / 0.60
                rowYs[r] = 0.0255 + t * (0.0555 - 0.0255)
            } else {
                let t = (v - 0.85) / 0.15
                rowYs[r] = 0.0555 + t * (yMax - 0.0555)
            }
        }
        var mouthSeamRow = 1
        var bestMouthRowDist = Float.greatestFiniteMagnitude
        for r in 1..<rows {
            let d = abs(rowYs[r] - mouthCenterY)
            if d < bestMouthRowDist {
                bestMouthRowDist = d
                mouthSeamRow = r
            }
        }
        rowYs[mouthSeamRow] = mouthCenterY

        let gridVertCount = (rows + 1) * (cols + 1)
        var positions = [SIMD3<Float>](repeating: .zero, count: gridVertCount)
        var uvs = [SIMD2<Float>](repeating: .zero, count: gridVertCount)
        var colors = [SIMD4<Float>](repeating: SIMD4<Float>(0.8, 0.8, 0.8, 1.0), count: gridVertCount)
        var skinVerts = [SkinVertex](repeating: SkinVertex(), count: gridVertCount)
        var lipRoles = [LipSeamRole](repeating: .normal, count: gridVertCount)
        var isEyeHole = [Bool](repeating: false, count: gridVertCount)
        var lowerLipSplitIndex = [Int?](repeating: nil, count: cols + 1)

        @inline(__always)
        func smoothstep(_ edge0: Float, _ edge1: Float, _ x: Float) -> Float {
            let t = min(max((x - edge0) / max(edge1 - edge0, 1e-6), 0.0), 1.0)
            return t * t * (3.0 - 2.0 * t)
        }

        @inline(__always)
        func gaussian(_ dx: Float, _ dy: Float, _ sx: Float, _ sy: Float) -> Float {
            let nx = dx / max(sx, 1e-6)
            let ny = dy / max(sy, 1e-6)
            return exp(-0.5 * (nx * nx + ny * ny))
        }

        // Smooth piecewise anatomical cross-section profile (rx, rz, zCenter) vs height y
        func profileAt(y: Float) -> (rx: Float, rz: Float, zCenter: Float) {
            // Keyframes: (y, rx, rz, zCenter)
            let keys: [(Float, Float, Float, Float)] = [
                (0.0040, 0.0228, 0.0114, -0.0012), // Lower chest base (dissolves into emitter)
                (0.0095, 0.0238, 0.0112, -0.0012), // Full shoulder breadth
                (0.0148, 0.0202, 0.0102, -0.0012), // Trapezius / collar slope
                (0.0190, 0.0102, 0.0086, -0.0012), // Base of neck / collar seam
                (0.0225, 0.0068, 0.0074, -0.0010), // Slender mid-neck
                (0.0260, 0.0072, 0.0082, -0.0002), // Upper neck under jaw
                (0.0278, 0.0078, 0.0116,  0.0018), // Chin apex & submental shelf
                (0.0315, 0.0104, 0.0132,  0.0012), // Lower mandible / jaw curve
                (0.0365, 0.0124, 0.0139,  0.0004), // Jaw angle / mouth level
                (0.0420, 0.0131, 0.0144,  0.0000), // Cheekbone / nasal level
                (0.0470, 0.0132, 0.0147, -0.0004), // Eye / temple level
                (0.0525, 0.0130, 0.0146, -0.0008), // Forehead / frontal eminence
                (0.0580, 0.0114, 0.0128, -0.0010), // Upper parietal curve
                (0.0618, 0.0078, 0.0088, -0.0008), // Crown shoulder
                (0.0640, 0.0003, 0.0003, -0.0006)  // Cranial apex
            ]
            if y <= keys[0].0 { return (keys[0].1, keys[0].2, keys[0].3) }
            if y >= keys.last!.0 { return (keys.last!.1, keys.last!.2, keys.last!.3) }
            for i in 0..<(keys.count - 1) {
                let k0 = keys[i]
                let k1 = keys[i + 1]
                if y >= k0.0 && y <= k1.0 {
                    let t = smoothstep(k0.0, k1.0, y)
                    return (
                        k0.1 + (k1.1 - k0.1) * t,
                        k0.2 + (k1.2 - k0.2) * t,
                        k0.3 + (k1.3 - k0.3) * t
                    )
                }
            }
            return (keys.last!.1, keys.last!.2, keys.last!.3)
        }

        let stride = cols + 1

        for r in 0...rows {
            let v = Float(r) / Float(rows)
            let y = rowYs[r]

            let prof = profileAt(y: y)
            let neckToHead = smoothstep(0.0255, 0.0285, y)

            for c in 0...cols {
                let u = Float(c) / Float(cols)
                // theta = 0 at front center (+Z), +pi/2 at anatomical left (+X), -pi/2 at right (-X), ±pi at back (-Z)
                let theta = (u - 0.5) * Float.pi * 2.0
                let sinT = sin(theta)
                let cosT = cos(theta)

                var x = prof.rx * sinT
                var z = prof.zCenter + prof.rz * cosT
                let front = max(cosT, 0.0)
                let absX = abs(x)

                // Slight tapering of the anterior jaw & chin relative to the rounder posterior cranium
                if y >= 0.026 && y <= 0.044 && front > 0.0 {
                    let jawTaper = (1.0 - smoothstep(0.027, 0.043, y)) * front
                    x *= (1.0 - 0.18 * jawTaper)
                    // Flat-ish chin/jaw front silhouette
                    z += 0.0010 * gaussian(x, y - 0.0285, 0.0032, 0.0022) * front
                }

                // --- Sculpted Facial Landmarks (Front Hemisphere) ---
                if front > 0.05 && y > 0.025 {
                    let fMask = smoothstep(0.05, 0.55, front)

                    // 1. Zygomatic cheekbones + subtle buccal cheek hollow below
                    let cheekL = gaussian(x - 0.0080, y - 0.0422, 0.0032, 0.0028)
                    let cheekR = gaussian(x + 0.0080, y - 0.0422, 0.0032, 0.0028)
                    let cheekLift = (cheekL + cheekR) * fMask
                    z += 0.0013 * cheekLift
                    x += (x >= 0 ? 1.0 : -1.0) * 0.0007 * cheekLift

                    let hollowL = gaussian(x - 0.0074, y - 0.0355, 0.0028, 0.0026)
                    let hollowR = gaussian(x + 0.0074, y - 0.0355, 0.0028, 0.0026)
                    z -= 0.00055 * (hollowL + hollowR) * fMask

                    // 2. Supraorbital brow ridge + subtle glabella furrow
                    let browArcY: Float = 0.0504 - 0.0010 * min(pow(absX / 0.0092, 2.0), 1.4)
                    let browRidge = gaussian(absX - 0.0048, y - browArcY, 0.0044, 0.0015) * fMask
                    let glabellaDip = gaussian(x, y - 0.0494, 0.0014, 0.0013) * fMask
                    z += (0.0017 * browRidge - 0.0005 * glabellaDip)

                    // 3. Recessed orbital eye sockets + subtle upper/lower eyelid rims
                    let orbitL = gaussian(x - leftEyeCenter.x, y - leftEyeCenter.y, 0.0034, 0.0023)
                    let orbitR = gaussian(x - rightEyeCenter.x, y - rightEyeCenter.y, 0.0034, 0.0023)
                    let orbitRecess = (orbitL + orbitR) * fMask
                    z -= 0.0026 * orbitRecess

                    let upperLidL = gaussian(x - leftEyeCenter.x, y - (leftEyeCenter.y + 0.0015), 0.0027, 0.00075)
                    let upperLidR = gaussian(x - rightEyeCenter.x, y - (rightEyeCenter.y + 0.0015), 0.0027, 0.00075)
                    let lowerLidL = gaussian(x - leftEyeCenter.x, y - (leftEyeCenter.y - 0.0015), 0.0026, 0.00070)
                    let lowerLidR = gaussian(x - rightEyeCenter.x, y - (rightEyeCenter.y - 0.0015), 0.0026, 0.00070)
                    z += 0.00135 * (upperLidL + upperLidR) * fMask
                    z += 0.00090 * (lowerLidL + lowerLidR) * fMask

                    // Mark open almond palpebral fissure so eyeball spheres shine cleanly through
                    let dxL = (x - leftEyeCenter.x) / 0.00235
                    let dyL = (y - leftEyeCenter.y) / 0.00108
                    let dxR = (x - rightEyeCenter.x) / 0.00235
                    let dyR = (y - rightEyeCenter.y) / 0.00108
                    if (dxL * dxL + dyL * dyL < 1.0) || (dxR * dxR + dyR * dyR < 1.0) {
                        isEyeHole[r * stride + c] = true
                        // Pull rim edge slightly inward toward socket perimeter for crisp eyelid thickness
                        z -= 0.0006
                    }

                    // 4. Sculpted nose bridge, tip, flared alar wings, nostrils & philtrum
                    let noseSlopeT = min(max((0.0485 - y) / (0.0485 - 0.0402), 0.0), 1.0)
                    let noseBridgeWidth: Float = 0.0014 + 0.0008 * noseSlopeT
                    let noseBridgeYMask = smoothstep(0.0385, 0.0405, y) * (1.0 - smoothstep(0.0472, 0.0502, y))
                    let noseBridgeProfile = (0.28 + 0.72 * pow(noseSlopeT, 0.85)) * noseBridgeYMask
                    let noseBridge = exp(-0.5 * pow(x / noseBridgeWidth, 2.0)) * noseBridgeProfile * fMask
                    let noseTip = gaussian(x, y - 0.0402, 0.0017, 0.0014) * fMask
                    let alarL = gaussian(x - 0.0022, y - 0.0398, 0.0011, 0.0010) * fMask
                    let alarR = gaussian(x + 0.0022, y - 0.0398, 0.0011, 0.0010) * fMask
                    let nostrilL = gaussian(x - 0.0013, y - 0.0391, 0.0006, 0.00045) * fMask
                    let nostrilR = gaussian(x + 0.0013, y - 0.0391, 0.0006, 0.00045) * fMask
                    let philtrum = gaussian(x, y - 0.0372, 0.0008, 0.0014) * fMask

                    z += (0.0036 * noseBridge + 0.0014 * noseTip + 0.0012 * (alarL + alarR) - 0.0009 * (nostrilL + nostrilR) - 0.0004 * philtrum)

                    // 5. Sculpted Cupid's bow upper lip, fuller lower lip, chin cleft & openable mouth seam
                    let bowDip: Float = 0.00025 * cos(min(absX / 0.0016, Float.pi))
                    let upperLipCenterY = mouthCenterY + 0.00095 - bowDip
                    let lowerLipCenterY = mouthCenterY - 0.00105
                    let lipWidthMask = exp(-0.5 * pow(absX / 0.0038, 2.4))
                    let upperLip = exp(-0.5 * pow((y - upperLipCenterY) / 0.00072, 2.0)) * lipWidthMask * fMask
                    let lowerLip = exp(-0.5 * pow((y - lowerLipCenterY) / 0.00082, 2.0)) * exp(-0.5 * pow(absX / 0.0034, 2.4)) * fMask
                    let lipSeamIndent = exp(-0.5 * pow((y - mouthCenterY) / 0.00034, 2.0)) * exp(-0.5 * pow(absX / 0.0041, 2.2)) * fMask
                    let chinCleft = gaussian(x, y - 0.0310, 0.0030, 0.0011) * fMask

                    z += (0.00175 * upperLip + 0.00155 * lowerLip - 0.0011 * lipSeamIndent - 0.00065 * chinCleft)
                }

                // 6. Sculpted Ears on sides of head for realistic profile parallax
                let earMask = gaussian(abs(theta) - Float.pi * 0.52, y - 0.0432, 0.22, 0.0042)
                if earMask > 0.02 {
                    x += (sinT >= 0 ? 1.0 : -1.0) * 0.0020 * earMask
                    z -= 0.0008 * earMask
                }

                // 7. Sternocleidomastoid neck tendons + sculpted Star Wars high collar / cloak lapels
                if y < 0.0265 {
                    let neckBand = smoothstep(0.0175, 0.0205, y) * (1.0 - smoothstep(0.0245, 0.0270, y))
                    let scmAngle = 0.25 + 0.65 * ((y - 0.018) / 0.008)
                    let scm = (gaussian(abs(theta) - scmAngle, 0.0, 0.22, 1.0)) * neckBand
                    z += 0.00055 * scm * max(cosT, 0.0)

                    // Draped V-neck Star Wars cloak collar & shoulder pleats (y ∈ [0.004, 0.019])
                    let tunicMask = 1.0 - smoothstep(0.0165, 0.0200, y)
                    let lapelAngle = 0.22 + (0.018 - y) * 14.0
                    let lapelRidge = exp(-0.5 * pow((abs(theta) - lapelAngle) / 0.14, 2.0)) * max(cosT, 0.0) * tunicMask
                    let shoulderPleat = sin(theta * 10.0) * 0.00045 * tunicMask
                    z += (0.0014 * lapelRidge + shoulderPleat * cosT)
                    x += shoulderPleat * sinT
                }

                let idx = r * stride + c
                positions[idx] = SIMD3<Float>(x, y, z)
                uvs[idx] = SIMD2<Float>(u, 1.0 - v)

                // --- Photographic Albedo Luminance Painting (drives Emperor S-curve contrast!) ---
                var col = SIMD3<Float>(0.80, 0.75, 0.72) // Neutral photographic portrait skin tone

                // Hair cap over top, temples & back of cranium
                let hairLineY: Float = 0.0558 - 0.0024 * smoothstep(0.15, 0.85, abs(theta) / Float.pi)
                    - 0.0160 * smoothstep(0.42, 0.88, abs(theta) / Float.pi)
                let hairMask = smoothstep(hairLineY - 0.0016, hairLineY + 0.0018, y) * smoothstep(0.036, 0.042, y)
                let hairStreak = 0.23 + 0.07 * sin(theta * 24.0 + y * 280.0)
                col = simd_mix(col, SIMD3<Float>(hairStreak, hairStreak * 1.02, hairStreak * 1.08), SIMD3<Float>(repeating: hairMask))

                // Crisp dark eyebrows arching above orbits
                if front > 0.2 {
                    let browArcY: Float = 0.0504 - 0.0010 * min(pow(absX / 0.0092, 2.0), 1.4)
                    let browPaint = gaussian(absX - 0.0054, y - browArcY, 0.0033, 0.00072) * smoothstep(0.0013, 0.0025, absX)
                    col = simd_mix(col, SIMD3<Float>(0.18, 0.18, 0.22), SIMD3<Float>(repeating: min(browPaint * 1.15, 1.0)))

                    // Lash line darkening around eye openings
                    let eyeRingL = gaussian(x - leftEyeCenter.x, y - (leftEyeCenter.y + 0.0007), 0.0027, 0.00105)
                    let eyeRingR = gaussian(x - rightEyeCenter.x, y - (rightEyeCenter.y + 0.0007), 0.0027, 0.00105)
                    let lashDark = min((eyeRingL + eyeRingR) * 0.85, 1.0)
                    col = simd_mix(col, SIMD3<Float>(0.15, 0.16, 0.20), SIMD3<Float>(repeating: lashDark * 0.72))

                    // Subtle nostril shadow
                    let nostDark = gaussian(x - 0.0013, y - 0.0391, 0.00065, 0.0005) + gaussian(x + 0.0013, y - 0.0391, 0.00065, 0.0005)
                    col = simd_mix(col, SIMD3<Float>(0.16, 0.16, 0.18), SIMD3<Float>(repeating: min(nostDark * 0.9, 0.85)))

                    // Sculpted lip vermilion & dark lip crease
                    let lipMask = exp(-0.5 * pow((y - mouthCenterY) / 0.00145, 2.0)) * exp(-0.5 * pow(absX / 0.0037, 2.4))
                    col = simd_mix(col, SIMD3<Float>(0.50, 0.40, 0.42), SIMD3<Float>(repeating: min(lipMask * 0.82, 0.82)))
                    let seamDark = exp(-0.5 * pow((y - mouthCenterY) / 0.00038, 2.0)) * exp(-0.5 * pow(absX / 0.0039, 2.2))
                    col = simd_mix(col, SIMD3<Float>(0.12, 0.12, 0.15), SIMD3<Float>(repeating: min(seamDark, 0.90)))
                }

                // Star Wars cloak/tunic shoulders & crisp lapel highlights
                let garmentMask = 1.0 - smoothstep(0.0172, 0.0196, y)
                if garmentMask > 0.005 {
                    let lapelAngle = 0.22 + (0.018 - y) * 14.0
                    let lapelGlow = exp(-0.5 * pow((abs(theta) - lapelAngle) / 0.11, 2.0)) * max(cosT, 0.0)
                    let robeBase = SIMD3<Float>(0.34, 0.38, 0.44)
                    let robeLapel = SIMD3<Float>(0.68, 0.74, 0.82)
                    let tunicCol = simd_mix(robeBase, robeLapel, SIMD3<Float>(repeating: min(lapelGlow, 1.0)))
                    col = simd_mix(col, tunicCol, SIMD3<Float>(repeating: garmentMask))
                }

                // Subtle neck/submental ambient occlusion darkening
                let chinAO = smoothstep(0.022, 0.0265, y) * (1.0 - smoothstep(0.0265, 0.0295, y)) * max(cosT, 0.0) * 0.22
                col *= (1.0 - chinAO)
                colors[idx] = SIMD4<Float>(col.x, col.y, col.z, 1.0)

                // --- Smooth 4-Joint Anatomical Skinning Weights (Chest, Neck, Head, Jaw) ---
                let wHeadRaw = smoothstep(0.0238, 0.0295, y)
                let wChestRaw = 1.0 - smoothstep(0.0165, 0.0228, y)
                let wNeckRaw = max(0.0, 1.0 - wHeadRaw - wChestRaw)

                // Upper lip & maxilla (r >= mouthSeamRow) carry 0% jaw weight so upper lip stays sealed to Head;
                // rows strictly below mouthCenterY carry smooth mandible/chin jaw weight tapering at corners.
                let wJaw: Float
                if r >= mouthSeamRow {
                    wJaw = 0.0
                } else {
                    let distBelowSeam = max(mouthCenterY - y, 0.0)
                    let chinDepth = smoothstep(0.0255, 0.0278, y)
                    let jawMaskZ = smoothstep(0.0015, 0.0075, z)
                    let splitWeight = 1.0 - smoothstep(0.0022, mouthSplitHalfWidth, absX)
                    let nearSeamMask = smoothstep(0.0, 0.0022, distBelowSeam)
                    let mandibleMask = 1.0 - smoothstep(0.0065, 0.0105, absX)
                    let lateralMask = max(splitWeight, nearSeamMask * mandibleMask)
                    wJaw = wHeadRaw * chinDepth * jawMaskZ * lateralMask * 0.90
                }
                let wHead = max(0.0, wHeadRaw - wJaw)

                var w4 = SIMD4<Float>(wChestRaw, wNeckRaw, wHead, wJaw)
                let wSum = w4.x + w4.y + w4.z + w4.w
                w4 = wSum > 1e-5 ? (w4 / wSum) : SIMD4<Float>(0, 0, 1, 0)
                skinVerts[idx] = SkinVertex(
                    jointIndices: SIMD4<UInt16>(UInt16(chestJoint), UInt16(neckJoint), UInt16(headJoint), UInt16(jawJoint)),
                    jointWeights: w4
                )

                // Watertight split-seam closed mouth: inside the mouth width (`|x| < mouthSplitHalfWidth`),
                // the grid row at `mouthSeamRow` serves as the 100%-Head upper-lip rim, and we emit a
                // coincident lower-lip rim vertex at the EXACT same `(x, mouthCenterY, z)` weighted to Jaw.
                // Outside `mouthSplitHalfWidth`, both lips share the same welded corner/cheek vertices.
                if r == mouthSeamRow && front > 0.3 && absX < mouthSplitHalfWidth {
                    lipRoles[idx] = .upperLipSeam
                    let splitIdx = positions.count
                    lowerLipSplitIndex[c] = splitIdx
                    positions.append(positions[idx])
                    uvs.append(uvs[idx])
                    colors.append(colors[idx])
                    lipRoles.append(.lowerLipSeam)

                    let splitWeight = 1.0 - smoothstep(0.0022, mouthSplitHalfWidth, absX)
                    let lowerJaw = wHeadRaw * 0.90 * splitWeight
                    let lowerHead = max(0.0, wHeadRaw - lowerJaw)
                    var lowerW4 = SIMD4<Float>(wChestRaw, wNeckRaw, lowerHead, lowerJaw)
                    let lowerSum = lowerW4.x + lowerW4.y + lowerW4.z + lowerW4.w
                    lowerW4 = lowerSum > 1e-5 ? (lowerW4 / lowerSum) : SIMD4<Float>(0, 0, 0.1, 0.9)
                    skinVerts.append(SkinVertex(
                        jointIndices: SIMD4<UInt16>(UInt16(chestJoint), UInt16(neckJoint), UInt16(headJoint), UInt16(jawJoint)),
                        jointWeights: lowerW4
                    ))
                }
                _ = neckToHead
            }
        }

        let vertCount = positions.count

        // Build triangle indices: cull interior eye openings, and route rows below `mouthSeamRow`
        // to the split lower-lip seam vertices inside `|x| < mouthSplitHalfWidth` (stitched at corners!).
        var indices: [UInt32] = []
        indices.reserveCapacity(rows * cols * 6)

        for r in 0..<rows {
            for c in 0..<cols {
                let gridA = r * stride + c
                let gridB = r * stride + (c + 1)
                let gridC = (r + 1) * stride + (c + 1)
                let gridD = (r + 1) * stride + c

                let eyeHoleCount = (isEyeHole[gridA] ? 1 : 0) + (isEyeHole[gridB] ? 1 : 0) + (isEyeHole[gridC] ? 1 : 0) + (isEyeHole[gridD] ? 1 : 0)
                if eyeHoleCount >= 3 {
                    continue
                }

                let a = gridA
                let b = gridB
                let cIdx: Int
                let d: Int
                if r == mouthSeamRow - 1 {
                    cIdx = lowerLipSplitIndex[c + 1] ?? gridC
                    d = lowerLipSplitIndex[c] ?? gridD
                } else {
                    cIdx = gridC
                    d = gridD
                }

                indices.append(contentsOf: [
                    UInt32(a), UInt32(b), UInt32(cIdx),
                    UInt32(a), UInt32(cIdx), UInt32(d)
                ])
            }
        }

        // Smooth anatomical normals across the entire sculpted bust (including back seam welding!)
        let normals = StageNormalizer.computeSmoothNormals(
            positions: positions,
            indices: indices,
            creaseCosineThreshold: 0.45
        )

        var vertices: [StageVertex] = []
        vertices.reserveCapacity(vertCount)
        var minPt = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var maxPt = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)

        for i in 0..<vertCount {
            let p = positions[i]
            let n = normals[i]
            minPt = simd_min(minPt, p)
            maxPt = simd_max(maxPt, p)
            let up = abs(n.y) < 0.99 ? SIMD3<Float>(0, 1, 0) : SIMD3<Float>(1, 0, 0)
            let tang = simd_normalize(simd_cross(up, n))
            vertices.append(StageVertex(
                position: p,
                normal: n,
                tangent: SIMD4<Float>(tang.x, tang.y, tang.z, 1.0),
                uv0: uvs[i],
                color: colors[i]
            ))
        }

        // Build 31 wired ARKit-52 sparse FP16 GPU morph targets directly on the sculpted face
        let morphTargetSet = buildSculptedFaceMorphTargets(
            device: device,
            positions: positions,
            normals: normals,
            lipRoles: lipRoles
        )

        let vBytes = vertices.count * MemoryLayout<StageVertex>.stride
        let iBytes = indices.count * MemoryLayout<UInt32>.stride
        let sBytes = skinVerts.count * MemoryLayout<SkinVertex>.stride

        guard let vBuf = vertices.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: vBytes, options: .storageModeShared) }),
              let iBuf = indices.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: iBytes, options: .storageModeShared) }),
              let sBuf = skinVerts.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: sBytes, options: .storageModeShared) })
        else {
            return (nil, 0)
        }

        var mat = StageMaterial()
        mat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        mat.metallic = 0.04
        mat.roughness = 0.52
        mat.usesVertexColor = true
        mat.doubleSided = false
        mat.holoTransmissionProfile = .emperorSkin

        let submesh = StageSubmesh(
            indexBuffer: iBuf,
            indexCount: indices.count,
            indexType: .uint32,
            primitiveType: .triangle,
            material: mat
        )

        let mesh = StageMesh(
            vertexBuffer: vBuf,
            vertexCount: vertCount,
            skinBuffer: sBuf,
            morphTargetSet: morphTargetSet,
            deformedVertexBuffer: nil,
            submeshes: [submesh],
            localBoundsMin: minPt,
            localBoundsMax: maxPt
        )
        return (mesh, indices.count / 3)
    }

    // MARK: - 31 Wired ARKit-52 Morph Targets for Procedural Holo Bust

    private static func buildSculptedFaceMorphTargets(
        device: MTLDevice,
        positions: [SIMD3<Float>],
        normals: [SIMD3<Float>],
        lipRoles: [LipSeamRole]
    ) -> MorphTargetSet? {
        let count = positions.count
        var inputs: [MorphTargetSet.TargetInput] = []
        var channelMap: [Int] = []

        @inline(__always)
        func gauss2(_ dx: Float, _ dy: Float, _ sx: Float, _ sy: Float) -> Float {
            let nx = dx / max(sx, 1e-6)
            let ny = dy / max(sy, 1e-6)
            return exp(-0.5 * (nx * nx + ny * ny))
        }

        @inline(__always)
        func lipSplitScale(_ x: Float) -> Float {
            1.0 - smoothstepUnit(0.0022, mouthSplitHalfWidth, abs(x))
        }

        func addTarget(
            _ shape: ARKitBlendShapeIndex,
            compute: (SIMD3<Float>, SIMD3<Float>, LipSeamRole) -> (dPos: SIMD3<Float>, dNorm: SIMD3<Float>)
        ) {
            var dPos = [SIMD3<Float>](repeating: .zero, count: count)
            var dNorm = [SIMD3<Float>](repeating: .zero, count: count)
            for i in 0..<count {
                let p = positions[i]
                guard p.z > 0.002 && p.y > 0.025 else { continue }
                let (dp, dn) = compute(p, normals[i], lipRoles[i])
                dPos[i] = dp
                dNorm[i] = dn
            }
            inputs.append(MorphTargetSet.TargetInput(
                arkitChannel: shape.rawValue,
                positionDeltas: dPos,
                normalDeltas: dNorm
            ))
            channelMap.append(shape.rawValue)
        }

        // 1-2. Eye Blinks (Left = +X, Right = -X)
        for (shape, eyeC) in [(ARKitBlendShapeIndex.eyeBlinkLeft, leftEyeCenter), (.eyeBlinkRight, rightEyeCenter)] {
            addTarget(shape) { p, _, _ in
                let upper = gauss2(p.x - eyeC.x, p.y - (eyeC.y + 0.0014), 0.0026, 0.0012) * (p.y >= eyeC.y - 0.0002 ? 1.0 : 0.0)
                let lower = gauss2(p.x - eyeC.x, p.y - (eyeC.y - 0.0013), 0.0024, 0.0010) * (p.y < eyeC.y ? 1.0 : 0.0)
                let dy = -0.0019 * upper + 0.00065 * lower
                let dz = 0.00085 * upper
                return (SIMD3<Float>(0, dy, dz), SIMD3<Float>(0, -0.15 * upper, 0.12 * upper))
            }
        }

        // 3-4. Eye Wide
        for (shape, eyeC) in [(ARKitBlendShapeIndex.eyeWideLeft, leftEyeCenter), (.eyeWideRight, rightEyeCenter)] {
            addTarget(shape) { p, _, _ in
                let upper = gauss2(p.x - eyeC.x, p.y - (eyeC.y + 0.0016), 0.0028, 0.0014) * (p.y >= eyeC.y ? 1.0 : 0.0)
                return (SIMD3<Float>(0, 0.0012 * upper, -0.0003 * upper), SIMD3<Float>(0, 0.12 * upper, 0))
            }
        }

        // 5-6. Eye Squint
        for (shape, eyeC) in [(ARKitBlendShapeIndex.eyeSquintLeft, leftEyeCenter), (.eyeSquintRight, rightEyeCenter)] {
            addTarget(shape) { p, _, _ in
                let lower = gauss2(p.x - eyeC.x, p.y - (eyeC.y - 0.0018), 0.0032, 0.0016)
                return (SIMD3<Float>(0, 0.0011 * lower, 0.0005 * lower), SIMD3<Float>(0, 0.10 * lower, 0.08 * lower))
            }
        }

        // 7. Brow Inner Up
        addTarget(.browInnerUp) { p, _, _ in
            let w = gauss2(p.x, p.y - 0.0508, 0.0046, 0.0022)
            return (SIMD3<Float>(0, 0.0020 * w, 0.0004 * w), SIMD3<Float>(0, 0.15 * w, 0.05 * w))
        }

        // 8-9. Brow Down Left / Right
        for (shape, signX) in [(ARKitBlendShapeIndex.browDownLeft, Float(1.0)), (.browDownRight, Float(-1.0))] {
            addTarget(shape) { p, _, _ in
                let w = gauss2(p.x - signX * 0.0052, p.y - 0.0504, 0.0040, 0.0020)
                return (SIMD3<Float>(-signX * 0.0008 * w, -0.0017 * w, 0.0006 * w), SIMD3<Float>(0, -0.18 * w, 0.10 * w))
            }
        }

        // 10-11. Brow Outer Up Left / Right
        for (shape, signX) in [(ARKitBlendShapeIndex.browOuterUpLeft, Float(1.0)), (.browOuterUpRight, Float(-1.0))] {
            addTarget(shape) { p, _, _ in
                let w = gauss2(p.x - signX * 0.0076, p.y - 0.0500, 0.0032, 0.0022)
                return (SIMD3<Float>(0, 0.0021 * w, 0.0003 * w), SIMD3<Float>(0, 0.16 * w, 0.04 * w))
            }
        }

        // 12. Jaw Open (moves ONLY lower-lip seam & chin below seam; never pulls coincident upper-lip seam down!)
        addTarget(.jawOpen) { p, _, role in
            let mask: Float
            switch role {
            case .upperLipSeam:
                return (.zero, .zero)
            case .lowerLipSeam:
                mask = lipSplitScale(p.x)
            case .normal:
                guard p.y < mouthCenterY - 1e-5 else { return (.zero, .zero) }
                let distBelow = mouthCenterY - p.y
                mask = max(lipSplitScale(p.x), smoothstepUnit(0.0, 0.0020, distBelow))
            }
            let w = gauss2(p.x, p.y - 0.0315, 0.0068, 0.0045) * mask
            return (SIMD3<Float>(0, -0.0026 * w, -0.0009 * w), SIMD3<Float>(0, -0.12 * w, 0.06 * w))
        }

        // 13-14. Jaw Left / Right (lower lip seam & jaw only; leaves upper lip & corners anchored)
        for (shape, signX) in [(ARKitBlendShapeIndex.jawLeft, Float(1.0)), (.jawRight, Float(-1.0))] {
            addTarget(shape) { p, _, role in
                let mask: Float
                switch role {
                case .upperLipSeam:
                    return (.zero, .zero)
                case .lowerLipSeam:
                    mask = lipSplitScale(p.x)
                case .normal:
                    guard p.y < mouthCenterY - 1e-5 else { return (.zero, .zero) }
                    let distBelow = mouthCenterY - p.y
                    mask = max(lipSplitScale(p.x), smoothstepUnit(0.0, 0.0020, distBelow))
                }
                let w = gauss2(p.x, p.y - 0.0312, 0.0075, 0.0042) * mask
                return (SIMD3<Float>(signX * 0.0018 * w, 0, 0), .zero)
            }
        }

        // 15-16. Mouth Smile Left / Right (moves upper & lower seams identically so closed smile stays watertight)
        for (shape, signX) in [(ARKitBlendShapeIndex.mouthSmileLeft, Float(1.0)), (.mouthSmileRight, Float(-1.0))] {
            addTarget(shape) { p, _, _ in
                let corner = gauss2(p.x - signX * 0.0042, p.y - mouthCenterY, 0.0034, 0.0024)
                let cheek = gauss2(p.x - signX * 0.0074, p.y - 0.0405, 0.0036, 0.0028)
                let dp = SIMD3<Float>(
                    signX * (0.0018 * corner + 0.0005 * cheek),
                    0.0021 * corner + 0.0010 * cheek,
                    -0.0008 * corner + 0.0009 * cheek
                )
                return (dp, SIMD3<Float>(signX * 0.10 * corner, 0.14 * cheek, 0.12 * cheek))
            }
        }

        // 17-18. Mouth Frown Left / Right
        for (shape, signX) in [(ARKitBlendShapeIndex.mouthFrownLeft, Float(1.0)), (.mouthFrownRight, Float(-1.0))] {
            addTarget(shape) { p, _, _ in
                let corner = gauss2(p.x - signX * 0.0040, p.y - mouthCenterY, 0.0032, 0.0024)
                return (SIMD3<Float>(-signX * 0.0004 * corner, -0.0020 * corner, 0.0002 * corner), SIMD3<Float>(0, -0.14 * corner, 0))
            }
        }

        // 19. Mouth Funnel ("O" shape — cleanly parts split upper/lower seam while keeping corners welded)
        addTarget(.mouthFunnel) { p, _, role in
            let w = gauss2(p.x, p.y - mouthCenterY, 0.0046, 0.0028)
            let pullInX = -p.x * 0.24 * w
            let partY: Float
            switch role {
            case .upperLipSeam:
                partY = 0.0009 * w * lipSplitScale(p.x)
            case .lowerLipSeam:
                partY = -0.0011 * w * lipSplitScale(p.x)
            case .normal:
                if p.y > mouthCenterY + 1e-5 {
                    partY = 0.0009 * w
                } else if p.y < mouthCenterY - 1e-5 {
                    partY = -0.0011 * w
                } else {
                    partY = 0.0
                }
            }
            return (SIMD3<Float>(pullInX, partY, 0.0022 * w), SIMD3<Float>(0, 0, 0.14 * w))
        }

        // 20. Mouth Pucker ("kiss / oo" shape — keeps closed lip seam sealed)
        addTarget(.mouthPucker) { p, _, _ in
            let w = gauss2(p.x, p.y - mouthCenterY, 0.0048, 0.0028)
            return (SIMD3<Float>(-p.x * 0.36 * w, 0.0, 0.0026 * w), SIMD3<Float>(0, 0, 0.18 * w))
        }

        // 21-22. Mouth Stretch Left / Right
        for (shape, signX) in [(ARKitBlendShapeIndex.mouthStretchLeft, Float(1.0)), (.mouthStretchRight, Float(-1.0))] {
            addTarget(shape) { p, _, _ in
                let w = gauss2(p.x - signX * 0.0044, p.y - (mouthCenterY - 0.0004), 0.0034, 0.0022)
                return (SIMD3<Float>(signX * 0.0020 * w, -0.0004 * w, -0.0005 * w), .zero)
            }
        }

        // 23-24. Mouth Upper Up Left / Right (strictly upper lip seam & above; never moves lower lip)
        for (shape, signX) in [(ARKitBlendShapeIndex.mouthUpperUpLeft, Float(1.0)), (.mouthUpperUpRight, Float(-1.0))] {
            addTarget(shape) { p, _, role in
                let mask: Float
                switch role {
                case .lowerLipSeam:
                    return (.zero, .zero)
                case .upperLipSeam:
                    mask = lipSplitScale(p.x)
                case .normal:
                    guard p.y > mouthCenterY + 1e-5 else { return (.zero, .zero) }
                    mask = 1.0
                }
                let w = gauss2(p.x - signX * 0.0024, p.y - (mouthCenterY + 0.0011), 0.0024, 0.0014) * mask
                return (SIMD3<Float>(0, 0.0015 * w, 0.0005 * w), SIMD3<Float>(0, 0.12 * w, 0))
            }
        }

        // 25-26. Mouth Lower Down Left / Right (strictly lower lip seam & below; never moves upper lip)
        for (shape, signX) in [(ARKitBlendShapeIndex.mouthLowerDownLeft, Float(1.0)), (.mouthLowerDownRight, Float(-1.0))] {
            addTarget(shape) { p, _, role in
                let mask: Float
                switch role {
                case .upperLipSeam:
                    return (.zero, .zero)
                case .lowerLipSeam:
                    mask = lipSplitScale(p.x)
                case .normal:
                    guard p.y < mouthCenterY - 1e-5 else { return (.zero, .zero) }
                    mask = 1.0
                }
                let w = gauss2(p.x - signX * 0.0024, p.y - (mouthCenterY - 0.0012), 0.0024, 0.0015) * mask
                return (SIMD3<Float>(0, -0.0016 * w, 0.0004 * w), SIMD3<Float>(0, -0.12 * w, 0))
            }
        }

        // 27. Cheek Puff
        addTarget(.cheekPuff) { p, n, _ in
            let puffL = gauss2(p.x - 0.0076, p.y - 0.0365, 0.0038, 0.0036)
            let puffR = gauss2(p.x + 0.0076, p.y - 0.0365, 0.0038, 0.0036)
            let w = puffL + puffR
            return (n * (0.0026 * w), SIMD3<Float>(0, 0, 0.08 * w))
        }

        // 28-29. Cheek Squint Left / Right
        for (shape, signX) in [(ARKitBlendShapeIndex.cheekSquintLeft, Float(1.0)), (.cheekSquintRight, Float(-1.0))] {
            addTarget(shape) { p, _, _ in
                let w = gauss2(p.x - signX * 0.0072, p.y - 0.0422, 0.0036, 0.0028)
                return (SIMD3<Float>(0, 0.0014 * w, 0.0010 * w), SIMD3<Float>(0, 0.12 * w, 0.10 * w))
            }
        }

        // 30-31. Nose Sneer Left / Right
        for (shape, signX) in [(ARKitBlendShapeIndex.noseSneerLeft, Float(1.0)), (.noseSneerRight, Float(-1.0))] {
            addTarget(shape) { p, _, _ in
                let w = gauss2(p.x - signX * 0.0028, p.y - 0.0405, 0.0022, 0.0022)
                return (SIMD3<Float>(signX * 0.0003 * w, 0.0014 * w, 0.0006 * w), SIMD3<Float>(0, 0.16 * w, 0.08 * w))
            }
        }

        return MorphTargetSet.build(
            device: device,
            vertexCount: count,
            targets: inputs,
            arkitChannelMap: channelMap,
            epsilon: 1e-6
        )
    }

    // MARK: - Articulated Eyeballs + High-Contrast Procedural Iris/Pupil Texture

    private static func buildEyeballMesh(
        device: MTLDevice,
        center: SIMD3<Float>,
        jointIndex: UInt16,
        texture: MTLTexture?
    ) -> (StageMesh?, Int) {
        let rings = 14
        let segments = 22
        let r = eyeballRadius

        var vertices: [StageVertex] = []
        var indices: [UInt32] = []
        var skinVerts: [SkinVertex] = []

        // Polar sphere centered along +Z (phi = 0 at pupil center +Z, phi = pi at back -Z)
        for i in 0...rings {
            let v = Float(i) / Float(rings)
            let phi = v * Float.pi
            let sinPhi = sin(phi)
            let cosPhi = cos(phi)

            for j in 0...segments {
                let u = Float(j) / Float(segments)
                let theta = u * Float.pi * 2.0
                let nx = sinPhi * cos(theta)
                let ny = sinPhi * sin(theta)
                let nz = cosPhi
                let normal = SIMD3<Float>(nx, ny, nz)
                let pos = center + normal * r

                // Planar front-hemisphere UV projection centered on pupil (0.5, 0.5)
                let uvScale: Float = (nz >= 0.0) ? 0.5 : 0.48
                let texU = min(max(0.5 + nx * uvScale, 0.02), 0.98)
                let texV = min(max(0.5 - ny * uvScale, 0.02), 0.98)

                let tangent = simd_normalize(SIMD3<Float>(-sin(theta), cos(theta), 0))
                vertices.append(StageVertex(
                    position: pos,
                    normal: normal,
                    tangent: SIMD4<Float>(tangent.x, tangent.y, tangent.z, 1.0),
                    uv0: SIMD2<Float>(texU, texV),
                    color: SIMD4<Float>(1, 1, 1, 1)
                ))
                skinVerts.append(SkinVertex(
                    jointIndices: SIMD4<UInt16>(jointIndex, 0, 0, 0),
                    jointWeights: SIMD4<Float>(1, 0, 0, 0)
                ))
            }
        }

        let stride = segments + 1
        for i in 0..<rings {
            for j in 0..<segments {
                let a = UInt32(i * stride + j)
                let b = UInt32((i + 1) * stride + j)
                let c = UInt32((i + 1) * stride + j + 1)
                let d = UInt32(i * stride + j + 1)
                // Outward CCW around +Z pole: verify at phi=pi/2, theta=0 (normal = +X):
                // a->b = -Z, a->d = +Y. cross(-Z, +Y) = +X = +normal -> (a, b, c) & (a, c, d)!
                indices.append(contentsOf: [a, b, c, a, c, d])
            }
        }

        let vBytes = vertices.count * MemoryLayout<StageVertex>.stride
        let iBytes = indices.count * MemoryLayout<UInt32>.stride
        let sBytes = skinVerts.count * MemoryLayout<SkinVertex>.stride

        guard let vBuf = vertices.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: vBytes, options: .storageModeShared) }),
              let iBuf = indices.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: iBytes, options: .storageModeShared) }),
              let sBuf = skinVerts.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: sBytes, options: .storageModeShared) })
        else {
            return (nil, 0)
        }

        var mat = StageMaterial()
        mat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        mat.metallic = 0.0
        mat.roughness = 0.12
        mat.albedoTexture = texture
        mat.holoTransmissionProfile = .emperorEyeOrMouth

        let submesh = StageSubmesh(
            indexBuffer: iBuf,
            indexCount: indices.count,
            indexType: .uint32,
            primitiveType: .triangle,
            material: mat
        )
        let mesh = StageMesh(
            vertexBuffer: vBuf,
            vertexCount: vertices.count,
            skinBuffer: sBuf,
            morphTargetSet: nil,
            deformedVertexBuffer: nil,
            submeshes: [submesh],
            localBoundsMin: center - SIMD3<Float>(repeating: r),
            localBoundsMax: center + SIMD3<Float>(repeating: r)
        )
        return (mesh, indices.count / 3)
    }

    /// Generates a crisp 128×128 sclera / limbal ring / striated iris / jet-dark pupil / catchlight texture
    /// so live holographic eye contact stays unmistakable at every viewing angle.
    private static func makeHighContrastEyeTexture(device: MTLDevice) -> MTLTexture? {
        let size = 128
        var pixels = [UInt8](repeating: 255, count: size * size * 4)

        for py in 0..<size {
            for px in 0..<size {
                let u = (Float(px) + 0.5) / Float(size)
                let v = (Float(py) + 0.5) / Float(size)
                let dx = u - 0.5
                let dy = v - 0.5
                let rad = sqrt(dx * dx + dy * dy)
                let ang = atan2(dy, dx)

                var rVal: Float
                var gVal: Float
                var bVal: Float

                if rad < 0.135 {
                    // Pitch-dark pupil
                    rVal = 0.03; gVal = 0.04; bVal = 0.06
                } else if rad < 0.275 {
                    // Radially striated iris + dark outer limbal ring
                    let irisT = (rad - 0.135) / (0.275 - 0.135)
                    let fibers = 0.5 + 0.5 * sin(ang * 26.0 + sin(ang * 7.0) * 1.4)
                    let limbal = smoothstepUnit(0.76, 1.0, irisT)
                    let baseLuma = (0.28 + 0.24 * fibers * (1.0 - 0.4 * irisT)) * (1.0 - 0.72 * limbal)
                    rVal = baseLuma * 0.70
                    gVal = baseLuma * 0.92
                    bVal = baseLuma * 1.15
                } else {
                    // Crisp sclera with subtle peripheral shading
                    let scleraShade = 1.0 - 0.18 * smoothstepUnit(0.30, 0.55, rad)
                    rVal = 0.94 * scleraShade
                    gVal = 0.95 * scleraShade
                    bVal = 0.96 * scleraShade
                }

                // Crisp corneal specular catchlight (upper-right of pupil)
                let catchDist = hypot(dx - 0.065, dy + 0.065)
                if catchDist < 0.042 {
                    let cMask = 1.0 - smoothstepUnit(0.015, 0.042, catchDist)
                    rVal = rVal + (1.0 - rVal) * cMask
                    gVal = gVal + (1.0 - gVal) * cMask
                    bVal = bVal + (1.0 - bVal) * cMask
                }

                let idx = (py * size + px) * 4
                pixels[idx + 0] = UInt8(min(max(Int(rVal * 255.0), 0), 255))
                pixels[idx + 1] = UInt8(min(max(Int(gVal * 255.0), 0), 255))
                pixels[idx + 2] = UInt8(min(max(Int(bVal * 255.0), 0), 255))
                pixels[idx + 3] = 255
            }
        }

        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm_srgb,
            width: size,
            height: size,
            mipmapped: false
        )
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: desc) else { return nil }
        pixels.withUnsafeBytes { ptr in
            texture.replace(
                region: MTLRegionMake2D(0, 0, size, size),
                mipmapLevel: 0,
                withBytes: ptr.baseAddress!,
                bytesPerRow: size * 4
            )
        }
        return texture
    }

    private static func smoothstepUnit(_ e0: Float, _ e1: Float, _ x: Float) -> Float {
        let t = min(max((x - e0) / max(e1 - e0, 1e-6), 0.0), 1.0)
        return t * t * (3.0 - 2.0 * t)
    }

    // MARK: - Teeth Arches & Dark Oral Cavity Sock

    private static func buildMouthInteriorAndTeethMesh(device: MTLDevice) -> (StageMesh?, Int) {
        var vertices: [StageVertex] = []
        var indices: [UInt32] = []
        var skinVerts: [SkinVertex] = []

        func appendCurvedStrip(
            centerY: Float,
            halfHeight: Float,
            arcRadius: Float,
            centerZ: Float,
            halfAngle: Float,
            segments: Int,
            color: SIMD4<Float>,
            jointIndex: UInt16,
            inwardFacing: Bool
        ) {
            let base = UInt32(vertices.count)
            for i in 0...segments {
                let u = Float(i) / Float(segments)
                let a = (u * 2.0 - 1.0) * halfAngle
                let sx = sin(a)
                let cz = cos(a)
                let x = sx * arcRadius
                let z = centerZ + cz * arcRadius
                let n = inwardFacing ? SIMD3<Float>(-sx, 0, -cz) : SIMD3<Float>(sx, 0, cz)

                vertices.append(StageVertex(position: SIMD3<Float>(x, centerY - halfHeight, z), normal: n, uv0: SIMD2<Float>(u, 1), color: color))
                vertices.append(StageVertex(position: SIMD3<Float>(x, centerY + halfHeight, z), normal: n, uv0: SIMD2<Float>(u, 0), color: color))
                skinVerts.append(SkinVertex(jointIndices: SIMD4<UInt16>(jointIndex, 0, 0, 0), jointWeights: SIMD4<Float>(1, 0, 0, 0)))
                skinVerts.append(SkinVertex(jointIndices: SIMD4<UInt16>(jointIndex, 0, 0, 0), jointWeights: SIMD4<Float>(1, 0, 0, 0)))
            }
            for i in 0..<segments {
                let i0 = base + UInt32(i * 2)
                let i1 = i0 + 1
                let i2 = i0 + 2
                let i3 = i0 + 3
                if inwardFacing {
                    indices.append(contentsOf: [i0, i1, i3, i0, i3, i2])
                } else {
                    indices.append(contentsOf: [i0, i2, i3, i0, i3, i1])
                }
            }
        }

        // Upper teeth arch (attached to Head joint; tucked ~3.0 mm behind closed lip outer wall so
        // teeth are 100% occluded by closed lips at jawOpen == 0 and revealed only when lips part!)
        appendCurvedStrip(
            centerY: mouthCenterY + 0.00055,
            halfHeight: 0.00055,
            arcRadius: 0.0041,
            centerZ: 0.0079,
            halfAngle: 0.80,
            segments: 14,
            color: SIMD4<Float>(0.88, 0.90, 0.92, 1.0),
            jointIndex: UInt16(headJoint),
            inwardFacing: false
        )

        // Lower teeth arch (attached to Jaw joint so teeth descend cleanly behind lower lip when opening)
        appendCurvedStrip(
            centerY: mouthCenterY - 0.00065,
            halfHeight: 0.00050,
            arcRadius: 0.0038,
            centerZ: 0.0078,
            halfAngle: 0.76,
            segments: 14,
            color: SIMD4<Float>(0.82, 0.84, 0.88, 1.0),
            jointIndex: UInt16(jawJoint),
            inwardFacing: false
        )

        // Dark recessed oral cavity sock behind teeth — tall and wide enough to stay watertight at jawOpen == 1.0,
        // with top edge anchored to Head and bottom edge coupled to Jaw so it stretches cleanly downward with the chin.
        do {
            let segments = 14
            let halfAngle: Float = 1.08
            let arcRadius: Float = 0.0046
            let centerZ: Float = 0.0054
            let topY = mouthCenterY + 0.0034
            let botY = mouthCenterY - 0.0056
            let color = SIMD4<Float>(0.08, 0.08, 0.11, 1.0)
            let base = UInt32(vertices.count)

            for i in 0...segments {
                let u = Float(i) / Float(segments)
                let a = (u * 2.0 - 1.0) * halfAngle
                let sx = sin(a)
                let cz = cos(a)
                let x = sx * arcRadius
                let z = centerZ + cz * arcRadius
                let n = SIMD3<Float>(sx, 0, cz)

                vertices.append(StageVertex(position: SIMD3<Float>(x, botY, z), normal: n, uv0: SIMD2<Float>(u, 1), color: color))
                vertices.append(StageVertex(position: SIMD3<Float>(x, topY, z), normal: n, uv0: SIMD2<Float>(u, 0), color: color))
                skinVerts.append(SkinVertex(
                    jointIndices: SIMD4<UInt16>(UInt16(headJoint), UInt16(jawJoint), 0, 0),
                    jointWeights: SIMD4<Float>(0.15, 0.85, 0.0, 0.0)
                ))
                skinVerts.append(SkinVertex(
                    jointIndices: SIMD4<UInt16>(UInt16(headJoint), 0, 0, 0),
                    jointWeights: SIMD4<Float>(1.0, 0.0, 0.0, 0.0)
                ))
            }
            for i in 0..<segments {
                let i0 = base + UInt32(i * 2)
                let i1 = i0 + 1
                let i2 = i0 + 2
                let i3 = i0 + 3
                indices.append(contentsOf: [i0, i2, i3, i0, i3, i1])
            }
        }

        var minPt = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var maxPt = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for v in vertices {
            minPt = simd_min(minPt, v.position3)
            maxPt = simd_max(maxPt, v.position3)
        }

        let vBytes = vertices.count * MemoryLayout<StageVertex>.stride
        let iBytes = indices.count * MemoryLayout<UInt32>.stride
        let sBytes = skinVerts.count * MemoryLayout<SkinVertex>.stride

        guard let vBuf = vertices.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: vBytes, options: .storageModeShared) }),
              let iBuf = indices.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: iBytes, options: .storageModeShared) }),
              let sBuf = skinVerts.withUnsafeBytes({ device.makeBuffer(bytes: $0.baseAddress!, length: sBytes, options: .storageModeShared) })
        else {
            return (nil, 0)
        }

        var mat = StageMaterial()
        mat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        mat.usesVertexColor = true
        mat.doubleSided = true
        mat.roughness = 0.25
        mat.holoTransmissionProfile = .emperorEyeOrMouth

        let submesh = StageSubmesh(
            indexBuffer: iBuf,
            indexCount: indices.count,
            indexType: .uint32,
            primitiveType: .triangle,
            material: mat
        )
        let mesh = StageMesh(
            vertexBuffer: vBuf,
            vertexCount: vertices.count,
            skinBuffer: sBuf,
            morphTargetSet: nil,
            deformedVertexBuffer: nil,
            submeshes: [submesh],
            localBoundsMin: minPt,
            localBoundsMax: maxPt
        )
        return (mesh, indices.count / 3)
    }
}
