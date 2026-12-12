import Combine
import Foundation
import simd

enum EyeSelection: String, CaseIterable, Codable, Sendable {
    case left
    case right
    case both
}

enum TrackingMode: String, CaseIterable, Codable, Sendable {
    case live
    case manual
}

/// Persistent physical, optical, filtering, prediction, and display calibration settings.
struct CalibrationSettings: Codable, Equatable, Sendable {
    var panelScale: Float = 1.0
    var hingeAngleOffsetDegrees: Float = 0.0
    var creaseModel: CreaseModel = .sharpHinge
    var backWallMode: BackWallMode = .deepRoom
    var cameraOffsetMeters: SIMD3<Float> = .zero
    var cameraPitchOffsetDegrees: Float = 22.9
    var cameraYawOffsetDegrees: Float = 0.0
    var radialDepthScale: Float = 1.0
    var flipHorizontalTracking: Bool = false
    var parallaxGain: Float = 0.80
    var verticalParallaxGain: Float = 0.80
    var centerLockStrength: Float = 0.0
    var stageDepthOffsetMeters: Float = 0.0
    var lockMirrorBustCenter: Bool = true
    var showExamReticle: Bool = true
    var autoCenterSeated: Bool = true
    var seatedTrimXMeters: Float = 0.0
    var autoHideControls: Bool = true
    var eyeSelection: EyeSelection = .both
    var minCutoffXY: Float = 0.65
    var betaXYPerMm: Float = 0.006
    var minCutoffZ: Float = 0.40
    var betaZPerMm: Float = 0.003
    var predictionEnabled: Bool = false
    var maxPredictionLeadSeconds: Float = 0.018
    var maxPredictionOffsetMeters: Float = 0.006
    var minFloorClearanceMeters: Float = 0.090
    var minWallClearanceMeters: Float = 0.140
    var manualEyeMeters: SIMD3<Float> = SIMD3<Float>(0.0, 0.23, 0.42)
    var preferredMaxFPS: Int = 120
    var showCurvedBandOverlay: Bool = true
    var showPencilTarget: Bool = false
    var twelveDataAPIKey: String = ""

    init() {}

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let d = CalibrationSettings()
        panelScale = try container.decodeIfPresent(Float.self, forKey: .panelScale) ?? d.panelScale
        hingeAngleOffsetDegrees = try container.decodeIfPresent(Float.self, forKey: .hingeAngleOffsetDegrees) ?? d.hingeAngleOffsetDegrees
        creaseModel = try container.decodeIfPresent(CreaseModel.self, forKey: .creaseModel) ?? d.creaseModel
        backWallMode = try container.decodeIfPresent(BackWallMode.self, forKey: .backWallMode) ?? d.backWallMode
        cameraOffsetMeters = try container.decodeIfPresent(SIMD3<Float>.self, forKey: .cameraOffsetMeters) ?? d.cameraOffsetMeters
        cameraPitchOffsetDegrees = try container.decodeIfPresent(Float.self, forKey: .cameraPitchOffsetDegrees) ?? d.cameraPitchOffsetDegrees
        cameraYawOffsetDegrees = try container.decodeIfPresent(Float.self, forKey: .cameraYawOffsetDegrees) ?? d.cameraYawOffsetDegrees
        radialDepthScale = try container.decodeIfPresent(Float.self, forKey: .radialDepthScale) ?? d.radialDepthScale
        flipHorizontalTracking = try container.decodeIfPresent(Bool.self, forKey: .flipHorizontalTracking) ?? d.flipHorizontalTracking
        let decodedParallaxGain = try container.decodeIfPresent(Float.self, forKey: .parallaxGain) ?? d.parallaxGain
        parallaxGain = decodedParallaxGain
        // Inherit decoded horizontal parallaxGain when absent from legacy saved prescriptions.
        verticalParallaxGain = try container.decodeIfPresent(Float.self, forKey: .verticalParallaxGain) ?? decodedParallaxGain
        centerLockStrength = try container.decodeIfPresent(Float.self, forKey: .centerLockStrength) ?? d.centerLockStrength
        stageDepthOffsetMeters = try container.decodeIfPresent(Float.self, forKey: .stageDepthOffsetMeters) ?? d.stageDepthOffsetMeters
        lockMirrorBustCenter = try container.decodeIfPresent(Bool.self, forKey: .lockMirrorBustCenter) ?? d.lockMirrorBustCenter
        showExamReticle = try container.decodeIfPresent(Bool.self, forKey: .showExamReticle) ?? d.showExamReticle
        autoCenterSeated = try container.decodeIfPresent(Bool.self, forKey: .autoCenterSeated) ?? d.autoCenterSeated
        seatedTrimXMeters = try container.decodeIfPresent(Float.self, forKey: .seatedTrimXMeters) ?? d.seatedTrimXMeters
        autoHideControls = try container.decodeIfPresent(Bool.self, forKey: .autoHideControls) ?? d.autoHideControls
        eyeSelection = try container.decodeIfPresent(EyeSelection.self, forKey: .eyeSelection) ?? d.eyeSelection
        minCutoffXY = try container.decodeIfPresent(Float.self, forKey: .minCutoffXY) ?? d.minCutoffXY
        betaXYPerMm = try container.decodeIfPresent(Float.self, forKey: .betaXYPerMm) ?? d.betaXYPerMm
        minCutoffZ = try container.decodeIfPresent(Float.self, forKey: .minCutoffZ) ?? d.minCutoffZ
        betaZPerMm = try container.decodeIfPresent(Float.self, forKey: .betaZPerMm) ?? d.betaZPerMm
        predictionEnabled = try container.decodeIfPresent(Bool.self, forKey: .predictionEnabled) ?? d.predictionEnabled
        maxPredictionLeadSeconds = try container.decodeIfPresent(Float.self, forKey: .maxPredictionLeadSeconds) ?? d.maxPredictionLeadSeconds
        maxPredictionOffsetMeters = try container.decodeIfPresent(Float.self, forKey: .maxPredictionOffsetMeters) ?? d.maxPredictionOffsetMeters
        minFloorClearanceMeters = try container.decodeIfPresent(Float.self, forKey: .minFloorClearanceMeters) ?? d.minFloorClearanceMeters
        minWallClearanceMeters = try container.decodeIfPresent(Float.self, forKey: .minWallClearanceMeters) ?? d.minWallClearanceMeters
        manualEyeMeters = try container.decodeIfPresent(SIMD3<Float>.self, forKey: .manualEyeMeters) ?? d.manualEyeMeters
        preferredMaxFPS = try container.decodeIfPresent(Int.self, forKey: .preferredMaxFPS) ?? d.preferredMaxFPS
        showCurvedBandOverlay = try container.decodeIfPresent(Bool.self, forKey: .showCurvedBandOverlay) ?? d.showCurvedBandOverlay
        showPencilTarget = try container.decodeIfPresent(Bool.self, forKey: .showPencilTarget) ?? d.showPencilTarget
        twelveDataAPIKey = try container.decodeIfPresent(String.self, forKey: .twelveDataAPIKey) ?? d.twelveDataAPIKey
    }

    func exportPrescriptionLine(
        baselineRawCamMm: SIMD3<Float>?,
        winningStageMm: SIMD3<Float>,
        hingeDegrees: Float
    ) -> String {
        let baseStr: String
        if let raw = baselineRawCamMm {
            baseStr = String(format: "(%.1f,%.1f,%.1f)", raw.x, raw.y, raw.z)
        } else {
            baseStr = "nil"
        }
        let offXMm = abs(cameraOffsetMeters.x * 1000.0) < 0.05 ? 0.0 : (cameraOffsetMeters.x * 1000.0)
        let seatedXMm = abs(seatedTrimXMeters * 1000.0) < 0.05 ? 0.0 : (seatedTrimXMeters * 1000.0)
        let depthZMm = abs(stageDepthOffsetMeters * 1000.0) < 0.05 ? 0.0 : (stageDepthOffsetMeters * 1000.0)
        let yawDeg = abs(cameraYawOffsetDegrees) < 0.05 ? 0.0 : cameraYawOffsetDegrees
        let winStr = String(format: "(%.1f,%.1f,%.1f)", winningStageMm.x, winningStageMm.y, winningStageMm.z)
        return String(
            format: "[HoloPrescription] v1 hinge=%.1f flipX=%@ pitch=%.1f offX=%.1f seatedX=%.1f pGain=%.2f pGainY=%.2f cLock=%.2f depthZ=%.1f rDepth=%.2f yaw=%.1f hingeOff=%.1f autoCenter=%@ wall=%@ | baseRaw=%@ -> winStage=%@",
            hingeDegrees,
            flipHorizontalTracking ? "true" : "false",
            cameraPitchOffsetDegrees,
            offXMm,
            seatedXMm,
            parallaxGain,
            verticalParallaxGain,
            centerLockStrength,
            depthZMm,
            radialDepthScale,
            yawDeg,
            hingeAngleOffsetDegrees,
            autoCenterSeated ? "true" : "false",
            backWallMode.rawValue,
            baseStr,
            winStr
        )
    }
}

@MainActor
final class CalibrationStore: ObservableObject {
    static let defaultStorageKey: String = "com.ghostlight.app.calibration.v2"
    static let legacyStorageKey: String = "com.ghostlight.app.calibration.v1"

    private let userDefaults: UserDefaults
    private let storageKey: String

    @Published var settings: CalibrationSettings {
        didSet {
            save()
        }
    }

    init(
        userDefaults: UserDefaults = .standard,
        storageKey: String = CalibrationStore.defaultStorageKey
    ) {
        self.userDefaults = userDefaults
        self.storageKey = storageKey

        if let data = userDefaults.data(forKey: storageKey),
           let decoded = try? JSONDecoder().decode(CalibrationSettings.self, from: data)
        {
            self.settings = decoded
        } else if storageKey == Self.defaultStorageKey,
                  let legacyData = userDefaults.data(forKey: Self.legacyStorageKey),
                  let legacyDecoded = try? JSONDecoder().decode(CalibrationSettings.self, from: legacyData)
        {
            self.settings = Self.migrateLegacyV1Settings(legacyDecoded)
            save()
        } else {
            self.settings = CalibrationSettings()
        }
    }

    /// Migrates `.v1` settings into `.v2`, preserving every user preference and physical calibration
    /// value while upgrading only untouched legacy `v1` filter defaults (`1.2/0.02/0.8/0.01` from base
    /// `main`, or `1.8/0.04/1.0/0.015` from interim `v1` builds) to smooth `v2` defaults.
    static func migrateLegacyV1Settings(_ legacy: CalibrationSettings) -> CalibrationSettings {
        var migrated = legacy
        let matchesBaseV1Filter =
            abs(migrated.minCutoffXY - 1.2) < 1e-4 &&
            abs(migrated.betaXYPerMm - 0.02) < 1e-4 &&
            abs(migrated.minCutoffZ - 0.8) < 1e-4 &&
            abs(migrated.betaZPerMm - 0.01) < 1e-4 &&
            migrated.predictionEnabled == true
        let matchesInterimV1Filter =
            abs(migrated.minCutoffXY - 1.8) < 1e-4 &&
            abs(migrated.betaXYPerMm - 0.04) < 1e-4 &&
            abs(migrated.minCutoffZ - 1.0) < 1e-4 &&
            abs(migrated.betaZPerMm - 0.015) < 1e-4 &&
            migrated.predictionEnabled == true

        if matchesBaseV1Filter || matchesInterimV1Filter {
            let defaults = CalibrationSettings()
            migrated.minCutoffXY = defaults.minCutoffXY
            migrated.betaXYPerMm = defaults.betaXYPerMm
            migrated.minCutoffZ = defaults.minCutoffZ
            migrated.betaZPerMm = defaults.betaZPerMm
            migrated.predictionEnabled = defaults.predictionEnabled
            if abs(migrated.maxPredictionLeadSeconds - 0.045) < 1e-4 || matchesInterimV1Filter {
                migrated.maxPredictionLeadSeconds = defaults.maxPredictionLeadSeconds
            }
            if abs(migrated.maxPredictionOffsetMeters - 0.012) < 1e-4 || matchesInterimV1Filter {
                migrated.maxPredictionOffsetMeters = defaults.maxPredictionOffsetMeters
            }
            if abs(migrated.cameraPitchOffsetDegrees) < 1e-4 {
                migrated.cameraPitchOffsetDegrees = defaults.cameraPitchOffsetDegrees
            }
        }
        return migrated
    }

    func reset() {
        settings = CalibrationSettings()
    }

    private func save() {
        guard let data = try? JSONEncoder().encode(settings) else { return }
        userDefaults.set(data, forKey: storageKey)
    }

    func exportPrescriptionLine(
        baselineRawCamMm: SIMD3<Float>?,
        winningStageMm: SIMD3<Float>,
        hingeDegrees: Float
    ) -> String {
        settings.exportPrescriptionLine(
            baselineRawCamMm: baselineRawCamMm,
            winningStageMm: winningStageMm,
            hingeDegrees: hingeDegrees
        )
    }

    func exportJSON(telemetry: TrackingTelemetry, geometry: FoldedStageGeometry) -> String {
        var sanitizedSettings = settings
        if !sanitizedSettings.twelveDataAPIKey.isEmpty {
            sanitizedSettings.twelveDataAPIKey = "[redacted]"
        }

        let payload = DiagnosticsExportPayload(
            exportedAt: ISO8601DateFormatter().string(from: Date()),
            settings: sanitizedSettings,
            telemetry: DiagnosticsTelemetrySnapshot(telemetry: telemetry),
            geometry: DiagnosticsGeometrySnapshot(
                geometry: geometry,
                effectiveHingeAngleDegrees: geometry.effectiveHingeAngleDegrees(calibration: settings)
            )
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? encoder.encode(payload),
              let json = String(data: data, encoding: .utf8)
        else {
            return "{}"
        }
        return json
    }
}

private struct DiagnosticsExportPayload: Encodable {
    let exportedAt: String
    let settings: CalibrationSettings
    let telemetry: DiagnosticsTelemetrySnapshot
    let geometry: DiagnosticsGeometrySnapshot
}

private struct DiagnosticsTelemetrySnapshot: Encodable {
    let cameraFPS: Double
    let displayFPS: Double
    let poseAgeMs: Double
    let glassLatencyMs: Double
    let p95PoseAgeMs: Double
    let isFaceTracked: Bool
    let activeEyeStageMm: [Float]
    let activeProviderName: String
    let droppedJumpCount: Int
    let trackingBackend: String
    let captureDeviceLabel: String
    let cameraAuthStatus: String
    let arKitSupported: Bool
    let isSessionRunning: Bool
    let rawFrameCount: Int
    let rawFaceCount: Int
    let trackingQuality: String
    let lastError: String
    let rawClockDeltaMs: Double
    let visionOrientationLabel: String
    let rawCameraEyeMm: [Float]

    init(telemetry: TrackingTelemetry) {
        self.cameraFPS = telemetry.cameraFPS
        self.displayFPS = telemetry.displayFPS
        self.poseAgeMs = telemetry.poseAgeMs
        self.glassLatencyMs = telemetry.glassLatencyMs
        self.p95PoseAgeMs = telemetry.p95PoseAgeMs
        self.isFaceTracked = telemetry.isFaceTracked
        self.activeEyeStageMm = [
            telemetry.activeEyeStageMm.x,
            telemetry.activeEyeStageMm.y,
            telemetry.activeEyeStageMm.z,
        ]
        self.activeProviderName = telemetry.activeProviderName
        self.droppedJumpCount = telemetry.droppedJumpCount
        self.trackingBackend = telemetry.trackingBackend
        self.captureDeviceLabel = telemetry.captureDeviceLabel
        self.cameraAuthStatus = telemetry.cameraAuthStatus
        self.arKitSupported = telemetry.arKitSupported
        self.isSessionRunning = telemetry.isSessionRunning
        self.rawFrameCount = telemetry.rawFrameCount
        self.rawFaceCount = telemetry.rawFaceCount
        self.trackingQuality = telemetry.trackingQuality
        self.lastError = telemetry.lastError
        self.rawClockDeltaMs = telemetry.rawClockDeltaMs
        self.visionOrientationLabel = telemetry.visionOrientationLabel
        self.rawCameraEyeMm = [
            telemetry.rawCameraEyeMm.x,
            telemetry.rawCameraEyeMm.y,
            telemetry.rawCameraEyeMm.z,
        ]
    }
}

private struct DiagnosticsGeometrySnapshot: Encodable {
    let hingeAngleDegrees: Float
    let effectiveHingeAngleDegrees: Float
    let panelScale: Float
    let widthMeters: Float
    let wallHeightMeters: Float
    let floorDepthMeters: Float
    let splitFraction: Float
    let curvedBandWidthMeters: Float
    let bendTangentOffsetMeters: Float
    let creaseModel: String
    let backWallMode: String
    let posture: String
    let cameraPatchNormalizedCenter: [Float]?

    init(geometry: FoldedStageGeometry, effectiveHingeAngleDegrees: Float) {
        self.hingeAngleDegrees = geometry.hingeAngleDegrees
        self.effectiveHingeAngleDegrees = effectiveHingeAngleDegrees
        self.panelScale = geometry.panelScale
        self.widthMeters = geometry.widthMeters
        self.wallHeightMeters = geometry.wallHeightMeters
        self.floorDepthMeters = geometry.floorDepthMeters
        self.splitFraction = geometry.splitFraction
        self.curvedBandWidthMeters = geometry.curvedBandWidthMeters
        self.bendTangentOffsetMeters = geometry.bendTangentOffsetMeters
        self.creaseModel = geometry.creaseModel.rawValue
        self.backWallMode = geometry.backWallMode.rawValue
        self.posture = String(describing: geometry.posture)
        if let c = geometry.cameraPatchNormalizedCenter {
            self.cameraPatchNormalizedCenter = [c.x, c.y]
        } else {
            self.cameraPatchNormalizedCenter = nil
        }
    }
}
