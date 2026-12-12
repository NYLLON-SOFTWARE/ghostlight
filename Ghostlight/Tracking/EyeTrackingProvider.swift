import CoreFoundation
import Foundation
import QuartzCore
import simd

/// Live hardware & pipeline diagnostics emitted by camera tracking providers (even before first frame).
struct LiveTrackingDiagnostics: Sendable, Equatable {
    var trackingBackend: String = "Manual"
    var captureDeviceLabel: String = "None"
    var cameraAuthStatus: String = "Unknown"
    var arKitSupported: Bool = false
    var isSessionRunning: Bool = false
    var rawFrameCount: Int = 0
    var rawFaceCount: Int = 0
    var trackingQuality: String = "Idle"
    var lastError: String = ""
    var rawClockDeltaMs: Double = 0
    var visionOrientationLabel: String = ""
    var rawCameraEyeMm: SIMD3<Float> = .zero
}

/// A single timestamped 3D eye viewpoint observation produced by a tracking provider.
struct EyeSample: Sendable {
    /// Eye position in panel-aligned camera meters (`+X` right, `+Y` up, `+Z` toward viewer), if from a camera.
    let cameraSpacePosition: SIMD3<Float>?
    /// Eye position transformed into right-handed stage meters.
    let stageSpacePosition: SIMD3<Float>
    /// Monotonic media timestamp normalized to `CACurrentMediaTime()` seconds.
    let timestamp: CFTimeInterval
    let isTracked: Bool
    let cameraFPS: Double
    let trackingQuality: String
    let providerName: String
    let captureDeviceLabel: String
    let rawFrameCount: Int
    let rawFaceCount: Int
    let rawClockDeltaMs: Double
    let visionOrientationLabel: String
    let lastError: String
    /// Raw unflipped, unscaled panel-aligned camera-space eye meters (allows instant 0 ms lens re-evaluation).
    let rawPanelCameraPosition: SIMD3<Float>?

    init(
        cameraSpacePosition: SIMD3<Float>?,
        stageSpacePosition: SIMD3<Float>,
        timestamp: CFTimeInterval,
        isTracked: Bool,
        cameraFPS: Double,
        trackingQuality: String,
        providerName: String = "ARKit Face",
        captureDeviceLabel: String = "",
        rawFrameCount: Int = 0,
        rawFaceCount: Int = 0,
        rawClockDeltaMs: Double = 0,
        visionOrientationLabel: String = "",
        lastError: String = "",
        rawPanelCameraPosition: SIMD3<Float>? = nil
    ) {
        self.cameraSpacePosition = cameraSpacePosition
        self.stageSpacePosition = stageSpacePosition
        self.timestamp = timestamp
        self.isTracked = isTracked
        self.cameraFPS = cameraFPS
        self.trackingQuality = trackingQuality
        self.providerName = providerName
        self.captureDeviceLabel = captureDeviceLabel
        self.rawFrameCount = rawFrameCount
        self.rawFaceCount = rawFaceCount
        self.rawClockDeltaMs = rawClockDeltaMs
        self.visionOrientationLabel = visionOrientationLabel
        self.lastError = lastError
        self.rawPanelCameraPosition = rawPanelCameraPosition
    }
}

/// Real-time diagnostics and latency telemetry surfaced in the Diagnostics sheet and JSON export.
struct TrackingTelemetry: Sendable, Equatable {
    var cameraFPS: Double = 0
    var displayFPS: Double = 0
    var poseAgeMs: Double = 0
    var glassLatencyMs: Double = 0
    var p95PoseAgeMs: Double = 0
    var isFaceTracked: Bool = false
    var activeEyeStageMm: SIMD3<Float> = .zero
    var activeProviderName: String = "Manual"
    var droppedJumpCount: Int = 0

    // Live hardware & backend diagnostics
    var trackingBackend: String = "Manual"
    var captureDeviceLabel: String = "None"
    var cameraAuthStatus: String = "Unknown"
    var arKitSupported: Bool = false
    var isSessionRunning: Bool = false
    var rawFrameCount: Int = 0
    var rawFaceCount: Int = 0
    var trackingQuality: String = "Idle"
    var lastError: String = ""
    var rawClockDeltaMs: Double = 0
    var visionOrientationLabel: String = ""
    var rawCameraEyeMm: SIMD3<Float> = .zero

    mutating func applyLiveDiagnostics(_ diagnostics: LiveTrackingDiagnostics) {
        trackingBackend = diagnostics.trackingBackend
        captureDeviceLabel = diagnostics.captureDeviceLabel
        cameraAuthStatus = diagnostics.cameraAuthStatus
        arKitSupported = diagnostics.arKitSupported
        isSessionRunning = diagnostics.isSessionRunning
        rawFrameCount = diagnostics.rawFrameCount
        rawFaceCount = diagnostics.rawFaceCount
        trackingQuality = diagnostics.trackingQuality
        lastError = diagnostics.lastError
        rawClockDeltaMs = diagnostics.rawClockDeltaMs
        visionOrientationLabel = diagnostics.visionOrientationLabel
        rawCameraEyeMm = diagnostics.rawCameraEyeMm
    }
}

@MainActor
protocol EyeTrackingProvider: AnyObject {
    var name: String { get }
    var isActive: Bool { get }
    var latestSample: EyeSample? { get }
    func start()
    func stop()
}

/// Manual / tripod viewpoint provider controlled via floor-half orbit/zoom gestures or exact coordinates.
@MainActor
final class ManualEyeProvider: EyeTrackingProvider {
    static let defaultEyeMeters = SIMD3<Float>(0.0, 0.23, 0.42)

    let name: String = "Manual"
    private(set) var isActive: Bool = false
    private(set) var currentEyeMeters: SIMD3<Float>
    private(set) var latestSample: EyeSample?

    init(initialEyeMeters: SIMD3<Float> = SIMD3<Float>(0.0, 0.23, 0.42)) {
        self.currentEyeMeters = initialEyeMeters
        self.latestSample = Self.makeSample(position: initialEyeMeters)
    }

    func start() {
        isActive = true
        latestSample = Self.makeSample(position: currentEyeMeters)
    }

    func stop() {
        isActive = false
    }

    /// Orbits the manual viewpoint around `pivot` using normalized drag deltas (`deltaX`, `deltaY`).
    func orbit(deltaX: Float, deltaY: Float, around pivot: SIMD3<Float>) {
        guard deltaX.isFinite, deltaY.isFinite else { return }
        let offset = currentEyeMeters - pivot
        let radius = max(simd_length(offset), 0.16)
        let currentAzimuth = atan2(offset.x, max(offset.z, 1e-4))
        let currentElevation = asin(min(max(offset.y / radius, -0.98), 0.98))

        let azimuthSensitivity: Float = 2.0
        let elevationSensitivity: Float = 1.6

        let newAzimuth = min(max(currentAzimuth - deltaX * azimuthSensitivity, -1.15), 1.15)
        let newElevation = min(max(currentElevation + deltaY * elevationSensitivity, 0.16), 1.35)

        let cosEl = cos(newElevation)
        let newOffset = SIMD3<Float>(
            radius * cosEl * sin(newAzimuth),
            radius * sin(newElevation),
            radius * cosEl * cos(newAzimuth)
        )
        currentEyeMeters = pivot + newOffset
        latestSample = Self.makeSample(position: currentEyeMeters)
    }

    /// Zooms the manual viewpoint radially toward or away from `pivot`.
    /// `scaleFactor > 1` moves closer (pinch-out); `scaleFactor < 1` moves farther (pinch-in).
    func zoom(scaleFactor: Float, around pivot: SIMD3<Float>) {
        guard scaleFactor.isFinite, scaleFactor > 0.05 else { return }
        let offset = currentEyeMeters - pivot
        let currentRadius = simd_length(offset)
        let direction: SIMD3<Float>
        if currentRadius > 1e-4 {
            direction = offset / currentRadius
        } else {
            direction = simd_normalize(Self.defaultEyeMeters - pivot)
        }

        let targetRadius = min(max(currentRadius / scaleFactor, 0.18), 1.15)
        currentEyeMeters = pivot + direction * targetRadius
        latestSample = Self.makeSample(position: currentEyeMeters)
    }

    func setManualPositionMeters(_ pos: SIMD3<Float>) {
        guard pos.x.isFinite, pos.y.isFinite, pos.z.isFinite else { return }
        currentEyeMeters = pos
        latestSample = Self.makeSample(position: currentEyeMeters)
    }

    func resetToNeutral(geometry: FoldedStageGeometry) {
        let clamped = PanelProjection.clampEyePosition(Self.defaultEyeMeters, geometry: geometry)
        currentEyeMeters = clamped
        latestSample = Self.makeSample(position: currentEyeMeters)
    }

    private static func makeSample(position: SIMD3<Float>) -> EyeSample {
        EyeSample(
            cameraSpacePosition: nil,
            stageSpacePosition: position,
            timestamp: CACurrentMediaTime(),
            isTracked: true,
            cameraFPS: 0.0,
            trackingQuality: "Manual",
            providerName: "Manual",
            captureDeviceLabel: "None"
        )
    }
}
