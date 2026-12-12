import CoreFoundation
import Foundation
import simd

/// 1D One Euro adaptive low-pass filter (Casiez et al., CHI 2012) using actual sample timestamps,
/// paired with a responsive derivative estimator (`velocityCutoff = 6.0` Hz) for low-overshoot prediction.
struct OneEuroFilter1D: Sendable {
    var minCutoff: Float
    var beta: Float
    var dCutoff: Float
    var velocityCutoff: Float

    private(set) var isInitialized: Bool = false
    private(set) var filteredValue: Float = 0.0
    private var lastRawValue: Float = 0.0
    private var lastTimestamp: CFTimeInterval = 0.0
    /// 1 Hz smoothed derivative used for One Euro adaptive cutoff calculation.
    private(set) var smoothedDerivative: Float = 0.0
    /// Responsive derivative (`velocityCutoff = 6.0` Hz) for tangential motion prediction.
    private(set) var responsiveVelocity: Float = 0.0

    init(
        minCutoff: Float = 1.2,
        beta: Float = 0.02,
        dCutoff: Float = 1.0,
        velocityCutoff: Float = 6.0
    ) {
        self.minCutoff = minCutoff
        self.beta = beta
        self.dCutoff = dCutoff
        self.velocityCutoff = velocityCutoff
    }

    mutating func reset() {
        isInitialized = false
        filteredValue = 0.0
        lastRawValue = 0.0
        lastTimestamp = 0.0
        smoothedDerivative = 0.0
        responsiveVelocity = 0.0
    }

    mutating func filter(value: Float, timestamp: CFTimeInterval) -> Float {
        guard value.isFinite else { return filteredValue }

        if !isInitialized {
            isInitialized = true
            filteredValue = value
            lastRawValue = value
            lastTimestamp = timestamp
            smoothedDerivative = 0.0
            responsiveVelocity = 0.0
            return value
        }

        let dt = max(Float(timestamp - lastTimestamp), 1e-3)
        lastTimestamp = timestamp

        // Casiez 2012 adaptive derivative from previous filtered value for One Euro cutoff.
        let dxForCutoff = (value - filteredValue) / dt
        let alphaD = Self.smoothingFactor(dt: dt, cutoff: dCutoff)
        smoothedDerivative = Self.exponentialSmoothing(alpha: alphaD, current: dxForCutoff, previous: smoothedDerivative)

        // Responsive velocity estimator (default 6 Hz) from raw displacement for low-lag prediction.
        let rawVelocity = (value - lastRawValue) / dt
        let alphaVel = Self.smoothingFactor(dt: dt, cutoff: velocityCutoff)
        responsiveVelocity = Self.exponentialSmoothing(alpha: alphaVel, current: rawVelocity, previous: responsiveVelocity)
        lastRawValue = value

        let adaptiveCutoff = max(minCutoff + beta * abs(smoothedDerivative), 1e-4)
        let alphaValue = Self.smoothingFactor(dt: dt, cutoff: adaptiveCutoff)
        filteredValue = Self.exponentialSmoothing(alpha: alphaValue, current: value, previous: filteredValue)
        return filteredValue
    }

    static func smoothingFactor(dt: Float, cutoff: Float) -> Float {
        let safeCutoff = max(cutoff, 1e-4)
        let tau = 1.0 / (2.0 * Float.pi * safeCutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-6))
    }

    private static func exponentialSmoothing(alpha: Float, current: Float, previous: Float) -> Float {
        alpha * current + (1.0 - alpha) * previous
    }
}

/// 3D One Euro filter operating internally in **millimeters** so `minCutoffXY = 1.2`,
/// `betaXYPerMm = 0.02`, `minCutoffZ = 0.8`, `betaZPerMm = 0.01`, `dCutoff = 1.0` Hz
/// preserve exact millimeter-domain tuning while accepting and returning meters.
struct OneEuroFilter3DMillimeters: Sendable {
    private var filterX: OneEuroFilter1D
    private var filterY: OneEuroFilter1D
    private var filterZ: OneEuroFilter1D

    init(
        minCutoffXY: Float = 0.65,
        betaXYPerMm: Float = 0.006,
        minCutoffZ: Float = 0.40,
        betaZPerMm: Float = 0.003,
        dCutoff: Float = 1.0,
        velocityCutoff: Float = 6.0
    ) {
        self.filterX = OneEuroFilter1D(
            minCutoff: minCutoffXY,
            beta: betaXYPerMm,
            dCutoff: dCutoff,
            velocityCutoff: velocityCutoff
        )
        self.filterY = OneEuroFilter1D(
            minCutoff: minCutoffXY,
            beta: betaXYPerMm,
            dCutoff: dCutoff,
            velocityCutoff: velocityCutoff
        )
        self.filterZ = OneEuroFilter1D(
            minCutoff: minCutoffZ,
            beta: betaZPerMm,
            dCutoff: dCutoff,
            velocityCutoff: velocityCutoff
        )
    }

    var isInitialized: Bool {
        filterX.isInitialized && filterY.isInitialized && filterZ.isInitialized
    }

    var filteredPositionMeters: SIMD3<Float> {
        SIMD3<Float>(filterX.filteredValue, filterY.filteredValue, filterZ.filteredValue) * 0.001
    }

    /// Smooth 1.0 Hz velocity estimate in stage meters/second (avoids amplifying frame-to-frame RGB noise).
    var velocityMetersPerSecond: SIMD3<Float> {
        SIMD3<Float>(
            filterX.smoothedDerivative,
            filterY.smoothedDerivative,
            filterZ.smoothedDerivative
        ) * 0.001
    }

    mutating func updateParameters(
        minCutoffXY: Float,
        betaXYPerMm: Float,
        minCutoffZ: Float,
        betaZPerMm: Float
    ) {
        filterX.minCutoff = minCutoffXY
        filterX.beta = betaXYPerMm
        filterY.minCutoff = minCutoffXY
        filterY.beta = betaXYPerMm
        filterZ.minCutoff = minCutoffZ
        filterZ.beta = betaZPerMm
    }

    mutating func reset() {
        filterX.reset()
        filterY.reset()
        filterZ.reset()
    }

    mutating func filter(positionMeters: SIMD3<Float>, timestamp: CFTimeInterval) -> SIMD3<Float> {
        let mm = positionMeters * 1000.0
        let x = filterX.filter(value: mm.x, timestamp: timestamp)
        let y = filterY.filter(value: mm.y, timestamp: timestamp)
        let z = filterZ.filter(value: mm.z, timestamp: timestamp)
        return SIMD3<Float>(x, y, z) * 0.001
    }
}
