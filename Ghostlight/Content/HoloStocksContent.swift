import Combine
import Foundation
import Metal
import UIKit
import simd

/// Compact freestanding 58 mm-wide, 73 mm-tall architectural 3D Stock Monolith planted right near the Duo crease
/// (`pivot ≈ (0, 0, 21 mm)`) so peaks project heroically ~78–85% up the upright panel, cast crisp shadows
/// onto both dotted planes, and continuously spin 360° on the turntable.
@MainActor
final class HoloStocksContent: ObservableObject, StageContent {
    let id: String = "holo-stocks"
    let title: String = "Holo Stocks"
    let rootNode: StageNode = StageNode(name: "HoloStocksRoot", castsShadow: false, receivesReflection: false)

    // Published interactive scrubbing & presentation state
    @Published private(set) var scrubbedBar: OHLCVBar?
    @Published private(set) var scrubbedSymbol: String = "NVDA"
    @Published var compareMode: Bool = false {
        didSet {
            if compareMode != oldValue {
                needsFullRebuild = true
                if compareMode {
                    refreshCompareLayoutCache()
                }
                if isScrubbingActive || scrubbedBar != nil {
                    updateScrubVisualsAndReadout(normalizedX: scrubNormalizedX)
                }
            }
        }
    }
    @Published var showCandlesticks: Bool = false {
        didSet {
            if showCandlesticks != oldValue {
                needsFullRebuild = true
            }
        }
    }

    /// Enabled automatically in Live tracking mode, or toggled explicitly in Manual mode.
    var isScrubbingAllowed: Bool = true
    var onScrubBarChanged: ((OHLCVBar?) -> Void)?

    /// Interactive zoom (`0.55...1.45`) and 360° turntable angle (radians) driven by edge chrome.
    var stageScale: Float = 1.0
    var turntableAngle: Float = 0.0

    private(set) var glowCenterStageXZ: SIMD2<Float> = SIMD2<Float>(0, 0.0320)
    var glowRadiusMeters: Float { 0.048 * min(max(stageScale, 0.55), 1.45) }
    private(set) var accentColor: SIMD3<Float> = SIMD3<Float>(0.13, 0.39, 1.0)

    // Data state
    private var primarySeries: MarketSeries
    private var compareSeries: [MarketSeries] = []

    // Smooth 120 Hz morph state (64 resampled canonical ribbon slots)
    private let ribbonSampleCount: Int = 64
    private var prevNormalizedHeights: [Float]
    private var targetNormalizedHeights: [Float]
    private var currentNormalizedHeights: [Float]
    private var morphElapsed: Float = 0.35
    private let morphDuration: Float = 0.35

    // Stage geometry & Metal cache
    private var cachedDevice: MTLDevice?
    private var cachedEnvelope: SafeStageEnvelope?
    private var cachedStageGeometry: FoldedStageGeometry = FoldedStageGeometry()
    private var needsFullRebuild: Bool = true
    private var needsRibbonRebuild: Bool = true
    private let headerBillboardY: Float = 0.077
    private var lastAppliedRailZ: Float = .nan
    private var lastAppliedHeaderZ: Float = .nan

    // Interactive floor-glass scrubbing state
    private var isScrubbingActive: Bool = false
    private var scrubNormalizedX: Float = 0.5
    private var scrubLingerRemaining: Float = 0

    // Cached Compare-mode lane Y heights (percentage-mapped) & local Z depths
    private var cachedCompareLaneYHeights: [[Float]] = []
    private let compareLaneLocalDepths: [Float] = [-0.009, 0.000, 0.009]
    private var cachedComparePrimaryLaneIndex: Int = 0

    // Compact freestanding 48 mm chart / 52 mm × 26 mm pedestal × 73 mm H Stock Monolith
    // whose full rotated XZ bounding radius stays strictly clear of the crease (z >= +2.5 mm)
    // across every angle 0°...360° and every stageScale ∈ [0.55, 1.45].
    private static let baseBoundingRadiusXZ: Float = 0.0295
    private var stagePivotZ: Float = 0.0320
    private var xMin: Float = -0.024
    private var xMax: Float = 0.024
    private let pedestalHeight: Float = 0.0060
    private let yChartMin: Float = 0.0140
    private let yChartMax: Float = 0.0730
    private let monolithCenterLocalZ: Float = -0.0040
    private let zRailsBase: Float = 0.010

    var currentComparePrimaryLaneYHeights: [Float] {
        guard !cachedCompareLaneYHeights.isEmpty else { return [] }
        let idx = min(max(cachedComparePrimaryLaneIndex, 0), cachedCompareLaneYHeights.count - 1)
        return cachedCompareLaneYHeights[idx]
    }

    var currentComparePrimaryLaneZ: Float {
        let idx = min(max(cachedComparePrimaryLaneIndex, 0), compareLaneLocalDepths.count - 1)
        return stagePivotZ + compareLaneLocalDepths[idx]
    }

    var scrubBeadStagePosition: SIMD3<Float> {
        let world = turntableNode.localTransform * scrubBeadNode.localTransform
        let col = world.columns.3
        return SIMD3<Float>(col.x, col.y, col.z)
    }

    var headerBillboardStagePosition: SIMD3<Float> {
        let col = headerBillboardNode.localTransform.columns.3
        return SIMD3<Float>(col.x, col.y, col.z)
    }

    var backRailsStageZ: Float {
        backRailsNode.localTransform.columns.3.z
    }

    var backRailsTopStagePosition: SIMD3<Float> {
        SIMD3<Float>(0.0, yChartMax, backRailsStageZ)
    }

    var cachedHeaderMesh: StageMesh? { headerBillboardNode.mesh }
    var cachedBackRailsMesh: StageMesh? { backRailsNode.mesh }
    var cachedPrimaryRibbonMesh: StageMesh? { primaryRibbonNode.mesh }

    static func wallSurfaceZ(on panel: PanelQuad, atY y: Float) -> Float {
        let upY = max(panel.up.y, 0.25)
        let s = max(0, (y - panel.pa.y) / upY)
        return panel.pa.z + s * panel.up.z
    }

    /// Computes a Z coordinate guaranteed to sit at least `marginMeters` in front of both the physical
    /// upright wall panel and the virtual back wall at height `y`.
    static func safeFrontZ(
        baseZ: Float,
        atY y: Float,
        geometry: FoldedStageGeometry,
        marginMeters: Float = 0.006
    ) -> Float {
        let physZ = wallSurfaceZ(on: geometry.wallPanel, atY: y)
        let virtZ = wallSurfaceZ(on: geometry.virtualBackWallPanel, atY: y)
        return max(baseZ, max(physZ, virtZ) + marginMeters)
    }

    // Scene Graph Nodes
    // Turntable pivot root holds the entire 3D pedestal + monolith + candles + compare mountain ranges
    private let turntableNode = StageNode(name: "StocksTurntablePivot", castsShadow: false, receivesReflection: false)
    private let pedestalNode = StageNode(name: "ArchitecturalPedestal", castsShadow: true, receivesReflection: true, passTag: .opaque)
    private let monolithColumnsNode = StageNode(name: "MonolithColumns", castsShadow: true, receivesReflection: true, passTag: .opaque)
    private let primaryRibbonNode = StageNode(name: "PrimaryPriceCrestRibbon", castsShadow: true, receivesReflection: true, passTag: .opaque)
    private let primaryCurtainNode = StageNode(name: "PrimaryAreaCurtain", castsShadow: false, receivesReflection: false, passTag: .translucent)
    private let foregroundBarsNode = StageNode(name: "ForegroundVolumeOrCandles", castsShadow: true, receivesReflection: true, passTag: .opaque)
    private let candlesSecondaryVolumeNode = StageNode(name: "CandlesFloorVolume", castsShadow: true, receivesReflection: true, passTag: .opaque)

    private let compareGroupNode = StageNode(name: "CompareDepthLanes", isVisible: false, castsShadow: false, receivesReflection: false)
    private let compareBaselineNode = StageNode(name: "CompareZeroBaseline", castsShadow: false, receivesReflection: false, passTag: .wireframe)
    private var compareLaneMonolithNodes: [StageNode] = []
    private var compareLaneRibbonNodes: [StageNode] = []
    private var compareLaneBeaconNodes: [StageNode] = []
    private var compareLaneEndPoints: [SIMD3<Float>] = []

    private let beaconOrbNode = StageNode(name: "QuoteBeaconOrb", castsShadow: false, receivesReflection: false, passTag: .opaque)
    private let beaconDropLineNode = StageNode(name: "QuoteBeaconDrop", castsShadow: false, receivesReflection: false, passTag: .wireframe)

    private let scrubRootNode = StageNode(name: "ScrubLaserRoot", isVisible: false, castsShadow: false, receivesReflection: false)
    private let scrubPlaneNode = StageNode(name: "ScrubLaserPlane", castsShadow: false, receivesReflection: false, passTag: .translucent)
    private let scrubFrameNode = StageNode(name: "ScrubLaserEdges", castsShadow: false, receivesReflection: false, passTag: .wireframe)
    private let scrubBeadNode = StageNode(name: "ScrubBeadOrb", castsShadow: false, receivesReflection: false, passTag: .opaque)

    private let highPeakBillboardNode = StageNode(name: "HighPeakBillboard", castsShadow: false, receivesReflection: false, passTag: .billboard)
    private let lowPeakBillboardNode = StageNode(name: "LowPeakBillboard", castsShadow: false, receivesReflection: false, passTag: .billboard)
    private let peakHairlinesNode = StageNode(name: "PeakHairlines", castsShadow: false, receivesReflection: false, passTag: .wireframe)

    // Stage-fixed framing nodes (never spin with turntable, stay cleanly clear of wall panel)
    private let backRailsNode = StageNode(name: "BackPriceRails", castsShadow: false, receivesReflection: false, passTag: .wireframe)
    private let headerBillboardNode = StageNode(name: "HeaderBillboard", castsShadow: false, receivesReflection: false, passTag: .billboard)
    private let motesNode = StageNode(name: "StocksDepthMotes", castsShadow: false, receivesReflection: false, passTag: .mote)

    init(initialSeries: MarketSeries) {
        self.primarySeries = initialSeries
        self.scrubbedSymbol = initialSeries.symbol
        let initialNorm = Self.resampleNormalizedHeights(bars: initialSeries.bars, count: ribbonSampleCount)
        self.prevNormalizedHeights = initialNorm
        self.targetNormalizedHeights = initialNorm
        self.currentNormalizedHeights = initialNorm

        for lane in 0..<3 {
            let mNode = StageNode(name: "CompareMonolith_\(lane)", castsShadow: true, receivesReflection: true, passTag: .opaque)
            let rNode = StageNode(name: "CompareRibbon_\(lane)", castsShadow: true, receivesReflection: true, passTag: .opaque)
            let bNode = StageNode(name: "CompareBeacon_\(lane)", castsShadow: false, receivesReflection: false, passTag: .opaque)
            compareLaneMonolithNodes.append(mNode)
            compareLaneRibbonNodes.append(rNode)
            compareLaneBeaconNodes.append(bNode)
        }
        compareGroupNode.children = [compareBaselineNode] + compareLaneMonolithNodes + compareLaneRibbonNodes + compareLaneBeaconNodes
        scrubRootNode.children = [scrubPlaneNode, scrubFrameNode, scrubBeadNode]

        turntableNode.children = [
            pedestalNode,
            monolithColumnsNode,
            primaryRibbonNode,
            primaryCurtainNode,
            foregroundBarsNode,
            candlesSecondaryVolumeNode,
            compareGroupNode,
            beaconOrbNode,
            beaconDropLineNode,
            scrubRootNode,
            peakHairlinesNode,
            highPeakBillboardNode,
            lowPeakBillboardNode
        ]
        turntableNode.localTransform = Self.translationMatrix(SIMD3<Float>(0, 0, stagePivotZ))

        rootNode.children = [
            backRailsNode,
            turntableNode,
            headerBillboardNode,
            motesNode
        ]

        updateAccentColor()
    }

    // MARK: - Data Updates

    func setPrimarySeries(_ series: MarketSeries, animated: Bool = true) {
        let sameIdentity = (series.symbol == primarySeries.symbol && series.timeframe == primarySeries.timeframe)
        self.primarySeries = series
        self.scrubbedSymbol = series.symbol

        let nextTargets = Self.resampleNormalizedHeights(bars: series.bars, count: ribbonSampleCount)
        if animated && !sameIdentity {
            prevNormalizedHeights = currentNormalizedHeights
            targetNormalizedHeights = nextTargets
            morphElapsed = 0
        } else if animated {
            prevNormalizedHeights = currentNormalizedHeights
            targetNormalizedHeights = nextTargets
            morphElapsed = morphDuration * 0.45
        } else {
            prevNormalizedHeights = nextTargets
            targetNormalizedHeights = nextTargets
            currentNormalizedHeights = nextTargets
            morphElapsed = morphDuration
        }

        updateAccentColor()
        needsFullRebuild = true
        needsRibbonRebuild = true
        if compareMode {
            refreshCompareLayoutCache()
        }
        if !sameIdentity {
            clearScrubImmediately()
        } else if isScrubbingActive || scrubbedBar != nil {
            updateScrubVisualsAndReadout(normalizedX: scrubNormalizedX)
        }
    }

    func setCompareSeries(_ list: [MarketSeries]) {
        self.compareSeries = Array(list.prefix(3))
        refreshCompareLayoutCache()
        if compareMode {
            needsFullRebuild = true
            if isScrubbingActive || scrubbedBar != nil {
                updateScrubVisualsAndReadout(normalizedX: scrubNormalizedX)
            }
        }
    }

    func clearScrubImmediately() {
        isScrubbingActive = false
        scrubLingerRemaining = 0
        scrubRootNode.isVisible = false
        if scrubbedBar != nil {
            scrubbedBar = nil
            onScrubBarChanged?(nil)
        }
    }

    // MARK: - StageContent Protocol

    func rebuildGeometryIfNeeded(device: MTLDevice, geometry: FoldedStageGeometry) {
        cachedDevice = device
        let envelope = SafeStageEnvelope.stageWide(for: geometry)

        let wallChanged = abs(cachedStageGeometry.hingeAngleRadians - geometry.hingeAngleRadians) > 1e-4
            || cachedStageGeometry.backWallMode != geometry.backWallMode
            || cachedStageGeometry.creaseModel != geometry.creaseModel
        cachedStageGeometry = geometry

        if cachedEnvelope != envelope {
            cachedEnvelope = envelope
            applyEnvelopeBounds(envelope, geometry: geometry)
            needsFullRebuild = true
            needsRibbonRebuild = true
        }

        if motesNode.mesh == nil {
            motesNode.mesh = ProceduralPrimitives.makeMotes(device: device, count: 60, seed: 2026)
        }

        if scrubPlaneNode.mesh == nil {
            buildScrubLaserGeometry(device: device)
        }

        if needsFullRebuild {
            rebuildStaticStageGeometry(device: device)
            needsFullRebuild = false
            updateWallClearanceTransforms(geometry: geometry)
        } else if wallChanged {
            updateWallClearanceTransforms(geometry: geometry)
        }

        if needsRibbonRebuild {
            rebuildPrimaryRibbonAndCurtain(device: device)
            needsRibbonRebuild = false
        }

        applyTurntableTransform(floorDepth: geometry.floorDepthMeters)
    }

    /// Lightweight transform-only update keeping `backRailsNode` and `headerBillboardNode` strictly
    /// in front of the physical/virtual wall as the hinge moves without rebuilding meshes or textures.
    private func updateWallClearanceTransforms(geometry: FoldedStageGeometry) {
        let railZ = Self.safeFrontZ(baseZ: zRailsBase, atY: yChartMax, geometry: geometry)
        if !lastAppliedRailZ.isFinite || abs(railZ - lastAppliedRailZ) > 1e-6 {
            lastAppliedRailZ = railZ
            backRailsNode.localTransform = Self.translationMatrix(SIMD3<Float>(0, 0, railZ))
        }

        let headerZ = Self.safeFrontZ(baseZ: zRailsBase + 0.002, atY: headerBillboardY + 0.0054, geometry: geometry)
        if !lastAppliedHeaderZ.isFinite || abs(headerZ - lastAppliedHeaderZ) > 1e-6 {
            lastAppliedHeaderZ = headerZ
            headerBillboardNode.localTransform = Self.translationMatrix(SIMD3<Float>(0.0, headerBillboardY, headerZ))
        }
    }

    func update(
        time: Float,
        dt: Float,
        geometry: FoldedStageGeometry,
        calibration: CalibrationSettings,
        look: StageLook
    ) {
        _ = calibration
        let clampedDt = min(max(dt, 0), 0.05)

        // Apply live 360° turntable rotation & crease-safe zoom around the floor pedestal pivot
        applyTurntableTransform(floorDepth: geometry.floorDepthMeters)

        // Show subtle energy curtain primarily in `.hologram` look; keep `.solid` monolith razor-crisp
        primaryCurtainNode.isVisible = (!compareMode && look == .hologram)
        motesNode.isVisible = (look == .hologram)

        // Advance smooth 120 Hz ticker/timeframe morph interpolation
        if morphElapsed < morphDuration {
            morphElapsed = min(morphDuration, morphElapsed + clampedDt)
            let t = morphElapsed / max(morphDuration, 1e-4)
            let eased = 1.0 - pow(1.0 - t, 3.0)
            for i in 0..<ribbonSampleCount {
                currentNormalizedHeights[i] = prevNormalizedHeights[i] + (targetNormalizedHeights[i] - prevNormalizedHeights[i]) * eased
            }
            if let device = cachedDevice, !compareMode {
                rebuildPrimaryRibbonAndCurtain(device: device)
                if !showCandlesticks {
                    buildMonolithColumnsMesh(device: device)
                }
            }
        }

        // Subtle live pulsing quote beacon orb + deterministic micro-tick breathing
        let beaconPulse = 1.0 + 0.16 * sin(time * 3.8)
        let microTickY = sin(time * 1.45) * 0.00045 + sin(time * 3.1 + 0.8) * 0.00020

        if compareMode {
            beaconOrbNode.isVisible = false
            beaconDropLineNode.isVisible = false
            for idx in 0..<min(compareLaneBeaconNodes.count, compareLaneEndPoints.count) {
                let p = compareLaneEndPoints[idx]
                let lanePulse = 1.0 + 0.15 * sin(time * 3.6 + Float(idx) * 1.1)
                let pos = SIMD3<Float>(p.x, p.y + microTickY * 0.7, p.z)
                compareLaneBeaconNodes[idx].localTransform = Self.translationMatrix(pos) * Self.scaleMatrix(SIMD3<Float>(repeating: lanePulse))
            }
        } else {
            beaconOrbNode.isVisible = true
            beaconDropLineNode.isVisible = true
            let lastY = yForNormalized(currentNormalizedHeights.last ?? 0.5)
            let orbPos = SIMD3<Float>(xMax, lastY + 0.0022 + microTickY, monolithCenterLocalZ)
            beaconOrbNode.localTransform = Self.translationMatrix(orbPos) * Self.scaleMatrix(SIMD3<Float>(repeating: beaconPulse))
        }

        glowCenterStageXZ = SIMD2<Float>(0, min(geometry.floorDepthMeters * 0.56, stagePivotZ))

        // Auto-hide scrub laser plane cleanly after finger lifts & linger window expires
        if !isScrubbingActive && scrubLingerRemaining > 0 {
            scrubLingerRemaining -= clampedDt
            if scrubLingerRemaining <= 0 {
                clearScrubImmediately()
            }
        }
    }

    func handleFloorDrag(_ context: StageInteractionContext) -> Bool {
        guard isScrubbingAllowed else { return false }

        switch context.phase {
        case .began, .changed:
            isScrubbingActive = true
            scrubLingerRemaining = 2.4
            let u = min(max((context.normalizedFloorPoint.x - 0.10) / 0.80, 0.0), 1.0)
            scrubNormalizedX = u
            updateScrubVisualsAndReadout(normalizedX: u)
            return true
        case .ended:
            isScrubbingActive = false
            scrubLingerRemaining = 2.4
            return true
        }
    }

    // MARK: - Envelope & Palette

    private func applyEnvelopeBounds(_ envelope: SafeStageEnvelope, geometry: FoldedStageGeometry) {
        let halfW = min(envelope.size.x * 0.30, 0.024) // compact 48 mm chart / 52 mm pedestal (R_1x <= 29.5 mm)
        xMin = -halfW
        xMax = halfW
        applyTurntableTransform(floorDepth: geometry.floorDepthMeters)
    }

    private func applyTurntableTransform(floorDepth: Float) {
        let clampedScale = min(max(stageScale, 0.55), 1.45)
        let clearanceMargin: Float = 0.0025
        let maxSafeRadius = max(0.018, (floorDepth - clearanceMargin * 2.0) * 0.5)
        let maxXZScale = max(0.55, maxSafeRadius / Self.baseBoundingRadiusXZ)
        let xzScale = min(clampedScale, maxXZScale)
        let scaledRadius = Self.baseBoundingRadiusXZ * xzScale
        let minSafePivotZ = scaledRadius + clearanceMargin
        let maxSafePivotZ = max(minSafePivotZ, floorDepth - scaledRadius - clearanceMargin)
        stagePivotZ = min(max(0.022, minSafePivotZ), maxSafePivotZ)

        turntableNode.localTransform = Self.translationMatrix(SIMD3<Float>(0, 0, stagePivotZ))
            * Self.rotationYMatrix(turntableAngle)
            * Self.scaleMatrix(SIMD3<Float>(xzScale, clampedScale, xzScale))
    }

    private func updateAccentColor() {
        if compareMode {
            accentColor = SIMD3<Float>(0.13, 0.39, 1.0)
        } else if primarySeries.isPositive {
            accentColor = SIMD3<Float>(0.06, 0.85, 0.55)
        } else {
            accentColor = SIMD3<Float>(1.0, 0.27, 0.34)
        }
    }

    private func primaryColors() -> (body: SIMD4<Float>, crest: SIMD4<Float>, tint: SIMD3<Float>, uiColor: UIColor) {
        if primarySeries.isPositive {
            return (
                body: SIMD4<Float>(0.13, 0.39, 1.00, 1.0),    // vivid electric cobalt-blue (#2264FF)
                crest: SIMD4<Float>(0.06, 0.85, 0.55, 1.0),   // crisp emerald (#0FD88B)
                tint: SIMD3<Float>(0.13, 0.52, 1.00),
                uiColor: UIColor(red: 0.06, green: 0.85, blue: 0.55, alpha: 1.0)
            )
        } else {
            return (
                body: SIMD4<Float>(1.00, 0.27, 0.34, 1.0),    // crisp crimson (#FF4557, never pastel pink)
                crest: SIMD4<Float>(1.00, 0.48, 0.24, 1.0),   // fiery amber-crimson crest
                tint: SIMD3<Float>(1.00, 0.27, 0.34),
                uiColor: UIColor(red: 1.00, green: 0.27, blue: 0.34, alpha: 1.0)
            )
        }
    }

    private func yForNormalized(_ norm: Float) -> Float {
        yChartMin + min(max(norm, 0), 1) * (yChartMax - yChartMin)
    }

    private func xForFraction(_ u: Float) -> Float {
        xMin + min(max(u, 0), 1) * (xMax - xMin)
    }

    // MARK: - Scene Builders

    private func rebuildStaticStageGeometry(device: MTLDevice) {
        buildBackRails(device: device)
        buildArchitecturalPedestal(device: device)

        if compareMode {
            monolithColumnsNode.isVisible = false
            primaryRibbonNode.isVisible = false
            primaryCurtainNode.isVisible = false
            foregroundBarsNode.isVisible = false
            candlesSecondaryVolumeNode.isVisible = false
            highPeakBillboardNode.isVisible = false
            lowPeakBillboardNode.isVisible = false
            peakHairlinesNode.isVisible = false
            compareGroupNode.isVisible = true

            buildCompareModeLanes(device: device)
            buildCompareHeaderBillboard(device: device)
        } else {
            compareGroupNode.isVisible = false
            highPeakBillboardNode.isVisible = true
            lowPeakBillboardNode.isVisible = true
            peakHairlinesNode.isVisible = true

            if showCandlesticks {
                monolithColumnsNode.isVisible = false
                primaryRibbonNode.isVisible = false
                foregroundBarsNode.isVisible = true
                candlesSecondaryVolumeNode.isVisible = true
                buildCandlestickMesh(device: device)
                buildVolumeBarsMesh(device: device, targetNode: candlesSecondaryVolumeNode, maxHeight: 0.0082)
            } else {
                // Heroic 62 mm-tall solid 3D ceramic+color Monolith columns + glowing crest ribbon + front volume step
                monolithColumnsNode.isVisible = true
                primaryRibbonNode.isVisible = true
                foregroundBarsNode.isVisible = true
                candlesSecondaryVolumeNode.isVisible = false
                buildMonolithColumnsMesh(device: device)
                buildVolumeBarsMesh(device: device, targetNode: foregroundBarsNode, maxHeight: 0.0095)
            }

            buildQuoteBeaconGeometry(device: device)
            buildSingleHeaderAndPeakBillboards(device: device)
        }
    }

    /// Bright satin ceramic-white beveled architectural plinth (`80 × 6.5 × 34 mm`) planted solidly at `y = 0`
    /// with a dark anodized graphite chamfer band and luminous front accent inlay.
    private func buildArchitecturalPedestal(device: MTLDevice) {
        var vertices: [StageVertex] = []
        var indices: [UInt32] = []
        vertices.reserveCapacity(120)
        indices.reserveCapacity(180)

        let palette = primaryColors()
        let ceramicFront = SIMD4<Float>(0.95, 0.96, 0.98, 1.0)
        let ceramicSide = SIMD4<Float>(0.78, 0.82, 0.88, 1.0)
        let ceramicTop = SIMD4<Float>(0.99, 0.99, 1.00, 1.0)

        let graphiteFront = SIMD4<Float>(0.15, 0.18, 0.24, 1.0)
        let graphiteSide = SIMD4<Float>(0.10, 0.13, 0.18, 1.0)
        let graphiteTop = SIMD4<Float>(0.22, 0.26, 0.33, 1.0)

        let plinthW = (xMax - xMin) + 0.004 // 52 mm freestanding ceramic-white beveled pedestal
        let plinthD: Float = 0.026          // compact 26 mm depth -> full 360° rotated radius <= 29.1 mm

        // Lower ceramic base slab (planted strictly on y = 0 -> 3.6 mm)
        Self.appendSculptedBox(
            center: SIMD3<Float>(0, 0.0018, 0),
            size: SIMD3<Float>(plinthW, 0.0036, plinthD),
            frontColor: ceramicFront,
            sideColor: ceramicSide,
            topColor: ceramicTop,
            vertices: &vertices,
            indices: &indices
        )

        // Recessed dark graphite shadow groove (3.6 -> 4.9 mm)
        Self.appendSculptedBox(
            center: SIMD3<Float>(0, 0.00425, 0),
            size: SIMD3<Float>(plinthW - 0.0028, 0.0013, plinthD - 0.0028),
            frontColor: graphiteFront,
            sideColor: graphiteSide,
            topColor: graphiteTop,
            vertices: &vertices,
            indices: &indices
        )

        // Upper satin white stage deck (4.9 -> 6.0 mm)
        Self.appendSculptedBox(
            center: SIMD3<Float>(0, 0.00545, 0),
            size: SIMD3<Float>(plinthW - 0.0014, 0.0011, plinthD - 0.0014),
            frontColor: ceramicFront,
            sideColor: ceramicSide,
            topColor: ceramicTop,
            vertices: &vertices,
            indices: &indices
        )

        // Vivid front & back cobalt/emerald/crimson LED accent edge strips embedded in the groove
        let stripCol = palette.body
        Self.appendSculptedBox(
            center: SIMD3<Float>(0, 0.00425, (plinthD - 0.0022) * 0.5),
            size: SIMD3<Float>(plinthW - 0.0045, 0.0010, 0.0014),
            frontColor: stripCol,
            sideColor: palette.crest,
            topColor: stripCol,
            vertices: &vertices,
            indices: &indices
        )
        Self.appendSculptedBox(
            center: SIMD3<Float>(0, 0.00425, -(plinthD - 0.0022) * 0.5),
            size: SIMD3<Float>(plinthW - 0.0045, 0.0010, 0.0014),
            frontColor: stripCol,
            sideColor: palette.crest,
            topColor: stripCol,
            vertices: &vertices,
            indices: &indices
        )

        var mat = StageMaterial()
        mat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        mat.metallic = 0.14
        mat.roughness = 0.28
        mat.usesVertexColor = true
        mat.hologramTint = palette.tint

        pedestalNode.mesh = ProceduralPrimitives.makeMesh(
            device: device,
            vertices: vertices,
            indices: indices,
            primitiveType: .triangle,
            material: mat
        )
    }

    /// Builds 22 chunky, separated, 18 mm-deep solid 3D architectural columns seated closer to the crease
    /// (`z_world = 14...32 mm`) and towering up to `68 mm` tall so desk-angle sightlines climb 70–82% up the wall.
    private func buildMonolithColumnsMesh(device: MTLDevice) {
        let columnCount = 22
        let spanX = xMax - xMin
        let slotW = spanX / Float(columnCount)
        let colW = max(0.0015, slotW * 0.76)
        let colD: Float = 0.0150

        let palette = primaryColors()
        let ceramicFront = SIMD4<Float>(0.95, 0.97, 0.99, 1.0)
        let ceramicSide = SIMD4<Float>(0.70, 0.76, 0.85, 1.0)
        let ceramicTop = SIMD4<Float>(0.99, 0.99, 1.00, 1.0)

        let crownFront = palette.body
        let crownSide = SIMD4<Float>(palette.body.x * 0.68, palette.body.y * 0.70, palette.body.z * 0.78, 1.0)
        let crownTop = palette.crest

        var vertices: [StageVertex] = []
        var indices: [UInt32] = []
        vertices.reserveCapacity(columnCount * 48)
        indices.reserveCapacity(columnCount * 72)

        for i in 0..<columnCount {
            let u = (Float(i) + 0.5) / Float(columnCount)
            let sampleF = u * Float(ribbonSampleCount - 1)
            let idx0 = min(ribbonSampleCount - 1, max(0, Int(floor(sampleF))))
            let idx1 = min(ribbonSampleCount - 1, idx0 + 1)
            let frac = sampleF - Float(idx0)
            let normH = currentNormalizedHeights[idx0] + (currentNormalizedHeights[idx1] - currentNormalizedHeights[idx0]) * frac

            let topY = max(pedestalHeight + 0.008, yForNormalized(normH) - 0.0010)
            let totalH = topY - pedestalHeight
            let crownH = min(max(totalH * 0.30, 0.0048), totalH * 0.58)
            let bodyH = max(0.002, totalH - crownH)

            let cx = xMin + (Float(i) + 0.5) * slotW

            // Lower satin ceramic-white solid pillar
            Self.appendSculptedBox(
                center: SIMD3<Float>(cx, pedestalHeight + bodyH * 0.5, monolithCenterLocalZ),
                size: SIMD3<Float>(colW, bodyH, colD),
                frontColor: ceramicFront,
                sideColor: ceramicSide,
                topColor: ceramicTop,
                vertices: &vertices,
                indices: &indices
            )

            // Upper vivid electric cobalt-blue or crisp crimson beveled crown block
            Self.appendSculptedBox(
                center: SIMD3<Float>(cx, pedestalHeight + bodyH + crownH * 0.5, monolithCenterLocalZ),
                size: SIMD3<Float>(colW * 1.04, crownH, colD + 0.0006),
                frontColor: crownFront,
                sideColor: crownSide,
                topColor: crownTop,
                vertices: &vertices,
                indices: &indices
            )
        }

        var mat = StageMaterial()
        mat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        mat.metallic = 0.16
        mat.roughness = 0.24
        mat.usesVertexColor = true
        mat.hologramTint = palette.tint

        monolithColumnsNode.mesh = ProceduralPrimitives.makeMesh(
            device: device,
            vertices: vertices,
            indices: indices,
            primitiveType: .triangle,
            material: mat
        )
    }

    private func buildBackRails(device: MTLDevice) {
        let yLow = yChartMin
        let yMid = (yChartMin + yChartMax) * 0.5
        let yHigh = yChartMax

        let railColor = SIMD4<Float>(0.42, 0.66, 0.84, 0.38)
        let midColor = SIMD4<Float>(0.34, 0.78, 0.94, 0.28)
        let postColor = SIMD4<Float>(0.36, 0.56, 0.74, 0.30)

        // Built in local z = 0; world Z clearance is applied cheaply via `backRailsNode.localTransform`.
        var segments: [(SIMD3<Float>, SIMD3<Float>, SIMD4<Float>)] = [
            (SIMD3<Float>(xMin - 0.003, yLow, 0), SIMD3<Float>(xMax + 0.003, yLow, 0), railColor),
            (SIMD3<Float>(xMin - 0.003, yMid, 0), SIMD3<Float>(xMax + 0.003, yMid, 0), midColor),
            (SIMD3<Float>(xMin - 0.003, yHigh, 0), SIMD3<Float>(xMax + 0.003, yHigh, 0), railColor),
            (SIMD3<Float>(xMin - 0.003, yLow, 0), SIMD3<Float>(xMin - 0.003, yHigh, 0), postColor),
            (SIMD3<Float>(xMax + 0.003, yLow, 0), SIMD3<Float>(xMax + 0.003, yHigh, 0), postColor)
        ]

        for q in 1...3 {
            let x = xForFraction(Float(q) / 4.0)
            segments.append((
                SIMD3<Float>(x, yLow - 0.0014, 0),
                SIMD3<Float>(x, yLow + 0.0014, 0),
                midColor
            ))
        }

        backRailsNode.mesh = ProceduralPrimitives.makeWireframeLines(device: device, segments: segments, unlit: true)
        lastAppliedRailZ = .nan
    }

    private func rebuildPrimaryRibbonAndCurtain(device: MTLDevice) {
        guard !compareMode else { return }

        var points: [SIMD3<Float>] = []
        points.reserveCapacity(ribbonSampleCount)
        for i in 0..<ribbonSampleCount {
            let u = Float(i) / Float(max(1, ribbonSampleCount - 1))
            let x = xForFraction(u)
            let y = yForNormalized(currentNormalizedHeights[i]) + 0.0014
            points.append(SIMD3<Float>(x, y, monolithCenterLocalZ))
        }

        let palette = primaryColors()
        var ribbonMat = StageMaterial()
        ribbonMat.metallic = 0.40
        ribbonMat.roughness = 0.20
        ribbonMat.emissive = palette.tint * 0.22
        ribbonMat.hologramTint = palette.tint

        primaryRibbonNode.mesh = ProceduralPrimitives.makeExtrudedRibbon(
            device: device,
            points: points,
            thicknessZ: 0.0092, // chunky 9.2 mm deep glowing crest bar riding across the monolith peaks
            thicknessY: 0.0030,
            color: palette.crest,
            crestColor: SIMD4<Float>(1.0, 1.0, 1.0, 1.0),
            material: ribbonMat
        )

        let topCol = SIMD4<Float>(palette.tint.x, palette.tint.y, palette.tint.z, 0.34)
        let botCol = SIMD4<Float>(palette.tint.x * 0.45, palette.tint.y * 0.55, palette.tint.z * 0.65, 0.02)

        primaryCurtainNode.mesh = ProceduralPrimitives.makeAreaCurtain(
            device: device,
            points: points,
            floorY: pedestalHeight,
            topColor: topCol,
            bottomColor: botCol
        )

        if let last = points.last {
            let dropColor = SIMD4<Float>(palette.crest.x, palette.crest.y, palette.crest.z, 0.80)
            beaconDropLineNode.mesh = ProceduralPrimitives.makeWireframeLines(
                device: device,
                segments: [
                    (SIMD3<Float>(last.x, pedestalHeight, last.z), last, dropColor)
                ],
                unlit: true
            )
        }
    }

    private func buildQuoteBeaconGeometry(device: MTLDevice) {
        let palette = primaryColors()
        var orbMat = StageMaterial()
        orbMat.baseColor = SIMD4<Float>(1.0, 1.0, 1.0, 1.0)
        orbMat.emissive = palette.crest.xyz * 1.15
        orbMat.unlit = true
        orbMat.hologramTint = palette.tint

        beaconOrbNode.mesh = ProceduralPrimitives.makeSphere(
            device: device,
            radius: 0.0020,
            rings: 12,
            segments: 16,
            material: orbMat
        )
    }

    private func buildVolumeBarsMesh(device: MTLDevice, targetNode: StageNode, maxHeight: Float) {
        let bars = primarySeries.bars
        guard !bars.isEmpty else {
            targetNode.mesh = nil
            return
        }

        let bucketCount = min(22, bars.count)
        let spanX = xMax - xMin
        let slotW = spanX / Float(max(1, bucketCount))
        let barW = max(0.0010, slotW * 0.66)
        let barD: Float = 0.0056
        let frontZ: Float = 0.0085 // Front floor step inside compact 26 mm pedestal footprint

        var bucketVolumes = [Double](repeating: 0, count: bucketCount)
        var bucketBullish = [Bool](repeating: true, count: bucketCount)
        var maxVol: Double = 1e-6

        for b in 0..<bucketCount {
            let startIdx = (b * bars.count) / bucketCount
            let endIdx = max(startIdx + 1, ((b + 1) * bars.count) / bucketCount)
            var sumVol: Double = 0
            for idx in startIdx..<min(endIdx, bars.count) {
                sumVol += bars[idx].volume
            }
            let firstBar = bars[startIdx]
            let lastBar = bars[min(endIdx - 1, bars.count - 1)]
            bucketVolumes[b] = sumVol
            bucketBullish[b] = lastBar.close >= firstBar.open
            maxVol = max(maxVol, sumVol)
        }

        var vertices: [StageVertex] = []
        var indices: [UInt32] = []
        vertices.reserveCapacity(bucketCount * 24)
        indices.reserveCapacity(bucketCount * 36)

        for b in 0..<bucketCount {
            let frac = Float(bucketVolumes[b] / maxVol)
            let h = max(0.0014, frac * maxHeight)
            let cx = xMin + (Float(b) + 0.5) * slotW

            let frontCol: SIMD4<Float> = bucketBullish[b]
                ? SIMD4<Float>(0.12, 0.78, 0.64, 1.0)
                : SIMD4<Float>(0.92, 0.28, 0.36, 1.0)
            let sideCol: SIMD4<Float> = bucketBullish[b]
                ? SIMD4<Float>(0.08, 0.56, 0.48, 1.0)
                : SIMD4<Float>(0.68, 0.18, 0.24, 1.0)
            let topCol: SIMD4<Float> = bucketBullish[b]
                ? SIMD4<Float>(0.46, 0.99, 0.86, 1.0)
                : SIMD4<Float>(1.00, 0.60, 0.54, 1.0)

            Self.appendSculptedBox(
                center: SIMD3<Float>(cx, pedestalHeight + h * 0.5, frontZ),
                size: SIMD3<Float>(barW, h, barD),
                frontColor: frontCol,
                sideColor: sideCol,
                topColor: topCol,
                vertices: &vertices,
                indices: &indices
            )
        }

        var mat = StageMaterial()
        mat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        mat.metallic = 0.26
        mat.roughness = 0.26
        mat.usesVertexColor = true
        mat.hologramTint = primaryColors().tint

        targetNode.mesh = ProceduralPrimitives.makeMesh(
            device: device,
            vertices: vertices,
            indices: indices,
            primitiveType: .triangle,
            material: mat
        )
    }

    /// Towering chunky 3D extruded OHLC candlesticks (`10 mm` deep!) rising from the pedestal up to `60 mm`.
    private func buildCandlestickMesh(device: MTLDevice) {
        let bars = primarySeries.bars
        guard !bars.isEmpty else {
            foregroundBarsNode.mesh = nil
            return
        }

        let candleCount = min(24, bars.count)
        let spanX = xMax - xMin
        let slotW = spanX / Float(max(1, candleCount))
        let bodyW = max(0.0014, slotW * 0.64)
        let bodyD: Float = 0.0102 // chunky 10 mm deep 3D candle bodies
        let wickW: Float = max(0.00055, bodyW * 0.26)
        let wickD: Float = 0.0024

        var candles: [OHLCVBar] = []
        candles.reserveCapacity(candleCount)
        var minP = Double.greatestFiniteMagnitude
        var maxP = -Double.greatestFiniteMagnitude

        for c in 0..<candleCount {
            let startIdx = (c * bars.count) / candleCount
            let endIdx = max(startIdx + 1, ((c + 1) * bars.count) / candleCount)
            let slice = bars[startIdx..<min(endIdx, bars.count)]
            guard let first = slice.first, let last = slice.last else { continue }
            let hi = slice.map(\.high).max() ?? max(first.open, last.close)
            let lo = slice.map(\.low).min() ?? min(first.open, last.close)
            let vol = slice.reduce(0) { $0 + $1.volume }
            candles.append(OHLCVBar(
                timestamp: last.timestamp,
                open: first.open,
                high: hi,
                low: lo,
                close: last.close,
                volume: vol
            ))
            minP = min(minP, lo)
            maxP = max(maxP, hi)
        }

        let priceSpan = max(maxP - minP, 1e-6)
        func mapY(_ price: Double) -> Float {
            let norm = Float((price - minP) / priceSpan)
            return yForNormalized(0.04 + norm * 0.94)
        }

        var vertices: [StageVertex] = []
        var indices: [UInt32] = []
        vertices.reserveCapacity(candles.count * 48)
        indices.reserveCapacity(candles.count * 72)

        for (idx, candle) in candles.enumerated() {
            let cx = xMin + (Float(idx) + 0.5) * slotW
            let yHigh = mapY(candle.high)
            let yLow = mapY(candle.low)
            let yOpen = mapY(candle.open)
            let yClose = mapY(candle.close)

            let bullish = candle.close >= candle.open
            let bodyFront: SIMD4<Float> = bullish
                ? SIMD4<Float>(0.10, 0.86, 0.62, 1.0)
                : SIMD4<Float>(0.98, 0.26, 0.34, 1.0)
            let bodySide: SIMD4<Float> = bullish
                ? SIMD4<Float>(0.06, 0.62, 0.46, 1.0)
                : SIMD4<Float>(0.72, 0.16, 0.22, 1.0)
            let bodyTop: SIMD4<Float> = bullish
                ? SIMD4<Float>(0.52, 1.00, 0.86, 1.0)
                : SIMD4<Float>(1.00, 0.62, 0.56, 1.0)
            let wickFront = SIMD4<Float>(0.92, 0.95, 0.98, 1.0)
            let wickSide = SIMD4<Float>(0.72, 0.78, 0.86, 1.0)

            // Brushed metallic high-low wick
            let wickH = max(0.0012, yHigh - yLow)
            Self.appendSculptedBox(
                center: SIMD3<Float>(cx, (yHigh + yLow) * 0.5, 0.0),
                size: SIMD3<Float>(wickW, wickH, wickD),
                frontColor: wickFront,
                sideColor: wickSide,
                topColor: wickFront,
                vertices: &vertices,
                indices: &indices
            )

            // Solid Open-Close candle body
            let bodyMinY = min(yOpen, yClose)
            let bodyMaxY = max(yOpen, yClose)
            let bodyH = max(0.0014, bodyMaxY - bodyMinY)
            Self.appendSculptedBox(
                center: SIMD3<Float>(cx, (bodyMinY + bodyMaxY) * 0.5, 0.0),
                size: SIMD3<Float>(bodyW, bodyH, bodyD),
                frontColor: bodyFront,
                sideColor: bodySide,
                topColor: bodyTop,
                vertices: &vertices,
                indices: &indices
            )
        }

        var mat = StageMaterial()
        mat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        mat.metallic = 0.24
        mat.roughness = 0.22
        mat.usesVertexColor = true
        mat.hologramTint = primaryColors().tint

        foregroundBarsNode.mesh = ProceduralPrimitives.makeMesh(
            device: device,
            vertices: vertices,
            indices: indices,
            primitiveType: .triangle,
            material: mat
        )
    }

    // MARK: - Compare Mode (3 Towering Parallel 3D Stepped Mountain Ranges)

    private struct CompareLaneLayout {
        let seriesList: [MarketSeries]
        let laneYHeights: [[Float]]
        let laneLocalDepths: [Float]
        let primaryLaneIndex: Int
        let yZero: Float
    }

    private func computeCompareLaneLayout() -> CompareLaneLayout {
        let seriesList: [MarketSeries]
        if compareSeries.count >= 3 {
            seriesList = Array(compareSeries.prefix(3))
        } else {
            let bundled = BundledMarketDataProvider()
            let peerNames = MarketSymbolCatalog.comparePeers(for: primarySeries.symbol)
            seriesList = peerNames.map { sym in
                if sym == primarySeries.symbol { return primarySeries }
                if let match = compareSeries.first(where: { $0.symbol == sym }) { return match }
                return bundled.makeSeries(symbol: sym, timeframe: primarySeries.timeframe)
            }
        }

        let percentArrays = seriesList.map { $0.normalizedPercentReturns() }
        var globalMin = -1.0
        var globalMax = 1.0
        for arr in percentArrays {
            if let lo = arr.min() { globalMin = min(globalMin, lo) }
            if let hi = arr.max() { globalMax = max(globalMax, hi) }
        }
        let span = max(globalMax - globalMin, 1.0)
        globalMin -= span * 0.08
        globalMax += span * 0.08
        let paddedSpan = globalMax - globalMin

        let yLow: Float = 0.014
        let yHigh: Float = 0.071
        func mapPctY(_ pct: Double) -> Float {
            let norm = Float((pct - globalMin) / paddedSpan)
            return yLow + min(max(norm, 0), 1) * (yHigh - yLow)
        }

        var laneYHeights: [[Float]] = []
        laneYHeights.reserveCapacity(min(3, seriesList.count))

        for lane in 0..<min(3, seriesList.count) {
            let pcts = Self.resampleValues(percentArrays[lane], count: ribbonSampleCount)
            laneYHeights.append(pcts.map { mapPctY($0) })
        }

        let primaryIdx = seriesList.firstIndex(where: { $0.symbol == primarySeries.symbol }) ?? 0

        return CompareLaneLayout(
            seriesList: seriesList,
            laneYHeights: laneYHeights,
            laneLocalDepths: compareLaneLocalDepths,
            primaryLaneIndex: primaryIdx,
            yZero: mapPctY(0.0)
        )
    }

    @discardableResult
    private func refreshCompareLayoutCache() -> CompareLaneLayout {
        let layout = computeCompareLaneLayout()
        cachedCompareLaneYHeights = layout.laneYHeights
        cachedComparePrimaryLaneIndex = layout.primaryLaneIndex
        return layout
    }

    private func buildCompareModeLanes(device: MTLDevice) {
        let layout = refreshCompareLayoutCache()
        let seriesList = layout.seriesList
        let laneDepths = layout.laneLocalDepths
        let yZero = layout.yZero

        // Electric cobalt blue, bright emerald, architectural gold/amber
        let lanePalette: [(front: SIMD4<Float>, side: SIMD4<Float>, crest: SIMD4<Float>, tint: SIMD3<Float>)] = [
            (SIMD4<Float>(0.14, 0.56, 1.00, 1.0), SIMD4<Float>(0.08, 0.36, 0.78, 1.0), SIMD4<Float>(0.58, 0.88, 1.00, 1.0), SIMD3<Float>(0.18, 0.68, 1.00)),
            (SIMD4<Float>(0.12, 0.86, 0.56, 1.0), SIMD4<Float>(0.07, 0.62, 0.40, 1.0), SIMD4<Float>(0.54, 1.00, 0.80, 1.0), SIMD3<Float>(0.16, 0.92, 0.62)),
            (SIMD4<Float>(1.00, 0.68, 0.14, 1.0), SIMD4<Float>(0.76, 0.46, 0.08, 1.0), SIMD4<Float>(1.00, 0.90, 0.54, 1.0), SIMD3<Float>(1.00, 0.72, 0.20))
        ]

        // 0% horizontal reference frame spanning all 3 Z depth lanes
        let zeroCol = SIMD4<Float>(0.90, 0.95, 1.0, 0.48)
        let zBack = laneDepths.first ?? -0.009
        let zFront = laneDepths.last ?? 0.009
        var zeroSegments: [(SIMD3<Float>, SIMD3<Float>, SIMD4<Float>)] = [
            (SIMD3<Float>(xMin, yZero, zBack - 0.0015), SIMD3<Float>(xMax, yZero, zBack - 0.0015), zeroCol),
            (SIMD3<Float>(xMin, yZero, zFront + 0.0015), SIMD3<Float>(xMax, yZero, zFront + 0.0015), zeroCol),
            (SIMD3<Float>(xMin, yZero, zBack - 0.0015), SIMD3<Float>(xMin, yZero, zFront + 0.0015), zeroCol),
            (SIMD3<Float>(xMax, yZero, zBack - 0.0015), SIMD3<Float>(xMax, yZero, zFront + 0.0015), zeroCol)
        ]
        for zLane in laneDepths {
            zeroSegments.append((
                SIMD3<Float>(xMin, yZero, zLane),
                SIMD3<Float>(xMax, yZero, zLane),
                SIMD4<Float>(0.75, 0.86, 0.96, 0.30)
            ))
        }
        compareBaselineNode.mesh = ProceduralPrimitives.makeWireframeLines(device: device, segments: zeroSegments, unlit: true)

        compareLaneEndPoints = []

        let ridgeStepCount = 24
        let slotW = (xMax - xMin) / Float(ridgeStepCount)
        let stepW = max(0.0014, slotW * 0.84)
        let ridgeDepth: Float = 0.0056

        for lane in 0..<min(3, seriesList.count) {
            let yHeights = layout.laneYHeights[lane]
            let zLane = laneDepths[lane]
            let pal = lanePalette[lane]

            // Build solid stepped 3D mountain blocks rising from the pedestal
            var verts: [StageVertex] = []
            var inds: [UInt32] = []
            verts.reserveCapacity(ridgeStepCount * 24)
            inds.reserveCapacity(ridgeStepCount * 36)

            for s in 0..<ridgeStepCount {
                let u = (Float(s) + 0.5) / Float(ridgeStepCount)
                let slotIdx = min(yHeights.count - 1, max(0, Int(round(u * Float(yHeights.count - 1)))))
                let topY = max(pedestalHeight + 0.004, yHeights[slotIdx] - 0.0010)
                let h = topY - pedestalHeight
                let cx = xMin + (Float(s) + 0.5) * slotW
                Self.appendSculptedBox(
                    center: SIMD3<Float>(cx, pedestalHeight + h * 0.5, zLane),
                    size: SIMD3<Float>(stepW, h, ridgeDepth),
                    frontColor: pal.front,
                    sideColor: pal.side,
                    topColor: pal.crest,
                    vertices: &verts,
                    indices: &inds
                )
            }

            var blockMat = StageMaterial()
            blockMat.baseColor = SIMD4<Float>(1, 1, 1, 1)
            blockMat.metallic = 0.20
            blockMat.roughness = 0.25
            blockMat.usesVertexColor = true
            blockMat.hologramTint = pal.tint

            compareLaneMonolithNodes[lane].mesh = ProceduralPrimitives.makeMesh(
                device: device,
                vertices: verts,
                indices: inds,
                primitiveType: .triangle,
                material: blockMat
            )

            // Crisp beveled crest ribbon riding across the mountain peaks
            var pts: [SIMD3<Float>] = []
            pts.reserveCapacity(ribbonSampleCount)
            for i in 0..<ribbonSampleCount {
                let u = Float(i) / Float(max(1, ribbonSampleCount - 1))
                pts.append(SIMD3<Float>(xForFraction(u), yHeights[i], zLane))
            }

            var ribMat = StageMaterial()
            ribMat.metallic = 0.36
            ribMat.roughness = 0.22
            ribMat.emissive = pal.tint * 0.18
            ribMat.hologramTint = pal.tint

            compareLaneRibbonNodes[lane].mesh = ProceduralPrimitives.makeExtrudedRibbon(
                device: device,
                points: pts,
                thicknessZ: 0.0056,
                thicknessY: 0.0020,
                color: pal.front,
                crestColor: pal.crest,
                material: ribMat
            )

            var orbMat = StageMaterial()
            orbMat.baseColor = pal.crest
            orbMat.emissive = pal.crest.xyz * 1.0
            orbMat.unlit = true
            orbMat.hologramTint = pal.tint

            compareLaneBeaconNodes[lane].mesh = ProceduralPrimitives.makeSphere(
                device: device,
                radius: 0.0017,
                rings: 10,
                segments: 14,
                material: orbMat
            )

            if let endPt = pts.last {
                compareLaneEndPoints.append(endPt)
                compareLaneBeaconNodes[lane].localTransform = Self.translationMatrix(endPt)
            }
        }

        if isScrubbingActive || scrubbedBar != nil {
            updateScrubVisualsAndReadout(normalizedX: scrubNormalizedX)
        }
    }

    // MARK: - 3D Floating Typography (Exact Pixel-to-Quad Aspect Ratio — Zero Font Stretch!)

    private func buildSingleHeaderAndPeakBillboards(device: MTLDevice) {
        let palette = primaryColors()
        let title = "\(primarySeries.symbol)  \(primarySeries.formattedPrice())  \(primarySeries.formattedChangePercent)"
        let subtitle = "\(primarySeries.timeframe.rawValue) · \(primarySeries.sourceLabel)"

        // Exact 5:1 aspect ratio (`640 × 128 px` on `0.050 × 0.010 m`) -> compact razor-sharp unstretched plaque!
        if let tex = ProceduralPrimitives.makeTextTexture(
            device: device,
            title: title,
            subtitle: subtitle,
            accentColor: palette.uiColor,
            widthPx: 640,
            heightPx: 128
        ) {
            headerBillboardNode.mesh = ProceduralPrimitives.makeBillboardQuad(
                device: device,
                width: 0.050,
                height: 0.0100,
                texture: tex
            )
            lastAppliedHeaderZ = .nan
        }

        // Compact High & Low peak pins anchored inside turntable space (exact 4:1 aspect ratio!)
        let bars = primarySeries.bars
        guard bars.count >= 2 else {
            highPeakBillboardNode.isVisible = false
            lowPeakBillboardNode.isVisible = false
            peakHairlinesNode.mesh = nil
            return
        }

        var hiIdx = 0
        var loIdx = 0
        for (i, bar) in bars.enumerated() {
            if bar.high > bars[hiIdx].high { hiIdx = i }
            if bar.low < bars[loIdx].low { loIdx = i }
        }

        let hiU = Float(hiIdx) / Float(max(1, bars.count - 1))
        let loU = Float(loIdx) / Float(max(1, bars.count - 1))
        let hiX = xForFraction(hiU)
        let loX = xForFraction(loU)

        let hiBadgeX = min(max(hiX, xMin + 0.010), xMax - 0.010)
        let loBadgeX = min(max(loX, xMin + 0.010), xMax - 0.010)

        let hiRibbonY = yForNormalized(Self.normalizedValue(bars[hiIdx].close, series: primarySeries))
        let loRibbonY = yForNormalized(Self.normalizedValue(bars[loIdx].close, series: primarySeries))

        let hiBadgeY = min(hiRibbonY + 0.0068, yChartMax + 0.0045)
        let loBadgeY = max(loRibbonY + 0.0068, pedestalHeight + 0.010)
        let badgeZ: Float = 0.0085

        if let hiTex = ProceduralPrimitives.makeTextTexture(
            device: device,
            title: "H \(primarySeries.formattedPrice(bars[hiIdx].high))",
            subtitle: nil,
            accentColor: UIColor(red: 0.24, green: 0.96, blue: 0.78, alpha: 1.0),
            widthPx: 256,
            heightPx: 64
        ) {
            highPeakBillboardNode.mesh = ProceduralPrimitives.makeBillboardQuad(
                device: device,
                width: 0.0192,
                height: 0.0048,
                texture: hiTex
            )
            highPeakBillboardNode.localTransform = Self.translationMatrix(SIMD3<Float>(hiBadgeX, hiBadgeY, badgeZ))
        }

        if let loTex = ProceduralPrimitives.makeTextTexture(
            device: device,
            title: "L \(primarySeries.formattedPrice(bars[loIdx].low))",
            subtitle: nil,
            accentColor: UIColor(red: 1.0, green: 0.44, blue: 0.48, alpha: 1.0),
            widthPx: 256,
            heightPx: 64
        ) {
            lowPeakBillboardNode.mesh = ProceduralPrimitives.makeBillboardQuad(
                device: device,
                width: 0.0192,
                height: 0.0048,
                texture: loTex
            )
            lowPeakBillboardNode.localTransform = Self.translationMatrix(SIMD3<Float>(loBadgeX, loBadgeY, badgeZ))
        }

        let hiLineCol = SIMD4<Float>(0.36, 0.98, 0.84, 0.82)
        let loLineCol = SIMD4<Float>(1.00, 0.48, 0.52, 0.82)
        peakHairlinesNode.mesh = ProceduralPrimitives.makeWireframeLines(
            device: device,
            segments: [
                (SIMD3<Float>(hiX, hiRibbonY, 0.0), SIMD3<Float>(hiBadgeX, hiBadgeY - 0.0024, badgeZ), hiLineCol),
                (SIMD3<Float>(loX, loRibbonY, 0.0), SIMD3<Float>(loBadgeX, loBadgeY - 0.0024, badgeZ), loLineCol)
            ],
            unlit: true
        )
    }

    private func buildCompareHeaderBillboard(device: MTLDevice) {
        let peers: [MarketSeries]
        if compareSeries.count >= 3 {
            peers = Array(compareSeries.prefix(3))
        } else {
            let bundled = BundledMarketDataProvider()
            peers = MarketSymbolCatalog.comparePeers(for: primarySeries.symbol).map { sym in
                sym == primarySeries.symbol ? primarySeries : bundled.makeSeries(symbol: sym, timeframe: primarySeries.timeframe)
            }
        }

        let title = peers.map { "\($0.symbol) \($0.formattedChangePercent)" }.joined(separator: " · ")
        let subtitle = "3D COMPARE \(primarySeries.timeframe.rawValue) · COBALT / EMERALD / GOLD"

        // Exact 5.625:1 aspect ratio (`720 × 128 px` on `0.06075 × 0.0108 m`) -> zero stretch!
        if let tex = ProceduralPrimitives.makeTextTexture(
            device: device,
            title: title,
            subtitle: subtitle,
            accentColor: UIColor(red: 0.20, green: 0.72, blue: 1.0, alpha: 1.0),
            widthPx: 720,
            heightPx: 128
        ) {
            headerBillboardNode.mesh = ProceduralPrimitives.makeBillboardQuad(
                device: device,
                width: 0.06075,
                height: 0.0108,
                texture: tex
            )
            lastAppliedHeaderZ = .nan
        }
    }

    // MARK: - Interactive Scrub Laser Plane

    private func buildScrubLaserGeometry(device: MTLDevice) {
        let yBot: Float = pedestalHeight
        let yTop: Float = yChartMax + 0.003
        let zBack: Float = -0.012
        let zFront: Float = 0.012

        let topCol = SIMD4<Float>(0.42, 0.96, 1.0, 0.24)
        let botCol = SIMD4<Float>(0.24, 0.86, 1.0, 0.08)

        let vertices: [StageVertex] = [
            StageVertex(position: SIMD3<Float>(0, yBot, zBack), normal: SIMD3<Float>(1, 0, 0), uv0: SIMD2<Float>(0, 1), color: botCol),
            StageVertex(position: SIMD3<Float>(0, yBot, zFront), normal: SIMD3<Float>(1, 0, 0), uv0: SIMD2<Float>(1, 1), color: botCol),
            StageVertex(position: SIMD3<Float>(0, yTop, zFront), normal: SIMD3<Float>(1, 0, 0), uv0: SIMD2<Float>(1, 0), color: topCol),
            StageVertex(position: SIMD3<Float>(0, yTop, zBack), normal: SIMD3<Float>(1, 0, 0), uv0: SIMD2<Float>(0, 0), color: topCol)
        ]
        let indices: [UInt32] = [0, 1, 2, 0, 2, 3]

        var planeMat = StageMaterial()
        planeMat.baseColor = SIMD4<Float>(1, 1, 1, 1)
        planeMat.doubleSided = true
        planeMat.usesVertexColor = true
        planeMat.unlit = true
        scrubPlaneNode.mesh = ProceduralPrimitives.makeMesh(
            device: device,
            vertices: vertices,
            indices: indices,
            primitiveType: .triangle,
            material: planeMat
        )

        let edgeCol = SIMD4<Float>(0.65, 0.98, 1.0, 0.90)
        scrubFrameNode.mesh = ProceduralPrimitives.makeWireframeLines(
            device: device,
            segments: [
                (SIMD3<Float>(0, yBot, zBack), SIMD3<Float>(0, yBot, zFront), edgeCol),
                (SIMD3<Float>(0, yBot, zFront), SIMD3<Float>(0, yTop, zFront), edgeCol),
                (SIMD3<Float>(0, yTop, zBack), SIMD3<Float>(0, yTop, zFront), edgeCol)
            ],
            unlit: true
        )

        var beadMat = StageMaterial()
        beadMat.baseColor = SIMD4<Float>(1.0, 1.0, 1.0, 1.0)
        beadMat.emissive = SIMD3<Float>(0.55, 0.98, 1.0)
        beadMat.unlit = true
        beadMat.hologramTint = SIMD3<Float>(0.60, 1.0, 1.0)
        scrubBeadNode.mesh = ProceduralPrimitives.makeSphere(
            device: device,
            radius: 0.0024,
            rings: 10,
            segments: 14,
            material: beadMat
        )
    }

    private func updateScrubVisualsAndReadout(normalizedX: Float) {
        let bars = primarySeries.bars
        guard !bars.isEmpty else { return }

        let u = min(max(normalizedX, 0), 1)
        let idx = min(bars.count - 1, max(0, Int(round(u * Float(bars.count - 1)))))
        let bar = bars[idx]

        let barU = Float(idx) / Float(max(1, bars.count - 1))
        let localX = xForFraction(barU)

        let normSlot = min(ribbonSampleCount - 1, max(0, Int(round(barU * Float(ribbonSampleCount - 1)))))
        let beadY: Float
        let beadLocalZ: Float
        if compareMode {
            if cachedCompareLaneYHeights.isEmpty {
                refreshCompareLayoutCache()
            }
            let laneIdx = min(max(cachedComparePrimaryLaneIndex, 0), max(cachedCompareLaneYHeights.count - 1, 0))
            if laneIdx < cachedCompareLaneYHeights.count, !cachedCompareLaneYHeights[laneIdx].isEmpty {
                let heights = cachedCompareLaneYHeights[laneIdx]
                beadY = heights[min(normSlot, heights.count - 1)]
                beadLocalZ = compareLaneLocalDepths[min(laneIdx, compareLaneLocalDepths.count - 1)]
            } else {
                beadY = yForNormalized(currentNormalizedHeights[normSlot])
                beadLocalZ = compareLaneLocalDepths[0]
            }
        } else {
            beadY = yForNormalized(currentNormalizedHeights[normSlot]) + 0.0014
            beadLocalZ = monolithCenterLocalZ
        }

        scrubRootNode.isVisible = true
        scrubPlaneNode.localTransform = Self.translationMatrix(SIMD3<Float>(localX, 0, 0))
        scrubFrameNode.localTransform = Self.translationMatrix(SIMD3<Float>(localX, 0, 0))
        scrubBeadNode.localTransform = Self.translationMatrix(SIMD3<Float>(localX, beadY, beadLocalZ))

        if scrubbedBar != bar {
            scrubbedBar = bar
            scrubbedSymbol = primarySeries.symbol
            onScrubBarChanged?(bar)
        }
    }

    // MARK: - Math & Geometry Helpers

    private static func normalizedValue(_ price: Double, series: MarketSeries) -> Float {
        let lo = series.periodLow
        let hi = series.periodHigh
        let span = max(hi - lo, 1e-6)
        let raw = Float((price - lo) / span)
        return 0.08 + min(max(raw, 0), 1) * 0.90
    }

    private static func resampleNormalizedHeights(bars: [OHLCVBar], count: Int) -> [Float] {
        guard !bars.isEmpty, count >= 2 else { return Array(repeating: 0.5, count: max(2, count)) }
        let closes = bars.map(\.close)
        let lo = bars.map(\.low).min() ?? (closes.min() ?? 0)
        let hi = bars.map(\.high).max() ?? (closes.max() ?? 1)
        let span = max(hi - lo, 1e-6)

        var out: [Float] = []
        out.reserveCapacity(count)
        for i in 0..<count {
            let f = Double(i) / Double(count - 1) * Double(closes.count - 1)
            let i0 = Int(floor(f))
            let i1 = min(closes.count - 1, i0 + 1)
            let frac = f - Double(i0)
            let val = closes[i0] + (closes[i1] - closes[i0]) * frac
            let norm = Float((val - lo) / span)
            out.append(0.08 + min(max(norm, 0), 1) * 0.90)
        }
        return out
    }

    private static func resampleValues(_ values: [Double], count: Int) -> [Double] {
        guard !values.isEmpty, count >= 2 else { return Array(repeating: 0, count: max(2, count)) }
        var out: [Double] = []
        out.reserveCapacity(count)
        for i in 0..<count {
            let f = Double(i) / Double(count - 1) * Double(values.count - 1)
            let i0 = Int(floor(f))
            let i1 = min(values.count - 1, i0 + 1)
            let frac = f - Double(i0)
            out.append(values[i0] + (values[i1] - values[i0]) * frac)
        }
        return out
    }

    /// Emits a crisp 6-face solid box with distinct front, side, back, and top face colors so directional
    /// studio lighting separates every 3D plane dramatically as the user leans or spins the turntable.
    private static func appendSculptedBox(
        center: SIMD3<Float>,
        size: SIMD3<Float>,
        frontColor: SIMD4<Float>,
        sideColor: SIMD4<Float>,
        topColor: SIMD4<Float>,
        vertices: inout [StageVertex],
        indices: inout [UInt32]
    ) {
        let hx = size.x * 0.5
        let hy = size.y * 0.5
        let hz = size.z * 0.5
        let x0 = center.x - hx, x1 = center.x + hx
        let y0 = center.y - hy, y1 = center.y + hy
        let z0 = center.z - hz, z1 = center.z + hz

        let backColor = SIMD4<Float>(sideColor.x * 0.92, sideColor.y * 0.92, sideColor.z * 0.96, sideColor.w)
        let bottomColor = SIMD4<Float>(sideColor.x * 0.72, sideColor.y * 0.72, sideColor.z * 0.76, sideColor.w)

        func quad(_ p0: SIMD3<Float>, _ p1: SIMD3<Float>, _ p2: SIMD3<Float>, _ p3: SIMD3<Float>, n: SIMD3<Float>, c: SIMD4<Float>) {
            let base = UInt32(vertices.count)
            vertices.append(StageVertex(position: p0, normal: n, uv0: SIMD2<Float>(0, 1), color: c))
            vertices.append(StageVertex(position: p1, normal: n, uv0: SIMD2<Float>(1, 1), color: c))
            vertices.append(StageVertex(position: p2, normal: n, uv0: SIMD2<Float>(1, 0), color: c))
            vertices.append(StageVertex(position: p3, normal: n, uv0: SIMD2<Float>(0, 0), color: c))
            indices.append(contentsOf: [base, base + 1, base + 2, base, base + 2, base + 3])
        }

        // Front (+Z)
        quad(SIMD3(x0, y0, z1), SIMD3(x1, y0, z1), SIMD3(x1, y1, z1), SIMD3(x0, y1, z1), n: SIMD3(0, 0, 1), c: frontColor)
        // Back (-Z)
        quad(SIMD3(x1, y0, z0), SIMD3(x0, y0, z0), SIMD3(x0, y1, z0), SIMD3(x1, y1, z0), n: SIMD3(0, 0, -1), c: backColor)
        // Right (+X)
        quad(SIMD3(x1, y0, z1), SIMD3(x1, y0, z0), SIMD3(x1, y1, z0), SIMD3(x1, y1, z1), n: SIMD3(1, 0, 0), c: sideColor)
        // Left (-X)
        quad(SIMD3(x0, y0, z0), SIMD3(x0, y0, z1), SIMD3(x0, y1, z1), SIMD3(x0, y1, z0), n: SIMD3(-1, 0, 0), c: sideColor)
        // Top (+Y)
        quad(SIMD3(x0, y1, z1), SIMD3(x1, y1, z1), SIMD3(x1, y1, z0), SIMD3(x0, y1, z0), n: SIMD3(0, 1, 0), c: topColor)
        // Bottom (-Y)
        quad(SIMD3(x0, y0, z0), SIMD3(x1, y0, z0), SIMD3(x1, y0, z1), SIMD3(x0, y0, z1), n: SIMD3(0, -1, 0), c: bottomColor)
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

private extension SIMD4 where Scalar == Float {
    var xyz: SIMD3<Float> { SIMD3<Float>(x, y, z) }
}
