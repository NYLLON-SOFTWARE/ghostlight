import CoreMotion
import Metal
import SwiftUI
import UIKit
import UniformTypeIdentifiers
import XCTest
import simd
@testable import Ghostlight

final class MarketDataTests: XCTestCase {

    // MARK: - Bundled Dataset Integrity

    func testBundledDatasetsValidAcrossAllSymbolsAndTimeframes() async throws {
        let provider = BundledMarketDataProvider()
        let symbols = MarketSymbolCatalog.defaultSymbols
        XCTAssertEqual(symbols, ["NVDA", "AAPL", "TSLA", "SPY", "BTC-USD"])

        for symbol in symbols {
            for timeframe in Timeframe.allCases {
                let series = try await provider.fetchSeries(symbol: symbol, timeframe: timeframe)
                XCTAssertEqual(series.symbol, symbol)
                XCTAssertEqual(series.timeframe, timeframe)
                XCTAssertFalse(series.displayName.isEmpty)
                XCTAssertFalse(series.bars.isEmpty, "Expected non-empty bars for \(symbol) \(timeframe.rawValue)")
                XCTAssertGreaterThanOrEqual(series.bars.count, 30)
                XCTAssertEqual(series.sourceLabel, "Demo Replay")
                XCTAssertFalse(series.isLive)

                var previousTimestamp: Date?
                for bar in series.bars {
                    XCTAssertGreaterThan(bar.open, 0)
                    XCTAssertGreaterThan(bar.close, 0)
                    XCTAssertGreaterThan(bar.low, 0)
                    XCTAssertGreaterThanOrEqual(bar.high, max(bar.open, bar.close),
                        "High must be >= max(open, close) for \(symbol) \(timeframe.rawValue)")
                    XCTAssertLessThanOrEqual(bar.low, min(bar.open, bar.close),
                        "Low must be <= min(open, close) for \(symbol) \(timeframe.rawValue)")
                    XCTAssertGreaterThanOrEqual(bar.volume, 0)
                    if let prev = previousTimestamp {
                        XCTAssertGreaterThan(bar.timestamp, prev, "Timestamps must strictly ascend")
                    }
                    previousTimestamp = bar.timestamp
                }

                XCTAssertGreaterThan(series.periodHigh, 0)
                XCTAssertGreaterThanOrEqual(series.periodHigh, series.periodLow)
                XCTAssertEqual(series.latestPrice, series.bars.last?.close ?? -1, accuracy: 1e-9)
            }
        }
    }

    func testBundledLiveMicroDriftPreservesOHLCInvariants() {
        let provider = BundledMarketDataProvider()
        let base = provider.makeSeries(symbol: "NVDA", timeframe: .oneDay)
        let drifted = BundledMarketDataProvider.applyLiveMicroDrift(to: base, elapsedSeconds: 3.7)

        XCTAssertEqual(drifted.bars.count, base.bars.count)
        guard let last = drifted.bars.last else {
            return XCTFail("Missing last bar")
        }
        XCTAssertGreaterThanOrEqual(last.high, max(last.open, last.close))
        XCTAssertLessThanOrEqual(last.low, min(last.open, last.close))
        XCTAssertGreaterThan(last.close, 0)
    }

    // MARK: - Yahoo Finance v8 JSON Parser

    func testYahooChartJSONParserValidPayload() throws {
        let json = """
        {
          "chart": {
            "result": [
              {
                "meta": {
                  "symbol": "NVDA",
                  "shortName": "NVIDIA Corporation"
                },
                "timestamp": [1733841000, 1733841300, 1733841600, 1733841900],
                "indicators": {
                  "quote": [
                    {
                      "open": [140.0, 141.5, 142.0, 141.0],
                      "high": [142.0, 143.0, 142.8, 144.5],
                      "low":  [139.5, 141.0, 140.5, 140.8],
                      "close":[141.5, 142.0, 141.0, 144.2],
                      "volume":[1200000, 950000, 880000, 1500000]
                    }
                  ]
                }
              }
            ],
            "error": null
          }
        }
        """
        let data = Data(json.utf8)
        let series = try YahooFinanceMarketDataProvider.parseYahooChartJSON(
            data: data,
            symbol: "NVDA",
            timeframe: .oneDay
        )

        XCTAssertEqual(series.symbol, "NVDA")
        XCTAssertEqual(series.displayName, "NVIDIA Corporation")
        XCTAssertEqual(series.timeframe, .oneDay)
        XCTAssertEqual(series.sourceLabel, "Live · Yahoo")
        XCTAssertTrue(series.isLive)
        XCTAssertEqual(series.bars.count, 4)
        XCTAssertEqual(series.latestPrice, 144.2, accuracy: 1e-6)
        XCTAssertEqual(series.periodHigh, 144.5, accuracy: 1e-6)
        XCTAssertEqual(series.periodLow, 139.5, accuracy: 1e-6)
        XCTAssertTrue(series.isPositive)
        XCTAssertEqual(series.changeAmount, 144.2 - 141.5, accuracy: 1e-6)
    }

    func testYahooChartJSONParserHandlesNullEntriesCleanly() throws {
        let json = """
        {
          "chart": {
            "result": [
              {
                "meta": { "symbol": "AAPL" },
                "timestamp": [1733841000, 1733841300, 1733841600],
                "indicators": {
                  "quote": [
                    {
                      "open": [230.0, null, null],
                      "high": [232.0, null, 231.0],
                      "low":  [229.0, null, null],
                      "close":[231.0, null, 233.5],
                      "volume":[500000, null, null]
                    }
                  ]
                }
              }
            ],
            "error": null
          }
        }
        """
        let series = try YahooFinanceMarketDataProvider.parseYahooChartJSON(
            data: Data(json.utf8),
            symbol: "AAPL",
            timeframe: .oneWeek
        )

        XCTAssertEqual(series.bars.count, 2, "Bar with null close must be skipped cleanly")
        XCTAssertEqual(series.bars[0].close, 231.0, accuracy: 1e-6)
        XCTAssertEqual(series.bars[1].close, 233.5, accuracy: 1e-6)
        XCTAssertGreaterThanOrEqual(series.bars[1].high, series.bars[1].close)
        XCTAssertLessThanOrEqual(series.bars[1].low, series.bars[1].close)
        XCTAssertEqual(series.bars[1].volume, 0, accuracy: 1e-6)
    }

    func testYahooChartJSONParserRejectsMalformedAndErrorPayloads() {
        let malformed = Data("{not-valid-json".utf8)
        XCTAssertThrowsError(
            try YahooFinanceMarketDataProvider.parseYahooChartJSON(data: malformed, symbol: "SPY", timeframe: .oneMonth)
        )

        let apiError = Data("""
        {
          "chart": {
            "result": null,
            "error": { "code": "Not Found", "description": "No data found" }
          }
        }
        """.utf8)
        XCTAssertThrowsError(
            try YahooFinanceMarketDataProvider.parseYahooChartJSON(data: apiError, symbol: "BAD", timeframe: .oneDay)
        )

        let allNullCloses = Data("""
        {
          "chart": {
            "result": [
              {
                "timestamp": [1733841000],
                "indicators": { "quote": [{ "close": [null] }] }
              }
            ]
          }
        }
        """.utf8)
        XCTAssertThrowsError(
            try YahooFinanceMarketDataProvider.parseYahooChartJSON(data: allNullCloses, symbol: "SPY", timeframe: .oneDay)
        )
    }

    // MARK: - Compare-Mode Percentage Normalization

    func testCompareModePercentageNormalizationStartsAtZeroAndMatchesRelativeReturns() {
        let t0 = Date(timeIntervalSince1970: 1_700_000_000)
        let bars = [
            OHLCVBar(timestamp: t0, open: 99, high: 101, low: 98, close: 100.0, volume: 1000),
            OHLCVBar(timestamp: t0.addingTimeInterval(60), open: 100, high: 106, low: 99, close: 105.0, volume: 1200),
            OHLCVBar(timestamp: t0.addingTimeInterval(120), open: 105, high: 105, low: 94, close: 95.0, volume: 1500),
            OHLCVBar(timestamp: t0.addingTimeInterval(180), open: 95, high: 112, low: 95, close: 110.0, volume: 2000)
        ]

        let series = MarketSeries(
            symbol: "NVDA",
            displayName: "NVIDIA Corp.",
            timeframe: .oneDay,
            bars: bars,
            sourceLabel: "Demo Replay",
            isLive: false
        )

        let pct = series.normalizedPercentReturns()
        XCTAssertEqual(pct.count, 4)
        XCTAssertEqual(pct[0], 0.0, accuracy: 1e-9, "Normalized Compare series must start at exact 0%")
        XCTAssertEqual(pct[1], 5.0, accuracy: 1e-9)
        XCTAssertEqual(pct[2], -5.0, accuracy: 1e-9)
        XCTAssertEqual(pct[3], 10.0, accuracy: 1e-9)
        XCTAssertEqual(pct.last ?? 0, series.changePercent, accuracy: 1e-9)
    }

    func testTimeframeYahooMapping() {
        XCTAssertEqual(Timeframe.oneDay.yahooRange, "1d")
        XCTAssertEqual(Timeframe.oneDay.yahooInterval, "5m")
        XCTAssertEqual(Timeframe.oneWeek.yahooRange, "5d")
        XCTAssertEqual(Timeframe.oneWeek.yahooInterval, "30m")
        XCTAssertEqual(Timeframe.oneMonth.yahooRange, "1mo")
        XCTAssertEqual(Timeframe.oneMonth.yahooInterval, "1d")
        XCTAssertEqual(Timeframe.oneYear.yahooRange, "1y")
        XCTAssertEqual(Timeframe.oneYear.yahooInterval, "1wk")
    }

    // MARK: - PR #1 Review Regression Tests

    @MainActor
    func testCompareModeScrubBeadMatchesComparePercentageRibbonAndRefreshesOnUpdate() {
        let t0 = Date(timeIntervalSince1970: 1_700_000_000)
        func makeSyntheticSeries(symbol: String, closes: [Double]) -> MarketSeries {
            let bars = closes.enumerated().map { idx, c in
                OHLCVBar(
                    timestamp: t0.addingTimeInterval(Double(idx) * 300),
                    open: c,
                    high: c * 1.002,
                    low: c * 0.998,
                    close: c,
                    volume: 1_000_000
                )
            }
            return MarketSeries(
                symbol: symbol,
                displayName: symbol,
                timeframe: .oneDay,
                bars: bars,
                sourceLabel: "Demo Replay",
                isLive: false
            )
        }

        // Primary rises modestly (+2% at last bar, which sits near the very TOP of its own absolute price range).
        // Peer A rockets +50% and Peer B drops -30%, so in Compare percentage space +2% sits near the MIDDLE (~0.020 m).
        let primary = makeSyntheticSeries(symbol: "NVDA", closes: [100.0, 100.5, 101.0, 102.0])
        let peerHigh = makeSyntheticSeries(symbol: "AAPL", closes: [200.0, 230.0, 265.0, 300.0])
        let peerLow = makeSyntheticSeries(symbol: "SPY", closes: [500.0, 450.0, 400.0, 350.0])

        let content = HoloStocksContent(initialSeries: primary)
        let geometry = FoldedStageGeometry()

        // First scrub at right edge in Single-Ticker mode to record single-mode Y & Z
        let rightDrag = StageInteractionContext(
            geometry: geometry,
            normalizedFloorPoint: SIMD2<Float>(0.92, 0.5),
            normalizedFloorDelta: .zero,
            phase: .changed
        )
        XCTAssertTrue(content.handleFloorDrag(rightDrag))
        let singleModeBead = content.scrubBeadStagePosition
        XCTAssertNotNil(content.scrubbedBar)

        // Place primary in lane 1 (middle lane on crease-safe pedestal pivot Z = 0.0320 m) and turn on Compare mode
        content.setCompareSeries([peerHigh, primary, peerLow])
        content.compareMode = true

        let compareHeights = content.currentComparePrimaryLaneYHeights
        XCTAssertEqual(compareHeights.count, 64)
        XCTAssertEqual(content.currentComparePrimaryLaneZ, 0.0320, accuracy: 1e-5)

        // Active scrub bead should have refreshed immediately onto lane 1's percentage-mapped ribbon
        let compareBead = content.scrubBeadStagePosition
        let expectedCompareY = compareHeights.last ?? 0
        XCTAssertEqual(compareBead.y, expectedCompareY, accuracy: 1e-5,
            "Compare-mode scrub bead Y must match the percentage-mapped Compare ribbon")
        XCTAssertEqual(compareBead.z, 0.0320, accuracy: 1e-5,
            "Compare-mode scrub bead Z must match the primary series lane depth")
        XCTAssertGreaterThan(abs(compareBead.y - singleModeBead.y), 0.006,
            "Compare percentage Y must diverge significantly from single-ticker absolute price Y")

        // Moving primary to lane 0 (back lane, Z = 0.0230 m) shifts scrub bead Z cleanly
        content.setCompareSeries([primary, peerHigh, peerLow])
        XCTAssertEqual(content.currentComparePrimaryLaneZ, 0.0230, accuracy: 1e-5)
        XCTAssertEqual(content.scrubBeadStagePosition.z, 0.0230, accuracy: 1e-5)

        // Updating compareSeries while scrub is active must immediately refresh the bead Y
        let peerExtreme = makeSyntheticSeries(symbol: "AAPL", closes: [200.0, 300.0, 400.0, 500.0])
        content.setCompareSeries([peerExtreme, primary, peerLow])
        let updatedExpectedY = content.currentComparePrimaryLaneYHeights.last ?? 0
        XCTAssertEqual(content.scrubBeadStagePosition.y, updatedExpectedY, accuracy: 1e-5,
            "Updating compareSeries must refresh active scrub bead Y immediately")
        XCTAssertLessThan(content.scrubBeadStagePosition.y, compareBead.y,
            "Higher peer ceiling should push primary's +2% compare ribbon lower")

        // Toggling back to single mode should snap bead back to single-ticker ribbon
        content.compareMode = false
        XCTAssertEqual(content.scrubBeadStagePosition.y, singleModeBead.y, accuracy: 1e-5)
        XCTAssertEqual(content.scrubBeadStagePosition.z, singleModeBead.z, accuracy: 1e-5)
    }

    @MainActor
    func testInfoPlistRestrictsToPortraitOrientation() {
        let info = Bundle.main.infoDictionary
        let orientations = info?["UISupportedInterfaceOrientations"] as? [String]
        XCTAssertEqual(orientations, ["UIInterfaceOrientationPortrait"],
            "App must lock strictly to Portrait so rotation cannot break the folded Duo crease split")

        if let ipadOrientations = info?["UISupportedInterfaceOrientations~ipad"] as? [String] {
            XCTAssertEqual(ipadOrientations, ["UIInterfaceOrientationPortrait"])
        }

        let delegate = GhostlightAppDelegate()
        let mask = delegate.application(UIApplication.shared, supportedInterfaceOrientationsFor: nil)
        XCTAssertEqual(mask, .portrait)
    }

    @MainActor
    func testAppStateRefreshesMarketDataOnForegroundReturnAndPeriodicallyWithoutColdDoubleFetch() async throws {
        let appState = AppState(periodicMarketRefreshIntervalSeconds: 0.08)
        let countAfterInit = appState.marketRefreshCount
        XCTAssertEqual(countAfterInit, 1, "Cold launch should trigger exactly one initial market fetch")

        // Initial .active on cold launch must NOT double-fetch
        appState.handleScenePhaseChange(.active)
        XCTAssertEqual(appState.marketRefreshCount, countAfterInit,
            "Initial .active transition on cold launch must not double-fetch")

        // Transitioning to .background cancels periodic refresh and pauses scene
        appState.handleScenePhaseChange(.background)
        XCTAssertTrue(appState.isScenePaused)

        // Returning to .active triggers a forced refresh immediately
        appState.handleScenePhaseChange(.active)
        XCTAssertFalse(appState.isScenePaused)
        XCTAssertEqual(appState.marketRefreshCount, countAfterInit + 1,
            "Returning to .active after background must trigger a market refresh")
        XCTAssertTrue(appState.lastMarketRefreshWasForced)

        // While active, periodic refresh should fire again after the configured interval
        try await Task.sleep(nanoseconds: 160_000_000)
        let countAfterPeriodic = appState.marketRefreshCount
        XCTAssertGreaterThanOrEqual(countAfterPeriodic, countAfterInit + 2,
            "Periodic refresh must fire while app stays active")

        // Moving back to .background must cancel the periodic refresh loop
        appState.handleScenePhaseChange(.background)
        let countWhenBackgrounded = appState.marketRefreshCount
        try await Task.sleep(nanoseconds: 160_000_000)
        XCTAssertEqual(appState.marketRefreshCount, countWhenBackgrounded,
            "Periodic refresh task must remain cancelled while backgrounded")
    }

    @MainActor
    func testFileImporterSupportsFoldersAndCompanionAssetTypes() {
        let types = GhostlightRootView.supported3DAssetTypes
        XCTAssertTrue(types.contains(.folder), "File importer must allow folder selection for models with companion assets")
        XCTAssertTrue(types.contains(.usdz))
        XCTAssertTrue(types.contains(.image), "File importer must allow co-selecting texture image files")
        if let mtlType = UTType(filenameExtension: "mtl") {
            XCTAssertTrue(types.contains(mtlType), "File importer must allow co-selecting .mtl companion files")
        }
    }

    @MainActor
    func testMotionHandlerIsNonisolatedOnMainQueueAndLaunchConfigIsClean() async {
        // CoreMotion must deliver on the main queue so it cannot trap on a background executor.
        XCTAssertTrue(AppState.motionDeliveryQueue === OperationQueue.main)

        // Even if created on @MainActor and invoked on a background thread, the nonisolated CoreMotion handler must never trap.
        struct SendableHandlerBox: @unchecked Sendable {
            let handler: (CMDeviceMotion?, (any Error)?) -> Void
        }
        let box = SendableHandlerBox(handler: AppState.makeDeviceMotionHandler { _ in })
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            DispatchQueue.global(qos: .userInitiated).async {
                box.handler(nil, nil)
                continuation.resume()
            }
        }

        // Active / background lifecycle transitions must run cleanly without crashing.
        let appState = AppState()
        appState.handleScenePhaseChange(.active)
        XCTAssertFalse(appState.isScenePaused)
        appState.handleScenePhaseChange(.background)
        XCTAssertTrue(appState.isScenePaused)

        // UILaunchScreen must not contain an empty UIColorName string.
        if let launchScreen = Bundle.main.infoDictionary?["UILaunchScreen"] as? [String: Any],
           let colorName = launchScreen["UIColorName"] as? String {
            XCTAssertFalse(colorName.isEmpty, "UILaunchScreen should not specify an empty UIColorName")
        }
    }

    @MainActor
    func testHeaderBillboardStaysInFrontOfWallPanelAcrossClosedAndOpenAngles() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice(), "Expected Metal device in Simulator/device test host")
        let bundled = BundledMarketDataProvider()
        let series = bundled.makeSeries(symbol: "NVDA", timeframe: .oneDay)
        let content = HoloStocksContent(initialSeries: series)

        let testAngles: [Float] = [0.0, 75.0, 90.0, 119.0, 135.0]
        for angle in testAngles {
            var geometry = FoldedStageGeometry()
            geometry.hingeAngleDegrees = angle

            content.rebuildGeometryIfNeeded(device: device, geometry: geometry)

            let headerPos = content.headerBillboardStagePosition
            let wall = geometry.wallPanel
            let signedClearance = simd_dot(wall.normal, headerPos - wall.pa)
            XCTAssertGreaterThan(
                signedClearance,
                0.004,
                "HeaderBillboard at \(angle)° must sit strictly in front of wallPanel (got clearance \(signedClearance) m)"
            )

            // Also verify the top edge of the 8 mm tall billboard clears the wall plane
            let headerTop = headerPos + SIMD3<Float>(0, 0.004, 0)
            let topClearance = simd_dot(wall.normal, headerTop - wall.pa)
            XCTAssertGreaterThan(
                topClearance,
                0.002,
                "Top edge of HeaderBillboard at \(angle)° must clear wallPanel (got \(topClearance) m)"
            )
        }

        // Verify AppState passes 0° raw hinge angle cleanly into FoldedStageGeometry -> .closedCoverDisplay + safe 119° preview
        let appState = AppState()
        appState.handleSystemHingeAngle(degrees: 0.0)
        XCTAssertEqual(appState.rawHingeAngleDegrees, 0.0, accuracy: 1e-4)
        XCTAssertEqual(appState.stageGeometry.posture, .closedCoverDisplay)
        XCTAssertEqual(appState.effectiveHingeAngleDegrees, 119.0, accuracy: 1e-4)
        XCTAssertLessThan(appState.stageGeometry.wallUpDirection.z, 0.0, "Closed cover preview wall must lean back safely at 119°")
    }

    @MainActor
    func testHingeMovementKeepsChartMeshesAndHeaderTextureCachedWhileMaintainingWallClearance() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice(), "Expected Metal device in Simulator/device test host")
        let bundled = BundledMarketDataProvider()
        let series = bundled.makeSeries(symbol: "NVDA", timeframe: .oneDay)
        let content = HoloStocksContent(initialSeries: series)

        var initialGeometry = FoldedStageGeometry()
        initialGeometry.hingeAngleDegrees = 119.0
        content.rebuildGeometryIfNeeded(device: device, geometry: initialGeometry)

        let initialHeaderMesh = try XCTUnwrap(content.cachedHeaderMesh)
        let initialHeaderTexture = try XCTUnwrap(initialHeaderMesh.submeshes.first?.material.albedoTexture)
        let initialBackRailsMesh = try XCTUnwrap(content.cachedBackRailsMesh)
        let initialRibbonMesh = try XCTUnwrap(content.cachedPrimaryRibbonMesh)
        let baselineHeaderZ = content.headerBillboardStagePosition.z
        let baselineRailZ = content.backRailsStageZ

        for angle: Float in [75.0, 90.0, 105.0, 119.0, 135.0] {
            var geometry = FoldedStageGeometry()
            geometry.hingeAngleDegrees = angle
            content.rebuildGeometryIfNeeded(device: device, geometry: geometry)

            // Cached chart meshes and CoreText header texture must NOT be recreated during hinge flexing
            XCTAssertTrue(content.cachedHeaderMesh === initialHeaderMesh, "Header mesh must stay cached at \(angle)°")
            XCTAssertTrue(
                content.cachedHeaderMesh?.submeshes.first?.material.albedoTexture === initialHeaderTexture,
                "Header texture must stay cached at \(angle)°"
            )
            XCTAssertTrue(content.cachedBackRailsMesh === initialBackRailsMesh, "Back rails mesh must stay cached at \(angle)°")
            XCTAssertTrue(content.cachedPrimaryRibbonMesh === initialRibbonMesh, "Primary ribbon mesh must stay cached at \(angle)°")

            // Both HeaderBillboard and BackRails must remain strictly in front of wallPanel
            let wall = geometry.wallPanel
            let headerTop = content.headerBillboardStagePosition + SIMD3<Float>(0, 0.004, 0)
            let railTop = content.backRailsTopStagePosition
            XCTAssertGreaterThan(simd_dot(wall.normal, headerTop - wall.pa), 0.004, "Header must clear wall at \(angle)°")
            XCTAssertGreaterThan(simd_dot(wall.normal, railTop - wall.pa), 0.004, "Back rails must clear wall at \(angle)°")

            if angle == 75.0 {
                XCTAssertGreaterThan(content.headerBillboardStagePosition.z, baselineHeaderZ + 0.004,
                    "Acute 75° hinge must shift HeaderBillboard Z forward via transform")
                XCTAssertGreaterThan(content.backRailsStageZ, baselineRailZ + 0.004,
                    "Acute 75° hinge must shift BackRails Z forward via transform")
            } else if angle >= 90.0 {
                XCTAssertEqual(content.headerBillboardStagePosition.z, baselineHeaderZ, accuracy: 1e-6)
                XCTAssertEqual(content.backRailsStageZ, baselineRailZ, accuracy: 1e-6)
            }
        }
    }

    @MainActor
    func testAppStatePreservesTrackingAcrossInactiveTransitionAndPropagatesLiveDiagnostics() {
        let appState = AppState()

        // Transitioning .active -> .inactive -> .active must not break tracking mode or throw
        appState.handleScenePhaseChange(.active)
        XCTAssertFalse(appState.isScenePaused)

        let modeBeforeInactive = appState.trackingMode
        appState.handleScenePhaseChange(.inactive)
        XCTAssertTrue(appState.isScenePaused)
        XCTAssertEqual(appState.trackingMode, modeBeforeInactive)

        appState.handleScenePhaseChange(.active)
        XCTAssertFalse(appState.isScenePaused)
        XCTAssertEqual(appState.trackingMode, modeBeforeInactive)

        // LiveTrackingDiagnostics must propagate cleanly into AppState.telemetry
        let diag = LiveTrackingDiagnostics(
            trackingBackend: "Inner Cam + Vision",
            captureDeviceLabel: "builtInInnerUltraWideCamera",
            cameraAuthStatus: "Authorized",
            arKitSupported: true,
            isSessionRunning: true,
            rawFrameCount: 42,
            rawFaceCount: 1,
            trackingQuality: "Normal",
            lastError: "none",
            rawClockDeltaMs: 12.5,
            visionOrientationLabel: "leftMirrored",
            rawCameraEyeMm: SIMD3<Float>(10, 20, 350)
        )
        appState.syncLiveDiagnosticsSnapshot(diag)

        XCTAssertEqual(appState.telemetry.trackingBackend, "Inner Cam + Vision")
        XCTAssertEqual(appState.telemetry.captureDeviceLabel, "builtInInnerUltraWideCamera")
        XCTAssertEqual(appState.telemetry.cameraAuthStatus, "Authorized")
        XCTAssertTrue(appState.telemetry.arKitSupported)
        XCTAssertTrue(appState.telemetry.isSessionRunning)
        XCTAssertEqual(appState.telemetry.rawFrameCount, 42)
        XCTAssertEqual(appState.telemetry.rawFaceCount, 1)
        XCTAssertEqual(appState.telemetry.trackingQuality, "Normal")
        XCTAssertEqual(appState.telemetry.lastError, "none")
        XCTAssertEqual(appState.telemetry.rawClockDeltaMs, 12.5, accuracy: 1e-6)
        XCTAssertEqual(appState.telemetry.visionOrientationLabel, "leftMirrored")
        XCTAssertEqual(appState.telemetry.rawCameraEyeMm, SIMD3<Float>(10, 20, 350))

        // On Simulator where live camera is unavailable, tapping Live surfaces a clear status message
        if !ARKitFaceEyeProvider.isLiveTrackingCapable {
            appState.setTrackingMode(.live)
            XCTAssertEqual(appState.trackingMode, .manual)
            XCTAssertNotNil(appState.trackingStatusMessage)
        }
    }

    @MainActor
    func testGoldStandardMonolithDefaultsToSolidTallSculptureAndTurntableZoom() throws {
        let appState = AppState()
        XCTAssertEqual(appState.look, .solid, "Default look must be crisp studio .solid")
        XCTAssertEqual(appState.stageScale, 1.0, accuracy: 1e-5)
        XCTAssertEqual(appState.turntableAngle, 0.0, accuracy: 1e-5)

        // Scale clamps strictly to [0.55, 1.45]
        appState.setStageScale(2.5)
        XCTAssertEqual(appState.stageScale, 1.45, accuracy: 1e-5)
        appState.setStageScale(0.1)
        XCTAssertEqual(appState.stageScale, 0.55, accuracy: 1e-5)

        // Turntable spins smoothly and resets cleanly
        appState.adjustTurntable(deltaRadians: 0.75)
        XCTAssertEqual(appState.turntableAngle, 0.75, accuracy: 1e-5)
        appState.resetTurntableAndScale()
        XCTAssertEqual(appState.turntableAngle, 0.0, accuracy: 1e-5)
        XCTAssertEqual(appState.stageScale, 1.0, accuracy: 1e-5)

        // Compact freestanding 58 mm W × 73 mm H 3D Stock Monolith sits planted on y = 0 near crease
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let geometry = FoldedStageGeometry()
        let content = appState.holoStocksContent
        content.rebuildGeometryIfNeeded(device: device, geometry: geometry)
        let bounds = try XCTUnwrap(content.rootNode.worldBounds())
        XCTAssertLessThanOrEqual(bounds.min.y, 0.001, "Architectural pedestal must sit planted on y = 0")
        XCTAssertGreaterThanOrEqual(bounds.max.y, 0.071, "3D Stock Monolith must reach >= 71 mm height near crease")
    }

    @MainActor
    func testHoloBotContentHeightFloorContactAndHingeDeadband() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let geometry = FoldedStageGeometry()
        let appState = AppState()

        // 1. Built-in Holo Droid switches cleanly via StageMode.droid, sits planted at y = 0, and stands ~70.4 mm tall
        appState.setStageMode(.droid)
        XCTAssertEqual(appState.activeContent.id, "holo-droid")
        XCTAssertEqual(appState.activeContent.title, "Holo Droid")

        let droid = appState.holoBotContent
        droid.rebuildGeometryIfNeeded(device: device, geometry: geometry)
        droid.update(time: 1.25, dt: 1.0 / 120.0, geometry: geometry, calibration: appState.calibrationStore.settings, look: .solid)

        let bounds = try XCTUnwrap(droid.rootNode.worldBounds())
        XCTAssertLessThanOrEqual(bounds.min.y, 0.001, "Holo Droid feet must sit strictly planted on y = 0")
        XCTAssertGreaterThanOrEqual(bounds.max.y, 0.068, "Holo Droid must stand ~70.4 mm tall with 1.10x heroic scale")
        XCTAssertLessThanOrEqual(bounds.max.y, 0.073, "Holo Droid must stay compact near 70.4 mm height")
        XCTAssertGreaterThanOrEqual(bounds.min.z, 0.001, "Holo Droid body and feet must stay strictly clear of the crease (z > 0)")

        // Stage scale & turntable controls propagate cleanly into HoloBotContent
        appState.setStageScale(1.25)
        appState.adjustTurntable(deltaRadians: 0.5)
        XCTAssertEqual(droid.stageScale, 1.25, accuracy: 1e-5)
        XCTAssertEqual(droid.turntableAngle, 0.5, accuracy: 1e-5)
        appState.resetTurntableAndScale()
        XCTAssertEqual(droid.stageScale, 1.0, accuracy: 1e-5)
        XCTAssertEqual(droid.turntableAngle, 0.0, accuracy: 1e-5)

        // 2. UIHinge 0.6° hysteresis deadband filters micro-flutter while passing deliberate folds & closed-cover transitions
        appState.handleSystemHingeAngle(degrees: 118.0)
        XCTAssertEqual(appState.rawHingeAngleDegrees, 118.0, accuracy: 1e-4, "First system hinge reading must pass through immediately")

        appState.handleSystemHingeAngle(degrees: 118.2)
        XCTAssertEqual(appState.rawHingeAngleDegrees, 118.0, accuracy: 1e-4, "0.2° micro-flutter must be filtered by 0.6° deadband")

        appState.handleSystemHingeAngle(degrees: 117.6)
        XCTAssertEqual(appState.rawHingeAngleDegrees, 118.0, accuracy: 1e-4, "0.4° micro-flutter must be filtered by 0.6° deadband")

        appState.handleSystemHingeAngle(degrees: 120.0)
        XCTAssertEqual(appState.rawHingeAngleDegrees, 120.0, accuracy: 1e-4, "Deliberate 2.0° fold must update rawHingeAngleDegrees")

        // Crossing into closed cover (< 15°) must always pass immediately
        appState.handleSystemHingeAngle(degrees: 15.2)
        XCTAssertEqual(appState.rawHingeAngleDegrees, 15.2, accuracy: 1e-4)
        appState.handleSystemHingeAngle(degrees: 14.9)
        XCTAssertEqual(appState.rawHingeAngleDegrees, 14.9, accuracy: 1e-4, "Closed-cover threshold crossing must bypass deadband")
    }

    @MainActor
    func testOptometristEyeExamFlowInstantLensSnapPersistenceAndHUDAutoHide() async throws {
        let appState = AppState(hudAutoHideIntervalSeconds: 0.06)
        appState.calibrationStore.reset()
        defer { appState.calibrationStore.reset() }

        // 1. Start Eye Exam -> presents phoropter, schedules 0 ms snap, switches to recommended content
        appState.startEyeExam()
        XCTAssertTrue(appState.isPhoropterPresented)
        XCTAssertTrue(appState.isSnapEyePendingForTest, "Starting Eye Exam must schedule an immediate 0 ms snap")
        XCTAssertEqual(appState.phoropterSession.stage, .flipX)
        XCTAssertEqual(appState.stageMode, .droid)
        XCTAssertFalse(appState.isHUDAutoHidden)

        // 2. Flipping Lens 1 <-> Lens 2 immediately updates activeRenderCalibration and schedules 0 ms snap
        appState.selectPhoropterLens(.lens1)
        let preview1 = appState.activeRenderCalibration
        appState.selectPhoropterLens(.lens2)
        let preview2 = appState.activeRenderCalibration
        XCTAssertTrue(appState.isSnapEyePendingForTest)
        XCTAssertNotEqual(preview1.flipHorizontalTracking, preview2.flipHorizontalTracking,
            "Flip X stage Lens 1 vs Lens 2 must differ immediately in activeRenderCalibration")

        // 3. Walk through all 7 stages cleanly to completion
        var guardIterations = 0
        while !appState.phoropterSession.isComplete && guardIterations < 40 {
            if appState.phoropterSession.stage == .flipX {
                // Deliberately pick Lens 2 on Flip X so workingSettings differs visibly from default
                appState.choosePhoropterOption(.prefer2)
            } else {
                appState.choosePhoropterOption(.same)
            }
            guardIterations += 1
        }
        XCTAssertTrue(appState.phoropterSession.isComplete, "Eye Exam should converge cleanly across all 7 stages")

        let expectedSaved = appState.phoropterSession.workingSettings
        let prescription = appState.currentPrescriptionLine()
        XCTAssertTrue(prescription.contains("[HoloPrescription]"),
            "Prescription summary must start with [HoloPrescription] marker")

        // 4. Holding for Before previews originalSettings without mutating workingSettings
        appState.selectPhoropterLens(.original)
        XCTAssertEqual(appState.activeRenderCalibration, appState.phoropterSession.originalSettings)

        // 5. Save & Done persists workingSettings to CalibrationStore and dismisses overlay
        appState.applyPhoropterAndDismiss()
        XCTAssertFalse(appState.isPhoropterPresented)
        XCTAssertEqual(appState.calibrationStore.settings, expectedSaved)

        // 6. Auto-hide hides HUD after idle interval and wakes immediately on user interaction
        appState.handleScenePhaseChange(.active)
        XCTAssertFalse(appState.isHUDAutoHidden)
        try await Task.sleep(nanoseconds: 140_000_000)
        XCTAssertTrue(appState.isHUDAutoHidden, "HUD should auto-hide after idle timeout when enabled")
        appState.noteUserInteraction()
        XCTAssertFalse(appState.isHUDAutoHidden, "Any user interaction must wake auto-hidden HUD immediately")
    }

    @MainActor
    func testContinuousAutoRotateAdvancesPausesOnDragAndResumesSmoothly() throws {
        let appState = AppState()
        XCTAssertTrue(appState.isAutoRotateEnabled, "Continuous auto-rotate must default ON")
        XCTAssertEqual(appState.liveTurntableAngle, 0.0, accuracy: 1e-6)

        // 1. Auto-rotate advances liveTurntableAngle cleanly at 0.36 rad/s without firing published turntableAngle
        for _ in 0..<20 {
            appState.stepAutoRotate(dt: 0.05) // 1.0 s total
        }
        XCTAssertEqual(appState.liveTurntableAngle, 0.36, accuracy: 1e-4)
        XCTAssertEqual(appState.turntableAngle, 0.0, accuracy: 1e-6, "Auto-rotate must not trigger SwiftUI @Published turntableAngle churn")

        // 2. Manual turntable drag pauses auto-rotate cleanly
        appState.beginTurntableDrag()
        let angleBeforeDragStep = appState.liveTurntableAngle
        appState.stepAutoRotate(dt: 0.05)
        XCTAssertEqual(appState.liveTurntableAngle, angleBeforeDragStep, accuracy: 1e-6, "Auto-rotate must pause while dragging turntable")

        // 3. Releasing drag resumes smoothly with a 0.8 s ease-in ramp
        appState.endTurntableDrag()
        let angleAtRelease = appState.liveTurntableAngle
        appState.stepAutoRotate(dt: 0.04) // ramp = 0.05 -> partial speed
        let firstDelta = appState.liveTurntableAngle - angleAtRelease
        let fullStep = 0.04 * AppState.autoRotateSpeedRadiansPerSecond
        XCTAssertGreaterThan(firstDelta, 0.0, "Auto-rotate must resume after drag ends")
        XCTAssertLessThan(firstDelta, fullStep * 0.25, "First frame after drag release must ease in smoothly")

        // After 1.0 s of stepping, ramp reaches 1.0 (full speed)
        for _ in 0..<20 {
            appState.stepAutoRotate(dt: 0.05)
        }
        let beforeFullStep = appState.liveTurntableAngle
        appState.stepAutoRotate(dt: 0.04)
        XCTAssertEqual(appState.liveTurntableAngle - beforeFullStep, fullStep, accuracy: 1e-5)

        // 4. Disabling isAutoRotateEnabled stops auto-rotation immediately
        appState.isAutoRotateEnabled = false
        let frozenAngle = appState.liveTurntableAngle
        appState.stepAutoRotate(dt: 0.05)
        XCTAssertEqual(appState.liveTurntableAngle, frozenAngle, accuracy: 1e-6)

        // 5. CalibrationCubeContent rotates the 46 mm cube while keeping the 50 mm floor ruler and crease diagonal fixed
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let geometry = FoldedStageGeometry()
        let cube = appState.calibrationContent
        cube.rebuildGeometryIfNeeded(device: device, geometry: geometry)
        cube.turntableAngle = 0.75
        cube.update(time: 1.0, dt: 1.0 / 60.0, geometry: geometry, calibration: appState.calibrationStore.settings, look: .solid)
        let cubeBounds = try XCTUnwrap(cube.rootNode.worldBounds())
        XCTAssertGreaterThanOrEqual(cubeBounds.max.y, 0.060, "Raised crease-crossing diagonal must reach >= 60 mm height")
    }

    @MainActor
    func testAllRotatingSculpturesStayClearOfCreaseAcrossFull360AndZoom() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let geometry = FoldedStageGeometry()
        let calibration = CalibrationSettings()
        let anglesDeg: [Float] = [0, 45, 90, 135, 180, 225, 270, 315]
        let scales: [Float] = [1.0, 1.45]

        // 1. HoloStocksContent (Single & Compare modes) across all 8 angles × both 1.0× and 1.45× zoom
        let bundled = BundledMarketDataProvider()
        let nvda = bundled.makeSeries(symbol: "NVDA", timeframe: .oneDay)
        let aapl = bundled.makeSeries(symbol: "AAPL", timeframe: .oneDay)
        let spy = bundled.makeSeries(symbol: "SPY", timeframe: .oneDay)
        let stocks = HoloStocksContent(initialSeries: nvda)
        stocks.setCompareSeries([nvda, aapl, spy])
        stocks.rebuildGeometryIfNeeded(device: device, geometry: geometry)

        for compare in [false, true] {
            stocks.compareMode = compare
            stocks.rebuildGeometryIfNeeded(device: device, geometry: geometry)
            for scale in scales {
                stocks.stageScale = scale
                for deg in anglesDeg {
                    stocks.turntableAngle = deg * Float.pi / 180.0
                    stocks.update(time: 0.8, dt: 1.0 / 60.0, geometry: geometry, calibration: calibration, look: .solid)
                    let bounds = try XCTUnwrap(stocks.rootNode.worldBounds())
                    XCTAssertGreaterThanOrEqual(
                        bounds.min.z,
                        0.001,
                        "HoloStocks (compare=\(compare)) at \(deg)° scale \(scale)× crossed crease (min.z=\(bounds.min.z))"
                    )
                    XCTAssertLessThanOrEqual(
                        bounds.max.z,
                        geometry.floorDepthMeters,
                        "HoloStocks (compare=\(compare)) at \(deg)° scale \(scale)× overflowed floor front (max.z=\(bounds.max.z))"
                    )
                }
            }
        }

        // 2. HoloBotContent across all 8 angles × both 1.0× and 1.45× zoom
        let droid = HoloBotContent()
        droid.rebuildGeometryIfNeeded(device: device, geometry: geometry)
        for scale in scales {
            droid.stageScale = scale
            for deg in anglesDeg {
                droid.turntableAngle = deg * Float.pi / 180.0
                droid.update(time: 1.4, dt: 1.0 / 60.0, geometry: geometry, calibration: calibration, look: .solid)
                let bounds = try XCTUnwrap(droid.rootNode.worldBounds())
                XCTAssertGreaterThanOrEqual(
                    bounds.min.z,
                    0.001,
                    "HoloBot at \(deg)° scale \(scale)× crossed crease (min.z=\(bounds.min.z))"
                )
                XCTAssertLessThanOrEqual(
                    bounds.max.z,
                    geometry.floorDepthMeters,
                    "HoloBot at \(deg)° scale \(scale)× overflowed floor front (max.z=\(bounds.max.z))"
                )
            }
        }

        // 3. CalibrationCubeContent rotating 46 mm cube across all 8 angles
        let cube = CalibrationCubeContent()
        cube.rebuildGeometryIfNeeded(device: device, geometry: geometry)
        for deg in anglesDeg {
            cube.turntableAngle = deg * Float.pi / 180.0
            cube.update(time: 0.5, dt: 1.0 / 60.0, geometry: geometry, calibration: calibration, look: .solid)
            let bounds = try XCTUnwrap(cube.rotatingCubeWorldBounds)
            XCTAssertGreaterThanOrEqual(
                bounds.min.z,
                0.001,
                "CalibrationCube at \(deg)° crossed crease (min.z=\(bounds.min.z))"
            )
            XCTAssertLessThanOrEqual(
                bounds.max.z,
                geometry.floorDepthMeters,
                "CalibrationCube at \(deg)° overflowed floor front (max.z=\(bounds.max.z))"
            )
        }
    }

    @MainActor
    func testFramingLockAlsoGuardsManualOrbitAndCalibrationZoom() {
        let state = AppState()
        state.trackingMode = .manual
        state.setStageMode(.droid)
        let originalEye = state.manualEyeProvider.currentEyeMeters
        defer { state.calibrationStore.settings.manualEyeMeters = originalEye }
        state.handleFloorDrag(point: .zero, delta: SIMD2<Float>(0.1, 0), phase: .changed)
        let eye = state.manualEyeProvider.currentEyeMeters
        XCTAssertNotEqual(eye, originalEye)
        state.isFramingLocked = true
        state.handleFloorDrag(point: .zero, delta: .zero, phase: .ended)
        XCTAssertEqual(state.calibrationStore.settings.manualEyeMeters, eye)
        state.handleFloorDrag(point: .zero, delta: SIMD2<Float>(0.1, 0.1), phase: .changed)
        XCTAssertEqual(state.manualEyeProvider.currentEyeMeters, eye)
        state.setStageMode(.calibration)
        state.handleFloorPinch(scale: 1.2)
        XCTAssertEqual(state.manualEyeProvider.currentEyeMeters, eye)
    }

    @MainActor
    func testFramingLockPreventsPinchWithoutPausingAutoRotation() {
        let state = AppState()
        state.setStageMode(.droid)
        state.handleFloorPinch(scale: 1.2)
        XCTAssertEqual(state.stageScale, 1.2)
        state.beginTurntableDrag()
        state.isFramingLocked = true
        state.handleFloorPinch(scale: 0.5)
        XCTAssertEqual(state.stageScale, 1.2)
        state.syncActiveContentTransformsForRender(dt: 0.04, timestamp: 1)
        XCTAssertGreaterThan(state.liveTurntableAngle, 0)
        state.isFramingLocked = false
        state.handleFloorPinch(scale: 0.75)
        XCTAssertEqual(state.stageScale, 0.9, accuracy: 1e-6)
    }

    @MainActor
    func testImportedAssetFloorDragRotationPersistsAcrossRenderFrames() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let boxMesh = try XCTUnwrap(ProceduralPrimitives.makeBox(device: device, size: SIMD3<Float>(0.03, 0.03, 0.03)))
        let modelRoot = StageNode(name: "TestAssetBox", mesh: boxMesh)
        let record = ImportedAssetRecord(name: "TestBox", fileName: "test.obj", fileExtension: "obj", triangleCount: 12)
        let assetContent = ImportedAssetContent(record: record, modelRoot: modelRoot, upAxis: .yUp)

        let appState = AppState()
        appState.setActiveImportedContentForTest(assetContent)
        appState.setStageMode(.assets)

        // 1. With auto-rotate OFF, dragging horizontally must persist across subsequent render frames
        appState.isAutoRotateEnabled = false
        appState.handleFloorDrag(point: SIMD2<Float>(0.5, 0.5), delta: .zero, phase: .began)
        appState.handleFloorDrag(point: SIMD2<Float>(0.65, 0.5), delta: SIMD2<Float>(0.15, 0.0), phase: .changed)
        appState.handleFloorDrag(point: SIMD2<Float>(0.65, 0.5), delta: .zero, phase: .ended)

        let draggedYaw = assetContent.yawAngle
        XCTAssertGreaterThan(abs(draggedYaw), 0.5, "Horizontal floor drag must rotate imported asset yaw")

        appState.handleFloorDrag(point: .zero, delta: .zero, phase: .began)
        appState.isFramingLocked = true
        appState.handleFloorDrag(point: .zero, delta: SIMD2<Float>(0.2, 0.2), phase: .changed)
        appState.handleFloorDrag(point: .zero, delta: .zero, phase: .ended)
        XCTAssertEqual(assetContent.yawAngle, draggedYaw)
        XCTAssertEqual(assetContent.pitchAngle, 0)
        appState.isAutoRotateEnabled = true
        appState.stepAutoRotate(dt: 0.04)
        let firstStep = appState.liveTurntableAngle - draggedYaw
        appState.handleFloorDrag(point: .zero, delta: .zero, phase: .ended)
        appState.stepAutoRotate(dt: 0.04)
        XCTAssertGreaterThan(appState.liveTurntableAngle - draggedYaw, 2 * firstStep)
        appState.isAutoRotateEnabled = false
        appState.adjustTurntable(deltaRadians: draggedYaw - appState.liveTurntableAngle)
        appState.isFramingLocked = false
        XCTAssertEqual(appState.liveTurntableAngle, draggedYaw, accuracy: 1e-5)

        // Simulate multiple render frames after drag ends
        for step in 1...10 {
            appState.syncActiveContentTransformsForRender(dt: 1.0 / 60.0, timestamp: Double(step) * (1.0 / 60.0))
        }
        XCTAssertEqual(assetContent.yawAngle, draggedYaw, accuracy: 1e-5,
            "Render frame sync must preserve imported asset floor-drag rotation when auto-rotate is off")

        // 2. With auto-rotate ON, subsequent render frames continue smoothly from the dragged yaw (never resetting to 0)
        appState.isAutoRotateEnabled = true
        for step in 11...40 {
            appState.syncActiveContentTransformsForRender(dt: 1.0 / 60.0, timestamp: Double(step) * (1.0 / 60.0))
        }
        XCTAssertGreaterThan(assetContent.yawAngle, draggedYaw + 0.05,
            "Auto-rotate must resume forward from the dragged imported asset yaw")
        XCTAssertEqual(assetContent.yawAngle, appState.liveTurntableAngle, accuracy: 1e-5)
    }

    @MainActor
    func testPacedTurntableAngleSyncsDialDuringAutoRotation() {
        let appState = AppState()
        XCTAssertTrue(appState.isAutoRotateEnabled)
        XCTAssertEqual(appState.turntableAngle, 0.0, accuracy: 1e-6)

        // Initial sub-50 ms ticks advance liveTurntableAngle cleanly without churning turntableAngle every frame
        appState.syncActiveContentTransformsForRender(dt: 0.01, timestamp: 0.01)
        appState.syncActiveContentTransformsForRender(dt: 0.01, timestamp: 0.02)
        XCTAssertGreaterThan(appState.liveTurntableAngle, 0.005)
        XCTAssertEqual(appState.turntableAngle, 0.0, accuracy: 1e-6,
            "Dial angle must stay paced and not republish within the 50 ms throttle window")

        // Crossing >= 0.05 s publishes the live angle to the dial
        appState.syncActiveContentTransformsForRender(dt: 0.04, timestamp: 0.06)
        XCTAssertEqual(appState.turntableAngle, appState.liveTurntableAngle, accuracy: 1e-6,
            "FrostedTurntableArc dial must track auto-rotation at the paced cadence")

        // While HUD is hidden for filming, dial stays quiet; liveTurntableAngle still advances
        let angleBeforeHide = appState.turntableAngle
        appState.isHUDHiddenForFilming = true
        appState.syncActiveContentTransformsForRender(dt: 0.05, timestamp: 0.20)
        appState.syncActiveContentTransformsForRender(dt: 0.05, timestamp: 0.30)
        XCTAssertEqual(appState.turntableAngle, angleBeforeHide, accuracy: 1e-6)
        XCTAssertGreaterThan(appState.liveTurntableAngle, angleBeforeHide + 0.02)

        // Unhiding HUD resumes paced dial sync immediately on next eligible tick
        appState.isHUDHiddenForFilming = false
        appState.syncActiveContentTransformsForRender(dt: 0.05, timestamp: 0.40)
        XCTAssertEqual(appState.turntableAngle, appState.liveTurntableAngle, accuracy: 1e-6)
    }

    // MARK: - Holo Mirror AppState Wiring Regressions (Stale Frame, Source Switch, Mode Restore, Safe Staging)

    private static func makeMinimalValidTriangleGLB() throws -> Data {
        var bin = Data()
        func appendF32(_ v: Float) {
            var le = v.bitPattern.littleEndian
            withUnsafeBytes(of: &le) { bin.append(contentsOf: $0) }
        }
        func appendU16(_ v: UInt16) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { bin.append(contentsOf: $0) }
        }
        func appendU32(_ v: UInt32, to data: inout Data) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        // 3 positions (36 B) + 3 normals (36 B) + 3 UInt16 indices (6 B + 2 B pad)
        for p: SIMD3<Float> in [SIMD3(0, 0, 0), SIMD3(0.1, 0, 0), SIMD3(0, 0.1, 0)] {
            appendF32(p.x); appendF32(p.y); appendF32(p.z)
        }
        for _ in 0..<3 {
            appendF32(0); appendF32(0); appendF32(1)
        }
        appendU16(0); appendU16(1); appendU16(2); appendU16(0)

        let jsonObj: [String: Any] = [
            "asset": ["version": "2.0"],
            "scene": 0,
            "scenes": [["nodes": [0]]],
            "nodes": [["name": "MinimalHead", "mesh": 0]],
            "meshes": [[
                "name": "MinimalTri",
                "primitives": [[
                    "attributes": ["POSITION": 0, "NORMAL": 1],
                    "indices": 2
                ]]
            ]],
            "buffers": [["byteLength": bin.count]],
            "bufferViews": [
                ["buffer": 0, "byteOffset": 0, "byteLength": 36],
                ["buffer": 0, "byteOffset": 36, "byteLength": 36],
                ["buffer": 0, "byteOffset": 72, "byteLength": 6]
            ],
            "accessors": [
                ["bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [0.1, 0.1, 0]],
                ["bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"],
                ["bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"]
            ]
        ]

        var jsonData = try JSONSerialization.data(withJSONObject: jsonObj)
        while jsonData.count % 4 != 0 { jsonData.append(0x20) }
        while bin.count % 4 != 0 { bin.append(0x00) }

        let total = 12 + 8 + jsonData.count + 8 + bin.count
        var glb = Data()
        appendU32(0x4654_6C67, to: &glb)
        appendU32(2, to: &glb)
        appendU32(UInt32(total), to: &glb)
        appendU32(UInt32(jsonData.count), to: &glb)
        appendU32(0x4E4F_534A, to: &glb)
        glb.append(jsonData)
        appendU32(UInt32(bin.count), to: &glb)
        appendU32(0x004E_4942, to: &glb)
        glb.append(bin)
        return glb
    }

    @MainActor
    func testMirrorStaleLiveFrameEasesToNeutralSourceSwitchResetsAndCancelPreservesBaseline() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("HoloMirrorStaleTest-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let appState = AppState(mirrorAvatarsDirectory: tempDir)
        appState.setStageMode(.mirror)
        appState.holoMirrorContent.rebuildGeometryIfNeeded(device: device, geometry: appState.stageGeometry)

        func skinBlendshapeWeight(_ shape: ARKitBlendShapeIndex) -> Float {
            func find(_ node: StageNode) -> [Float]? {
                if let w = node.blendshapeWeights { return w }
                for c in node.children {
                    if let hit = find(c) { return hit }
                }
                return nil
            }
            return find(appState.holoMirrorContent.rootNode)?[shape.rawValue] ?? -1.0
        }

        // 1. Live ARKit frame at t = 10.0 sets a strong jawOpen (symmetric & invariant to L/R mirroring).
        var live = AvatarTrackingFrame.neutral
        live.timestamp = 10.0
        live.isTracked = true
        live.source = .arkitTrueDepth
        live.trackingConfidence = 0.95
        live[.jawOpen] = 0.90
        appState.arkitEyeProvider.setAvatarTrackingFrameForTesting(live)
        appState.stepMirrorTracking(eyeStagePos: SIMD3(0, 0.23, 0.42), presentationTimestamp: 10.0, animationTime: 10.0)
        XCTAssertGreaterThan(skinBlendshapeWeight(.jawOpen), 0.70)

        // 2. Freeze raw.timestamp = 10.0 while display presentationTimestamp advances past 0.25s staleness + 0.20s hold + 0.60s ease.
        // The bust must NOT stay frozen at 0.90 jawOpen; it must ease cleanly back to neutral.
        for step in 1...65 {
            let ts = 10.0 + Double(step) * 0.02 // ends at 11.30 (1.30s stale)
            appState.stepMirrorTracking(eyeStagePos: SIMD3(0, 0.23, 0.42), presentationTimestamp: ts, animationTime: Float(ts))
        }
        XCTAssertLessThan(skinBlendshapeWeight(.jawOpen), 0.05,
            "Stale live frame (> 0.25 s) must transition to untracked and ease cleanly to neutral")

        // 3. Complete 1s neutral calibration on ARKit, then switch source to Vision -> must reset filter & clear ARKit calibration.
        live.timestamp = 12.0
        appState.arkitEyeProvider.setAvatarTrackingFrameForTesting(live)
        appState.stepMirrorTracking(eyeStagePos: SIMD3(0, 0.23, 0.42), presentationTimestamp: 12.0, animationTime: 12.0)
        appState.calibrateMirrorNeutral()
        XCTAssertTrue(appState.isCalibratingMirrorNeutral)
        for step in 1...60 {
            var s = live
            s.timestamp = 12.0 + Double(step) * 0.02
            appState.arkitEyeProvider.setAvatarTrackingFrameForTesting(s)
            appState.stepMirrorTracking(eyeStagePos: SIMD3(0, 0.23, 0.42), presentationTimestamp: s.timestamp, animationTime: Float(s.timestamp))
        }
        XCTAssertFalse(appState.isCalibratingMirrorNeutral)
        XCTAssertTrue(appState.hasMirrorNeutralCalibration)

        var visionFrame = AvatarTrackingFrame.neutral
        visionFrame.timestamp = 13.5
        visionFrame.isTracked = true
        visionFrame.source = .visionLandmarks
        visionFrame.trackingConfidence = 0.85
        visionFrame[.mouthSmileLeft] = 0.45
        appState.arkitEyeProvider.setAvatarTrackingFrameForTesting(visionFrame)
        appState.stepMirrorTracking(eyeStagePos: SIMD3(0, 0.23, 0.42), presentationTimestamp: 13.5, animationTime: 13.5)
        XCTAssertEqual(appState.mirrorTrackingSource, .visionLandmarks)
        XCTAssertFalse(appState.hasMirrorNeutralCalibration,
            "Switching tracking source ARKit -> Vision must clear incompatible neutral calibration")

        // 4. Lock a Vision calibration, start re-calibration, then cancel -> stops calibrating while keeping stored baseline!
        appState.calibrateMirrorNeutral()
        for step in 1...60 {
            var s = visionFrame
            s.timestamp = 13.5 + Double(step) * 0.02
            appState.arkitEyeProvider.setAvatarTrackingFrameForTesting(s)
            appState.stepMirrorTracking(eyeStagePos: SIMD3(0, 0.23, 0.42), presentationTimestamp: s.timestamp, animationTime: Float(s.timestamp))
        }
        XCTAssertTrue(appState.hasMirrorNeutralCalibration)

        appState.calibrateMirrorNeutral()
        XCTAssertTrue(appState.isCalibratingMirrorNeutral)
        appState.cancelMirrorNeutralCalibration()
        XCTAssertFalse(appState.isCalibratingMirrorNeutral)
        XCTAssertFalse(appState.avatarExpressionFilter.isCalibratingNeutral)
        XCTAssertTrue(appState.hasMirrorNeutralCalibration,
            "Cancelling a re-calibration must preserve the existing neutral baseline")

        appState.arkitEyeProvider.setAvatarTrackingFrameForTesting(nil)
    }

    @MainActor
    func testMirrorEntryAndExitRestoresAutoRotateLookAndTurntableWithoutLeaking() {
        let appState = AppState()
        appState.setStageMode(.stocks)
        appState.isAutoRotateEnabled = true
        appState.look = .solid
        appState.adjustTurntable(deltaRadians: 0.85)
        XCTAssertEqual(appState.liveTurntableAngle, 0.85, accuracy: 1e-5)

        // Enter Mirror: disables auto-rotate, switches to Hologram, faces bust straight forward (0 rad).
        appState.setStageMode(.mirror)
        XCTAssertFalse(appState.isAutoRotateEnabled)
        XCTAssertEqual(appState.look, .hologram)
        XCTAssertEqual(appState.liveTurntableAngle, 0.0, accuracy: 1e-5)
        XCTAssertEqual(appState.turntableAngle, 0.0, accuracy: 1e-5)

        // Exit back to Stocks without mutating those settings in Mirror: all three restore cleanly!
        appState.setStageMode(.stocks)
        XCTAssertTrue(appState.isAutoRotateEnabled, "Auto-rotate must restore when leaving Mirror")
        XCTAssertEqual(appState.look, .solid, "Pre-Mirror look must restore when leaving Mirror")
        XCTAssertEqual(appState.liveTurntableAngle, 0.85, accuracy: 1e-5, "Pre-Mirror turntable must restore when leaving Mirror")
        XCTAssertEqual(appState.turntableAngle, 0.85, accuracy: 1e-5)
        XCTAssertEqual(appState.holoStocksContent.turntableAngle, 0.85, accuracy: 1e-5)

        // Enter Mirror again, explicitly toggle look to Solid while in Mirror, then exit -> user's look choice is respected.
        appState.setStageMode(.mirror)
        XCTAssertEqual(appState.look, .hologram)
        appState.toggleLook()
        XCTAssertEqual(appState.look, .solid)
        appState.setStageMode(.droid)
        XCTAssertEqual(appState.look, .solid)
        XCTAssertTrue(appState.isAutoRotateEnabled)
        XCTAssertEqual(appState.holoBotContent.turntableAngle, 0.85, accuracy: 1e-5)
    }

    @MainActor
    func testMirrorImportGLBFolderFilteringSingleGLTFErrorAndCorruptManifestCleanup() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in test environment")
        }

        XCTAssertTrue(GhostlightRootView.supportedMirrorAvatarTypes.contains(.folder))
        if let glbUT = UTType(filenameExtension: "glb") {
            XCTAssertTrue(GhostlightRootView.supportedMirrorAvatarTypes.contains(glbUT))
        }

        let fm = FileManager.default
        let tempRoot = fm.temporaryDirectory.appendingPathComponent("HoloMirrorSafeImport-\(UUID().uuidString)", isDirectory: true)
        defer { try? fm.removeItem(at: tempRoot) }
        try fm.createDirectory(at: tempRoot, withIntermediateDirectories: true)

        let mirrorDir = tempRoot.appendingPathComponent("MirrorAvatars", isDirectory: true)
        let sourceFolder = tempRoot.appendingPathComponent("DownloadsSample", isDirectory: true)
        try fm.createDirectory(at: sourceFolder, withIntermediateDirectories: true)

        // 1. Folder containing a self-contained .glb PLUS unrelated sibling files: only the .glb may be staged!
        let glbData = try Self.makeMinimalValidTriangleGLB()
        try glbData.write(to: sourceFolder.appendingPathComponent("Hero.glb"))
        try Data(repeating: 0xAA, count: 4096).write(to: sourceFolder.appendingPathComponent("unrelated_movie.mp4"))
        try Data(repeating: 0xBB, count: 4096).write(to: sourceFolder.appendingPathComponent("notes.txt"))
        try Data(repeating: 0xCC, count: 4096).write(to: sourceFolder.appendingPathComponent("stray.png"))

        XCTAssertTrue(AppState.selectionTargetsGLBAvatar([sourceFolder]))

        let appState = AppState(mirrorAvatarsDirectory: mirrorDir)
        try await appState.loadAndInstallMirrorAvatar(from: [sourceFolder])
        XCTAssertTrue(appState.mirrorHasCustomAvatar)
        XCTAssertEqual(appState.mirrorAvatarName, "Hero")

        // Verify MirrorAvatars is excluded from iCloud backup and ONLY the .glb was copied into the avatar folder.
        let backupValues = try mirrorDir.resourceValues(forKeys: [.isExcludedFromBackupKey])
        XCTAssertEqual(backupValues.isExcludedFromBackup, true, "MirrorAvatars directory must be excluded from backup")

        let manifestData = try Data(contentsOf: mirrorDir.appendingPathComponent("active.json"))
        let manifestJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: manifestData) as? [String: String])
        let relPath = try XCTUnwrap(manifestJSON["relativePath"])
        let folderID = try XCTUnwrap(relPath.split(separator: "/").first).description
        let stagedContents = try fm.contentsOfDirectory(atPath: mirrorDir.appendingPathComponent(folderID).path)
        XCTAssertEqual(stagedContents, ["Hero.glb"], "Self-contained .glb import must copy ONLY the .glb file")

        // 2. Single .gltf referencing an unreadable/missing .bin must throw an explicit folder/.glb guidance error
        let brokenGLTFDir = tempRoot.appendingPathComponent("BrokenGLTF", isDirectory: true)
        try fm.createDirectory(at: brokenGLTFDir, withIntermediateDirectories: true)
        let brokenGLTF = """
        {"asset":{"version":"2.0"},"buffers":[{"uri":"missing_geometry.bin","byteLength":36}]}
        """
        let brokenGLTFURL = brokenGLTFDir.appendingPathComponent("avatar.gltf")
        try brokenGLTF.write(to: brokenGLTFURL, atomically: true, encoding: .utf8)

        do {
            try await appState.loadAndInstallMirrorAvatar(from: [brokenGLTFURL])
            XCTFail("Expected missing external .bin in single .gltf import to throw explicit error")
        } catch {
            let msg = error.localizedDescription.lowercased()
            XCTAssertTrue(msg.contains("select the folder") && msg.contains(".glb"),
                "Expected folder/.glb guidance error, got: \(error.localizedDescription)")
        }

        // Also verify ImportedAssetLibrary gives the same explicit folder/.glb error for single .gltf missing .bin
        let libDir = tempRoot.appendingPathComponent("AssetLib", isDirectory: true)
        let library = ImportedAssetLibrary(storageDirectory: libDir)
        do {
            _ = try await library.importFile(at: brokenGLTFURL, device: device)
            XCTFail("Expected ImportedAssetLibrary single .gltf with missing .bin to throw explicit error")
        } catch {
            let msg = error.localizedDescription.lowercased()
            XCTAssertTrue(msg.contains("select the folder") && msg.contains(".glb"),
                "Expected folder/.glb guidance error in ImportedAssetLibrary, got: \(error.localizedDescription)")
        }

        // 3. Corrupt cached avatar on relaunch must delete active.json so future launches don't loop on corrupt data
        let corruptDir = tempRoot.appendingPathComponent("CorruptMirrorAvatars", isDirectory: true)
        let corruptSub = corruptDir.appendingPathComponent("corrupt-id", isDirectory: true)
        try fm.createDirectory(at: corruptSub, withIntermediateDirectories: true)
        try Data("NOT A VALID GLB".utf8).write(to: corruptSub.appendingPathComponent("bad.glb"))
        let corruptManifest = #"{"relativePath":"corrupt-id/bad.glb","displayName":"Bad"}"#
        let corruptManifestURL = corruptDir.appendingPathComponent("active.json")
        try corruptManifest.write(to: corruptManifestURL, atomically: true, encoding: .utf8)

        let relaunched = AppState(mirrorAvatarsDirectory: corruptDir)
        for _ in 0..<40 where fm.fileExists(atPath: corruptManifestURL.path) {
            try await Task.sleep(nanoseconds: 25_000_000)
        }
        XCTAssertFalse(fm.fileExists(atPath: corruptManifestURL.path),
            "Corrupt persisted Mirror avatar must delete active.json on restore failure")
        XCTAssertFalse(relaunched.mirrorHasCustomAvatar)

        // 4. Overlapping import + reset race: reset during an in-flight import must NOT let the stale import commit active.json
        let raceDir = tempRoot.appendingPathComponent("RaceMirrorAvatars", isDirectory: true)
        let raceState = AppState(mirrorAvatarsDirectory: raceDir)
        let glbPath = sourceFolder.appendingPathComponent("Hero.glb")
        let importTask = Task { @MainActor in
            try? await raceState.loadAndInstallMirrorAvatar(from: [glbPath])
        }
        // Yield once so detached staging starts, then reset before it finishes committing on MainActor.
        await Task.yield()
        raceState.resetMirrorToBuiltInBust()
        await importTask.value
        XCTAssertFalse(raceState.mirrorHasCustomAvatar, "Superseded import must not install after resetMirrorToBuiltInBust")
        XCTAssertFalse(raceState.isImportingMirrorAvatar)
        XCTAssertFalse(fm.fileExists(atPath: raceDir.appendingPathComponent("active.json").path),
            "Superseded import must not persist active.json after reset")
    }

    @MainActor
    func testTPoseFullBodyAvatarClassifiedAsBustFramingNotShrunkFullBody() {
        func translate(_ p: SIMD3<Float>) -> simd_float4x4 {
            var m = matrix_identity_float4x4
            m.columns.3 = SIMD4<Float>(p.x, p.y, p.z, 1.0)
            return m
        }

        // 1. T-pose full-body avatar with outstretched arms (width = 1.70 m ≈ height = 1.80 m, ratio = 1.06 < 2.2)
        let fullBodyPositions: [SIMD3<Float>] = [
            SIMD3(0.0, 0.95, 0.0),   // 0: Hips
            SIMD3(0.0, 1.15, 0.0),   // 1: Spine
            SIMD3(0.0, 1.52, 0.0),   // 2: Neck
            SIMD3(0.0, 1.65, 0.0),   // 3: Head
            SIMD3(-0.12, 0.0, 0.0),  // 4: LeftFoot
            SIMD3(0.12, 0.0, 0.0)    // 5: RightFoot
        ]
        let fullBodySkel = AvatarSkeleton(
            jointNames: ["Hips", "Spine", "Neck", "Head", "LeftFoot", "RightFoot"],
            parentIndices: [-1, 0, 1, 2, 0, 0],
            inverseBindMatrices: fullBodyPositions.map { translate(-$0) },
            localBindTransforms: fullBodyPositions.map { translate($0) },
            globalBindTransforms: fullBodyPositions.map { translate($0) },
            hipsIndex: 0,
            spineIndex: 1,
            neckIndex: 2,
            headIndex: 3
        )
        let tPoseAsset = LoadedAvatarAsset(
            name: "TPoseHero",
            rootNode: StageNode(name: "TPoseRoot"),
            parts: [],
            skeletons: [fullBodySkel],
            totalTriangles: 1200,
            matchedMorphChannels: 52,
            localBoundsMin: SIMD3<Float>(-0.85, 0.0, -0.15),
            localBoundsMax: SIMD3<Float>(0.85, 1.80, 0.15)
        )

        XCTAssertTrue(
            HoloMirrorContent.isFullBodyRig(asset: tPoseAsset, skeleton: fullBodySkel, headPos: SIMD3(0, 1.65, 0)),
            "Wide T-pose full-body rig (height/width ≈ 1.06) must be recognized as full-body via skeleton joints"
        )

        let transform = HoloMirrorContent.computeBustFramingTransform(for: tPoseAsset, isCustom: true)
        let appliedScale = simd_length(SIMD3<Float>(transform.columns.0.x, transform.columns.0.y, transform.columns.0.z))
        // Fallback full-body shrink into 56 mm width would be ~0.0329; bust framing scales head prominently (~0.0837)!
        XCTAssertGreaterThan(appliedScale, 0.070,
            "T-pose full-body avatar must be framed as a prominent head-and-shoulders bust, not shrunk into 56 mm width")

        let crownMapped = transform * SIMD4<Float>(0.0, 1.80, 0.0, 1.0)
        XCTAssertEqual(crownMapped.y, HoloMirrorContent.bustCrownYMeters, accuracy: 1e-4,
            "Crown of T-pose full-body avatar must land cleanly at bustCrownYMeters (64 mm)")

        let headMapped = transform * SIMD4<Float>(0.0, 1.65, 0.0, 1.0)
        XCTAssertGreaterThan(headMapped.y, 0.045,
            "Head joint of T-pose full-body avatar must sit prominently above the crease horizon")

        // 2. T-pose full-body rig with ONLY Hips + Spine + Head joints (no foot bones, leg mesh reaches y = 0)
        let hipsOnlyPositions: [SIMD3<Float>] = [
            SIMD3(0.0, 0.95, 0.0),
            SIMD3(0.0, 1.25, 0.0),
            SIMD3(0.0, 1.65, 0.0)
        ]
        let hipsOnlySkel = AvatarSkeleton(
            jointNames: ["Hips", "Spine", "Head"],
            parentIndices: [-1, 0, 1],
            inverseBindMatrices: hipsOnlyPositions.map { translate(-$0) },
            localBindTransforms: hipsOnlyPositions.map { translate($0) },
            globalBindTransforms: hipsOnlyPositions.map { translate($0) },
            hipsIndex: 0,
            spineIndex: 1,
            headIndex: 2
        )
        let hipsOnlyTPose = LoadedAvatarAsset(
            name: "TPoseHipsOnly",
            rootNode: StageNode(name: "TPoseHipsOnlyRoot"),
            parts: [],
            skeletons: [hipsOnlySkel],
            totalTriangles: 800,
            matchedMorphChannels: 52,
            localBoundsMin: SIMD3<Float>(-0.90, 0.0, -0.15),
            localBoundsMax: SIMD3<Float>(0.90, 1.80, 0.15)
        )
        XCTAssertTrue(
            HoloMirrorContent.isFullBodyRig(asset: hipsOnlyTPose, skeleton: hipsOnlySkel, headPos: SIMD3(0, 1.65, 0)),
            "T-pose rig with Hips at mid-body and leg mesh down to y=0 must also classify as full-body"
        )

        // 3. Genuine shoulders bust (height = 0.48 m, head joint at 0.29 m -> 60% of height) must NOT be misclassified
        let bustPositions: [SIMD3<Float>] = [
            SIMD3(0.0, 0.14, 0.0), // Chest
            SIMD3(0.0, 0.24, 0.0), // Neck
            SIMD3(0.0, 0.29, 0.0)  // Head
        ]
        let bustSkel = AvatarSkeleton(
            jointNames: ["Chest", "Neck", "Head"],
            parentIndices: [-1, 0, 1],
            inverseBindMatrices: bustPositions.map { translate(-$0) },
            localBindTransforms: bustPositions.map { translate($0) },
            globalBindTransforms: bustPositions.map { translate($0) },
            chestIndex: 0,
            neckIndex: 1,
            headIndex: 2
        )
        let bustAsset = LoadedAvatarAsset(
            name: "ShouldersBust",
            rootNode: StageNode(name: "BustRoot"),
            parts: [],
            skeletons: [bustSkel],
            totalTriangles: 600,
            matchedMorphChannels: 52,
            localBoundsMin: SIMD3<Float>(-0.22, 0.0, -0.15),
            localBoundsMax: SIMD3<Float>(0.22, 0.48, 0.15)
        )
        XCTAssertFalse(
            HoloMirrorContent.isFullBodyRig(asset: bustAsset, skeleton: bustSkel, headPos: SIMD3(0, 0.29, 0)),
            "Genuine head-and-shoulders bust must not be misclassified as full-body"
        )
    }

    @MainActor
    func testAppStatePhoropterSliderUndoGestureAndDiscreteStepperHooks() {
        let appState = AppState()
        appState.calibrationStore.reset()
        defer { appState.calibrationStore.reset() }

        appState.startEyeExam(initialTab: .lab)
        XCTAssertFalse(appState.phoropterSession.canUndo, "Fresh Dial Lab session must start with empty undo stack")

        let initialLock = appState.phoropterSession.workingSettings.centerLockStrength
        let initialDepth = appState.phoropterSession.workingSettings.stageDepthOffsetMeters

        // 1. Continuous slider drag produces a single undo snapshot reversible in one Undo tap
        appState.beginPhoropterSliderEdit()
        appState.setPhoropterCenterLockStrength(0.25)
        appState.setPhoropterCenterLockStrength(0.45)
        appState.setPhoropterCenterLockStrength(0.65)
        appState.setPhoropterCenterLockStrength(0.85)
        appState.endPhoropterSliderEdit()

        XCTAssertTrue(appState.phoropterSession.canUndo, "Slider drag must push an undo snapshot")
        XCTAssertEqual(appState.phoropterSession.workingSettings.centerLockStrength, 0.85, accuracy: 1e-4)

        // 2. Subsequent discrete stepper tap pushes its own snapshot so Undo reverses ONLY the stepper edit first
        let targetDepth: Float = (abs(initialDepth - 0.012) > 0.004) ? 0.012 : -0.012
        appState.setPhoropterStageDepthOffsetMeters(targetDepth)
        XCTAssertEqual(appState.phoropterSession.workingSettings.stageDepthOffsetMeters, targetDepth, accuracy: 1e-5)

        appState.undoPhoropterStep()
        XCTAssertEqual(appState.phoropterSession.workingSettings.stageDepthOffsetMeters, initialDepth, accuracy: 1e-5,
            "First Undo must reverse only the latest discrete stepper adjustment")
        XCTAssertEqual(appState.phoropterSession.workingSettings.centerLockStrength, 0.85, accuracy: 1e-4,
            "First Undo must preserve the earlier slider drag tuning")

        // 3. Second Undo reverts the entire slider drag back to the initial value cleanly
        appState.undoPhoropterStep()
        XCTAssertEqual(appState.phoropterSession.workingSettings.centerLockStrength, initialLock, accuracy: 1e-4,
            "Second Undo must cleanly revert the entire slider drag")
        XCTAssertFalse(appState.phoropterSession.canUndo)
    }

    @MainActor
    func testMirrorStrongToothySmilePreservesLipWeightsDespiteMouthPress() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let geometry = FoldedStageGeometry()
        let content = HoloMirrorContent()
        content.rebuildGeometryIfNeeded(device: device, geometry: geometry)

        func activeSkinWeights() -> [Float]? {
            func find(_ node: StageNode) -> [Float]? {
                if let w = node.blendshapeWeights { return w }
                for child in node.children {
                    if let hit = find(child) { return hit }
                }
                return nil
            }
            return find(content.rootNode)
        }

        // 1. Strong toothy smile (smileAvg = 0.70 >= toothySmileThreshold) with closed jaw and mouthPress avg 0.25
        // must preserve all four lip-raising/lip-lowering weights rather than sealing them shut.
        var toothySmile = AvatarTrackingFrame.neutral
        toothySmile.isTracked = true
        toothySmile.isExpressionFiltered = true
        toothySmile.timestamp = 1.0
        toothySmile[.jawOpen] = 0.0
        toothySmile[.mouthPressLeft] = 0.25
        toothySmile[.mouthPressRight] = 0.25
        toothySmile[.mouthSmileLeft] = 0.70
        toothySmile[.mouthSmileRight] = 0.70
        toothySmile[.mouthUpperUpLeft] = 0.42
        toothySmile[.mouthUpperUpRight] = 0.42
        toothySmile[.mouthLowerDownLeft] = 0.36
        toothySmile[.mouthLowerDownRight] = 0.36

        content.applyTrackingFrame(toothySmile, eyeStagePos: SIMD3<Float>(0, 0.23, 0.42), time: 1.0)
        let smileWeights = try XCTUnwrap(activeSkinWeights())
        XCTAssertEqual(smileWeights[ARKitBlendShapeIndex.mouthUpperUpLeft.rawValue], 0.42, accuracy: 1e-4)
        XCTAssertEqual(smileWeights[ARKitBlendShapeIndex.mouthUpperUpRight.rawValue], 0.42, accuracy: 1e-4)
        XCTAssertEqual(smileWeights[ARKitBlendShapeIndex.mouthLowerDownLeft.rawValue], 0.36, accuracy: 1e-4)
        XCTAssertEqual(smileWeights[ARKitBlendShapeIndex.mouthLowerDownRight.rawValue], 0.36, accuracy: 1e-4)

        // 2. Closed jaw + mouthPress avg 0.25 WITHOUT a strong smile (smileAvg = 0.10 < toothySmileThreshold)
        // must still suppress residual lip separation cleanly to 0.
        var closedPress = toothySmile
        closedPress.timestamp = 2.0
        closedPress[.mouthSmileLeft] = 0.10
        closedPress[.mouthSmileRight] = 0.10

        content.applyTrackingFrame(closedPress, eyeStagePos: SIMD3<Float>(0, 0.23, 0.42), time: 2.0)
        let closedWeights = try XCTUnwrap(activeSkinWeights())
        XCTAssertEqual(closedWeights[ARKitBlendShapeIndex.mouthUpperUpLeft.rawValue], 0.0, accuracy: 1e-5)
        XCTAssertEqual(closedWeights[ARKitBlendShapeIndex.mouthUpperUpRight.rawValue], 0.0, accuracy: 1e-5)
        XCTAssertEqual(closedWeights[ARKitBlendShapeIndex.mouthLowerDownLeft.rawValue], 0.0, accuracy: 1e-5)
        XCTAssertEqual(closedWeights[ARKitBlendShapeIndex.mouthLowerDownRight.rawValue], 0.0, accuracy: 1e-5)
    }
}
