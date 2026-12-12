import Foundation

// MARK: - Timeframe

enum Timeframe: String, CaseIterable, Codable, Sendable, Identifiable {
    case oneDay = "1D"
    case oneWeek = "1W"
    case oneMonth = "1M"
    case oneYear = "1Y"

    var id: String { rawValue }

    var yahooRange: String {
        switch self {
        case .oneDay: return "1d"
        case .oneWeek: return "5d"
        case .oneMonth: return "1mo"
        case .oneYear: return "1y"
        }
    }

    var yahooInterval: String {
        switch self {
        case .oneDay: return "5m"
        case .oneWeek: return "30m"
        case .oneMonth: return "1d"
        case .oneYear: return "1wk"
        }
    }

    var twelveDataInterval: String {
        switch self {
        case .oneDay: return "5min"
        case .oneWeek: return "30min"
        case .oneMonth: return "1day"
        case .oneYear: return "1week"
        }
    }

    var twelveDataOutputSize: Int {
        switch self {
        case .oneDay: return 78
        case .oneWeek: return 65
        case .oneMonth: return 30
        case .oneYear: return 52
        }
    }

    var defaultBarCount: Int {
        switch self {
        case .oneDay: return 64
        case .oneWeek: return 60
        case .oneMonth: return 48
        case .oneYear: return 52
        }
    }

    var stepSeconds: TimeInterval {
        switch self {
        case .oneDay: return 5 * 60
        case .oneWeek: return 30 * 60
        case .oneMonth: return 24 * 60 * 60
        case .oneYear: return 7 * 24 * 60 * 60
        }
    }
}

// MARK: - Models

struct OHLCVBar: Codable, Equatable, Sendable {
    let timestamp: Date
    let open: Double
    let high: Double
    let low: Double
    let close: Double
    let volume: Double

    init(
        timestamp: Date,
        open: Double,
        high: Double,
        low: Double,
        close: Double,
        volume: Double
    ) {
        self.timestamp = timestamp
        self.open = open
        self.high = max(high, max(open, close))
        self.low = min(low, min(open, close))
        self.close = close
        self.volume = max(0, volume)
    }
}

struct MarketSeries: Equatable, Sendable {
    let symbol: String
    let displayName: String
    let timeframe: Timeframe
    let bars: [OHLCVBar]
    let sourceLabel: String
    let isLive: Bool

    var latestPrice: Double {
        bars.last?.close ?? 0
    }

    var referenceOpenPrice: Double {
        guard let first = bars.first else { return 0 }
        return bars.count >= 2 ? first.close : first.open
    }

    var changeAmount: Double {
        guard !bars.isEmpty else { return 0 }
        return latestPrice - referenceOpenPrice
    }

    var changePercent: Double {
        let base = referenceOpenPrice
        guard base > 0 else { return 0 }
        return (changeAmount / base) * 100.0
    }

    var periodHigh: Double {
        bars.map(\.high).max() ?? latestPrice
    }

    var periodLow: Double {
        bars.map(\.low).min() ?? latestPrice
    }

    var maxVolume: Double {
        bars.map(\.volume).max() ?? 1.0
    }

    var isPositive: Bool {
        changeAmount >= 0
    }

    /// Computes percentage returns relative to the first bar's close (index 0 == 0.0%).
    func normalizedPercentReturns() -> [Double] {
        Self.normalizedPercentReturns(for: bars)
    }

    static func normalizedPercentReturns(for bars: [OHLCVBar]) -> [Double] {
        guard let first = bars.first else { return [] }
        let baseline = first.close
        guard baseline > 0, baseline.isFinite else {
            return Array(repeating: 0.0, count: bars.count)
        }
        return bars.enumerated().map { idx, bar in
            if idx == 0 { return 0.0 }
            return ((bar.close - baseline) / baseline) * 100.0
        }
    }

    func formattedPrice(_ value: Double? = nil) -> String {
        let price = value ?? latestPrice
        if price >= 1000 {
            return String(format: "$%.0f", price)
        } else if price >= 100 {
            return String(format: "$%.2f", price)
        } else {
            return String(format: "$%.2f", price)
        }
    }

    var formattedChangePercent: String {
        let sign = changePercent >= 0 ? "+" : ""
        return String(format: "%@%.2f%%", sign, changePercent)
    }
}

enum MarketSymbolCatalog {
    static let defaultSymbols: [String] = ["NVDA", "AAPL", "TSLA", "SPY", "BTC-USD"]

    static func displayName(for symbol: String) -> String {
        switch symbol.uppercased() {
        case "NVDA": return "NVIDIA Corp."
        case "AAPL": return "Apple Inc."
        case "TSLA": return "Tesla, Inc."
        case "SPY": return "SPDR S&P 500"
        case "BTC-USD": return "Bitcoin USD"
        default: return symbol.uppercased()
        }
    }

    static func comparePeers(for activeSymbol: String) -> [String] {
        let upper = activeSymbol.uppercased()
        let canonical = ["NVDA", "AAPL", "SPY"]
        if canonical.contains(upper) {
            // Put active ticker in front lane or preserve deterministic order with active first
            var list = [upper]
            for s in canonical where s != upper {
                list.append(s)
            }
            return list
        }
        return [upper, "NVDA", "SPY"]
    }
}

enum MarketDataError: Error, LocalizedError, Sendable {
    case invalidURL
    case missingAPIKey
    case httpError(Int)
    case emptyPayload
    case malformedJSON(String)

    var errorDescription: String? {
        switch self {
        case .invalidURL: return "Invalid market data URL"
        case .missingAPIKey: return "API key not configured"
        case .httpError(let code): return "HTTP \(code)"
        case .emptyPayload: return "No OHLCV bars returned"
        case .malformedJSON(let detail): return "Malformed JSON: \(detail)"
        }
    }
}

// MARK: - Protocol

protocol MarketDataProvider: Sendable {
    func fetchSeries(symbol: String, timeframe: Timeframe) async throws -> MarketSeries
}

// MARK: - Bundled Offline & Deterministic Live-Tick Provider

struct BundledMarketDataProvider: MarketDataProvider {
    private struct SeedSpec: Sendable {
        let symbol: String
        let displayName: String
        let basePrice: Double
        let driftPerYear: Double
        let volatility: Double
        let baseVolume: Double
        let seed: UInt64
    }

    private static let specs: [String: SeedSpec] = [
        "NVDA": SeedSpec(
            symbol: "NVDA",
            displayName: "NVIDIA Corp.",
            basePrice: 138.40,
            driftPerYear: 0.48,
            volatility: 0.022,
            baseVolume: 48_500_000,
            seed: 0x4E56_4441_2026
        ),
        "AAPL": SeedSpec(
            symbol: "AAPL",
            displayName: "Apple Inc.",
            basePrice: 234.80,
            driftPerYear: 0.19,
            volatility: 0.011,
            baseVolume: 36_200_000,
            seed: 0x4141_504C_2026
        ),
        "TSLA": SeedSpec(
            symbol: "TSLA",
            displayName: "Tesla, Inc.",
            basePrice: 312.50,
            driftPerYear: -0.09,
            volatility: 0.032,
            baseVolume: 71_000_000,
            seed: 0x5453_4C41_2026
        ),
        "SPY": SeedSpec(
            symbol: "SPY",
            displayName: "SPDR S&P 500",
            basePrice: 604.20,
            driftPerYear: 0.14,
            volatility: 0.0075,
            baseVolume: 52_000_000,
            seed: 0x5350_5900_2026
        ),
        "BTC-USD": SeedSpec(
            symbol: "BTC-USD",
            displayName: "Bitcoin USD",
            basePrice: 96_400.0,
            driftPerYear: 0.62,
            volatility: 0.028,
            baseVolume: 31_400_000_000,
            seed: 0x4254_4355_2026
        )
    ]

    init() {}

    func fetchSeries(symbol: String, timeframe: Timeframe) async throws -> MarketSeries {
        makeSeries(symbol: symbol, timeframe: timeframe)
    }

    func makeSeries(symbol: String, timeframe: Timeframe) -> MarketSeries {
        let key = symbol.uppercased()
        let spec = Self.specs[key] ?? SeedSpec(
            symbol: key,
            displayName: MarketSymbolCatalog.displayName(for: key),
            basePrice: 120.0,
            driftPerYear: 0.12,
            volatility: 0.016,
            baseVolume: 12_000_000,
            seed: Self.hashSymbol(key)
        )

        let count = timeframe.defaultBarCount
        let step = timeframe.stepSeconds

        // Fixed reference end-date aligned to a clean 5-minute boundary for determinism
        let anchorEnd = Date(timeIntervalSince1970: 1_796_925_600) // Dec 2026 clean boundary
        let startDate = anchorEnd.addingTimeInterval(-Double(count - 1) * step)

        let tfScale: Double
        switch timeframe {
        case .oneDay: tfScale = 0.24
        case .oneWeek: tfScale = 0.52
        case .oneMonth: tfScale = 1.00
        case .oneYear: tfScale = 2.35
        }

        let tfSeedOffset: UInt64
        switch timeframe {
        case .oneDay: tfSeedOffset = 0x11
        case .oneWeek: tfSeedOffset = 0x29
        case .oneMonth: tfSeedOffset = 0x53
        case .oneYear: tfSeedOffset = 0x97
        }

        var rng = SplitMix64(state: spec.seed ^ (tfSeedOffset &* 0x9E37_79B9_7F4A_7C15))

        // Start price slightly earlier along the drift curve so ending price sits near spec.basePrice
        let periodDrift = spec.driftPerYear * (tfScale * 0.18)
        var currentPrice = max(1.0, spec.basePrice / (1.0 + periodDrift))
        let stepVol = spec.volatility * sqrt(tfScale) * 0.42

        var bars: [OHLCVBar] = []
        bars.reserveCapacity(count)

        let wavePhase1 = rng.nextUnit() * Double.pi * 2.0
        let wavePhase2 = rng.nextUnit() * Double.pi * 2.0

        for i in 0..<count {
            let tNorm = Double(i) / Double(max(1, count - 1))
            let ts = startDate.addingTimeInterval(Double(i) * step)

            // Smooth structural wave + realistic mean-reverting random walk
            let macroWave = sin(tNorm * Double.pi * 2.6 + wavePhase1) * 0.45
                + cos(tNorm * Double.pi * 5.2 + wavePhase2) * 0.22
            let gaussian = rng.nextGaussian()
            let driftStep = periodDrift / Double(count)
            let pctMove = driftStep + (gaussian * 0.72 + macroWave * 0.28) * stepVol

            let open = currentPrice
            let close = max(open * 0.4, open * (1.0 + pctMove))

            let bodyHigh = max(open, close)
            let bodyLow = min(open, close)
            let wickSpread = max(abs(close - open) * 0.65, open * stepVol * 0.55)
            let upperWick = wickSpread * (0.25 + rng.nextUnit() * 1.15)
            let lowerWick = wickSpread * (0.25 + rng.nextUnit() * 1.15)

            let high = bodyHigh + upperWick
            let low = max(0.01, bodyLow - lowerWick)

            // Intraday U-shaped volume + volatility surge correlation
            let uShape = 0.65 + 0.75 * pow(2.0 * tNorm - 1.0, 2.0)
            let moveBoost = 1.0 + min(2.4, abs(pctMove) / max(1e-5, stepVol) * 0.85)
            let volumeNoise = 0.72 + rng.nextUnit() * 0.65
            let volume = max(100.0, (spec.baseVolume / Double(count)) * uShape * moveBoost * volumeNoise)

            bars.append(OHLCVBar(
                timestamp: ts,
                open: open,
                high: high,
                low: low,
                close: close,
                volume: volume
            ))
            currentPrice = close
        }

        return MarketSeries(
            symbol: spec.symbol,
            displayName: spec.displayName,
            timeframe: timeframe,
            bars: bars,
            sourceLabel: "Demo Replay",
            isLive: false
        )
    }

    /// Applies a smooth deterministic micro-drift to the latest bar so the 3D beacon feels alive
    /// offline or after market hours while remaining strictly bounded and realistic.
    static func applyLiveMicroDrift(to series: MarketSeries, elapsedSeconds: Double) -> MarketSeries {
        guard var last = series.bars.last, !series.bars.isEmpty else { return series }
        let span = max(series.periodHigh - series.periodLow, last.close * 0.005)
        let amp = span * 0.018
        let wave = sin(elapsedSeconds * 1.15) * 0.65 + sin(elapsedSeconds * 2.63 + 1.1) * 0.35
        let newClose = max(0.01, last.close + wave * amp)
        last = OHLCVBar(
            timestamp: last.timestamp,
            open: last.open,
            high: max(last.high, newClose),
            low: min(last.low, newClose),
            close: newClose,
            volume: last.volume
        )
        var updated = series.bars
        updated[updated.count - 1] = last
        return MarketSeries(
            symbol: series.symbol,
            displayName: series.displayName,
            timeframe: series.timeframe,
            bars: updated,
            sourceLabel: series.sourceLabel,
            isLive: series.isLive
        )
    }

    private static func hashSymbol(_ symbol: String) -> UInt64 {
        var h: UInt64 = 14695981039346656037
        for b in symbol.utf8 {
            h ^= UInt64(b)
            h &*= 1099511628211
        }
        return h
    }
}

private struct SplitMix64: Sendable {
    var state: UInt64

    mutating func nextUInt64() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    mutating func nextUnit() -> Double {
        Double(nextUInt64() >> 11) * (1.0 / Double(1 << 53))
    }

    mutating func nextGaussian() -> Double {
        let u1 = max(1e-9, nextUnit())
        let u2 = nextUnit()
        return sqrt(-2.0 * log(u1)) * cos(2.0 * Double.pi * u2)
    }
}

// MARK: - Yahoo Finance v8 Live Provider

actor YahooFinanceMarketDataProvider: MarketDataProvider {
    private struct CacheEntry: Sendable {
        let series: MarketSeries
        let fetchedAt: Date
    }

    private let session: URLSession
    private let ttlSeconds: TimeInterval
    private var cache: [String: CacheEntry] = [:]
    private var rateLimitedUntil: Date?

    init(session: URLSession = .shared, ttlSeconds: TimeInterval = 75) {
        self.session = session
        self.ttlSeconds = max(60, ttlSeconds)
    }

    func cachedSeries(symbol: String, timeframe: Timeframe) -> MarketSeries? {
        cache[Self.cacheKey(symbol: symbol, timeframe: timeframe)]?.series
    }

    func fetchSeries(symbol: String, timeframe: Timeframe) async throws -> MarketSeries {
        try await fetchSeries(symbol: symbol, timeframe: timeframe, forceRefresh: false)
    }

    func fetchSeries(
        symbol: String,
        timeframe: Timeframe,
        forceRefresh: Bool
    ) async throws -> MarketSeries {
        let key = Self.cacheKey(symbol: symbol, timeframe: timeframe)
        let now = Date()

        if !forceRefresh, let entry = cache[key], now.timeIntervalSince(entry.fetchedAt) < ttlSeconds {
            return entry.series
        }

        if let limitedUntil = rateLimitedUntil, now < limitedUntil {
            if let entry = cache[key] { return entry.series }
            throw MarketDataError.httpError(429)
        }

        let cleanSymbol = symbol.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        guard let encoded = cleanSymbol.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed),
              let url = URL(string: "https://query1.finance.yahoo.com/v8/finance/chart/\(encoded)?range=\(timeframe.yahooRange)&interval=\(timeframe.yahooInterval)") else {
            throw MarketDataError.invalidURL
        }

        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 8.0)
        request.setValue(
            "Mozilla/5.0 (iPhone; CPU iPhone OS 27_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/27.1 Mobile/15E148 Safari/604.1",
            forHTTPHeaderField: "User-Agent"
        )
        request.setValue("application/json", forHTTPHeaderField: "Accept")

        let (data, response) = try await session.data(for: request)
        if let http = response as? HTTPURLResponse {
            if http.statusCode == 429 || http.statusCode == 401 || http.statusCode == 403 {
                rateLimitedUntil = Date().addingTimeInterval(120)
                throw MarketDataError.httpError(http.statusCode)
            }
            guard (200...299).contains(http.statusCode) else {
                throw MarketDataError.httpError(http.statusCode)
            }
        }

        let series = try Self.parseYahooChartJSON(data: data, symbol: cleanSymbol, timeframe: timeframe)
        cache[key] = CacheEntry(series: series, fetchedAt: Date())
        return series
    }

    // MARK: Static JSON Parser (Unit-Testable)

    private struct YahooChartResponse: Decodable {
        struct Chart: Decodable {
            struct Result: Decodable {
                struct Meta: Decodable {
                    let symbol: String?
                    let shortName: String?
                    let longName: String?
                }
                struct Indicators: Decodable {
                    struct Quote: Decodable {
                        let open: [Double?]?
                        let high: [Double?]?
                        let low: [Double?]?
                        let close: [Double?]?
                        let volume: [Double?]?
                    }
                    let quote: [Quote]?
                }
                let meta: Meta?
                let timestamp: [Double?]?
                let indicators: Indicators?
            }
            struct APIError: Decodable {
                let code: String?
                let description: String?
            }
            let result: [Result]?
            let error: APIError?
        }
        let chart: Chart?
    }

    nonisolated static func parseYahooChartJSON(
        data: Data,
        symbol: String,
        timeframe: Timeframe
    ) throws -> MarketSeries {
        let decoded: YahooChartResponse
        do {
            decoded = try JSONDecoder().decode(YahooChartResponse.self, from: data)
        } catch {
            throw MarketDataError.malformedJSON(error.localizedDescription)
        }

        guard let chart = decoded.chart else {
            throw MarketDataError.malformedJSON("Missing chart object")
        }
        if let err = chart.error {
            throw MarketDataError.malformedJSON(err.description ?? err.code ?? "Yahoo API error")
        }
        guard let result = chart.result?.first,
              let timestamps = result.timestamp,
              let quote = result.indicators?.quote?.first,
              let closes = quote.close else {
            throw MarketDataError.emptyPayload
        }

        let opens = quote.open ?? []
        let highs = quote.high ?? []
        let lows = quote.low ?? []
        let volumes = quote.volume ?? []

        let count = min(timestamps.count, closes.count)
        var bars: [OHLCVBar] = []
        bars.reserveCapacity(count)

        for i in 0..<count {
            guard let tsRaw = timestamps[i], tsRaw.isFinite,
                  let closeVal = closes[i], closeVal.isFinite, closeVal > 0 else {
                continue
            }

            let openRaw = i < opens.count ? opens[i] : nil
            let highRaw = i < highs.count ? highs[i] : nil
            let lowRaw = i < lows.count ? lows[i] : nil
            let volRaw = i < volumes.count ? volumes[i] : nil

            let openVal = (openRaw?.isFinite == true && (openRaw ?? 0) > 0) ? openRaw! : closeVal
            let highCandidate = (highRaw?.isFinite == true && (highRaw ?? 0) > 0) ? highRaw! : max(openVal, closeVal)
            let lowCandidate = (lowRaw?.isFinite == true && (lowRaw ?? 0) > 0) ? lowRaw! : min(openVal, closeVal)
            let volVal = (volRaw?.isFinite == true) ? max(0, volRaw!) : 0

            bars.append(OHLCVBar(
                timestamp: Date(timeIntervalSince1970: tsRaw),
                open: openVal,
                high: max(highCandidate, max(openVal, closeVal)),
                low: min(lowCandidate, min(openVal, closeVal)),
                close: closeVal,
                volume: volVal
            ))
        }

        guard !bars.isEmpty else {
            throw MarketDataError.emptyPayload
        }

        let resolvedSymbol = (result.meta?.symbol ?? symbol).uppercased()
        let name = result.meta?.shortName
            ?? result.meta?.longName
            ?? MarketSymbolCatalog.displayName(for: resolvedSymbol)

        return MarketSeries(
            symbol: resolvedSymbol,
            displayName: name,
            timeframe: timeframe,
            bars: bars,
            sourceLabel: "Live · Yahoo",
            isLive: true
        )
    }

    private static func cacheKey(symbol: String, timeframe: Timeframe) -> String {
        "\(symbol.uppercased())|\(timeframe.rawValue)"
    }
}

// MARK: - Twelve Data Live Provider (Optional Keyed Feed)

actor TwelveDataMarketDataProvider: MarketDataProvider {
    private struct CacheEntry: Sendable {
        let series: MarketSeries
        let fetchedAt: Date
    }

    private let session: URLSession
    private let ttlSeconds: TimeInterval
    private var defaultAPIKey: String
    private var cache: [String: CacheEntry] = [:]

    init(apiKey: String = "", session: URLSession = .shared, ttlSeconds: TimeInterval = 75) {
        self.defaultAPIKey = apiKey
        self.session = session
        self.ttlSeconds = max(60, ttlSeconds)
    }

    func fetchSeries(symbol: String, timeframe: Timeframe) async throws -> MarketSeries {
        try await fetchSeries(symbol: symbol, timeframe: timeframe, apiKey: defaultAPIKey, forceRefresh: false)
    }

    func fetchSeries(
        symbol: String,
        timeframe: Timeframe,
        apiKey: String,
        forceRefresh: Bool = false
    ) async throws -> MarketSeries {
        let trimmedKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedKey.isEmpty else {
            throw MarketDataError.missingAPIKey
        }

        let key = "\(symbol.uppercased())|\(timeframe.rawValue)"
        let now = Date()
        if !forceRefresh, let entry = cache[key], now.timeIntervalSince(entry.fetchedAt) < ttlSeconds {
            return entry.series
        }

        let tdSymbol = Self.normalizeSymbolForTwelveData(symbol)
        var components = URLComponents(string: "https://api.twelvedata.com/time_series")
        components?.queryItems = [
            URLQueryItem(name: "symbol", value: tdSymbol),
            URLQueryItem(name: "interval", value: timeframe.twelveDataInterval),
            URLQueryItem(name: "outputsize", value: String(timeframe.twelveDataOutputSize)),
            URLQueryItem(name: "apikey", value: trimmedKey)
        ]
        guard let url = components?.url else {
            throw MarketDataError.invalidURL
        }

        let request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 8.0)
        let (data, response) = try await session.data(for: request)
        if let http = response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            throw MarketDataError.httpError(http.statusCode)
        }

        let series = try Self.parseTwelveDataJSON(data: data, symbol: symbol.uppercased(), timeframe: timeframe)
        cache[key] = CacheEntry(series: series, fetchedAt: Date())
        return series
    }

    private static func normalizeSymbolForTwelveData(_ symbol: String) -> String {
        let upper = symbol.uppercased()
        if upper.hasSuffix("-USD") {
            return upper.replacingOccurrences(of: "-USD", with: "/USD")
        }
        return upper
    }

    private struct TwelveDataResponse: Decodable {
        struct Value: Decodable {
            let datetime: String?
            let open: String?
            let high: String?
            let low: String?
            let close: String?
            let volume: String?
        }
        let status: String?
        let message: String?
        let values: [Value]?
    }

    nonisolated static func parseTwelveDataJSON(
        data: Data,
        symbol: String,
        timeframe: Timeframe
    ) throws -> MarketSeries {
        let decoded: TwelveDataResponse
        do {
            decoded = try JSONDecoder().decode(TwelveDataResponse.self, from: data)
        } catch {
            throw MarketDataError.malformedJSON(error.localizedDescription)
        }

        if decoded.status?.lowercased() == "error" {
            throw MarketDataError.malformedJSON(decoded.message ?? "Twelve Data error")
        }

        guard let values = decoded.values, !values.isEmpty else {
            throw MarketDataError.emptyPayload
        }

        let fullFormatter = DateFormatter()
        fullFormatter.locale = Locale(identifier: "en_US_POSIX")
        fullFormatter.timeZone = TimeZone(secondsFromGMT: 0)
        fullFormatter.dateFormat = "yyyy-MM-dd HH:mm:ss"

        let dayFormatter = DateFormatter()
        dayFormatter.locale = Locale(identifier: "en_US_POSIX")
        dayFormatter.timeZone = TimeZone(secondsFromGMT: 0)
        dayFormatter.dateFormat = "yyyy-MM-dd"

        // Twelve Data returns newest-first; reverse into ascending chronological order.
        var bars: [OHLCVBar] = []
        bars.reserveCapacity(values.count)

        for item in values.reversed() {
            guard let dtStr = item.datetime,
                  let closeStr = item.close,
                  let closeVal = Double(closeStr), closeVal.isFinite, closeVal > 0 else {
                continue
            }
            let ts = fullFormatter.date(from: dtStr) ?? dayFormatter.date(from: dtStr) ?? Date()
            let openVal = item.open.flatMap(Double.init) ?? closeVal
            let highVal = item.high.flatMap(Double.init) ?? max(openVal, closeVal)
            let lowVal = item.low.flatMap(Double.init) ?? min(openVal, closeVal)
            let volVal = item.volume.flatMap(Double.init) ?? 0

            bars.append(OHLCVBar(
                timestamp: ts,
                open: openVal,
                high: max(highVal, max(openVal, closeVal)),
                low: min(lowVal, min(openVal, closeVal)),
                close: closeVal,
                volume: max(0, volVal)
            ))
        }

        guard !bars.isEmpty else {
            throw MarketDataError.emptyPayload
        }

        return MarketSeries(
            symbol: symbol.uppercased(),
            displayName: MarketSymbolCatalog.displayName(for: symbol),
            timeframe: timeframe,
            bars: bars,
            sourceLabel: "Live · Twelve Data",
            isLive: true
        )
    }
}

// MARK: - Composite Provider (Instant Bundled + Live Refresh + Silent Fallback)

actor CompositeMarketDataProvider: MarketDataProvider {
    private let bundled: BundledMarketDataProvider
    private let yahoo: YahooFinanceMarketDataProvider
    private let twelveData: TwelveDataMarketDataProvider

    private var memoryCache: [String: MarketSeries] = [:]
    private var lastFetchError: String?

    init(
        bundled: BundledMarketDataProvider = BundledMarketDataProvider(),
        yahoo: YahooFinanceMarketDataProvider = YahooFinanceMarketDataProvider(),
        twelveData: TwelveDataMarketDataProvider = TwelveDataMarketDataProvider()
    ) {
        self.bundled = bundled
        self.yahoo = yahoo
        self.twelveData = twelveData
    }

    /// Returns a cached live series if available, otherwise an instant deterministic bundled snapshot.
    func instantSnapshot(symbol: String, timeframe: Timeframe) -> MarketSeries {
        let key = Self.cacheKey(symbol: symbol, timeframe: timeframe)
        if let cached = memoryCache[key] {
            return cached
        }
        return bundled.makeSeries(symbol: symbol, timeframe: timeframe)
    }

    func fetchSeries(symbol: String, timeframe: Timeframe) async throws -> MarketSeries {
        await fetchLiveOrFallback(symbol: symbol, timeframe: timeframe, twelveDataAPIKey: "", forceRefresh: false)
    }

    func fetchLiveOrFallback(
        symbol: String,
        timeframe: Timeframe,
        twelveDataAPIKey: String,
        forceRefresh: Bool = false
    ) async -> MarketSeries {
        let key = Self.cacheKey(symbol: symbol, timeframe: timeframe)
        let trimmedTDKey = twelveDataAPIKey.trimmingCharacters(in: .whitespacesAndNewlines)

        if !trimmedTDKey.isEmpty {
            do {
                let series = try await twelveData.fetchSeries(
                    symbol: symbol,
                    timeframe: timeframe,
                    apiKey: trimmedTDKey,
                    forceRefresh: forceRefresh
                )
                memoryCache[key] = series
                lastFetchError = nil
                return series
            } catch {
                lastFetchError = "Twelve Data: \(error.localizedDescription)"
            }
        }

        do {
            let series = try await yahoo.fetchSeries(
                symbol: symbol,
                timeframe: timeframe,
                forceRefresh: forceRefresh
            )
            memoryCache[key] = series
            lastFetchError = nil
            return series
        } catch {
            lastFetchError = "Yahoo: \(error.localizedDescription)"
        }

        if let cached = memoryCache[key] {
            return cached
        }
        return bundled.makeSeries(symbol: symbol, timeframe: timeframe)
    }

    func lastErrorMessage() -> String? {
        lastFetchError
    }

    private static func cacheKey(symbol: String, timeframe: Timeframe) -> String {
        "\(symbol.uppercased())|\(timeframe.rawValue)"
    }
}
