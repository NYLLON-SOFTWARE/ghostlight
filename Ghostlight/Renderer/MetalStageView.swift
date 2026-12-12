import Foundation
import Metal
import QuartzCore
import SwiftUI
import UIKit
import simd

// MARK: - 120 Hz CAMetalLayer + CAMetalDisplayLink Stage View

@MainActor
final class MetalStageView: UIView {
    override class var layerClass: AnyClass {
        CAMetalLayer.self
    }

    var metalLayer: CAMetalLayer {
        // Safe cast because `layerClass` is `CAMetalLayer.self`.
        layer as! CAMetalLayer
    }

    var onRenderFrame: ((CAMetalDrawable, CFTimeInterval, CFTimeInterval) -> Void)?
    var onReservedRegionsChanged: ((ReservedRegionsSnapshot) -> Void)?
    var onFloorDrag: ((SIMD2<Float>, SIMD2<Float>, DragPhase) -> Void)?
    var onFloorPinch: ((Float) -> Void)?
    var onFloorDoubleTap: (() -> Void)?

    var splitFraction: Float = 0.5

    var preferredMaxFPS: Int = 120 {
        didSet {
            guard preferredMaxFPS != oldValue else { return }
            updateFrameRateRange()
        }
    }

    var isPaused: Bool = false {
        didSet {
            displayLink?.isPaused = isPaused
        }
    }

    var isCameraActive: Bool = false {
        didSet {
            guard isCameraActive != oldValue else { return }
            refreshReservedRegions()
            if isCameraActive {
                // Re-query briefly after camera startup so the under-display camera `.occlusion` patch is captured.
                cameraOcclusionRecheckTask?.cancel()
                cameraOcclusionRecheckTask = Task { @MainActor [weak self] in
                    try? await Task.sleep(nanoseconds: 250_000_000)
                    guard !Task.isCancelled else { return }
                    self?.refreshReservedRegions()
                    try? await Task.sleep(nanoseconds: 500_000_000)
                    guard !Task.isCancelled else { return }
                    self?.refreshReservedRegions()
                }
            } else {
                cameraOcclusionRecheckTask?.cancel()
                cameraOcclusionRecheckTask = nil
            }
        }
    }

    private var displayLink: CAMetalDisplayLink?
    private var lastSnapshot: ReservedRegionsSnapshot?
    private var lastFloorDragPoint: SIMD2<Float>?
    private var cameraOcclusionRecheckTask: Task<Void, Never>?

    // Stored as opaque boxed AnyHashable IDs so properties do not require @available on stored storage.
    private var baselineOcclusionIDs: Set<AnyHashable> = []
    private var hasCapturedBaselineOcclusions: Bool = false

    private lazy var floorPanGesture: UIPanGestureRecognizer = {
        let g = UIPanGestureRecognizer(target: self, action: #selector(handleFloorPan(_:)))
        g.maximumNumberOfTouches = 1
        g.delegate = self
        return g
    }()

    private lazy var floorPinchGesture: UIPinchGestureRecognizer = {
        let g = UIPinchGestureRecognizer(target: self, action: #selector(handleFloorPinch(_:)))
        g.delegate = self
        return g
    }()

    private lazy var floorDoubleTapGesture: UITapGestureRecognizer = {
        let g = UITapGestureRecognizer(target: self, action: #selector(handleFloorDoubleTap(_:)))
        g.numberOfTapsRequired = 2
        g.delegate = self
        return g
    }()

    init(device: MTLDevice? = MTLCreateSystemDefaultDevice()) {
        super.init(frame: .zero)
        configureMetalLayer(device: device)
        configureGestures()
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    private func configureMetalLayer(device: MTLDevice?) {
        backgroundColor = .black
        isOpaque = true
        isMultipleTouchEnabled = true

        let ml = metalLayer
        ml.device = device ?? MTLCreateSystemDefaultDevice()
        ml.pixelFormat = .bgra8Unorm_srgb
        ml.framebufferOnly = true
        ml.maximumDrawableCount = 3
        ml.isOpaque = true
        ml.backgroundColor = UIColor.black.cgColor
        ml.presentsWithTransaction = false
    }

    private func configureGestures() {
        addGestureRecognizer(floorPanGesture)
        addGestureRecognizer(floorPinchGesture)
        addGestureRecognizer(floorDoubleTapGesture)
    }

    // MARK: - View Lifecycle & Display Link

    override func willMove(toWindow newWindow: UIWindow?) {
        super.willMove(toWindow: newWindow)
        if newWindow == nil {
            stopDisplayLink()
        }
    }

    override func didMoveToWindow() {
        super.didMoveToWindow()
        if window != nil {
            updateDrawableSize()
            startDisplayLinkIfNeeded()
            refreshReservedRegions()
        } else {
            stopDisplayLink()
        }
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        updateDrawableSize()
        refreshReservedRegions()
    }

    override func safeAreaInsetsDidChange() {
        super.safeAreaInsetsDidChange()
        refreshReservedRegions()
    }

    func startDisplayLinkIfNeeded() {
        guard displayLink == nil, window != nil, metalLayer.device != nil else { return }
        let link = CAMetalDisplayLink(metalLayer: metalLayer)
        link.delegate = self
        link.preferredFrameLatency = 1
        let maxFPS = Float(max(60, min(preferredMaxFPS, 120)))
        link.preferredFrameRateRange = CAFrameRateRange(minimum: 60, maximum: maxFPS, preferred: maxFPS)
        link.isPaused = isPaused
        link.add(to: .main, forMode: .common)
        displayLink = link
    }

    func stopDisplayLink() {
        cameraOcclusionRecheckTask?.cancel()
        cameraOcclusionRecheckTask = nil
        displayLink?.invalidate()
        displayLink = nil
    }

    private func updateFrameRateRange() {
        let maxFPS = Float(max(60, min(preferredMaxFPS, 120)))
        displayLink?.preferredFrameRateRange = CAFrameRateRange(minimum: 60, maximum: maxFPS, preferred: maxFPS)
    }

    private func updateDrawableSize() {
        let rawScale = window?.windowScene?.screen.nativeScale ?? traitCollection.displayScale
        let scale: CGFloat = (rawScale.isFinite && rawScale > 0) ? max(rawScale, 1.0) : 1.0
        metalLayer.contentsScale = scale

        let safeW: CGFloat = (bounds.width.isFinite && bounds.width > 0) ? bounds.width : 0.0
        let safeH: CGFloat = (bounds.height.isFinite && bounds.height > 0) ? bounds.height : 0.0
        let widthPx = max(1, min(16_384, Int((safeW * scale).rounded())))
        let heightPx = max(1, min(16_384, Int((safeH * scale).rounded())))
        let targetSize = CGSize(width: widthPx, height: heightPx)
        if metalLayer.drawableSize != targetSize {
            metalLayer.drawableSize = targetSize
        }
    }

    private func handleDisplayLinkUpdate(_ update: MainThreadDisplayLinkUpdate) {
        guard !isPaused, bounds.width > 1, bounds.height > 1 else { return }
        onRenderFrame?(update.drawable, update.targetTimestamp, update.targetPresentationTimestamp)
    }

    // MARK: - iOS 27.1+ Reserved Regions (.division & .occlusion)

    func refreshReservedRegions() {
        guard window != nil,
              bounds.width.isFinite, bounds.height.isFinite,
              bounds.width > 1, bounds.height > 1
        else {
            return
        }

        var snapshot = ReservedRegionsSnapshot()
        snapshot.viewBounds = bounds

        if #available(iOS 27.1, *) {
            let divisionRegions = reservedRegions(kind: .division, options: .includeInactive)
            if let primaryDivision = divisionRegions.max(by: { $0.frame.width < $1.frame.width }) {
                let insetDiv = safeInset(rect: primaryDivision.frame, by: primaryDivision.margins)
                snapshot.divisionInsetRect = insetDiv
                if bounds.height > 1 {
                    let frac = Float(insetDiv.midY / bounds.height)
                    if frac.isFinite && frac > 0.15 && frac < 0.85 {
                        splitFraction = frac
                    }
                }
            }

            let activeOcclusions = reservedRegions(kind: .occlusion, options: [])
            let insetOcclusions: [(id: UIView.ReservedRegion.ID, rect: CGRect)] = activeOcclusions.map { region in
                (region.id, safeInset(rect: region.frame, by: region.margins))
            }
            snapshot.allOcclusionInsetRects = insetOcclusions.map(\.rect)

            if !isCameraActive {
                baselineOcclusionIDs = Set(insetOcclusions.map { AnyHashable($0.id) })
                hasCapturedBaselineOcclusions = true
                snapshot.cameraOcclusionInsetRect = nil
            } else {
                // Primary strategy: isolate active occlusion regions that appeared ONLY when camera turned on.
                if hasCapturedBaselineOcclusions {
                    let newOcclusions = insetOcclusions.filter { !baselineOcclusionIDs.contains(AnyHashable($0.id)) }
                    if let cameraPatch = newOcclusions.first {
                        snapshot.cameraOcclusionInsetRect = cameraPatch.rect
                    }
                }
                // Fallback if camera was already active before baseline was captured:
                // distinguish compact under-display camera patch from wide centered Dynamic Island pill.
                if snapshot.cameraOcclusionInsetRect == nil && !insetOcclusions.isEmpty {
                    let nonPill = insetOcclusions.first { item in
                        let r = item.rect
                        let aspect = r.height > 0.5 ? (r.width / r.height) : 1.0
                        let isCenteredPill = aspect > 2.1 && abs(r.midX - bounds.midX) < 18.0 && r.minY < 32.0
                        return !isCenteredPill
                    }
                    snapshot.cameraOcclusionInsetRect = nonPill?.rect ?? insetOcclusions.first?.rect
                }
            }
        }

        if snapshot != lastSnapshot {
            lastSnapshot = snapshot
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.onReservedRegionsChanged?(snapshot)
            }
        }
    }

    private func safeInset(rect: CGRect, by margins: UIEdgeInsets) -> CGRect {
        let inset = rect.inset(by: margins)
        if !inset.isNull {
            return inset
        }
        // If margins collapse height or width past zero, preserve exact inset center with non-negative size.
        let left = rect.minX + margins.left
        let right = rect.maxX - margins.right
        let top = rect.minY + margins.top
        let bottom = rect.maxY - margins.bottom
        let x = min(left, right)
        let y = min(top, bottom)
        let w = max(0, right - left)
        let h = max(0, bottom - top)
        return CGRect(x: x, y: y, width: w, height: h)
    }

    // MARK: - Floor-Half Ergonomic Touch Handling (Ignores Upright Panel Touches)

    private var currentSplitY: CGFloat {
        bounds.height * CGFloat(min(max(splitFraction, 0.15), 0.85))
    }

    private func isPointInFloorHalf(_ point: CGPoint) -> Bool {
        bounds.height > 1 && point.y > currentSplitY
    }

    private func normalizedFloorPoint(for point: CGPoint) -> SIMD2<Float> {
        let splitY = currentSplitY
        let floorHeight = max(bounds.height - splitY, 1.0)
        let width = max(bounds.width, 1.0)
        let nx = Float(min(max(point.x / width, 0.0), 1.0))
        let ny = Float(min(max((point.y - splitY) / floorHeight, 0.0), 1.0))
        return SIMD2<Float>(nx, ny)
    }

    @objc private func handleFloorPan(_ recognizer: UIPanGestureRecognizer) {
        let location = recognizer.location(in: self)
        let normPt = normalizedFloorPoint(for: location)

        switch recognizer.state {
        case .began:
            lastFloorDragPoint = normPt
            onFloorDrag?(normPt, .zero, .began)
        case .changed:
            let prev = lastFloorDragPoint ?? normPt
            let delta = normPt - prev
            lastFloorDragPoint = normPt
            onFloorDrag?(normPt, delta, .changed)
        case .ended, .cancelled, .failed:
            let prev = lastFloorDragPoint ?? normPt
            let delta = normPt - prev
            lastFloorDragPoint = nil
            onFloorDrag?(normPt, delta, .ended)
        default:
            break
        }
    }

    @objc private func handleFloorPinch(_ recognizer: UIPinchGestureRecognizer) {
        guard recognizer.state == .changed else { return }
        let scale = Float(recognizer.scale)
        recognizer.scale = 1.0
        if scale.isFinite && scale > 0.01 {
            onFloorPinch?(scale)
        }
    }

    @objc private func handleFloorDoubleTap(_ recognizer: UITapGestureRecognizer) {
        guard recognizer.state == .ended else { return }
        let pt = recognizer.location(in: self)
        if isPointInFloorHalf(pt) {
            onFloorDoubleTap?()
        }
    }
}

// MARK: - CAMetalDisplayLinkDelegate

private struct MainThreadDisplayLinkUpdate: @unchecked Sendable {
    let drawable: CAMetalDrawable
    let targetTimestamp: CFTimeInterval
    let targetPresentationTimestamp: CFTimeInterval
}

extension MetalStageView: CAMetalDisplayLinkDelegate {
    nonisolated func metalDisplayLink(_ link: CAMetalDisplayLink, needsUpdate update: CAMetalDisplayLink.Update) {
        // CAMetalDisplayLink is scheduled on RunLoop.main; guard Thread.isMainThread so assumeIsolated can never trap.
        let payload = MainThreadDisplayLinkUpdate(
            drawable: update.drawable,
            targetTimestamp: update.targetTimestamp,
            targetPresentationTimestamp: update.targetPresentationTimestamp
        )
        if Thread.isMainThread {
            MainActor.assumeIsolated {
                self.handleDisplayLinkUpdate(payload)
            }
        } else {
            DispatchQueue.main.async { [weak self] in
                self?.handleDisplayLinkUpdate(payload)
            }
        }
    }
}

// MARK: - UIGestureRecognizerDelegate

extension MetalStageView: UIGestureRecognizerDelegate {
    override func gestureRecognizerShouldBegin(_ gestureRecognizer: UIGestureRecognizer) -> Bool {
        let loc = gestureRecognizer.location(in: self)
        return isPointInFloorHalf(loc)
    }

    func gestureRecognizer(
        _ gestureRecognizer: UIGestureRecognizer,
        shouldRecognizeSimultaneouslyWith otherGestureRecognizer: UIGestureRecognizer
    ) -> Bool {
        // Allow simultaneous pan & pinch on the floor half without stealing from double-tap
        if (gestureRecognizer === floorPanGesture && otherGestureRecognizer === floorPinchGesture) ||
            (gestureRecognizer === floorPinchGesture && otherGestureRecognizer === floorPanGesture) {
            return true
        }
        return false
    }
}

// MARK: - SwiftUI Bridge

struct MetalStageRepresentable: UIViewRepresentable {
    let device: MTLDevice?
    let preferredMaxFPS: Int
    let isPaused: Bool
    let isCameraActive: Bool
    let splitFraction: Float
    let onRenderFrame: (CAMetalDrawable, CFTimeInterval, CFTimeInterval) -> Void
    let onReservedRegionsChanged: (ReservedRegionsSnapshot) -> Void
    let onFloorDrag: (SIMD2<Float>, SIMD2<Float>, DragPhase) -> Void
    let onFloorPinch: (Float) -> Void
    let onFloorDoubleTap: () -> Void

    init(
        device: MTLDevice? = MTLCreateSystemDefaultDevice(),
        preferredMaxFPS: Int = 120,
        isPaused: Bool = false,
        isCameraActive: Bool = false,
        splitFraction: Float = 0.5,
        onRenderFrame: @escaping (CAMetalDrawable, CFTimeInterval, CFTimeInterval) -> Void,
        onReservedRegionsChanged: @escaping (ReservedRegionsSnapshot) -> Void,
        onFloorDrag: @escaping (SIMD2<Float>, SIMD2<Float>, DragPhase) -> Void,
        onFloorPinch: @escaping (Float) -> Void = { _ in },
        onFloorDoubleTap: @escaping () -> Void = {}
    ) {
        self.device = device
        self.preferredMaxFPS = preferredMaxFPS
        self.isPaused = isPaused
        self.isCameraActive = isCameraActive
        self.splitFraction = splitFraction
        self.onRenderFrame = onRenderFrame
        self.onReservedRegionsChanged = onReservedRegionsChanged
        self.onFloorDrag = onFloorDrag
        self.onFloorPinch = onFloorPinch
        self.onFloorDoubleTap = onFloorDoubleTap
    }

    func makeUIView(context: Context) -> MetalStageView {
        let view = MetalStageView(device: device)
        applyConfiguration(to: view)
        return view
    }

    func updateUIView(_ uiView: MetalStageView, context: Context) {
        applyConfiguration(to: uiView)
    }

    static func dismantleUIView(_ uiView: MetalStageView, coordinator: ()) {
        uiView.stopDisplayLink()
    }

    private func applyConfiguration(to view: MetalStageView) {
        view.preferredMaxFPS = preferredMaxFPS
        view.isPaused = isPaused
        view.isCameraActive = isCameraActive
        view.splitFraction = splitFraction
        view.onRenderFrame = onRenderFrame
        view.onReservedRegionsChanged = onReservedRegionsChanged
        view.onFloorDrag = onFloorDrag
        view.onFloorPinch = onFloorPinch
        view.onFloorDoubleTap = onFloorDoubleTap
    }
}
