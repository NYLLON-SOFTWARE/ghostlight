import SwiftUI
import UIKit
import UniformTypeIdentifiers

final class GhostlightAppDelegate: NSObject, UIApplicationDelegate {
    func application(
        _ application: UIApplication,
        supportedInterfaceOrientationsFor window: UIWindow?
    ) -> UIInterfaceOrientationMask {
        .portrait
    }
}

@main
struct GhostlightApp: App {
    @UIApplicationDelegateAdaptor(GhostlightAppDelegate.self) private var appDelegate
    @StateObject private var appState = AppState()

    var body: some Scene {
        WindowGroup {
            GhostlightRootView(appState: appState)
        }
    }
}

struct GhostlightRootView: View {
    @ObservedObject var appState: AppState
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    @State private var showFileImporter: Bool = false
    @State private var isMirrorFileImport: Bool = false

    static let supported3DAssetTypes: [UTType] = {
        var types: [UTType] = [.usdz, .threeDContent, .folder, .image]
        for ext in ["usd", "usda", "usdc", "glb", "gltf", "bin", "obj", "stl", "ply", "abc", "mtl", "tga", "exr", "hdr"] {
            if let t = UTType(filenameExtension: ext), !types.contains(t) {
                types.append(t)
            }
        }
        return types
    }()

    static let supportedMirrorAvatarTypes: [UTType] = {
        var types: [UTType] = [.folder, .threeDContent, .image]
        for ext in ["glb", "gltf", "bin"] {
            if let t = UTType(filenameExtension: ext), !types.contains(t) {
                types.append(t)
            }
        }
        return types
    }()

    var body: some View {
        GeometryReader { proxy in
            let totalHeight = max(proxy.size.height, 1)
            let splitY = totalHeight * CGFloat(min(max(appState.stageGeometry.splitFraction, 0.25), 0.75))
            let chromeVisible = !appState.isHUDHiddenForFilming
                && !appState.isHUDAutoHidden
                && !appState.isPhoropterPresented

            ZStack(alignment: .top) {
                // Full-screen dual-viewport 120 Hz Metal holographic stage
                MetalStageRepresentable(
                    device: appState.device,
                    preferredMaxFPS: appState.calibrationStore.settings.preferredMaxFPS,
                    isPaused: appState.isScenePaused,
                    isCameraActive: appState.isCameraActive,
                    splitFraction: appState.stageGeometry.splitFraction,
                    onRenderFrame: { drawable, targetTS, presentationTS in
                        appState.handleRenderFrame(
                            drawable: drawable,
                            targetTimestamp: targetTS,
                            targetPresentationTimestamp: presentationTS
                        )
                    },
                    onReservedRegionsChanged: { snapshot in
                        appState.handleReservedRegionsChanged(snapshot)
                    },
                    onFloorDrag: { point, delta, phase in
                        appState.handleFloorDrag(point: point, delta: delta, phase: phase)
                    },
                    onFloorPinch: { scale in
                        appState.handleFloorPinch(scale: scale)
                    },
                    onFloorDoubleTap: {
                        appState.handleFloorDoubleTap()
                    }
                )
                .simultaneousGesture(
                    TapGesture(count: 1).onEnded {
                        appState.noteUserInteraction()
                    }
                )
                .ignoresSafeArea()

                // Uncluttered edge-hugging stage chrome (upright right-edge zoom slider + floor turntable arc & corner buttons)
                VStack(spacing: 0) {
                    // Upright half: transparent everywhere except sleek right-edge vertical zoom slider pill
                    // (and non-interactive alignment reticle while Eye Exam is open)
                    ZStack(alignment: .trailing) {
                        Color.clear
                            .allowsHitTesting(false)

                        if appState.isPhoropterPresented && appState.activeRenderCalibration.showExamReticle {
                            EyeExamReticleOverlay(
                                stageGeometry: appState.stageGeometry,
                                liveDriftXMm: appState.phoropterSession.liveDriftXMm,
                                liveHeadXMm: appState.phoropterSession.liveHeadXMm
                            )
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                            .allowsHitTesting(false)
                            .transition(.opacity)
                        }

                        if appState.stageMode != .calibration {
                            VerticalZoomSliderPill(appState: appState)
                                .padding(.trailing, 10)
                                .opacity(chromeVisible ? 1 : 0)
                                .allowsHitTesting(chromeVisible)
                                .animation(reduceMotion ? nil : .easeInOut(duration: 0.25), value: chromeVisible)
                        }
                    }
                    .frame(height: splitY)

                    // Flat floor half: frosted semicircular turntable arc + tiny corner buttons (or compact Optometrist Phoropter strip)
                    ZStack(alignment: .bottom) {
                        if appState.stageMode != .calibration {
                            FrostedTurntableArc(appState: appState)
                                .frame(
                                    width: min(proxy.size.width * 0.88, 360),
                                    height: max(120, min((totalHeight - splitY) * 0.62, 220))
                                )
                                .padding(.bottom, max(proxy.safeAreaInsets.bottom, 8) + (appState.stageMode == .mirror ? 88 : 46))
                                .opacity(chromeVisible ? 1 : 0)
                                .allowsHitTesting(chromeVisible)
                                .animation(reduceMotion ? nil : .easeInOut(duration: 0.25), value: chromeVisible)
                        }

                        if appState.renderer == nil || appState.rendererStartupError != nil {
                            RendererStartupErrorView(
                                message: appState.rendererStartupError ?? "The 3D Metal stage renderer failed to initialize.",
                                onOpenDiagnostics: { appState.isDiagnosticsPresented = true }
                            )
                            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
                            .padding(.bottom, appState.isHUDHiddenForFilming ? 12 : 76)
                        } else if !appState.isPhoropterPresented
                            && !appState.isPostureOverlayDismissed
                            && (appState.stageGeometry.posture == .reversedCameraOnFloor ||
                                appState.stageGeometry.posture == .flatOrUnfolded ||
                                appState.stageGeometry.posture == .closedCoverDisplay)
                        {
                            PostureOverlayView(
                                posture: appState.stageGeometry.posture,
                                hingeAngleDegrees: appState.rawHingeAngleDegrees,
                                onDismiss: {
                                    withAnimation(.easeOut(duration: 0.2)) {
                                        appState.isPostureOverlayDismissed = true
                                    }
                                    appState.noteUserInteraction()
                                }
                            )
                            .frame(
                                maxWidth: .infinity,
                                maxHeight: .infinity,
                                alignment: appState.stageGeometry.posture == .closedCoverDisplay ? .bottom : .center
                            )
                            .padding(
                                .bottom,
                                appState.isHUDHiddenForFilming
                                    ? 16
                                    : (appState.stageGeometry.posture == .closedCoverDisplay
                                        ? max(proxy.safeAreaInsets.bottom, 8) + 56
                                        : 76)
                            )
                        }

                        if appState.isPhoropterPresented {
                            let floorAvailableHeight = max(180, (totalHeight - splitY) - max(proxy.safeAreaInsets.bottom, 6) - 10)
                            PhoropterOverlayView(
                                appState: appState,
                                session: appState.phoropterSession
                            )
                            .frame(maxHeight: floorAvailableHeight, alignment: .bottom)
                            .padding(.bottom, max(proxy.safeAreaInsets.bottom, 6))
                            .transition(reduceMotion ? .opacity : .move(edge: .bottom).combined(with: .opacity))
                        } else {
                            FloorControlBar(
                                appState: appState,
                                onOpenDiagnostics: { appState.isDiagnosticsPresented = true },
                                onOpenDrawer: { appState.isMarketDrawerPresented = true },
                                onStartEyeExam: { appState.startEyeExam(initialTab: .sway) },
                                onImportMirrorAvatar: {
                                    isMirrorFileImport = true
                                    showFileImporter = true
                                }
                            )
                            .padding(.bottom, max(proxy.safeAreaInsets.bottom, 8))
                            .opacity(chromeVisible ? 1 : 0)
                            .allowsHitTesting(chromeVisible)
                            .animation(reduceMotion ? nil : .easeInOut(duration: 0.25), value: chromeVisible)
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottom)
                }
            }
            .frame(width: proxy.size.width, height: proxy.size.height)
            .background(Color.black)
        }
        .ignoresSafeArea()
        .statusBarHidden(true)
        .persistentSystemOverlays(.hidden)
        .modifier(DeviceHingeObserverModifier { angleDegrees in
            appState.handleSystemHingeAngle(degrees: angleDegrees)
        })
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            appState.handleScenePhaseChange(scenePhase)
        }
        .onChange(of: scenePhase) { _, newPhase in
            appState.handleScenePhaseChange(newPhase)
        }
        .sheet(isPresented: $appState.isDiagnosticsPresented) {
            DiagnosticsSheet(appState: appState)
        }
        .sheet(isPresented: $appState.isMarketDrawerPresented) {
            MarketAndModelsSheet(
                appState: appState,
                onOpenFileImporter: {
                    isMirrorFileImport = false
                    showFileImporter = true
                },
                onOpenMirrorImporter: {
                    isMirrorFileImport = true
                    showFileImporter = true
                }
            )
        }
        .fileImporter(
            isPresented: $showFileImporter,
            allowedContentTypes: isMirrorFileImport ? Self.supportedMirrorAvatarTypes : Self.supported3DAssetTypes,
            allowsMultipleSelection: true
        ) { result in
            let routeToMirror = isMirrorFileImport
            isMirrorFileImport = false
            switch result {
            case .success(let urls):
                if !urls.isEmpty {
                    if routeToMirror || (appState.stageMode == .mirror && AppState.selectionTargetsGLBAvatar(urls)) {
                        appState.importMirrorAvatars(from: urls)
                    } else {
                        appState.importAssets(from: urls)
                    }
                }
            case .failure(let error):
                appState.importErrorMessage = error.localizedDescription
            }
        }
        .alert(
            "3D Asset Error",
            isPresented: Binding(
                get: { appState.importErrorMessage != nil },
                set: { if !$0 { appState.importErrorMessage = nil } }
            )
        ) {
            Button("OK", role: .cancel) {
                appState.importErrorMessage = nil
            }
        } message: {
            Text(appState.importErrorMessage ?? "")
        }
    }
}

private struct RendererStartupErrorView: View {
    let message: String
    let onOpenDiagnostics: () -> Void

    var body: some View {
        VStack(spacing: 12) {
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.system(size: 28, weight: .semibold))
                .foregroundStyle(Color(red: 1.0, green: 0.44, blue: 0.40))

            Text("3D Stage Renderer Unavailable")
                .font(.system(size: 16, weight: .semibold, design: .rounded))
                .foregroundStyle(.white)
                .multilineTextAlignment(.center)

            Text(message)
                .font(.system(size: 12, weight: .regular, design: .monospaced))
                .foregroundStyle(.white.opacity(0.78))
                .multilineTextAlignment(.center)

            Button(action: onOpenDiagnostics) {
                Text("Open Diagnostics")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(.black)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 6)
                    .background(.white.opacity(0.92), in: Capsule())
            }
            .buttonStyle(.plain)
            .padding(.top, 2)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 16)
        .frame(maxWidth: 340)
        .background(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .fill(.black.opacity(0.84))
                .overlay(
                    RoundedRectangle(cornerRadius: 18, style: .continuous)
                        .stroke(Color(red: 1.0, green: 0.44, blue: 0.40).opacity(0.55), lineWidth: 1)
                )
        )
        .shadow(color: .black.opacity(0.6), radius: 18, y: 8)
    }
}

struct DeviceHingeObserverModifier: ViewModifier {
    let onAngleDegrees: @MainActor @Sendable (Float) -> Void

    /// Constructs the `.onHingeChange` closure off-actor so Swift 6 never emits a `@MainActor`
    /// runtime executor trap if iOS delivers hinge updates off the main thread.
    @available(iOS 27.1, *)
    nonisolated static func makeHingeChangeHandler(
        onAngleDegrees: @escaping @MainActor @Sendable (Float) -> Void
    ) -> (_ oldContext: DeviceHingeContext, _ newContext: DeviceHingeContext) -> Void {
        return { _, newContext in
            if let degrees = newContext.hinge?.angle.degrees {
                let degFloat = Float(degrees)
                Task { @MainActor in
                    onAngleDegrees(degFloat)
                }
            }
        }
    }

    func body(content: Content) -> some View {
        if #available(iOS 27.1, *) {
            content.onHingeChange(Self.makeHingeChangeHandler(onAngleDegrees: onAngleDegrees))
        } else {
            content
        }
    }
}
