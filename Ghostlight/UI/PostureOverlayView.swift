import SwiftUI

struct PostureOverlayView: View {
    let posture: TabletopPosture
    let hingeAngleDegrees: Float
    let onDismiss: () -> Void

    var body: some View {
        if posture == .closedCoverDisplay {
            // Compact non-intrusive banner so the 3D hologram stays clearly visible on the cover screen
            HStack(spacing: 10) {
                Image(systemName: iconName)
                    .font(.system(size: 18, weight: .semibold))
                    .foregroundStyle(accentColor)

                VStack(alignment: .leading, spacing: 2) {
                    Text(headline)
                        .font(.system(size: 12, weight: .semibold, design: .rounded))
                        .foregroundStyle(.white)
                    Text(detail)
                        .font(.system(size: 10.5, weight: .regular))
                        .foregroundStyle(.white.opacity(0.76))
                        .lineLimit(2)
                }

                Spacer(minLength: 4)

                Button(action: onDismiss) {
                    Text(dismissButtonTitle)
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(.black)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(.white.opacity(0.92), in: Capsule())
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 9)
            .background(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(.black.opacity(0.74))
                    .overlay(
                        RoundedRectangle(cornerRadius: 14, style: .continuous)
                            .stroke(accentColor.opacity(0.45), lineWidth: 1)
                    )
            )
            .padding(.horizontal, 12)
            .shadow(color: .black.opacity(0.5), radius: 12, y: 4)
            .transition(.opacity.combined(with: .move(edge: .bottom)))
        } else if posture == .reversedCameraOnFloor || posture == .flatOrUnfolded {
            VStack(spacing: 12) {
                Image(systemName: iconName)
                    .font(.system(size: 28, weight: .semibold))
                    .foregroundStyle(accentColor)

                Text(headline)
                    .font(.system(size: 16, weight: .semibold, design: .rounded))
                    .foregroundStyle(.white)
                    .multilineTextAlignment(.center)

                Text(detail)
                    .font(.system(size: 13, weight: .regular))
                    .foregroundStyle(.white.opacity(0.76))
                    .multilineTextAlignment(.center)

                HStack(spacing: 12) {
                    Text(String(format: "Hinge %.0f°", hingeAngleDegrees))
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.65))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(.white.opacity(0.08), in: Capsule())

                    Button(action: onDismiss) {
                        Text(dismissButtonTitle)
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(.black)
                            .padding(.horizontal, 14)
                            .padding(.vertical, 6)
                            .background(.white.opacity(0.92), in: Capsule())
                    }
                    .buttonStyle(.plain)
                }
                .padding(.top, 2)
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 16)
            .frame(maxWidth: 340)
            .background(
                RoundedRectangle(cornerRadius: 18, style: .continuous)
                    .fill(.black.opacity(0.76))
                    .overlay(
                        RoundedRectangle(cornerRadius: 18, style: .continuous)
                            .stroke(accentColor.opacity(0.42), lineWidth: 1)
                    )
            )
            .shadow(color: .black.opacity(0.55), radius: 18, y: 8)
            .transition(.opacity.combined(with: .scale(scale: 0.96)))
        }
    }

    private var iconName: String {
        switch posture {
        case .closedCoverDisplay:
            return "rectangle.split.1x2.fill"
        case .reversedCameraOnFloor:
            return "arrow.up.and.down.circle.fill"
        case .flatOrUnfolded:
            return "laptopcomputer"
        default:
            return "checkmark.circle"
        }
    }

    private var accentColor: Color {
        switch posture {
        case .closedCoverDisplay:
            return Color(red: 0.30, green: 0.88, blue: 0.98)
        case .reversedCameraOnFloor:
            return Color(red: 1.0, green: 0.56, blue: 0.36)
        case .flatOrUnfolded:
            return Color(red: 0.30, green: 0.88, blue: 0.98)
        default:
            return .green
        }
    }

    private var headline: String {
        switch posture {
        case .closedCoverDisplay:
            return "Open Your iPhone Duo"
        case .reversedCameraOnFloor:
            return "Flip Your iPhone Duo"
        case .flatOrUnfolded:
            return "Fold Like a Laptop (90°–135°)"
        default:
            return ""
        }
    }

    private var detail: String {
        switch posture {
        case .closedCoverDisplay:
            return "Open your iPhone Duo and fold it like a laptop (90°–135°) for the inner holographic stage."
        case .reversedCameraOnFloor:
            return "Flip your iPhone Duo so the camera half stands upright facing you and the lower half rests flat on the table."
        case .flatOrUnfolded:
            return "Fold your iPhone Duo like a laptop (90°–135°) for the holographic stage, or continue in Simulator / flat preview."
        default:
            return ""
        }
    }

    private var dismissButtonTitle: String {
        switch posture {
        case .closedCoverDisplay:
            return "Browse on Cover Screen"
        default:
            return "Continue Anyway"
        }
    }
}
