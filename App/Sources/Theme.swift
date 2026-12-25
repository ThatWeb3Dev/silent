import CoreText
import SwiftUI

extension Color {
    init(hex: UInt32, _ alpha: Double = 1) {
        self.init(.sRGB, red: Double(hex >> 16 & 255) / 255, green: Double(hex >> 8 & 255) / 255,
                  blue: Double(hex & 255) / 255, opacity: alpha)
    }
    static let ink = Color(hex: 0x030405)
    static let cyan1 = Color(hex: 0x00F5FF)
    static let muted = Color(hex: 0x8A97A0)
    static let faint = Color(hex: 0x54606A)
    static let hair = Color(hex: 0x00F5FF, 0.14)
    static let warn = Color(hex: 0xFFB454)
}

extension Font {
    /// Bundled fonts; if one fails to load SwiftUI falls back to San Francisco.
    static func mono(_ size: CGFloat) -> Font { .custom("JetBrainsMono-Regular", fixedSize: size) }
    static func inter(_ size: CGFloat) -> Font { .custom("Inter-Regular", fixedSize: size) }
    static func light(_ size: CGFloat) -> Font { .custom("Inter-Light", fixedSize: size) }

    static func registerBundled() {
        for ext in ["ttf", "otf"] {
            for url in Bundle.main.urls(forResourcesWithExtension: ext, subdirectory: nil) ?? [] {
                CTFontManagerRegisterFontsForURL(url as CFURL, .process, nil)
            }
        }
    }
}

/// Small technical caption.
struct Tag: View {
    var text: String
    var color: Color = .faint
    init(_ text: String, _ color: Color = .faint) { self.text = text; self.color = color }
    var body: some View {
        Text(text).font(.mono(10)).tracking(1.4).foregroundStyle(color).lineLimit(1)
    }
}

/// Four corner ticks instead of a rounded card.
struct Corners: Shape {
    var length: CGFloat = 10
    func path(in r: CGRect) -> Path {
        var p = Path()
        let l = min(length, r.width / 2, r.height / 2)
        for (x, y, dx, dy) in [(r.minX, r.minY, l, l), (r.maxX, r.minY, -l, l),
                               (r.minX, r.maxY, l, -l), (r.maxX, r.maxY, -l, -l)] {
            p.move(to: CGPoint(x: x + dx, y: y))
            p.addLine(to: CGPoint(x: x, y: y))
            p.addLine(to: CGPoint(x: x, y: y + dy))
        }
        return p
    }
}

struct Glass: ViewModifier {
    var active = false
    func body(content: Content) -> some View {
        content
            .background(Color(hex: 0x071015, 0.72))
            .overlay(Rectangle().strokeBorder(Color.hair, lineWidth: 0.5))
            .overlay(Corners().stroke(Color.cyan1.opacity(active ? 0.9 : 0.4), lineWidth: 1))
            .shadow(color: Color.cyan1.opacity(active ? 0.22 : 0.05), radius: active ? 16 : 8)
    }
}

extension View {
    func glass(_ active: Bool = false) -> some View { modifier(Glass(active: active)) }
}

struct TechButton: ButtonStyle {
    var primary = false
    func makeBody(configuration: Configuration) -> some View {
        TechButtonBody(configuration: configuration, primary: primary)
    }
}

private struct TechButtonBody: View {
    let configuration: ButtonStyleConfiguration
    let primary: Bool
    @Local var over = false
    @Environment(\.isEnabled) private var enabled

    var body: some View {
        let tint: Color = primary ? .cyan1 : .white
        configuration.label
            .font(.mono(11)).tracking(0.8)
            .foregroundStyle(tint.opacity(enabled ? (over ? 1 : 0.82) : 0.3))
            .padding(.horizontal, 12).padding(.vertical, 7)
            .background(Color.cyan1.opacity(configuration.isPressed ? 0.2 : over && enabled ? 0.1 : primary ? 0.06 : 0))
            .overlay(Rectangle().strokeBorder(Color.cyan1.opacity(primary || over ? 0.55 : 0.18), lineWidth: 0.7))
            .contentShape(Rectangle())
            .scaleEffect(configuration.isPressed ? 0.98 : 1)
            .animation(.easeOut(duration: 0.14), value: over)
            .animation(.easeOut(duration: 0.1), value: configuration.isPressed)
            .onHover { over = $0 }
    }
}

/// Faint technical grid with film grain. Drawn once; costs nothing per frame.
struct Backdrop: View {
    var body: some View {
        ZStack {
            Color.ink
            RadialGradient(colors: [Color(hex: 0x0A3550, 0.32), .clear], center: .center, startRadius: 0, endRadius: 760)
            Canvas { g, size in
                var grid = Path()
                for x in stride(from: 0, through: size.width, by: 48) {
                    grid.move(to: CGPoint(x: x, y: 0))
                    grid.addLine(to: CGPoint(x: x, y: size.height))
                }
                for y in stride(from: 0, through: size.height, by: 48) {
                    grid.move(to: CGPoint(x: 0, y: y))
                    grid.addLine(to: CGPoint(x: size.width, y: y))
                }
                g.stroke(grid, with: .color(Color.cyan1.opacity(0.028)), lineWidth: 0.5)
            }
            Grain()
        }
        .drawingGroup()
        .ignoresSafeArea()
        .accessibilityHidden(true)
    }
}

struct Grain: View {
    private static let tile: CGImage? = {
        let n = 160
        var rng = SystemRandomNumberGenerator()
        let bytes = (0..<n * n).map { _ in UInt8.random(in: 0...255, using: &rng) }
        guard let p = CGDataProvider(data: Data(bytes) as CFData) else { return nil }
        return CGImage(width: n, height: n, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: n,
                       space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: 0), provider: p,
                       decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }()

    var body: some View {
        if let tile = Self.tile {
            Image(decorative: tile, scale: 2).resizable(resizingMode: .tile)
                .opacity(0.035).blendMode(.screen).allowsHitTesting(false)
        }
    }
}

/// 8-bit grayscale patches from the engine as an image.
func grayImage(_ data: Data, width: Int, height: Int) -> CGImage? {
    guard width > 0, height > 0, data.count >= width * height,
          let p = CGDataProvider(data: data as CFData) else { return nil }
    return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: width,
                   space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: 0), provider: p,
                   decode: nil, shouldInterpolate: true, intent: .defaultIntent)
}

func clock(_ s: Double) -> String {
    let n = max(0, Int(s))
    return String(format: "%02d:%02d:%02d", n / 3600, n / 60 % 60, n % 60)
}
