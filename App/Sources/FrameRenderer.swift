import CoreImage
import MetalKit
import SwiftUI

/// Draws camera frames on the GPU with the look of the chosen view mode.
final class FrameRenderer: NSObject, MTKViewDelegate, @unchecked Sendable {
    private let device = MTLCreateSystemDefaultDevice()
    private lazy var queue = device?.makeCommandQueue()
    private lazy var context: CIContext? = device.map { CIContext(mtlDevice: $0, options: [.cacheIntermediates: false]) }
    private let lock = NSLock()
    private var buffer: CVPixelBuffer?
    private var views = NSHashTable<MTKView>.weakObjects()
    var mode: ViewMode = .camera

    func makeView() -> MTKView {
        let v = MTKView(frame: .zero, device: device)
        v.framebufferOnly = false
        v.isPaused = true
        v.enableSetNeedsDisplay = false
        v.colorPixelFormat = .bgra8Unorm
        v.clearColor = MTLClearColor(red: 3 / 255, green: 4 / 255, blue: 5 / 255, alpha: 1)
        v.delegate = self
        views.add(v)
        return v
    }

    func show(_ b: CVPixelBuffer) {
        lock.withLock { buffer = b }
        redraw()
    }

    func clear() {
        lock.withLock { buffer = nil }
        redraw()
    }

    private func redraw() {
        DispatchQueue.main.async { [self] in
            for v in views.allObjects where v.window != nil { v.draw() }
        }
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        guard let drawable = view.currentDrawable, let context, let commands = queue?.makeCommandBuffer() else { return }
        let size = view.drawableSize
        let bounds = CGRect(origin: .zero, size: size)
        let black = CIImage(color: CIColor(red: 3 / 255, green: 4 / 255, blue: 5 / 255)).cropped(to: bounds)
        var image = black
        if let b = lock.withLock({ buffer }), size.width > 0, size.height > 0 {
            let source = CIImage(cvPixelBuffer: b)
            let styled = style(source).cropped(to: source.extent)
            let w = source.extent.width, h = source.extent.height
            let s = max(size.width / w, size.height / h)               // aspect fill
            let t = CGAffineTransform(translationX: size.width / 2, y: size.height / 2)
                .scaledBy(x: -s, y: s)                                 // mirrored, like a mirror
                .translatedBy(x: -w / 2, y: -h / 2)
            image = styled.transformed(by: t).composited(over: black).cropped(to: bounds)
        }
        context.render(image, to: drawable.texture, commandBuffer: commands, bounds: bounds,
                       colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)
        commands.present(drawable)
        commands.commit()
    }

    private func style(_ i: CIImage) -> CIImage {
        func controls(_ image: CIImage, saturation: Double, brightness: Double, contrast: Double) -> CIImage {
            image.applyingFilter("CIColorControls", parameters: [
                kCIInputSaturationKey: saturation, kCIInputBrightnessKey: brightness, kCIInputContrastKey: contrast])
        }
        switch mode {
        case .camera: return controls(i, saturation: 0.82, brightness: -0.03, contrast: 1.04)
        case .mesh: return controls(i, saturation: 0.25, brightness: -0.22, contrast: 0.9)
        case .mono: return controls(i, saturation: 0, brightness: -0.04, contrast: 1.18)
        case .holo:
            let edges = controls(i, saturation: 0, brightness: 0, contrast: 1)
                .applyingFilter("CIEdges", parameters: [kCIInputIntensityKey: 2.2])
            return edges.applyingFilter("CIColorMatrix", parameters: [
                "inputRVector": CIVector(x: 0.02, y: 0, z: 0, w: 0),
                "inputGVector": CIVector(x: 0.60, y: 0, z: 0, w: 0),
                "inputBVector": CIVector(x: 0.72, y: 0, z: 0, w: 0),
                "inputAVector": CIVector(x: 0, y: 0, z: 0, w: 1)])
        }
    }
}

struct CameraView: NSViewRepresentable {
    let renderer: FrameRenderer
    let mode: ViewMode

    func makeNSView(context: Context) -> MTKView { renderer.makeView() }
    func updateNSView(_ view: MTKView, context: Context) { renderer.mode = mode }
}

/// Maps camera pixels to view points: aspect fill, mirrored.
struct FrameMap {
    let scale: CGFloat
    let view: CGSize
    let frame: CGSize

    init(view: CGSize, frame: CGSize) {
        self.view = view
        self.frame = frame
        scale = max(view.width / max(1, frame.width), view.height / max(1, frame.height))
    }

    func callAsFunction(_ p: CGPoint) -> CGPoint {
        CGPoint(x: view.width / 2 - (p.x - frame.width / 2) * scale,
                y: view.height / 2 + (p.y - frame.height / 2) * scale)
    }
}
