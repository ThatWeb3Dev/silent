import SwiftUI

/// Everything drawn on the face. All positions come from the tracked points of the frame
/// that is on screen at that moment.
struct FaceOverlay: View {
    @ObservedObject var track: LiveTrack
    let mode: ViewMode
    var lipsOnly = false
    @Environment(\.accessibilityReduceMotion) private var still

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30, paused: false)) { time in
            let now = still ? 0 : time.date.timeIntervalSinceReferenceDate
            Canvas { g, size in
                let map = FrameMap(view: size, frame: track.frameSize)
                let pts = track.points.map { map($0) }
                if pts.count >= 468 {
                    if !lipsOnly {
                        mesh(g, pts, now)
                        scan(g, pts, now)
                        measure(g, pts, map.scale)
                        heading(g, pts)
                    }
                    particles(g, pts, now)
                    lips(g, pts)
                    if !lipsOnly { mouthBox(g, pts) }
                }
                if !lipsOnly { guides(g, size, pts, now) }
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    private var motion: Double { min(1, (track.info?.motion ?? 0) / 0.03) }

    private func edges(_ list: [UInt16], _ p: [CGPoint]) -> Path {
        var path = Path()
        for i in stride(from: 0, to: list.count - 1, by: 2) {
            path.move(to: p[Int(list[i])])
            path.addLine(to: p[Int(list[i + 1])])
        }
        return path
    }

    private func loop(_ ids: [Int], _ p: [CGPoint]) -> Path {
        var path = Path()
        path.addLines(ids.map { p[$0] })
        path.closeSubpath()
        return path
    }

    private func mesh(_ g: GraphicsContext, _ p: [CGPoint], _ now: Double) {
        let strength: Double = mode == .mesh ? 0.34 : mode == .holo ? 0.24 : 0.09
        g.stroke(edges(MeshTopology.tessellation, p), with: .color(Color.cyan1.opacity(strength)), lineWidth: 0.5)
        g.stroke(edges(MeshTopology.contours, p), with: .color(Color.cyan1.opacity(strength * 1.8)), lineWidth: 0.8)
        var dots = Path()
        let r: CGFloat = mode == .mesh || mode == .holo ? 1.1 : 0.8
        for q in p { dots.addEllipse(in: CGRect(x: q.x - r, y: q.y - r, width: 2 * r, height: 2 * r)) }
        g.fill(dots, with: .color(Color.white.opacity(mode == .camera ? 0.3 : 0.55)))
    }

    private func lips(_ g: GraphicsContext, _ p: [CGPoint]) {
        let outer = loop(MeshTopology.outerLip, p), inner = loop(MeshTopology.innerLip, p)
        var glow = g
        glow.addFilter(.blur(radius: 5))
        glow.stroke(outer, with: .color(Color.cyan1.opacity(0.45 + 0.4 * motion)), lineWidth: 5)
        g.fill(outer, with: .color(Color.cyan1.opacity(0.05 + 0.08 * motion)))
        g.stroke(outer, with: .color(.cyan1), lineWidth: 1.4)
        g.stroke(inner, with: .color(Color.cyan1.opacity(0.75)), lineWidth: 0.9)
        for i in MeshTopology.outerLip {
            g.fill(Path(ellipseIn: CGRect(x: p[i].x - 1.6, y: p[i].y - 1.6, width: 3.2, height: 3.2)), with: .color(.white))
        }
    }

    /// Dots leave each lip point at a rate and distance set by measured lip motion.
    private func particles(_ g: GraphicsContext, _ p: [CGPoint], _ now: Double) {
        guard motion > 0.12 else { return }
        let ids = MeshTopology.outerLip
        let cx = ids.reduce(0) { $0 + p[$1].x } / CGFloat(ids.count)
        let cy = ids.reduce(0) { $0 + p[$1].y } / CGFloat(ids.count)
        for (k, i) in ids.enumerated() {
            for n in 0..<2 {
                let phase = (now * 0.9 + Double(k) * 0.37 + Double(n) * 0.5).truncatingRemainder(dividingBy: 1)
                let reach = CGFloat(phase * 0.7 * motion)
                let x = p[i].x + (p[i].x - cx) * reach, y = p[i].y + (p[i].y - cy) * reach * 1.6
                g.fill(Path(ellipseIn: CGRect(x: x - 1, y: y - 1, width: 2, height: 2)),
                       with: .color(Color.cyan1.opacity((1 - phase) * 0.7 * motion)))
            }
        }
    }

    private func box(_ ids: [Int], _ p: [CGPoint]) -> CGRect {
        let xs = ids.map { p[$0].x }, ys = ids.map { p[$0].y }
        let x0 = xs.min() ?? 0, y0 = ys.min() ?? 0
        return CGRect(x: x0, y: y0, width: (xs.max() ?? 0) - x0, height: (ys.max() ?? 0) - y0)
    }

    private func label(_ g: GraphicsContext, _ s: String, at p: CGPoint, _ anchor: UnitPoint = .topLeading,
                       _ c: Color = Color.cyan1.opacity(0.85)) {
        g.draw(Text(s).font(.mono(9.5)).foregroundColor(c), at: p, anchor: anchor)
    }

    private func mouthBox(_ g: GraphicsContext, _ p: [CGPoint]) {
        let r = box(MeshTopology.outerLip, p).insetBy(dx: -18, dy: -16)
        g.stroke(Path(r), with: .color(Color.cyan1.opacity(0.22)), lineWidth: 0.6)
        g.stroke(Corners(length: 9).path(in: r), with: .color(.cyan1), lineWidth: 1.3)
        let raw = track.points
        guard raw.count > 291 else { return }
        let x = (raw[61].x + raw[291].x) / 2, y = (raw[61].y + raw[291].y) / 2
        label(g, String(format: "MOUTH  X %04.0f  Y %04.0f", x, y), at: CGPoint(x: r.minX, y: r.maxY + 6))
        label(g, String(format: "OPEN %.2f", track.info?.openness ?? 0), at: CGPoint(x: r.maxX, y: r.minY - 6), .bottomTrailing)
    }

    private func scan(_ g: GraphicsContext, _ p: [CGPoint], _ now: Double) {
        let f = box(Array(0..<468), p)
        let y = f.minY + f.height * CGFloat(0.5 - 0.5 * cos(now * 1.1))
        let band = CGRect(x: f.minX - 14, y: y - 26, width: f.width + 28, height: 26)
        g.fill(Path(band), with: .linearGradient(
            Gradient(colors: [.clear, Color.cyan1.opacity(0.10)]),
            startPoint: CGPoint(x: 0, y: band.minY), endPoint: CGPoint(x: 0, y: band.maxY)))
        g.stroke(Path { $0.move(to: CGPoint(x: band.minX, y: y)); $0.addLine(to: CGPoint(x: band.maxX, y: y)) },
                 with: .color(Color.cyan1.opacity(0.4)), lineWidth: 0.7)
    }

    private func measure(_ g: GraphicsContext, _ p: [CGPoint], _ scale: CGFloat) {
        let f = box(Array(0..<468), p)
        let x = f.maxX + 26
        g.stroke(Path { q in
            q.move(to: CGPoint(x: x - 5, y: f.minY)); q.addLine(to: CGPoint(x: x + 5, y: f.minY))
            q.move(to: CGPoint(x: x, y: f.minY)); q.addLine(to: CGPoint(x: x, y: f.maxY))
            q.move(to: CGPoint(x: x - 5, y: f.maxY)); q.addLine(to: CGPoint(x: x + 5, y: f.maxY))
        }, with: .color(Color.white.opacity(0.22)), lineWidth: 0.6)
        label(g, String(format: "%.0f PX", f.height / scale), at: CGPoint(x: x + 9, y: f.midY), .leading, Color.white.opacity(0.5))
        let a = p[33], b = p[263]
        g.stroke(Path { $0.move(to: a); $0.addLine(to: b) }, with: .color(Color.white.opacity(0.18)),
                 style: StrokeStyle(lineWidth: 0.6, dash: [3, 4]))
        label(g, String(format: "IOD %.0f", track.info?.iod ?? 0), at: CGPoint(x: f.midX, y: min(a.y, b.y) - 12), .bottom,
              Color.white.opacity(0.5))
    }

    /// Where the head points, from measured yaw and pitch.
    private func heading(_ g: GraphicsContext, _ p: [CGPoint]) {
        guard let i = track.info else { return }
        let f = box(Array(0..<468), p)
        let yaw = (i.yaw ?? 0) * .pi / 180, pitch = (i.pitch ?? 0) * .pi / 180
        let from = p[4], len = f.width * 0.55
        let to = CGPoint(x: from.x - CGFloat(sin(yaw)) * len, y: from.y + CGFloat(sin(pitch)) * len)
        g.stroke(Path { $0.move(to: from); $0.addLine(to: to) }, with: .color(Color.cyan1.opacity(0.7)), lineWidth: 1)
        g.stroke(Path(ellipseIn: CGRect(x: to.x - 4, y: to.y - 4, width: 8, height: 8)), with: .color(.cyan1), lineWidth: 1)
    }

    private func guides(_ g: GraphicsContext, _ size: CGSize, _ p: [CGPoint], _ now: Double) {
        let c = CGPoint(x: size.width / 2, y: size.height / 2)
        g.stroke(Path { q in
            for s in [-1.0, 1.0] {
                q.move(to: CGPoint(x: c.x + 14 * s, y: c.y)); q.addLine(to: CGPoint(x: c.x + 30 * s, y: c.y))
                q.move(to: CGPoint(x: c.x, y: c.y + 14 * s)); q.addLine(to: CGPoint(x: c.x, y: c.y + 30 * s))
            }
        }, with: .color(Color.white.opacity(0.3)), lineWidth: 0.7)
        if p.isEmpty {
            let h = size.height * 0.62, w = h * 0.74
            let r = CGRect(x: c.x - w / 2, y: c.y - h / 2, width: w, height: h)
            let pulse = 0.35 + 0.2 * sin(now * 2)
            g.stroke(Path(ellipseIn: r), with: .color(Color.cyan1.opacity(pulse)), style: StrokeStyle(lineWidth: 1, dash: [4, 7]))
            let y = r.minY + h * CGFloat(0.5 - 0.5 * cos(now * 1.4))
            g.stroke(Path { $0.move(to: CGPoint(x: r.minX, y: y)); $0.addLine(to: CGPoint(x: r.maxX, y: y)) },
                     with: .color(Color.cyan1.opacity(0.45)), lineWidth: 0.8)
        } else if let hint = FaceAdvice.hint(track, size) {
            label(g, hint, at: CGPoint(x: c.x, y: size.height - 22), .bottom, .warn)
        }
    }
}

/// Plain advice from measured position, size, angle and light.
enum FaceAdvice {
    @MainActor static func hint(_ track: LiveTrack, _ size: CGSize) -> String? {
        guard let i = track.info, i.face else { return nil }
        if (i.iod ?? 100) < 55 { return "MOVE CLOSER" }
        if (i.iod ?? 100) > 260 { return "MOVE BACK A LITTLE" }
        if abs(i.yaw ?? 0) > 22 { return "TURN TOWARDS THE CAMERA" }
        if abs(i.pitch ?? 0) > 28 { return "LEVEL YOUR HEAD WITH THE CAMERA" }
        if (i.light ?? 1) < 0.35 { return (i.luma ?? 128) < 100 ? "ADD LIGHT ON YOUR FACE" : "TOO MUCH LIGHT ON YOUR FACE" }
        if track.cameraFPS > 5, track.cameraFPS < 19 { return "LOW FRAME RATE. ADD LIGHT" }
        return nil
    }
}

/// The exact 96 × 96 patch the engine cuts for the model.
struct LipViewport: View {
    @ObservedObject var track: LiveTrack
    var side: CGFloat = 148

    var body: some View {
        ZStack {
            Color.black
            if let d = track.patch, let image = grayImage(d, width: 96, height: 96) {
                Image(decorative: image, scale: 1).resizable().interpolation(.high).scaleEffect(x: -1, y: 1)
            } else {
                Tag("NO LIPS")
            }
            Path { p in
                p.move(to: CGPoint(x: side / 2, y: 0)); p.addLine(to: CGPoint(x: side / 2, y: side))
                p.move(to: CGPoint(x: 0, y: side / 2)); p.addLine(to: CGPoint(x: side, y: side / 2))
            }.stroke(Color.cyan1.opacity(0.18), lineWidth: 0.5)
        }
        .frame(width: side, height: side)
        .overlay(alignment: .topLeading) { Tag("LIPS 96×96", .cyan1).padding(6) }
        .glass()
        .accessibilityLabel("Magnified view of your lips")
    }
}

/// Waveform of measured mouth opening and movement. No sound is involved.
struct MouthWave: View {
    @ObservedObject var track: LiveTrack

    var body: some View {
        Canvas { g, size in
            let n = track.wave.count
            let step = size.width / CGFloat(n), mid = size.height / 2
            var bars = Path(), line = Path()
            for (i, v) in track.wave.enumerated() {
                let x = (CGFloat(i) + 0.5) * step
                let h = max(0.5, min(1, CGFloat(v.motion / 0.035)) * mid * 0.95)
                bars.move(to: CGPoint(x: x, y: mid - h))
                bars.addLine(to: CGPoint(x: x, y: mid + h))
                let y = mid - min(1, CGFloat(v.open) * 1.6) * mid * 0.9
                i == 0 ? line.move(to: CGPoint(x: x, y: y)) : line.addLine(to: CGPoint(x: x, y: y))
            }
            let fade = GraphicsContext.Shading.linearGradient(
                Gradient(colors: [Color.cyan1.opacity(0.08), Color.cyan1.opacity(0.9)]),
                startPoint: .zero, endPoint: CGPoint(x: size.width, y: 0))
            g.stroke(bars, with: fade, lineWidth: max(1, step * 0.45))
            g.stroke(line, with: .color(Color.white.opacity(0.55)), lineWidth: 0.8)
        }
        .accessibilityLabel("Mouth movement waveform")
    }
}
