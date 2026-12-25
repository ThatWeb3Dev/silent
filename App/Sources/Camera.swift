import AVFoundation
import CoreVideo

/// Video capture only. No audio device, input or permission is ever requested.
final class Camera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    enum State: Equatable { case off, starting, live, denied, failed(String) }

    /// Called on the capture queue.
    var onFrame: ((CVPixelBuffer, Double) -> Void)?
    /// Called on the main queue.
    var onState: ((State) -> Void)?

    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "silent.camera", qos: .userInteractive)
    private var configuredID: String?
    private var wanted = false
    private var announced = false

    override init() {
        super.init()
        _ = NotificationCenter.default.addObserver(forName: .AVCaptureSessionRuntimeError, object: session, queue: nil) { [weak self] note in
            let error = note.userInfo?[AVCaptureSessionErrorKey] as? NSError
            self?.report(.failed(error?.localizedDescription ?? "The camera stopped unexpectedly."))
        }
    }

    static func devices() -> [AVCaptureDevice] {
        AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera, .external, .continuityCamera],
            mediaType: .video, position: .unspecified).devices
    }

    func start(deviceID: String?) {
        wanted = true
        report(.starting)
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            run(deviceID)
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] ok in
                if ok { self?.run(deviceID) } else { self?.report(.denied) }
            }
        default:
            report(.denied)
        }
    }

    /// Releases the camera; the green light goes off.
    func stop() {
        wanted = false
        queue.async { [self] in
            if session.isRunning { session.stopRunning() }
            report(.off)
        }
    }

    private func report(_ s: State) {
        DispatchQueue.main.async { [weak self] in self?.onState?(s) }
    }

    private func run(_ id: String?) {
        queue.async { [self] in
            guard wanted else { return }
            do {
                try configure(id)
                announced = false
                session.startRunning()
            } catch {
                report(.failed(error.localizedDescription))
            }
        }
    }

    private struct Problem: LocalizedError {
        let text: String
        var errorDescription: String? { text }
    }

    private func configure(_ id: String?) throws {
        let all = Self.devices()
        let chosen = all.first { $0.uniqueID == id }
            ?? all.first { $0.deviceType == .builtInWideAngleCamera } ?? all.first
        guard let device = chosen else { throw Problem(text: "No camera was found.") }
        if configuredID == device.uniqueID { return }

        session.beginConfiguration()
        defer { session.commitConfiguration() }
        session.inputs.forEach { session.removeInput($0) }
        session.outputs.forEach { session.removeOutput($0) }
        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else { throw Problem(text: "The camera is not available.") }
        session.addInput(input)
        session.sessionPreset = session.canSetSessionPreset(.hd1280x720) ? .hd1280x720 : .high

        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        ]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddOutput(output) else { throw Problem(text: "The camera's video could not be read.") }
        session.addOutput(output)
        configuredID = device.uniqueID
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let pixels = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        if !announced {
            announced = true
            report(.live)
        }
        onFrame?(pixels, CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds)
    }

    /// Tightly packed NV12 copy for the engine.
    static func pack(_ buffer: CVPixelBuffer) -> (data: Data, width: Int, height: Int)? {
        guard CVPixelBufferGetPlaneCount(buffer) == 2 else { return nil }
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let w = CVPixelBufferGetWidth(buffer) & ~1, h = CVPixelBufferGetHeight(buffer) & ~1
        var out = Data(capacity: w * h * 3 / 2)
        for (plane, rows) in [(0, h), (1, h / 2)] {
            guard let base = CVPixelBufferGetBaseAddressOfPlane(buffer, plane) else { return nil }
            let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, plane)
            let bytes = base.assumingMemoryBound(to: UInt8.self)
            for row in 0..<rows { out.append(bytes + row * stride, count: w) }
        }
        return (out, w, h)
    }
}
