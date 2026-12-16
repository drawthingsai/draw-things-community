import AVFoundation
import Diffusion
import Exporter
import NNC
import XCTest

final class VideoExporterTests: XCTestCase {
  @MainActor func testCancellationWithBufferedFramesAndReuse() async throws {
    let exporter = VideoExporter(format: .h264)
    var frame = Tensor<FloatType>(.CPU, .NHWC(1, 64, 64, 3))
    frame.withUnsafeMutableBytes { bytes in
      _ = bytes.initializeMemory(as: UInt8.self, repeating: 0)
    }
    for cancel in [true, false] {
      let url = FileManager.default.temporaryDirectory.appendingPathComponent(
        UUID().uuidString + ".mov")
      defer { try? FileManager.default.removeItem(at: url) }
      let done = expectation(description: "Video writer completed")
      exporter.startVideoExporting(
        frameDuration: VideoExporter.frameDuration(for: 24), outputFileURL: url,
        imageSize: CGSize(width: 64, height: 64)
      ) { success in
        XCTAssertEqual(success, !cancel)
        done.fulfill()
      }
      // Abort on the export queue once the first pixel buffer is pending.
      exporter.appendFrame(frame: frame) {
        if cancel { exporter.abortVideoExporting() }
      }
      exporter.appendFrame(frame: frame) { XCTAssertFalse(cancel) }
      exporter.markFrameAppendingEnd()
      await fulfillment(of: [done], timeout: 10)
      XCTAssertFalse(exporter.isExportingInProgress)
      if !cancel {
        let asset = AVURLAsset(url: url)
        let duration = try await asset.load(.duration)
        XCTAssertEqual(duration.seconds, 2.0 / 24, accuracy: 0.001)
      }
    }
  }
}
