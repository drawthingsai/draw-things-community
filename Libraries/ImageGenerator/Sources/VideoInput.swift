#if canImport(AVFoundation) && canImport(CoreMedia) && canImport(CoreGraphics)
  import AVFoundation
  import CoreGraphics
  import Diffusion
  import Foundation
  import NNC

  extension ImageGeneratorUtils {
    /// Sample from the start, center-crop to cover the canvas and hold the last frame.
    /// The generator expects an NHWC RGB tensor in -1...1.
    public static func videoTensor(
      from asset: AVAsset, imageWidth: Int, imageHeight: Int, framesPerSecond: Double,
      numFrames: Int,
      isCancelled: () -> Bool = { false }
    ) -> Tensor<FloatType>? {
      guard imageWidth > 0, imageHeight > 0, framesPerSecond.isFinite, framesPerSecond > 0,
        numFrames > 0,
        let bitmap = CGContext(
          data: nil, width: imageWidth, height: imageHeight, bitsPerComponent: 8,
          bytesPerRow: imageWidth * 4, space: CGColorSpaceCreateDeviceRGB(),
          bitmapInfo: CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.noneSkipLast.rawValue),
        let data = bitmap.data
      else { return nil }
      bitmap.interpolationQuality = .high
      let rgba = data.assumingMemoryBound(to: UInt8.self)
      let generator = AVAssetImageGenerator(asset: asset)
      generator.appliesPreferredTrackTransform = true
      generator.requestedTimeToleranceBefore = .zero
      generator.requestedTimeToleranceAfter = .zero
      let end =
        asset.tracks(withMediaType: .video).first?.timeRange.end.seconds ?? asset.duration.seconds
      var tensor = Tensor<FloatType>(.CPU, .NHWC(numFrames, imageHeight, imageWidth, 3))
      let pixels = imageWidth * imageHeight
      let success = tensor.withUnsafeMutableBytes { bytes -> Bool in
        let rgb = bytes.bindMemory(to: FloatType.self)
        for frame in 0..<numFrames {
          guard !isCancelled() else { return false }
          let time = Double(frame) / framesPerSecond
          let offset = frame * pixels * 3
          let decoded = autoreleasepool { () -> Bool in
            guard frame == 0 || !end.isFinite || time < end,
              let image = try? generator.copyCGImage(
                at: CMTime(seconds: time, preferredTimescale: 60_000), actualTime: nil)
            else { return false }
            let scale = max(
              Double(imageWidth) / Double(image.width), Double(imageHeight) / Double(image.height))
            let width = Int((Double(image.width) * scale).rounded())
            let height = Int((Double(image.height) * scale).rounded())
            bitmap.draw(
              image,
              in: CGRect(
                x: (imageWidth - width) / 2, y: (imageHeight - height) / 2, width: width,
                height: height))
            return true
          }
          // Exact-time decoding can miss the final sample before the track's declared end.
          // Match CLI sampling by holding the previous frame and retrying at the next time.
          guard decoded else {
            guard frame > 0 else { return false }
            let destination = rgb.baseAddress!.advanced(by: offset)
            destination.update(from: destination.advanced(by: -pixels * 3), count: pixels * 3)
            continue
          }
          for pixel in 0..<pixels {
            for channel in 0..<3 {
              rgb[offset + pixel * 3 + channel] = FloatType(
                Float(rgba[pixel * 4 + channel]) / 127.5 - 1)
            }
          }
        }
        return true
      }
      return success ? tensor : nil
    }
  }
#endif
