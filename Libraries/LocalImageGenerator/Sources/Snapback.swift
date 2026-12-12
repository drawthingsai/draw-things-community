import Diffusion
import Foundation
import NNC

#if canImport(C_ccv)
  import C_ccv
#elseif canImport(C_swiftpm_ccv)
  import C_swiftpm_ccv
#endif

/// Restore unchanged RGB pixels from the canvas, independently for each decoded edit.
enum Snapback {
  static func apply(
    to image: Tensor<FloatType>, reference: Tensor<FloatType>, pixelDifference: Float,
    blur: Float, feather: Float, shadeMatch: Bool
  ) -> Tensor<FloatType> {
    let shape = image.shape
    let source = reference.shape
    guard pixelDifference > 0, blur.isFinite, feather.isFinite,
      image.format == .NHWC, reference.format == .NHWC,
      shape.count == 4, source.count == 4, shape[0] > 0, source[0] > 0,
      shape[1] > 0, shape[2] > 0, shape[1] == source[1], shape[2] == source[2],
      shape[3] >= 3, source[3] >= 3, image.kind == .CPU, reference.kind == .CPU
    else { return image }
    // Pixel difference uses 8-bit levels, while the input tensors are in [-1, 1].
    let threshold = min(255, pixelDifference) * 2 / 255
    let sigma = min(64, max(0, blur))
    let radius = min(512, max(0, feather))
    let reference = reference.isContiguous ? reference : reference.copied()
    var output = image.copied()
    reference.withUnsafeBytes { sourceBytes in
      guard let original = sourceBytes.bindMemory(to: FloatType.self).baseAddress else { return }
      output.withUnsafeMutableBytes { outputBytes in
        guard let pixels = outputBytes.bindMemory(to: FloatType.self).baseAddress else { return }
        for n in 0..<shape[0] {
          composite(
            pixels + n * shape[1] * shape[2] * shape[3] + (shape[3] - 3), channels: shape[3],
            reference: original + (source[3] - 3), referenceChannels: source[3],
            width: shape[2], height: shape[1], threshold: threshold, sigma: sigma,
            radius: radius, shadeMatch: shadeMatch)
        }
      }
    }
    return output
  }

  // OpenCV's default border reflects without repeating the edge pixel. ccv_blur repeats it,
  // so pad by the full kernel radius before blurring.
  private static func reflectedIndices(_ size: Int, padding: Int) -> [Int] {
    let period = max(1, 2 * (size - 1))
    return (-padding..<(size + padding)).map {
      let offset = abs($0) % period
      return min(offset, period - offset)
    }
  }

  private static func composite(
    _ pixels: UnsafeMutablePointer<FloatType>, channels: Int,
    reference: UnsafePointer<FloatType>, referenceChannels: Int, width: Int, height: Int,
    threshold: Float, sigma: Float, radius: Float, shadeMatch: Bool
  ) {
    let padding = Int(ceil(4 * sigma))
    let columns = reflectedIndices(width, padding: padding)
    let rows = reflectedIndices(height, padding: padding)
    let type = Int32(CCV_32F | CCV_C1)
    var difference = ccv_dense_matrix_new(Int32(rows.count), Int32(columns.count), type, nil, 0)
    guard let diff = difference?.pointee.data.f32 else {
      if let difference { ccv_matrix_free(difference) }
      return
    }
    for y in rows.indices {
      let row = rows[y] * width
      for x in columns.indices {
        let i = row + columns[x]
        let edit = pixels + i * channels
        let ref = reference + i * referenceChannels
        let dr = abs(Float(edit[0]) - Float(ref[0]))
        let dg = abs(Float(edit[1]) - Float(ref[1]))
        let db = abs(Float(edit[2]) - Float(ref[2]))
        diff[y * columns.count + x] = (dr + dg + db) / 3
      }
    }
    if sigma > 0 {
      ccv_blur(difference, &difference, 0, Double(sigma))
    }
    let costs = ccv_dense_matrix_new(Int32(height), Int32(width), type, nil, 0)
    guard let cost = costs?.pointee.data.f32 else {
      ccv_matrix_free(difference)
      if let costs { ccv_matrix_free(costs) }
      return
    }
    let radiusSquared = radius * radius
    // With a hard edge, shade matching still samples the one-pixel outer ring.
    let ringRadius = max(1, radius.rounded(.toNearestOrEven))
    let ringSquared = ringRadius * ringRadius
    let outsideCost = max(radiusSquared, ringSquared) + 1
    var changed = 0
    for y in 0..<height {
      let row = diff + (y + padding) * columns.count + padding
      for x in 0..<width {
        let inCore = row[x] >= threshold
        cost[y * width + x] = inCore ? 0 : outsideCost
        if inCore { changed += 1 }
      }
    }
    ccv_matrix_free(difference)
    let count = width * height
    guard changed > 0 && changed < count else {
      ccv_matrix_free(costs)
      if changed == 0 {
        for i in 0..<count {
          (pixels + i * channels).update(from: reference + i * referenceChannels, count: 3)
        }
      }
      return
    }

    // GSEDT minimizes cost[q] + |p - q|². A finite cost outside the core caps distances
    // beyond the blend band without introducing infinities into the transform.
    var distances: UnsafeMutablePointer<ccv_dense_matrix_t>?
    ccv_distance_transform(costs, &distances, 0, nil, 0, nil, 0, 0, 0, 1, 1, Int32(CCV_GSEDT))
    ccv_matrix_free(costs)
    guard let distances else { return }
    defer { ccv_matrix_free(distances) }
    guard let squared = distances.pointee.data.f32 else { return }

    func lab(_ p: UnsafePointer<FloatType>) -> SIMD3<Float> {
      ColorCalibrator.rgbToLab(r: Float(p[0]), g: Float(p[1]), b: Float(p[2]))
    }
    var correction = SIMD3<Float>.zero
    if shadeMatch {
      var delta = SIMD3<Double>.zero
      var ringCount = 0
      for i in 0..<count where squared[i] > 0 && squared[i] <= ringSquared {
        delta += SIMD3<Double>(lab(reference + i * referenceChannels) - lab(pixels + i * channels))
        ringCount += 1
      }
      if ringCount > 50 {
        correction = SIMD3<Float>(delta / Double(ringCount))
      }
    }
    for i in 0..<count {
      let edit = pixels + i * channels
      let ref = reference + i * referenceChannels
      if squared[i] > 0 && squared[i] >= radiusSquared {
        edit.update(from: ref, count: 3)
        continue
      }
      let t = squared[i] == 0 ? 1 : 1 - squared[i].squareRoot() / radius
      let weight = t * t * (3 - 2 * t)
      let rgb: SIMD3<Float>
      if correction != .zero {
        let adjusted = lab(edit) + correction
        let (r, g, b) = ColorCalibrator.labToRGB(l: adjusted.x, a: adjusted.y, b: adjusted.z)
        rgb = SIMD3(r, g, b)
      } else {
        rgb = SIMD3(Float(edit[0]), Float(edit[1]), Float(edit[2]))
      }
      for c in 0..<3 {
        edit[c] = FloatType(Float(ref[c]) * (1 - weight) + rgb[c] * weight)
      }
    }
  }
}
