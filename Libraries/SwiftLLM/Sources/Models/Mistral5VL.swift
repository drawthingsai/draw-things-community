import Foundation
import NNC

public struct Mistral5VisionConfiguration: Sendable {
  public let hiddenSize = 2_048
  public let heads = 16
  public let layers = 30
  public let intermediateSize = 6_144
  public let patchSize = 14
  public let spatialMergeSize = 2
  public let maxImageSize = 1_540
  public let normEpsilon: Float = 1e-5
  public let ropeTheta: Double = 10_000
  public let imageMean: [Float] = [0.48145466, 0.4578275, 0.40821073]
  public let imageStd: [Float] = [0.26862954, 0.26130258, 0.27577711]
  public let imageTokenID: Int32 = 10
  public let imageBreakTokenID: Int32 = 12
  public let imageEndTokenID: Int32 = 13

  public static let mistral5 = Mistral5VisionConfiguration()
  public var headDim: Int { hiddenSize / heads }
  public var patchVectorSize: Int { 3 * patchSize * patchSize }
  public var mergedHiddenSize: Int { hiddenSize * spatialMergeSize * spatialMergeSize }
}

/// First cap the longest edge, then round each dimension up to a whole merged patch.
public func Mistral5VisionGrid(width: Int, height: Int) -> (height: Int, width: Int) {
  let config = Mistral5VisionConfiguration.mistral5
  let ratio = max(1, Double(max(width, height)) / Double(config.maxImageSize))
  let factor = config.patchSize * config.spatialMergeSize
  let w = max(1, Int((Double(width) / ratio).rounded(.toNearestOrEven)))
  let h = max(1, Int((Double(height) / ratio).rounded(.toNearestOrEven)))
  return (
    ((h - 1) / factor + 1) * config.spatialMergeSize,
    ((w - 1) / factor + 1) * config.spatialMergeSize
  )
}

/// Each row of merged patches ends in [IMG_BREAK], except the last which ends in [IMG_END].
public func Mistral5VisionTokenCount(grid: (height: Int, width: Int)) -> Int {
  let merge = Mistral5VisionConfiguration.mistral5.spatialMergeSize
  return grid.height / merge * (grid.width / merge + 1)
}

// Area interpolation on the float RGB input, matching the Tekken image processor.
private func Mistral5VisionResample(
  _ input: Tensor<Float>, height: Int, width: Int
) -> Tensor<Float> {
  var pixels = input
  for axis in [2, 1] {
    let size = pixels.shape[axis]
    let target = axis == 2 ? width : height
    if size == target { continue }
    let outer = axis == 2 ? pixels.shape[1] : 1
    let inner = axis == 2 ? 3 : width * 3
    var output = Tensor<Float>(.CPU, .NHWC(1, axis == 2 ? outer : height, width, 3))
    pixels.withUnsafeBytes { src in
      let values = src.bindMemory(to: Float.self)
      output.withUnsafeMutableBytes { dst in
        let result = dst.bindMemory(to: Float.self)
        for row in 0..<outer {
          for i in 0..<target {
            let left = i * size
            let right = left + size
            let base = (row * target + i) * inner
            for j in (left / target)...((right - 1) / target) {
              let overlap = min(right, (j + 1) * target) - max(left, j * target)
              let weight = Float(overlap) / Float(size)
              let start = (row * size + j) * inner
              for k in 0..<inner {
                let value = weight * values[start + k]
                if j == left / target {
                  result[base + k] = value
                } else {
                  result[base + k] += value
                }
              }
            }
          }
        }
      }
    }
    pixels = output
  }
  return pixels
}

/// RGB input in [0, 1]. The four patches in each merge window are consecutive.
public func Mistral5VisionPreprocess(_ input: Tensor<Float>) -> Tensor<Float> {
  precondition(input.shape[1] > 0 && input.shape[2] > 0)
  let config = Mistral5VisionConfiguration.mistral5
  let grid = Mistral5VisionGrid(width: input.shape[2], height: input.shape[1])
  let patch = config.patchSize
  let merge = config.spatialMergeSize
  let width = grid.width * patch
  let image = Mistral5VisionResample(input, height: grid.height * patch, width: width)
  var patches = Tensor<Float>(.CPU, .WC(grid.height * grid.width, config.patchVectorSize))
  patches.withUnsafeMutableBytes { buffer in
    let destination = buffer.bindMemory(to: Float.self)
    image.withUnsafeBytes { bytes in
      let pixels = bytes.bindMemory(to: Float.self)
      var index = 0
      for blockY in 0..<(grid.height / merge) {
        for blockX in 0..<(grid.width / merge) {
          for dy in 0..<merge {
            for dx in 0..<merge {
              let y = (blockY * merge + dy) * patch
              let x = (blockX * merge + dx) * patch
              for c in 0..<3 {
                for py in y..<(y + patch) {
                  for px in x..<(x + patch) {
                    destination[index] =
                      (pixels[(py * width + px) * 3 + c] - config.imageMean[c]) / config.imageStd[c]
                    index += 1
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  return patches
}

/// The native Q/K weights pair adjacent channels. Even frequencies go to rows
/// and odd frequencies to columns, with all row pairs preceding the column pairs.
public func Mistral5VisionRotaryEmbedding<FloatType: TensorNumeric & BinaryFloatingPoint>(
  grid: (height: Int, width: Int), of: FloatType.Type
) -> Tensor<FloatType> {
  let config = Mistral5VisionConfiguration.mistral5
  let merge = config.spatialMergeSize
  let dim = config.headDim
  var rotary = Tensor<FloatType>(.CPU, .NHWC(1, grid.height * grid.width, 1, dim))
  var row = 0
  for blockY in 0..<(grid.height / merge) {
    for blockX in 0..<(grid.width / merge) {
      for dy in 0..<merge {
        for dx in 0..<merge {
          for k in 0..<(dim / 2) {
            let y = k < dim / 4
            let position = y ? blockY * merge + dy : blockX * merge + dx
            let frequency = 2 * (k % (dim / 4)) + (y ? 0 : 1)
            let theta =
              Double(position) / pow(config.ropeTheta, Double(2 * frequency) / Double(dim))
            rotary[0, row, 0, 2 * k] = FloatType(cos(theta))
            rotary[0, row, 0, 2 * k + 1] = FloatType(sin(theta))
          }
          row += 1
        }
      }
    }
  }
  return rotary
}

private func Mistral5VisionBlock(
  _ x: Model.IO, rotary: Model.IO, prefix: String, tokenLength: Int,
  configuration: Mistral5VisionConfiguration
) -> Model.IO {
  let hidden = configuration.hiddenSize
  let shape = TensorShape([1, tokenLength, configuration.heads, configuration.headDim])
  let normalized = RMSNorm(
    epsilon: configuration.normEpsilon, axis: [1], name: "\(prefix).attention_norm")(x).to(
      of: rotary)
  let q = Dense(count: hidden, noBias: true, name: "\(prefix).attention.wq")(normalized).reshaped(
    shape)
  let k = Dense(count: hidden, noBias: true, name: "\(prefix).attention.wk")(normalized).reshaped(
    shape)
  let v = Dense(count: hidden, noBias: true, name: "\(prefix).attention.wv")(normalized).reshaped(
    shape)
  let attention = ScaledDotProductAttention(scale: 1 / Float(configuration.headDim).squareRoot())(
    Functional.cmul(left: q, right: rotary), Functional.cmul(left: k, right: rotary), v
  ).reshaped([tokenLength, hidden])
  let out =
    x + Dense(count: hidden, noBias: true, name: "\(prefix).attention.wo")(attention).to(of: x)
  let ffn = RMSNorm(epsilon: configuration.normEpsilon, axis: [1], name: "\(prefix).ffn_norm")(out)
    .to(of: rotary)
  let gate = Dense(
    count: configuration.intermediateSize, noBias: true, name: "\(prefix).feed_forward.w1")(ffn)
  let up = Dense(
    count: configuration.intermediateSize, noBias: true, name: "\(prefix).feed_forward.w3")(ffn)
  // The last down projection exceeds 65,504 for some images. Restore its
  // scale in the FP32 residual addition, as in Flux3.
  let down = Dense(count: hidden, noBias: true, name: "\(prefix).feed_forward.w2")
  return Add(rightScalar: 8)(
    out, down(Functional.swishMul(value: up, gate: gate, scale: 1.0 / 8)).to(of: out))
}

/// Emits one text-width vector per merged patch, in raster order.
public func Mistral5VisionTransformer(
  grid: (height: Int, width: Int), configuration: Mistral5ModelConfiguration
) -> Model {
  let vision = Mistral5VisionConfiguration.mistral5
  let count = grid.height * grid.width
  let patches = Input()
  let rotary = Input()
  let projection = Dense(count: vision.hiddenSize, noBias: true, name: "vision_encoder.patch_conv")(
    patches)
  var out = RMSNorm(epsilon: vision.normEpsilon, axis: [1], name: "vision_encoder.ln_pre")(
    projection.to(.Float32))
  for i in 0..<vision.layers {
    out = Mistral5VisionBlock(
      out, rotary: rotary, prefix: "vision_encoder.transformer.layers.\(i)", tokenLength: count,
      configuration: vision)
  }
  out = RMSNorm(epsilon: vision.normEpsilon, axis: [1], name: "pre_mm_projector_norm")(out)
  let merge = vision.spatialMergeSize * vision.spatialMergeSize
  let merged = Dense(count: vision.hiddenSize, noBias: true, name: "patch_merger.merging_layer")(
    out.to(of: patches).reshaped([count / merge, vision.mergedHiddenSize]))
  let projected = Dense(
    count: configuration.hiddenSize, noBias: true, name: "vision_language_adapter.w_in")(merged)
  let embeddings = Dense(
    count: configuration.hiddenSize, noBias: true, name: "vision_language_adapter.w_out")(
      projected.GELU(approximate: .tanh))
  return Model([patches, rotary], [embeddings])
}
