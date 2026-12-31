import Foundation
import LLM
import NNC
import XCTest

final class Mistral5VisionTests: XCTestCase {
  func testVisionGridAndRowMarkers() {
    // The token count includes one row marker per merged row, including the final [IMG_END].
    let cases: [(width: Int, height: Int, rows: Int, columns: Int, tokens: Int)] = [
      (1, 1, 2, 2, 2), (28, 28, 2, 2, 2), (29, 28, 2, 4, 3),
      (168, 112, 8, 12, 28), (112, 168, 12, 8, 30),
      (1_540, 1_540, 110, 110, 3_080), (3_000, 1_500, 56, 110, 1_568),
      (1_500, 3_000, 110, 56, 1_595),
    ]
    for item in cases {
      let grid = Mistral5VisionGrid(width: item.width, height: item.height)
      XCTAssertEqual(grid.height, item.rows)
      XCTAssertEqual(grid.width, item.columns)
      XCTAssertEqual(Mistral5VisionTokenCount(grid: grid), item.tokens)
    }
  }

  func testMergedPatchOrderAndNormalization() {
    let rgb = (0..<(28 * 56 * 3)).map { Float($0 % 251) / 250 }
    let patches = Mistral5VisionPreprocess(Tensor<Float>(rgb, .CPU, .NHWC(1, 28, 56, 3)))
    XCTAssertEqual(patches.shape, [8, 588])
    let origins = [(0, 0), (0, 14), (14, 0), (14, 14), (0, 28), (0, 42), (14, 28), (14, 42)]
    let mean: [Float] = [0.48145466, 0.4578275, 0.40821073]
    let std: [Float] = [0.26862954, 0.26130258, 0.27577711]
    for (i, (y, x)) in origins.enumerated() {
      for c in 0..<3 {
        for p in [0, 13, 14, 195] {
          let pixel = rgb[((y + p / 14) * 56 + x + p % 14) * 3 + c]
          XCTAssertEqual(patches[i, c * 196 + p], (pixel - mean[c]) / std[c], accuracy: 1e-6)
        }
      }
    }
  }

  func testAreaResize() {
    let rgb: [Float] = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    let patches = Mistral5VisionPreprocess(Tensor<Float>(rgb, .CPU, .NHWC(1, 1, 3, 3)))
    let config = Mistral5VisionConfiguration.mistral5
    // Source pixel boundaries fall one third of the way through column 9 and two thirds
    // through column 18 of the 28-pixel output.
    for (col, red, green, blue) in [(9, 1, 2, 0), (18, 0, 2, 1)] {
      for (c, value) in [red, green, blue].enumerated() {
        let normalized = patches[2 + col / 14, c * 196 + col % 14]
        let pixel = normalized * config.imageStd[c] + config.imageMean[c]
        XCTAssertEqual(pixel, Float(value) / 3, accuracy: 1e-6)
      }
    }
  }

  func testVisionRotaryFollowsMergedPatchOrder() {
    let rotary = Mistral5VisionRotaryEmbedding(grid: (4, 4), of: Float.self)
    XCTAssertEqual(rotary.shape, [1, 16, 1, 128])
    let positions = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 0)]
    for (i, (row, column)) in positions.enumerated() {
      for k in [0, 1, 31] {
        let y = Float(row) * pow(10_000, -Float(4 * k) / 128)
        let x = Float(column) * pow(10_000, -Float(4 * k + 2) / 128)
        XCTAssertEqual(rotary[0, i, 0, k * 2], cos(y), accuracy: 1e-6)
        XCTAssertEqual(rotary[0, i, 0, k * 2 + 1], sin(y), accuracy: 1e-6)
        XCTAssertEqual(rotary[0, i, 0, k * 2 + 64], cos(x), accuracy: 1e-6)
        XCTAssertEqual(rotary[0, i, 0, k * 2 + 65], sin(x), accuracy: 1e-6)
      }
    }
  }
}
