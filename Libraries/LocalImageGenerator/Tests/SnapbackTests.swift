import Diffusion
import NNC
import XCTest

@testable import LocalImageGenerator

final class SnapbackTests: XCTestCase {
  private func applyWithDefaults(to image: Tensor<FloatType>, reference: Tensor<FloatType>)
    -> Tensor<FloatType>
  {
    Snapback.apply(
      to: image, reference: reference, pixelDifference: 15, blur: 8, feather: 60, shadeMatch: true)
  }

  private func image(
    width: Int = 256, height: Int = 192, batch: Int = 1, channels: Int = 3,
    pixel: (Int, Int, Int, Int) -> Float
  ) -> Tensor<FloatType> {
    var image = Tensor<FloatType>(.CPU, .NHWC(batch, height, width, channels))
    image.withUnsafeMutableBytes { bytes in
      let values = bytes.bindMemory(to: FloatType.self)
      for n in 0..<batch {
        for y in 0..<height {
          for x in 0..<width {
            for c in 0..<channels {
              values[((n * height + y) * width + x) * channels + c] = FloatType(pixel(n, x, y, c))
            }
          }
        }
      }
    }
    return image
  }

  private func assertExact(
    _ result: Tensor<FloatType>, _ expected: Tensor<FloatType>, file: StaticString = #filePath,
    line: UInt = #line
  ) {
    XCTAssertEqual(result.shape, expected.shape, file: file, line: line)
    result.withUnsafeBytes { lhs in
      expected.withUnsafeBytes { rhs in
        XCTAssertTrue(lhs.elementsEqual(rhs), file: file, line: line)
      }
    }
  }

  func testIdenticalAndSubthresholdEditsRestoreReferenceExactly() {
    let original = image(width: 63, height: 31) { _, x, y, c in Float(x + y - c) / 128 }
    let drift = image(width: 63, height: 31) { _, x, y, c in Float(x + y - c) / 128 + 6 / 255 }
    assertExact(
      applyWithDefaults(to: original, reference: original), original)
    assertExact(applyWithDefaults(to: drift, reference: original), original)
  }

  func testBlurReflectsInsteadOfExtendingAnIsolatedEdge() {
    let original = image(width: 64, height: 64) { _, _, _, _ in 0 }
    let edit = image(width: 64, height: 64) { _, x, _, _ in x == 0 ? 1 : 0 }
    // A single bright column is below threshold unless the border repeats it.
    assertExact(applyWithDefaults(to: edit, reference: original), original)
  }

  func testLocalEditRemovesDriftAndMatchesShadeWithoutMutatingInputs() {
    let original = image { _, _, _, _ in -0.25 }
    let edit = image { _, x, y, _ in
      (104..<152).contains(x) && (72..<120).contains(y) ? 0.75 : -0.25 + 6 / 255
    }
    let result = applyWithDefaults(to: edit, reference: original)
    for c in 0..<3 {
      XCTAssertEqual(result[0, 96, 0, c], original[0, 96, 0, c])
      XCTAssertEqual(result[0, 191, 255, c], original[0, 191, 255, c])
      XCTAssertEqual(Float(result[0, 96, 175, c]), -0.25, accuracy: 0.001)
      XCTAssertEqual(Float(result[0, 96, 128, c]), 0.723, accuracy: 0.005)
      XCTAssertEqual(edit[0, 96, 128, c], 0.75)
      XCTAssertEqual(original[0, 96, 128, c], -0.25)
    }
  }

  func testFeatherIsSmoothAndEndsAtSixtyPixels() {
    // A step from +30 to 0 levels places the blurred 15-level boundary between x=63 and 64.
    // Opposite deviations on adjacent rows keep the ring's mean color nearly unchanged.
    let original = image(width: 144, height: 64) { _, _, _, _ in 0 }
    let edit = image(width: 144, height: 64) { _, x, y, _ in
      if x < 64 { return 60 / 255 }
      if x == 93 || x == 123 { return y.isMultiple(of: 2) ? 0.05 : -0.05 }
      return 0
    }
    let result = applyWithDefaults(to: edit, reference: original)
    XCTAssertEqual(Float(result[0, 32, 63, 0]), 60 / 255, accuracy: 0.001)
    XCTAssertEqual(Float(result[0, 32, 93, 0]), 0.025, accuracy: 0.001)
    XCTAssertEqual(result[0, 32, 123, 0], 0)
  }

  func testPixelDifferenceUsesMeanRGBLevelsAndSupportsHalfSteps() {
    let original = image(width: 16, height: 16) { _, _, _, _ in 0 }
    // A 30-level change in one channel is a mean difference of 10.
    let edit = image(width: 16, height: 16) { _, _, _, c in c == 0 ? 60 / 255 : 0 }
    for threshold: Float in [0, 9.5, 10.5, 255] {
      let result = Snapback.apply(
        to: edit, reference: original, pixelDifference: threshold, blur: 0, feather: 60,
        shadeMatch: true)
      assertExact(result, threshold < 10 ? edit : original)
    }
  }

  func testPixelDifferenceRetainsSubBytePrecision() {
    let original = image(width: 16, height: 16) { _, _, _, _ in 0.25 }
    // Both edits quantize to byte 174, but their tensor values straddle the default threshold.
    for difference: Float in [14.9375, 15.0625] {
      let edit = image(width: 16, height: 16) { _, _, _, _ in 0.25 + difference * 2 / 255 }
      let result = applyWithDefaults(to: edit, reference: original)
      assertExact(result, difference < 15 ? original : edit)
    }
  }

  func testBlurControlsWhetherAnIsolatedPixelSurvives() {
    let original = image(width: 16, height: 16) { _, _, _, _ in 0 }
    let edit = image(width: 16, height: 16) { _, x, y, _ in x == 8 && y == 8 ? 1 : 0 }
    for sigma: Float in [0, 0.5, 8, 64] {
      let result = Snapback.apply(
        to: edit, reference: original, pixelDifference: 15, blur: sigma, feather: 0,
        shadeMatch: false)
      assertExact(result, sigma < 1 ? edit : original)
    }
  }

  func testFeatherAndShadeMatchAreIndependentAtAHardEdge() {
    let original = image(width: 32, height: 64) { _, _, _, _ in 0 }
    let edit = image(width: 32, height: 64) { _, x, _, _ in x < 8 ? 0.5 : 0.05 }
    let hard = Snapback.apply(
      to: edit, reference: original, pixelDifference: 15, blur: 0, feather: 0, shadeMatch: false)
    XCTAssertEqual(hard[0, 32, 7, 0], 0.5)
    XCTAssertEqual(hard[0, 32, 8, 0], 0)
    let shaded = Snapback.apply(
      to: edit, reference: original, pixelDifference: 15, blur: 0, feather: 0, shadeMatch: true)
    XCTAssertLessThan(shaded[0, 32, 7, 0], 0.49)
    XCTAssertGreaterThan(shaded[0, 32, 7, 0], 0.4)
    XCTAssertEqual(shaded[0, 32, 8, 0], 0)
    let soft = Snapback.apply(
      to: edit, reference: original, pixelDifference: 15, blur: 0, feather: 8, shadeMatch: false)
    XCTAssertEqual(soft[0, 32, 7, 0], 0.5)
    XCTAssertEqual(Float(soft[0, 32, 11, 0]), 0.025, accuracy: 0.001)
    XCTAssertEqual(soft[0, 32, 15, 0], 0)
  }

  func testEachBatchUsesFirstReferenceAndKeepsLeadingAlpha() {
    let original = image(width: 64, height: 64, batch: 2, channels: 4) { n, _, _, c in
      if c == 0 { return 1 }
      return n == 0 ? -0.5 : 0.5
    }
    let edit = image(width: 64, height: 64, batch: 2, channels: 4) { n, _, _, c in
      if c == 0 { return n == 0 ? 0.25 : 0.75 }
      return n == 0 ? -0.49 : 0.49
    }
    let result = applyWithDefaults(to: edit, reference: original)
    XCTAssertEqual(result.shape, edit.shape)
    XCTAssertEqual(result[0, 0, 0, 0], 0.25)
    XCTAssertEqual(result[1, 0, 0, 0], 0.75)
    XCTAssertEqual(result[0, 0, 0, 1], -0.5)
    XCTAssertEqual(result[1, 0, 0, 1], edit[1, 0, 0, 1])
  }

  func testDifferentSizesAndGlobalChangesKeepTheEdit() {
    let original = image(width: 64, height: 64) { _, _, _, _ in 0 }
    let resized = image(width: 128, height: 64) { _, _, _, _ in 0.01 }
    let global = image(width: 64, height: 64) { _, _, _, _ in 0.5 }
    assertExact(applyWithDefaults(to: resized, reference: original), resized)
    assertExact(applyWithDefaults(to: global, reference: original), global)
  }
}
