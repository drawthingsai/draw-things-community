import ModelZoo
import XCTest

final class ModelZooTests: XCTestCase {
  func testLLMDeepSeek41FlashCatalog() throws {
    let engram = "deepseek_4.1_flash_1214_i2x.engram"
    for bits in [2, 3, 4] {
      let file = "deepseek_4.1_flash_1214_i\(bits)x.ckpt"
      let specification = try XCTUnwrap(LLMZoo.specificationForModel(file))
      XCTAssertEqual(specification.name, "DeepSeek 4.1 Flash 1214 (\(bits)-bit S)")
      XCTAssertEqual(specification.version, .deepseek_4_1_flash)
      XCTAssertEqual(specification.minor, ._1214)
      XCTAssertEqual(specification.huggingFaceLink, "deepseek-ai/DeepSeek-V4.1-Flash-1214")
      XCTAssertEqual(
        try JSONDecoder().decode(
          LLMZoo.Specification.self, from: JSONEncoder().encode(specification)),
        specification)
      XCTAssertEqual(specification.requiredFiles, [file, engram])
      XCTAssertEqual(
        specification.files, [file, engram, "deepseek_4.1_flash_1214_dspark_i4x.ckpt"])
      XCTAssertEqual(LLMZoo.isModelDeprecated(file), bits == 3, file)
    }
    for suffix in ["i2x", "i3x"] {
      let previous = try XCTUnwrap(
        LLMZoo.specificationForModel("deepseek_4.1_flash_1017_\(suffix).ckpt"))
      XCTAssertEqual(previous.minor, ._1017)
      XCTAssertTrue(LLMZoo.isModelDeprecated(previous.file))
    }
  }

  func testLLMSpecificationMinorPreservesLeadingZeros() throws {
    for (file, tag) in [
      ("deepseek_4_flash_0731_i2x.ckpt", "0731"), ("deepseek_4.1_flash_0910_i2x.ckpt", "0910"),
    ] {
      let specification = try XCTUnwrap(LLMZoo.specificationForModel(file))
      let data = try JSONEncoder().encode(specification)
      let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
      XCTAssertEqual(json["minor"] as? String, tag)
      XCTAssertEqual(try JSONDecoder().decode(LLMZoo.Specification.self, from: data), specification)
    }
  }

  func testLLMSpecificationIgnoresUnknownMinor() throws {
    let json = """
      {"name":"Future release","file":"future.ckpt","version":"deepseek_4.1_flash","minor":"0115a"}
      """
    let specification = try JSONDecoder().decode(LLMZoo.Specification.self, from: Data(json.utf8))
    XCTAssertNil(specification.minor)
    XCTAssertEqual(specification.version, .deepseek_4_1_flash)
  }

  func testLLMInkling2SmallCatalogAndEncoding() throws {
    let specification = try XCTUnwrap(LLMZoo.specificationForModel("inkling_2_small_i2x.ckpt"))
    XCTAssertEqual(specification.version.rawValue, "inkling_2_small")
    XCTAssertEqual(specification.requiredFiles, [specification.file])
    XCTAssertEqual(specification.files, [specification.file])
    XCTAssertEqual(LLMZoo.subtitleForModel(specification.file), "Thinking Machines Lab")
    XCTAssertFalse(LLMZoo.isModelDeprecated(specification.file))
    XCTAssertEqual(
      try JSONDecoder().decode(
        LLMZoo.Specification.self,
        from: JSONEncoder().encode(specification)), specification)
  }

  func testLLMInkling2MiniCatalogAndEncoding() throws {
    for file in ["inkling_2_mini_i2x.ckpt", "inkling_2_mini_i4x.ckpt"] {
      let specification = try XCTUnwrap(LLMZoo.specificationForModel(file))
      XCTAssertEqual(specification.version.rawValue, "inkling_2_mini")
      XCTAssertEqual(specification.requiredFiles, [specification.file])
      XCTAssertEqual(specification.files, [specification.file, "inkling_2_mini_dspark_i5x.ckpt"])
      XCTAssertEqual(LLMZoo.subtitleForModel(specification.file), "Thinking Machines Lab")
      XCTAssertFalse(LLMZoo.isModelDeprecated(specification.file))
      XCTAssertEqual(
        try JSONDecoder().decode(
          LLMZoo.Specification.self,
          from: JSONEncoder().encode(specification)), specification)
    }
  }

  func testLLMQwen38CheckpointsAreDeprecated() {
    for file in ["qwen_3.8_27b_i2x.ckpt", "qwen_3.8_27b_i4x.ckpt", "qwen_3.8_27b_i8x.ckpt"] {
      XCTAssertTrue(LLMZoo.isModelDeprecated(file), file)
    }
  }

  func testLLMQwen4CatalogAndEncoding() throws {
    for file in ["qwen_4_35b_a3b_i2x.ckpt", "qwen_4_35b_a3b_i4x.ckpt"] {
      let specification = try XCTUnwrap(LLMZoo.specificationForModel(file))
      XCTAssertEqual(specification.version.rawValue, "qwen_4_35b_a3b")
      // Both checkpoints require the same n-gram table.
      XCTAssertEqual(specification.engram, "qwen_4_35b_a3b_i4x.ngram")
      XCTAssertEqual(specification.requiredFiles, [file, "qwen_4_35b_a3b_i4x.ngram"])
      XCTAssertEqual(specification.files, specification.requiredFiles)
      XCTAssertEqual(LLMZoo.subtitleForModel(file), "Qwen, from Alibaba Group")
      XCTAssertFalse(LLMZoo.isModelDeprecated(file))
      XCTAssertEqual(
        try JSONDecoder().decode(
          LLMZoo.Specification.self,
          from: JSONEncoder().encode(specification)), specification)
    }
  }

  func testLLMMistral5NanoCatalogAndEncoding() throws {
    let file = "mistral_5_nano_i4x.ckpt"
    let specification = try XCTUnwrap(LLMZoo.specificationForModel(file))
    XCTAssertEqual(specification.version.rawValue, "mistral_5_nano")
    XCTAssertEqual(specification.name, "Mistral 5 Nano (4-bit S)")
    XCTAssertEqual(specification.huggingFaceLink, "mistralai/NemoChonk-Nano-95B-A7B-Preview")
    XCTAssertEqual(specification.requiredFiles, [file])
    XCTAssertEqual(specification.files, [file])
    XCTAssertEqual(LLMZoo.subtitleForModel(file), "Mistral AI")
    XCTAssertFalse(LLMZoo.isModelDeprecated(file))
    XCTAssertNil(LLMZoo.specificationForModel("mistral_5_nano_q8.ckpt"))
    XCTAssertEqual(
      try JSONDecoder().decode(
        LLMZoo.Specification.self, from: JSONEncoder().encode(specification)), specification)
  }

  func testLLMGLM53FlashCatalogAndEncoding() throws {
    let specification = try XCTUnwrap(LLMZoo.specificationForModel("glm_5.3_flash_i4x.ckpt"))
    XCTAssertEqual(specification.version.rawValue, "glm_5.3_flash")
    XCTAssertEqual(specification.requiredFiles, [specification.file])
    XCTAssertEqual(specification.draftFile, "glm_5.3_flash_dflash2_i5x.ckpt")
    XCTAssertEqual(
      specification.files, [specification.file, "glm_5.3_flash_dflash2_i5x.ckpt"])
    XCTAssertEqual(LLMZoo.subtitleForModel(specification.file), "Z.ai")
    XCTAssertEqual(
      try JSONDecoder().decode(
        LLMZoo.Specification.self,
        from: JSONEncoder().encode(specification)), specification)
  }

  func testLLMDownloadRequiresEngramWithoutChangingPerFileChecks() {
    let file = "\(UUID().uuidString).ckpt"
    let engram = "\(UUID().uuidString).engram"
    let specification = LLMZoo.Specification(
      name: "Engram model", file: file, engram: engram, version: .deepseek_4_1_flash)

    XCTAssertFalse(LLMZoo.isModelDownloaded(specification))
    XCTAssertFalse(LLMZoo.isModelDownloaded(specification, memorizedBy: [file]))
    XCTAssertFalse(LLMZoo.isModelDownloaded(specification, memorizedBy: [engram]))
    XCTAssertTrue(LLMZoo.isModelDownloaded(specification, memorizedBy: [file, engram]))
    XCTAssertTrue(LLMZoo.isModelDownloaded(file, memorizedBy: [file]))
  }

  func testLLMSpecificationDecodesWithoutEngram() throws {
    let json = """
      {"name":"Existing model","file":"existing.ckpt","version":"deepseek_4_flash"}
      """
    let specification = try JSONDecoder().decode(
      LLMZoo.Specification.self, from: Data(json.utf8))

    XCTAssertNil(specification.minor)
    XCTAssertNil(specification.engram)
    XCTAssertNil(specification.draftFile)
    XCTAssertTrue(LLMZoo.isModelDownloaded(specification, memorizedBy: [specification.file]))
  }

  func testLLMCanRunWithoutDownloadingOptionalDrafter() {
    let file = "\(UUID().uuidString).ckpt"
    let engram = "\(UUID().uuidString).engram"
    let drafter = "\(UUID().uuidString).ckpt"
    let specification = LLMZoo.Specification(
      name: "Drafting model", file: file, engram: engram, draftFile: drafter,
      version: .deepseek_4_1_flash)

    XCTAssertTrue(
      LLMZoo.isModelDownloaded(specification, required: true, memorizedBy: [file, engram]))
    XCTAssertFalse(LLMZoo.isModelDownloaded(specification, memorizedBy: [file, engram]))
    XCTAssertTrue(LLMZoo.isModelDownloaded(specification, memorizedBy: [file, engram, drafter]))

    XCTAssertFalse(
      LLMZoo.isModelDownloaded(specification, required: true, memorizedBy: [file, drafter]))
    XCTAssertFalse(
      LLMZoo.isModelDownloaded(specification, required: true, memorizedBy: [engram, drafter]))
  }

  func testMiniMaxH3FirstBlockCacheUsesIdentityCoefficients() {
    let name = "test-minimax-h3-community-cache.ckpt"
    let previous = ModelZoo.overrideMapping[name]
    defer { ModelZoo.overrideMapping[name] = previous }
    ModelZoo.overrideMapping[name] = ModelZoo.Specification(
      name: name, file: name, prefix: "", version: .minimaxH3)
    let coefficients = ModelZoo.teaCacheCoefficientsForModel(name)
    XCTAssertNotNil(coefficients)
    XCTAssertEqual(coefficients?.0, 0)
    XCTAssertEqual(coefficients?.1, 0)
    XCTAssertEqual(coefficients?.2, 0)
    XCTAssertEqual(coefficients?.3, 1)
    XCTAssertEqual(coefficients?.4, 0)
  }

  func testMiniMaxH3CheckpointSupportsFirstFrameConditioning() {
    XCTAssertEqual(ModelZoo.modifierForModel("minimax_h3_i8x.ckpt"), .fl2va)
  }

  func testMiniMaxH3DefaultLatentsScaling() {
    let name = "test-minimax-h3-default-latents.ckpt"
    let previous = ModelZoo.overrideMapping[name]
    defer { ModelZoo.overrideMapping[name] = previous }
    ModelZoo.overrideMapping[name] = ModelZoo.Specification(
      name: name, file: name, prefix: "", version: .minimaxH3)

    let scaling = ModelZoo.latentsScalingForModel(name)
    XCTAssertEqual(scaling.mean?.count, 24)
    XCTAssertEqual(scaling.std?.count, 24)
    XCTAssertEqual(scaling.audioMean?.count, 32)
    XCTAssertEqual(scaling.audioStd?.count, 32)
    XCTAssertEqual(scaling.mean?.first, 0.85809034)
    XCTAssertEqual(scaling.mean?.last, 0.7056032)
    XCTAssertEqual(scaling.std?.first, 1.2223774)
    XCTAssertEqual(scaling.std?.last, 2.6127844)
    XCTAssertEqual(scaling.audioMean?.first, -0.020211687)
    XCTAssertEqual(scaling.audioMean?.last, 0.39792585)
    XCTAssertEqual(scaling.audioStd?.first, 1.6895524)
    XCTAssertEqual(scaling.audioStd?.last, 1.5613768)
    XCTAssertEqual(scaling.scalingFactor, 1)
    XCTAssertNil(scaling.shiftFactor)

    let builtin = ModelZoo.latentsScalingForModel("minimax_h3_i8x.ckpt")
    XCTAssertEqual(scaling.mean, builtin.mean)
    XCTAssertEqual(scaling.std, builtin.std)
    XCTAssertEqual(scaling.audioMean, builtin.audioMean)
    XCTAssertEqual(scaling.audioStd, builtin.audioStd)
    XCTAssertEqual(scaling.scalingFactor, builtin.scalingFactor)
    XCTAssertEqual(scaling.shiftFactor, builtin.shiftFactor)
  }

  func testMiniMaxH3ExplicitLatentsScalingTakesPrecedence() {
    let name = "test-minimax-h3-explicit-latents.ckpt"
    let previous = ModelZoo.overrideMapping[name]
    defer { ModelZoo.overrideMapping[name] = previous }
    var specification = ModelZoo.Specification(
      name: name, file: name, prefix: "", version: .minimaxH3,
      latentsMean: Array(repeating: 0.5, count: 24),
      latentsStd: Array(repeating: 2, count: 24),
      audioLatentsMean: Array(repeating: -0.5, count: 32),
      audioLatentsStd: Array(repeating: 3, count: 32), latentsScalingFactor: 0.75)
    ModelZoo.overrideMapping[name] = specification

    let scaling = ModelZoo.latentsScalingForModel(name)
    XCTAssertEqual(scaling.mean, specification.latentsMean)
    XCTAssertEqual(scaling.std, specification.latentsStd)
    XCTAssertEqual(scaling.audioMean, specification.audioLatentsMean)
    XCTAssertEqual(scaling.audioStd, specification.audioLatentsStd)
    XCTAssertEqual(scaling.scalingFactor, 0.75)
    XCTAssertNil(scaling.shiftFactor)

    // Preserve the shared contract for specifications that override only scaling.
    specification.latentsMean = nil
    specification.latentsStd = nil
    ModelZoo.overrideMapping[name] = specification
    let scalingOnly = ModelZoo.latentsScalingForModel(name)
    XCTAssertNil(scalingOnly.mean)
    XCTAssertNil(scalingOnly.std)
    XCTAssertEqual(scalingOnly.scalingFactor, 0.75)
    XCTAssertEqual(scalingOnly.audioMean, specification.audioLatentsMean)
    XCTAssertEqual(scalingOnly.audioStd, specification.audioLatentsStd)
  }
}
