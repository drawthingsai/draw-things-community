import ArgumentParser
import CLICloudAuth
import CoreGraphics
import DataModels
import Diffusion
import Downloader
import Foundation
import ImageGenerator
import ImageIO
import ModelZoo
import NNC
import XCTest

@testable import DrawThingsCLILib

private final class TestToolAccountProvider: ToolAccountProvider {
  let resolve: (Bool, @escaping (Result<String?, Error>) -> Void) -> Void

  init(
    resolve: @escaping (Bool, @escaping (Result<String?, Error>) -> Void) -> Void = {
      _, completion in completion(.success(nil))
    }
  ) {
    self.resolve = resolve
  }

  func resolveDrawThingsCredential(
    prepareIfNeeded: Bool, completion: @escaping (Result<String?, Error>) -> Void
  ) {
    resolve(prepareIfNeeded, completion)
  }
}

final class DrawThingsCLIInvocationTests: XCTestCase {

  private func withContext(
    accountProvider: ToolAccountProvider? = nil,
    resolveModelsDirectory: ((URL?, @escaping (Result<URL, Error>) -> Void) -> Void)? = nil,
    unloadTextGenerator: (() -> Void)? = nil,
    modelDownloadEvent: ((ModelDownloadEvent) -> Void)? = nil,
    imageGenerationEvent: ((ImageGenerationEvent) -> Void)? = nil,
    _ body: (DrawThingsCLIContext, URL, () -> (String, String)) throws -> Void
  ) throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
      UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let input = try XCTUnwrap(tmpfile())
    let output = try XCTUnwrap(tmpfile())
    let error = try XCTUnwrap(tmpfile())
    defer {
      fclose(input)
      fclose(output)
      fclose(error)
      try? FileManager.default.removeItem(at: directory)
    }
    let context = DrawThingsCLIContext(
      input: input, output: output, error: error,
      environment: ["DRAWTHINGS_MODELS_DIR": "Models"], isStandardOutputTTY: false,
      resolvePath: { URL(fileURLWithPath: $0, relativeTo: directory).standardizedFileURL.path },
      accountProvider: accountProvider,
      resolveModelsDirectory: resolveModelsDirectory, unloadTextGenerator: unloadTextGenerator,
      modelDownloadEvent: modelDownloadEvent, imageGenerationEvent: imageGenerationEvent)
    func contents(_ stream: UnsafeMutablePointer<FILE>) -> String {
      fflush(stream)
      rewind(stream)
      var bytes = [UInt8](repeating: 0, count: 4096)
      var data = Data()
      while true {
        let count = fread(&bytes, 1, bytes.count, stream)
        if count == 0 { break }
        data.append(contentsOf: bytes.prefix(count))
      }
      return String(decoding: data, as: UTF8.self)
    }
    try body(context, directory, { (contents(output), contents(error)) })
  }

  func testHelpAndErrorsReturnWithoutExiting() throws {
    try withContext { context, _, contents in
      XCTAssertEqual(DrawThingsCLI.run(arguments: ["generate", "--help"], context: context), 0)
      XCTAssertTrue(contents().0.contains("--model"))
      XCTAssertTrue(contents().1.isEmpty)
      XCTAssertNotEqual(DrawThingsCLI.run(arguments: ["--not-a-flag"], context: context), 0)
      XCTAssertTrue(contents().1.contains("--not-a-flag"))
      XCTAssertEqual(DrawThingsCLI.run(arguments: ["models", "--help"], context: context), 0)
    }
  }

  func testHostStatusReportsDefaultWithoutProvisioningOrRevealingKey() throws {
    for key: String? in [nil, "dk_managed_test"] {
      try withContext(
        accountProvider: TestToolAccountProvider(resolve: { prepare, completion in
          XCTAssertFalse(prepare)
          completion(.success(key))
        })
      ) { context, _, contents in
        XCTAssertEqual(DrawThingsCLI.run(arguments: ["auth", "status"], context: context), 0)
        let value = try XCTUnwrap(
          JSONSerialization.jsonObject(with: Data(contents().0.utf8)) as? [String: Any])
        XCTAssertEqual(value["defaultBackend"] as? String, key == nil ? "local" : "cloud")
        XCTAssertEqual(value["cloudCredentialAvailable"] as? Bool, key != nil)
        XCTAssertFalse(contents().0.contains("dk_"))
      }
    }
    try withContext { context, _, contents in
      XCTAssertEqual(DrawThingsCLI.run(arguments: ["auth", "status"], context: context), 0)
      XCTAssertTrue(contents().0.contains("\"local\""))
    }
  }

  func testHostKeyUsesDrawThingsEndpointAndExplicitOverridesStayIndependent() throws {
    var preparationCount = 0
    try withContext(
      accountProvider: TestToolAccountProvider(resolve: { prepare, completion in
        XCTAssertTrue(prepare)
        preparationCount += 1
        completion(.success("dk_host"))
      })
    ) { context, _, _ in
      let stored = CLICloudCredentials(
        provider: "google", apiKey: "dk_standalone", apiBaseURL: "https://other.test",
        savedAt: Date())
      let hosted = try context.cloudAuthentication(
        explicitAPIKey: nil, explicitBaseURL: nil, storedCredentials: stored)
      XCTAssertEqual(hosted.apiKey, "dk_host")
      XCTAssertEqual(hosted.baseURL, CLICloudDefaultAPIBaseURL)
      XCTAssertEqual(hosted.hostAPIKey, "dk_host")
      let overridden = try context.cloudAuthentication(
        explicitAPIKey: "dk_explicit", explicitBaseURL: "https://custom.test",
        storedCredentials: nil)
      XCTAssertEqual(overridden.apiKey, "dk_explicit")
      XCTAssertEqual(overridden.baseURL.absoluteString, "https://custom.test")
      XCTAssertNil(overridden.hostAPIKey)
      XCTAssertThrowsError(
        try context.cloudAuthentication(
          explicitAPIKey: nil, explicitBaseURL: "https://custom.test", storedCredentials: nil))
      XCTAssertEqual(preparationCount, 1)
    }
  }

  func testSignedOutHostDoesNotFallBackToAnotherSavedCLIAccount() throws {
    for prepareIfNeeded in [false, true] {
      try withContext(
        accountProvider: TestToolAccountProvider(resolve: { prepare, completion in
          XCTAssertEqual(prepare, prepareIfNeeded)
          completion(.success(nil))
        })
      ) { context, _, _ in
        let stored = CLICloudCredentials(
          provider: "google", apiKey: "dk_other_user", apiBaseURL: nil, savedAt: Date())
        XCTAssertThrowsError(
          try context.cloudAuthentication(
            explicitAPIKey: nil, explicitBaseURL: nil, storedCredentials: stored,
            prepareIfNeeded: prepareIfNeeded))
      }
    }
  }

  func testGenerationDefaultRechecksHostCredentialBeforeDownloadingWeights() throws {
    var savedKey: String?
    var lookups = 0
    let provider = TestToolAccountProvider(resolve: { prepare, completion in
      XCTAssertFalse(prepare)
      lookups += 1
      completion(.success(savedKey))
    })
    for key: String? in [nil, "dk_managed_test", nil] {
      savedKey = key
      let previousLookups = lookups
      var started = false
      try withContext(
        accountProvider: provider,
        unloadTextGenerator: { XCTFail("This test must not load local weights") },
        modelDownloadEvent: { _ in XCTFail("This test must not download weights") },
        imageGenerationEvent: { event in
          if case .started(_, _, _, _, _, let cancel) = event {
            started = true
            cancel()  // Verify cloud routing without connecting or spending credits.
          }
        }
      ) { context, _, contents in
        XCTAssertEqual(
          DrawThingsCLI.run(
            arguments: [
              "generate", "--no-download-missing", "--model", "flux_2_klein_4b_q6p.ckpt",
              "--prompt", "a cube", "--output", "cube.png",
            ], context: context), key == nil ? 1 : 130)
        XCTAssertEqual(lookups, previousLookups + 1)
        XCTAssertEqual(started, key != nil)
        let (output, error) = contents()
        XCTAssertTrue(output.contains(key == nil ? "Backend: local" : "Backend: cloud-compute"))
        XCTAssertEqual(error.contains("Missing model files:"), key == nil)
        XCTAssertFalse(output.contains("dk_managed_test"))
      }
    }
  }

  func testLocalOnlyRequestsDoNotConsultHostCredential() throws {
    let customModel = "test-local-model-\(UUID().uuidString).ckpt"
    let originalOverrides = ModelZoo.overrideMapping
    defer { ModelZoo.overrideMapping = originalOverrides }
    ModelZoo.overrideMapping[customModel] = ModelZoo.Specification(
      name: "Local custom model", file: customModel, prefix: "", version: .v1)
    let cases: [(String, [String])] = [
      ("flux_2_klein_4b_q6p.ckpt", ["--local"]),
      ("flux_2_klein_4b_q6p.ckpt", ["--offline"]),
      ("flux_2_klein_4b_q6p.ckpt", ["--output", "cube.mp4"]),
      ("flux_2_klein_4b_q6p.ckpt", ["--audio", "voice.wav"]),
      (
        "flux_2_klein_4b_q6p.ckpt",
        ["--config-json", #"{"loras":[{"file":"custom_lora.ckpt","weight":1}]}"#]
      ),
      ("ltx_2_19b_dev_q8p.ckpt", []),
      (customModel, []),
    ]
    for (model, options) in cases {
      let outputOptions = options.contains("--output") ? [] : ["--output", "cube.png"]
      try withContext(
        accountProvider: TestToolAccountProvider(resolve: { _, completion in
          XCTFail("Local-only request accessed the account: \(model) \(options)")
          completion(.success("dk_managed_test"))
        })
      ) { context, _, contents in
        XCTAssertNotEqual(
          DrawThingsCLI.run(
            arguments: [
              "generate", "--no-download-missing", "--model", model, "--prompt", "a cube",
            ]
              + options + outputOptions, context: context), 0)
        let (output, error) = contents()
        XCTAssertTrue(output.contains("Backend: local"), "\(model) \(options): \(error)")
      }
    }
  }

  func testExplicitBackendsOverrideHostDefault() throws {
    for flag in ["--cloud-compute", "--remote"] {
      try withContext(
        accountProvider: TestToolAccountProvider(resolve: { _, completion in
          XCTFail("Explicit backend must not look up the automatic default")
          completion(.success(nil))
        }),
        imageGenerationEvent: { event in
          if case .started(_, _, _, _, _, let cancel) = event { cancel() }
        }
      ) { context, _, contents in
        XCTAssertEqual(
          DrawThingsCLI.run(
            arguments: [
              "generate", flag, "--model", "flux_2_klein_4b_q6p.ckpt", "--prompt", "a cube",
              "--output", "cube.png",
            ], context: context), 130)
        XCTAssertTrue(contents().0.contains("Backend: \(flag.dropFirst(2))"))
      }
      XCTAssertThrowsError(try GenerateBackendOptions.parse(["--local", flag]).validate())
    }
  }

  func testCloudCredentialWaitCanBeCancelled() throws {
    let requested = expectation(description: "credential requested")
    let finished = expectation(description: "cancelled")
    try withContext(
      accountProvider: TestToolAccountProvider(resolve: { _, _ in requested.fulfill() })
    ) { context, _, _ in
      DispatchQueue.global().async {
        do {
          _ = try context.cloudAPIKey(prepareIfNeeded: true)
          XCTFail("Expected cancellation")
        } catch {
          XCTAssertTrue(error is DrawThingsCLIInvocationError)
        }
        finished.fulfill()
      }
      wait(for: [requested], timeout: 1)
      context.cancel()
      wait(for: [finished], timeout: 1)
    }
  }

  func testRepeatedImagesPreserveOrderAndDuplicates() throws {
    let command = try XCTUnwrap(
      DrawThingsCLI.parseAsRoot([
        "generate", "--image", "first.png", "--prompt", "combine the references",
        "--image", "second.png", "--image", "first.png", "--audio", "audio.wav",
      ]) as? DrawThingsCLI.Generate)
    XCTAssertEqual(command.imageInput.image, ["first.png", "second.png", "first.png"])
    XCTAssertEqual(command.imageInput.audio, ["audio.wav"])
    XCTAssertEqual(try GenerateImageInputOptions.parse([]).image, [])
    XCTAssertEqual(
      try GenerateImageInputOptions.parse(["--image", "first.png"]).image, ["first.png"])
    XCTAssertThrowsError(try GenerateImageInputOptions.parse(["--image", "first.png", "--image"]))
  }

  func testRepeatedAudioPreservesOrderAndDuplicates() throws {
    let command = try XCTUnwrap(
      DrawThingsCLI.parseAsRoot([
        "generate", "--audio", "first.wav", "--prompt", "two speakers",
        "--audio", "second.wav", "--audio", "first.wav",
      ]) as? DrawThingsCLI.Generate)
    XCTAssertEqual(command.imageInput.audio, ["first.wav", "second.wav", "first.wav"])
    XCTAssertEqual(try GenerateImageInputOptions.parse([]).audio, [])
    XCTAssertEqual(
      try GenerateImageInputOptions.parse(["--audio", "first.wav"]).audio, ["first.wav"])
    XCTAssertThrowsError(try GenerateImageInputOptions.parse(["--audio", "first.wav", "--audio"]))
  }

  func testLongCatRejectsMultipleAudioFilesBeforeLoading() throws {
    let model = "test-longcat-\(UUID().uuidString).ckpt"
    let originalOverrides = ModelZoo.overrideMapping
    defer { ModelZoo.overrideMapping = originalOverrides }
    ModelZoo.overrideMapping[model] = ModelZoo.Specification(
      name: "Test LongCat", file: model, prefix: "", version: .longcatVideoAvatar1_5)
    for avcOptions in [[], ["--avc"]] {
      try withContext { context, _, contents in
        XCTAssertEqual(
          DrawThingsCLI.run(
            arguments: [
              "generate", "--model", model,
              "--image", "missing.png", "--audio", "first.wav", "--audio", "second.wav",
              "--prompt", "two speakers", "--output", "video.mp4", "--no-download-missing",
            ] + avcOptions, context: context), 1)
        XCTAssertTrue(contents().1.contains("accepts exactly one --audio"))
      }
    }
  }

  func testCanvasAndMoodboardImages() {
    let sizes = [
      (width: 1000, height: 750), (width: 1024, height: 1024), (width: 512, height: 512),
    ]
    // The first image's aspect ratio decides, at any resolution.
    var images = canvasAndMoodboardImages(sizes: sizes, canvasSize: (width: 1024, height: 768))
    XCTAssertEqual(images.canvas, 0)
    XCTAssertEqual(images.moodboard, [1, 2])
    images = canvasAndMoodboardImages(sizes: sizes, canvasSize: (width: 2048, height: 1536))
    XCTAssertEqual(images.canvas, 0)
    // Only the first image is checked, even when a later one matches.
    images = canvasAndMoodboardImages(sizes: sizes, canvasSize: (width: 1024, height: 1024))
    XCTAssertNil(images.canvas)
    XCTAssertEqual(images.moodboard, [0, 1, 2])
    // 1170x2532 rounds to 1024x2240 next to --width 1024, so that size matches but 1024x2304 doesn't.
    images = canvasAndMoodboardImages(
      sizes: [(width: 1170, height: 2532)], canvasSize: (width: 1024, height: 2240))
    XCTAssertEqual(images.canvas, 0)
    images = canvasAndMoodboardImages(
      sizes: [(width: 1170, height: 2532)], canvasSize: (width: 1024, height: 2304))
    XCTAssertNil(images.canvas)
    images = canvasAndMoodboardImages(sizes: sizes, canvasSize: nil)
    XCTAssertEqual(images.canvas, 0)
    XCTAssertEqual(images.moodboard, [1, 2])
    images = canvasAndMoodboardImages(sizes: [], canvasSize: nil)
    XCTAssertNil(images.canvas)
    XCTAssertEqual(images.moodboard, [])
  }

  private func estimate(model: String = "z_image_turbo_1.0_q6p.ckpt", _ arguments: [String])
    throws -> (computeUnits: Int?, error: String)
  {
    var result: (computeUnits: Int?, error: String) = (nil, "")
    try withContext { context, directory, contents in
      let bitmap = try XCTUnwrap(
        CGContext(
          data: nil, width: 1000, height: 750, bitsPerComponent: 8, bytesPerRow: 0,
          space: CGColorSpaceCreateDeviceRGB(),
          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
      let destination = try XCTUnwrap(
        CGImageDestinationCreateWithURL(
          directory.appendingPathComponent("photo.png") as CFURL, "public.png" as CFString, 1, nil
        ))
      CGImageDestinationAddImage(destination, try XCTUnwrap(bitmap.makeImage()), nil)
      XCTAssertTrue(CGImageDestinationFinalize(destination))
      XCTAssertEqual(
        DrawThingsCLI.run(
          arguments: [
            "generate", "--offline", "--estimate", "--model", model, "--prompt", "a red cube",
          ] + arguments, context: context), 0, contents().1)
      let json = try XCTUnwrap(contents().0.split(separator: "\n").last { $0.hasPrefix("{") })
      let object = try JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]
      result = (object?["computeUnits"] as? Int, contents().1)
    }
    return result
  }

  func testFirstImageFillsInMissingSize() throws {
    // A 1000x750 image rounds to 1024x768 on its own, and to 512x384 next to --width 512.
    let derived = try XCTUnwrap(try estimate(["--image", "photo.png"]).computeUnits)
    XCTAssertEqual(
      try estimate(["--image", "photo.png", "--width", "1024", "--height", "768"]).computeUnits,
      derived)
    XCTAssertNotEqual(
      try estimate(["--image", "photo.png", "--width", "1024", "--height", "1024"]).computeUnits,
      derived)
    let half = try estimate(["--image", "photo.png", "--width", "512", "--height", "384"])
      .computeUnits
    XCTAssertNotEqual(half, derived)
    XCTAssertEqual(try estimate(["--image", "photo.png", "--width", "512"]).computeUnits, half)
    // A size from the configuration overrides counts as given.
    XCTAssertEqual(
      try estimate(["--image", "photo.png", "--config-json", #"{"height":384}"#]).computeUnits,
      half)
  }

  func testImageWarnings() throws {
    let square = ["--image", "photo.png", "--width", "1024", "--height", "1024"]
    let aspectRatio =
      "photo.png (1000x750), doesn't match the aspect ratio of the requested 1024x1024 output"
    // The aspect ratio check is the same for every model.
    for model in ["z_image_turbo_1.0_q6p.ckpt", "flux_2_klein_4b_q6p.ckpt"] {
      let error = try estimate(model: model, square).error
      XCTAssertTrue(error.contains(aspectRatio), error)
      XCTAssertFalse(error.contains("smaller"), error)
    }
    // --crop keeps the image as the canvas, scaled up to cover 1024x1024.
    var error = try estimate(square + ["--crop"]).error
    XCTAssertTrue(
      error.contains("photo.png (1000x750), is smaller than the requested 1024x1024 output"), error)
    XCTAssertFalse(error.contains("aspect ratio"), error)
    error = try estimate(["--image", "photo.png", "--width", "1024", "--height", "768"]).error
    XCTAssertTrue(error.contains("is smaller than the requested 1024x768 output"), error)
    XCTAssertFalse(error.contains("aspect ratio"), error)
    for arguments in [
      ["--image", "photo.png"], ["--image", "photo.png", "--width", "512", "--height", "384"],
    ] {
      error = try estimate(arguments).error
      XCTAssertFalse(error.contains("Warning"), error)
    }
  }

  func testImageAliasesResolveToPrimaryImage() throws {
    for alias in ["--init-image", "--input-image"] {
      try withContext { context, _, contents in
        XCTAssertNotEqual(
          DrawThingsCLI.run(
            arguments: [
              "generate", "--offline", "--avc", "--image", "first.png", "--image", "second.png",
              alias, "second.png",
            ], context: context), 0)
        XCTAssertTrue(contents().1.contains("Use only one of --image or \(alias)"))
      }
      try withContext { context, _, contents in
        XCTAssertNotEqual(
          DrawThingsCLI.run(
            arguments: [
              "generate", "--offline", "--avc", "--image", "first.png", "--image", "second.png",
              alias, "./first.png",
            ], context: context), 0)
        XCTAssertTrue(contents().1.contains("--avc accepts exactly one --image."))
      }
      try withContext { context, _, contents in
        XCTAssertNotEqual(
          DrawThingsCLI.run(
            arguments: ["generate", "--offline", "--avc", alias, "first.png"], context: context), 0)
        XCTAssertTrue(contents().1.contains("--output is required with --avc."))
      }
    }
  }

  func testAVCRequiresExactlyOneImageBeforeModelResolution() throws {
    for (images, message) in [
      ([String](), "--image is required with --avc."),
      (["--image", "first.png", "--image", "second.png"], "--avc accepts exactly one --image."),
    ] {
      try withContext(
        resolveModelsDirectory: { _, _ in
          XCTFail("Invalid AVC images must fail before model access")
        }
      ) { context, _, contents in
        XCTAssertNotEqual(
          DrawThingsCLI.run(
            arguments: ["generate", "--offline", "--avc"] + images, context: context), 0)
        XCTAssertTrue(contents().1.contains(message))
      }
    }
  }

  func testCompletionUsesInvocationDirectoryAndMatchesStdout() throws {
    XCTAssertEqual(
      DrawThingsCLIContext.process().path("~/completion.sh"),
      URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("completion.sh")
        .standardizedFileURL.path)
    try withContext { context, directory, contents in
      XCTAssertEqual(DrawThingsCLI.run(arguments: ["completion", "bash"], context: context), 0)
      let expected = contents().0
      XCTAssertFalse(expected.isEmpty)
      XCTAssertEqual(
        DrawThingsCLI.run(
          arguments: ["completion", "bash", "--output", "completion.sh"], context: context), 0)
      XCTAssertEqual(
        try String(contentsOf: directory.appendingPathComponent("completion.sh"), encoding: .utf8),
        expected)
    }
  }

  func testEnvironmentAndModelSettingsAreInvocationScoped() throws {
    try withContext { context, directory, contents in
      let originalURLs = ModelZoo.externalUrls
      let originalPreference = ModelZoo.isExternalUrlsPreferred
      XCTAssertEqual(
        DrawThingsCLI.run(arguments: ["models", "list", "--offline"], context: context), 0)
      XCTAssertTrue(
        FileManager.default.fileExists(atPath: directory.appendingPathComponent("Models").path))
      XCTAssertTrue(contents().0.contains("Models directory:"))
      XCTAssertEqual(ModelZoo.externalUrls, originalURLs)
      XCTAssertEqual(ModelZoo.isExternalUrlsPreferred, originalPreference)
      XCTAssertEqual(DrawThingsCLI.run(arguments: ["--help"], context: context), 0)
      XCTAssertFalse(context.offline)
    }
  }

  func testCustomSpecificationsAreReadAgainOnEachInvocation() throws {
    try withContext { context, directory, _ in
      let models = directory.appendingPathComponent("Models", isDirectory: true)
      try FileManager.default.createDirectory(at: models, withIntermediateDirectories: true)
      let encoder = JSONEncoder()
      encoder.keyEncodingStrategy = .convertToSnakeCase
      let file = "test_custom_f16.ckpt"
      let loraFile = "test_custom_lora_f16.ckpt"
      let builtinFile = "sd_v1.5_f16.ckpt"
      let builtinName = try XCTUnwrap(
        ModelZoo.builtinSpecifications.first { $0.file == builtinFile }
      )
      .name
      func write(_ specifications: [ModelZoo.Specification], loras: [LoRAZoo.Specification]) throws
      {
        try encoder.encode(specifications).write(
          to: models.appendingPathComponent("custom.json"), options: .atomic)
        try encoder.encode(loras).write(
          to: models.appendingPathComponent("custom_lora.json"), options: .atomic)
      }
      func list() {
        XCTAssertEqual(
          DrawThingsCLI.run(arguments: ["models", "list", "--offline"], context: context), 0)
      }
      list()
      XCTAssertNil(ModelZoo.specificationForModel(file))
      XCTAssertNil(LoRAZoo.specificationForModel(loraFile))

      // Added after the first invocation, along with an override of a builtin model.
      try write(
        [
          ModelZoo.Specification(name: "Custom", file: file, prefix: "", version: .v1),
          ModelZoo.Specification(name: "Override", file: builtinFile, prefix: "", version: .v1),
        ],
        loras: [
          LoRAZoo.Specification(name: "Custom LoRA", file: loraFile, prefix: "", version: .flux1)
        ])
      list()
      XCTAssertEqual(ModelZoo.specificationForModel(file)?.name, "Custom")
      XCTAssertEqual(ModelZoo.specificationForHumanReadableModel("Custom")?.file, file)
      XCTAssertEqual(ModelZoo.specificationForModel(builtinFile)?.name, "Override")
      XCTAssertEqual(
        ModelZoo.availableSpecifications.filter { $0.file == builtinFile }.map(\.name),
        ["Override"])
      XCTAssertTrue(ModelZoo.isBuiltinModel(builtinFile))
      XCTAssertFalse(ModelZoo.isBuiltinModel(file))
      XCTAssertEqual(LoRAZoo.versionForModel(loraFile), .flux1)

      // Edited.
      try write(
        [ModelZoo.Specification(name: "Renamed", file: file, prefix: "", version: .sdxlBase)],
        loras: [])
      list()
      XCTAssertEqual(ModelZoo.specificationForModel(file)?.name, "Renamed")
      XCTAssertEqual(ModelZoo.versionForModel(file), .sdxlBase)
      XCTAssertEqual(ModelZoo.specificationForModel(builtinFile)?.name, builtinName)
      XCTAssertNil(LoRAZoo.specificationForModel(loraFile))

      // Another models directory does not see this one's custom models.
      XCTAssertEqual(
        DrawThingsCLI.run(
          arguments: ["models", "list", "--offline", "--models-dir", "Other"], context: context), 0)
      XCTAssertNil(ModelZoo.specificationForModel(file))
      XCTAssertNil(ModelZoo.specificationForHumanReadableModel("Renamed"))
    }
  }

  func testSnapbackDefaultsToOnOnlyForIdeogram46Edits() {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
      UUID().uuidString, isDirectory: true)
    let models: [(ModelVersion, SamplerModifier, Bool)] = [
      (.ideogram4_6, .kontext, true), (.ideogram4_6, .none, false),
      (.flux2, .kontext, false), (.qwenImage, .qwenimageEdit2511, false),
    ]
    for (version, modifier, enabled) in models {
      let model = ModelZoo.Specification(
        name: "Edit", file: "edit.ckpt", prefix: "", version: version, modifier: modifier)
      let (configuration, _) = RecommendedSettingsResolver.resolve(
        modelSpecification: model, overrideDictionary: nil, modelsDirectory: directory,
        allowNetwork: false)
      XCTAssertEqual(configuration.snapback, enabled)
    }
  }

  func testSeedVR2DefaultsToOneStepWithoutGuidanceAndWithColorFix() throws {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
      UUID().uuidString, isDirectory: true)
    for file in ["seedvr2_3b_q8p.ckpt", "seedvr2_7b_i8x.ckpt", "flux_2_klein_4b_q6p.ckpt"] {
      let specification = try XCTUnwrap(ModelZoo.specificationForModel(file))
      let (configuration, _) = RecommendedSettingsResolver.resolve(
        modelSpecification: specification, overrideDictionary: nil, modelsDirectory: directory,
        allowNetwork: false)
      if file.hasPrefix("seedvr2") {
        XCTAssertEqual(configuration.steps, 1, file)
        XCTAssertEqual(configuration.guidanceScale, 1, file)
        XCTAssertEqual(configuration.strength, 1, file)
        XCTAssertEqual(configuration.sampler, .dDIMTrailing, file)
        XCTAssertEqual(configuration.colorCalibration, .lab, file)
      } else {
        XCTAssertNotEqual(configuration.steps, 1, file)
        XCTAssertEqual(configuration.colorCalibration, .disabled, file)
      }
    }
  }

  private func inputImageTensor(
    width: Int, height: Int, imageWidth: Int, imageHeight: Int, preserveAlpha: Bool = false,
    pixel: (Int, Int) -> [UInt8]
  ) throws -> Tensor<FloatType> {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
      UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    let url = directory.appendingPathComponent("image.png")
    var pixels = [UInt8]()
    for y in 0..<height {
      for x in 0..<width {
        pixels += pixel(x, y)
      }
    }
    let image = try XCTUnwrap(
      CGImage(
        width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
        bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
        provider: try XCTUnwrap(CGDataProvider(data: Data(pixels) as CFData)), decode: nil,
        shouldInterpolate: false, intent: .defaultIntent))
    let destination = try XCTUnwrap(
      CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil))
    CGImageDestinationAddImage(destination, image, nil)
    XCTAssertTrue(CGImageDestinationFinalize(destination))
    return try loadInputImageTensor(
      path: url.path, imageWidth: imageWidth, imageHeight: imageHeight,
      preserveAlpha: preserveAlpha)
  }

  func testInputImageShrinksWithAreaAveragingAndEnlargesWithBicubic() throws {
    // A one pixel checkerboard averages to gray. The nearest pixel would keep black or white.
    let shrunk = try inputImageTensor(width: 8, height: 8, imageWidth: 4, imageHeight: 4) {
      ($0 + $1) % 2 == 0 ? [255, 255, 255, 255] : [0, 0, 0, 255]
    }
    XCTAssertEqual(shrunk.shape, [1, 4, 4, 3])
    for y in 0..<4 {
      for x in 0..<4 {
        XCTAssertEqual(Float(shrunk[0, y, x, 0]), 0, accuracy: 0.01, "\(x), \(y)")
      }
    }
    // A black to white step, four times larger. Three eighths of a pixel past the last black one,
    // bicubic (a = -0.75) weighs black 0.6396 and white 0.3604. Bilinear would give -0.25.
    let enlarged = try inputImageTensor(width: 4, height: 4, imageWidth: 16, imageHeight: 16) {
      x, _ in x < 2 ? [0, 0, 0, 255] : [255, 255, 255, 255]
    }
    XCTAssertEqual(enlarged.shape, [1, 16, 16, 3])
    XCTAssertEqual(Float(enlarged[0, 8, 7, 0]), -0.2793, accuracy: 0.005)
    XCTAssertEqual(Float(enlarged[0, 8, 8, 0]), 0.2793, accuracy: 0.005)
    XCTAssertEqual(Float(enlarged[0, 8, 4, 0]), -1, accuracy: 0.005)
    XCTAssertEqual(Float(enlarged[0, 8, 11, 0]), 1, accuracy: 0.005)
  }

  func testInputImageWithAlphaResizesPremultiplied() throws {
    // Opaque red beside transparent green. The green a transparent pixel stores must not reach
    // the edge, and the red must not darken toward it.
    let image = try inputImageTensor(
      width: 4, height: 4, imageWidth: 8, imageHeight: 8, preserveAlpha: true
    ) { x, _ in x < 2 ? [255, 0, 0, 255] : [0, 255, 0, 0] }
    XCTAssertEqual(image.shape, [1, 8, 8, 4])
    var partiallyTransparent = 0
    for y in 0..<8 {
      for x in 0..<8 {
        let alpha = Float(image[0, y, x, 0])
        XCTAssertGreaterThanOrEqual(alpha, 0, "\(x), \(y)")
        XCTAssertLessThanOrEqual(alpha, 1, "\(x), \(y)")
        if alpha > 0 && alpha < 1 { partiallyTransparent += 1 }
        guard alpha > 0.01 else { continue }
        XCTAssertEqual(Float(image[0, y, x, 1]), 1, accuracy: 0.01, "\(x), \(y)")
        XCTAssertEqual(Float(image[0, y, x, 2]), -1, accuracy: 0.01, "\(x), \(y)")
        XCTAssertEqual(Float(image[0, y, x, 3]), -1, accuracy: 0.01, "\(x), \(y)")
      }
    }
    XCTAssertGreaterThan(partiallyTransparent, 0)
    XCTAssertEqual(Float(image[0, 4, 0, 0]), 1, accuracy: 0.005)
    XCTAssertEqual(Float(image[0, 4, 7, 0]), 0, accuracy: 0.005)
  }

  func testCommunityModelListRefreshesCachedCatalog() throws {
    let stale = ModelZoo.Specification(
      name: "Stale community model", file: "test-stale-community.ckpt", prefix: "", version: .v1)
    let h3 = ModelZoo.Specification(
      name: "MiniMax H3", file: "minimax_h3_fl2va_q8p.ckpt", prefix: "", version: .minimaxH3)
    let official = try XCTUnwrap(
      ModelZoo.availableSpecifications.first { $0.remoteApiModelConfig == nil })
    var fetches = 0
    let resolver = CommunityModelResolver(
      cachedSpecifications: { [stale] },
      fetchSpecifications: {
        fetches += 1
        return [official, h3]
      })

    let files = resolver.allSpecifications().map(\.file)
    XCTAssertEqual(fetches, 1)
    XCTAssertTrue(files.contains(h3.file))
    XCTAssertFalse(files.contains(stale.file))
    XCTAssertEqual(files.first, official.file)
    XCTAssertEqual(files.filter { $0 == official.file }.count, 1)
  }

  func testCommunityModelListFallsBackToCacheWhenRefreshUnavailable() {
    let cached = ModelZoo.Specification(
      name: "Cached community model", file: "test-cached-community.ckpt", prefix: "", version: .v1)
    var fetches = 0
    let resolver = CommunityModelResolver(
      cachedSpecifications: { [cached] },
      fetchSpecifications: {
        fetches += 1
        return []
      })

    XCTAssertTrue(resolver.allSpecifications().contains { $0.file == cached.file })
    XCTAssertEqual(fetches, 1)
  }

  func testOfflineCommunityCatalogDoesNotFetch() {
    let cached = ModelZoo.Specification(
      name: "Cached community model", file: "test-cached-community.ckpt", prefix: "", version: .v1)
    let resolver = CommunityModelResolver(
      cachedSpecifications: { [cached] },
      fetchSpecifications: {
        XCTFail("Offline catalog access must not fetch")
        return []
      })

    XCTAssertTrue(
      resolver.allSpecifications(allowNetwork: false).contains { $0.file == cached.file })
    XCTAssertNil(resolver.resolve("minimax_h3_ref2va_i8x.ckpt", allowNetwork: false))
  }

  func testDownloadedCheckpointCanResolveFreshCommunityMetadata() throws {
    try withContext { _, directory, _ in
      let h3 = ModelZoo.Specification(
        name: "MiniMax H3 Ref2VA", file: "minimax_h3_ref2va_i8x.ckpt", prefix: "",
        version: .minimaxH3,
        huggingFaceLink: "MiniMaxAI/MiniMax-H3")
      try Data().write(to: directory.appendingPathComponent(h3.file))
      let originalURLs = ModelZoo.externalUrls
      let originalPreference = ModelZoo.isExternalUrlsPreferred
      let originalOverrides = ModelZoo.overrideMapping
      let originalRepoOverrides = ModelZoo.huggingFaceRepoOverrideMapping
      defer {
        ModelZoo.externalUrls = originalURLs
        ModelZoo.isExternalUrlsPreferred = originalPreference
        ModelZoo.overrideMapping = originalOverrides
        ModelZoo.huggingFaceRepoOverrideMapping = originalRepoOverrides
      }
      ModelZoo.externalUrls = [directory]
      ModelZoo.isExternalUrlsPreferred = true
      XCTAssertTrue(ModelZoo.isModelDownloaded(h3.file))
      var fetches = 0
      let resolver = CommunityModelResolver(
        cachedSpecifications: { [] },
        fetchSpecifications: {
          fetches += 1
          return [h3]
        })

      XCTAssertEqual(resolver.resolve(h3.file)?.file, h3.file)
      XCTAssertEqual(fetches, 1)
      XCTAssertEqual(ModelZoo.overrideMapping[h3.file]?.file, h3.file)
      XCTAssertEqual(
        ModelZoo.specificationForHuggingFaceRepo("MiniMaxAI/MiniMax-H3")?.file, h3.file)
    }
  }

  func testKnownCommunityModelUsesCacheWithoutFetching() {
    let cached = ModelZoo.Specification(
      name: "Cached community model", file: "test-cached-community.ckpt", prefix: "", version: .v1)
    let originalOverrides = ModelZoo.overrideMapping
    defer { ModelZoo.overrideMapping = originalOverrides }
    let resolver = CommunityModelResolver(
      cachedSpecifications: { [cached] },
      fetchSpecifications: {
        XCTFail("Resolving known metadata should use the cache")
        return []
      })

    XCTAssertEqual(resolver.resolve(cached.file)?.file, cached.file)
    XCTAssertEqual(resolver.resolve(cached.name)?.file, cached.file)
  }

  func testCapturedInputAndCancellation() throws {
    try withContext { context, _, _ in
      fputs("a prompt with 🐈\n", context.input)
      fflush(context.input)
      rewind(context.input)
      XCTAssertEqual(String(decoding: try context.readInput(), as: UTF8.self), "a prompt with 🐈\n")
      context.cancel()
      XCTAssertEqual(DrawThingsCLI.run(arguments: ["--help"], context: context), 130)
      XCTAssertThrowsError(try context.readInput())
    }
  }

  func testHostCallbacksAreLazyAndInvocationScoped() throws {
    var resolutions = 0
    var unloads = 0
    try withContext(
      resolveModelsDirectory: { requested, completion in
        resolutions += 1
        completion(.success(requested!.appendingPathComponent("Authorized")))
      }, unloadTextGenerator: { unloads += 1 }
    ) { context, directory, contents in
      XCTAssertEqual(DrawThingsCLI.run(arguments: ["--help"], context: context), 0)
      XCTAssertEqual(resolutions, 0)
      XCTAssertEqual(unloads, 0)
      for invocation in 1...2 {
        XCTAssertEqual(
          DrawThingsCLI.run(arguments: ["models", "list", "--offline"], context: context), 0)
        XCTAssertEqual(resolutions, invocation)
        XCTAssertEqual(unloads, 0)
      }
      XCTAssertTrue(
        contents().0.contains(directory.appendingPathComponent("Models/Authorized").path))
      try context.prepareForLocalModelExecution()
      try context.prepareForLocalModelExecution()
      XCTAssertEqual(unloads, 1)
      context.finishInvocation()
      try context.prepareForLocalModelExecution()
      XCTAssertEqual(unloads, 2)
      context.finishInvocation()
    }
  }

  func testPermissionCancellationDoesNotUnload() throws {
    enum PermissionError: Error { case denied }
    try withContext(
      resolveModelsDirectory: { _, completion in completion(.failure(PermissionError.denied)) },
      unloadTextGenerator: { XCTFail("Permission failure must not unload the text generator") }
    ) { context, _, _ in
      XCTAssertNotEqual(
        DrawThingsCLI.run(arguments: ["models", "list", "--offline"], context: context), 0)
    }
    var pendingCompletion: ((Result<URL, Error>) -> Void)?
    try withContext(resolveModelsDirectory: { _, completion in pendingCompletion = completion }) {
      context, directory, _ in
      DispatchQueue.global().asyncAfter(deadline: .now() + 0.1) { context.cancel() }
      XCTAssertEqual(
        DrawThingsCLI.run(arguments: ["models", "list", "--offline"], context: context), 130)
      // A dismissed command may still receive the picker result; it owns no
      // folder access and must not resume execution or touch closed streams.
      pendingCompletion?(.success(directory))
    }
  }

  func testModelDownloadCardCancellationReturnsCommandOutput() throws {
    let file = "test-download-\(UUID().uuidString).ckpt"
    let originalOverrides = ModelZoo.overrideMapping
    defer { ModelZoo.overrideMapping = originalOverrides }
    ModelZoo.overrideMapping[file] = ModelZoo.Specification(
      name: "Test download", file: file, prefix: "", version: .v1)
    var started: UUID?
    var finished: UUID?
    try withContext(modelDownloadEvent: { event in
      switch event {
      case .started(let id, let name, _, let files, let cancel):
        started = id
        XCTAssertEqual(name, "Test download")
        XCTAssertEqual(files, [file])
        cancel()
      case .progress:
        XCTFail("Cancellation before transfer must not download data")
      case .finished(let id):
        finished = id
      }
    }) { context, _, contents in
      XCTAssertEqual(
        DrawThingsCLI.run(
          arguments: ["models", "ensure", "--model", file, "--no-include-dependencies"],
          context: context), 130)
      XCTAssertNotNil(started)
      XCTAssertEqual(started, finished)
      XCTAssertEqual(contents().1, "Download model cancelled by user\n")
      XCTAssertFalse(contents().0.contains("Model ready:"))
    }
  }

  func testDownloadEventsRespectMissingFilesAndOfflineOptions() throws {
    let first = "test-first-\(UUID().uuidString).ckpt"
    let second = "test-second-\(UUID().uuidString).ckpt"
    var starts = 0
    var finishes = 0
    try withContext(modelDownloadEvent: { event in
      switch event {
      case .started(_, _, _, let files, let cancel):
        starts += 1
        XCTAssertEqual(files, [first, second])
        cancel()
      case .finished: finishes += 1
      case .progress: XCTFail("This test cancels before network access")
      }
    }) { context, directory, _ in
      let previousURLs = ModelZoo.externalUrls
      let previousPreference = ModelZoo.isExternalUrlsPreferred
      defer {
        ModelZoo.externalUrls = previousURLs
        ModelZoo.isExternalUrlsPreferred = previousPreference
      }
      ModelZoo.externalUrls = [directory]
      ModelZoo.isExternalUrlsPreferred = true
      let existing = "test-existing-\(UUID().uuidString).ckpt"
      try Data().write(to: directory.appendingPathComponent(existing))
      try ModelDownloader.ensureFiles(
        context: context, [existing], modelsDirectory: directory, downloadMissing: true)
      XCTAssertEqual(starts, 0)
      XCTAssertThrowsError(
        try ModelDownloader.ensureFiles(
          context: context, [first], modelsDirectory: directory, downloadMissing: false))
      context.offline = true
      XCTAssertThrowsError(
        try ModelDownloader.ensureFiles(
          context: context, [first], modelsDirectory: directory, downloadMissing: true))
      XCTAssertEqual(starts, 0)
      context.offline = false
      XCTAssertThrowsError(
        try ModelDownloader.ensureFiles(
          context: context, [existing, first, first, second], modelsDirectory: directory,
          downloadMissing: true)
      ) { error in
        XCTAssertEqual(error.localizedDescription, "Download model cancelled by user")
      }
      XCTAssertEqual(starts, 1)
      XCTAssertEqual(finishes, 1)
    }
  }

  func testFinishedDownloadCannotCancelGenerationOrAnotherDownload() throws {
    var cancellations = [() -> Void]()
    try withContext(modelDownloadEvent: { event in
      if case .started(_, _, _, _, let cancel) = event { cancellations.append(cancel) }
    }) { context, _, _ in
      let first = context.beginModelDownload(name: "First", subtitle: "", files: ["first.ckpt"])
      context.finishModelDownload(first)
      cancellations[0]()
      XCTAssertFalse(context.isCancelled)
      let second = context.beginModelDownload(name: "Second", subtitle: "", files: ["second.ckpt"])
      cancellations[0]()
      XCTAssertFalse(context.isCancelled)
      var stopped = 0
      context.setCancellation { stopped += 1 }
      cancellations[1]()
      cancellations[1]()
      XCTAssertEqual(stopped, 1)
      XCTAssertThrowsError(try context.checkCancellation()) { error in
        XCTAssertEqual(error.localizedDescription, "Download model cancelled by user")
      }
      context.setCancellation(nil)
      context.finishModelDownload(second)
    }
  }

  func testGenerationCardCancellationReturnsToolResponse() throws {
    var started: UUID?
    var finished: UUID?
    let prompt = "A quiet mountain lake.\nSoft morning light."
    try withContext(
      unloadTextGenerator: { XCTFail("Cancelled generation must not load a local model") },
      imageGenerationEvent: { event in
        switch event {
        case .started(let id, let name, let version, let receivedPrompt, let signposts, let cancel):
          started = id
          XCTAssertFalse(name.isEmpty)
          XCTAssertEqual(receivedPrompt, prompt)
          XCTAssertEqual(version, .flux2_4b)
          XCTAssertTrue(signposts.contains(.sampling(20)))
          cancel()
        case .finished(let id, let failure):
          finished = id
          XCTAssertNil(failure)
        case .progress, .segmentStarted:
          XCTFail("Cancellation must happen before starting inference or connecting")
        }
      }
    ) { context, _, contents in
      XCTAssertEqual(
        DrawThingsCLI.run(
          arguments: [
            "generate", "--remote", "--remote-url", "127.0.0.1", "--remote-port", "1", "--model",
            "flux_2_klein_4b_q6p.ckpt",
            "--prompt", prompt, "--steps", "20", "--output", "result.png",
          ], context: context), 130)
      XCTAssertNotNil(started)
      XCTAssertEqual(started, finished)
      XCTAssertEqual(contents().1, "Generation aborted by user.\n")
      XCTAssertFalse(contents().0.contains("Wrote:"))
    }
  }

  func testGenerationEventsCarryPreviewAndIgnoreUpdatesAfterFinish() throws {
    var events = [ImageGenerationEvent]()
    try withContext(imageGenerationEvent: { events.append($0) }) { context, _, _ in
      let signposts: Set<ImageGeneratorSignpost> = [.textEncoded, .sampling(20), .imageDecoded]
      let id = context.beginImageGeneration(
        name: "Model", version: .v1, prompt: "Prompt", signposts: signposts)
      let preview = Tensor<FloatType>([-1, -0.5, 0.5, 1], .CPU, .NHWC(1, 1, 1, 4))
      context.updateImageGeneration(signpost: .sampling(3), signposts: signposts, preview: preview)
      context.updateImageGeneration(signpost: .sampling(4), signposts: signposts, preview: nil)
      context.beginImageGenerationSegment()
      context.finishImageGeneration(id)
      context.updateImageGeneration(signpost: .imageDecoded, signposts: signposts, preview: nil)
      XCTAssertEqual(events.count, 5)
      guard
        case .progress(let receivedID, let signpost, let receivedSignposts, let receivedPreview) =
          events[1]
      else { return XCTFail("Missing progress event") }
      XCTAssertEqual(receivedID, id)
      XCTAssertEqual(signpost, .sampling(3))
      XCTAssertEqual(receivedSignposts, signposts)
      let tensor = try XCTUnwrap(receivedPreview)
      XCTAssertEqual(tensor.shape, preview.shape)
      for channel in 0..<4 {
        XCTAssertEqual(tensor[0, 0, 0, channel], preview[0, 0, 0, channel])
      }
      guard case .progress(_, _, _, nil) = events[2] else {
        return XCTFail("Missing progress without a preview")
      }
      guard case .segmentStarted(let segmentID) = events[3] else {
        return XCTFail("Missing segment event")
      }
      XCTAssertEqual(segmentID, id)
      guard case .finished(let finishedID, nil) = events[4] else {
        return XCTFail("Missing finish event")
      }
      XCTAssertEqual(finishedID, id)
    }
  }

  func testFinishedGenerationCannotCancelDownloadOrAnotherGeneration() throws {
    var cancellations = [() -> Void]()
    try withContext(imageGenerationEvent: { event in
      if case .started(_, _, _, _, _, let cancel) = event { cancellations.append(cancel) }
    }) { context, _, _ in
      let first = context.beginImageGeneration(
        name: "First", version: .v1, prompt: "", signposts: [])
      context.finishImageGeneration(first)
      cancellations[0]()
      XCTAssertFalse(context.isCancelled)
      let download = context.beginModelDownload(name: "Download", subtitle: "", files: [])
      cancellations[0]()
      XCTAssertFalse(context.isCancelled)
      context.finishModelDownload(download)
      let second = context.beginImageGeneration(
        name: "Second", version: .v1, prompt: "", signposts: [])
      cancellations[0]()
      XCTAssertFalse(context.isCancelled)
      var stopped = 0
      context.setCancellation { stopped += 1 }
      cancellations[1]()
      cancellations[1]()
      XCTAssertEqual(stopped, 1)
      XCTAssertThrowsError(try context.checkCancellation()) { error in
        XCTAssertEqual(error.localizedDescription, "Generation aborted by user.")
      }
      context.setCancellation(nil)
      context.finishImageGeneration(second)
    }
  }

  func testGenerationTopUpOutcomeRequiresHostedInsufficientFunds() throws {
    let scenarios: [(CLICloudAuthError, String?, Bool, Bool)] = [
      (.insufficientFunds, "dk_host", false, true),
      (.insufficientFunds, nil, false, false),
      (.payAsYouGoRequired, "dk_host", false, true),
      (.payAsYouGoRequired, nil, false, false),
      (.authenticationFailed("Invalid session"), "dk_host", false, false),
      (.insufficientFunds, "dk_host", true, false),
    ]
    for (error, hostKey, cancel, expectsTopUp) in scenarios {
      var events = [ImageGenerationEvent]()
      try withContext(imageGenerationEvent: { events.append($0) }) { context, _, contents in
        let id = context.beginImageGeneration(
          name: "Model", version: .v1, prompt: "Prompt", signposts: [])
        context.handleCloudAuthenticationError(error, hostAPIKey: hostKey)
        XCTAssertTrue(context.hasCloudAuthenticationError)
        if cancel { context.cancel() }
        context.finishImageGeneration(id)
        XCTAssertEqual(events.count, 2)
        guard case .finished(let finishedID, let failure) = events.last else {
          return XCTFail("Missing generation outcome")
        }
        XCTAssertEqual(finishedID, id)
        if expectsTopUp {
          guard case .insufficientBalance = failure else {
            return XCTFail("Missing insufficient-balance outcome")
          }
          XCTAssertTrue(
            contents().0.contains("Image generation failed due to insufficient balance"))
        } else {
          XCTAssertNil(failure)
        }
        XCTAssertFalse(contents().0.contains("dk_host"))
        context.finishInvocation()
        XCTAssertFalse(context.hasCloudAuthenticationError)
      }
    }
  }

}
