import Foundation
import LLM

public struct LLMZoo: DownloadZoo {
  public struct Specification: Codable, Hashable {
    public let name: String
    public let file: String
    public let engram: String?
    /// The speculative-decoding drafter's checkpoint. It downloads with the model, but the model
    /// runs without it.
    public let draftFile: String?
    public let version: LLMVersion
    public let minor: LLMVersion.Minor?
    public let deprecated: Bool?
    public let huggingFaceLink: String?
    public let note: String?

    public init(
      name: String, file: String, engram: String? = nil, draftFile: String? = nil,
      version: LLMVersion, minor: LLMVersion.Minor? = nil, deprecated: Bool? = nil,
      huggingFaceLink: String? = nil, note: String? = nil
    ) {
      self.name = name
      self.file = file
      self.engram = engram
      self.draftFile = draftFile
      self.version = version
      self.minor = minor
      self.deprecated = deprecated
      self.huggingFaceLink = huggingFaceLink
      self.note = note
    }

    public init(from decoder: Decoder) throws {
      let container = try decoder.container(keyedBy: CodingKeys.self)
      // A newer catalog can name a release whose allocation this build doesn't know.
      let minor = try container.decodeIfPresent(String.self, forKey: .minor)
      self.init(
        name: try container.decode(String.self, forKey: .name),
        file: try container.decode(String.self, forKey: .file),
        engram: try container.decodeIfPresent(String.self, forKey: .engram),
        draftFile: try container.decodeIfPresent(String.self, forKey: .draftFile),
        version: try container.decode(LLMVersion.self, forKey: .version),
        minor: minor.flatMap(LLMVersion.Minor.init(rawValue:)),
        deprecated: try container.decodeIfPresent(Bool.self, forKey: .deprecated),
        huggingFaceLink: try container.decodeIfPresent(String.self, forKey: .huggingFaceLink),
        note: try container.decodeIfPresent(String.self, forKey: .note))
    }

    /// Every file the model downloads: the checkpoint, then its companions.
    public var files: [String] {
      [file] + [engram, draftFile].compactMap { $0 }
    }

    /// The files the model cannot run without. The drafter is not one.
    public var requiredFiles: [String] {
      [file] + [engram].compactMap { $0 }
    }
  }

  public static let builtinSpecifications: [Specification] = [
    Specification(
      name: "Qwen 3.8 27B (2-bit S)", file: "qwen_3.8_27b_i2x.ckpt",
      version: .qwen_3_5_27b, deprecated: true, huggingFaceLink: "Qwen/Qwen3.8-27B",
      note:
        "A small but capable model that understands images. Strong at coding and excels at long-horizon work."
    ),
    Specification(
      name: "Qwen 3.8 27B (4-bit S)", file: "qwen_3.8_27b_i4x.ckpt",
      version: .qwen_3_5_27b, deprecated: true, huggingFaceLink: "Qwen/Qwen3.8-27B",
      note:
        "A small but capable model that understands images. Strong at coding and excels at long-horizon work."
    ),
    Specification(
      name: "Qwen 3.8 27B (8-bit S)", file: "qwen_3.8_27b_i8x.ckpt",
      version: .qwen_3_5_27b, deprecated: true,
      note:
        "A small but capable model that understands images. Strong at coding and excels at long-horizon work."
    ),
    Specification(
      name: "Qwen 4 35B A3B (2-bit S)", file: "qwen_4_35b_a3b_i2x.ckpt",
      engram: "qwen_4_35b_a3b_i4x.ngram",
      version: .qwen_4_35b_a3b, huggingFaceLink: "Qwen/Qwen4-35B-A3B",
      note:
        "A fast model that understands images and keeps its reasoning brief. Its long context helps it follow code changes across many files."
    ),
    Specification(
      name: "Qwen 4 35B A3B (4-bit S)", file: "qwen_4_35b_a3b_i4x.ckpt",
      engram: "qwen_4_35b_a3b_i4x.ngram",
      version: .qwen_4_35b_a3b, huggingFaceLink: "Qwen/Qwen4-35B-A3B",
      note:
        "A fast model that understands images and keeps its reasoning brief. Its long context helps it follow code changes across many files."
    ),
    Specification(
      name: "DeepSeek 4.1 Flash 0910 (2-bit S)", file: "deepseek_4.1_flash_0910_i2x.ckpt",
      engram: "deepseek_4.1_flash_0910_i2x.engram",
      version: .deepseek_4_1_flash, minor: ._0910, deprecated: true,
      huggingFaceLink: "deepseek-ai/DeepSeek-V4.1-Flash"
    ),
    Specification(
      name: "DeepSeek 4.1 Flash 1017 (2-bit S)", file: "deepseek_4.1_flash_1017_i2x.ckpt",
      engram: "deepseek_4.1_flash_1017_i2x.engram",
      draftFile: "deepseek_4.1_flash_1017_dspark_i4x.ckpt",
      version: .deepseek_4_1_flash, minor: ._1017, deprecated: true,
      huggingFaceLink: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
      note:
        "The most capable model, with frontier intelligence and image understanding. Built for long-horizon work and the most complex problems."
    ),
    Specification(
      name: "DeepSeek 4.1 Flash 1017 (3-bit S)", file: "deepseek_4.1_flash_1017_i3x.ckpt",
      engram: "deepseek_4.1_flash_1017_i2x.engram",
      draftFile: "deepseek_4.1_flash_1017_dspark_i4x.ckpt",
      version: .deepseek_4_1_flash, minor: ._1017, deprecated: true,
      huggingFaceLink: "deepseek-ai/DeepSeek-V4.1-Flash-1017",
      note:
        "The most capable model, with frontier intelligence and image understanding. Built for long-horizon work and the most complex problems."
    ),
    Specification(
      name: "DeepSeek 4.1 Flash 1214 (2-bit S)", file: "deepseek_4.1_flash_1214_i2x.ckpt",
      engram: "deepseek_4.1_flash_1214_i2x.engram",
      draftFile: "deepseek_4.1_flash_1214_dspark_i4x.ckpt",
      version: .deepseek_4_1_flash, minor: ._1214,
      huggingFaceLink: "deepseek-ai/DeepSeek-V4.1-Flash-1214",
      note:
        "One of the most capable open-weight models, with image understanding and strong coding skills. Updated December 14, 2026, with improved autonomy and faster parallel tool calling."
    ),
    Specification(
      name: "DeepSeek 4.1 Flash 1214 (3-bit S)", file: "deepseek_4.1_flash_1214_i3x.ckpt",
      engram: "deepseek_4.1_flash_1214_i2x.engram",
      draftFile: "deepseek_4.1_flash_1214_dspark_i4x.ckpt",
      version: .deepseek_4_1_flash, minor: ._1214, deprecated: true,
      huggingFaceLink: "deepseek-ai/DeepSeek-V4.1-Flash-1214",
      note:
        "One of the most capable open-weight models, with image understanding and strong coding skills. Updated December 14, 2026, with improved autonomy and faster parallel tool calling."
    ),
    Specification(
      name: "DeepSeek 4.1 Flash 1214 (4-bit S)", file: "deepseek_4.1_flash_1214_i4x.ckpt",
      engram: "deepseek_4.1_flash_1214_i2x.engram",
      draftFile: "deepseek_4.1_flash_1214_dspark_i4x.ckpt",
      version: .deepseek_4_1_flash, minor: ._1214,
      huggingFaceLink: "deepseek-ai/DeepSeek-V4.1-Flash-1214",
      note:
        "One of the most capable open-weight models, with image understanding and strong coding skills. Updated December 14, 2026, with improved autonomy and faster parallel tool calling."
    ),
    Specification(
      name: "DeepSeek 4 Flash 0731 (2-bit S)", file: "deepseek_4_flash_0731_i2x.ckpt",
      version: .deepseek_4_flash, minor: ._0731,
      huggingFaceLink: "deepseek-ai/DeepSeek-V4-Flash-0731",
      note:
        "A fast, powerful text-only model. Thrives on long-horizon, more complex problems, in coding and beyond."
    ),
    Specification(
      name: "Mistral 5 Nano (4-bit S)", file: "mistral_5_nano_i4x.ckpt",
      version: .mistral_5_nano,
      huggingFaceLink: "mistralai/NemoChonk-Nano-95B-A7B-Preview",
      note:
        "A fast coding model from Mistral AI with image understanding and long-context reasoning."
    ),
    Specification(
      name: "GLM 5.3 Flash (4-bit S)", file: "glm_5.3_flash_i4x.ckpt",
      draftFile: "glm_5.3_flash_dflash2_i5x.ckpt",
      version: .glm_5_3_flash, huggingFaceLink: "zai-org/GLM-5.3-Flash",
      note:
        "A coding-focused model that understands images, also known as Ox Alpha. Close to frontier models on coding and terminal tasks, and capable at security testing."
    ),
    Specification(
      name: "Inkling 2 Small (2-bit S)", file: "inkling_2_small_i2x.ckpt",
      draftFile: "inkling_2_small_dspark_i5x.ckpt",
      version: .inkling_2_small, huggingFaceLink: "thinkingmachines/Inkling-2-Small",
      note:
        "A new general-purpose model from Thinking Machines Lab, made in the U.S. Excels at understanding images, and strong at search, tool use and knowledge work."
    ),
    Specification(
      name: "Inkling 2 Mini (2-bit S)", file: "inkling_2_mini_i2x.ckpt",
      draftFile: "inkling_2_mini_dspark_i5x.ckpt",
      version: .inkling_2_mini, huggingFaceLink: "thinkingmachines/Inkling-2-Mini",
      note:
        "A compact general-purpose model from Thinking Machines Lab, made in the U.S. Understands images, and runs on devices with 16 GB of memory or less."
    ),
    Specification(
      name: "Inkling 2 Mini (4-bit S)", file: "inkling_2_mini_i4x.ckpt",
      draftFile: "inkling_2_mini_dspark_i5x.ckpt",
      version: .inkling_2_mini, huggingFaceLink: "thinkingmachines/Inkling-2-Mini",
      note:
        "A compact general-purpose model from Thinking Machines Lab, made in the U.S. Understands images, and is fast at tool use and everyday work."
    ),
    Specification(
      name: "Inkling 2 Mini (3-bit S)", file: "inkling_2_mini_i3x.ckpt",
      draftFile: "inkling_2_mini_dspark_i5x.ckpt",
      version: .inkling_2_mini, deprecated: true),
    Specification(
      name: "GLM 5.3 Flash (2-bit S)", file: "glm_5.3_flash_i2x.ckpt",
      version: .glm_5_3_flash, deprecated: true),
    Specification(
      name: "Qwen 3.6 27B (4-bit S)", file: "qwen_3.6_27b_i4x.ckpt",
      version: .qwen_3_5_27b, deprecated: true),
    Specification(
      name: "Qwen 3.6 27B (8-bit S)", file: "qwen_3.6_27b_i8x.ckpt",
      version: .qwen_3_5_27b, deprecated: true),
    Specification(
      name: "Qwen 3.5 9B (5-bit S)", file: "qwen_3.5_9b_i5x.ckpt",
      version: .qwen_3_5_9b, deprecated: true),
    Specification(
      name: "Qwen 3.5 4B (8-bit S)", file: "qwen_3.5_4b_i8x.ckpt",
      version: .qwen_3_5_4b, deprecated: true),
  ]

  private static let fileSHA256: [String: String] = [
    "qwen_3.6_27b_i2x.ckpt": "898deb3fef5d77a34d609031899460aa79d4ba663c07f6760c5767385f6c91d3",
    "qwen_3.6_27b_i4x.ckpt": "20a28fb30af7d1d5228c314fa76080ec0dae7c9519fd69e5ad54c44462eb7dbc",
    "qwen_3.6_27b_i8x.ckpt": "1cd4b97a358a11dd795326e549e210d88f0aff6d91ebee8adc40eda6f36f7f4d",
    "qwen_3.5_9b_i5x.ckpt": "559d41f5e6721b4edb5a661c42b6f328a243876c2637cad36cf9937fb0d453c1",
    "qwen_3.5_4b_i8x.ckpt": "9e07b480a4e093d1d304ee59a625fc3169a53dc3a597d17f69a2dc167958ee9c",
    "qwen_3.8_27b_i4x.ckpt": "49f442f9b784e4866d4ed209feec2213762fd5729d1b9980b64b83dd8dd69a0e",
    "qwen_3.8_27b_i8x.ckpt": "f208994678a8244c2a6a5c1178f2ca5b31a8543200013938a1462ee79413866e",
    "deepseek_4_flash_0731_i2x.ckpt":
      "9eaa72400970ab6b699885335ec6847929f2310e011785111afb75fb86d169c3",
    "deepseek_4.1_flash_0910_i2x.ckpt":
      "9f4fd99071f6d84e73c19ebe728eb0dc9b6bc1d54a92bcd605e0b61f92e49bf9",
    "deepseek_4.1_flash_0910_i2x.engram":
      "46a64d7a5d7dfbce0261b378627169ac62a6fa591ce14554dcac055215048c71",
  ]

  private static var specificationMapping: [String: Specification] = {
    var mapping = [String: Specification]()
    for specification in builtinSpecifications {
      mapping[specification.file] = specification
    }
    return mapping
  }()

  public static var overrideMapping: [String: Specification] = [:]

  public static var fallbackMapping: [String: Specification] = [:]

  public static func specificationForModel(_ name: String) -> Specification? {
    if let override = overrideMapping[name] {
      return override
    }
    return specificationMapping[name] ?? fallbackMapping[name]
  }

  /// Folders outside the app that hold models, looked in after Documents/Models. A model in
  /// neither downloads into the first one. These are separate from ModelZoo's, which
  /// draw-things-cli sets for each run in the same process.
  public static var externalUrls = [URL]() {
    didSet {
      #if (os(macOS) || (os(iOS) && targetEnvironment(macCatalyst)))
        guard oldValue != externalUrls else { return }
        for url in oldValue {
          url.stopAccessingSecurityScopedResource()
        }
        for url in externalUrls {
          let _ = url.startAccessingSecurityScopedResource()
        }
      #endif
    }
  }

  public static func filePathForModelDownloaded(_ name: String) -> String {
    let internalFilePath = ModelZoo.internalFilePathForModelDownloaded(name)
    guard let externalUrl = externalUrls.first else {
      return internalFilePath
    }
    let fileManager = FileManager.default
    if fileManager.fileExists(atPath: internalFilePath) {
      return internalFilePath
    }
    for externalUrl in externalUrls {
      let filePath = externalUrl.appendingPathComponent(name).path
      if fileManager.fileExists(atPath: filePath) {
        return filePath
      }
    }
    return externalUrl.appendingPathComponent(name).path
  }

  /// Whether a path resolved earlier is still where the file is looked for, which a change of
  /// `externalUrls` can move.
  public static func isFilePathForModelDownloaded(_ filePath: String) -> Bool {
    return filePathForModelDownloaded(URL(fileURLWithPath: filePath).lastPathComponent) == filePath
  }

  public static func isModelDownloaded(_ name: String, memorizedBy: Set<String>) -> Bool {
    guard !memorizedBy.contains(name) else {
      return true
    }
    let fileManager = FileManager.default
    if fileManager.fileExists(atPath: ModelZoo.internalFilePathForModelDownloaded(name)) {
      return true
    }
    return externalUrls.contains {
      fileManager.fileExists(atPath: $0.appendingPathComponent(name).path)
    }
  }

  /// Selecting a model downloads all of its files; sending to it needs only `required` ones.
  public static func isModelDownloaded(
    _ specification: Specification, required: Bool = false, memorizedBy: Set<String> = []
  ) -> Bool {
    return (required ? specification.requiredFiles : specification.files).allSatisfy {
      isModelDownloaded($0, memorizedBy: memorizedBy)
    }
  }

  public static func humanReadableNameForModel(_ name: String) -> String {
    guard let specification = specificationForModel(name) else { return name }
    return specification.name
  }

  public static func subtitleForModel(_ name: String) -> String {
    guard let specification = specificationForModel(name) else { return "" }
    switch specification.version {
    case .qwen_3_5_4b, .qwen_3_5_9b, .qwen_3_5_27b, .qwen_4_35b_a3b:
      return "Qwen, from Alibaba Group"
    case .deepseek_4_flash, .deepseek_4_1_flash:
      return "DeepSeek AI"
    case .mistral_5_nano:
      return "Mistral AI"
    case .glm_5_3_flash:
      return "Z.ai"
    case .inkling_2_small, .inkling_2_mini:
      return "Thinking Machines Lab"
    }
  }

  public static func isModelDeprecated(_ name: String) -> Bool {
    guard let specification = specificationForModel(name) else { return false }
    return specification.deprecated ?? false
  }

  public static func fileSHA256ForModelDownloaded(_ name: String) -> String? {
    return fileSHA256[name]
  }

  public static func availableFiles(excluding file: String?) -> Set<String> {
    var files = Set<String>()
    for specification in builtinSpecifications {
      guard specification.file != file, LLMZoo.isModelDownloaded(specification.file)
      else { continue }
      files.formUnion(specification.files)
    }
    return files
  }
}
