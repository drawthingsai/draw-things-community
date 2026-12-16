import DataModels
import Foundation
import ModelZoo
import ScriptDataModels

extension ConfigurationZoo {
  public static func modelPrefix(for model: String) -> String {
    let file = (model as NSString).deletingPathExtension
    guard !file.isEmpty else { return "" }
    var components = file.components(separatedBy: "_")
    while let last = components.last,
      ["f16", "svd", "q5p", "q6p", "q8p", "i5x", "i6x", "i8x", "bf16"].contains(last)
    {
      components.removeLast()
    }
    return components.joined(separator: "_")
  }

  private static func matchWithLoRAs(
    configurations: [ConfigurationZoo.Specification], _ loras: Set<String>,
    first: (ConfigurationZoo.Specification) -> Bool,
    second: ((ConfigurationZoo.Specification) -> Bool)? = nil
  ) -> ConfigurationZoo.Specification? {
    guard !loras.isEmpty else {
      guard let second = second else {
        return configurations.first(where: first)
      }
      return configurations.first(where: first) ?? configurations.first(where: second)
    }
    guard let second = second else {
      return configurations.first {
        let isFirst = first($0)
        guard isFirst else { return false }
        guard let configLoras = $0.configuration["loras"] as? [[String: Any]] else { return false }
        return loras.isSubset(
          of: configLoras.compactMap {
            $0["file"] as? String
          })
      } ?? configurations.first(where: first)
    }
    return configurations.first {
      let isFirst = first($0)
      guard isFirst else { return false }
      guard let configLoras = $0.configuration["loras"] as? [[String: Any]] else { return false }
      return loras.isSubset(
        of: configLoras.compactMap {
          $0["file"] as? String
        })
    } ?? configurations.first {
      let isFirst = second($0)
      guard isFirst else { return false }
      guard let configLoras = $0.configuration["loras"] as? [[String: Any]] else { return false }
      return loras.isSubset(
        of: configLoras.compactMap {
          $0["file"] as? String
        })
    } ?? configurations.first(where: first) ?? configurations.first(where: second)
  }

  public static func findRecommendedSettings(
    _ oldConfiguration: GenerationConfiguration
  ) -> ConfigurationZoo.Specification? {
    guard let model = oldConfiguration.model else { return nil }
    let version = ModelZoo.versionForModel(model)
    let prefix = modelPrefix(for: model)
    let loras = Set(oldConfiguration.loras.compactMap { $0.file })
    var bestMatch = matchWithLoRAs(
      configurations: ConfigurationZoo.community, loras,
      first: {
        ($0.configuration["model"] as? String) == model
      },
      second: {
        guard let model = $0.configuration["model"] as? String, !prefix.isEmpty else {
          return false
        }
        return Self.modelPrefix(for: model) == prefix
      })
    if bestMatch == nil {
      bestMatch = Self.matchWithLoRAs(configurations: ConfigurationZoo.community, loras) {
        guard let model = $0.configuration["model"] as? String, !prefix.isEmpty else {
          return false
        }
        let configPrefix = Self.modelPrefix(for: model)
        return !configPrefix.isEmpty && prefix.hasPrefix("\(configPrefix)_")
      }
    }
    if bestMatch == nil {
      bestMatch = Self.matchWithLoRAs(configurations: ConfigurationZoo.community, loras) {
        $0.version == version
      }
    }
    return bestMatch
  }
}

extension GenerationConfiguration {
  public func applyingRecommendedSettings(_ settings: [String: Any]) -> GenerationConfiguration? {
    let base = JSGenerationConfiguration(configuration: .default)
    base.width = UInt32(startWidth) * 64
    base.height = UInt32(startHeight) * 64
    base.seed = Int64(seed)
    guard let encoded = try? JSONEncoder().encode(base),
      var values = try? JSONSerialization.jsonObject(with: encoded) as? [String: Any]
    else { return nil }
    values.merge(settings) { _, recommended in recommended }
    // Recommendations may name another quantization of the selected model.
    values["model"] = model
    guard JSONSerialization.isValidJSONObject(values),
      let data = try? JSONSerialization.data(withJSONObject: values),
      let configuration = try? JSONDecoder().decode(JSGenerationConfiguration.self, from: data),
      SamplerType(rawValue: configuration.sampler) != nil,
      SeedMode(rawValue: configuration.seedMode) != nil,
      configuration.seed <= Int64(UInt32.max),
      [
        configuration.width, configuration.height, configuration.hiresFixWidth,
        configuration.hiresFixHeight, configuration.decodingTileWidth,
        configuration.decodingTileHeight,
        configuration.decodingTileOverlap, configuration.diffusionTileWidth,
        configuration.diffusionTileHeight, configuration.diffusionTileOverlap,
      ].allSatisfy({ UInt16(exactly: $0 / 64) != nil })
    else { return nil }
    return configuration.createGenerationConfiguration()
  }
}
