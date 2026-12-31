import Foundation

public enum LLMVersion: String, Codable, Hashable {
  public enum Minor: String, Codable, Hashable {
    case _0731 = "0731"
    case _0910 = "0910"
    case _1017 = "1017"
    case _1214 = "1214"
  }

  case qwen_3_5_4b = "qwen_3.5_4b"
  case qwen_3_5_9b = "qwen_3.5_9b"
  case qwen_3_5_27b = "qwen_3.5_27b"
  case qwen_4_35b_a3b = "qwen_4_35b_a3b"
  case deepseek_4_1_flash = "deepseek_4.1_flash"
  case deepseek_4_flash = "deepseek_4_flash"
  case mistral_5_nano = "mistral_5_nano"
  case glm_5_3_flash = "glm_5.3_flash"
  case inkling_2_small = "inkling_2_small"
  case inkling_2_mini = "inkling_2_mini"
}
