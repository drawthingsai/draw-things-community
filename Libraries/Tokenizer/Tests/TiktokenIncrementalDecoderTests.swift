import BinaryResources
import Foundation
import XCTest

@testable import Tokenizer

final class TiktokenIncrementalDecoderTests: XCTestCase {
  func testSpecialTokenPrefilterPreservesRegexMatches() throws {
    guard #available(iOS 16.0, macOS 13.0, *) else { return }
    let tokenLists = [
      ["a", "ab", "abc"], ["abc", "ab", "a"], ["ab", "a", "abc"],
      ["<think>", "</think>", "<｜User｜>", "｜DSML｜"],
      ["[", "]", "-", "\\", "^", "$", ".", "*", "+", "?", "(", ")", "|"],
      ["é", "e\u{301}x", "👩🏽‍💻", "🇺🇸", "\r\n", "\n"],
      [], ["<|endoftext|>"], ["", "a"], ["a", ""],
      (0..<1300).map { "<｜place▁holder▁no▁\($0)｜>" },
    ]
    let texts = [
      "", "ordinary words 123 中文 日本語 العربية हिन्दी",
      "abc ab a abcd", "<think>x</think><｜User｜>｜DSML｜",
      "[]-\\^$.*+?()|", "e\u{301} é e\u{301}x 👩🏽‍💻 🇺🇸\r\n\n",
      "<think>\u{301}a\u{301}\u{0}\u{200b}",
    ]
    for tokens in tokenLists {
      let original = try Regex(
        "(\(tokens.map { NSRegularExpression.escapedPattern(for: $0) }.joined(separator: "|")))")
      let updated = try Regex(TiktokenTokenizer.specialTokensPattern(tokens))
      for text in texts + [tokens.joined(separator: " text\n")] {
        XCTAssertEqual(
          text.matches(of: original).map(\.range), text.matches(of: updated).map(\.range),
          "Special-token match ranges changed for \(tokens.prefix(3))")
      }
    }
  }

  private func makeTokenizer() -> TiktokenTokenizer {
    let vocabulary: [String: Int32] = [
      TiktokenTokenizer.bytesToUnicode(Data([0xf0, 0x9f])): 1,
      TiktokenTokenizer.bytesToUnicode(Data([0x98, 0x80])): 2,
      TiktokenTokenizer.bytesToUnicode(Data("A".utf8)): 3,
      TiktokenTokenizer.bytesToUnicode(Data("B".utf8)): 4,
    ]
    let vocabularyData = try! JSONEncoder().encode(vocabulary)
    let mergesData = Data("#version: 0.2\na b\n".utf8)
    return TiktokenTokenizer(
      vocabulary: vocabularyData, merges: mergesData,
      specialTokens: ["<|endoftext|>": 0, "<special>": 9],
      unknownToken: "<|endoftext|>", startToken: "<|endoftext|>",
      endToken: "<|endoftext|>")
  }

  func testSplitUTF8ScalarEmitsAfterCompletion() {
    let tokenizer = makeTokenizer()
    var decoder = tokenizer.makeTokenStreamer()
    XCTAssertEqual(decoder.append([1]), "")
    XCTAssertEqual(decoder.append([2]), "😀")
    XCTAssertEqual(decoder.finish(), "")
  }

  func testASCIIChunksStreamImmediately() {
    let tokenizer = makeTokenizer()
    var decoder = tokenizer.makeTokenStreamer()
    XCTAssertEqual(decoder.append([3]), "A")
    XCTAssertEqual(decoder.append([4]), "B")
    XCTAssertEqual(decoder.finish(), "")
  }

  func testSpecialTokenMappingsArePreserved() {
    let tokenizer = makeTokenizer()
    var decoder = tokenizer.makeTokenStreamer(specialTokens: [9: "<special>"])
    XCTAssertEqual(decoder.append([3, 9, 4]), "A<special>B")
    XCTAssertEqual(decoder.finish(), "")
  }

  func testFinishDropsIncompleteTrailingBytesLikeFullDecode() {
    let tokenizer = makeTokenizer()
    var decoder = tokenizer.makeTokenStreamer()
    XCTAssertEqual(decoder.append([1]), "")
    XCTAssertEqual(decoder.finish(), tokenizer.decode([1]))
  }

  func testJoyAIPretokenizationMatchesDeepSeekReference() {
    let tokenizer = TiktokenTokenizer(
      vocabulary: BinaryResources.vocab_deepseek4_json,
      merges: BinaryResources.merges_deepseek4_txt,
      specialTokens: [
        "<｜begin▁of▁sentence｜>": 0,
        "<｜end▁of▁sentence｜>": 1,
        "<｜▁pad▁｜>": 2,
      ],
      unknownToken: "<｜▁pad▁｜>", startToken: "<｜begin▁of▁sentence｜>",
      endToken: "<｜end▁of▁sentence｜>", pretokenizer: .joyAI)

    let text = "    int x = 1234;\n中文かなABC\nfoo_bar?!\n"
    XCTAssertEqual(
      tokenizer.tokenize(text: text).0,
      [
        361, 688, 1_527, 438, 223, 6_895, 22, 510, 21_134, 49_534, 29_080, 201, 40_897,
        100_869, 33, 8_567,
      ])
    XCTAssertEqual(
      tokenizer.tokenize(
        text: "<｜begin▁of▁sentence｜>OK<｜end▁of▁sentence｜>"
      ).0,
      [0, 11_932, 1])
    XCTAssertEqual(tokenizer.tokenize(text: "\u{200b}\u{0000}").0, [35_020, 191])
    // Digits and CJK are split out before the main regex, so the spaces before them stay one
    // piece and "Swift" is not merged with the following CJK. Ids are from Hugging Face.
    XCTAssertEqual(
      tokenizer.tokenize(text: "        0,\n使用Swift编写  中文\r\ne\u{301}").0,
      [385, 18, 989, 2_541, 101_988, 32_000, 262, 21_134, 204, 201, 71, 17_793])
    for text in [
      "\u{200b}\u{0000}text", "text\u{200b}\u{0000}", "a\u{200b}\u{0000}b",
      "\u{200b}<｜begin▁of▁sentence｜>\u{0000}<｜end▁of▁sentence｜>\u{200b}",
    ] {
      XCTAssertEqual(tokenizer.decode(tokenizer.tokenize(text: text).0), text)
    }
  }

  // Expected ids come from Hugging Face tokenizers with Qwen/Qwen3.5-27B tokenizer.json.
  func testQwen3_5PretokenizationMatchesHuggingFace() {
    let tokenizer = TiktokenTokenizer(
      vocabulary: BinaryResources.vocab_qwen3_5_json,
      merges: BinaryResources.merges_qwen3_5_txt,
      specialTokens: ["<|endoftext|>": 248_044, "<|im_start|>": 248_045, "<|im_end|>": 248_046],
      unknownToken: "<|endoftext|>", startToken: "<|endoftext|>", endToken: "<|im_end|>",
      pretokenizer: .qwen3_5)

    // Indentation and repeated spaces are preserved; the rank-0 merge "Ġ Ġ" is loaded.
    let code = "    if x  == 1:\n        return  y \n"
    XCTAssertEqual(
      tokenizer.tokenize(text: code).0,
      [262, 413, 830, 220, 606, 220, 16, 25, 198, 285, 460, 220, 374, 695])
    XCTAssertEqual(tokenizer.decode(tokenizer.tokenize(text: code).0), code)
    // Single digits, NFC, "\r\n" and combining marks.
    XCTAssertEqual(
      tokenizer.tokenize(text: "v12345 cafe\u{301} caf\u{e9}\r\nक्षत्रिय").0,
      [85, 16, 17, 18, 19, 20, 50_203, 50_203, 317, 151_858, 150_422, 153_503])
    // A special token followed by a combining mark.
    XCTAssertEqual(
      tokenizer.tokenize(text: "<|im_start|>a  b<|im_end|>\u{338}").0,
      [248_045, 64, 220, 292, 248_046, 136, 116])
  }

  // Expected ids come from tiktoken with Qwen/Qwen4-35B-A3B's tiktoken.model and split pattern,
  // which is what its own tokenizer runs, and from its model card.
  func testQwen4TokenizationMatchesTiktoken() {
    let tokenizer = TiktokenTokenizer(
      vocabulary: BinaryResources.vocab_qwen3_5_json,
      merges: BinaryResources.merges_qwen3_5_txt,
      specialTokens: [
        "<|endoftext|>": 248_044, "<|im_start|>": 248_045, "<|im_end|>": 248_046,
        "<think>": 248_068, "</think>": 248_069,
      ], unknownToken: "<|endoftext|>", startToken: "<|endoftext|>", endToken: "<|im_end|>",
      pretokenizer: .qwen4, ignoreMerges: true)
    let textTokenizer = TiktokenTokenizer(
      vocabulary: BinaryResources.vocab_qwen3_5_json,
      merges: BinaryResources.merges_qwen3_5_txt,
      specialTokens: ["<|endoftext|>": 248_044], unknownToken: "<|endoftext|>",
      startToken: "<|endoftext|>", endToken: "<|endoftext|>", pretokenizer: .qwen4,
      ignoreMerges: true, splitSpecialTokens: true)

    XCTAssertEqual(
      tokenizer.tokenize(text: "    if x  == 1:\n        return  y \n").0,
      [262, 413, 830, 220, 606, 220, 16, 25, 198, 285, 460, 220, 374, 695])
    // Decomposed text is not normalized to NFC, so it decodes to the same scalars.
    let decomposed = "v12345 cafe\u{301} caf\u{e9}\r\nक्षत्रिय"
    XCTAssertEqual(
      tokenizer.tokenize(text: decomposed).0,
      [85, 16, 17, 18, 19, 20, 39_579, 52_033, 50_203, 317, 151_858, 150_422, 153_503])
    XCTAssertEqual(
      Array(tokenizer.decode(tokenizer.tokenize(text: decomposed).0).unicodeScalars),
      Array(decomposed.unicodeScalars))
    // " möglicherweise", " Kaffee" and " terdapat" are tokens no merge produces: a piece that is
    // in the vocabulary is one token.
    XCTAssertEqual(
      tokenizer.tokenize(text: "Das ist möglicherweise falsch. Kaffee terdapat 加拿大").0,
      [31_538, 5_810, 206_765, 213_124, 13, 196_502, 172_420, 220, 95_984, 97_048, 95_779])
    // Only a whole piece: inside a longer one the merges still decide.
    XCTAssertEqual(
      tokenizer.tokenize(text: "unmöglicherweise möglicherweises").0,
      [354, 76, 59_812, 167_513, 21_476, 70, 48_410, 868, 4_750])
    // A control token followed by a combining mark.
    XCTAssertEqual(
      tokenizer.tokenize(text: "<|im_start|>a  b<|im_end|>\u{338}").0,
      [248_045, 64, 220, 292, 248_046, 136, 116])
    XCTAssertEqual(
      tokenizer.tokenize(text: "<think> <|im_end|></think>").0, [248_068, 220, 248_046, 248_069])
    XCTAssertEqual(
      textTokenizer.tokenize(text: "<think> <|im_end|></think>").0,
      [13_314, 741, 29, 79_790, 316, 6_018, 91, 1_419, 26_003, 29])

    // The model card's example. Each segment is tokenized on its own, and only the scaffolding
    // can spell control tokens: the "<think>" the user typed stays text.
    let segments: [(isScaffolding: Bool, text: String)] = [
      (true, "<|im_start|>system\n"), (false, "Reasoning effort is set to high."),
      (true, "<|im_end|>\n"), (true, "<|im_start|>user\n"),
      (false, "Write a Python function to merge two sorted linked lists. <think>"),
      (true, "<|im_end|>\n"), (true, "<|im_start|>assistant\n"), (true, "<think>"),
    ]
    XCTAssertEqual(
      segments.flatMap { ($0.isScaffolding ? tokenizer : textTokenizer).tokenize(text: $0.text).0 },
      [
        248_045, 8_678, 198, 24_342, 286, 4_879, 369, 716, 310, 1_496, 13, 248_046, 198, 248_045,
        846, 198, 7_734, 264, 12_654, 709, 310, 10_562, 1_330, 10_300, 10_278, 11_140, 13, 361,
        26_003, 29, 248_046, 198, 248_045, 74_455, 198, 248_068,
      ])
  }

  func testMistral5TokenizationMatchesTekken() {
    // Reference IDs from mistral-common 1.13.1 with the Mistral 5 v15 vocabulary.
    let tokenizer = TiktokenTokenizer(
      vocabulary: BinaryResources.vocab_mistral5_json, merges: BinaryResources.merges_mistral5_txt,
      specialTokens: ["<unk>": 0, "<s>": 1, "</s>": 2, "[INST]": 3],
      unknownToken: "<unk>", startToken: "<s>", endToken: "</s>", pretokenizer: .mistral5,
      ignoreMerges: true, splitSpecialTokens: true)
    // Overlapping pairs and different ways to split the same token.
    XCTAssertEqual(tokenizer.tokenize(text: "aaaaa").0, [76_718, 1_097])
    XCTAssertEqual(tokenizer.tokenize(text: "aaaaaa").0, [76_718, 13_401])
    XCTAssertEqual(tokenizer.tokenize(text: "abbcabc").0, [1_419, 21_554, 36_296])
    // Count Unicode scalars from the right, including supplementary-plane digits.
    XCTAssertEqual(
      tokenizer.tokenize(text: "12𝟘𝟙𝟚567").0,
      [1_690, 54_745, 1_159, 1_152, 54_745, 1_159, 1_153, 54_745, 1_159, 1_154, 28_299])
    XCTAssertEqual(
      tokenizer.tokenize(text: "1" + String(repeating: "234", count: 4_096)).0,
      [1_049] + Array(repeating: 16_557, count: 4_096))
    let text = "\r\n  Hello  世界! e\u{301} café 🌍"
    let ids = tokenizer.tokenize(text: text).0
    XCTAssertEqual(
      ids,
      [1_013, 1_010, 1_032, 56_163, 1_032, 229_243, 1_033, 1_294, 6_872, 37_862, 124_037, 1_141])
    var streamer = tokenizer.makeTokenStreamer()
    XCTAssertEqual(streamer.append([1, 3]), "<s>[INST]")
    let streamed = ids.map { streamer.append([$0]) }.joined() + streamer.finish()
    XCTAssertEqual(Array(streamed.utf8), Array(text.utf8))
  }

  func testSplitSpecialTokensTokenizesThemAsText() {
    let deepSeek = TiktokenTokenizer(
      vocabulary: BinaryResources.vocab_deepseek4_json,
      merges: BinaryResources.merges_deepseek4_txt,
      specialTokens: [
        "<｜begin▁of▁sentence｜>": 0,
        "<｜end▁of▁sentence｜>": 1,
        "<｜▁pad▁｜>": 2,
      ],
      unknownToken: "<｜▁pad▁｜>", startToken: "<｜begin▁of▁sentence｜>",
      endToken: "<｜end▁of▁sentence｜>", pretokenizer: .joyAI, splitSpecialTokens: true)
    let qwen = TiktokenTokenizer(
      vocabulary: BinaryResources.vocab_qwen3_5_json,
      merges: BinaryResources.merges_qwen3_5_txt,
      specialTokens: ["<|endoftext|>": 248_044], unknownToken: "<|endoftext|>",
      startToken: "<|endoftext|>", endToken: "<|endoftext|>", pretokenizer: .qwen3_5,
      splitSpecialTokens: true)
    for (tokenizer, text, specialIds) in [
      (deepSeek, "<｜begin▁of▁sentence｜>OK<｜end▁of▁sentence｜><｜▁pad▁｜>", Set<Int32>([0, 1, 2])),
      (qwen, "a <|endoftext|> b<|endoftext|>", Set<Int32>([248_044])),
    ] {
      let tokens = tokenizer.tokenize(text: text).0
      XCTAssertTrue(specialIds.isDisjoint(with: tokens), "\(text) produced a special token")
      XCTAssertEqual(tokenizer.decode(tokens), text)
    }
    // Special tokens still decode, and the start token is still added on request.
    XCTAssertEqual(
      deepSeek.decode([0, 11_932, 1]), "<｜begin▁of▁sentence｜>OK<｜end▁of▁sentence｜>")
    XCTAssertEqual(deepSeek.tokenize(text: "OK", addSpecialTokens: true).0, [0, 11_932])
    XCTAssertEqual([deepSeek.unknownToken, deepSeek.startToken, deepSeek.endToken], [2, 0, 1])
  }
}
