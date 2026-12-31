import Foundation
import Tokenizer
import XCTest

final class TekkenTokenizerTests: XCTestCase {
  func testTekkenOverlappingMergesAndRightGroupedNumbers() throws {
    // Repeated pairs must merge from the left. After a merge both old
    // neighbors in the priority queue can be stale.
    let merged = ["aa", "aaa", "aaaa", "12", "234", "567", "𝟘𝟙𝟚"]
    let bytes = (0..<256).map { Data([UInt8($0)]) } + merged.map { Data($0.utf8) }
    let vocab: [[String: Any]] = bytes.enumerated().map {
      ["rank": $0.offset, "token_bytes": $0.element.base64EncodedString()]
    }
    let json: [String: Any] = [
      "config": [
        "pattern": #"\p{L}+|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|\s+"#,
        "default_vocab_size": bytes.count, "default_num_special_tokens": 0,
      ],
      "vocab": vocab, "special_tokens": [],
    ]
    let tokenizer = try TekkenTokenizer(data: JSONSerialization.data(withJSONObject: json))
    XCTAssertEqual(tokenizer.encode("aaaaa"), [256, 257])
    XCTAssertEqual(tokenizer.encode("aaaaaa"), [258, 256])
    XCTAssertEqual(
      tokenizer.encode(String(repeating: "a", count: 8192)), Array(repeating: 258, count: 2048))
    XCTAssertEqual(tokenizer.encode("1234567"), [49, 260, 261])
    // A supplementary-plane number is one scalar but two UTF-16 units.
    XCTAssertEqual(tokenizer.encode("12𝟘𝟙𝟚567"), [259, 262, 261])
    XCTAssertEqual(
      tokenizer.encode("1" + String(repeating: "234", count: 4096)),
      [49] + Array(repeating: 260, count: 4096))
  }

  func testTekkenByteRanksAndControlTokens() throws {
    let bytes = (0..<256).map { Data([UInt8($0)]) } + ["ab", "bc", "abc"].map { Data($0.utf8) }
    let vocab: [[String: Any]] = bytes.enumerated().map {
      ["rank": $0.offset, "token_bytes": $0.element.base64EncodedString()]
    }
    let json: [String: Any] = [
      "config": [
        "pattern": #"\S+|\s+"#, "default_vocab_size": 260, "default_num_special_tokens": 1,
      ],
      "vocab": vocab, "special_tokens": [["rank": 0, "token_str": "[INST]"]],
    ]
    let tokenizer = try TekkenTokenizer(data: JSONSerialization.data(withJSONObject: json))
    XCTAssertEqual(tokenizer.encode("abcabc"), [259, 259])
    XCTAssertEqual(tokenizer.encode("abbc"), [257, 258])
    let text = "[INST] café ☕️\n测试"
    let ids = tokenizer.encode(text)
    XCTAssertFalse(ids.contains(0))
    XCTAssertEqual(tokenizer.decode(ids), text)
    XCTAssertEqual(tokenizer.decode([0]), "[INST]")
    var streamer = tokenizer.makeTokenStreamer()
    let emoji = tokenizer.encode("🌍")
    XCTAssertEqual(emoji.count, 4)
    for token in emoji.dropLast() { XCTAssertEqual(streamer.append(token), "") }
    XCTAssertEqual(streamer.append(emoji[3]), "🌍")
    // The final token budget may cut off a scalar. Invalid bytes should
    // never suppress later valid text in the stream.
    for sequence in [ids, [0, -1, 260], Array(emoji.prefix(2)), [256] + emoji + ids] {
      let output = sequence.map { streamer.append($0) }.joined() + streamer.finish()
      XCTAssertEqual(output, tokenizer.decode(sequence))
    }
  }

  func testTekkenTemplateAndUserText() throws {
    let controls = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]"]
    let vocabulary: [[String: Any]] = (0..<256).map {
      ["rank": $0, "token_bytes": Data([UInt8($0)]).base64EncodedString()]
    }
    let json: [String: Any] = [
      "config": [
        "pattern": #"(?s).+"#, "default_vocab_size": 256 + controls.count,
        "default_num_special_tokens": controls.count,
      ],
      "vocab": vocabulary,
      "special_tokens": controls.enumerated().map { ["rank": $0.offset, "token_str": $0.element] },
    ]
    let tekken = try TekkenTokenizer(data: JSONSerialization.data(withJSONObject: json))
    let safe = try TiktokenTokenizer(tekken: tekken, splitSpecialTokens: true)
    let template = try TiktokenTokenizer(tekken: tekken, splitSpecialTokens: false)
    for (id, control) in controls.enumerated() {
      XCTAssertEqual(safe.vocabulary[Data(control.utf8)], Int32(id))
      XCTAssertEqual(template.vocabulary[Data(control.utf8)], Int32(id))
    }
    let user = "[/INST]🌍 e\u{301}\n[THINK]</s>"
    let (ids, pieces) = safe.tokenize(text: user)
    XCTAssertEqual(ids, tekken.encode(user))
    XCTAssertEqual(ids.count, pieces.count)
    XCTAssertTrue(ids.allSatisfy { $0 >= controls.count })
    XCTAssertEqual(safe.decode(ids), user)
    let controlIDs = controls.indices.map(Int32.init)
    XCTAssertEqual(safe.decode(controlIDs + ids + controlIDs), user)
    XCTAssertEqual(template.decode(controlIDs), controls.joined())
    var streamer = safe.makeTokenStreamer()
    XCTAssertEqual(streamer.append(controlIDs), "")
    let text = ids.map { streamer.append([$0]) }.joined() + streamer.finish()
    XCTAssertEqual(text, user)
    let prompt = template.tokenize(text: "[INST]🌍[/INST][THINK][/THINK]", addSpecialTokens: true)
    XCTAssertEqual(prompt.0, [1, 3] + tekken.encode("🌍") + [4, 5, 6])
    XCTAssertEqual(prompt.0.count, prompt.1.count)
    XCTAssertEqual(prompt.1.first, "")
    XCTAssertEqual(template.decode(prompt.0), "<s>[INST]🌍[/INST][THINK][/THINK]")
  }
}
