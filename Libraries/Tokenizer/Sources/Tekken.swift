import Collections
import Foundation

/// Byte-level BPE for a Tekken vocabulary.
///
/// IDs below the special-token count are reserved. Only the chat template inserts them.
public struct TekkenTokenizer {
  private struct File: Decodable {
    struct Config: Decodable {
      let pattern: String
      let default_num_special_tokens: Int
      let default_vocab_size: Int
    }
    struct Token: Decodable {
      let rank: Int
      let token_bytes: Data
    }
    struct Special: Decodable {
      let rank: Int
      let token_str: String
    }
    let config: Config
    let vocab: [Token]
    let special_tokens: [Special]
  }

  public enum Error: Swift.Error { case invalidVocabulary }
  private let pattern: NSRegularExpression
  private let groupNumbersFromRight: Bool
  let ranks: [Data: Int32]
  let decoder: [Int32: Data]
  /// Control-token IDs keyed by the literal markers in the vocabulary.
  public let specialTokens: [String: Int32]
  /// Total number of usable IDs, including special tokens.
  public var vocabularySize: Int { decoder.count }

  /// Loads and validates the default vocabulary from `tekken.json`.
  public init(data: Data) throws {
    let file = try JSONDecoder().decode(File.self, from: data)
    // Tekken v15 splits numbers into triples from the right. The lookahead
    // rescans the rest of a long digit string after every triple. Match a
    // run once, and keep the vocabulary's other alternatives unchanged.
    let triples = #"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|"#
    let expression = file.config.pattern.replacingOccurrences(
      of: triples, with: #"|(\p{N}+)|"#)
    let grouped = try NSRegularExpression(pattern: expression)
    if expression != file.config.pattern && grouped.numberOfCaptureGroups == 1 {
      pattern = grouped
      groupNumbersFromRight = true
    } else {
      pattern = try NSRegularExpression(pattern: file.config.pattern)
      groupNumbersFromRight = false
    }
    let offset = file.config.default_num_special_tokens
    let count = file.config.default_vocab_size
    guard offset >= 0, offset <= file.special_tokens.count, count <= Int32.max,
      count >= offset + 256, count - offset <= file.vocab.count
    else { throw Error.invalidVocabulary }
    var special = [String: Int32]()
    var decoder = [Int32: Data](minimumCapacity: count)
    var ranks = [Data: Int32](minimumCapacity: count - offset)
    for token in file.special_tokens.prefix(offset) {
      guard token.rank == decoder.count, !token.token_str.isEmpty, special[token.token_str] == nil
      else {
        throw Error.invalidVocabulary
      }
      special[token.token_str] = Int32(token.rank)
      decoder[Int32(token.rank)] = Data(token.token_str.utf8)
    }
    for token in file.vocab.prefix(count - offset) {
      let bytes = token.token_bytes
      guard token.rank == decoder.count - offset, !bytes.isEmpty, ranks[bytes] == nil,
        token.rank >= 256 || bytes == Data([UInt8(token.rank)])
      else { throw Error.invalidVocabulary }
      ranks[bytes] = Int32(decoder.count)
      decoder[Int32(decoder.count)] = bytes
    }
    self.ranks = ranks
    self.decoder = decoder
    specialTokens = special
  }

  private struct Merge: Comparable {
    let rank: Int32
    let index: Int

    static func < (lhs: Merge, rhs: Merge) -> Bool {
      // At equal rank, merge the leftmost pair first.
      lhs.rank == rhs.rank ? lhs.index < rhs.index : lhs.rank < rhs.rank
    }
  }

  private func encodePiece(_ bytes: Data, into tokens: inout [Int32]) {
    if let token = ranks[bytes] {
      tokens.append(token)
      return
    }
    // Each piece starts at a byte offset. Link the remaining offsets so a
    // merge changes just its two neighbors, even in very long unbroken text.
    struct Piece {
      var previous: Int
      var end: Int
      var id: Int32
      var merge: Int32 = .max
    }
    let offset = Int32(specialTokens.count)
    var pieces = bytes.enumerated().map {
      Piece(previous: $0.offset - 1, end: $0.offset + 1, id: offset + Int32($0.element))
    }
    var candidates = Heap<Merge>()
    func update(_ index: Int) {
      let next = pieces[index].end
      if next < pieces.count, let rank = ranks[bytes[index..<pieces[next].end]] {
        pieces[index].merge = rank
        candidates.insert(Merge(rank: rank, index: index))
      } else {
        pieces[index].merge = .max
      }
    }
    for i in pieces.indices { update(i) }
    while let candidate = candidates.popMin() {
      let i = candidate.index
      // An earlier merge can invalidate either member of this pair.
      guard pieces[i].merge == candidate.rank else { continue }
      let j = pieces[i].end
      let end = pieces[j].end
      pieces[i].id = candidate.rank
      pieces[i].end = end
      pieces[j].merge = .max
      if end < pieces.count { pieces[end].previous = i }
      if pieces[i].previous >= 0 { update(pieces[i].previous) }
      update(i)
    }
    var i = 0
    while i < pieces.count {
      tokens.append(pieces[i].id)
      i = pieces[i].end
    }
  }

  /// Encodes ordinary text, treating any control markers as literal bytes.
  public func encode(_ text: String) -> [Int32] {
    var tokens = [Int32]()
    let string = text as NSString
    // Only ASCII has identical UTF-16 and UTF-8 offsets. In that case
    // slice the bytes directly without creating an NSString for each word.
    let ascii = text.utf8.count == string.length ? text.utf8 : nil
    pattern.enumerateMatches(in: text, range: NSRange(location: 0, length: string.length)) {
      match, _, _ in
      guard let match else { return }
      if groupNumbersFromRight && match.range.length > 3
        && match.range(at: 1).location != NSNotFound
      {
        let scalars = string.substring(with: match.range).unicodeScalars
        var start = scalars.startIndex
        var count = (scalars.count - 1) % 3 + 1
        while start < scalars.endIndex {
          let end = scalars.index(start, offsetBy: count)
          encodePiece(Data(String(scalars[start..<end]).utf8), into: &tokens)
          start = end
          count = 3
        }
      } else if let ascii {
        let start = ascii.index(ascii.startIndex, offsetBy: match.range.location)
        let end = ascii.index(start, offsetBy: match.range.length)
        encodePiece(Data(ascii[start..<end]), into: &tokens)
      } else {
        encodePiece(Data(string.substring(with: match.range).utf8), into: &tokens)
      }
    }
    return tokens
  }

  /// Decodes the concatenated token bytes as UTF-8, skipping out-of-range IDs.
  public func decode(_ tokens: [Int32]) -> String {
    var data = Data()
    for token in tokens {
      if let bytes = decoder[token] { data.append(bytes) }
    }
    return String(decoding: data, as: UTF8.self)
  }

  /// Streams complete UTF-8 scalars even when a token ends partway through one.
  public func makeTokenStreamer() -> TokenStreamer {
    TokenStreamer(decoder: decoder)
  }

  public struct TokenStreamer {
    private let decoder: [Int32: Data]
    private var pending = Data()

    fileprivate init(decoder: [Int32: Data]) {
      self.decoder = decoder
    }

    /// Returns newly available text, retaining at most three bytes.
    public mutating func append(_ token: Int32) -> String {
      guard let bytes = decoder[token] else { return "" }
      pending.append(bytes)
      // Only the last scalar could continue in the next token. Decode any
      // earlier invalid bytes with the same replacement policy as decode(_:).
      var end = pending.endIndex
      for i in pending.indices.suffix(3).reversed() {
        let byte = pending[i]
        if byte & 0xc0 == 0x80 { continue }
        let length = (~byte).leadingZeroBitCount
        if (2...4).contains(length), end - i < length { end = i }
        break
      }
      let text = String(decoding: pending[..<end], as: UTF8.self)
      pending.removeSubrange(..<end)
      return text
    }

    /// Flushes any unfinished scalar when generation stops.
    public mutating func finish() -> String {
      defer { pending.removeAll(keepingCapacity: true) }
      return String(decoding: pending, as: UTF8.self)
    }
  }
}
