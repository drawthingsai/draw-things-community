import Foundation
import NNC

#if canImport(SQLite3)
  import SQLite3
#else
  import _SQLite3Shims
#endif

/// Qwen4-35B-A3B text decoder: ten blocks of three Gated DeltaNet layers and one Qwen Sparse
/// Attention (QSA) layer, a softmax-routed MoE with a sigmoid-gated shared expert in every layer,
/// four gated hyper-connection streams, and a hashed n-gram per-layer embedding (PLE) added to the
/// streams before layer 1.
public struct Qwen4ModelConfiguration: Codable, Sendable {
  public var vocabularySize = 248_320
  public var hiddenSize = 2_048
  public var layers = 40
  public var hcCount = 4
  public var hcLowRank = 256
  public var normEpsilon: Float = 1e-6
  public var linearKeyHeads = 16
  public var linearValueHeads = 32
  public var linearHeadDim = 128
  public var linearConvKernel = 4
  public var attentionHeads = 16
  public var keyValueHeads = 2
  public var headDim = 256
  public var rotaryDim = 64
  public var ropeTheta: Double = 10_000_000
  /// Rotary pairs of the temporal, height and width positions, interleaved (Qwen4RotaryEmbedding).
  public var mropeSection = [11, 11, 10]
  public var indexerHeads = 4
  public var indexerHeadDim = 128
  public var indexerBudget = 2_048
  public var indexerPool = 4
  public var expertCount = 256
  public var routedExperts = 8
  public var expertIntermediateSize = 512
  public var sharedIntermediateSize = 512
  /// A layer with fewer slots than experts streams its routed weights through MoEWeightStreaming.
  public var expertResidentSlots = Array(repeating: 256, count: 40)
  /// The decoder layer the PLE output joins, before its hyper-connection (`ple_layer_ids` [2] - 1).
  public var pleLayer = 1
  public var pleConvKernel = 4
  public var ngramSize = 3
  public var headsPerNgram = 8
  public var ngramVocabularyBase = 10_000_000
  public var ngramVocabularyDivisor = 512
  public var ngramSeed: UInt64 = 1_234
  public var eosTokenID: Int32 = 248_044

  public init() {}

  public static let qwen4_35BA3B = Qwen4ModelConfiguration()

  public var linearKeyDim: Int { linearKeyHeads * linearHeadDim }
  public var linearValueDim: Int { linearValueHeads * linearHeadDim }
  public var linearConvDim: Int { 2 * linearKeyDim + linearValueDim }
  public var hcHiddenSize: Int { hcCount * hiddenSize }
  /// Groups each query selects beyond its own incomplete one.
  public var indexerGroups: Int { indexerBudget / indexerPool }
  public var ngramHeads: Int { (ngramSize - 1) * headsPerNgram }
  public var pleEmbeddingSize: Int { ngramHeads * ngramHeadDim }
  public var ngramHeadDim: Int { 128 }
  /// A table row: `ngramHeadDim` E4M3 bytes, then an E8M0 scale for every 32 of them.
  public var ngramRowBytes: Int { ngramHeadDim + ngramHeadDim / 32 }
  /// The dilated PLE convolution as a causal one: taps `0, dilation, ...` of this many.
  public var pleConvTaps: Int { (pleConvKernel - 1) * ngramSize + 1 }

  /// Three Gated DeltaNet layers precede each QSA layer.
  public func isLinearAttentionLayer(_ layerIndex: Int) -> Bool {
    precondition(layerIndex >= 0 && layerIndex < layers)
    return layerIndex % 4 != 3
  }

  public func isStreamingLayer(_ layerIndex: Int) -> Bool {
    expertResidentSlots[layerIndex] < expertCount
  }

  /// The model inputs of one layer, after the shared ones (Qwen4CausalLM).
  public func layerInputCount(_ layerIndex: Int) -> Int {
    (layerIndex == pleLayer ? 2 : 0) + (isLinearAttentionLayer(layerIndex) ? 4 : 3)
  }
}

/// Keep the shared expert resident. Its projections follow the routed weights in the
/// fused operators' parameter lists, under the same `.mlp.experts` prefix.
public func Qwen4ResidentMappingSize(
  checkpoint filePath: String, configuration: Qwen4ModelConfiguration
) -> Int {
  guard (0..<configuration.layers).contains(where: { configuration.isStreamingLayer($0) }) else {
    return 0
  }
  var database: OpaquePointer?
  defer { sqlite3_close(database) }
  var trailer: OpaquePointer?
  defer { sqlite3_finalize(trailer) }
  var statement: OpaquePointer?
  defer { sqlite3_finalize(statement) }
  guard sqlite3_open_v2(filePath, &database, SQLITE_OPEN_READONLY, nil) == SQLITE_OK,
    sqlite3_prepare_v2(database, "PRAGMA user_version", -1, &trailer, nil) == SQLITE_OK,
    sqlite3_step(trailer) == SQLITE_ROW,
    sqlite3_prepare_v2(database, "SELECT name, type, data FROM tensors", -1, &statement, nil)
      == SQLITE_OK
  else { return 1 }
  let trailerOffset = Int(UInt32(truncatingIfNeeded: sqlite3_column_int64(trailer, 0)))
  var end = 0
  while sqlite3_step(statement) == SQLITE_ROW {
    guard let name = sqlite3_column_text(statement, 0).map({ String(cString: $0) }),
      name.hasPrefix("__text_model__["),
      (sqlite3_column_int64(statement, 1) >> 32) & 0x1000_0000 != 0,
      let data = sqlite3_column_blob(statement, 2)
    else { continue }
    if name.hasSuffix(".mlp.experts-0-0]") || name.hasSuffix(".mlp.experts-0-1]")
      || name.hasSuffix(".mlp.experts.down_proj-0-0]"),
      let layer = name.components(separatedBy: "layers.").last?.components(separatedBy: ".").first
        .flatMap(Int.init), (0..<configuration.layers).contains(layer),
      configuration.isStreamingLayer(layer)
    {
      continue
    }
    // Codecs with a block size lead with it, in a word of its own.
    let bytes = Int(sqlite3_column_bytes(statement, 2))
    guard bytes == 16 || bytes == 24 else { return 1 }
    let offset = data.loadUnaligned(fromByteOffset: bytes - 16, as: UInt64.self)
    let length = data.loadUnaligned(fromByteOffset: bytes - 8, as: UInt64.self)
    end = max(end, trailerOffset + Int(offset) + Int(length))
  }
  // On Metal a tensor's buffer takes up whole pages, however short its stored bytes are, and
  // has to fit inside the mapping. Elsewhere the limit is ignored.
  let pageSize = Int(getpagesize())
  return (end + pageSize - 1) & -pageSize
}

/// Qwen4-35B-A3B's vision tower: Qwen3.5 27B's (no DeepStack), merging into 2,048-wide rows.
extension Qwen3_5VisionConfiguration {
  public static let qwen4_35BA3B = Qwen3_5VisionConfiguration(
    hiddenSize: 1_152, intermediateSize: 4_304, outputHiddenSize: 2_048, layers: 27, heads: 16,
    patchSize: 16, temporalPatchSize: 2, spatialMergeSize: 2, positionEmbeddings: 2_304,
    layerNormEpsilon: 1e-6)
}

/// The rotary table `[1, positions, 1, width]` for s4nnc's cmul: the first `rotaryDim / 2` pairs
/// rotate by Qwen4's interleaved M-RoPE (pair `k` by the height position when `k % 3 == 1`, the
/// width one when `k % 3 == 2`, within their `mropeSection`, else the temporal one; text has the
/// three equal, images Qwen3_5MakeMultimodalPositionIDs'), the rest are `(1, 0)`. The converter
/// interleaves each head's first `rotaryDim` rows from rotate-half order into these pairs.
/// Attention reads it at `headDim`, the indexer at `indexerHeadDim`, and pooled indexer keys at
/// the positions of their groups' first tokens.
public func Qwen4RotaryEmbedding<FloatType: TensorNumeric & BinaryFloatingPoint>(
  _ dataType: FloatType.Type, positions: [Int], width: Int,
  configuration: Qwen4ModelConfiguration = .qwen4_35BA3B
) -> Tensor<FloatType> {
  Qwen4RotaryEmbedding(
    dataType,
    positions: Qwen3_5MultimodalPositionIDs(
      temporal: positions, height: positions, width: positions, ropeDelta: 0),
    width: width, configuration: configuration)
}

public func Qwen4RotaryEmbedding<FloatType: TensorNumeric & BinaryFloatingPoint>(
  _ dataType: FloatType.Type, positions: Qwen3_5MultimodalPositionIDs, width: Int,
  configuration: Qwen4ModelConfiguration = .qwen4_35BA3B
) -> Tensor<FloatType> {
  let pairs = configuration.rotaryDim / 2
  let count = positions.temporal.count
  precondition(positions.height.count == count && positions.width.count == count)
  var rotary = Tensor<FloatType>(
    Array(repeating: FloatType.zero, count: count * width), .CPU, .NHWC(1, count, 1, width))
  for i in 0..<count {
    for k in 0..<pairs {
      let position: Int
      if k % 3 == 1 && k < configuration.mropeSection[1] * 3 {
        position = positions.height[i]
      } else if k % 3 == 2 && k < configuration.mropeSection[2] * 3 {
        position = positions.width[i]
      } else {
        position = positions.temporal[i]
      }
      let theta =
        Double(position)
        / pow(configuration.ropeTheta, Double(2 * k) / Double(configuration.rotaryDim))
      rotary[0, i, 0, k * 2] = FloatType(cos(theta))
      rotary[0, i, 0, k * 2 + 1] = FloatType(sin(theta))
    }
    for k in pairs..<(width / 2) {
      rotary[0, i, 0, k * 2] = 1
    }
  }
  return rotary
}

/// RMSNorm over each `hiddenSize` group of `[T, groups, hiddenSize]` FP32 rows, with a weight for
/// every group and channel `[1, groups, hiddenSize]` (stored as Qwen4's `1 + w`). RMSNorm's own
/// weight spans only the axis it normalizes, `[1, 1, hiddenSize]`, which the groups would share.
private func Qwen4GroupedRMSNorm(
  name: String, x: Model.IO, groups: Int, configuration: Qwen4ModelConfiguration
) -> Model.IO {
  let weight = Parameter<Float>(.GPU(0), .HWC(1, groups, configuration.hiddenSize), name: name)
  return RMSNorm(epsilon: configuration.normEpsilon, axis: [2], elementwiseAffine: false)(x)
    .* weight
}

/// The gated residual before a sublayer (ccv's GATED_RESIDUAL). Input: FP32 streams
/// `[T, hc * hidden]`, and with `block` the previous sublayer's output `[T, hidden]` and its write
/// gate `[T, hc]`, which first joins every stream at twice its gate (Qwen4UpdatedStreams). The
/// normalized streams, weighted per channel by `sigmoid(up(silu(down(n) / hc)))`, average into the
/// sublayer input `[T, hidden]` in `outputDataType`. With `hasWriteGate`, it also returns the write
/// gate `sigmoid(writeGate(n) / hc)` `[T, hc]` and, with `block`, the updated FP32 streams; the
/// final mixer (no `hasWriteGate`) returns only the input. The converter folds the `1 / hc` into
/// the down and write-gate rows.
private func Qwen4GatedResidual<FloatType: TensorNumeric>(
  _ dataType: FloatType.Type, prefix: String, streams: Model.IO,
  block: (output: Model.IO, writeGate: Model.IO)?, hasWriteGate: Bool, outputDataType: DataType,
  configuration: Qwen4ModelConfiguration
) -> (input: Model.IO, writeGate: Model.IO?, updatedStreams: Model.IO?) {
  precondition(hasWriteGate || block != nil)
  let gatedResidual = GatedResidual(
    count: configuration.hcCount, rank: configuration.hcLowRank,
    epsilon: configuration.normEpsilon, scale: 2, hasWriteGate: hasWriteGate,
    hasUpdate: block != nil, dataType: FloatType.dataType, outputDataType: outputDataType,
    name: prefix)
  guard let block else {
    let (input, writeGate) = gatedResidual(streams: streams)
    return (input, writeGate, nil)
  }
  guard hasWriteGate else {
    // Nothing reads the final mixer's updated streams, and an output that is indexed but not read
    // fails the build, so this takes the first output of the plain call.
    return (gatedResidual(streams, block.output, block.writeGate)[0], nil, nil)
  }
  let (input, writeGate, updatedStreams) = gatedResidual(
    streams: streams, block: block.output, writeGate: block.writeGate)
  return (input, writeGate, updatedStreams)
}

/// Adds a sublayer output `[T, hidden]` to every stream `[T, hc * hidden]` at twice its write
/// gate: GatedResidual does this for the next sublayer, so only streams read on their own (the
/// PLE's input, the probe's residuals) need it.
private func Qwen4UpdatedStreams(
  streams: Model.IO, block: Model.IO, writeGate: Model.IO, tokenLength: Int,
  configuration: Qwen4ModelConfiguration
) -> Model.IO {
  streams
    + Functional.mul(
      left: block.to(.Float32).reshaped([tokenLength, 1, configuration.hiddenSize]),
      right: writeGate.reshaped([tokenLength, configuration.hcCount, 1]), scalar: 2
    ).reshaped([tokenLength, configuration.hcHiddenSize])
}

/// Gated DeltaNet. Inputs: hidden `[T, hidden]`, the causal convolution state
/// `[1, kernel - 1, 1, convDim]` and the FP32 recurrent state `[1, valueHeads, headDim (value),
/// headDim (key)]`, then the buffers the next states go to, of the same shapes. Each key head serves
/// two consecutive value heads.
public func Qwen4LinearAttention(
  prefix: String, x: Model.IO, convState: Model.IO, recurrentState: Model.IO,
  convStateNext: Model.IO, recurrentStateNext: Model.IO, tokenLength: Int,
  stateCheckpointCount: Int = 0,
  configuration: Qwen4ModelConfiguration = .qwen4_35BA3B
) -> Model.IO {
  let keyHeads = configuration.linearKeyHeads
  let valueHeads = configuration.linearValueHeads
  let headDim = configuration.linearHeadDim
  let convDim = configuration.linearConvDim
  let valueDim = configuration.linearValueDim
  let kernel = configuration.linearConvKernel
  // One GEMM projects each token to [qkv | z | a | b].
  let width = convDim + valueDim + 2 * valueHeads
  let projected = Dense(count: width, noBias: true, name: "\(prefix).in_proj")(x)
  let conv = CausalConvolution(
    kernelSize: kernel, silu: true, stateCheckpointCount: stateCheckpointCount,
    name: "\(prefix).conv1d")(
      projected.reshaped([tokenLength, convDim], offset: [0, 0], strides: [width, 1]),
      previousRows: convState)
  // A move writes into an input only through a view of it.
  let convWrite = conv.nextRows.moved(
    to: convStateNext.reshaped(.NHWC(1, kernel - 1 + stateCheckpointCount, 1, convDim)))
  func split(_ headOffset: Int, heads: Int) -> Model.IO {
    conv.output.reshaped(
      [1, tokenLength, heads, headDim], offset: [0, 0, headOffset, 0],
      strides: [tokenLength * convDim, convDim, headDim, 1])
  }
  // GatedDelta's softplus gate takes the log decay g = -exp(A_log) * softplus(a + dt_bias) in FP32
  // from the raw a; the checkpoint stores A = exp(A_log).
  let a = projected.reshaped(
    [1, tokenLength, valueHeads], offset: [0, 0, convDim + valueDim],
    strides: [tokenLength * width, width, 1])
  let dtBias = Parameter<Float>(.GPU(0), .C(valueHeads), name: "\(prefix).dt_bias")
  let decayScale = Parameter<Float>(.GPU(0), .C(valueHeads), name: "\(prefix).A")
  let beta = projected.reshaped(
    [1, tokenLength, valueHeads], offset: [0, 0, convDim + valueDim + valueHeads],
    strides: [tokenLength * width, width, 1])
  let recurrent = GatedDelta(
    logDecay: true, stateCheckpointCount: stateCheckpointCount, queryKeyL2Norm: true,
    queryScale: 1 / Float(headDim).squareRoot(), sigmoidBeta: true, softplusGate: true,
    name: "\(prefix).gated_delta")(
      queries: split(0, heads: keyHeads), keys: split(keyHeads, heads: keyHeads),
      values: split(2 * keyHeads, heads: valueHeads), gate: a, beta: beta,
      state: recurrentState, gateBias: dtBias, gateScale: decayScale)
  let stateWrite = recurrent.state.moved(
    to: recurrentStateNext.reshaped(
      .NHWC(1, (stateCheckpointCount + 1) * valueHeads, headDim, headDim)))
  // The reference gated norm normalizes in FP32 and gates with sigmoid (output_gate_type).
  let gated = RMSNormGated(
    epsilon: configuration.normEpsilon, axis: [2], sigmoid: true, name: "\(prefix).norm")(
      recurrent.output.reshaped([tokenLength, valueHeads, headDim]),
      projected.reshaped(
        [tokenLength, valueHeads, headDim], offset: [0, convDim / headDim, 0],
        strides: [width, headDim, 1]))
  let out = Dense(count: configuration.hiddenSize, noBias: true, name: "\(prefix).out_proj")(
    gated.reshaped([tokenLength, valueDim]))
  out.add(dependencies: [convWrite, stateWrite])
  return out
}

/// The QSA indexer. Writes this chunk's raw indexer keys into the indexer cache, pools the
/// 4-token groups the chunk completes (mean, k_layernorm, then RoPE at the group's first token)
/// into the pooled cache `[maximum groups, indexerHeadDim]`, and selects up to `indexerGroups`
/// groups per query among its complete ones by `sum_h relu(q_h . k) / sqrt(indexerHeadDim)`.
/// With no more complete groups than that, every one is selected. Returns group ids `[T, kth]`
/// ascending, padded with -1. `query` `[1, T, indexerHeads, indexerHeadDim]` and `key`
/// `[1, T, 1, indexerHeadDim]` are the projections, unnormalized.
private func Qwen4Indexer<FloatType: TensorNumeric>(
  _ dataType: FloatType.Type, prefix: String, query: Model.IO, key: Model.IO,
  indexerRotary: Model.IO,
  poolRotary: Model.IO, headWeights: Model.IO, indexerCache: Model.IO, pooledCache: Model.IO,
  tokenLength: Int, cachedTokenLength: Int, configuration: Qwen4ModelConfiguration
) -> Model.IO {
  let heads = configuration.indexerHeads
  let dim = configuration.indexerHeadDim
  let pool = configuration.indexerPool
  let totalTokenLength = cachedTokenLength + tokenLength
  let pools = totalTokenLength / pool
  // A group only reads its own rows, so groups complete before this chunk stay as they are.
  let firstPool = cachedTokenLength / pool
  let newPools = pools - firstPool
  let query = RMSNormCmul(
    epsilon: configuration.normEpsilon, axis: [3], name: "\(prefix).q_layernorm")(
      query, indexerRotary)
  let cacheWrite = key.moved(
    to: indexerCache.reshaped(
      .NHWC(1, tokenLength, 1, dim), offset: [0, cachedTokenLength, 0, 0],
      strides: [totalTokenLength * dim, dim, dim, 1]),
    flags: [.disableOpt])
  // Keep one graph for every chunk: with no group to complete, the same ops run on zero-sized
  // tensors.
  let keys = indexerCache.reshaped(
    [newPools * pool, dim], offset: [firstPool * pool, 0], strides: [dim, 1]
  ).contiguous().reshaped([newPools, pool, dim])
  keys.add(dependencies: [cacheWrite])
  // The reference averages in FP32 and normalizes the average in the activation type.
  let pooledWrite = RMSNormCmul(
    epsilon: configuration.normEpsilon, axis: [3], name: "\(prefix).k_layernorm")(
      keys.to(.Float32).reduced(.mean, axis: [1]).to(FloatType.dataType)
        .reshaped(newPools > 0 ? [1, newPools, 1, dim] : [0], format: .NHWC), poolRotary
    ).reshaped([newPools, dim], format: .NHWC).moved(
      to: pooledCache.reshaped(
        [newPools, dim], offset: [firstPool, 0], strides: [dim, 1], format: .NHWC),
      flags: [.disableOpt])
  let pooledKeys = pooledCache.reshaped([pools, dim], offset: [0, 0], strides: [dim, 1])
  pooledKeys.add(dependencies: [pooledWrite])
  return ScaledDotProductArgPartition(
    kth: max(1, min(configuration.indexerGroups, pools)),
    scale: 1 / Float(dim).squareRoot(), isCausal: true, compressionRatio: pool,
    queryOffset: cachedTokenLength, sortIndices: true)(
      query.reshaped([tokenLength, heads, dim]), pooledKeys, headWeights)
}

/// Qwen Sparse Attention: gated grouped-query attention over the indexer's selected 4-token groups
/// plus the query's own incomplete group. Inputs: hidden `[T, hidden]`, the rotary tables, the
/// indexer's unit head weights `[T, indexerHeads]`, then the cache, bound as exactly
/// `[1, cachedTokenLength + T, keyValueHeads, 2 * headDim]`, the indexer cache bound as
/// `[1, cachedTokenLength + T, 1, indexerHeadDim]`, and the pooled cache. This call writes the
/// caches' last T rows and the groups it completes.
///
/// A cache row holds every key-value head's `[key | value]`, and ccv's sparse indexed attention
/// reads the keys and values as two views of those rows, every query head of a group from its
/// key-value head.
public func Qwen4Attention<FloatType: TensorNumeric>(
  _ dataType: FloatType.Type, prefix: String, x: Model.IO, rotary: Model.IO,
  indexerRotary: Model.IO, poolRotary: Model.IO, headWeights: Model.IO, cache: Model.IO,
  indexerCache: Model.IO, pooledCache: Model.IO, tokenLength: Int, cachedTokenLength: Int,
  configuration: Qwen4ModelConfiguration = .qwen4_35BA3B
) -> Model.IO {
  let heads = configuration.attentionHeads
  let keyValueHeads = configuration.keyValueHeads
  let headDim = configuration.headDim
  let totalTokenLength = cachedTokenLength + tokenLength
  // One GEMM projects each token to [query | gate | key | value | indexer query | indexer key].
  // Every view below comes from it directly: ccv does not compose a view's offsets with its
  // source's.
  let queryWidth = heads * headDim
  let keyValueWidth = keyValueHeads * headDim
  let indexerDim = configuration.indexerHeadDim
  let indexerQueryWidth = configuration.indexerHeads * indexerDim
  let width = 2 * queryWidth + 2 * keyValueWidth + indexerQueryWidth + indexerDim
  let projected = Dense(count: width, noBias: true, name: "\(prefix).in_proj")(x)
  func headRows(_ offset: Int, count: Int, dim: Int) -> Model.IO {
    projected.reshaped(
      [1, tokenLength, count, dim], offset: [0, 0, offset / dim, 0],
      strides: [tokenLength * width, width, dim, 1])
  }
  let query = RMSNormCmul(epsilon: configuration.normEpsilon, axis: [3], name: "\(prefix).q_norm")(
    headRows(0, count: heads, dim: headDim), rotary)
  let gate = projected.reshaped(
    [tokenLength, queryWidth], offset: [0, queryWidth], strides: [width, 1])
  let key = RMSNormCmul(epsilon: configuration.normEpsilon, axis: [3], name: "\(prefix).k_norm")(
    headRows(2 * queryWidth, count: keyValueHeads, dim: headDim), rotary)
  let valueOffset = 2 * queryWidth + keyValueWidth
  let indexerOffset = valueOffset + keyValueWidth
  let indices = Qwen4Indexer(
    dataType, prefix: "\(prefix).indexer",
    query: headRows(indexerOffset, count: configuration.indexerHeads, dim: indexerDim),
    key: headRows(indexerOffset + indexerQueryWidth, count: 1, dim: indexerDim),
    indexerRotary: indexerRotary,
    poolRotary: poolRotary, headWeights: headWeights, indexerCache: indexerCache,
    pooledCache: pooledCache, tokenLength: tokenLength, cachedTokenLength: cachedTokenLength,
    configuration: configuration)
  // 2-D views with the cache's row stride take ccv's strided-copy fast path. Key head g of token
  // t is row t * keyValueHeads + g of the normalized keys and, `2 * headDim` apart, of the cache,
  // so one copy writes every head's keys; each head's values are a copy of their own.
  let rowWidth = keyValueHeads * 2 * headDim
  let keyWrite = key.reshaped([tokenLength * keyValueHeads, headDim]).moved(
    to: cache.reshaped(
      [tokenLength * keyValueHeads, headDim], offset: [cachedTokenLength * keyValueHeads, 0],
      strides: [2 * headDim, 1]),
    flags: [.disableOpt])
  let valueWrites = (0..<keyValueHeads).map { head in
    projected.reshaped(
      [tokenLength, headDim], offset: [0, valueOffset + head * headDim], strides: [width, 1]
    ).moved(
      to: cache.reshaped(
        [tokenLength, headDim], offset: [cachedTokenLength, (2 * head + 1) * headDim],
        strides: [rowWidth, 1]),
      flags: [.disableOpt])
  }
  func rows(_ offset: Int) -> Model.IO {
    cache.reshaped(
      [1, totalTokenLength, keyValueHeads, headDim], offset: [0, 0, 0, offset],
      strides: [totalTokenLength * rowWidth, rowWidth, 2 * headDim, 1], format: .NHWC)
  }
  let keys = rows(0)
  let values = rows(headDim)
  let attention = SparseIndexedAttention(
    scale: 1 / Float(headDim).squareRoot(), isCausal: true, blockSize: configuration.indexerPool
  )(query, keys, values, keys, values, indices)
  attention.add(dependencies: [keyWrite] + valueWrites)
  return Dense(count: configuration.hiddenSize, noBias: true, name: "\(prefix).o_proj")(
    attention.reshaped([tokenLength, heads * headDim]) .* gate.sigmoid())
}

/// The MoE. Input: FP32 hidden `[T, hidden]`; experts evaluate and accumulate in FP32.
/// MoERouting's softmax scoring takes the top 8 of the softmax over every expert and renormalizes
/// them (the converter stores a zero selection bias). The shared expert joins the routed dispatch
/// (`experts-0-2` / `-0-3`, `experts.down_proj-0-1`) and its output is scaled by
/// `sigmoid(shared_expert_gate(x))`. When the routed experts stream, the shared expert
/// runs separately while the pool fetches missing weights.
public func Qwen4MoE(
  prefix: String, x: Model.IO, tokenLength: Int, residentSlots: Int? = nil,
  configuration: Qwen4ModelConfiguration = .qwen4_35BA3B
) -> Model.IO {
  precondition(configuration.sharedIntermediateSize == configuration.expertIntermediateSize)
  // One GEMM gives the router's logits and then the shared expert's gate logit.
  let experts = configuration.expertCount
  let logits = Dense(count: experts + 1, noBias: true, name: "\(prefix).gate")(x)
  let bias = Parameter<Float>(.GPU(0), .C(experts), name: "\(prefix).routing_bias")
  let routing = MoERouting(
    kth: configuration.routedExperts, normalizationEpsilon: 1e-20, singleInputToken: true,
    scoring: .softmax, name: "\(prefix).routing")(
      logits.reshaped([tokenLength, experts], offset: [0, 0], strides: [experts + 1, 1]), bias, x)
  let pairs = tokenLength * configuration.routedExperts
  let routed: Model.IO
  let shared: Model.IO
  if let residentSlots, residentSlots < experts {
    precondition(residentSlots >= configuration.routedExperts)
    let gateWeight = Parameter<Float>(
      .GPU(0),
      .HWC(
        configuration.expertCount, configuration.expertIntermediateSize, configuration.hiddenSize),
      name: "\(prefix).experts.streaming_gate")()
    let upWeight = Parameter<Float>(
      .GPU(0),
      .HWC(
        configuration.expertCount, configuration.expertIntermediateSize, configuration.hiddenSize),
      name: "\(prefix).experts.streaming_up")()
    let downWeight = Parameter<Float>(
      .GPU(0),
      .HWC(
        configuration.expertCount, configuration.hiddenSize, configuration.expertIntermediateSize),
      name: "\(prefix).experts.down_proj")()
    let resident = MoEWeightStreaming(
      residentSlots: residentSlots, routingWidth: configuration.routedExperts,
      name: "\(prefix).expert_streaming")([
        routing[3], routing[4], routing[1].reshaped([pairs, 1]), gateWeight, upWeight,
        downWeight,
      ])
    let sharedHidden = SwiGLU(
      count: configuration.sharedIntermediateSize,
      name: "\(prefix).shared_experts")(x)
    // Only the streaming operation emits a graph node. Its individual output views do not.
    sharedHidden.add(dependencies: [resident])
    shared = Dense(
      count: configuration.hiddenSize, noBias: true, name: "\(prefix).shared_experts.down_proj")(
        sharedHidden)
    let hidden = SegmentedSwiGLU(
      segments: 0, count: configuration.expertIntermediateSize,
      functional: true, name: "\(prefix).experts.functional")([
        routing[0], resident[0], resident[1], resident[3], resident[4], resident[2],
      ])
    hidden.add(dependencies: [shared])
    routed = SegmentedDense(
      segments: 0, count: configuration.hiddenSize, noBias: true, functional: true,
      name: "\(prefix).experts.functional.down_proj")([
        hidden, resident[0], resident[1], resident[5],
      ])
  } else {
    let hidden = SegmentedSwiGLU(
      segments: experts, count: configuration.expertIntermediateSize,
      sharedExpertFused: true, name: "\(prefix).experts")([
        routing[0], routing[3], routing[4], routing[1].reshaped([pairs, 1]), x,
      ])
    let down = SegmentedDense(
      segments: experts, count: configuration.hiddenSize, noBias: true,
      sharedExpertFused: true, name: "\(prefix).experts.down_proj")(
        hidden[0], routing[3], routing[4], hidden[1])
    routed = down[0]
    shared = down[1]
  }
  // Each token's routed rows, plus its shared expert row scaled by the sigmoid of the shared gate.
  let sharedGate = logits.reshaped(
    [tokenLength, 1], offset: [0, experts], strides: [experts + 1, 1])
  return ScatterAdd(count: tokenLength, countPerOutput: configuration.routedExperts)(
    routed, routing[2], shared, sharedGate
  ).reshaped([tokenLength, configuration.hiddenSize])
}

/// The per-layer embedding. Inputs: the FP32 streams `[T, hc, hidden]` entering layer `pleLayer`,
/// the n-gram embeddings `[T, pleEmbeddingSize]` (NGramHash and NGramLookup), the
/// previous `pleConvTaps - 1` rows of the convolution input `[1, taps - 1, 1, hcHiddenSize]` and
/// the buffer its next rows go to. Output: FP32 `[T, hc, hidden]` to add to the streams. Each
/// stream gates the shared value by `sigmoid(signedSqrt(normKey(key) . normQuery(stream) /
/// sqrt(hidden)))`; a SiLU depthwise convolution of the normalized gated values, dilated by
/// `ngramSize` (stored as a causal one with zero taps between), adds local context.
public func Qwen4PLE<FloatType: TensorNumeric>(
  _ dataType: FloatType.Type, prefix: String, streams: Model.IO, embeddings: Model.IO,
  convState: Model.IO, convStateNext: Model.IO, tokenLength: Int,
  stateCheckpointCount: Int = 0,
  configuration: Qwen4ModelConfiguration = .qwen4_35BA3B
) -> Model.IO {
  let hc = configuration.hcCount
  let hidden = configuration.hiddenSize
  let key = Qwen4GroupedRMSNorm(
    name: "\(prefix).norm_key",
    x: Dense(count: configuration.hcHiddenSize, noBias: true, name: "\(prefix).key_proj")(
      embeddings
    ).to(.Float32).reshaped([tokenLength, hc, hidden]), groups: hc, configuration: configuration)
  let value = Dense(count: hidden, noBias: true, name: "\(prefix).value_proj")(embeddings)
    .to(.Float32).reshaped([tokenLength, 1, hidden])
  let query = Qwen4GroupedRMSNorm(
    name: "\(prefix).norm_query", x: streams, groups: hc, configuration: configuration)
  let gate = SignedSquareRoot()(
    Functional.mul(left: key, right: query, scalar: 1 / Float(hidden).squareRoot())
      .reduced(.sum, axis: [2])
  ).sigmoid()
  let gated = value .* gate
  let normalized = Qwen4GroupedRMSNorm(
    name: "\(prefix).norm_conv", x: gated, groups: hc, configuration: configuration)
  let taps = configuration.pleConvTaps
  let conv = CausalConvolution(
    kernelSize: taps, silu: true, stateCheckpointCount: stateCheckpointCount,
    name: "\(prefix).conv1d")(
      normalized.to(FloatType.dataType).reshaped([tokenLength, configuration.hcHiddenSize]),
      previousRows: convState)
  let convWrite = conv.nextRows.moved(
    to: convStateNext.reshaped(
      .NHWC(1, taps - 1 + stateCheckpointCount, 1, configuration.hcHiddenSize)))
  let out = gated + conv.output.to(.Float32).reshaped([tokenLength, hc, hidden])
  out.add(dependencies: [convWrite])
  return out
}

/// Complete text model over the first `layers` decoder layers (all of them by default; fewer
/// compare with the truncated reference, whose final mixer and head follow its last layer).
/// Inputs: the token IDs before a run of rows given as embeddings, those rows
/// `[rows, hiddenSize]` (FloatType, image rows from the vision tower) and the IDs after them, `T`
/// rows in all (a step without such rows passes 0-sized ones), the rotary table
/// `[1, T, 1, headDim]` (Qwen4RotaryEmbedding), then, when a QSA layer runs, the pooled-key rotary
/// table `[1, new groups, 1, indexerHeadDim]` at the first token of each group this chunk
/// completes and the indexer's unit head weights `[T, indexerHeads]`, then, when the PLE layer
/// runs, the `ngramSize - 1` token IDs before the first token (EOS when there are fewer), all `T`
/// IDs (an image's placeholders included), Qwen4NGramTable's multipliers `[ngramSize]` (Int64),
/// sizes and offsets `[ngramHeads]` (Int32), and the whole n-gram table `[rows, ngramRowBytes]` of
/// bytes, from which the graph hashes and decodes each token's rows. Then per layer in order the
/// PLE convolution rows and their next buffer (layer `pleLayer`), followed by the Gated DeltaNet
/// convolution and recurrent states and their next buffers (Qwen4LinearAttention), or each
/// key-value head's `[key | value]` cache, the indexer cache and the pooled cache
/// (Qwen4Attention). Outputs: logits for the last `logitTokenLength` tokens, then each layer's
/// FP32 streams `[T, hc * hidden]` when `outputResiduals` is set.
/// With DFlash2, concatenate the last `draftFeatureLength` mixed inputs from the five capture
/// layers in `FloatType`. Multi-row verification keeps recurrent and convolution states per row.
public func Qwen4CausalLM<FloatType: TensorNumeric>(
  _ dataType: FloatType.Type, tokenLength: Int, cachedTokenLength: Int = 0,
  logitTokenLength: Int = 1, layers: Int? = nil, outputResiduals: Bool = false,
  draftFeatureLength: Int = 0,
  configuration: Qwen4ModelConfiguration = .qwen4_35BA3B
) -> Model {
  precondition(logitTokenLength >= 1 && logitTokenLength <= tokenLength)
  precondition((0...tokenLength).contains(draftFeatureLength))
  let checkpoints = draftFeatureLength > 0 ? logitTokenLength - 1 : 0
  let layers = layers ?? configuration.layers
  let taps = draftFeatureLength > 0 ? Qwen4DFlash2Configuration.qwen4_35BA3B.targetLayers : []
  precondition(taps.allSatisfy { $0 < layers })
  var features = [Model.IO]()
  precondition(layers >= 1 && layers <= configuration.layers)
  let hc = configuration.hcCount
  let hidden = configuration.hiddenSize
  let tokens = Input()
  let injected = Input()
  let postTokens = Input()
  let rotary = Input()
  var inputs = [tokens, injected, postTokens, rotary]
  let hasAttention = (0..<layers).contains { !configuration.isLinearAttentionLayer($0) }
  let poolRotary = hasAttention ? Input() : nil
  let headWeights = hasAttention ? Input() : nil
  inputs.append(contentsOf: [poolRotary, headWeights].compactMap { $0 })
  var ngram: Model.IO? = nil
  if layers > configuration.pleLayer {
    let context = Input()
    let ids = Input()
    let multipliers = Input()
    let sizes = Input()
    let offsets = Input()
    let table = Input()
    inputs.append(contentsOf: [context, ids, multipliers, sizes, offsets, table])
    // Every step gets its context from the caller, so nothing reads the hash's next context, and
    // an output that is indexed but not read fails the build: the plain call's first output.
    let rows = NGramHash(
      ngram: configuration.ngramSize, headsPerNGram: configuration.headsPerNgram,
      eos: Int(configuration.eosTokenID))(context, ids, multipliers, sizes, offsets)[0]
    ngram = NGramLookup(dataType, headDimension: configuration.ngramHeadDim)(
      table: table, rows: rows)
  }
  // The indexer reads the first indexerHeadDim columns of the attention's table. In-graph copies
  // are fast for contiguous or 2-D views.
  let indexerRotary =
    hasAttention
    ? rotary.reshaped(
      [tokenLength, configuration.indexerHeadDim], offset: [0, 0],
      strides: [configuration.headDim, 1]
    ).contiguous().reshaped(.NHWC(1, tokenLength, 1, configuration.indexerHeadDim)) : nil
  let embed = Embedding(
    dataType, vocabularySize: configuration.vocabularySize, embeddingSize: hidden,
    name: "embed_tokens")
  let embedding = Concat(axis: 0)(embed(tokens), injected, embed(postTokens))
  // Pin NHWC so Upsample's width is the stream axis, not the hidden axis.
  var streams = Upsample(.nearest, widthScale: Float(hc), heightScale: 1)(
    embedding.reshaped(.NHWC(1, tokenLength, 1, hidden))
  ).to(.Float32).reshaped([tokenLength, hc * hidden])
  // The last sublayer's output and write gate, which the next gated residual adds to the streams.
  var pending: (output: Model.IO, writeGate: Model.IO)? = nil
  var residuals = [Model.IO]()
  for layerIndex in 0..<layers {
    let prefix = "layers.\(layerIndex)"
    var layerInputs = (0..<configuration.layerInputCount(layerIndex)).map { _ in Input() }
    inputs.append(contentsOf: layerInputs)
    if layerIndex == configuration.pleLayer, let ngram {
      if let block = pending {
        streams = Qwen4UpdatedStreams(
          streams: streams, block: block.output, writeGate: block.writeGate,
          tokenLength: tokenLength, configuration: configuration)
        pending = nil
      }
      streams =
        streams
        + Qwen4PLE(
          dataType, prefix: "\(prefix).ple", streams: streams.reshaped([tokenLength, hc, hidden]),
          embeddings: ngram, convState: layerInputs[0], convStateNext: layerInputs[1],
          tokenLength: tokenLength, stateCheckpointCount: checkpoints, configuration: configuration
        ).reshaped([tokenLength, hc * hidden])
      layerInputs.removeFirst(2)
    }
    let attentionResidual = Qwen4GatedResidual(
      dataType, prefix: "\(prefix).attn_hyper_connection", streams: streams, block: pending,
      hasWriteGate: true, outputDataType: FloatType.dataType, configuration: configuration)
    if let updatedStreams = attentionResidual.updatedStreams {
      streams = updatedStreams
    }
    let x = attentionResidual.input
    if taps.contains(layerIndex) {
      // Qwen4 drafts from the learned mix read by the next layer's attention.
      features.append(
        x.reshaped(
          [draftFeatureLength, hidden], offset: [tokenLength - draftFeatureLength, 0],
          strides: [hidden, 1]))
    }
    let attention: Model.IO
    if configuration.isLinearAttentionLayer(layerIndex) {
      attention = Qwen4LinearAttention(
        prefix: "\(prefix).linear_attn", x: x, convState: layerInputs[0],
        recurrentState: layerInputs[1], convStateNext: layerInputs[2],
        recurrentStateNext: layerInputs[3], tokenLength: tokenLength,
        stateCheckpointCount: checkpoints, configuration: configuration)
    } else {
      attention = Qwen4Attention(
        dataType, prefix: "\(prefix).self_attn", x: x, rotary: rotary,
        indexerRotary: indexerRotary!, poolRotary: poolRotary!, headWeights: headWeights!,
        cache: layerInputs[0], indexerCache: layerInputs[1], pooledCache: layerInputs[2],
        tokenLength: tokenLength,
        cachedTokenLength: cachedTokenLength, configuration: configuration)
    }
    let mlpResidual = Qwen4GatedResidual(
      dataType, prefix: "\(prefix).mlp_hyper_connection", streams: streams,
      block: (attention, attentionResidual.writeGate!), hasWriteGate: true,
      outputDataType: .Float32, configuration: configuration)
    streams = mlpResidual.updatedStreams!
    let moe = Qwen4MoE(
      prefix: "\(prefix).mlp", x: mlpResidual.input, tokenLength: tokenLength,
      residentSlots: configuration.expertResidentSlots[layerIndex], configuration: configuration)
    pending = (moe, mlpResidual.writeGate!)
    if outputResiduals {
      residuals.append(
        Qwen4UpdatedStreams(
          streams: streams, block: moe, writeGate: mlpResidual.writeGate!,
          tokenLength: tokenLength, configuration: configuration))
    }
  }
  // The final mixer reads the last rows, with the last MoE output joining them.
  func lastRows(_ x: Model.IO, width: Int) -> Model.IO {
    x.reshaped(
      [logitTokenLength, width], offset: [tokenLength - logitTokenLength, 0], strides: [width, 1])
  }
  let mixer = Qwen4GatedResidual(
    dataType, prefix: "hyper_connection_mixer", streams: lastRows(streams, width: hc * hidden),
    block: (lastRows(pending!.output, width: hidden), lastRows(pending!.writeGate, width: hc)),
    hasWriteGate: false, outputDataType: FloatType.dataType, configuration: configuration)
  let logits = Dense(count: configuration.vocabularySize, noBias: true, name: "lm_head")(
    mixer.input)
  if !features.isEmpty {
    let concat = Concat(axis: 1)
    concat.flags = [.disableOpt]
    residuals.append(concat(features))
  }
  return Model(inputs, [logits] + residuals)
}

/// The hashed n-gram tables of the PLE: `ngramHeads` heads, the first `headsPerNgram` hashing
/// bigrams and the rest trigrams, each with its own prime-sized table, stacked in one table of
/// `ngramHeadDim`-wide rows padded to a multiple of `ngramVocabularyDivisor`. The file is
/// headerless: `rows` rows of `ngramRowBytes` bytes, as DeepSeek 4.1's Engram tables store theirs
/// (NGramLookup). NGramHash takes the multipliers, sizes and offsets.
public struct Qwen4NGramTable: Sendable {
  public let sizes: [UInt64]
  public let offsets: [UInt64]
  public let multipliers: [UInt64]
  public let rows: Int

  public init(configuration: Qwen4ModelConfiguration = .qwen4_35BA3B) {
    func isPrime(_ value: UInt64) -> Bool {
      guard value >= 2 else { return false }
      guard value % 2 != 0 else { return value == 2 }
      var divisor: UInt64 = 3
      while divisor * divisor <= value {
        if value % divisor == 0 { return false }
        divisor += 2
      }
      return true
    }
    // Head h of PLE layer 0 takes the (h + 1)-th prime after `ngramVocabularyBase - 1`.
    var sizes = [UInt64]()
    var offsets = [UInt64]()
    var prime = UInt64(configuration.ngramVocabularyBase - 1)
    var total: UInt64 = 0
    for _ in 0..<configuration.ngramHeads {
      prime += 1
      while !isPrime(prime) { prime += 1 }
      sizes.append(prime)
      offsets.append(total)
      total += prime
    }
    let divisor = UInt64(configuration.ngramVocabularyDivisor)
    rows = Int((total + divisor - 1) / divisor * divisor)
    // splitmix64 odd multipliers below 2^63 / vocabulary, so token products never overflow.
    let gamma: UInt64 = 0x9E37_79B9_7F4A_7C15
    func splitmix64(_ value: UInt64) -> UInt64 {
      var value = value &+ gamma
      value = (value ^ (value >> 30)) &* 0xBF58_476D_1CE4_E5B9
      value = (value ^ (value >> 27)) &* 0x94D0_49BB_1331_11EB
      return value ^ (value >> 31)
    }
    let halfBound = max(1, (UInt64(Int64.max) / UInt64(configuration.vocabularySize)) / 2)
    multipliers = (0..<configuration.ngramSize).map { index in
      2 * (splitmix64(configuration.ngramSeed &+ gamma &* UInt64(index + 1)) % halfBound) + 1
    }
    self.sizes = sizes
    self.offsets = offsets
  }
}
