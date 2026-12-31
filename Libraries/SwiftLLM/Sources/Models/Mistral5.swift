import Foundation
import NNC

// The checkpoint numbers mixers and feed-forward layers separately. A shortcut
// MoE shares the preceding mixer's weights prefix and reads its input residual.
public enum Mistral5LayerKind: Sendable, Equatable {
  case deltaProduct
  case attention
  case dense
  case moe
}

/// Mistral 5 Nano (95B-A7B) and Flash (422B-A24B) text decoders.
/// The converter stores K, V and beta in reflection-major order.
public struct Mistral5ModelConfiguration: Sendable, Equatable {
  public enum RouterBiasSpace: Sendable, Equatable {
    case score, logit
  }

  public let layerKinds: [Mistral5LayerKind]
  public let hiddenSize: Int
  public let intermediateSize: Int
  public let attentionHeads: Int
  public let indexerHeads: Int
  public let linearHeads: Int
  public let expertLatentSize: Int
  public let expertIntermediateSize: Int
  public let routerBiasSpace: RouterBiasSpace
  public let decayLowerBound: Float?
  public let vocabularySize = 262_144
  public let eosTokenID: Int32 = 2
  public let maximumContextLength = 1_048_576
  public let prefillChunkLimit = 2_048
  public let headDim = 256
  public let indexerHeadDim = 128
  public let indexerTopK = 2_048
  public let linearKeyHeadDim = 128
  public let linearValueHeadDim = 64
  public let linearConvKernel = 4
  public let reflections = 3
  public let expertCount = 512
  public let routedExperts = 10
  public let residualStreams = 3
  public let normEpsilon: Float = 1e-5
  public let indexerNormEpsilon: Float = 1e-6
  public let routedScale: Float = 3.16
  public let maxForget: Float = 0.1
  public let activationSoftCap: Float = 16

  public static let nano = Mistral5ModelConfiguration(
    layerKinds: [
      .deltaProduct, .dense, .deltaProduct, .dense, .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .moe, .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .moe, .deltaProduct, .moe,
      .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .moe, .deltaProduct, .moe,
      .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .moe, .deltaProduct, .moe,
      .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .moe, .deltaProduct, .moe,
      .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .moe, .deltaProduct, .moe,
      .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .moe, .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .dense, .deltaProduct, .dense,
    ],
    hiddenSize: 3_072, intermediateSize: 12_288, attentionHeads: 16,
    indexerHeads: 4, linearHeads: 24, expertLatentSize: 768, expertIntermediateSize: 4_096,
    routerBiasSpace: .score, decayLowerBound: nil)

  public static let flash = Mistral5ModelConfiguration(
    layerKinds: [
      .deltaProduct, .dense, .deltaProduct, .dense, .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .moe, .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .moe, .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .moe, .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .moe, .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .moe, .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .moe, .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .moe, .deltaProduct, .moe,
      .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .moe, .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .moe, .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .moe, .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .moe, .deltaProduct,
      .attention, .moe, .deltaProduct, .moe, .deltaProduct, .dense, .deltaProduct, .dense,
    ],
    hiddenSize: 5_632, intermediateSize: 22_528, attentionHeads: 32,
    indexerHeads: 8, linearHeads: 40, expertLatentSize: 1_536, expertIntermediateSize: 7_168,
    routerBiasSpace: .logit, decayLowerBound: -20)

  public static let all = [nano, flash]

  public var attentionDim: Int { attentionHeads * headDim }
  public var linearKeyDim: Int { linearHeads * linearKeyHeadDim }
  public var linearValueDim: Int { linearHeads * linearValueHeadDim }
  public var linearConvDim: Int { linearKeyDim + reflections * (linearKeyDim + linearValueDim) }
  public var linearProjectionDim: Int {
    linearConvDim + linearValueDim + (reflections + 1) * linearHeads
  }

  /// The fixed state per DeltaProduct layer, before doubling for the next step's outputs.
  public var recurrentStateBytes: Int {
    (linearConvKernel - 1) * linearConvDim * MemoryLayout<Float16>.size
      + linearHeads * linearKeyHeadDim * linearValueHeadDim * MemoryLayout<Float>.size
  }
  public var attentionBytesPerToken: Int {
    (2 * headDim + indexerHeadDim) * MemoryLayout<Float16>.size
  }
}

// One learned read from the three FP32 streams. The shortcut and the shared
// expert have independent read weights and norms on opposite sides of attention.
func Mistral5Read(
  _ streams: Model.IO, reader: String, norm: String, outputHalf: Bool,
  configuration config: Mistral5ModelConfiguration
)
  -> Model.IO
{
  let weights = Parameter<Float>(.GPU(0), .C(config.residualStreams), name: "\(reader).read_weight")
  return HyperConnectionReadNormed(
    epsilon: config.normEpsilon, outputDataType: outputHalf ? .Float16 : .Float32, name: norm
  )(streams, weights)
}

func Mistral5Write(
  _ streams: Model.IO, prefix: String, update: Model.IO, addend: Model.IO? = nil,
  configuration: Mistral5ModelConfiguration
)
  -> Model.IO
{
  let streamsCount = configuration.residualStreams
  let gain = Parameter<Float>(.GPU(0), .C(streamsCount), name: "\(prefix).writer.write_weight")
  let retention = Parameter<Float>(
    .GPU(0), .C(streamsCount), name: "\(prefix).writer.discount.retention_weight")
  if let addend {
    let expand = HyperConnection(count: streamsCount, operation: .expandSum)
    // Accumulate the two FP16 expert contributions in FP32.
    return expand(update, streams, gain, retention, addend)[0]
  }
  return HyperConnection(count: streamsCount, operation: .expand)(update, streams, gain, retention)[
    0]
}

// The converter groups K, V and beta by reflection, then head. Apply decay
// once per token and read out the state after all three reflections.
func Mistral5GDP(
  _ x: Model.IO, prefix: String, count: Int, cache: [Input],
  configuration config: Mistral5ModelConfiguration
) -> Model.IO {
  let heads = config.linearHeads
  let keyDim = config.linearKeyHeadDim
  let valueDim = config.linearValueHeadDim
  let convDim = config.linearConvDim
  let projectionDim = config.linearProjectionDim
  let reflections = config.reflections
  let valueOffset = (reflections + 1) * config.linearKeyDim
  let betaOffset = convDim + config.linearValueDim
  let projected = Dense(count: projectionDim, noBias: true, name: "\(prefix).in_proj")(x)
  let qkv = projected.reshaped([count, convDim], offset: [0, 0], strides: [projectionDim, 1])
  let conv = CausalConvolution(
    kernelSize: config.linearConvKernel, silu: true, name: "\(prefix).conv1d")(
      qkv, previousRows: cache[0])
  // Move into views so both writes update the caller's next-state buffers.
  let convWrite = conv.nextRows.moved(
    to: cache[2].reshaped(.NHWC(1, config.linearConvKernel - 1, 1, convDim)))
  let dt = Parameter<Float>(.GPU(0), .C(heads), name: "\(prefix).decay.dt_bias")
  let a = Parameter<Float>(.GPU(0), .C(heads), name: "\(prefix).decay.A")
  let gate = projected.reshaped(
    .NHWC(1, count, heads, valueDim), offset: [0, 0, convDim / valueDim, 0],
    strides: [count * projectionDim, projectionDim, valueDim, 1])
  let readout: Model.IO
  let state: Model.IO
  // Flash bounds log decay. Nano can use the packed kernel's unbounded softplus.
  if let lowerBound = config.decayLowerBound {
    // Only the last reflection needs a query. Pack K, V and beta across
    // token boundaries before folding the reflection axis into time.
    let query = conv.output.reshaped(
      [count, config.linearKeyDim], offset: [0, 0], strides: [convDim, 1])
    let q = query.padded(.zero, begin: [0, (reflections - 1) * config.linearKeyDim]).reshaped(
      .NHWC(1, count * reflections, heads, keyDim))
    let k = conv.output.reshaped(
      [count, reflections * config.linearKeyDim], offset: [0, config.linearKeyDim],
      strides: [convDim, 1]
    ).contiguous().reshaped(.NHWC(1, count * reflections, heads, keyDim))
    let v = conv.output.reshaped(
      [count, reflections * config.linearValueDim], offset: [0, valueOffset], strides: [convDim, 1]
    ).contiguous().reshaped(.NHWC(1, count * reflections, heads, valueDim))
    let beta = projected.reshaped(
      [count, heads * reflections], offset: [0, betaOffset], strides: [projectionDim, 1]
    )
    .contiguous().reshaped([1, count * reflections, heads])
    // Pack the rows before casting to avoid the strided MPSGraph fallback.
    let decay = projected.reshaped(
      [count, heads], offset: [0, projectionDim - heads], strides: [projectionDim, 1]
    ).contiguous()
    let bias = dt.reshaped([1, heads])
    let logDecay = ((-a).reshaped([1, heads]) .* (decay.to(of: bias) + bias).softplus())
      .clamped(lowerBound...)
    let recurrent = GatedDelta(
      logDecay: true, queryKeyL2Norm: true,
      queryScale: 1 / Float(keyDim).squareRoot(), sigmoidBeta: true)(
        queries: q, keys: k, values: v,
        logDecay: logDecay.padded(.zero, end: [0, (reflections - 1) * heads])
          .reshaped([1, count * reflections, heads]),
        beta: beta, state: cache[1])
    state = recurrent.state
    let row = reflections * config.linearValueDim
    readout = recurrent.output.reshaped(
      .NHWC(1, count, heads, valueDim), offset: [0, 0, (reflections - 1) * heads, 0],
      strides: [count * row, row, valueDim, 1]
    ).contiguous()
  } else {
    let q = conv.output.reshaped(
      .NHWC(1, count, heads, keyDim), offset: [0, 0, 0, 0],
      strides: [count * convDim, convDim, keyDim, 1])
    let k = conv.output.reshaped(
      .NHWC(1, count, heads * reflections, keyDim), offset: [0, 0, heads, 0],
      strides: [count * convDim, convDim, keyDim, 1])
    let v = conv.output.reshaped(
      .NHWC(1, count, heads * reflections, valueDim), offset: [0, 0, valueOffset / valueDim, 0],
      strides: [count * convDim, convDim, valueDim, 1])
    let gates = projected.reshaped(
      .NHWC(1, count, reflections + 1, heads), offset: [0, 0, betaOffset / heads, 0],
      strides: [count * projectionDim, projectionDim, heads, 1])
    let recurrent = GatedDelta(
      logDecay: true, queryKeyL2Norm: true,
      queryScale: 1 / Float(keyDim).squareRoot(), sigmoidBeta: true, softplusGate: true)(
        queries: q, keys: k, values: v, packedGates: gates, state: cache[1], gateBias: dt,
        gateScale: a)
    state = recurrent.state
    readout = recurrent.output
  }
  let stateWrite = state.moved(to: cache[3].reshaped(.NHWC(1, heads, valueDim, keyDim)))
  // Apply SiLU before the per-head RMS. The scale spans all heads and channels.
  let hidden = RMSNormAfterGate(
    epsilon: config.normEpsilon, axis: [3], scaleAxis: [2, 3], name: "\(prefix).o_norm"
  )(readout, gate).reshaped([count, config.linearValueDim])
  let out = Dense(count: config.hiddenSize, noBias: true, name: "\(prefix).wo")(hidden)
  out.add(dependencies: [convWrite, stateWrite])
  return out
}

// Weighted indexer heads choose up to 2,048 individual rows per query.
// The two positive score scales factor through the ReLU. Both indexer and
// attention use NoPE, so the cached keys need no rotary transform.
func Mistral5Indexer(
  _ x: Model.IO, prefix: String, count: Int, cached: Int, cache: Model.IO,
  configuration config: Mistral5ModelConfiguration
) -> Model.IO {
  let width = config.indexerHeadDim
  let heads = config.indexerHeads
  let length = cached + count
  let queryInput = LayerNorm(
    epsilon: config.indexerNormEpsilon, axis: [1], name: "\(prefix).q_input_norm")(x)
  let query = Dense(count: heads * width, noBias: true, name: "\(prefix).wq_b")(queryInput)
  let key = LayerNorm(epsilon: config.indexerNormEpsilon, axis: [1], name: "\(prefix).k_norm")(
    Dense(count: width, noBias: true, name: "\(prefix).wk")(x))
  let weights = Dense(count: heads, noBias: true, name: "\(prefix).weights_proj")(x)
  let write = key.moved(
    to: cache.reshaped([count, width], offset: [cached, 0], strides: [width, 1]),
    flags: [.disableOpt])
  let keys = cache.reshaped([length, width])
  keys.add(dependencies: [write])
  // Pad unfilled slots with -1. A fixed width keeps the reduction order
  // identical for single queries and blocks straddling a partition boundary.
  return ScaledDotProductArgPartition(
    kth: config.indexerTopK, scale: 1 / Float(heads * width).squareRoot(),
    isCausal: true, compressionRatio: 1, queryOffset: cached, sortIndices: true
  )(query.reshaped([count, heads, width]), keys, weights)
}

// In short requests the indexer selects every causal position. Choose the
// graph once for the request's maximum length so the topology stays fixed.
func Mistral5Attention(
  _ x: Model.IO, prefix: String, count: Int, cached: Int, cache: [Input], indexed: Bool,
  configuration config: Mistral5ModelConfiguration
) -> Model.IO {
  let heads = config.attentionHeads
  let width = config.headDim
  let projectionDim = config.attentionDim + 2 * width
  let scale = 1 / Float(width).squareRoot()
  // The indexer and sparse attention require NHWC, including the 2D projections.
  let x = indexed ? x.reshaped(.WC(count, config.hiddenSize)) : x
  let qkv = Dense(count: projectionDim, noBias: true, name: "\(prefix).wqkv")(x)
  // MFA attention reads packed query rows. K and V are copied to their caches below.
  let q = qkv.reshaped(
    .NHWC(1, count, heads, width), offset: [0, 0, 0, 0],
    strides: [count * projectionDim, projectionDim, width, 1]
  ).contiguous()
  let attn: Model.IO
  if indexed {
    let indices = Mistral5Indexer(
      x, prefix: "\(prefix).indexer", count: count, cached: cached, cache: cache[1],
      configuration: config)
    let kv = qkv.reshaped(
      [count, 2 * width], offset: [0, config.attentionDim], strides: [projectionDim, 1])
    let write = kv.moved(
      to: cache[0].reshaped([count, 2 * width], offset: [cached, 0], strides: [2 * width, 1]),
      flags: [.disableOpt])
    let length = cached + count
    let strides: TensorShape = [length * 2 * width, 2 * width, 2 * width, 1]
    let keys = cache[0].reshaped(
      .NHWC(1, length, 1, width), offset: [0, 0, 0, 0], strides: strides)
    let values = cache[0].reshaped(
      .NHWC(1, length, 1, width), offset: [0, 0, 0, width], strides: strides)
    // The indexer already enforces causality. An empty dense window avoids
    // attending twice to rows selected by the indexer.
    let empty = cache[0].reshaped([0])
    attn = SparseIndexedAttention(scale: scale)(q, empty, empty, keys, values, indices)
    attn.add(dependencies: [write])
  } else {
    let k = qkv.reshaped(
      .NHWC(1, count, 1, width), offset: [0, 0, heads, 0],
      strides: [count * projectionDim, projectionDim, width, 1])
    let v = qkv.reshaped(
      .NHWC(1, count, 1, width), offset: [0, 0, heads + 1, 0],
      strides: [count * projectionDim, projectionDim, width, 1])
    let strides: TensorShape = [(cached + count) * width, width, width, 1]
    let kWrite = k.moved(
      to: cache[0].reshaped([1, count, 1, width], offset: [0, cached, 0, 0], strides: strides))
    let vWrite = v.moved(
      to: cache[1].reshaped([1, count, 1, width], offset: [0, cached, 0, 0], strides: strides))
    attn = ScaledDotProductAttention(scale: scale, isCausal: true)(q, cache[0], cache[1])
    attn.add(dependencies: [kWrite, vWrite])
  }
  return Dense(count: config.hiddenSize, noBias: true, name: "\(prefix).wo")(
    attn.reshaped([count, config.attentionDim]))
}

func Mistral5Activation(_ x: Model.IO, configuration: Mistral5ModelConfiguration) -> Model.IO {
  TanhSquaredReLU(softCap: configuration.activationSoftCap)(x)
}

private func Mistral5FFN(
  _ x: Model.IO, prefix: String, width: Int, configuration: Mistral5ModelConfiguration
) -> Model.IO {
  let projected = Dense(count: width, noBias: true, name: "\(prefix).w1")(x)
  let hidden = Mistral5Activation(projected, configuration: configuration)
  return Dense(
    count: configuration.hiddenSize, noBias: true, name: "\(prefix).w2")(hidden)
}

// The load-balancing bias only selects experts. Both variants normalize the
// original sigmoid scores of those experts.
func Mistral5Routing(
  _ logits: Model.IO, bias: ModelIOConvertible, latent: Model.IO,
  configuration config: Mistral5ModelConfiguration
) -> Model.IO {
  let selection: ModelIOConvertible
  switch config.routerBiasSpace {
  case .score:
    selection = bias
  case .logit:
    selection =
      (logits + bias.reshaped([1, config.expertCount])).partitioned(
        kth: config.routedExperts, axis: 1, descending: true)[1]
  }
  return MoERouting(
    kth: config.routedExperts, weightScale: config.routedScale, normalizationEpsilon: 1e-20,
    preselected: config.routerBiasSpace == .logit, scoring: .sigmoid)(logits, selection, latent)
}

private func Mistral5MoE(
  _ x: Model.IO, shortcut: Model.IO, prefix: String, count: Int,
  configuration config: Mistral5ModelConfiguration
) -> (routed: Model.IO, shared: Model.IO) {
  let logits = Dense(count: config.expertCount, noBias: true, name: "\(prefix).gate")(shortcut)
  let bias = Parameter<Float>(.GPU(0), .C(config.expertCount), name: "\(prefix).router_biases")
  let latent = Dense(
    count: config.expertLatentSize, noBias: true, name: "\(prefix).routed_expert_down_proj")(
      shortcut.to(of: x))
  // The down projection is FP16. Routed expert accumulation and its RMS norm are FP32.
  let route = Mistral5Routing(
    logits, bias: bias, latent: latent.to(of: logits), configuration: config)
  let projected = SegmentedDense(
    segments: config.expertCount, count: config.expertIntermediateSize, noBias: true,
    name: "\(prefix).experts.w1")(
      route[0], route[3], route[4])
  let hidden = Mistral5Activation(projected, configuration: config)
  let values = SegmentedDense(
    segments: config.expertCount, count: config.expertLatentSize, noBias: true,
    name: "\(prefix).experts.w2")(
      hidden, route[3], route[4])
  let weighted = values .* route[1].reshaped([count * config.routedExperts, 1])
  let combined = ScatterAdd(count: count, countPerOutput: config.routedExperts)(weighted, route[2])
  let normalized = RMSNorm(
    epsilon: config.normEpsilon, axis: [1], name: "\(prefix).routed_expert_norm")(
      combined.reshaped([count, config.expertLatentSize]))
  let routed = Dense(
    count: config.hiddenSize, noBias: true, name: "\(prefix).routed_expert_up_proj")(
      normalized.to(of: x))
  let shared = Mistral5FFN(
    x, prefix: "\(prefix).shared_experts", width: config.expertIntermediateSize,
    configuration: config)
  return (routed, shared)
}

/// Builds the causal text model for a prefill chunk or decode step.
///
/// Inputs are token IDs, injected image embeddings and the following token IDs,
/// then in mixer order the DeltaProduct buffers
/// (conv, state, next conv, next state) and attention caches. Each attention
/// layer takes separate key and value caches for short contexts, or packed
/// K/V and indexer keys for longer ones.
public func Mistral5CausalLM(
  tokenLength: Int, cachedTokenLength: Int, indexed: Bool, configuration: Mistral5ModelConfiguration
) -> Model {
  let count = tokenLength
  precondition(
    count > 0 && count <= configuration.prefillChunkLimit && cachedTokenLength >= 0
      && count + cachedTokenLength
        <= (indexed ? configuration.maximumContextLength : configuration.indexerTopK)
  )
  let tokens = Input()
  let injected = Input()
  let postTokens = Input()
  var inputs = [tokens, injected, postTokens]
  let embed = Embedding(
    Float16.self, vocabularySize: configuration.vocabularySize,
    embeddingSize: configuration.hiddenSize, name: "tok_embeddings")
  let embeddings = Concat(axis: 0)(embed(tokens), injected, embed(postTokens))
  var streams = Upsample(
    .nearest, widthScale: Float(configuration.residualStreams), heightScale: 1)(
      embeddings.reshaped(.NHWC(1, count, 1, configuration.hiddenSize))
    ).to(.Float32).reshaped([count, configuration.residualStreams, configuration.hiddenSize])
  let layers = configuration.layerKinds
  for (i, layer) in layers.enumerated() where layer != .moe {
    let prefix = "layers.\(i)"
    let beforeAttention = streams
    if layer != .dense {
      let cache = (0..<(layer == .deltaProduct ? 4 : 2)).map { _ in Input() }
      inputs.append(contentsOf: cache)
      let x = Mistral5Read(
        streams, reader: "\(prefix).attention_connection.reader",
        norm: "\(prefix).attention_norm", outputHalf: true,
        configuration: configuration
      )
      let mixed: Model.IO
      if layer == .deltaProduct {
        mixed = Mistral5GDP(
          x, prefix: "\(prefix).attention", count: count, cache: cache, configuration: configuration
        )
      } else {
        mixed = Mistral5Attention(
          x, prefix: "\(prefix).attention", count: count,
          cached: cachedTokenLength, cache: cache, indexed: indexed, configuration: configuration)
      }
      streams = Mistral5Write(
        streams, prefix: "\(prefix).attention_connection", update: mixed,
        configuration: configuration)
    }
    let moe = i + 1 < layers.count && layers[i + 1] == .moe
    if layer == .dense || moe {
      let x = Mistral5Read(
        streams, reader: "\(prefix).ffn_connection.reader",
        norm: "\(prefix).ffn_norm", outputHalf: true, configuration: configuration)
      let update: Model.IO
      let addend: Model.IO?
      if moe {
        let shortcut = Mistral5Read(
          beforeAttention, reader: "\(prefix).shortcut_moe_reader",
          norm: "\(prefix).shortcut_moe_pre_norm", outputHalf: false,
          configuration: configuration)
        (update, addend) = Mistral5MoE(
          x, shortcut: shortcut, prefix: prefix, count: count, configuration: configuration)
      } else {
        addend = nil
        update = Mistral5FFN(
          x, prefix: "\(prefix).ffn.ffn", width: configuration.intermediateSize,
          configuration: configuration)
      }
      streams = Mistral5Write(
        streams, prefix: "\(prefix).ffn_connection", update: update, addend: addend,
        configuration: configuration)
    }
  }
  let width = configuration.hiddenSize
  let streamsCount = configuration.residualStreams
  // Keep the same graph for prefill and decode. Only the last position needs logits.
  let readout = streams.reshaped(
    [1, streamsCount, width], offset: [count - 1, 0, 0],
    strides: [streamsCount * width, width, 1])
  let hidden = Mistral5Read(
    readout, reader: "wide_residual_readout", norm: "norm", outputHalf: true,
    configuration: configuration)
  let logits = Dense(count: configuration.vocabularySize, noBias: true, name: "output")(hidden)
  return Model(inputs, [logits])
}
