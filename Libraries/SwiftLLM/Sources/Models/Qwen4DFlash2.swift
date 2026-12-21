import Foundation
import NNC

/// Inco DFlash2 for Qwen4-35B-A3B. The draft projects the mixed inputs to target
/// layers 20, 24, 28, 32 and 36 into its history. It shares the target's token
/// embedding and output head and selects proposals in order within a causal block.
public struct Qwen4DFlash2Configuration: Codable, Sendable {
  public var hiddenSize = 2_048
  public var vocabularySize = 248_320
  public var layers = 5
  public var queryHeads = 16
  public var keyValueHeads = 2
  public var headDim = 128
  public var blockSize = 8
  public var convolutionGroupSize = 16
  public var intermediateSize = 6_144
  /// The mixed inputs to these layers correspond to the checkpoint's layer IDs plus one.
  public var targetLayers = [20, 24, 28, 32, 36]
  public var maskTokenID: Int32 = 248_077
  public var selectorRank = 256
  public var selectorCandidates = 16
  public var windowRows = 2_048
  public var ropeTheta: Double = 10_000_000
  public var normEpsilon: Float = 1e-6

  public init() {}

  public static let qwen4_35BA3B = Qwen4DFlash2Configuration()

  /// Tensor names and dimensions for Qwen4 draft conversion and load validation.
  /// Rotary tensors use split halves in the checkpoint and adjacent pairs in the model.
  public func forEachTensor(_ visit: (String, [Int], Bool) throws -> Void) throws {
    let h = hiddenSize
    let vocabulary = vocabularySize
    let groups = h / convolutionGroupSize
    func add(_ name: String, shape: [Int], rotary: Bool = false) throws {
      try visit(name, shape, rotary)
    }
    try add("fc.weight", shape: [h, targetLayers.count * h])
    try add("hidden_norm.weight", shape: [h])
    for layer in 0..<layers {
      let prefix = "layers.\(layer)"
      try add("\(prefix).input_layernorm.weight", shape: [h])
      try add("\(prefix).post_attention_layernorm.weight", shape: [h])
      try add(
        "\(prefix).self_attn.q_proj.weight", shape: [queryHeads * headDim, h],
        rotary: true)
      try add("\(prefix).self_attn.k_proj.weight", shape: [keyValueWidth, h], rotary: true)
      try add("\(prefix).self_attn.v_proj.weight", shape: [keyValueWidth, h])
      try add("\(prefix).self_attn.o_proj.weight", shape: [h, queryHeads * headDim])
      for norm in ["q_norm", "k_norm"] {
        try add("\(prefix).self_attn.\(norm).weight", shape: [headDim], rotary: true)
      }
      for convolution in ["attention_conv", "mlp_conv"] {
        try add("\(prefix).\(convolution).base_kernel", shape: [2, 2, h])
        try add("\(prefix).\(convolution).kernel_projection.weight", shape: [4 * groups, h])
      }
      for projection in ["gate_proj", "up_proj"] {
        try add("\(prefix).mlp.\(projection).weight", shape: [intermediateSize, h])
      }
      try add("\(prefix).mlp.down_proj.weight", shape: [h, intermediateSize])
    }
    try add("norm.weight", shape: [h])
    try add("candidate_selector.hidden_projection.weight", shape: [selectorRank, h])
    try add("candidate_selector.predecessor_codebook", shape: [vocabulary, selectorRank])
    try add("candidate_selector.successor_codebook", shape: [vocabulary, selectorRank])
  }

  public var proposals: Int { blockSize - 1 }
  public var keyValueWidth: Int { keyValueHeads * headDim }
}

/// Rotary rows [rows, headDim] for logical positions from `firstPosition`, each pair (cos, sin) of
/// one complex rotation. The converter interleaves the checkpoint's half-split head layout to match.
public func Qwen4DFlash2RotaryEmbedding<FloatType: TensorNumeric & BinaryFloatingPoint>(
  rows: Int, firstPosition: Int, draft: Qwen4DFlash2Configuration = .qwen4_35BA3B,
  of dataType: FloatType.Type = FloatType.self
) -> Tensor<FloatType> {
  var rotary = Tensor<FloatType>(.CPU, .WC(rows, draft.headDim))
  for row in 0..<rows {
    let position = Double(firstPosition + row)
    for k in 0..<(draft.headDim / 2) {
      let theta = position / pow(draft.ropeTheta, Double(k * 2) / Double(draft.headDim))
      rotary[row, k * 2] = FloatType(cos(theta))
      rotary[row, k * 2 + 1] = FloatType(sin(theta))
    }
  }
  return rotary
}

/// The kernels of DFlash2's two-tap convolutions around one sub-layer, [blockSize, 4 * hidden] in
/// FP32. Stage s (0 on the sub-layer's input, 1 on its output) and tap k (0 the row itself, 1 the
/// row before it) own columns (2s + k) * hidden ..< (2s + k + 1) * hidden: a weight per channel,
/// plus one per row and group of channels that `kernel_projection` makes from the sub-layer's
/// normalized input.
private func Qwen4DFlash2ConvolutionKernels(
  prefix: String, normalized: Model.IO, draft: Qwen4DFlash2Configuration
) -> Model.IO {
  let hidden = draft.hiddenSize
  let groupSize = draft.convolutionGroupSize
  let groups = hidden / groupSize
  let base = Parameter<BFloat16>(
    .GPU(0), .HWC(2, 2, hidden), initBound: 0, name: "\(prefix).base_kernel")
  let rows = Dense(count: 4 * groups, noBias: true, name: "\(prefix).kernel_projection")(
    normalized)
  return
    (base.io.to(.Float32).reshaped([1, 4, groups, groupSize])
    + rows.to(.Float32).reshaped([draft.blockSize, 4, groups, 1])).reshaped([
      draft.blockSize, 4 * hidden,
    ])
}

/// One stage of a two-tap convolution along the block: row t takes itself and row t - 1 (zero
/// before row 0) through the kernels of Qwen4DFlash2ConvolutionKernels, in FP32.
private func Qwen4DFlash2Convolution(
  _ x: Model.IO, kernels: Model.IO, stage: Int, hidden: Int, rows: Int
) -> Model.IO {
  let x = x.to(.Float32)
  let current = kernels.reshaped(
    [rows, hidden], offset: [0, 2 * stage * hidden], strides: [4 * hidden, 1])
  let before = kernels.reshaped(
    [rows - 1, hidden], offset: [1, (2 * stage + 1) * hidden], strides: [4 * hidden, 1])
  let previous = x.reshaped([rows - 1, hidden], offset: [0, 0], strides: [hidden, 1]) .* before
  return x .* current + previous.padded(.zero, begin: [1, 0], end: [0, 0])
}

/// One Qwen4 draft [anchor, mask x 7] with causal sliding-window attention.
/// Each layer views its key and value caches starting at `historyOffset`. The view covers
/// the previous `windowRows - 1` positions, the `mainRows` new target features projected by
/// `fc` and the block itself. The layer writes the latter two parts in place. The graph
/// carries the offset because the caches must be bound at the start of their buffers.
/// Layers use BF16, two-tap convolutions use FP32 and the embedding, head, rotary,
/// attention and caches use the target's `FloatType`.
///
/// Inputs are the committed target rows [mainRows, targets * hidden], their rotary rows,
/// the block tokens and their rotary rows, the additive mask [1, 1, blockSize, view rows],
/// then each layer's key and value caches. A temperature of 0 drafts greedily.
/// A positive temperature samples softmax(score / temperature) over each row's candidates.
///
/// Returns the proposed token IDs [proposals], followed by the conditional scores and
/// candidate IDs [proposals, selectorCandidates] used for sampled verification.
public func Qwen4DFlash2<FloatType: TensorNumeric>(
  _ dataType: FloatType.Type, mainRows: Int, temperature: Float, historyOffset: Int,
  draft: Qwen4DFlash2Configuration = .qwen4_35BA3B
) -> Model {
  let windowRows = draft.windowRows - 1
  precondition(mainRows > 0 && historyOffset >= 0)
  let hidden = draft.hiddenSize
  let dim = draft.headDim
  let heads = draft.queryHeads
  let kvHeads = draft.keyValueHeads
  let width = draft.keyValueWidth
  let block = draft.blockSize
  let epsilon = draft.normEpsilon
  let historyRows = windowRows + mainRows + block
  let mainHidden = Input()
  let mainRotary = Input()
  let tokens = Input()
  let blockRotary = Input()
  let mask = Input()
  let keyHistories = (0..<draft.layers).map { _ in Input() }
  let valueHistories = (0..<draft.layers).map { _ in Input() }
  let mainX = RMSNorm(epsilon: epsilon, axis: [1], name: "hidden_norm")(
    Dense(count: hidden, noBias: true, name: "fc")(mainHidden.to(.BFloat16)))
  var out = Embedding(
    dataType, vocabularySize: draft.vocabularySize, embeddingSize: hidden,
    name: "embed_tokens")(tokens).to(.BFloat16)
  for layer in 0..<draft.layers {
    let prefix = "layers.\(layer)"
    let attentionNormalized = RMSNorm(
      epsilon: epsilon, axis: [1], name: "\(prefix).input_layernorm")(out)
    let attentionKernels = Qwen4DFlash2ConvolutionKernels(
      prefix: "\(prefix).attention_conv", normalized: attentionNormalized,
      draft: draft)
    let x = Qwen4DFlash2Convolution(
      attentionNormalized, kernels: attentionKernels, stage: 0, hidden: hidden, rows: block
    ).to(.BFloat16)
    let wk = Dense(count: width, noBias: true, name: "\(prefix).self_attn.k_proj")
    let wv = Dense(count: width, noBias: true, name: "\(prefix).self_attn.v_proj")
    let kNorm = RMSNorm(epsilon: epsilon, axis: [3], name: "\(prefix).self_attn.k_norm")
    let mainKeys = Functional.cmul(
      left: kNorm(wk(mainX).reshaped([1, mainRows, kvHeads, dim])).to(dataType.dataType),
      right: mainRotary.reshaped([1, mainRows, 1, dim]))
    let blockKeys = Functional.cmul(
      left: kNorm(wk(x).reshaped([1, block, kvHeads, dim])).to(dataType.dataType),
      right: blockRotary.reshaped([1, block, 1, dim]))
    // All four write into the view in place, and attention reads it after them.
    let keys = keyHistories[layer]
    let values = valueHistories[layer]
    let writes = [
      mainKeys.reshaped([mainRows, width]).moved(
        to: keys.reshaped(
          [mainRows, width], offset: [historyOffset + windowRows, 0], strides: [width, 1])),
      wv(mainX).to(dataType.dataType).moved(
        to: values.reshaped(
          [mainRows, width], offset: [historyOffset + windowRows, 0], strides: [width, 1])),
      blockKeys.reshaped([block, width]).moved(
        to: keys.reshaped(
          [block, width], offset: [historyOffset + windowRows + mainRows, 0], strides: [width, 1])
      ),
      wv(x).to(dataType.dataType).moved(
        to: values.reshaped(
          [block, width], offset: [historyOffset + windowRows + mainRows, 0], strides: [width, 1])
      ),
    ]
    let query = Functional.cmul(
      left: RMSNorm(epsilon: epsilon, axis: [3], name: "\(prefix).self_attn.q_norm")(
        Dense(count: heads * dim, noBias: true, name: "\(prefix).self_attn.q_proj")(x)
          .reshaped([1, block, heads, dim])
      ).to(dataType.dataType), right: blockRotary.reshaped([1, block, 1, dim]))
    let viewShape: TensorShape = [1, historyRows, kvHeads, dim]
    let viewStrides: TensorShape = [historyRows * width, width, dim, 1]
    let attended = ScaledDotProductAttention(
      scale: 1 / Float(dim).squareRoot(), hasAttentionMask: true, flags: [.Float16])(
        query, keys.reshaped(viewShape, offset: [0, historyOffset, 0, 0], strides: viewStrides),
        values.reshaped(viewShape, offset: [0, historyOffset, 0, 0], strides: viewStrides), mask)
    attended.add(dependencies: writes)
    let attention = Dense(count: hidden, noBias: true, name: "\(prefix).self_attn.o_proj")(
      attended.reshaped([block, heads * dim]).to(.BFloat16))
    let afterAttention =
      out
      + Qwen4DFlash2Convolution(
        attention, kernels: attentionKernels, stage: 1, hidden: hidden, rows: block
      ).to(.BFloat16)
    let ffnNormalized = RMSNorm(
      epsilon: epsilon, axis: [1], name: "\(prefix).post_attention_layernorm")(afterAttention)
    let ffnKernels = Qwen4DFlash2ConvolutionKernels(
      prefix: "\(prefix).mlp_conv", normalized: ffnNormalized, draft: draft)
    let y = Qwen4DFlash2Convolution(
      ffnNormalized, kernels: ffnKernels, stage: 0, hidden: hidden, rows: block
    ).to(.BFloat16)
    let gate = Dense(count: draft.intermediateSize, noBias: true, name: "\(prefix).mlp.gate_proj")(
      y)
    let up = Dense(count: draft.intermediateSize, noBias: true, name: "\(prefix).mlp.up_proj")(y)
    let ffn = Dense(count: hidden, noBias: true, name: "\(prefix).mlp.down_proj")(
      Functional.swishMul(value: up, gate: gate))
    out =
      afterAttention
      + Qwen4DFlash2Convolution(ffn, kernels: ffnKernels, stage: 1, hidden: hidden, rows: block)
      .to(.BFloat16)
  }
  let proposals = draft.proposals
  let candidates = draft.selectorCandidates
  let rank = draft.selectorRank
  let collapsed = RMSNorm(epsilon: epsilon, axis: [1], name: "norm")(
    out.reshaped([proposals, hidden], offset: [1, 0], strides: [hidden, 1]))
  let top = Dense(count: draft.vocabularySize, noBias: true, name: "lm_head")(
    collapsed.to(dataType.dataType)
  ).partitioned(kth: candidates, axis: 1, descending: true)
  let selectorRows = Dense(
    count: rank, noBias: true, name: "candidate_selector.hidden_projection")(collapsed).to(
      .Float32)
  // Each position's candidates score their logit plus the bilinear edge from the token picked
  // before it, through the position's selector row, so the picks run in order.
  let predecessorCodebook = Embedding(
    BFloat16.self, vocabularySize: draft.vocabularySize, embeddingSize: rank,
    name: "candidate_selector.predecessor_codebook")
  let successorCodebook = Embedding(
    BFloat16.self, vocabularySize: draft.vocabularySize, embeddingSize: rank,
    name: "candidate_selector.successor_codebook")
  let successors = successorCodebook(top[1].reshaped([proposals * candidates])).to(.Float32)
  var previous: Model.IO = tokens.reshaped([1], offset: [0], strides: [1])
  var picks = [Model.IO]()
  var scores = [Model.IO]()
  for position in 0..<proposals {
    let context =
      predecessorCodebook(previous).to(.Float32)
      .* selectorRows.reshaped([1, rank], offset: [position, 0], strides: [rank, 1])
    let edges = Matmul(transposeB: (0, 1))(
      context,
      successors.reshaped(
        [candidates, rank], offset: [position * candidates, 0], strides: [rank, 1]))
    let score =
      top[0].reshaped([1, candidates], offset: [position, 0], strides: [candidates, 1]).to(
        .Float32) + edges
    scores.append(score)
    previous = IndexSelect()(
      top[1].reshaped([candidates, 1], offset: [position * candidates, 0], strides: [1, 1]),
      score.gumbelArgmax(axis: 1, scale: temperature).reshaped([1])
    ).reshaped([1])
    picks.append(previous)
  }
  return Model(
    [mainHidden, mainRotary, tokens, blockRotary, mask]
      + zip(keyHistories, valueHistories).flatMap { [$0, $1] },
    [Concat(axis: 0)(picks), Concat(axis: 0)(scores), top[1]])
}
