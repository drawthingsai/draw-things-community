import Foundation
import NNC
import XCTest

final class Mistral5Tests: XCTestCase {
  private let length = 33

  func testLayerKinds() {
    for (config, attention, dense, experts) in [
      (Mistral5ModelConfiguration.nano, [5, 12, 21, 30, 39, 48, 57, 64], [1, 3, 69, 71], 28),
      (.flash, [5, 12, 19, 26, 33, 40, 47, 56, 63, 70, 77, 84], [1, 3, 89, 91], 36),
    ] {
      let layers = config.layerKinds
      XCTAssertEqual(layers.indices.filter { layers[$0] == .attention }, attention)
      XCTAssertEqual(layers.indices.filter { layers[$0] == .dense }, dense)
      XCTAssertEqual(layers.filter { $0 == .moe }.count, experts)
      for i in layers.indices where layers[i] == .moe {
        XCTAssertTrue(i > 0 && (layers[i - 1] == .deltaProduct || layers[i - 1] == .attention))
      }
    }
  }

  // The rows must be distinct. Repeating the same token can hide a bad projection stride.
  private func input(_ graph: DynamicGraph, _ range: Range<Int>, width: Int)
    -> DynamicGraph.Tensor<Float16>
  {
    let values = (range.lowerBound * width..<range.upperBound * width).map {
      Float16(sin(Float($0) * 1.583) + 0.4 * cos(Float($0) * 0.037))
    }
    return graph.variable(Tensor<Float16>(values, .CPU, .WC(range.count, width)).toGPU(0))
  }

  private func check<T: BinaryFloatingPoint>(
    _ actual: [T], _ reference: [T], tolerance: Double = 0.01, file: StaticString = #filePath,
    line: UInt = #line
  ) {
    XCTAssertEqual(actual.count, reference.count, file: file, line: line)
    var energy: Double = 0
    var error: Double = 0
    for (a, r) in zip(actual, reference) {
      let delta = Double(a) - Double(r)
      error += delta * delta
      energy += Double(r) * Double(r)
    }
    XCTAssertGreaterThan(energy, 0, file: file, line: line)
    XCTAssertLessThan(sqrt(error / energy), tolerance, file: file, line: line)
  }

  func testPackedAttentionPrefillMatchesDecode() throws {
    for config in Mistral5ModelConfiguration.all {
      let graph = DynamicGraph()
      DynamicGraph.setSeed(13)
      try graph.withNoGrad {
        func makeBuilder(indexed: Bool) -> ModelBuilder<(Int, Int)> {
          ModelBuilder<(Int, Int)> { shape, _ in
            let x = Input()
            let cache = [Input(), Input()]
            let out = Mistral5Attention(
              x, prefix: "attention", count: shape.0, cached: shape.1, cache: cache,
              indexed: indexed, configuration: config)
            return Model([x] + cache, [out])
          }
        }
        let dense = makeBuilder(indexed: false)
        let indexed = makeBuilder(indexed: true)
        func evaluate(_ chunks: [Int], sparse: Bool = false, initialize: Bool = false) throws
          -> [Float16]
        {
          let builder = sparse ? indexed : dense
          let firstWidth = sparse ? 512 : 256
          let secondWidth = sparse ? 128 : 256
          let k = graph.variable(.GPU(0), .NHWC(1, length, 1, firstWidth), of: Float16.self)
          let v = graph.variable(.GPU(0), .NHWC(1, length, 1, secondWidth), of: Float16.self)
          var start = 0
          var result = [Float16]()
          for n in chunks {
            let end = start + n
            let x = input(graph, start..<end, width: config.hiddenSize)
            let first = k.reshaped(.NHWC(1, end, 1, firstWidth))
            let second = v.reshaped(.NHWC(1, end, 1, secondWidth))
            if initialize && start == 0 {
              indexed.compile((n, start), inputs: [x, first, second])
              for name in ["attention.wqkv-", "attention.wo-"] {
                let parameter = try XCTUnwrap(indexed.parameters.first { $0.contains(name) })
                parameter.copy(from: try XCTUnwrap(dense.parameters.first { $0.contains(name) }))
              }
            }
            let y = builder((n, start), inputs: x, first, second)
            let cpu = y[0].as(of: Float16.self).toCPU()
            graph.joined()
            result += cpu.rawValue.withUnsafeBytes {
              Array($0.bindMemory(to: Float16.self))
            }
            start = end
          }
          return result
        }
        let full = try evaluate([length])
        let single = Array(repeating: 1, count: length)
        check(try evaluate([16, 15, 2]), full)
        check(try evaluate(single), full)
        // When every causal key is selected, the sparse and dense attention
        // graphs with the same projections must give the same result.
        check(try evaluate([length], sparse: true, initialize: true), full)
        check(try evaluate([16, 15, 2], sparse: true), full)
        check(try evaluate(single, sparse: true), full)
      }
    }
  }

  func testIndexerSelectsIndividualCachedRows() throws {
    let graph = DynamicGraph()
    try graph.withNoGrad {
      let start = 4103
      let n = 3
      let x = Input()
      let cache = Input()
      let indices = Mistral5Indexer(
        x, prefix: "indexer", count: n, cached: start, cache: cache, configuration: .nano)
      let indexer = Model([x, cache], [indices])
      var inputs = [Float16](repeating: 0, count: n * 3072)
      for i in 0..<n { inputs[i * 3072] = 1 }
      let tokens = graph.variable(Tensor<Float16>(inputs, .CPU, .WC(n, 3072)).toGPU(0))
      // Exactly 2048 odd-numbered keys have a positive score. All three
      // incoming tokens write zero keys, replacing the poisoned suffix.
      let length = start + n
      var keys = [Float16](repeating: 0, count: length * 128)
      for i in 0..<Mistral5ModelConfiguration.nano.indexerTopK { keys[(2 * i + 1) * 128] = 1 }
      for i in start..<length { keys[i * 128] = 10 }
      let buffer = graph.variable(Tensor<Float16>(keys, .CPU, .NHWC(1, length, 1, 128)).toGPU(0))
      indexer.compile(inputs: tokens, buffer)
      for (name, width) in [("wq_b", 512), ("weights_proj", 4), ("wk", 128)] {
        let parameter = try XCTUnwrap(indexer.parameters.first { $0.contains(".\(name)-") })
        var matrix = [Float16](repeating: 0, count: width * 3072)
        if name != "wk" { matrix[0] = 1 }
        parameter.copy(from: Tensor<Float16>(matrix, .CPU, .WC(width, 3072)))
      }
      let selected = indexer(inputs: tokens, buffer)[0].as(of: Int32.self).toCPU()
      graph.joined()
      let actual = selected.rawValue.withUnsafeBytes { Array($0.bindMemory(to: Int32.self)) }
      let expected = (0..<Mistral5ModelConfiguration.nano.indexerTopK).map { Int32(2 * $0 + 1) }
      for i in 0..<n {
        let offset = i * Mistral5ModelConfiguration.nano.indexerTopK
        XCTAssertTrue(
          actual[offset..<(offset + expected.count)].elementsEqual(expected),
          "Wrong rows for token \(i)")
      }
    }
  }

  func testIndexedAttentionCrossesSelectionLimit() throws {
    let graph = DynamicGraph()
    try graph.withNoGrad {
      let builder = ModelBuilder<(Int, Int)> { shape, _ in
        let x = Input()
        let cache = [Input(), Input()]
        let out = Mistral5Attention(
          x, prefix: "attention", count: shape.0, cached: shape.1, cache: cache, indexed: true,
          configuration: .nano)
        return Model([x] + cache, [out])
      }
      // Zero scores give uniform attention to the first 2048 causal rows.
      // The first two new values should contribute. Later ones must be
      // cached, but lose the tie at the selection boundary.
      let k = Mistral5ModelConfiguration.nano.indexerTopK
      let start = k - 2
      let values: [Float16] = [1, 2, 4, 8, 16]
      let length = start + values.count
      for chunks in [[values.count], [3, 2], Array(repeating: 1, count: values.count)] {
        var rows = [Float16](repeating: 0, count: length * 512)
        for i in start..<length { rows[i * 512 + 256] = -8192 }
        let kv = graph.variable(Tensor<Float16>(rows, .CPU, .NHWC(1, length, 1, 512)).toGPU(0))
        let keys = graph.variable(.GPU(0), .NHWC(1, length, 1, 128), of: Float16.self)
        keys.full(0)
        var offset = 0
        for n in chunks {
          var x = [Float16](repeating: 0, count: n * 3072)
          for i in 0..<n { x[i * 3072] = values[offset + i] }
          // MTP supplies an NC activation. Its indexer must use the same
          // channels-last layout as the target's packed K/V cache.
          let tokens = graph.variable(Tensor<Float16>(x, .CPU, .NC(n, 3072)).toGPU(0))
          let end = start + offset + n
          let first = kv.reshaped(.NHWC(1, end, 1, 512))
          let second = keys.reshaped(.NHWC(1, end, 1, 128))
          if n == values.count {
            builder.compile((n, start), inputs: [tokens, first, second])
            for (name, height, width) in [
              ("wqkv", 4608, 3072), ("wo", 3072, 4096), ("weights_proj", 4, 3072),
              ("wq_b", 512, 3072), ("wk", 128, 3072),
            ] {
              let parameter = try XCTUnwrap(builder.parameters.first { $0.contains(".\(name)-") })
              var matrix = [Float16](repeating: 0, count: height * width)
              if name == "wqkv" { matrix[(4096 + 256) * width] = Float16(k) }
              if name == "wo" { matrix[0] = 1 }
              parameter.copy(from: Tensor<Float16>(matrix, .CPU, .WC(height, width)))
            }
          }
          let result = builder((n, start + offset), inputs: tokens, first, second)[0]
            .as(of: Float16.self).toCPU()
          graph.joined()
          for i in 0..<n {
            let expected: Float = offset + i == 0 ? Float(k) / Float(k - 1) : 3
            XCTAssertEqual(Float(result[i, 0]), expected, accuracy: 0.004)
          }
          offset += n
        }
        let cached = kv.toCPU()
        graph.joined()
        for i in values.indices {
          XCTAssertEqual(cached[0, start + i, 0, 256], values[i] * Float16(k))
        }
      }
    }
  }

  func testDeltaProductOutputGate() throws {
    let graph = DynamicGraph()
    try graph.withNoGrad {
      let x = Input()
      let packed = Input()
      // Each token's 1,536 gate values follow Q, K and V in the input projection.
      let gate = packed.reshaped(
        .NHWC(1, 3, 24, 64), offset: [0, 0, 264, 0], strides: [3 * 18528, 18528, 64, 1])
      let norm = RMSNormAfterGate(epsilon: 1e-5, axis: [3], scaleAxis: [2, 3], name: "o_norm")
      let model = Model([x, packed], [norm(x, gate)])
      let values = (0..<(3 * 1536)).map { Float16(sin(Float($0) * 0.53)) }
      let projection = (0..<(3 * 18528)).map { Float16(3 * cos(Float($0) * 0.11)) }
      let scale = (0..<1536).map { 0.25 + Float($0) / 1536 }
      let input = graph.variable(Tensor<Float16>(values, .CPU, .NHWC(1, 3, 24, 64)).toGPU(0))
      let gates = graph.variable(Tensor<Float16>(projection, .CPU, .WC(3, 18528)).toGPU(0))
      model.compile(inputs: input, gates)
      let weight = try XCTUnwrap(model.parameters.first { $0.contains("o_norm-") })
      weight.copy(from: Tensor<Float>(scale, .CPU, .C(1536)))
      let actual = model(inputs: input, gates)[0].as(of: Float16.self).toCPU()
      graph.joined()
      var expected = values.indices.map { i -> Float in
        let z = Float(projection[(i / 1536) * 18528 + 16896 + i % 1536])
        return Float(values[i]) * z / (1 + exp(-z))
      }
      for start in stride(from: 0, to: values.count, by: 64) {
        let range = start..<(start + 64)
        let rms = sqrt(expected[range].reduce(0) { $0 + $1 * $1 } / 64 + 1e-5)
        for i in range { expected[i] *= scale[i % 1536] / rms }
      }
      check(
        actual.rawValue.withUnsafeBytes { $0.bindMemory(to: Float16.self).map { Float($0) } },
        expected, tolerance: 0.001)
    }
  }

  func testDeltaProductPrefillMatchesDecode() throws {
    for config in Mistral5ModelConfiguration.all {
      let graph = DynamicGraph()
      DynamicGraph.setSeed(17)
      try graph.withNoGrad {
        let builder = ModelBuilder<Int> { count, _ in
          let x = Input()
          let cache = (0..<4).map { _ in Input() }
          let out = Mistral5GDP(
            x, prefix: "attention", count: count, cache: cache, configuration: config)
          return Model([x] + cache, [out])
        }
        func evaluate(_ chunks: [Int], initialize: Bool) throws -> ([Float16], [Float]) {
          var conv = graph.variable(.GPU(0), .NHWC(1, 3, 1, config.linearConvDim), of: Float16.self)
          var state = graph.variable(.GPU(0), .NHWC(1, config.linearHeads, 64, 128), of: Float.self)
          var nextConv = graph.variable(like: conv)
          var nextState = graph.variable(like: state)
          conv.full(0)
          state.full(0)
          var start = 0
          var result = [Float16]()
          for n in chunks {
            let x = input(graph, start..<(start + n), width: config.hiddenSize)
            let inputs: [DynamicGraph.AnyTensor] = [conv, state, nextConv, nextState]
            if initialize && start == 0 {
              builder.compile(n, inputs: [x] + inputs)
              for (key, count, value) in [
                ("decay.dt_bias", config.linearHeads, -1.0), ("decay.A", config.linearHeads, 0.5),
                ("o_norm", config.linearValueDim, 1.0),
              ] {
                let weight = try XCTUnwrap(builder.parameters.first { $0.contains(key) })
                weight.copy(
                  from: Tensor<Float>(Array(repeating: Float(value), count: count), .CPU, .C(count))
                )
              }
            }
            let y = builder(n, inputs: x, inputs)
            let cpu = y[0].as(of: Float16.self).toCPU()
            graph.joined()
            result += cpu.rawValue.withUnsafeBytes {
              Array($0.bindMemory(to: Float16.self))
            }
            swap(&conv, &nextConv)
            swap(&state, &nextState)
            start += n
          }
          let cpuState = state.toCPU()
          graph.joined()
          return (
            result, cpuState.rawValue.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
          )
        }
        let full = try evaluate([length], initialize: true)
        // Exercise both sides of the 16-token paired-column prefill threshold.
        for chunks in [[16, 15, 2], Array(repeating: 1, count: length)] {
          let split = try evaluate(chunks, initialize: false)
          check(split.0, full.0)
          check(split.1, full.1)
        }
        // With zero projections, the state changes only by exp(logDecay)
        // once per token. Drive the unbounded value below Flash's floor.
        let bias = try XCTUnwrap(builder.parameters.first { $0.contains("decay.dt_bias") })
        bias.copy(
          from: Tensor<Float>(
            Array(repeating: 60, count: config.linearHeads), .CPU, .C(config.linearHeads)))
        let zero = graph.variable(.GPU(0), .WC(1, config.hiddenSize), of: Float16.self)
        let conv = graph.variable(.GPU(0), .NHWC(1, 3, 1, config.linearConvDim), of: Float16.self)
        let state = graph.variable(.GPU(0), .NHWC(1, config.linearHeads, 64, 128), of: Float.self)
        zero.full(0)
        conv.full(0)
        state.full(1)
        let nextState = graph.variable(like: state)
        _ = builder(1, inputs: zero, conv, state, graph.variable(like: conv), nextState)
        let value = nextState.toCPU()
        graph.joined()
        let expected = exp(Float(config == .flash ? -20 : -30))
        XCTAssertEqual(value[0, 0, 0, 0], expected, accuracy: expected * 1e-4)
      }
    }
  }

  func testRouterBiasSpace() {
    let graph = DynamicGraph()
    graph.withNoGrad {
      for config in Mistral5ModelConfiguration.all {
        for count in [1, 3] {
          let x = Input()
          let bias = Input()
          let latent = Input()
          let route = Mistral5Routing(x, bias: bias, latent: latent, configuration: config)
          let model = Model([x, bias, latent], [route[1], route[2], route[3], route[4]])
          // Each token chooses nine distinct experts and one shared expert. Expert 10 beats
          // 9 only if the bias is added after the sigmoid. It never changes the weight.
          var logits = [Float](repeating: -10, count: count * config.expertCount)
          var biases = [Float](repeating: 0, count: config.expertCount)
          biases[10] = 0.4
          for row in 0..<count {
            let base = row * config.expertCount
            for i in 0..<9 { logits[base + 16 * row + i] = 4 }
            logits[base + 9] = 1
            logits[base + 10] = 0
          }
          let activation = graph.variable(
            .GPU(0), .WC(count, config.expertLatentSize), of: Float.self)
          activation.full(1)
          let result = model(
            inputs: graph.variable(
              Tensor<Float>(logits, .CPU, .WC(count, config.expertCount)).toGPU(0)),
            graph.variable(Tensor<Float>(biases, .CPU, .C(config.expertCount)).toGPU(0)), activation
          )
          let weights = result[0].as(of: Float.self).toCPU()
          let tokens = result[1].as(of: Int32.self).toCPU()
          let experts = result[2].as(of: Int32.self).toCPU()
          let counts = result[3].as(of: Int32.self).toCPU()
          graph.joined()
          let selected = experts.rawValue.withUnsafeBytes { Array($0.bindMemory(to: Int32.self)) }
          let sizes = counts.rawValue.withUnsafeBytes { Array($0.bindMemory(to: Int32.self)) }
          let rows = tokens.rawValue.withUnsafeBytes { Array($0.bindMemory(to: Int32.self)) }
          let actual = weights.rawValue.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
          let ids = zip(selected, sizes).flatMap { Array(repeating: Int($0), count: Int($1)) }
          XCTAssertEqual(ids.count, count * config.routedExperts)
          if count > 1 { XCTAssertEqual(ids, ids.sorted()) }
          let shared = config == .nano ? 10 : 9
          for row in 0..<count {
            let indices = rows.indices.filter { rows[$0] == Int32(row) }
            let expected = (0..<9).map { 16 * row + $0 } + [shared]
            XCTAssertEqual(indices.map { ids[$0] }.sorted(), expected.sorted())
            let scores = indices.map { 1 / (1 + exp(-logits[row * config.expertCount + ids[$0]])) }
            let total = scores.reduce(0, +)
            for (i, score) in zip(indices, scores) {
              XCTAssertEqual(actual[i], config.routedScale * score / total, accuracy: 1e-5)
            }
          }
        }
      }
    }
  }

  func testCappedSquaredReLU() {
    let graph = DynamicGraph()
    graph.withNoGrad {
      func activation() -> Model {
        let x = Input()
        return Model([x], [Mistral5Activation(x, configuration: .nano)])
      }
      let values = (0..<4096).map { Float($0 - 2048) / 32 }
      let expected = values.map { value -> Float in
        let y = 16 * tanh(max(0, value) / 16)
        return y * y
      }
      let input = graph.variable(Tensor<Float>(values, .CPU, .WC(1, 4096)).toGPU(0))
      let actual = activation()(inputs: input)[0].as(of: Float.self).toCPU()
      let halfInput = graph.variable(
        Tensor<Float16>(values.map { Float16($0) }, .CPU, .WC(1, 4096)).toGPU(0))
      let half = activation()(inputs: halfInput)[0].as(of: Float16.self).toCPU()
      graph.joined()
      check(
        actual.rawValue.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }, expected,
        tolerance: 1e-6)
      check(
        half.rawValue.withUnsafeBytes { $0.bindMemory(to: Float16.self).map { Float($0) } },
        expected, tolerance: 0.001)
    }
  }

  func testResidualConnections() throws {
    let graph = DynamicGraph()
    let width = 3072
    let readWeights: [Float] = [0.25, 0.5, 0.75]
    let writeWeights: [Float] = [0.5, 1, 1.5]
    let retentionWeights: [Float] = [0.925, 0.95, 0.975]
    let scale = (0..<width).map { 0.5 + Float($0 % 31) / 32 }
    let stream = (0..<(length * 3 * width)).map { sin(Float($0) * 0.823) }
    let delta = (0..<(length * width)).map { Float16(cos(Float($0) * 0.19)) }
    let extra = (0..<(length * width)).map { Float16(sin(Float($0) * 0.76)) }
    try graph.withNoGrad {
      for useAddend in [false, true] {
        let builder = ModelBuilder<Int> { _, _ in
          let x = Input()
          let update = Input()
          let addend = useAddend ? Input() : nil
          let written = Mistral5Write(
            x, prefix: "connection", update: update,
            addend: addend, configuration: .nano)
          let read = Mistral5Read(
            written, reader: "reader", norm: "norm", outputHalf: useAddend,
            configuration: .nano)
          return Model([x, update] + [addend].compactMap { $0 }, [written, read])
        }
        for count in [length, 1] {
          let x = graph.variable(
            Tensor<Float>(
              Array(stream.prefix(count * 3 * width)),
              kind: .CPU, format: .NHWC, shape: [count, 3, width]
            ).toGPU(0))
          var inputs: [DynamicGraph.AnyTensor] = [
            graph.variable(
              Tensor<Float16>(Array(delta.prefix(count * width)), .CPU, .WC(count, width)).toGPU(0))
          ]
          if useAddend {
            inputs.append(
              graph.variable(
                Tensor<Float16>(Array(extra.prefix(count * width)), .CPU, .WC(count, width)).toGPU(
                  0)))
          }
          if count == length {
            builder.compile(count, inputs: [x] + inputs)
            let norm = try XCTUnwrap(builder.parameters.first { $0.contains("norm-") })
            norm.copy(from: Tensor<Float>(scale, .CPU, .WC(1, width)))
            for (key, weights) in [
              ("read_weight", readWeights), ("write_weight", writeWeights),
              ("retention_weight", retentionWeights),
            ] {
              let parameter = try XCTUnwrap(builder.parameters.first { $0.contains(key) })
              parameter.copy(from: Tensor<Float>(weights, .CPU, .C(3)))
            }
          }
          let output = builder(count, inputs: x, inputs)
          let written = output[0].as(of: Float.self).toCPU()
          let read = useAddend ? nil : output[1].as(of: Float.self).toCPU()
          let half = useAddend ? output[1].as(of: Float16.self).toCPU() : nil
          graph.joined()
          var expected = [Float](repeating: 0, count: count * 3 * width)
          var normalized = [Float](repeating: 0, count: count * width)
          for t in 0..<count {
            for s in 0..<3 {
              for j in 0..<width {
                let k = t * width + j
                let i = (t * 3 + s) * width + j
                let update = Float(delta[k]) + (useAddend ? Float(extra[k]) : 0)
                expected[i] = retentionWeights[s] * stream[i] + writeWeights[s] * update
                normalized[k] += readWeights[s] * expected[i]
              }
            }
            let range = t * width..<(t + 1) * width
            let energy = normalized[range].reduce(0) { $0 + $1 * $1 }
            let rms = sqrt(energy / Float(width) + 1e-5)
            for j in 0..<width { normalized[t * width + j] *= scale[j] / rms }
          }
          check(
            written.rawValue.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }, expected,
            tolerance: 1e-5)
          if let read = read {
            check(
              read.rawValue.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }, normalized,
              tolerance: 1e-5)
          } else if let half = half {
            check(
              half.rawValue.withUnsafeBytes { $0.bindMemory(to: Float16.self).map { Float($0) } },
              normalized, tolerance: 0.0005)
          }
        }
      }
    }
  }
}
