load("@build_bazel_rules_swift//swift:swift.bzl", "swift_library", "swift_test")

swift_library(
    name = "SwiftLLM",
    srcs = glob(["Sources/**/*.swift"]),
    module_name = "LLM",
    visibility = ["//visibility:public"],
    deps = [
        "//Libraries/Tokenizer",
        "@ccv//lib:ccv",
        "@s4nnc//nnc",
    ],
)

swift_test(
    name = "DeepSeek4RotaryEmbeddingTests",
    srcs = ["Tests/DeepSeek4RotaryEmbeddingTests.swift"],
    deps = [
        ":SwiftLLM",
        "@s4nnc//nnc",
    ],
)

swift_test(
    name = "GLM5_3VisionTests",
    srcs = ["Tests/GLM5_3VisionTests.swift"],
    tags = [
        "manual",
        "requires-gpu",
    ],
    deps = [
        ":SwiftLLM",
        "@s4nnc//nnc",
    ],
)

swift_test(
    name = "PerplexityDeciderFlashDecisionTests",
    srcs = ["Tests/PerplexityDeciderFlashDecisionTests.swift"],
    tags = [
        "manual",
        "requires-gpu",
    ],
    deps = [
        ":SwiftLLM",
        "@s4nnc//nnc",
    ],
)

swift_test(
    name = "Mistral5Tests",
    srcs = [
        "Sources/Models/Mistral5.swift",
        "Tests/Mistral5Tests.swift",
    ],
    tags = [
        "manual",
        "requires-gpu",
    ],
    deps = [
        "@ccv//lib:ccv",
        "@s4nnc//nnc",
    ],
)

swift_test(
    name = "Mistral5VisionTests",
    srcs = ["Tests/Mistral5VisionTests.swift"],
    deps = [
        ":SwiftLLM",
        "@s4nnc//nnc",
    ],
)

swift_test(
    name = "Qwen3_5TextGenerationTests",
    srcs = ["Tests/Qwen3_5TextGenerationTests.swift"],
    tags = [
        "manual",
        "requires-gpu",
    ],
    deps = [
        ":SwiftLLM",
        "@s4nnc//nnc",
    ],
)

swift_test(
    name = "GLM5_3IndexerTests",
    srcs = ["Tests/GLM5_3IndexerTests.swift"],
    deps = [
        ":SwiftLLM",
        "@s4nnc//nnc",
    ],
)
