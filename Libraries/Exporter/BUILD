load("@build_bazel_rules_swift//swift:swift.bzl", "swift_library", "swift_test")

swift_library(
    name = "Exporter",
    srcs = glob(["Sources/**/*.swift"]),
    module_name = "Exporter",
    visibility = ["//visibility:public"],
    deps = [
        "//Libraries/SwiftDiffusion",
        "@ccv//lib:ccv",
        "@s4nnc//nnc",
        "@swift-atomics//:SwiftAtomics",
    ],
)

swift_test(
    name = "VideoExporterTests",
    srcs = ["Tests/VideoExporterTests.swift"],
    deps = [
        ":Exporter",
        "//Libraries/SwiftDiffusion",
        "@s4nnc//nnc",
    ],
)
