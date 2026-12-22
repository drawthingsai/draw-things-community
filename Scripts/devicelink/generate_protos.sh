#!/usr/bin/env bash
# Regenerates Device Access's protocol code with the protoc-gen-swift and protoc-gen-grpc-swift
# pinned in Bazel, so the generated code matches the SwiftProtobuf and gRPC runtimes: the room's
# messages in Libraries/DeviceLink/Sources/Generated, and the transport tests' service in
# Libraries/DeviceLink/Tests/Generated.
set -euo pipefail

GIT_ROOT=$(git rev-parse --show-toplevel)
cd "$GIT_ROOT"

bazel build @SwiftProtobuf//:protoc-gen-swift @grpc-swift//:protoc-gen-grpc-swift
PLUGIN="$(bazel cquery @SwiftProtobuf//:protoc-gen-swift --output=files 2>/dev/null)"
GRPC_PLUGIN="$(bazel cquery @grpc-swift//:protoc-gen-grpc-swift --output=files 2>/dev/null)"

protoc \
  --plugin=protoc-gen-swift="$GIT_ROOT/$PLUGIN" \
  --swift_out=Libraries/DeviceLink/Sources/Generated \
  --swift_opt=Visibility=Public \
  --proto_path=Libraries/DeviceLink/Protos \
  Libraries/DeviceLink/Protos/*.proto

TESTS=Libraries/DeviceLink/Tests
protoc \
  --plugin=protoc-gen-swift="$GIT_ROOT/$PLUGIN" \
  --plugin=protoc-gen-grpc-swift="$GIT_ROOT/$GRPC_PLUGIN" \
  --swift_out="$TESTS/Generated" \
  --grpc-swift_out="$TESTS/Generated" \
  --proto_path="$TESTS/Protos" \
  "$TESTS/Protos/echo.proto"
