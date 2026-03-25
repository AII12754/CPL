#!/usr/bin/env bash
# Generate Python gRPC stubs from proto/pipeline.proto
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
PROTO_DIR="$PROJECT_ROOT/proto"
OUT_DIR="$PROJECT_ROOT/src/cpl/communication/_generated"

mkdir -p "$OUT_DIR"
touch "$OUT_DIR/__init__.py"

python -m grpc_tools.protoc \
    -I "$PROTO_DIR" \
    --python_out="$OUT_DIR" \
    --grpc_python_out="$OUT_DIR" \
    "$PROTO_DIR/pipeline.proto"

# Fix relative import in generated grpc file
if [[ "$OSTYPE" == "darwin"* ]]; then
    sed -i '' 's/^import pipeline_pb2/from . import pipeline_pb2/' "$OUT_DIR/pipeline_pb2_grpc.py"
else
    sed -i 's/^import pipeline_pb2/from . import pipeline_pb2/' "$OUT_DIR/pipeline_pb2_grpc.py"
fi

echo "Proto stubs generated in $OUT_DIR"
