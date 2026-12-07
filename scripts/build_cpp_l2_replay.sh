#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLI_OUTPUT="${1:-$ROOT_DIR/build/l2_replay}"
CXX="${CXX:-c++}"

UNAME_S="$(uname -s)"
if [[ "$UNAME_S" == "Darwin" ]]; then
    LIB_OUTPUT="$ROOT_DIR/cpp/libl2_replay.dylib"
    SHARED_FLAGS=(-dynamiclib -install_name "@rpath/libl2_replay.dylib")
else
    LIB_OUTPUT="$ROOT_DIR/cpp/libl2_replay.so"
    SHARED_FLAGS=(-shared)
fi

COMMON_FLAGS=(-std=c++17 -O3 -ffp-contract=off -Wall -Wextra)

mkdir -p "$(dirname "$CLI_OUTPUT")"
mkdir -p "$(dirname "$LIB_OUTPUT")"

"$CXX" "${COMMON_FLAGS[@]}" -fPIC "${SHARED_FLAGS[@]}" \
    "$ROOT_DIR/cpp/l2_replay.cpp" -o "$LIB_OUTPUT"

"$CXX" "${COMMON_FLAGS[@]}" -DL2_REPLAY_BUILD_CLI \
    "$ROOT_DIR/cpp/l2_replay.cpp" -o "$CLI_OUTPUT"

echo "$LIB_OUTPUT"
echo "$CLI_OUTPUT"
