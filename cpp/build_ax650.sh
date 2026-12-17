#!/usr/bin/env bash
# Cross-compile the Euphon VAD-R C++ runtime for AX650N.
set -euo pipefail
CPP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${CPP_DIR}/build/ax650"
TOOLCHAIN_ROOT="${TOOLCHAIN_ROOT:-/ai_data/AX615/hy/workspace/third_party/gcc-arm-9.2-2019.12-x86_64-aarch64-none-linux-gnu}"
BSP_DIR="${BSP_DIR:-/ai_data/AX615/hy/workspace/third_party/ax650n_bsp_sdk/msp/out}"

for f in "${TOOLCHAIN_ROOT}/bin/aarch64-none-linux-gnu-g++" "${BSP_DIR}/include/ax_engine_api.h"; do
  [[ -e "$f" ]] || { echo "ERROR: missing $f" >&2; exit 2; }
done

rm -rf "$BUILD_DIR" && mkdir -p "$BUILD_DIR"
cmake -S "$CPP_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
    -DCMAKE_C_COMPILER="${TOOLCHAIN_ROOT}/bin/aarch64-none-linux-gnu-gcc" \
    -DCMAKE_CXX_COMPILER="${TOOLCHAIN_ROOT}/bin/aarch64-none-linux-gnu-g++" \
    -DBSP_DIR="$BSP_DIR" -DTARGET_NAME=euphon_ax650
cmake --build "$BUILD_DIR" -j"$(nproc)"
mkdir -p "$CPP_DIR/bin"
cp "$BUILD_DIR/euphon_ax650" "$CPP_DIR/bin/euphon_ax650"
"${TOOLCHAIN_ROOT}/bin/aarch64-none-linux-gnu-strip" --strip-unneeded "$CPP_DIR/bin/euphon_ax650" || true
echo "Built: $CPP_DIR/bin/euphon_ax650"
