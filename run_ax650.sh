#!/usr/bin/env bash
# Euphon VAD-R AX650 runner. NPU3 by default, C++ by default; --npu1 selects NPU1 model, --python uses Python SDK.
#   bash run_ax650.sh user.wav [--agent agent.wav] [--summary] [--bench N] [--npu1] [--python]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
args=()
use_py=0
model="$ROOT/models/euphon-vad-r.axmodel"
for a in "$@"; do
  case "$a" in
    --python) use_py=1 ;;
    --npu1) model="$ROOT/models/euphon-vad-r_npu1.axmodel" ;;
    --npu3) model="$ROOT/models/euphon-vad-r.axmodel" ;;
    *) args+=("$a") ;;
  esac
done
if [ ${#args[@]} -lt 1 ]; then
  echo "usage: bash run_ax650.sh user.wav [--agent agent.wav] [--summary] [--bench N] [--npu1] [--python]" >&2
  exit 1
fi
export LD_LIBRARY_PATH="/soc/lib:/opt/lib:${LD_LIBRARY_PATH:-}"
if [ "$use_py" = "1" ] || [ ! -x "$ROOT/bin/euphon_ax650" ]; then
  exec python3 "$ROOT/python/demo.py" "${args[@]}" \
    --model "$model" --config "$ROOT/models/config.json"
fi
exec "$ROOT/bin/euphon_ax650" --model "$model" --config "$ROOT/models/config.json" "${args[@]}"
