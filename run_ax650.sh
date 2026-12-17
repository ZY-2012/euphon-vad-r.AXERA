#!/usr/bin/env bash
# Euphon VAD-R AX650 runner (Python NPU SDK).
#   bash run_ax650.sh user.wav [--agent agent.wav] [--summary] [--bench N] [--dump out.npz]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ $# -lt 1 ]; then
  echo "usage: bash run_ax650.sh user.wav [--agent agent.wav] [--summary] [--bench N]" >&2
  exit 1
fi
exec python3 "$ROOT/python/demo.py" "$@" --model "$ROOT/models/euphon-vad-r.axmodel" --config "$ROOT/models/config.json"
