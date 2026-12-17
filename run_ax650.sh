#!/usr/bin/env bash
# Euphon VAD-R AX650 runner. C++ by default; --python uses Python SDK.
#   bash run_ax650.sh user.wav [--agent agent.wav] [--summary] [--bench N]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
args=()
use_py=0
for a in "$@"; do
  if [ "$a" = "--python" ]; then use_py=1; else args+=("$a"); fi
done
if [ ${#args[@]} -lt 1 ]; then
  echo "usage: bash run_ax650.sh user.wav [--agent agent.wav] [--summary] [--bench N] [--python]" >&2
  exit 1
fi
export LD_LIBRARY_PATH="/soc/lib:/opt/lib:${LD_LIBRARY_PATH:-}"
if [ "$use_py" = "1" ] || [ ! -x "$ROOT/bin/euphon_ax650" ]; then
  exec python3 "$ROOT/python/demo.py" "${args[@]}" \
    --model "$ROOT/models/euphon-vad-r.axmodel" --config "$ROOT/models/config.json"
fi
exec "$ROOT/bin/euphon_ax650" \
  --model "$ROOT/models/euphon-vad-r.axmodel" --config "$ROOT/models/config.json" "${args[@]}"
