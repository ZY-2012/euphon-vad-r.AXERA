#!/usr/bin/env bash
# Check the AX650 package (C++ binary + Python SDK + NPU3/NPU1 models).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ok=1
for f in models/euphon-vad-r.axmodel models/euphon-vad-r_npu1.axmodel models/config.json \
         python/euphon_vadr_ax/engine.py python/euphon_vadr_ax/listener.py \
         python/demo.py samples/input_user.wav; do
  if [ -f "$ROOT/$f" ]; then echo "  ok  $f"; else echo " MISS $f"; ok=0; fi
done
[ -x "$ROOT/bin/euphon_ax650" ] && echo "  ok  bin/euphon_ax650" || { echo " MISS bin/euphon_ax650"; ok=0; }
if python3 -c "import numpy" >/dev/null 2>&1; then echo "  ok  python numpy"; else echo " WARN python numpy not importable (required for Python SDK only)"; fi
if python3 -c "import axengine" >/dev/null 2>&1; then echo "  ok  python axengine"; else echo " WARN python axengine not importable (required for Python SDK only)"; fi
[ "$ok" = "1" ] || { echo "package incomplete"; exit 1; }
echo "OK: $ROOT"
echo "Quick test (C++, NPU3 default): bash run_ax650.sh samples/input_user.wav --summary"
