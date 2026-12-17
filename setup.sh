#!/usr/bin/env bash
# Check the AX650 package (model + Python SDK + board runtime).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ok=1
for f in models/euphon-vad-r.axmodel models/config.json \
         python/euphon_vadr_ax/engine.py python/euphon_vadr_ax/listener.py \
         python/demo.py samples/input_user.wav; do
  if [ -f "$ROOT/$f" ]; then echo "  ok  $f"; else echo " MISS $f"; ok=0; fi
done
if python3 -c "import numpy" >/dev/null 2>&1; then echo "  ok  python numpy"; else echo " MISS python numpy"; ok=0; fi
if python3 -c "import axengine" >/dev/null 2>&1; then echo "  ok  python axengine"; else echo " MISS python axengine (run on AX650 board)"; ok=0; fi
[ "$ok" = "1" ] || { echo "package incomplete"; exit 1; }
echo "OK: $ROOT"
echo "Quick test: bash run_ax650.sh samples/input_user.wav --summary"
