#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python=${PYTHON:-python3}
"$python" manifest.py
export CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=$("$python" -c 'import json;print(json.load(open("plan.json"))["gpu_uuid"])')
export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
case "${1:-}" in
  --verify-only|--preflight|--train) exec "$python" experiment.py "$1" ;;
  '') "$python" experiment.py --verify-only; "$python" experiment.py --preflight; exec "$python" experiment.py --train ;;
  *) exit 2 ;;
esac
