#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python=${PYTHON:-python3}
"$python" manifest.py
export CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=$("$python" -c 'import json; print(json.load(open("plan.json"))["physical_gpu_uuid"])')
export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
"$python" run_unfreeze_ende.py verify
exec "$python" run_unfreeze_ende.py run
