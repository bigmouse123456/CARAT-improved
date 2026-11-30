import hashlib
import json
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
plan = json.loads((root / 'plan.json').read_text())
ref = root.parent / plan['reference_run']
src = ref / 'source_code'
paths = {
    *root.glob('*.py'), root / 'launch.sh', root / 'plan.json',
    src / 'models/hyper_p1_paper_ablation.py',
    src / 'models/hyper_direct_p1_unified_asym.py',
    src / 'models/alpha_es_neighbors.py',
    src / 'models/alpha_generator.py',
    src / 'models/c0_gated_lsr.py',
    src / 'models/models.py',
    src / 'train_alpha_hmg_slot.py',
    src / 'train_alpha_residual.py',
    src / 'train_paired_heads.py',
    ref / 'seed1/Full/history.json',
    ref / 'seed1/Full/test-results.json',
    ref / 'c0-u2-test-results.json',
}
expected = ''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {os.path.relpath(p, root)}\n' for p in sorted(paths))
manifest = root / 'source-sha256.txt'
if sys.argv[1:] == ['--seal']:
    manifest.write_text(expected)
elif sys.argv[1:] or manifest.read_text() != expected:
    raise SystemExit('Manifest mismatch')
print(f'Manifest OK: {len(paths)} files')
