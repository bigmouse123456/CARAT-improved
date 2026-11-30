import hashlib
import json
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
plan = json.loads((root / 'plan.json').read_text())
old = root.parent / plan['reference_run']
src = old / 'source_code'
paths = {*root.glob('*.py'), root / 'launch.sh', root / 'plan.json', *src.rglob('*.py'),
         *(src / 'models/configs').glob('*.json'), old / 'plan.json', old / 'c0-reference/plan.json',
         old / f"seed{plan['seed']}/Full/history.json", old / f"seed{plan['seed']}/Full/test-results.json", old / 'c0-u2-test-results.json'}
expected = ''.join(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {os.path.relpath(path, root)}\n' for path in sorted(paths))
manifest = root / 'source-sha256.txt'
if sys.argv[1:] == ['--seal']:
    manifest.write_text(expected)
elif sys.argv[1:] or manifest.read_text() != expected:
    raise SystemExit('Source/plan/dependency manifest mismatch')
print(f'Manifest OK: {len(paths)} files')
