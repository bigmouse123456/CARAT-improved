import hashlib
import json
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
old = root.parent / json.loads((root / 'plan.json').read_text())['reference_run']
src = old / 'source_code'
paths = {*root.glob('*.py'), root / 'launch.sh', root / 'plan.json', *src.rglob('*.py'),
         *(src / 'models/configs').glob('*.json'), old / 'plan.json', old / 'c0-reference/plan.json',
         old / 'seed1/Full/history.json', old / 'seed1/Full/test-results.json', old / 'c0-u2-test-results.json'}
expected = ''.join(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {os.path.relpath(path, root)}\n' for path in sorted(paths))
manifest = root / 'source-sha256.txt'
if sys.argv[1:] == ['--seal']:
    manifest.write_text(expected)
elif sys.argv[1:] or manifest.read_text() != expected:
    raise SystemExit('Source/plan/dependency manifest mismatch')
print(f'Manifest OK: {len(paths)} files')
