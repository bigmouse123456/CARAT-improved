"""Generate explicitly, verify without rewriting; require complete local code inventory."""
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def inventory(root=ROOT):
    files = {p.relative_to(root).as_posix() for p in root.glob('*.py')}
    files.add('plan.json')
    for folder in ('source_code', 'experiment_tools', 'c0-reference'):
        for path in (root / folder).rglob('*'):
            if path.is_file() and path.suffix in ('.py', '.json') and '__pycache__' not in path.parts:
                files.add(path.relative_to(root).as_posix())
    return sorted(files)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(root=ROOT):
    lines = [f'{digest(root / name)}  {name}\n' for name in inventory(root)]
    (root / 'source-sha256.txt').write_text(''.join(lines))


def verify_manifest(root=ROOT):
    recorded = {}
    for line in (root / 'source-sha256.txt').read_text().splitlines():
        checksum, name = line.split('  ', 1)
        if name in recorded:
            raise ValueError(f'Duplicate manifest entry: {name}')
        recorded[name] = checksum
    expected = set(inventory(root))
    if set(recorded) != expected:
        raise ValueError(f'Manifest inventory mismatch: missing={sorted(expected-set(recorded))}, '
                         f'extra={sorted(set(recorded)-expected)}')
    for name, checksum in recorded.items():
        if digest(root / name) != checksum:
            raise ValueError(f'Source checksum mismatch: {name}')
    return len(recorded)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true', help='Explicitly regenerate after reviewed edits')
    args = parser.parse_args()
    if args.write:
        write_manifest()
    print(f'Verified {verify_manifest()} source/config files')
