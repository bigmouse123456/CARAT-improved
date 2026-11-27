"""Prepare or execute paired CARAT/CARAT+RM experiments. No work runs on import."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from validation_protocol import AUTHOR, FULL, apply_validation_policy, metadata

ROOT = Path('/home/lyz/CARAT_experiments')
REPO = Path('/home/lyz/CARAT')
PYTHON = '/home/lyz/.conda/envs/carat/bin/python'
BASELINES = {'mosei': ROOT / 'aligned_baseline', 'm3ed': ROOT / 'm3ed_baseline'}
SAMPLES = {'mosei': 4659, 'm3ed': 179}


def replace_argument(args, key, value):
    result = []
    i = 0
    while i < len(args):
        if args[i] == key:
            i += 2
        elif args[i].startswith(key + '='):
            i += 1
        else:
            result.append(args[i])
            i += 1
    return result + [key, str(value)]


def build_plan(config, output):
    if config['stage'] not in ('screening', 'confirmation'):
        raise ValueError('Unknown experiment stage.')
    seeds = config['seeds']
    if not seeds or len(seeds) != len(set(seeds)) or any(not isinstance(s, int) or s < 0 for s in seeds):
        raise ValueError('Use distinct nonnegative paired seeds.')
    if config['stage'] == 'confirmation' and len(seeds) < 3:
        raise ValueError('Confirmation requires at least three seeds.')
    if config['epochs'] < 1 or not 0 < config['rm_probability'] <= 1:
        raise ValueError('Invalid epoch budget or RM probability.')
    if not config['datasets'] or len(set(config['datasets'])) != len(config['datasets']):
        raise ValueError('Choose distinct datasets.')
    jobs = []
    for dataset in config['datasets']:
        base = BASELINES[dataset]
        original = json.loads((base / 'command.json').read_text())
        args = original[original.index(str(REPO / 'main.py')) + 1:]
        for seed in seeds:
            for variant, probability in [('carat', 0.), ('carat_rm', config['rm_probability'])]:
                directory = output / dataset / f'seed_{seed}' / variant
                updated = list(args)
                gpu = config.get('gpu_by_dataset_seed', {}).get(dataset, {}).get(
                    str(seed), config.get('gpu_by_dataset', {}).get(dataset, config['gpu_id']))
                overrides = {'--epochs': config['epochs'], '--seed': seed,
                             '--gpu_id': gpu,
                             '--dataset': dataset, '--rm_prob': probability,
                             '--rm_seed': seed + config['training_mask_seed_offset'],
                             '--output_dir': directory / 'checkpoints'}
                for key, value in overrides.items():
                    updated = replace_argument(updated, key, value)
                updated = apply_validation_policy(updated, config.get('validation_protocol', AUTHOR))
                masks = output / 'shared_masks' / (dataset + '.npz')
                evaluation = [PYTHON, '-u', str(ROOT / 'evaluate_missing.py'), '--baseline', str(directory),
                              '--output', str(directory / 'evaluation'), '--dataset', dataset, '--masks', str(masks)]
                jobs.append(dict(dataset=dataset, seed=seed, variant=variant, rm_probability=probability,
                                 alignment='aligned' if '--aligned' in updated else 'unaligned',
                                 **metadata(updated),
                                 directory=str(directory), command=[PYTHON, '-u', str(REPO / 'main.py')] + updated,
                                 evaluation_command=evaluation))
    return jobs


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_masks(config, output, jobs):
    import numpy as np
    folder = output / 'shared_masks'
    folder.mkdir()
    for dataset in config['datasets']:
        size = SAMPLES[dataset]
        masks = {name: np.tile(np.array([m in name for m in 'TAV'], dtype=np.bool_), (size, 1))
                 for name in ('TAV', 'TA', 'TV', 'AV', 'T', 'A', 'V')}
        rng = np.random.default_rng(config['test_mask_seed'])
        order, dropped = rng.permutation(size), rng.integers(0, 3, size)
        for rate in config['test_missing_rates']:
            if not 0 < rate <= 1:
                raise ValueError('Test missing rates must lie in (0,1].')
            mask = np.ones((size, 3), dtype=np.bool_)
            selected = order[:round(size * rate)]
            mask[selected, dropped[selected]] = False
            name = f'random_{rate:g}'
            if name in masks:
                raise ValueError('Duplicate test rate.')
            masks[name] = mask
        target = folder / (dataset + '.npz')
        np.savez_compressed(target, **masks)
        job = next(job for job in jobs if job['dataset'] == dataset)
        args = job['command']
        data_path = args[args.index('--data_path') + 1]
        metadata = dict(dataset=dataset, samples=size, modality_order=['T', 'A', 'V'],
                        mask_seed=config['test_mask_seed'], sha256=file_hash(target),
                        source_data_path=data_path, source_data_sha256=file_hash(data_path),
                        sample_order='original test dataset order; no shuffle, no dropped samples',
                        random_rate_definition='round(rate*N) samples each drop exactly one uniform modality; nested sample sets',
                        test_missing_rates=config['test_missing_rates'])
        target.with_suffix('.json').write_text(json.dumps(metadata, indent=2))


def collect_training_results(directory, job, epochs):
    text = (directory / 'console.log').read_text()
    stage, epoch = None, None
    validation, test = [], None
    for line in text.splitlines():
        match = re.search(r'Epoch (\d+)/\d+ Finished', line)
        if match:
            epoch = int(match[1])
        if 'Running valing' in line:
            stage = 'valid'
        if 'Running testing' in line:
            stage = 'test'
        match = re.search(r'res: f1 (\d+\.\d+),\s*p (\d+\.\d+),\s*r (\d+\.\d+),\s*acc (\d+\.\d+)', line)
        if match and stage:
            row = dict(epoch=epoch, micro_f1=float(match[1]), micro_precision=float(match[2]),
                       micro_recall=float(match[3]), sample_jaccard=float(match[4]))
            if stage == 'valid':
                validation.append(row)
            else:
                test = row
            stage = None
    if len(validation) != epochs or test is None:
        raise ValueError('Incomplete training or test log.')
    # Use the checkpoint path chosen by main.py itself, not rounded log scores.
    selected = re.findall(r'The best model is: (.*), the f1 is:', text)
    checkpoint = Path(selected[-1])
    if not checkpoint.is_file():
        raise ValueError('Best checkpoint does not exist.')
    index = int(re.search(r'pytorch_model_(\d+)\.bin\.$', checkpoint.name)[1])
    best = next(row for row in validation if row['epoch'] == index + 1)
    test['evaluated_after_epoch'] = test.pop('epoch')
    test['checkpoint_epoch'] = best['epoch']
    result = dict(best_checkpoint=str(checkpoint), best_validation=best, test=test,
                  completed_epochs=epochs, **metadata(job['command']))
    (directory / 'results.json').write_text(json.dumps(result, indent=2))
    (directory / 'validation-history.json').write_text(json.dumps(validation, indent=2))


def execute(config, output, jobs):
    # A fresh output directory prevents accidental overwrites or duplicate runs.
    config = dict(config, validation_protocol=config.get('validation_protocol', AUTHOR))
    output.mkdir(parents=True, exist_ok=False)
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    (output / 'plan.json').write_text(json.dumps(jobs, indent=2))
    (output / 'source.patch').write_text(subprocess.check_output(['git', '-C', str(REPO), 'diff'], text=True))
    (output / 'commit.txt').write_text(subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True))
    tracked = subprocess.check_output(['git', '-C', str(REPO), 'ls-files', '*.py', '*.json'], text=True).splitlines()
    tracked.append('utils/random_missing.py')
    (output / 'source-sha256.json').write_text(json.dumps({name: file_hash(REPO / name) for name in set(tracked)}, indent=2))
    (output / 'requirements-lock.txt').write_text(subprocess.check_output([PYTHON, '-m', 'pip', 'freeze'], text=True))
    prepare_masks(config, output, jobs)
    for job in jobs:
        directory = Path(job['directory'])
        directory.mkdir(parents=True)
        record = dict(job, status='running', epochs=config['epochs'])
        record.update(metadata(job['command']))
        (directory / 'experiment.json').write_text(json.dumps(record, indent=2))
        (directory / 'command.json').write_text(json.dumps(job['command'], indent=2))
        print('Training', job['dataset'], job['seed'], job['variant'], flush=True)
        try:
            with (directory / 'console.log').open('w') as log:
                subprocess.run(job['command'], cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
            collect_training_results(directory, job, config['epochs'])
            with (directory / 'evaluation.log').open('w') as log:
                subprocess.run(job['evaluation_command'], cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
        except BaseException:
            record['status'] = 'failed_or_interrupted'
            (directory / 'experiment.json').write_text(json.dumps(record, indent=2))
            raise
        record['status'] = 'completed'
        (directory / 'experiment.json').write_text(json.dumps(record, indent=2))
    subprocess.run([PYTHON, str(ROOT / 'summarize_rm_comparison.py'), '--root', str(output)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'rm_screening.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plan-only', action='store_true', help='Print commands without training, evaluation or creating output files.')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = args.output.resolve()
    jobs = build_plan(config, output)
    if args.plan_only:
        print(json.dumps(jobs, indent=2))
        return
    execute(config, output, jobs)


if __name__ == '__main__':
    main()
