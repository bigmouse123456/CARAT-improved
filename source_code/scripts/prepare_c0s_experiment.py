"""Freeze C0/C0-S source, commands and shared masks. Never launch training."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np


def prepare(root, seed, gpu):
    source = Path(__file__).resolve().parents[1]
    root.mkdir(parents=True, exist_ok=False)
    frozen = root / 'source_code'
    shutil.copytree(source, frozen, ignore=shutil.ignore_patterns(
        '__pycache__', '*.pyc', 'model_saved', 'results', 'tests'))
    config = frozen / 'models/configs'
    base = [sys.executable, '-u', str(frozen/'main.py'), '--do_train',
        '--epochs', '20', '--lr', '5e-5', '--batch_size', '64', '--seed', str(seed),
        '--gpu_id', str(gpu), '--visual_num_hidden_layers', '4',
        '--text_num_hidden_layers', '6', '--audio_num_hidden_layers', '4',
        '--binary_threshold', '.25', '--recon_mse_weight', '1', '--aug_mse_weight', '1',
        '--beta_mse_weight', '0', '--lsr_clf_weight', '.01', '--recon_clf_weight', '0',
        '--aug_clf_weight', '.1', '--shuffle_aug_clf_weight', '.1',
        '--total_aug_clf_weight', '1', '--cl_weight', '1',
        '--data_path', '/home/lyz/datasets/CMU-MOSEI/aligned/train_valid_test.pt',
        '--unaligned_data_path', '/home/lyz/datasets/CMU-MOSEI/unaligned/mosei_senti_data_noalign.pkl',
        '--rm_prob', '.5', '--rm_modality_probs', '.6', '.2', '.2',
        '--rm_seed', str(seed + 1000000), '--text_model', str(config),
        '--visual_model', str(config), '--audio_model', str(config)]
    jobs = []
    for variant in ['C0', 'C0-S']:
        folder = root / variant
        folder.mkdir()
        command = base + ['--output_dir', str(folder/'checkpoints')]
        if variant == 'C0-S':
            command += ['--missing_isolation']
        (folder/'command.json').write_text(json.dumps(command, indent=2))
        jobs.append(dict(variant=variant, seed=seed, command=command))
    count = 4659
    masks = {name: np.tile([m in name for m in 'TAV'], (count, 1))
             for name in ['TAV', 'TA', 'TV', 'AV', 'T', 'A', 'V']}
    rng = np.random.default_rng(1)
    order, drop = rng.permutation(count), rng.integers(0, 3, count)
    for percent in range(0, 101, 10):
        available = np.ones((count, 3), dtype=np.bool_)
        selected = order[:round(count * percent / 100)]
        available[selected, drop[selected]] = False
        masks[f'random_{percent:03d}'] = available
    np.savez_compressed(root/'shared-test-masks.npz', **masks)
    (root/'plan.json').write_text(json.dumps(dict(
        status='prepared_not_started', dataset='mosei_unaligned', ctc_output_length=500,
        physical_gpu=gpu, jobs=jobs, expected_test_samples=count,
        training_rm_order='T/A/V', training_missing_probability=.5,
        training_conditional_drop_probabilities=[.6,.2,.2],
        evaluation_random_drop_probabilities=[1/3,1/3,1/3],
        validation='author shuffle=True/drop_last=True; full-input micro-F1; latest tie wins',
        note='Commands/masks prepared only. Check resources before any future launch. Evaluate all test samples; assert IDs/order/count and reproduce complete checkpoint score.',
        evaluation_curve='nested sample proportions 0..1 step .1; selected samples each lose exactly one uniformly chosen modality; not within-sample severity',
        fixed_pattern_summary='TA/TV/AV/T/A/V equal-weight mean, population std(ddof=0), minimum; report AV separately',
        across_seed_summary='paired differences; sample std(ddof=1)',
        curve_summary='absolute F1 and relative drops at all points; trapezoidal AUC over p in [0,1]; OLS slope as secondary summary',
    ), indent=2))
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in frozen.rglob('*') if p.is_file()}
    hashes['shared-test-masks.npz'] = hashlib.sha256((root/'shared-test-masks.npz').read_bytes()).hexdigest()
    (root/'source-sha256.json').write_text(json.dumps(hashes, indent=2))
    print(root)
    print('Prepared only; no process launched.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--gpu', type=int, default=2)
    args = parser.parse_args()
    prepare(args.root.resolve(), args.seed, args.gpu)
