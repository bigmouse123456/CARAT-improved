"""Read-only U2 smoke/backward checks and historical checkpoint reevaluation on a chosen GPU."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    gpu_uuid = subprocess.check_output([
        'nvidia-smi', '-i', str(args.gpu), '--query-gpu=uuid', '--format=csv,noheader'
    ], text=True, timeout=6).strip()
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu_uuid
    os.environ.pop('CARAT_GPU_ACTIVE_FRACTION', None)
    sys.path[:0] = [str(ROOT / 'source_code'), str(ROOT)]
    from source_manifest import verify_manifest
    verified_files = verify_manifest(ROOT)
    import torch
    from run_p1_uniform_missing import Trial
    import train_alpha_hmg_slot as hmg
    from p1_runtime import runtime_options, configure_worker
    from p1_selection_protocol import selection_metadata

    torch.set_num_threads(4)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    arm = 'U2_uniform_single_double'
    plan = json.loads((ROOT / 'plan.json').read_text())
    plan.update(plan['arm_missing_cfg'][arm])
    configure_worker(runtime_options({}), device)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)

    def emit(phase, **values):
        print(json.dumps(dict(phase=phase, **values)), flush=True)

    def write(name, data):
        path = output / name
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
        temporary.replace(path)

    folder = ROOT / 'seed1' / arm
    immutable = {str(path): digest(path) for path in folder.iterdir() if path.is_file()}
    provenance = dict(source_root=str(ROOT), arm=arm, gpu=args.gpu, gpu_uuid=gpu_uuid,
                      process_nice=os.getpriority(os.PRIO_PROCESS, 0),
                      verified_source_files=verified_files,
                      source_manifest_sha256=digest(ROOT / 'source-sha256.txt'),
                      checkpoint_sha256=digest(folder / 'best.pt'),
                      training_performed=False, optimizer_steps=0, memory_cap=None, pacing=None)
    write('provenance.json', provenance)
    emit('loading_frozen_backend_and_training_bank', **provenance)
    trial = Trial(plan, device, active_arm=arm)
    trial.progress = lambda phase, **kw: emit(phase, **kw)
    train = trial.cache_split('train')
    bank = trial.memory_bank(train)
    net, pick = trial.load_selected(arm)
    net.eval()

    ids = torch.arange(14)
    modes = ('TAV', 'TA', 'TV', 'AV', 'T', 'A', 'V') * 2
    masks = torch.tensor([[m in mode for m in 'TAV'] for mode in modes], device=device)
    full = train['features'][ids].to(device)
    with torch.no_grad():
        normal = net(trial.backend, full, masks, bank, exclude_ids=ids)
        poisoned = full.masked_fill(~masks[..., None, None], float('nan'))
        alternate = net(trial.backend, poisoned, masks, bank, exclude_ids=ids)
        if not bool(torch.isfinite(normal).all()):
            raise AssertionError('Nonfinite inference')
        torch.testing.assert_close(normal, alternate, rtol=0, atol=0)
        single = net(trial.backend, full[:1], masks[:1], bank, exclude_ids=ids[:1])
        torch.testing.assert_close(normal[:1], single, rtol=1e-5, atol=1e-6)
    emit('seven_mode_forward_and_missing_isolation_passed')

    small_train = dict(features=train['features'][ids], labels=train['labels'][ids])
    alpha_targets, tav_targets = trial.train_clean_targets(small_train)
    teacher = deepcopy(net).eval().requires_grad_(False)
    net.set_stage_trainable(True)
    net.train()
    out = net(trial.backend, full, masks, bank, exclude_ids=ids, return_details=True)
    loss, *_ = trial.compute_loss(
        net, teacher, bank, out, small_train['labels'].to(device), full, ids,
        alpha_targets.to(device), tav_targets.to(device), masks)
    if not bool(torch.isfinite(loss)):
        raise AssertionError('Nonfinite loss')
    loss.backward()
    grads = {name: p.grad for name, p in net.named_parameters() if p.requires_grad}
    if any(g is None or not bool(torch.isfinite(g).all()) for g in grads.values()):
        raise AssertionError('Missing or nonfinite trainable gradients')
    for name in ('bank_protos', 'first_attn.in_proj_weight', 'semantic.prompts'):
        if not bool(grads[name].abs().sum() > 0):
            raise AssertionError(f'Zero gradient for {name}')
    if any(p.grad is not None for p in trial.backend.model.parameters()):
        raise AssertionError('Frozen backend received gradients')
    trial.frontend.assert_unchanged()
    smoke = dict(seven_mode_forward=True, missing_nan_isolation=True,
                 batch_independent_prediction=True, finite_loss=float(loss.detach()),
                 finite_trainable_gradients=len(grads), prototype_and_attention_gradients_nonzero=True,
                 frozen_backend_unchanged=True, optimizer_steps=0)
    write('smoke.json', smoke)
    emit('gpu_smoke_passed', **smoke)
    del teacher, out, loss, grads, normal, alternate, single
    net.zero_grad(set_to_none=True)
    net.eval()

    valid = trial.cache_split('valid')
    zero_valid = trial.load_zero('valid', valid)
    emit('reevaluating_validation', selected_epoch=pick['epoch'])
    mixed = trial.mixed_eval(valid, zero_valid, arm, 'validation', net)
    fixed = trial.fixed6_validation_eval(valid, zero_valid, net)
    score = trial.compute_selection_score(hmg.legacy.missing_score(mixed), fixed)
    validation = dict(selection_protocol=selection_metadata(plan, len(zero_valid)),
                      mixed=mixed, fixed6=fixed, score=score, historical_score=pick['score'],
                      score_delta=score-pick['score'], selected_epoch=pick['epoch'])
    write('validation.json', validation)
    emit('validation_complete', score=score, historical_score=pick['score'], delta=score-pick['score'])

    test = trial.cache_split('test')
    zero_test = trial.load_zero('test', test)
    emit('reevaluating_test_model')
    rows = trial.test_rows(test, zero_test, net=net)
    emit('reevaluating_test_c0')
    c0_rows = trial.test_rows(test, zero_test, use_c0=True)
    write('test-results.json', dict(variant=arm, rows=rows, historical_selection=pick))
    write('c0-test-results.json', dict(variant='C0@U2', rows=c0_rows))
    old = {r['condition']: r for r in json.loads((folder/'test-results.json').read_text())['rows']}
    old_c0 = {r['condition']: r for r in json.loads((folder/'c0-test-results.json').read_text())['rows']}
    differences = []
    for label, current, previous in ((arm, rows, old), ('C0', c0_rows, old_c0)):
        if {r['condition'] for r in current} != set(previous):
            raise AssertionError('Evaluation conditions changed')
        for row in current:
            ref = previous[row['condition']]
            if row['samples'] != ref['samples']:
                raise AssertionError('Test subset sample counts changed')
            for metric, value in row.items():
                if metric.endswith('_f1') or metric.startswith('f1_'):
                    differences.append(dict(variant=label, condition=row['condition'], metric=metric,
                                            delta=value-ref[metric]))
    worst = max(abs(r['delta']) for r in differences)
    matches = worst <= 1e-6 and abs(score-pick['score']) <= 1e-6
    trial.frontend.assert_unchanged()
    verify_manifest(ROOT)
    for name, checksum in immutable.items():
        if digest(Path(name)) != checksum:
            raise AssertionError(f'Historical artifact changed: {name}')
    comparison = dict(passed=matches, max_test_metric_delta=worst,
                      validation_score_delta=score-pick['score'], historical_artifacts_unchanged=True,
                      differences=differences)
    write('comparison.json', comparison)
    emit('completed', passed=matches, max_test_metric_delta=worst,
         validation_score_delta=score-pick['score'], output=str(output))
    if not matches:
        raise SystemExit('Reevaluation differs from historical metrics; inspect comparison.json')


if __name__ == '__main__':
    main()
