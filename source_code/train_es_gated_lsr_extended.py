"""Extended ES diagnostic with explicit epoch-boundary migration and early stopping.

All arms share the frozen text-biased C0 checkpoint. RM differences apply to
reconstructor training, not to C0 pretraining. Validation selects checkpoints;
only explicitly invoked evaluation reads test data. No automatic restart.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score
from torch.utils.data import DataLoader

from utils.es_training_control import (ValidationPlateau, restore_es_training, copy_resume_artifacts)
from models.es_gated_lsr import ESPrototypeReconstructor
from models.c0_gated_lsr import (C0GatedReconstructor, gated_lsr_objective,
                                  sample_gated_availability)
from train_alpha_residual import MODES, Pacer, log, write
from train_lsr_completion import build_frontend, summarize
from utils.prototype_residual_receiver import PrototypeResidualReceiver
from utils.shared_aligned_data import load_aligned_splits


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('train', 'evaluate'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--c0-reference-run', type=Path,
                        help='Existing run with the verified c0_command/checkpoint in plan.json')
    parser.add_argument('--device', choices=('cpu', 'cuda:0'), default='cpu')
    parser.add_argument('--variant', choices=('prototype_residual', 'residual'),
                        default='prototype_residual')
    parser.add_argument('--architecture', choices=('prg', 'es1', 'es2'), default='es1')
    parser.add_argument('--rm-policy', choices=('text_biased', 'uniform'), default='text_biased')
    parser.add_argument('--es-latent-size', type=int, default=64)
    parser.add_argument('--prototype-temperature', type=float, default=1.)
    parser.add_argument('--width', type=int, choices=(64, 128, 256), default=128)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--minimum-epochs', type=int, default=5)
    parser.add_argument('--early-stop-patience', type=int, default=5)
    parser.add_argument('--early-stop-min-delta', type=float, default=1e-6)
    parser.add_argument('--resume-from', type=Path)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--gate-lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--mse-weight', type=float, default=1.)
    parser.add_argument('--bce-weight', type=float, default=1.)
    parser.add_argument('--selection', choices=('missing_f1',), default='missing_f1')
    options = parser.parse_args(argv)
    if options.epochs < 1 or options.batch_size < 1 or options.seed < 0:
        parser.error('epochs/batch-size must be positive; seed must be nonnegative')
    if any(not math.isfinite(x) or x <= 0 for x in (options.lr, options.gate_lr)):
        parser.error('lr must be finite and positive')
    if any(not math.isfinite(x) or x < 0 for x in (options.mse_weight, options.bce_weight)):
        parser.error('Loss weights must be finite and nonnegative')
    if options.mse_weight + options.bce_weight == 0:
        parser.error('At least one loss weight must be positive')
    if options.es_latent_size < 4 or options.es_latent_size % 4:
        parser.error('E_S latent size must be positive and divisible by four heads')
    if not math.isfinite(options.prototype_temperature) or options.prototype_temperature <= 0:
        parser.error('Prototype temperature must be finite and positive')
    if not 1 <= options.minimum_epochs <= options.epochs or options.early_stop_patience < 1:
        parser.error('Invalid minimum epochs or patience')
    if not math.isfinite(options.early_stop_min_delta) or options.early_stop_min_delta < 0:
        parser.error('Invalid early stopping delta')
    if options.phase == 'train' and options.c0_reference_run is None:
        parser.error('Training requires an existing --c0-reference-run')
    return options


def source_hashes():
    root = Path(__file__).resolve().parent
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*')) if p.is_file()
            and '__pycache__' not in p.parts and 'tests' not in p.parts
            and p.suffix in ('.py', '.json')}


def construct(reference, plan, device):
    _, args, frontend = build_frontend(reference, device)
    if args.binary_threshold != .25:
        raise ValueError('This ES-LSR diagnostic uses the fixed C0 threshold 0.25')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(plan['seed'])
        if plan['architecture'] == 'prg':
            residual = C0GatedReconstructor(args.hidden_size, args.num_classes, plan['width'])
        else:
            residual = ESPrototypeReconstructor(args.hidden_size, args.num_classes, plan['width'],
                architecture=plan['architecture'], latent_size=plan['es_latent_size'],
                temperature=plan['prototype_temperature'])
    receiver = PrototypeResidualReceiver(frontend.model, residual.to(device))
    if plan['architecture'] != 'prg':
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(plan['seed'] + 55)
            residual.bind_prototype_memory(receiver.prototype_bank)
    return args, receiver


def datasets_and_labels(args, splits, device):
    datasets = load_aligned_splits(args, splits)
    expected = {'train': 16326, 'valid': 1871, 'test': 4659}
    for split, dataset in datasets.items():
        if len(dataset) != expected[split]:
            raise ValueError('Unexpected aligned MOSEI split size: ' + split)
    li, lm = next(iter(datasets.values()))._get_label_input()
    return datasets, li.to(device), lm.to(device)


@torch.no_grad()
def evaluate_modes(receiver, dataset, li, lm, device, destination, modes,
                   batch_size=64, masks=None, historical=None):
    """One complete ordered split; never select using test results."""
    if masks is None:
        masks = {mode: np.tile([m in mode for m in 'TAV'], (len(dataset), 1))
                 for mode in MODES}
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    rows = {name: [] for name in modes}
    previous = receiver.reconstructor.training
    receiver.reconstructor.eval()
    pacer = Pacer(device)
    try:
        for condition, mask in masks.items():
            if mask.shape != (len(dataset), 3) or not np.isin(mask, (0, 1)).all() or not mask.any(1).all():
                raise ValueError('Invalid fixed/shared evaluation mask')
            scores = {name: [] for name in modes}
            error = {name: [0., 0] for name in modes}
            magnitudes = {name: [0., 0., 0] for name in modes}
            candidate_error = {name: [0., 0] for name in modes}
            truths, offset = [], 0
            for raw in loader:
                pacer.begin()
                batch = tuple(x.to(device) for x in raw)
                available = torch.as_tensor(mask[offset:offset + len(batch[0])],
                                            device=device, dtype=torch.bool)
                complete = receiver.complete_reference(batch)
                for name, mode in modes.items():
                    stages = receiver.forward(batch, li, lm, available, mode)
                    if not bool(torch.isfinite(stages['scores']).all()):
                        raise RuntimeError('Nonfinite ES-LSR prediction')
                    scores[name].append(stages['scores'].cpu().numpy())
                    selected = ~available
                    if bool(selected.any()):
                        values = (stages['reconstruction'][selected] - complete[selected]).square().mean((-1, -2))
                        error[name][0] += float(values.double().sum())
                        error[name][1] += values.numel()
                        candidate = stages.get('candidate_reconstruction', stages['reconstruction'])
                        auxiliary = (candidate[selected] - complete[selected]).square().mean((-1, -2))
                        candidate_error[name][0] += float(auxiliary.double().sum())
                        candidate_error[name][1] += auxiliary.numel()
                        delta = stages['residual'][selected].norm(dim=-1)
                        prior = stages['prototype_lsr'][selected].norm(dim=-1)
                        magnitudes[name][0] += float(delta.double().sum())
                        magnitudes[name][1] += float((delta / (prior + 1e-8)).double().sum())
                        magnitudes[name][2] += delta.numel()
                truths.append(batch[6].cpu().numpy())
                offset += len(batch[0])
                pacer.finish()
            if offset != len(dataset):
                raise AssertionError('Evaluation dropped or duplicated samples')
            y = np.concatenate(truths)
            probabilities = {name: np.concatenate(values) for name, values in scores.items()}
            if historical is not None:
                with np.load(historical / (condition + '-predictions.npz'), allow_pickle=False) as ref:
                    np.testing.assert_array_equal(y, ref['labels'])
                    np.testing.assert_array_equal(probabilities['C0'] > .25, ref['scores'] > .25)
                    np.testing.assert_allclose(probabilities['C0'], ref['scores'], rtol=0, atol=1e-5)
            for name, p in probabilities.items():
                n = magnitudes[name][2]
                predicted = p > .25
                tp = int((predicted & y.astype(bool)).sum())
                fp = int((predicted & ~y.astype(bool)).sum())
                fn = int((~predicted & y.astype(bool)).sum())
                row = dict(condition=condition, samples=len(y),
                    precision=tp / (tp + fp) if tp + fp else 0.,
                    recall=tp / (tp + fn) if tp + fn else 0.,
                    predicted_labels_per_sample=float(predicted.sum() / len(y)),
                    ungated_candidate_mse=(candidate_error[name][0] / candidate_error[name][1]
                                           if candidate_error[name][1] else None),
                    micro_f1=float(f1_score(y, p > .25, average='micro', zero_division=0)),
                    macro_ap=float(average_precision_score(y, p, average='macro')),
                    missing_lsr_mse=error[name][0] / error[name][1] if error[name][1] else None,
                    residual_norm_mean=magnitudes[name][0] / n if n else 0.,
                    relative_to_prototype_norm_mean=magnitudes[name][1] / n if n else 0.)
                rows[name].append(row)
                folder = destination / name
                folder.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(folder / (condition + '-predictions.npz'),
                    scores=p, labels=y, predictions=p > .25, available=mask, ids=np.arange(len(y)))
                write(folder / 'results.json', rows[name])
            receiver.assert_unchanged()
            log('ES_LSR_evaluation_condition', condition=condition,
                micro_f1={name: rows[name][-1]['micro_f1'] for name in modes})
    finally:
        receiver.reconstructor.train(previous)
    summaries = {}
    for name, values in rows.items():
        summary = summarize(values)
        lookup = {row['condition']: row for row in values}
        summary['fixed_mean_missing_lsr_mse'] = float(np.mean([
            lookup[mode]['missing_lsr_mse'] for mode in MODES[1:]]))
        summary['fixed_mean_ungated_candidate_mse'] = float(np.mean([
            lookup[mode]['ungated_candidate_mse'] for mode in MODES[1:]]))
        summaries[name] = summary
        write(destination / name / 'summary.json', summary)
    write(destination / 'summary.json', summaries)
    return summaries


def train(options, device):
    run = options.run_dir.resolve()
    reference = options.c0_reference_run.resolve()
    source_root = Path(__file__).resolve().parent
    if run == source_root or source_root in run.parents:
        raise ValueError('Keep the experiment directory outside the source tree')
    reference_plan = json.loads((reference / 'plan.json').read_text())
    plan = dict(seed=options.seed, width=options.width, variant=options.variant,
        architecture=options.architecture, rm_policy=options.rm_policy,
        es_latent_size=options.es_latent_size, prototype_temperature=options.prototype_temperature,
        epochs=options.epochs, minimum_epochs=options.minimum_epochs,
        early_stop_patience=options.early_stop_patience, early_stop_min_delta=options.early_stop_min_delta,
        resume_from=str(options.resume_from.resolve()) if options.resume_from else None,
        batch_size=options.batch_size, lr=options.lr, gate_lr=options.gate_lr,
        mse_weight=options.mse_weight, bce_weight=options.bce_weight,
        selection=options.selection, c0_reference_run=str(reference),
        c0_checkpoint=reference_plan['c0_checkpoint'],
        c0_checkpoint_sha256=reference_plan['c0_checkpoint_sha256'],
        rm_probability=reference_plan['rm_probability'],
        conditional_single_drop_TAV=([.6, .2, .2] if options.rm_policy == 'text_biased' else [1/3]*3),
        reference_training_single_drop_TAV=reference_plan['conditional_single_drop_TAV'],
        RM_applies_to='New reconstruction branch; common frozen C0 remains text-biased pretrained',
        rm_seed=options.seed + 1000000, double_missing_conditional_probability=.3,
        overall_pattern_probabilities=dict(full=.5, single_missing=.35, double_missing=.15),
        shared_test_masks_sha256=reference_plan['shared_test_masks_sha256'],
        baseline_directory=reference_plan['baseline_directory'],
        freeze='All C0 parameters/buffers; prototype snapshot/projection/decoder',
        query=('ES2 sample-to-prototype soft sign retrieval; normalized keys, raw values, train/test soft'
               if options.architecture == 'es2' else 'Original C0 hard retrieval from raw-masked target LSR'),
        prototype_update='Frozen original C0 and reconstruction bank; no EMA in this screen',
        ES=('None' if options.architecture == 'prg' else
            'Six label prompts read available modality/label tokens inside each sample; no BxB similarity'),
        validation='Complete ordered seven modes; six-missing mean; exact C0 epoch0 eligible; earliest tie',
        gate='Projected [0,1] per missing-count/target/label; zero initialized; separate gate lr',
        objective='MSE on ungated missing candidate + BCE on mixed final probability',
        automatic_resume=False)
    if plan['rm_probability'] != .5 or list(reference_plan['conditional_single_drop_TAV']) != [.6, .2, .2]:
        raise ValueError('Expected the common frozen text-biased C0 reference')
    args, receiver = construct(reference, plan, device)
    datasets, li, lm = datasets_and_labels(args, ('train', 'valid'), device)
    # Fail before touching an existing run. A later run must use a new directory.
    run.mkdir(parents=True, exist_ok=False)
    write(run / 'plan.json', plan)
    write(run / 'source-sha256.json', source_hashes())
    torch.manual_seed(options.seed)
    np.random.seed(options.seed)
    random.seed(options.seed)
    generator = torch.Generator().manual_seed(options.seed)
    loader = DataLoader(datasets['train'], batch_size=options.batch_size, shuffle=True,
                        drop_last=True, generator=generator)
    reconstructor_parameters = [v for name, v in receiver.reconstructor.named_parameters()
                                if name != 'gate_values' and v.requires_grad]
    optimizer = torch.optim.AdamW([
        dict(params=reconstructor_parameters, lr=options.lr),
        dict(params=[receiver.reconstructor.gate_values], lr=options.gate_lr)], weight_decay=0.)
    write(run / 'parameter-counts.json', {
        name: sum(p.numel() for p in module.parameters() if p.requires_grad)
        for name, module in receiver.reconstructor.named_children()})
    write(run / 'frozen-reference.json', dict(C0=receiver.reference_digest,
        prototype_bank=receiver.prototype_digest,
        trainable_parameters=sum(p.numel() for p in receiver.parameters)))
    def score(summary):
        return summary['candidate']['fixed_mean_micro_f1']
    if options.resume_from:
        start_epoch, best, history, migration = restore_es_training(
            options.resume_from, receiver, optimizer, generator, plan, device)
        copy_resume_artifacts(options.resume_from, run, start_epoch)
        baseline = json.loads((run / 'validation-epoch-00/summary.json').read_text())
        write(run / 'migration.json', migration)
        write(run / 'training-history.json', history)
        log('ES_LSR_checkpoint_restored', epoch=start_epoch, best=best, source=str(options.resume_from))
    else:
        baseline = evaluate_modes(receiver, datasets['valid'], li, lm, device, run / 'validation-epoch-00',
            {'C0': 'c0', 'candidate': options.variant}, options.batch_size)
        if any(value != baseline['candidate'][key] for key, value in baseline['C0'].items()
               if key != 'fixed_mean_ungated_candidate_mse'):
            raise AssertionError('Zero-gate candidate must reproduce C0 in all validation summaries')
        write(run / 'gates-epoch-00.json', receiver.reconstructor.gate_values.detach().cpu().tolist())
        best = dict(epoch=0, score=score(baseline), selection=options.selection)
        torch.save(receiver.reconstructor.state_dict(), run / 'best-residual.pt')
        history, start_epoch = [], 0
    plateau = ValidationPlateau(score(baseline), options.minimum_epochs,
                                options.early_stop_patience, options.early_stop_min_delta)
    for previous in history:
        plateau.observe(previous['epoch'], score(previous['validation']))
    pacer = Pacer(device)
    stop_reason = 'max_epochs'
    for epoch in range(start_epoch, options.epochs):
        if plateau.should_stop():
            stop_reason = 'validation_plateau'
            break
        receiver.reconstructor.train()
        rng = np.random.default_rng(np.random.SeedSequence([plan['rm_seed'], epoch]))
        totals, updates = np.zeros(3), 0
        patterns = {mode: 0 for mode in MODES}
        sampling_digest = hashlib.sha256()
        for step, raw in enumerate(loader):
            pacer.begin()
            batch = tuple(x.to(device) for x in raw)
            available = sample_gated_availability(len(batch[0]), plan, rng, device)
            sampling_digest.update(available.cpu().numpy().tobytes())
            for mode in MODES:
                mask = torch.tensor([m in mode for m in 'TAV'], device=device)
                patterns[mode] += int((available == mask).all(1).sum())
            optimizer.zero_grad(set_to_none=True)
            complete = receiver.complete_reference(batch)
            stages = receiver.forward(batch, li, lm, available, options.variant)
            total, mse, bce = gated_lsr_objective(stages, complete, batch[6],
                options.mse_weight, options.bce_weight)
            if not bool(torch.isfinite(total)):
                raise RuntimeError('Nonfinite ES-LSR training objective')
            if bool((~available).any()) and total.requires_grad:
                total.backward()
                torch.nn.utils.clip_grad_norm_(receiver.parameters, 1., error_if_nonfinite=True)
                optimizer.step()
                receiver.reconstructor.project_gates()
                updates += 1
            values = [float(x.detach()) for x in (total, mse, bce)]
            totals += values
            if step == 0 or (step + 1) % 25 == 0:
                log('ES-LSR_training', epoch=epoch + 1, step=step + 1,
                    loss=values[0], ungated_candidate_mse=values[1], final_probability_bce=values[2],
                    gate_mean=float(receiver.reconstructor.gate_values.detach().mean()),
                    gate_max=float(receiver.reconstructor.gate_values.detach().max()))
            pacer.finish()
        receiver.assert_unchanged()
        validation = evaluate_modes(receiver, datasets['valid'], li, lm, device,
            run / f'validation-epoch-{epoch + 1:02d}',
            {'C0': 'c0', 'candidate': options.variant}, options.batch_size)
        if validation['C0'] != baseline['C0']:
            raise AssertionError('Frozen C0 validation reference drifted')
        write(run / f'gates-epoch-{epoch + 1:02d}.json',
              receiver.reconstructor.gate_values.detach().cpu().tolist())
        if score(validation) > best['score']:
            best = dict(epoch=epoch + 1, score=score(validation), selection=options.selection)
            temporary = run / 'best-residual.tmp'
            torch.save(receiver.reconstructor.state_dict(), temporary)
            temporary.replace(run / 'best-residual.pt')
        plateau.observe(epoch + 1, score(validation))
        history.append(dict(epoch=epoch + 1, losses=(totals / len(loader)).tolist(),
                            early_stopping=plateau.state(),
                            updates=updates, pattern_counts=patterns, sampling_masks_sha256=sampling_digest.hexdigest(),
                            validation=validation, best=best.copy()))
        write(run / 'training-history.json', history)
        state = dict(residual=receiver.reconstructor.state_dict(), optimizer=optimizer.state_dict(),
            epoch=epoch + 1, best=best.copy(), plan=plan, early_stopping=plateau.state(),
            loader_rng=generator.get_state(),
            torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(), python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)
        temporary = run / 'training-state.tmp'
        torch.save(state, temporary)
        temporary.replace(run / 'training-state-latest.pt')
        log('ES-LSR_epoch_completed', epoch=epoch + 1, best=best, frozen_C0_unchanged=True)
    if plateau.should_stop() and len(history) < options.epochs:
        stop_reason = 'validation_plateau'
    receiver.assert_unchanged()
    write(run / 'training-completed.json', dict(status='completed', best=best,
        epochs=len(history), max_epochs=options.epochs, minimum_epochs=options.minimum_epochs,
        early_stopped=len(history) < options.epochs, stop_reason=stop_reason,
        early_stopping=plateau.state(), candidate=options.variant, test_evaluated=False,
        checkpoint_sha256=hashlib.sha256((run / 'best-residual.pt').read_bytes()).hexdigest()))
    # Training never starts test evaluation or any additional ablation run.


def evaluate(options, device):
    run = options.run_dir.resolve()
    plan = json.loads((run / 'plan.json').read_text())
    completion = json.loads((run / 'training-completed.json').read_text())
    if completion['status'] != 'completed':
        raise ValueError('Training must have completed before test evaluation')
    if source_hashes() != json.loads((run / 'source-sha256.json').read_text()):
        raise ValueError('Source changed since training; use the recorded source snapshot')
    args, receiver = construct(Path(plan['c0_reference_run']), plan, device)
    frozen = json.loads((run / 'frozen-reference.json').read_text())
    if frozen['C0'] != receiver.reference_digest or frozen['prototype_bank'] != receiver.prototype_digest:
        raise ValueError('C0 or prototype snapshot differs from the training receiver')
    checkpoint = run / 'best-residual.pt'
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != completion['checkpoint_sha256']:
        raise ValueError('Selected checkpoint hash mismatch')
    receiver.reconstructor.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
    datasets, li, lm = datasets_and_labels(args, ('test',), device)
    masks_path = Path(plan['c0_reference_run']) / 'shared-test-masks.npz'
    if hashlib.sha256(masks_path.read_bytes()).hexdigest() != plan['shared_test_masks_sha256']:
        raise ValueError('Shared test masks changed')
    with np.load(masks_path, allow_pickle=False) as archive:
        masks = {name: archive[name] for name in archive.files}
    if len(masks) != 18:
        raise ValueError('Expected seven fixed plus eleven random test masks')
    result = evaluate_modes(receiver, datasets['test'], li, lm, device, run / 'evaluation',
        {'C0': 'c0', 'candidate': plan['variant']}, plan['batch_size'],
        masks, Path(plan['baseline_directory']) / 'evaluation')
    write(run / 'comparison.json', result)
    write(run / 'selected-gates.json', receiver.reconstructor.gate_values.detach().cpu().tolist())
    receiver.assert_unchanged()
    write(run / 'evaluation-completed.json', dict(status='completed', best=completion['best'],
        frozen_C0_unchanged=True, historical_C0_reproduced=True, test_used_for_selection=False))


def entry():
    options = parse_args()
    device = torch.device(options.device)
    torch.set_num_threads(4)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(
            float(os.environ.get('CARAT_GPU_MEMORY_FRACTION', '.25')), device)
    if options.phase == 'train':
        train(options, device)
    else:
        evaluate(options, device)


if __name__ == '__main__':
    entry()
