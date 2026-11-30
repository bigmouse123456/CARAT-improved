import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.nn import functional as F
from torch.utils.data import default_collate

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / 'plan.json').read_text())
OLD = ROOT.parent / PLAN['reference_run']
SOURCE = OLD / 'source_code'
sys.path.insert(0, str(SOURCE))
from main import get_args, build_carat
from models.c0_gated_lsr import sample_gated_availability
from utils.shared_aligned_data import load_aligned_splits
from e2e_model import EndToEnd, UnifiedCenteredMemoryBank


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seed():
    random.seed(PLAN['seed'])
    np.random.seed(PLAN['seed'])
    torch.manual_seed(PLAN['seed'])


def build(arm):
    ref = read(OLD / 'c0-reference/plan.json')
    checkpoint = Path(ref['c0_checkpoint'])
    assert digest(checkpoint) == PLAN['c0_sha256'] == ref['c0_checkpoint_sha256']
    cmd = list(ref['c0_command'][3:])
    for name in ('text', 'audio', 'visual'):
        cmd[cmd.index('--' + name + '_model') + 1] = str(SOURCE / 'models/configs')
    previous = sys.argv
    try:
        sys.argv = ['main.py', *cmd]
        args = get_args()
    finally:
        sys.argv = previous
    assert args.data_path == PLAN['data_path'] and args.aligned and args.seed == ref['seed']
    assert args.binary_threshold == PLAN['threshold']
    model = build_carat(args)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    return EndToEnd(model, arm, PLAN).cuda(), args


def raw(data, ids):
    return tuple(value.cuda() for value in default_collate([data[int(index)] for index in ids]))


def full(batch):
    return torch.ones(len(batch[0]), 3, dtype=torch.bool, device=batch[0].device)


def sample(size, rng):
    return sample_gated_availability(size, PLAN, rng, 'cpu')


def stream(size, epoch, generator):
    rng = np.random.default_rng(np.random.SeedSequence([1000000 + PLAN['seed'], epoch - 1]))
    for ids in torch.randperm(size, generator=generator).split(PLAN['batch_size']):
        if len(ids) == PLAN['batch_size']:
            yield ids, sample(len(ids), rng)


def update_hash(hasher, ids, mask):
    hasher.update(ids.numpy().tobytes())
    hasher.update(mask.numpy().tobytes())


def archived_stream():
    return {row['epoch']: row['training_order_and_mask_sha256'] for row in
            read(OLD / f"seed{PLAN['seed']}/Full/history.json") if row['epoch']}


@torch.no_grad()
def refresh(model, train, length=None):
    assert train.data_type == 'train'
    model.eval()
    parts = []
    for ids in torch.arange(len(train) if length is None else length).split(PLAN['batch_size']):
        batch = raw(train, ids)
        parts.append(model.encode(batch, full(batch)))
    bank = UnifiedCenteredMemoryBank(torch.cat(parts), model, PLAN)
    fingerprint = hashlib.sha256(bank.features.cpu().numpy().tobytes()).hexdigest()
    return bank, fingerprint


def probability(output):
    beta, agg, _ = output
    return (beta.sigmoid() + agg.sigmoid().mean(1)) / 2


def objective(model, batch, mask, bank, ids, teacher):
    beta, agg, alpha = model(batch, mask, bank, ids)
    labels = batch[-1]
    loss = F.binary_cross_entropy_with_logits(beta, labels) + F.binary_cross_entropy_with_logits(
        agg, labels[:, None].expand_as(agg))
    missing = ~mask.all(1)
    if model.adapter is not None and teacher is not None and missing.any():
        with torch.no_grad():
            selected = tuple(value[missing] for value in batch)
            t_beta, t_agg, t_alpha = teacher(selected, full(selected))
        loss = loss + .5 * PLAN['kd_logit_weight'] * (
            F.smooth_l1_loss(beta[missing], t_beta) + F.smooth_l1_loss(agg[missing].mean(1), t_agg.mean(1)))
        if PLAN['kd_cosine_weight']:
            loss = loss + PLAN['kd_cosine_weight'] * (1 - F.cosine_similarity(alpha[missing], t_alpha, dim=-1)).mean()
    return loss


def optimizer(net):
    groups = {key: [] for key in PLAN['lr']}
    for name, param in net.named_parameters():
        key = name.split('.')
        group = ('adapter' if key[0] == 'adapter' else 'front' if key[1].split('_')[0] in
                 ('text', 'audio', 'visual') and 'clf_weight' not in name else 'back')
        groups[group].append(param)
    return torch.optim.AdamW([dict(params=params, tag=tag, lr=PLAN['lr'][tag][0])
                              for tag, params in groups.items() if params], weight_decay=PLAN['weight_decay'])


def rates(opt, epoch):
    factor = (1 + math.cos(math.pi * (epoch - 1) / (PLAN['epochs'] - 1))) / 2
    for group in opt.param_groups:
        start, end = PLAN['lr'][group['tag']]
        group['lr'] = end + (start - end) * factor
    return {group['tag']: group['lr'] for group in opt.param_groups}


def shadow(net):
    return copy.deepcopy(net).eval().requires_grad_(False)


@torch.no_grad()
def update_ema(teacher, student):
    torch._foreach_lerp_(list(teacher.parameters()), list(student.parameters()), 1 - PLAN['weight_ema_decay'])


def metric(labels, pred):
    return {**{scale + '_f1': float(f1_score(labels, pred, average=scale, zero_division=0))
               for scale in ('micro', 'macro')}, 'samples': len(labels)}


@torch.no_grad()
def evaluate(net, data, bank):
    net.eval()
    modes = ['TAV', *PLAN['fixed6']]
    patterns = torch.tensor([[letter in name for letter in 'TAV'] for name in modes], device='cuda')
    mix_seed = PLAN['mixed_validation_seed' if data.data_type == 'valid' else 'mixed_test_seed']
    masks = sample(len(data), np.random.default_rng(mix_seed))
    labels, predictions = [], []
    for ids in torch.arange(len(data)).split(PLAN['batch_size']):
        batch = raw(data, ids)
        available = full(batch)
        observed = net.encode(batch, available)
        absent = net.encode(batch, ~available)
        scores = []
        for pattern in patterns:
            mask = pattern.expand_as(available)
            lsr = torch.where(mask[:, :, None, None], observed, absent)
            scores.append(probability(net.classify(lsr, mask, bank)) > PLAN['threshold'])
        predictions.append(torch.stack(scores, 1).cpu())
        labels.append(batch[-1].cpu())
    truth, preds = torch.cat(labels), torch.cat(predictions)
    result = {name: metric(truth, preds[:, index]) for index, name in enumerate(modes)}
    matches = (masks[:, None] == patterns.cpu()).all(-1)
    assert (matches.sum(1) == 1).all()
    mixed = preds[matches]
    groups = {'all': torch.ones(len(data), dtype=torch.bool), 'missing': ~masks.all(1),
              'missing_text': ~masks[:, 0], 'AV_only': ~masks[:, 0] & masks[:, 1] & masks[:, 2],
              'A_only': ~masks[:, 0] & masks[:, 1] & ~masks[:, 2]}
    result.update({'mixed_' + name: metric(truth[take], mixed[take]) for name, take in groups.items()})
    return means(result)


def means(rows):
    for name, conditions in [('single', PLAN['fixed6'][:3]), ('double', PLAN['fixed6'][3:]), ('six', PLAN['fixed6'])]:
        rows['fixed_' + name + '_mean'] = {key: float(np.mean([rows[item][key] for item in conditions]))
                                          for key in ('micro_f1', 'macro_f1')}
    return rows


def historical(path):
    return means({row['condition']: row for row in read(path)['rows']})


def score(rows):
    return sum(weight * value for weight, value in zip(PLAN['selection_weights'],
               (rows['mixed_missing']['micro_f1'], rows['fixed_six_mean']['micro_f1'], rows['fixed_six_mean']['macro_f1'])))


def train(arm, data):
    folder = ROOT / arm
    folder.mkdir(exist_ok=False)
    seed()
    net, _ = build(arm)
    opt = optimizer(net)
    ema = None if net.adapter else shadow(net)
    gen = torch.Generator().manual_seed(PLAN['seed'])
    expected = archived_stream()
    history, best = [], -math.inf
    for epoch in range(1, 1 + PLAN['epochs']):
        warm = net.adapter is not None and epoch <= PLAN['warmup_epochs']
        bank, bank_hash = (refresh(ema or net, data['train']) if net.adapter else (None, None))
        net.stage(warm)
        lr = rates(opt, epoch)
        pair, losses = hashlib.sha256(), []
        for ids, mask in stream(len(data['train']), epoch, gen):
            update_hash(pair, ids, mask)
            batch = raw(data['train'], ids)
            opt.zero_grad(set_to_none=True)
            loss = objective(net, batch, mask.cuda(), bank, ids.cuda(), ema)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if ema is not None:
                update_ema(ema, net)
            losses.append(loss.detach())
        assert pair.hexdigest() == expected[epoch]
        if warm and epoch == PLAN['warmup_epochs']:
            ema = shadow(net)
        selected = ema or net
        val = evaluate(selected, data['valid'], bank)
        row = dict(epoch=epoch, loss=torch.stack(losses).mean().item(), score=score(val), validation=val,
                   training_order_and_mask_sha256=pair.hexdigest(), bank_sha256=bank_hash, lr=lr,
                   bank_source=('student' if warm else 'ema') if bank else None)
        history.append(row)
        write(folder / 'history.json', history)
        print(arm, epoch, row['loss'], row['score'], flush=True)
        if epoch >= PLAN['selection_min_epoch'] and row['score'] > best:
            best = row['score']
            torch.save(dict(model=selected.state_dict(), bank=bank.features if bank else None,
                            centers=bank.centers if bank else None, keys=bank.keys if bank else None), folder / 'best.pt')
            write(folder / 'selection.json', dict(epoch=epoch, score=best, sha256=digest(folder / 'best.pt')))


def test_selected(arm, test):
    folder = ROOT / arm
    assert digest(folder / 'best.pt') == read(folder / 'selection.json')['sha256']
    saved = torch.load(folder / 'best.pt', map_location='cuda', weights_only=True)
    net, _ = build(arm)
    net.load_state_dict(saved['model'])
    bank = None
    if saved['bank'] is not None:
        bank = UnifiedCenteredMemoryBank.__new__(UnifiedCenteredMemoryBank)
        bank.features, bank.centers, bank.keys = saved['bank'], saved['centers'], saved['keys']
        bank.k, bank.temp = PLAN['top_k'], PLAN['temperature']
    write(folder / 'test-results.json', evaluate(net, test, bank))


def report():
    base, treatment = PLAN['arms']
    cols = [historical(OLD / 'c0-u2-test-results.json'), historical(OLD / f"seed{PLAN['seed']}/Full/test-results.json"),
            read(ROOT / base / 'test-results.json'), read(ROOT / treatment / 'test-results.json')]
    lines = [f"# Seed {PLAN['seed']} · MOSEI U2", '', '单元格：Micro / Macro F1（%）；净增幅单位为百分点。', '',
             '| 条件 | 冻结 C0 | 旧冻结版 Full (Seed 3) | C0_E2E_U2 | E2E_M1M3 | E2E_M1M3 − 冻结 C0 | E2E_M1M3 − C0_E2E_U2 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for key in ['TAV', *PLAN['fixed6'], 'fixed_single_mean', 'fixed_double_mean', 'fixed_six_mean',
                'mixed_all', 'mixed_missing', 'mixed_missing_text', 'mixed_AV_only', 'mixed_A_only']:
        vals = [np.array([100 * col[key][item] for item in ('micro_f1', 'macro_f1')]) for col in cols]
        if 'samples' in cols[0][key]:
            assert len({col[key]['samples'] for col in cols}) == 1
        cells = [' / '.join(f'{val:.3f}' for val in pair) for pair in vals]
        cells.extend(' / '.join(f'{val:+.3f}' for val in vals[3] - vals[index]) for index in (0, 2))
        lines.append('| ' + ' | '.join([key, *cells]) + ' |')
    for arm in PLAN['arms']:
        lines.append(f"\n{arm}：验证最优 EMA epoch {read(ROOT / arm / 'selection.json')['epoch']}。")
    lines.append('\n两条新臂逐轮顺序和掩码均已与历史 Seed-3 哈希核对。基线原网络更新 18 轮，M1M3 原网络更新 16 轮；对比是完整训练方案之差。旧 Full 沿用历史选模；仅一颗种子，不作显著性结论。')
    for key in ('mixed_missing', 'fixed_six_mean'):
        diff = [100 * (cols[3][key]['micro_f1'] - cols[index][key]['micro_f1']) for index in (0, 2)]
        lines.append(f'\n{key} Micro-F1：相对冻结 C0 {diff[0]:+.3f}，相对端到端对照 {diff[1]:+.3f} 个百分点。')
    (ROOT / 'RESULTS_ANALYSIS.md').write_text('\n'.join(lines) + '\n')


def hardware():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == PLAN['gpu_uuid'] and torch.cuda.device_count() == 1
    assert os.getpriority(os.PRIO_PROCESS, 0) == 0
    return dict(device=torch.cuda.get_device_name(0), uuid=PLAN['gpu_uuid'], priority=os.getpriority(os.PRIO_PROCESS, 0))


def verify():
    receipt = hardware()
    seed()
    model, args = build(PLAN['arms'][0])
    old_plan = read(OLD / 'plan.json')
    expected = archived_stream()
    gen = torch.Generator().manual_seed(PLAN['seed'])
    hashes = []
    for epoch in range(1, PLAN['epochs'] + 1):
        pair = hashlib.sha256()
        for ids, mask in stream(old_plan['training_samples'], epoch, gen):
            update_hash(pair, ids, mask)
        assert pair.hexdigest() == expected[epoch], epoch
        hashes.append(pair.hexdigest())
    assert Path(args.data_path).is_file()
    write(ROOT / 'verify-only.json', dict(**receipt, passed=True, checkpoint_sha256=PLAN['c0_sha256'],
          state_tensors=len(model.c0.state_dict()), expected_epoch_hashes=hashes, manifest=digest(ROOT / 'source-sha256.txt')))
    print('verify-only PASS: strict C0 load, GPU, manifest, 18 historical epoch hashes', flush=True)


@torch.no_grad()
def compare_native(model, reference, data, bank):
    ids = torch.randperm(len(data), generator=torch.Generator().manual_seed(2809))[:64]
    batch = raw(data, ids)
    model.eval()
    error = {}
    for name in ('TAV', *PLAN['fixed6']):
        mask = torch.tensor([letter in name for letter in 'TAV'], device='cuda').expand(len(ids), -1)
        ref = reference(*batch[:6], None, None, groundTruth_labels=batch[-1], training=False, modality_available=mask)[-1]
        pred = probability(model(batch, mask, bank))
        error[name] = (pred - ref).abs().max().item()
        torch.testing.assert_close(pred, ref, atol=2e-6, rtol=1e-5)
        assert torch.equal(pred > PLAN['threshold'], ref > PLAN['threshold'])
    return error


def gradient_check(model, train_data, bank):
    width = PLAN['batch_size']
    ids = torch.arange(width)
    batch = raw(train_data, ids)
    masks = [torch.tensor([letter in name for letter in 'TAV']) for name in ['TAV', *PLAN['fixed6']]]
    mask = torch.stack([masks[index % len(masks)] for index in range(width)]).cuda()
    opt = optimizer(model)
    teacher = None
    if model.adapter is not None:
        model.stage(True)
        objective(model, batch, mask, bank, ids.cuda(), None).backward()
        assert all(param.grad is None for param in model.c0.parameters())
        opt.step()
        teacher = shadow(model)
    model.stage(False)
    opt.zero_grad(set_to_none=True)
    loss = objective(model, batch, mask, bank, ids.cuda(), teacher)
    loss.backward()
    norms, disconnected, bad = {}, [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            disconnected.append(name)
        else:
            value = param.grad.norm().item()
            if math.isfinite(value) and value > 0:
                norms[name] = value
            else:
                bad.append(name)
    opt.step()
    return dict(nonzero_finite=len(norms), gradient_norms=norms, disconnected=disconnected,
                zero_or_nonfinite=bad, loss=loss.item(), passed=not disconnected and not bad)


def preflight(data):
    receipt = {**hardware(), 'manifest': digest(ROOT / 'source-sha256.txt'), 'passed': False,
               'splits': {key: len(value) for key, value in data.items()}, 'arms': {}}
    path = ROOT / 'preflight.json'
    write(path, receipt)
    assert list(receipt['splits'].values()) == [16326, 1871, 4659]
    seed()
    reference = build(PLAN['arms'][0])[0].c0.eval().requires_grad_(False)
    for arm in PLAN['arms']:
        seed()
        model, _ = build(arm)
        bank = None
        arm_receipt = receipt['arms'][arm] = {}
        if model.adapter is not None:
            bank, initial = refresh(model, data['train'])
            arm_receipt['bank'] = dict(full_training_rows=len(bank.features), initial_sha256=initial)
        arm_receipt['native_probability_max_error'] = {key: compare_native(model, reference, data[key], bank)
                                                      for key in ('valid', 'test')}
        write(path, receipt)
        if bank is None:
            calc = evaluate(model, data['test'], None)
            old = historical(OLD / 'c0-u2-test-results.json')
            deviations = {key: max(abs(calc[key][scale] - old[key][scale]) for scale in ('micro_f1', 'macro_f1')) for key in calc}
            assert all(calc[key].get('samples') == old[key].get('samples') for key in calc)
            arm_receipt['full_test_f1_abs_difference'] = deviations
            write(path, receipt)
            assert max(deviations.values()) < 1e-9, deviations
        grad = arm_receipt['gradients'] = gradient_check(model, data['train'], bank)
        write(path, receipt)
        if bank is not None:
            old_features = bank.features[:128].clone()
            updated, fingerprint = refresh(model, data['train'], 128)
            delta = (updated.features.float() - old_features.float()).abs().max().item()
            assert math.isfinite(delta) and delta > 0
            arm_receipt['bank'].update(probe_rows=128, probe_after_step_sha256=fingerprint, max_change=delta,
                                       exclude_ids_checked=True)
        print('preflight', arm, grad['nonzero_finite'], 'finite positive;', grad['disconnected'], grad['zero_or_nonfinite'], flush=True)
        write(path, receipt)
    receipt['passed'] = all(row['gradients']['passed'] for row in receipt['arms'].values())
    write(path, receipt)
    if not receipt['passed']:
        raise SystemExit('Preflight gradient gate failed; training not started. See preflight.json')


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for flag in ('verify-only', 'preflight', 'train'):
        group.add_argument('--' + flag, action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    hardware()
    if args.verify_only:
        return verify()
    manifest = digest(ROOT / 'source-sha256.txt')
    verified = read(ROOT / 'verify-only.json')
    assert verified['passed'] and verified['manifest'] == manifest
    if args.train:
        checked = read(ROOT / 'preflight.json')
        assert checked['passed'] and checked['manifest'] == manifest
    _, config = build(PLAN['arms'][0])
    data = load_aligned_splits(config, ('train', 'valid', 'test'))
    if args.preflight:
        preflight(data)
        return
    for arm in PLAN['arms']:
        train(arm, data)
    histories = [read(ROOT / arm / 'history.json') for arm in PLAN['arms']]
    assert all(len(history) == PLAN['epochs'] for history in histories)
    assert all(left['training_order_and_mask_sha256'] == right['training_order_and_mask_sha256']
               for left, right in zip(*histories))
    for arm in PLAN['arms']:
        test_selected(arm, data['test'])
    report()


if __name__ == '__main__':
    main()
