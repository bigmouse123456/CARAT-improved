"""Paired frozen-C0 pilot for batch label attention and ES alpha correction."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.nn import functional as F
from torch.utils.data import DataLoader

from models.alpha_es_neighbors import FrozenAlphaReplay
from models.joint_donor_es import JointDonorES
from models.c0_gated_lsr import sample_gated_availability
from train_alpha_residual import MODES, Pacer, log, write
from train_lsr_completion import build_frontend
from utils.shared_aligned_data import load_aligned_splits

ROOT = Path(__file__).resolve().parent.parent


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            checksum.update(block)
    return checksum.hexdigest()


class Pilot:
    def __init__(self, plan, device):
        self.plan, self.device = plan, device
        self.width = plan['batch_size']
        self.pacer = Pacer(device)
        self.reference, self.args, self.frontend = build_frontend(ROOT / 'c0-reference', device)
        self.backend = FrozenAlphaReplay(self.frontend.model)
        self.mode_masks = {mode: torch.tensor([m in mode for m in 'TAV'], device=device) for mode in MODES}
        self.cache = Path(plan['full_lsr_cache'])
        manifest = self.cache / 'manifest.json'
        if digest(manifest) != plan['cache_manifest_sha256']:
            raise ValueError('Feature cache manifest differs from plan')
        self.cache_info = json.loads(manifest.read_text())
        if (self.cache_info['checkpoint_sha256'] != self.reference['c0_checkpoint_sha256']
                or self.cache_info['frontend_digest'] != self.frontend.reference_digest
                or self.cache_info['data_path'] != self.args.data_path):
            raise ValueError('Cached features must have the same frozen C0 and dataset')

    def progress(self, phase, **details):
        write(ROOT / 'progress.json', dict(phase=phase, seed=self.plan['seed'], **details))
        log(phase, **details)

    def cache_split(self, split):
        file = self.cache / f'{split}.pt'
        meta = self.cache_info['splits'][split]
        if digest(file) != meta['sha256']:
            raise ValueError(f'Bad hash for {split} cache')
        data = torch.load(file, map_location='cpu', weights_only=True)
        if (tuple(data['features'].shape) != (meta['samples'], 3, 6, 256)
                or not torch.equal(data['ids'], torch.arange(meta['samples']))):
            raise ValueError(f'Invalid cached {split} rows')
        return data

    @torch.no_grad()
    def missing_feature(self, raw):
        masked = [value.to(self.device) for value in raw[:6]]
        for i in (0, 2, 4):
            masked[i] = torch.zeros_like(masked[i])
        return self.frontend.extract(masked)

    def prepare_zero_slots(self, split, dataset, data):
        values = torch.empty_like(data['features'])
        self.progress('cache_missing_slots', split=split, samples=0, total=len(values))
        offset = 0
        for step, raw in enumerate(DataLoader(dataset, batch_size=self.width, shuffle=False)):
            self.pacer.begin()
            n = len(raw[0])
            if not torch.equal(data['labels'][offset:offset+n], raw[6]):
                raise AssertionError(f'{split} sample labels/order differ from cache')
            values[offset:offset+n].copy_(self.missing_feature(raw).cpu())
            offset += n
            self.pacer.finish()
            if (step+1) % 32 == 0 or offset == len(values):
                self.progress('cache_missing_slots', split=split, samples=offset, total=len(values))
        if offset != len(values) or len(dataset) != len(values):
            raise AssertionError('Incorrect cached split length')
        return values

    def adapter(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.plan['seed'])
            net = JointDonorES(neighbor_count=self.plan['neighbor_count'])
        return net.to(self.device)

    @torch.no_grad()
    def preflight(self, dataset, complete):
        first = next(iter(DataLoader(dataset, batch_size=self.width, shuffle=False)))
        batch = [x.to(self.device) for x in first]
        full = complete['features'][:len(first[0])].to(self.device)
        self.pacer.begin()
        missing = self.missing_feature(first)
        self.pacer.finish()
        label_input, label_mask = (x.to(self.device) for x in dataset._get_label_input())
        net = self.adapter().eval()
        for pattern, flag in [*self.mode_masks.items(), ('mixed', None)]:
            self.pacer.begin()
            available = (flag[None].expand(len(full), -1) if flag is not None else
                         sample_gated_availability(len(full), self.plan, np.random.default_rng(713), self.device))
            lsr = torch.where(available[:, :, None, None], full, missing)
            actual = list(batch[:6])
            for j, i in enumerate((0,4,2)):
                actual[i] = actual[i].masked_fill(~available[:, j, None, None], 0.)
            torch.testing.assert_close(lsr, self.frontend.extract(actual), rtol=0, atol=2e-6)
            own, padding = self.backend.components(lsr)
            original = self.frontend.model(*batch[:6], label_input, label_mask,
                                           training=False, modality_available=available)[2]
            baseline = self.backend.predict(own, padding)
            torch.testing.assert_close(baseline, original, rtol=0, atol=1e-5)
            if not torch.equal(baseline > .25, original > .25):
                raise AssertionError(f'C0 thresholded decisions mismatch for {pattern}')
            keys = self.keys(lsr, available, 'ES_batch_mean')
            net.donor_generator = torch.Generator(device=self.device).manual_seed(713)
            for arm in self.plan['train_arms']:
                actual = net(self.backend, lsr, available, own, padding, arm, keys)
                torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
            self.pacer.finish()
        self.frontend.assert_unchanged()
        result = dict(status='passed', exact_zero_gate=True, raw_zero_cache_matches_C0=True,
                      cached_backend_matches_C0_seven_modes=True, physical_gpu=self.plan['physical_gpu'],
                      visible_gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'])
        write(ROOT / 'preflight-results.json', result)
        self.progress('preflight_passed', **result)

    def batch_inputs(self, data, zero, ids, mask):
        available = mask[:, :, None, None]
        lsr = torch.where(available, data['features'][ids].to(self.device), zero[ids].to(self.device))
        own, padding = self.backend.components(lsr)
        return lsr, own, padding

    def keys(self, lsr, available, variant):
        if variant in ('C0', 'ES_self') or bool(available.all()):
            return None
        return self.backend.index_features(lsr.masked_fill(~available[:, :, None, None], 0.))

    @torch.no_grad()
    def evaluate(self, data, zero, variant, net=None, historical=False):
        if net is not None:
            net.eval()
        rows = []
        reference = Path(self.reference['baseline_directory']) / 'evaluation'
        for mode, flag in self.mode_masks.items():
            if variant in ('joint_random_target', 'joint_random_observed'):
                net.donor_generator = torch.Generator(device=self.device).manual_seed(2000000+self.plan['seed'])
            predictions = {name: [] for name in ('final', 'alpha', 'beta')}
            hits = donor_counts = observed_slots = 0
            for ids in torch.arange(len(zero)).split(self.width):
                self.pacer.begin()
                mask = flag[None].expand(len(ids), -1)
                lsr, own, padding = self.batch_inputs(data, zero, ids, mask)
                if net is None:
                    scores = self.backend.predict_from_alpha(self.backend.alpha(own, padding), diagnostics=True)
                    counts = None
                else:
                    scores, _, counts = net(self.backend, lsr, mask, own, padding, variant,
                                           self.keys(lsr, mask, variant), details=True)
                if counts is not None:
                    values = counts[~mask]
                    hits += int((values > 0).sum())
                    donor_counts += int(values.sum())
                    observed_slots += values.numel()
                for name, value in scores.items():
                    predictions[name].append(value.cpu())
                self.pacer.finish()
            y = data['labels'].numpy()
            scores = {name: torch.cat(values).numpy() for name, values in predictions.items()}
            if historical:
                with np.load(reference / f'{mode}-predictions.npz', allow_pickle=False) as saved:
                    np.testing.assert_array_equal(y, saved['labels'])
                    np.testing.assert_array_equal(scores['final'] > .25, saved['scores'] > .25)
                    np.testing.assert_allclose(scores['final'], saved['scores'], rtol=0, atol=1e-5)
            f1 = {name: float(f1_score(y, x > .25, average='micro', zero_division=0)) for name,x in scores.items()}
            rows.append(dict(condition=mode, micro_f1=f1['final'], alpha_micro_f1=f1['alpha'], beta_micro_f1=f1['beta'],
                neighbor_hit_rate=hits/observed_slots if observed_slots else None,
                mean_selected_neighbors=donor_counts/observed_slots if observed_slots else None))
        return rows

    @torch.no_grad()
    def mixed_eval(self, data, zero, variant, split, net=None):
        seed = self.plan['mixed_' + split + '_seed']
        order = torch.randperm(len(zero), generator=torch.Generator().manual_seed(seed))
        masks = sample_gated_availability(len(zero), self.plan, np.random.default_rng(seed), 'cpu')
        if net is not None:
            net.eval()
            net.donor_generator = torch.Generator(device=self.device).manual_seed(seed + 10000)
        predictions, counts = [], []
        for ids in order.split(self.width):
            self.pacer.begin()
            mask = masks[ids].to(self.device)
            lsr, own, padding = self.batch_inputs(data, zero, ids, mask)
            donors = None
            if net is None:
                scores = self.backend.predict(own, padding)
            else:
                outputs, _, donors = net(self.backend, lsr, mask, own, padding, variant,
                                         self.keys(lsr, mask, variant), details=True)
                scores = outputs['final']
            predictions.append(scores.cpu())
            counts.append(torch.zeros_like(mask, dtype=torch.long).cpu() if donors is None else donors.cpu())
            self.pacer.finish()
        y = data['labels'][order].numpy()
        pred = torch.cat(predictions).numpy() > self.plan['threshold']
        count, mask = torch.cat(counts), masks[order]
        rows = []
        sets = {'all': torch.ones(len(order), dtype=torch.bool), 'missing': ~mask.all(1),
                'missing_text': ~mask[:, 0], 'AV_only': ~mask[:, 0] & mask[:, 1:].all(1)}
        for group, take in sets.items():
            slots = ~mask[take]
            if group in ('missing_text', 'AV_only'):
                slots[:, 1:] = False
            selected = count[take][slots]
            row = dict(condition='mixed_' + group, samples=int(take.sum()),
                       micro_f1=float(f1_score(y[take], pred[take], average='micro', zero_division=0)),
                       neighbor_hit_rate=None, mean_selected_neighbors=None)
            if variant not in ('ES_self','C0') and selected.numel():
                row.update(neighbor_hit_rate=float((selected > 0).float().mean()),
                           mean_selected_neighbors=float(selected.float().mean()))
            rows.append(row)
        return rows

    def train_arm(self, variant, data, zero, valid, zero_valid, baseline):
        net = self.adapter()
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.plan['lr'], weight_decay=0.)
        folder = ROOT / f"seed{self.plan['seed']}" / variant
        folder.mkdir(parents=True)
        checkpoint = folder / 'best.pt'
        best_score = missing_score(baseline)
        best_epoch = 0
        torch.save(net.state_dict(), checkpoint)
        generator = torch.Generator().manual_seed(self.plan['seed'])
        history = []
        for epoch in range(1, self.plan['epochs'] + 1):
            net.train()
            if variant in ('joint_random_target', 'joint_random_observed'):
                net.donor_generator = torch.Generator(device=self.device).manual_seed(
                    3000000 + 1000*self.plan['seed'] + epoch)
            rng = np.random.default_rng(np.random.SeedSequence([1000000+self.plan['seed'], epoch-1]))
            pairing = hashlib.sha256()
            losses, energies = [], []
            self.progress('training', arm=variant, epoch=epoch, step=0, total_steps=len(zero)//self.width)
            for step, ids in enumerate(torch.randperm(len(zero), generator=generator).split(self.width), 1):
                if len(ids) != self.width:
                    break
                self.pacer.begin()
                mask = sample_gated_availability(len(ids), self.plan, rng, self.device)
                pairing.update(ids.numpy().tobytes())
                pairing.update(mask.cpu().numpy().tobytes())
                lsr, own, padding = self.batch_inputs(data, zero, ids, mask)
                scores, energy, _ = net(self.backend, lsr, mask, own, padding, variant,
                                        self.keys(lsr, mask, variant), details=True)
                probabilities = scores['final']
                bce = F.binary_cross_entropy(probabilities, data['labels'][ids].to(self.device, dtype=probabilities.dtype))
                loss = bce + .01*energy
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite alpha correction loss')
                if loss.requires_grad:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                losses.append(float(bce.detach()))
                energies.append(float(energy.detach()))
                if step % 50 == 0:
                    self.progress('training', arm=variant, epoch=epoch, step=step, total_steps=len(zero)//self.width)
                self.pacer.finish()
            validation = self.mixed_eval(valid, zero_valid, variant, "validation", net)
            score = missing_score(validation)
            if score > best_score:
                best_epoch, best_score = epoch, score
                temporary = checkpoint.with_suffix('.tmp')
                torch.save(net.state_dict(), temporary)
                temporary.replace(checkpoint)
            history.append(dict(epoch=epoch, bce=float(np.mean(losses)), relative_alpha_energy=float(np.mean(energies)),
                                training_order_and_mask_sha256=pairing.hexdigest(), validation=validation,
                                validation_mixed_missing=score))
            write(folder / 'history.json', history)
            self.progress('epoch_completed', arm=variant, epoch=epoch, validation_mixed_missing=score,
                          best_epoch=best_epoch)
            if epoch >= self.plan['minimum_epochs'] and epoch - best_epoch >= self.plan['patience']:
                break
        write(folder / 'selection.json', dict(epoch=best_epoch, score=best_score, trained_epochs=epoch,
                                             checkpoint_sha256=digest(checkpoint)))
        self.frontend.assert_unchanged()
        return [row['training_order_and_mask_sha256'] for row in history]

    def train_seed(self):
        train, valid = self.cache_split('train'), self.cache_split('valid')
        datasets = load_aligned_splits(self.args, ('train','valid'))
        self.preflight(datasets['valid'], valid)
        zero_train = self.prepare_zero_slots('train', datasets.pop('train'), train)
        zero_valid = self.prepare_zero_slots('valid', datasets.pop('valid'), valid)
        baseline = self.mixed_eval(valid, zero_valid, 'C0', 'validation')
        write(ROOT / 'c0-validation.json', baseline)
        for seed in self.plan['seeds']:
            self.plan['seed'] = seed
            hashes = [self.train_arm(arm, train, zero_train, valid, zero_valid, baseline)
                      for arm in self.plan['train_arms']]
            for epoch in range(max(map(len, hashes))):
                if len({arm[epoch] for arm in hashes if epoch < len(arm)}) != 1:
                    raise AssertionError(f'Unpaired training schedule at seed {seed}, epoch {epoch+1}')
        self.progress('training_complete')

    def evaluate_seed(self):
        test = self.cache_split('test')
        datasets = load_aligned_splits(self.args, ('test',))
        zero_test = self.prepare_zero_slots('test', datasets.pop('test'), test)
        self.progress('test_evaluation')
        c0 = self.evaluate(test, zero_test, 'C0', historical=True)
        c0 += self.mixed_eval(test, zero_test, 'C0', 'test')
        results, selections = {}, {}
        for seed in self.plan['seeds']:
            self.plan['seed'] = seed
            results[seed], selections[seed] = {'C0': c0}, {'C0': 0}
            for name in self.plan['train_arms']:
                self.progress('test_evaluation', arm=name)
                folder = ROOT / f'seed{seed}' / name
                pick = json.loads((folder/'selection.json').read_text())
                if digest(folder/'best.pt') != pick['checkpoint_sha256']:
                    raise ValueError('Best checkpoint changed after validation')
                net = self.adapter()
                net.load_state_dict(torch.load(folder/'best.pt', map_location='cpu', weights_only=True))
                rows = self.evaluate(test, zero_test, name, net)
                rows += self.mixed_eval(test, zero_test, name, 'test', net)
                results[seed][name], selections[seed][name] = rows, pick['epoch']
            for a, b in zip(results[seed]['joint_top_observed'], results[seed]['joint_random_observed'], strict=True):
                for key in ('condition','samples','neighbor_hit_rate','mean_selected_neighbors'):
                    if a.get(key) != b.get(key):
                        raise ValueError(f'Unpaired evaluation in seed {seed}: {key}')
            write(ROOT / f'seed{seed}' / 'test-results.json', results[seed])
        self.frontend.assert_unchanged()
        write(ROOT/'partial-results.json',dict(test_rows=results,selected_epochs=selections))
        self.progress('evaluation_complete')


def missing_score(rows):
    return next(r['micro_f1'] for r in rows if r['condition'] == 'mixed_missing')


def report(results, selections):
    write(ROOT/'results.json', dict(test_rows=results, selected_epochs=selections,
                                   validation_metric='mixed_missing_micro_f1', paired_training=True))
    rows = [dict(seed=seed, arm=arm, epoch=selections[seed][arm], **row)
            for seed, arms in results.items() for arm, group in arms.items() for row in group]
    with (ROOT/'paired-results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    first = next(iter(results.values()))
    lines = ['# ES 联合检索三种子配对结果', '',
             '表中为测试 micro-F1 的均值 ± 种子间样本标准差，单位为 %。末列是同种子配对差值，单位为百分点。', '',
             '| 条件 | ' + ' | '.join(first) + ' | Top-4 减随机 |',
             '|---|' + '---:|'*(len(first)+1)]
    for idx, ref in enumerate(first['C0']):
        values = {arm: 100*np.array([arms[arm][idx]['micro_f1'] for arms in results.values()])
                  for arm in first}
        delta = values['joint_top_observed']-values['joint_random_observed']
        cells = [f'{v.mean():.3f} ± {v.std(ddof=1):.3f}' for v in [*values.values(), delta]]
        lines.append('| '+' | '.join([ref['condition'], *cells])+' |')
    lines.extend(['', '验证选中轮次与每个种子的测试结果见 paired-results.csv。'])
    (ROOT/'RESULTS_ANALYSIS.md').write_text('\n'.join(lines)+'\n')


def main():
    torch.set_num_threads(4)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(float(os.environ['CARAT_GPU_MEMORY_FRACTION']), device)
    global ROOT
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('train', 'evaluate'))
    parser.add_argument('seed', type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    plan = json.loads((ROOT/'plan.json').read_text())
    ROOT = ROOT / f'worker{args.seed}'
    plan.update(seed=args.seed, seeds=[args.seed])
    pilot = Pilot(plan, device)
    if args.phase == 'train':
        pilot.train_seed()
    else:
        pilot.evaluate_seed()


if __name__ == '__main__':
    main()
