"""Reuse the checked HMG split, masks and selection policy for a head-only comparison."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

import train_alpha_hmg_slot as hmg
from models.c0_gated_lsr import sample_gated_availability
from models.paired_heads import PairedHead

ROOT = Path(__file__).resolve().parent.parent
LABELS = ('happy', 'sad', 'anger', 'surprise', 'disgust', 'fear')


class Trial(hmg.Trial):
    def __init__(self, plan, device):
        self.parent_root = Path(plan['parent_root'])
        self.parent_arm = plan['parent_arm']
        hmg.PARENTS = dict.fromkeys(plan['train_arms'], self.parent_arm)
        super().__init__(plan, device)

    def adapter(self, variant='slot_all'):
        net = super().adapter(variant)
        if variant in ('dense_head', 'shared_specific_head'):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.plan['seed'])
                net.classifier = PairedHead(self.backend.model, variant == 'shared_specific_head').to(self.device)
        return net

    def load_selected(self, variant, net=None):
        if variant != self.parent_arm:
            return super().load_selected(variant, net)
        path = self.parent_root / f"seed{self.plan['seed']}" / variant
        pick = json.loads((path/'selection.json').read_text())
        if hmg.legacy.digest(path/'best.pt') != pick['checkpoint_sha256']:
            raise ValueError(f'Frozen source checkpoint hash mismatch: {path}')
        if net is None:
            net = self.adapter(variant)
        expected = {k for k in net.state_dict() if k.startswith('classifier.')}
        bad = net.load_state_dict(torch.load(path/'best.pt', map_location='cpu', weights_only=True), strict=False)
        if set(bad.missing_keys) != expected or bad.unexpected_keys:
            raise ValueError(f'Unexpected parent state changes: {bad}')
        return net, pick

    def row(self, name, labels, probability):
        pred = probability > self.plan['threshold']
        per_label = f1_score(labels, pred, average=None, zero_division=0)
        return dict(condition=name, samples=len(labels),
                    micro_f1=float(f1_score(labels, pred, average='micro', zero_division=0)),
                    macro_f1=float(np.mean(per_label)),
                    **{f'f1_{label}': float(f1) for label, f1 in zip(LABELS, per_label)})

    @torch.no_grad()
    def test_rows(self, data, zero, variant, net):
        net.eval()
        length = len(zero)
        order = torch.arange(length)
        rows = []

        def predict(indices, mask):
            probabilities = []
            for ids, m in zip(indices.split(self.width), mask.split(self.width)):
                self.pacer.begin()
                m = m.to(self.device)
                lsr, own, pads = self.batch_inputs(data, zero, ids, m)
                probabilities.append(net(self.backend, lsr, m, own, pads, variant,
                                         self.keys(lsr, m, variant)).cpu())
                self.pacer.finish()
            return torch.cat(probabilities).numpy()

        for condition, flag in self.mode_masks.items():
            result = predict(order, flag.cpu()[None].expand(length, -1))
            rows.append(self.row(condition, data['labels'].numpy(), result))
        mix_seed = self.plan['mixed_test_seed']
        order = torch.randperm(length, generator=torch.Generator().manual_seed(mix_seed))
        mask = sample_gated_availability(length, self.plan, np.random.default_rng(mix_seed), 'cpu')[order]
        result = predict(order, mask)
        labels = data['labels'][order].numpy()
        groups = {'mixed_all': torch.ones(length, dtype=torch.bool), 'mixed_missing': ~mask.all(1),
                  'mixed_missing_text': ~mask[:, 0], 'mixed_AV_only': ~mask[:, 0] & mask[:, 1:].all(1),
                  'mixed_A_only': mask[:, 1] & ~mask[:, 0] & ~mask[:, 2]}
        rows.extend(self.row(name, labels[take.numpy()], result[take.numpy()]) for name, take in groups.items())
        return rows

    def final_test(self):
        test = self.cache_split('test')
        zero = self.load_zero('test', test)
        for arm in self.plan['train_arms']:
            self.progress('test_evaluation', arm=arm)
            net, pick = self.load_selected(arm)
            rows = self.test_rows(test, zero, arm, net)
            hmg.write(self.arm_dir(arm)/'test-results.json', dict(variant=arm, rows=rows, selection=pick))
        self.frontend.assert_unchanged()
        self.progress('evaluation_complete')

    def verify(self):
        data = self.cache_split('valid')
        zero = self.load_zero('valid', data)
        ids = torch.arange(self.width)
        mask = sample_gated_availability(len(ids), self.plan, np.random.default_rng(713), self.device)
        lsr, own, pads = self.batch_inputs(data, zero, ids, mask)
        keys = self.keys(lsr, mask, self.parent_arm)
        parent, _ = self.load_selected(self.parent_arm)
        expected = parent(self.backend, lsr, mask, own, pads, self.parent_arm, keys)
        counts, max_drift = {}, {}
        for arm in self.plan['train_arms']:
            net, _ = self.load_selected(self.parent_arm, self.adapter(arm))
            net.requires_grad_(False)
            net.classifier.requires_grad_(True)
            actual = net(self.backend, lsr, mask, own, pads, arm, keys)
            torch.testing.assert_close(actual.detach(), expected.detach(), atol=2e-7, rtol=1e-6)
            threshold = self.plan['threshold']
            torch.testing.assert_close(actual > threshold, expected > threshold, atol=0, rtol=0)
            max_drift[arm] = float((actual.detach() - expected.detach()).abs().max())
            used = [p for p in net.parameters() if p.requires_grad]
            counts[arm] = sum(p.numel() for p in used)
            gradients = torch.autograd.grad(actual.sum(), used)
            assert all(torch.isfinite(grad).all() for grad in gradients)
            assert any(grad.abs().sum() > 0 for grad in gradients)
            if arm != 'original_head':
                assert not any(p.requires_grad for p in net.classifier.weights)
                assert not any(p.requires_grad for p in net.classifier.agg.parameters())
        overhead = abs(counts['dense_head'] - counts['shared_specific_head'])
        assert overhead < .02 * counts['shared_specific_head']
        self.frontend.assert_unchanged()
        hmg.write(ROOT/'preflight.json', dict(initial_predictions_exact=True, max_probability_difference=max_drift,
                                             finite_gradients=True,
                                             trainable_parameters=counts, physical_gpu=self.plan['physical_gpu']))
        self.progress('prepared')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=('prepare', 'train', 'test'))
    parser.add_argument('seed', type=int)
    parser.add_argument('arms', nargs='*')
    cli = parser.parse_args()
    plan = json.loads((ROOT/'plan.json').read_text())
    plan['seed'] = cli.seed
    if os.environ.get('CUDA_VISIBLE_DEVICES') != plan['physical_gpu_uuid']:
        raise ValueError('Training must be pinned to the physical GPU 2 UUID')
    torch.set_num_threads(4)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(plan['allocator_fraction'], device)
    trial = Trial(plan, device)
    if cli.operation == 'prepare':
        trial.verify()
    elif cli.operation == 'train':
        for arm in cli.arms:
            trial.run_arm(arm)
    else:
        trial.final_test()


if __name__ == '__main__':
    main()
