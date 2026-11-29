"""A/D/E frozen-C0 experiment and optional paired classifiers."""
import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch

import train_alpha_hmg_slot as hmg
from models.alpha_generator import missing_alpha_bce
from models.c0_gated_lsr import sample_gated_availability
from models.joint_donor_es import valid_donors, label_neighbors, joint_neighbors
from train_paired_heads import Trial as PairedTrial

ROOT = Path(__file__).resolve().parent.parent


class Trial(PairedTrial):
    def __init__(self, plan, device):
        self.parent_root = ROOT
        self.parent_arm = 'D'
        hmg.PARENTS = dict.fromkeys(plan['head_arms'], 'D')
        hmg.Trial.__init__(self, plan, device)

    def adapter(self, variant='A'):
        net = super().adapter(variant)
        net.missing_only = True
        arm = hmg.PARENTS.get(variant, variant)
        net.retrieval_mix = self.plan['arms'][arm][0]
        return net

    def check_alpha(self):
        data = self.cache_split('valid')
        zero = self.load_zero('valid', data)
        ids = torch.arange(self.width)
        mask = sample_gated_availability(len(ids), self.plan, np.random.default_rng(713), self.device)
        lsr, own, pads = self.batch_inputs(data, zero, ids, mask)
        keys = self.keys(lsr, mask, 'A')

        # Compare the A route with the original frozen-source implementation,
        # after populating the output projection so a zero residual cannot hide changes.
        original = Path(self.plan['source_hmg']) / 'source_code/models/alpha_hmg_slot.py'
        spec = importlib.util.spec_from_file_location('reference_slot_missing', original)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        a = self.adapter('A')
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(573)
            a.last.weight.copy_(torch.randn(a.last.weight.shape) * .025)
        expected = module.AlphaHMG(a.count, a.observed_gate).to(self.device)
        expected.load_state_dict(a.state_dict())
        with torch.no_grad():
            old, old_energy, old_counts = expected(self.backend, lsr, mask, own, pads, 'slot_missing', keys, True)
            new, new_energy, new_counts = a(self.backend, lsr, mask, own, pads, 'A', keys, True)
            for field in ('final', 'alpha', 'beta'):
                torch.testing.assert_close(new[field], old[field], atol=0, rtol=0)
            torch.testing.assert_close(new_energy, old_energy, atol=0, rtol=0)
            assert torch.equal(old_counts, new_counts)
            common = joint_neighbors(keys, mask, a.count)
            assert torch.equal(label_neighbors(keys, mask, a.count, 6, 0),
                               common[:, :, None].expand(-1, -1, 6, -1))
        _, eligible = valid_donors(mask)
        assert bool((eligible.sum(-1) > a.count).any())
        for arm in ('D', 'E'):
            net = self.adapter(arm)
            chosen = label_neighbors(keys, mask, net.count, 6, net.retrieval_mix)
            assert not bool((chosen & ~eligible[:, :, None]).any())
            assert torch.equal(chosen.sum(-1), eligible.sum(-1).clamp_max(net.count)[..., None].expand(-1, -1, 6))
            assert bool((chosen != common[:, :, None]).any())
            result, _, _ = net(self.backend, lsr, mask, own, pads, arm, keys, True, alpha_logits=True)
            labels = data['labels'][ids].to(self.device, dtype=result['final'].dtype)
            aux = missing_alpha_bce(result['alpha_logits'], labels, mask)
            grads = torch.autograd.grad(aux, net.last.weight)[0]
            assert torch.isfinite(grads).all() and grads.abs().sum() > 0
        self.frontend.assert_unchanged()
        hmg.write(ROOT/f'preflight-{self.device.type}.json', dict(
            original_A_exact=True, valid_and_changed_label_neighbors=True,
            missing_alpha_gradient=True, device=str(self.device)))
        if self.device.type == 'cuda':
            self.progress('prepared')

    @torch.no_grad()
    def neighbor_diagnostics(self):
        data = self.cache_split('valid')
        zero = self.load_zero('valid', data)
        seed = self.plan['mixed_validation_seed']
        order = torch.randperm(len(zero), generator=torch.Generator().manual_seed(seed))
        masks = sample_gated_availability(len(zero), self.plan, np.random.default_rng(seed), 'cpu')
        count = self.plan['neighbor_count']
        pairs = torch.triu_indices(6, 6, offset=1, device=self.device)
        summary = {arm: dict(overlap=0., n=[0]*6,
                             label_positive=[0.]*6,label_candidate=[0.]*6) for arm in self.plan['arms']}
        total = rich_count = 0
        for ids in order.split(self.width):
            self.pacer.begin()
            mask = masks[ids].to(self.device)
            lsr, _, _ = self.batch_inputs(data, zero, ids, mask)
            keys = self.keys(lsr, mask, 'A')
            _, eligible = valid_donors(mask)
            capacity = eligible.sum(-1)
            rich = capacity > count
            total += int((~mask).sum())
            rich_count += int(rich.sum())
            if rich.any():
                labels = data['labels'][ids].to(self.device, dtype=lsr.dtype)
                ij, _ = rich.nonzero(as_tuple=True)
                positive = labels[ij].bool()
                pool_rate = (eligible[rich].to(lsr.dtype) @ labels) / capacity[rich].unsqueeze(-1)
                label_counts = positive.sum(0).cpu().tolist()
                for arm, values in summary.items():
                    chosen = label_neighbors(keys, mask, count, 6, self.plan['arms'][arm][0])[rich]
                    overlap = (chosen[:, pairs[0]] & chosen[:, pairs[1]]).sum(-1).float() / count
                    donor_rate = (chosen.transpose(1, 2) * labels[None]).sum(1) / count
                    values['overlap'] += float(overlap.mean(1).sum())
                    values['label_positive'] = [a+b for a,b in zip(values['label_positive'], (donor_rate*positive).sum(0).cpu().tolist())]
                    values['label_candidate'] = [a+b for a,b in zip(values['label_candidate'], (pool_rate*positive).sum(0).cpu().tolist())]
                    values['n'] = [a+b for a,b in zip(values['n'], label_counts)]
            self.pacer.finish()
        for values in summary.values():
            values['overlap'] = values['overlap']/rich_count if rich_count else None
            for field in ('label_positive','label_candidate'):
                values[field] = [v/n if n else None for v,n in zip(values[field], values['n'])]
        hmg.write(ROOT/'validation-neighbors.json', dict(
            target_count=total, targets_with_more_than_four=rich_count, scores=summary))
        self.progress('diagnostics_complete')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=('cpu-check', 'prepare', 'train', 'test', 'diagnostics', 'head-prepare'))
    parser.add_argument('seed', type=int)
    parser.add_argument('arm', nargs='*')
    cli = parser.parse_args()
    plan = json.loads((ROOT/'plan.json').read_text())
    plan['seed'] = cli.seed
    torch.set_num_threads(4)
    if cli.operation == 'cpu-check':
        device = torch.device('cpu')
    else:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != plan['physical_gpu_uuid']:
            raise ValueError(f"Expected physical GPU {plan['physical_gpu']}")
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(plan['allocator_fraction'], device)
    trial = Trial(plan, device)
    if cli.operation in ('prepare', 'cpu-check'):
        trial.check_alpha()
    elif cli.operation == 'head-prepare':
        trial.plan['train_arms'] = plan['head_arms']
        trial.verify()
    elif cli.operation == 'diagnostics':
        trial.neighbor_diagnostics()
    elif cli.operation == 'train':
        for arm in cli.arm:
            trial.run_arm(arm)
    else:
        trial.plan['train_arms'] = cli.arm
        trial.final_test()


if __name__ == '__main__':
    main()
