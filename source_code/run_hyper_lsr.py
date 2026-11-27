"""Generate hyper-modality features at the three CARAT input slots."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import train_alpha_hmg_slot as hmg
from models.alpha_generator import missing_alpha_bce
from models.c0_gated_lsr import sample_gated_availability
from train_paired_heads import Trial as EvaluationTrial

ROOT = Path(__file__).resolve().parent.parent


class Trial(EvaluationTrial):
    def __init__(self, plan, device):
        hmg.Trial.__init__(self, plan, device)

    def adapter(self, variant='H'):
        model = hmg.Trial.adapter(self, variant)
        model.replace_inputs = True
        model.missing_only = True  # Relative alpha penalty is over missing targets, as in D.
        model.retrieval_mix = self.plan['arms'][variant][0]
        return model

    def keys(self, lsr, available, variant):
        # Unlike D, H runs even for samples or batches with all modalities present.
        return self.backend.index_features(lsr.masked_fill(~available[..., None, None], 0.))

    def load_selected(self, variant, net=None):
        return hmg.Trial.load_selected(self, variant, net)

    def verify(self):
        data = self.cache_split('valid')
        zero = self.load_zero('valid', data)
        ids = torch.arange(self.width)
        rng = np.random.default_rng(713)
        mixed = sample_gated_availability(len(ids), self.plan, rng, self.device)
        targets = data['labels'][ids].to(self.device)
        net = self.adapter()
        route_reads = {}
        for mode, flag in [*self.mode_masks.items(), ('mixed', None)]:
            mask = flag[None].expand(len(ids), -1) if flag is not None else mixed
            lsr, own, pads = self.batch_inputs(data, zero, ids, mask)
            keys = self.keys(lsr, mask, 'H')
            captures = []
            hook = net.last.register_forward_pre_hook(lambda module, args: captures.append(tuple(args[0].shape)))
            try:
                outputs, energy, _ = net(self.backend, lsr, mask, own, pads, 'H', keys, True, alpha_logits=True)
            finally:
                hook.remove()
            assert len(captures) == 1 and captures[0][:2] == (len(ids)*3, 6)
            route_reads[mode] = captures[0][0]
            expected = self.backend.predict(own, pads)
            torch.testing.assert_close(outputs['final'], expected, rtol=0, atol=0)
            loss = F.binary_cross_entropy(outputs['final'], targets.to(outputs['final'].dtype))
            loss += .01*energy + .1*missing_alpha_bce(outputs['alpha_logits'], targets.to(outputs['final'].dtype), mask)
            gradient = torch.autograd.grad(loss, net.last.weight)[0]
            assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0

        # Check the actual changed path after a nonzero adapter update.
        with torch.no_grad():
            net.last.weight.copy_(gradient.sign()*.001)
            out = net(self.backend, lsr, mask, own, pads, 'H', keys)
            torch.testing.assert_close(out, out, equal_nan=False)
            assert (out != expected).any()
            changed_data = dict(data, features=data['features'].clone())
            features = changed_data['features'][ids].clone()
            features[~mask.cpu()] = 1e5
            changed_data['features'][ids] = features
            changed_lsr, changed_own, changed_pads = self.batch_inputs(changed_data, zero, ids, mask)
            torch.testing.assert_close(changed_lsr, lsr, rtol=0, atol=0)
            changed = net(self.backend, changed_lsr, mask, changed_own, changed_pads, 'H',
                          self.keys(changed_lsr, mask, 'H'))
            torch.testing.assert_close(changed, out, rtol=0, atol=0)
        self.frontend.assert_unchanged()
        hmg.write(ROOT/f'preflight-{self.device.type}.json', dict(
            zero_initialization_matches_C0=True, updated_adapter_changes_prediction=True,
            missing_input_perturbation_invariant=True, finite_gradient=True, routes=route_reads,
            physical_gpu=self.plan['physical_gpu'] if self.device.type=='cuda' else None))
        if self.device.type == 'cuda':
            self.progress('prepared')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=('cpu-check','prepare','train','test'))
    parser.add_argument('seed', type=int)
    parser.add_argument('arms', nargs='*')
    args = parser.parse_args()
    import json
    plan = json.loads((ROOT/'plan.json').read_text())
    plan['seed'] = args.seed
    torch.set_num_threads(4)
    if args.operation == 'cpu-check':
        device = torch.device('cpu')
    else:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != plan['physical_gpu_uuid']:
            raise ValueError('Worker must be pinned to the selected physical GPU UUID')
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(plan['allocator_fraction'], device)
    trial = Trial(plan, device)
    if args.operation in ('cpu-check','prepare'):
        trial.verify()
    elif args.operation == 'train':
        trial.run_arm('H')
    else:
        trial.final_test()


if __name__ == '__main__':
    main()
