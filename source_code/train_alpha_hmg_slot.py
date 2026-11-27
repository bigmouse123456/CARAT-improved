"""Fixed stage protocol for HME generation inside alpha; test after selection."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

import train_batch_alpha_es as legacy
from models.alpha_hmg_slot import AlphaHMG
from models.alpha_generator import missing_alpha_bce
from models.c0_gated_lsr import sample_gated_availability
from models.joint_donor_es import joint_neighbors
from train_alpha_residual import log, write
from utils.shared_aligned_data import load_aligned_splits

ROOT = Path(__file__).resolve().parent.parent
PARENTS = {'slot_all_head': 'slot_all', 'slot_all_ema_head': 'slot_all_ema'}


def save_state(path, tensors):
    tmp = path.with_suffix('.tmp')
    torch.save(tensors, tmp)
    tmp.replace(path)


class Trial(legacy.Pilot):
    def progress(self, phase, **details):
        write(ROOT / f"progress-seed{self.plan['seed']}.json", dict(phase=phase, seed=self.plan['seed'], **details))
        log(phase, seed=self.plan['seed'], **details)

    def adapter(self, variant='slot_missing'):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.plan['seed'])
            net = AlphaHMG(self.plan['neighbor_count'], self.plan['observed_gate']).to(self.device)
        if 'ema' in variant:
            net.install_bank(self.backend)
        if variant in PARENTS:
            net.install_classifier(self.backend)
        return net

    def prepare(self):
        train = self.cache_split('train')
        datasets = load_aligned_splits(self.args, ('train', 'valid'))
        self.preflight(datasets['train'], train)
        first = next(iter(DataLoader(datasets['train'], batch_size=self.width, shuffle=False)))
        full, missing = train['features'][:len(first[0])].to(self.device), self.missing_feature(first)
        available = sample_gated_availability(len(full), self.plan, np.random.default_rng(713), self.device)
        lsr = torch.where(available[..., None, None], full, missing)
        own, pads = self.backend.components(lsr)
        keys = self.keys(lsr, available, 'slot_all')
        net = self.adapter('slot_all_ema_head')
        base = self.backend.predict(own, pads)
        pred, energy, counts = net(self.backend, lsr, available, own, pads, 'slot_all', keys, True)
        torch.testing.assert_close(pred['final'], base, rtol=0, atol=0)
        assert torch.equal(counts, joint_neighbors(keys, available, self.plan['neighbor_count']).sum(-1))
        (pred['final'].mean()+energy).backward()
        assert net.last.weight.grad is not None and torch.isfinite(net.last.weight.grad).all()
        assert net.classifier.weights[0].grad is not None
        assert all(p.grad is None for p in self.frontend.model.parameters())
        # EMA must agree with a literal ordered reference, and no absent label memberships update.
        reference = net.bank.clone()
        momentum = self.plan['ema_rate']
        targets = first[6].to(self.device)
        vectors = F.normalize(self.backend.project(lsr), dim=-1)
        for i in range(len(lsr)):
            used = available[i, :, None, None] & torch.stack((targets[i] > 0, targets[i] == 0), -1)[None]
            reference = torch.where(used[..., None], reference*momentum + vectors[i, :, :, None]*(1-momentum), reference)
        net.ema_update(self.backend, lsr, available, targets, momentum)
        torch.testing.assert_close(net.bank, reference, rtol=0, atol=3e-6)
        write(ROOT/'hmg-preflight.json', dict(exact_zero_slot_and_head=True, three_routes_backward=True,
              original_neighbors=True, observed_only_ema_reference_match=True, bank_momentum=momentum))
        for split in ('train','valid'):
            data = train if split == 'train' else self.cache_split(split)
            self.save_zero(split, datasets.pop(split), data)
        self.frontend.assert_unchanged()
        self.progress('prepared')

    def save_zero(self, split, dataset, data):
        path = ROOT / 'zero-cache' / f'{split}.pt'
        path.parent.mkdir(exist_ok=True)
        values = self.prepare_zero_slots(split, dataset, data)
        save_state(path, values)
        write(path.with_suffix('.json'), dict(sha256=legacy.digest(path), rows=len(values),
             reference=self.plan['cache_manifest_sha256']))

    def load_zero(self, split, data):
        path = ROOT / 'zero-cache' / f'{split}.pt'
        meta = json.loads(path.with_suffix('.json').read_text())
        if meta['sha256'] != legacy.digest(path) or meta['reference'] != self.plan['cache_manifest_sha256']:
            raise ValueError(f'Corrupt zero cache {split}')
        features = torch.load(path, map_location='cpu', weights_only=True)
        assert features.shape == data['features'].shape and features.dtype == data['features'].dtype
        return features

    def arm_dir(self, variant):
        return ROOT / f"seed{self.plan['seed']}" / variant

    def load_selected(self, variant, net=None):
        folder = self.arm_dir(variant)
        pick = json.loads((folder/'selection.json').read_text())
        if legacy.digest(folder/'best.pt') != pick['checkpoint_sha256']:
            raise ValueError(f'Invalid checkpoint for {variant}')
        if net is None:
            net = self.adapter(variant)
        mismatches = net.load_state_dict(torch.load(folder/'best.pt', map_location='cpu', weights_only=True), strict=net.classifier is None or variant in PARENTS)
        if mismatches.unexpected_keys or any(not k.startswith('classifier.') for k in mismatches.missing_keys):
            raise ValueError(f'Unexpected parameter change: {mismatches}')
        return net, pick

    def run_arm(self, variant):
        train, valid = self.cache_split('train'), self.cache_split('valid')
        zero, zero_valid = self.load_zero('train',train), self.load_zero('valid',valid)
        net = self.adapter(variant)
        parent = PARENTS.get(variant)
        head_only = parent is not None
        parent_selection = None
        if head_only:
            net, parent_selection = self.load_selected(parent, net)
            net.requires_grad_(False)
            net.classifier.requires_grad_(True)
        frozen_names = {name: v.detach().cpu().clone() for name,v in net.state_dict().items() if not name.startswith('classifier.')} if head_only else {}
        params = [p for p in net.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self.plan['head_lr' if head_only else 'lr'], weight_decay=0.)
        baseline = self.mixed_eval(valid, zero_valid, variant, 'validation', net)
        folder = self.arm_dir(variant)
        folder.mkdir(parents=True, exist_ok=False)
        checkpoint = folder/'best.pt'
        best_epoch, best = 0, legacy.missing_score(baseline)
        save_state(checkpoint, net.state_dict())
        history = [dict(epoch=0, validation=baseline, validation_mixed_missing=best)]
        write(folder/'history.json', history)
        generator = torch.Generator().manual_seed(self.plan['seed'])
        prefix = 'head_' if head_only else ''
        auxiliary_weight = 0. if head_only else self.plan.get('arms', {}).get(variant, (0, 0))[1]
        seed = self.plan['seed']
        bank_initial = net.bank.detach().clone()
        for epoch in range(1, self.plan[prefix+'epochs']+1):
            net.train()
            rng = np.random.default_rng(np.random.SeedSequence([1000000+seed,epoch-1]))
            pairing = hashlib.sha256()
            losses, energies, auxiliaries = [], [], []
            self.progress('training', arm=variant, epoch=epoch, step=0, total_steps=len(zero)//self.width)
            for step, ids in enumerate(torch.randperm(len(zero), generator=generator).split(self.width), 1):
                if len(ids) != self.width:
                    break
                self.pacer.begin()
                mask = sample_gated_availability(len(ids), self.plan, rng, self.device)
                pairing.update(ids.numpy().tobytes())
                pairing.update(mask.cpu().numpy().tobytes())
                lsr, own, pads = self.batch_inputs(train, zero, ids, mask)
                outputs, energy, _ = net(self.backend, lsr, mask, own, pads, variant,
                    self.keys(lsr, mask, variant), True, alpha_logits=bool(auxiliary_weight))
                labels = train['labels'][ids].to(self.device, dtype=outputs['final'].dtype)
                bce = F.binary_cross_entropy(outputs['final'], labels)
                loss = bce if head_only else bce + .01*energy
                if auxiliary_weight:
                    auxiliary = missing_alpha_bce(outputs['alpha_logits'], labels, mask)
                    loss = loss + auxiliary_weight * auxiliary
                    auxiliaries.append(float(auxiliary.detach()))
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss')
                if loss.requires_grad:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                    optimizer.step()
                if variant == 'slot_all_ema':
                    net.ema_update(self.backend, lsr, mask, labels, self.plan['ema_rate'])
                losses.append(float(bce.detach()))
                energies.append(float(energy.detach()))
                if step % 50 == 0:
                    self.progress('training', arm=variant, epoch=epoch, step=step, total_steps=len(zero)//self.width)
                self.pacer.finish()
            validation = self.mixed_eval(valid, zero_valid, variant, 'validation', net)
            score = legacy.missing_score(validation)
            if score > best:
                best, best_epoch = score, epoch
                save_state(checkpoint, net.state_dict())
            drift = float((net.bank-bank_initial).norm()) if net.bank.numel() else 0.
            history.append(dict(epoch=epoch, bce=float(np.mean(losses)), relative_alpha_energy=float(np.mean(energies)),
                missing_alpha_bce=float(np.mean(auxiliaries)) if auxiliaries else None,
                training_order_and_mask_sha256=pairing.hexdigest(), validation=validation,
                validation_mixed_missing=score, prototype_bank_l2_drift=drift))
            write(folder/'history.json', history)
            self.progress('epoch_completed', arm=variant, epoch=epoch, score=score, best_epoch=best_epoch)
            if epoch >= self.plan[prefix+'minimum_epochs'] and epoch-best_epoch >= self.plan[prefix+'patience']:
                break
        for name, ref in frozen_names.items():
            if not torch.equal(net.state_dict()[name].detach().cpu(), ref):
                raise ValueError(f'Phase B modified frozen {name}')
        self.frontend.assert_unchanged()
        write(folder/'selection.json', dict(epoch=best_epoch, score=best, trained_epochs=epoch,
               checkpoint_sha256=legacy.digest(checkpoint), parent=parent, parent_selection=parent_selection,
               validation=history[best_epoch]['validation']))
        self.progress('selected', arm=variant, epoch=best_epoch, trained_epochs=epoch, score=best)

    def prepare_test(self):
        data = self.cache_split('test')
        dataset = load_aligned_splits(self.args, ('test',))['test']
        self.save_zero('test', dataset, data)
        self.progress('test_prepared')

    def final_test(self):
        test = self.cache_split('test')
        zero = self.load_zero('test',test)
        for arm in self.plan['train_arms']:
            self.progress('test_evaluation', arm=arm)
            net, pick = self.load_selected(arm)
            rows = self.evaluate(test, zero, arm, net) + self.mixed_eval(test, zero, arm, 'test', net)
            write(self.arm_dir(arm)/'test-results.json', dict(variant=arm, rows=rows, selection=pick))
        self.frontend.assert_unchanged()
        self.progress('evaluation_complete')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=('prepare','train','prepare-test','test'))
    parser.add_argument('seed', type=int, choices=(1,2,3))
    parser.add_argument('arm', nargs='*')
    args = parser.parse_args()
    plan = json.loads((ROOT/'plan.json').read_text())
    plan['seed'] = args.seed
    if os.environ.get('CUDA_VISIBLE_DEVICES') != plan['physical_gpu_uuid']:
        raise ValueError('GPU UUID not pinned to physical card 2')
    torch.set_num_threads(4)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(plan['allocator_fraction'], device)
    trial = Trial(plan, device)
    if args.operation == 'train':
        if not args.arm or any(a not in plan['train_arms'] for a in args.arm):
            raise ValueError('Invalid training arm')
        for arm in args.arm:
            trial.run_arm(arm)
    elif args.operation == 'prepare':
        trial.prepare()
    elif args.operation == 'prepare-test':
        trial.prepare_test()
    else:
        trial.final_test()


if __name__ == '__main__':
    main()
