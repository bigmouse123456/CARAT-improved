"""Train & evaluate ESProtoBankAlpha v2 (2-epoch warmup + Cosine LR + polarity BCE)."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F

import train_alpha_hmg_slot as hmg
from models.alpha_generator import missing_alpha_bce
from models.c0_gated_lsr import sample_gated_availability
from models.es_proto_bank_alpha import ESProtoBankAlpha, TrainingMemoryBank
from train_paired_heads import Trial as EvaluationTrial

ROOT = Path(__file__).resolve().parent.parent
ARM = 'es_proto_bank_v2'


class Trial(EvaluationTrial):
    def __init__(self, plan, device):
        hmg.Trial.__init__(self, plan, device)
        self._memory_bank = None

    def memory_bank(self, train_data=None):
        if self._memory_bank is None:
            if train_data is None:
                train_data = self.cache_split('train')
            self._memory_bank = TrainingMemoryBank(train_data['features'], self.backend, self.device)
        return self._memory_bank

    def adapter(self, variant=ARM):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.plan['seed'])
            return ESProtoBankAlpha(
                self.backend,
                hidden=256,
                width=self.plan['width'],
                labels=6,
                k=self.plan['neighbor_count'],
                retrieval_mix=self.plan['retrieval_mix'],
                retrieval_temp=self.plan['retrieval_temp'],
                proto_temp=self.plan['proto_temp'],
                dual_own_max=self.plan['dual_own_max'],
            ).to(self.device)

    def load_selected(self, variant=ARM, net=None):
        folder = self.arm_dir(variant)
        pick = json.loads((folder / 'selection.json').read_text())
        checkpoint = folder / 'best.pt'
        if hmg.legacy.digest(checkpoint) != pick['checkpoint_sha256']:
            raise ValueError(f'Invalid checkpoint for {variant}')
        if net is None:
            net = self.adapter(variant)
        net.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        return net, pick

    @torch.no_grad()
    def mixed_eval(self, data, zero, variant, split, net=None):
        seed = self.plan['mixed_' + split + '_seed']
        order = torch.randperm(len(zero), generator=torch.Generator().manual_seed(seed))
        masks = sample_gated_availability(len(zero), self.plan, np.random.default_rng(seed), 'cpu')
        bank = self.memory_bank()
        if net is not None:
            net.eval()
        predictions, counts = [], []
        for ids in order.split(self.width):
            self.pacer.begin()
            mask = masks[ids].to(self.device)
            lsr, own, pads = self.batch_inputs(data, zero, ids, mask)
            out = net(self.backend, lsr, mask, own, pads, bank, exclude_ids=None, return_details=True)
            predictions.append(out['final'].cpu())
            counts.append(out['counts'].cpu())
            self.pacer.finish()
        y = data['labels'][order].numpy()
        pred = torch.cat(predictions).numpy() > self.plan['threshold']
        count, mask = torch.cat(counts), masks[order]
        rows = []
        sets = {
            'all': torch.ones(len(order), dtype=torch.bool),
            'missing': ~mask.all(1),
            'missing_text': ~mask[:, 0],
            'AV_only': ~mask[:, 0] & mask[:, 1:].all(1),
        }
        for group, take in sets.items():
            slots = ~mask[take]
            if group in ('missing_text', 'AV_only'):
                slots[:, 1:] = False
            selected = count[take][slots]
            rows.append(dict(
                condition='mixed_' + group,
                samples=int(take.sum()),
                micro_f1=float(f1_score(y[take], pred[take], average='micro', zero_division=0)),
                neighbor_hit_rate=float((selected > 0).float().mean()) if selected.numel() else None,
                mean_selected_neighbors=float(selected.float().mean()) if selected.numel() else None,
            ))
        return rows

    @torch.no_grad()
    def test_rows(self, data, zero, variant, net):
        net.eval()
        bank = self.memory_bank()
        length = len(zero)
        order = torch.arange(length)
        rows = []

        def predict(indices, mask):
            probabilities = []
            for ids, m in zip(indices.split(self.width), mask.split(self.width)):
                self.pacer.begin()
                m = m.to(self.device)
                lsr, own, pads = self.batch_inputs(data, zero, ids, m)
                probabilities.append(net(self.backend, lsr, m, own, pads, bank, exclude_ids=None).cpu())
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
        groups = {
            'mixed_all': torch.ones(length, dtype=torch.bool),
            'mixed_missing': ~mask.all(1),
            'mixed_missing_text': ~mask[:, 0],
            'mixed_AV_only': ~mask[:, 0] & mask[:, 1:].all(1),
            'mixed_A_only': mask[:, 1] & ~mask[:, 0] & ~mask[:, 2],
        }
        rows.extend(self.row(name, labels[take.numpy()], result[take.numpy()]) for name, take in groups.items())
        return rows

    def compute_losses(self, out, labels, true_lsr, mask, warmup):
        missing = ~mask
        labels_3 = labels.unsqueeze(1).expand(-1, 3, -1)

        l_aux_beta = F.binary_cross_entropy_with_logits(out['aux_beta_logits'], labels)
        l_aux_agg = F.binary_cross_entropy_with_logits(out['aux_agg_logits'], labels_3)
        l_aux_alpha = missing_alpha_bce(out['aux_alpha_logits'], labels, mask)
        if bool(missing.any()):
            l_mse = F.mse_loss(out['recon_missing'][missing], true_lsr[missing])
            l_proto = F.binary_cross_entropy_with_logits(out['proto_diff'][missing], labels_3[missing])
        else:
            zero = out['recon_missing'].sum() * 0.
            l_mse, l_proto = zero, zero

        recon_loss = (
            l_aux_beta + l_aux_agg
            + self.plan['alpha_bce_weight'] * l_aux_alpha
            + self.plan['mse_weight'] * l_mse
            + self.plan['proto_bce_weight'] * l_proto
        )
        if warmup:
            return recon_loss, l_aux_beta, l_aux_agg, l_aux_alpha, l_mse, l_proto

        l_beta = F.binary_cross_entropy_with_logits(out['beta_logits'], labels)
        l_agg = F.binary_cross_entropy_with_logits(out['agg_logits'], labels_3)
        l_alpha = missing_alpha_bce(out['alpha_logits'], labels, mask)
        gated_loss = (
            l_beta + l_agg
            + self.plan['alpha_bce_weight'] * l_alpha
            + self.plan['aux_cls_weight'] * (l_aux_beta + l_aux_agg)
            + self.plan['mse_weight'] * l_mse
            + self.plan['proto_bce_weight'] * l_proto
        )
        return gated_loss, l_beta, l_agg, l_alpha, l_mse, l_proto

    def verify(self):
        train = self.cache_split('train')
        valid = self.cache_split('valid')
        zero_valid = self.load_zero('valid', valid)
        bank = self.memory_bank(train)
        net = self.adapter()

        ids = torch.arange(7)
        masks = torch.stack([self.mode_masks[m] for m in ('TAV', 'TA', 'TV', 'AV', 'T', 'A', 'V')])
        lsr, own, pads = self.batch_inputs(valid, zero_valid, ids, masks)
        base = self.backend.predict(own, pads)

        # 1. Exact C0 equivalence at initialization across all 7 modes
        out = net(self.backend, lsr, masks, own, pads, bank, exclude_ids=None, return_details=True)
        torch.testing.assert_close(out['final'], base, atol=2e-6, rtol=1e-5)

        # 2. Fixed AV gets 100% training-bank neighbor hits at batch_size=1
        av_mask = self.mode_masks['AV'][None].expand(1, -1)
        lsr1, own1, pads1 = self.batch_inputs(valid, zero_valid, ids[:1], av_mask)
        out1 = net(self.backend, lsr1, av_mask, own1, pads1, bank, exclude_ids=None, return_details=True)
        assert int(out1['counts'][0, 0]) == self.plan['neighbor_count']

        # 3a. Step 1 warmup gradients: ALL internal modules (including cross_attn, ffn, donor_gate[0]) nonzero!
        labels = valid['labels'][ids].to(self.device, dtype=out['final'].dtype)
        true_lsr = valid['features'][ids].to(self.device)
        w_loss, *_ = self.compute_losses(out, labels, true_lsr, masks, warmup=True)
        internal_params = (
            net.semantic.prompts,
            net.proto_queries[0].weight,
            net.cross_attn.in_proj_weight,
            net.ffn[0].weight,
            net.donor_gate[0][0].weight,
            net.donor_gate[0][-1].weight,
            net.lsr_heads[0].weight,
        )
        grads_w = torch.autograd.grad(w_loss, internal_params, retain_graph=True)
        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads_w)

        # 3b. Step 1 gated-stage gradients: own_gate and pad_gate ALSO nonzero!
        g_loss, *_ = self.compute_losses(out, labels, true_lsr, masks, warmup=False)
        grads_g = torch.autograd.grad(g_loss, (net.own_gate, net.pad_gate) + internal_params)
        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads_g)
        assert all(p.grad is None for p in self.frontend.model.parameters())

        # 4. Zero-leakage, TAV lock, and dual-missing own_gate cap check
        with torch.no_grad():
            net.own_gate.fill_(0.5)
            net.pad_gate.fill_(0.5)
            net.project_gates()
            assert float(net.own_gate[1].max()) <= self.plan['dual_own_max'] + 1e-7
            ref_open = net(self.backend, lsr, masks, own, pads, bank, exclude_ids=None)
            torch.testing.assert_close(ref_open[0], base[0], atol=2e-6, rtol=1e-5)

            perturbed = lsr.masked_fill(~masks[..., None, None], 9999.)
            r1, p1, d1, _ = net.reconstruct_missing(self.backend, lsr, masks, bank, exclude_ids=None)
            r2, p2, d2, _ = net.reconstruct_missing(self.backend, perturbed, masks, bank, exclude_ids=None)
            torch.testing.assert_close(r1, r2, atol=0, rtol=0)
            torch.testing.assert_close(p1, p2, atol=0, rtol=0)
            torch.testing.assert_close(d1, d2, atol=0, rtol=0)

            av2_mask = self.mode_masks['AV'][None].expand(4, -1)
            lsr_av, _, _ = self.batch_inputs(valid, zero_valid, ids[:4], av2_mask)
            _, cp_av, _, _ = net.reconstruct_missing(self.backend, lsr_av, av2_mask, bank, exclude_ids=None)
            assert not torch.allclose(cp_av[0, 0], cp_av[1, 0])

        # 5. Self-exclusion check during training
        t_ids = torch.arange(4)
        t_mask = self.mode_masks['AV'][None].expand(4, -1)
        t_lsr = train['features'][t_ids].to(self.device)
        _, stats_excl, _ = bank.retrieve(t_lsr, t_mask, self.backend, k=self.plan['neighbor_count'],
                                         mix=self.plan['retrieval_mix'], temp=self.plan['retrieval_temp'],
                                         exclude_ids=t_ids)
        assert bool((stats_excl[..., 0] < 0.99999).any())

        self.frontend.assert_unchanged()
        hmg.write(ROOT / f'preflight-{self.device.type}.json', dict(
            exact_c0_init=True,
            batch1_fixed_av_bank_hit=True,
            step1_unattenuated_recon_gradients=True,
            step1_gated_gradients=True,
            dual_own_cap_enforced=True,
            tav_strictly_preserved=True,
            hidden_input_zero_leakage=True,
            sample_conditioned_es_prototypes=True,
            train_self_exclusion=True,
        ))
        self.progress('prepared')

    def _set_lr(self, opt, epoch):
        total = self.plan['epochs']
        warm = self.plan['warmup_epochs']
        if epoch <= warm:
            scale = 1.0
        else:
            prog = (epoch - warm - 1) / max(1, total - warm - 1)
            min_ratio = self.plan['min_lr'] / self.plan['lr']
            scale = min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]['lr'] = self.plan['lr'] * scale
        opt.param_groups[1]['lr'] = (0.0 if epoch <= warm else self.plan['gate_lr'] * scale)

    def train_arm(self, resume=False):
        train, valid = self.cache_split('train'), self.cache_split('valid')
        zero, zero_valid = self.load_zero('train', train), self.load_zero('valid', valid)
        bank = self.memory_bank(train)
        net = self.adapter()
        gate_ids = {id(net.own_gate), id(net.pad_gate)}
        body_params = [p for p in net.parameters() if id(p) not in gate_ids]
        gate_params = [net.own_gate, net.pad_gate]
        all_params = body_params + gate_params
        opt = torch.optim.AdamW([
            dict(params=body_params, lr=self.plan['lr'], weight_decay=self.plan['weight_decay']),
            dict(params=gate_params, lr=0.0, weight_decay=0.0),
        ])

        folder = self.arm_dir(ARM)
        gen = torch.Generator().manual_seed(self.plan['seed'])
        epoch = 0
        if resume:
            checkpoint = torch.load(folder / 'latest.pt', map_location='cpu', weights_only=True)
            rows = json.loads((folder / 'history.json').read_text())
            epoch = checkpoint['epoch']
            if [row['epoch'] for row in rows] != list(range(epoch + 1)):
                raise ValueError(f'Checkpoint and training history disagree for {folder}')
            best = max(rows, key=lambda row: row['validation_mixed_missing'])
            best_epoch, best_score = checkpoint['best_epoch'], checkpoint['best_score']
            if (best_epoch, best_score) != (best['epoch'], best['validation_mixed_missing']):
                raise ValueError(f'Checkpoint and validation selection disagree for {folder}')
            net.load_state_dict(checkpoint['model'])
            opt.load_state_dict(checkpoint['optimizer'])
            gen.set_state(checkpoint['generator'])
            del checkpoint
            self.progress('resumed', arm=ARM, epoch=epoch, best_epoch=best_epoch)
        else:
            folder.mkdir(parents=True, exist_ok=False)
            baseline = self.mixed_eval(valid, zero_valid, ARM, 'validation', net)
            best_epoch, best_score = 0, hmg.legacy.missing_score(baseline)
            hmg.save_state(folder / 'best.pt', net.state_dict())
            rows = [dict(epoch=0, validation=baseline, validation_mixed_missing=best_score)]
            hmg.write(folder / 'history.json', rows)

        for next_epoch in range(epoch + 1, self.plan['epochs'] + 1):
            if epoch >= self.plan['minimum_epochs'] and epoch - best_epoch >= self.plan['patience']:
                break
            epoch = next_epoch
            warmup = epoch <= self.plan['warmup_epochs']
            net.own_gate.requires_grad_(not warmup)
            net.pad_gate.requires_grad_(not warmup)
            self._set_lr(opt, epoch)

            net.train()
            rng = np.random.default_rng(np.random.SeedSequence([1000000 + self.plan['seed'], epoch - 1]))
            pair = hashlib.sha256()
            meter = []
            steps = len(zero) // self.width
            stage = 'warmup_recon' if warmup else 'gated_joint'
            self.progress('training', arm=ARM, epoch=epoch, stage=stage, step=0, total_steps=steps)
            for step, ids in enumerate(torch.randperm(len(zero), generator=gen).split(self.width), 1):
                if len(ids) != self.width:
                    break
                self.pacer.begin()
                mask = sample_gated_availability(len(ids), self.plan, rng, self.device)
                pair.update(ids.numpy().tobytes())
                pair.update(mask.cpu().numpy().tobytes())
                lsr, own, pads = self.batch_inputs(train, zero, ids, mask)
                out = net(self.backend, lsr, mask, own, pads, bank, exclude_ids=ids, return_details=True)

                labels = train['labels'][ids].to(self.device, dtype=out['final'].dtype)
                complete = train['features'][ids].to(self.device)
                loss, l_beta, l_agg, l_alpha, l_mse, l_proto = self.compute_losses(
                    out, labels, complete, mask, warmup=warmup
                )

                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss')
                opt.zero_grad(set_to_none=True)
                loss.backward()
                active_params = body_params if warmup else all_params
                nn.utils.clip_grad_norm_(active_params, 1., error_if_nonfinite=True)
                opt.step()
                if warmup:
                    with torch.no_grad():
                        net.own_gate.zero_()
                        net.pad_gate.zero_()
                else:
                    net.project_gates()
                meter.append((
                    float(l_beta.detach()), float(l_agg.detach()),
                    float(l_alpha.detach()), float(l_mse.detach()), float(l_proto.detach()),
                ))
                if step % 50 == 0:
                    self.progress('training', arm=ARM, epoch=epoch, stage=stage, step=step, total_steps=steps)
                self.pacer.finish()

            validation = self.mixed_eval(valid, zero_valid, ARM, 'validation', net)
            score = hmg.legacy.missing_score(validation)
            if score > best_score:
                best_epoch, best_score = epoch, score
                hmg.save_state(folder / 'best.pt', net.state_dict())
            metrics = np.mean(meter, axis=0)
            rows.append(dict(
                epoch=epoch,
                stage=stage,
                lr_body=float(opt.param_groups[0]['lr']),
                lr_gate=float(opt.param_groups[1]['lr']),
                beta_bce=float(metrics[0]),
                agg_bce=float(metrics[1]),
                missing_alpha_bce=float(metrics[2]),
                missing_mse=float(metrics[3]),
                proto_bce=float(metrics[4]),
                mean_own_gate_single=float(net.own_gate[0].detach().mean()),
                mean_own_gate_dual=float(net.own_gate[1].detach().mean()),
                mean_pad_gate=float(net.pad_gate.detach().mean()),
                training_order_and_mask_sha256=pair.hexdigest(),
                validation=validation,
                validation_mixed_missing=score,
            ))
            hmg.write(folder / 'history.json', rows)
            hmg.save_state(folder / 'latest.pt', dict(
                epoch=epoch, model=net.state_dict(), optimizer=opt.state_dict(),
                generator=gen.get_state(), best_epoch=best_epoch, best_score=best_score,
            ))
            self.progress('epoch_completed', arm=ARM, epoch=epoch, stage=stage, score=score, best_epoch=best_epoch)

        self.frontend.assert_unchanged()
        hmg.write(folder / 'selection.json', dict(
            epoch=best_epoch,
            score=best_score,
            trained_epochs=epoch,
            checkpoint_sha256=hmg.legacy.digest(folder / 'best.pt'),
            validation=rows[best_epoch]['validation'],
        ))
        self.progress('selected', arm=ARM, epoch=best_epoch, trained_epochs=epoch, score=best_score)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('operation', choices=('cpu-check', 'prepare', 'train', 'resume', 'test'))
    p.add_argument('seed', type=int)
    p.add_argument('arm', nargs='*')
    args = p.parse_args()
    plan = json.loads((ROOT / 'plan.json').read_text())
    assert args.seed in plan['seeds']
    plan['seed'] = args.seed
    torch.set_num_threads(4)
    if args.operation == 'cpu-check':
        device = torch.device('cpu')
    else:
        assert os.environ['CUDA_VISIBLE_DEVICES'] == plan['physical_gpu_uuid']
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(plan['allocator_fraction'], device)
    trial = Trial(plan, device)
    if args.operation in ('cpu-check', 'prepare'):
        trial.verify()
    elif args.operation in ('train', 'resume'):
        trial.train_arm(resume=args.operation == 'resume')
    else:
        trial.final_test()


if __name__ == '__main__':
    main()
