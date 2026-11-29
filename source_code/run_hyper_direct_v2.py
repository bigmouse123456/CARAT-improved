"""Two-stage Cosine training & paired evaluation for Pure HyperDirectAlphaV2 on GPU 1."""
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
from models.es_proto_bank_alpha import TrainingMemoryBank
from models.hyper_direct_alpha_v2 import HyperDirectAlphaV2
from train_paired_heads import Trial as EvaluationTrial

ROOT = Path(__file__).resolve().parent.parent
ARM = 'hyper_direct_v2'


class Trial(EvaluationTrial):
    def __init__(self, plan, device):
        hmg.Trial.__init__(self, plan, device)
        self._memory_bank = None
        self._train_targets = None

    def memory_bank(self, train_data=None):
        if self._memory_bank is None:
            if train_data is None:
                train_data = self.cache_split('train')
            self._memory_bank = TrainingMemoryBank(train_data['features'], self.backend, self.device)
        return self._memory_bank

    @torch.no_grad()
    def train_clean_targets(self, train_data):
        """Precompute detached clean C0 alpha & TAV beta/agg logits on TRAINING split ONLY."""
        if self._train_targets is None:
            alpha_chunks, beta_logit_chunks = [], []
            model = self.backend.model
            for chunk in train_data['features'].split(512):
                chunk = chunk.to(self.device)
                own_c, pad_c = self.backend.components(chunk)
                a_tuple = self.backend.alpha(own_c, pad_c)
                alpha_chunks.append(torch.stack(a_tuple, dim=1).cpu())
                t_a, a_a, v_a = a_tuple
                merged = torch.cat((t_a, v_a, a_a), dim=-1)
                bt, bv, ba = model.va2t(merged), model.ta2v(merged), model.tv2a(merged)
                b_logits = torch.stack([
                    torch.einsum('bld,ld->bl', bt, model.text_clf_weight),
                    torch.einsum('bld,ld->bl', bv, model.visual_clf_weight),
                    torch.einsum('bld,ld->bl', ba, model.audio_clf_weight),
                ], dim=-1).amax(dim=-1)
                beta_logit_chunks.append(b_logits.cpu())
            self._train_targets = (
                torch.cat(alpha_chunks, dim=0),
                torch.cat(beta_logit_chunks, dim=0),
            )
        return self._train_targets

    def adapter(self, variant=ARM, align_from_train=False, train_data=None):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.plan['seed'])
            net = HyperDirectAlphaV2(
                self.backend,
                hidden=256,
                width=self.plan['width'],
                labels=6,
                k=self.plan['neighbor_count'],
                retrieval_mix=self.plan['retrieval_mix'],
                retrieval_temp=self.plan['retrieval_temp'],
                proto_temp=self.plan['proto_temp'],
                dual_donor_scale=self.plan['dual_donor_scale'],
            ).to(self.device)
        if align_from_train:
            if train_data is None:
                train_data = self.cache_split('train')
            net.align_self_skip_from_train(self.backend, train_data['features'])
        return net

    def batch_lsr(self, data, zero, ids, mask):
        return torch.where(mask[..., None, None], data['features'][ids].to(self.device), zero[ids].to(self.device))

    def load_selected(self, variant=ARM, net=None):
        folder = self.arm_dir(variant)
        pick = json.loads((folder / 'selection.json').read_text())
        if hmg.legacy.digest(folder / 'best.pt') != pick['checkpoint_sha256']:
            raise ValueError(f'Invalid checkpoint for {variant}')
        if net is None:
            net = self.adapter(variant)
        net.load_state_dict(torch.load(folder / 'best.pt', map_location='cpu', weights_only=True))
        return net, pick

    @torch.no_grad()
    def mixed_eval(self, data, zero, variant, split, net):
        seed = self.plan['mixed_' + split + '_seed']
        order = torch.randperm(len(zero), generator=torch.Generator().manual_seed(seed))
        masks = sample_gated_availability(len(zero), self.plan, np.random.default_rng(seed), 'cpu')
        bank = self.memory_bank()
        net.eval()
        predictions, counts = [], []
        for ids in order.split(self.width):
            self.pacer.begin()
            mask = masks[ids].to(self.device)
            lsr = self.batch_lsr(data, zero, ids, mask)
            out = net(self.backend, lsr, mask, bank, exclude_ids=None, return_details=True)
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
                lsr = self.batch_lsr(data, zero, ids, m)
                probabilities.append(net(self.backend, lsr, m, bank, exclude_ids=None).cpu())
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

    def compute_loss(self, out, labels, target_alpha, target_tav_logits, mask):
        missing = ~mask
        tav_rows = mask.all(dim=1)
        labels_3 = labels.unsqueeze(1).expand(-1, 3, -1)

        l_beta = F.binary_cross_entropy_with_logits(out['beta_logits'], labels)
        l_agg = F.binary_cross_entropy_with_logits(out['agg_logits'], labels_3)
        l_alpha_all = F.binary_cross_entropy_with_logits(out['alpha_max_logits'], labels)
        l_alpha_miss = missing_alpha_bce(out['alpha_logits'], labels, mask)

        if bool(missing.any()):
            l_mse_miss = F.mse_loss(out['alpha'][missing], target_alpha[missing])
            l_proto = F.binary_cross_entropy_with_logits(out['proto_diff'][missing], labels_3[missing])
        else:
            zero = out['alpha'].sum() * 0.
            l_mse_miss, l_proto = zero, zero

        l_mse_vis = F.mse_loss(out['alpha'][mask], target_alpha[mask])
        l_tav_anchor = (F.mse_loss(out['beta_logits'][tav_rows], target_tav_logits[tav_rows])
                        if bool(tav_rows.any()) else out['beta_logits'].sum() * 0.)

        loss = (
            l_beta
            + l_agg
            + self.plan['alpha_all_bce_weight'] * l_alpha_all
            + self.plan['alpha_miss_bce_weight'] * l_alpha_miss
            + self.plan['mse_missing_weight'] * l_mse_miss
            + self.plan['mse_visible_weight'] * l_mse_vis
            + self.plan['proto_bce_weight'] * l_proto
            + self.plan['tav_logit_anchor_weight'] * l_tav_anchor
        )
        return loss, l_beta, l_agg, l_alpha_miss, l_mse_miss, l_mse_vis, l_proto

    def verify(self):
        train = self.cache_split('train')
        valid = self.cache_split('valid')
        zero_valid = self.load_zero('valid', valid)
        bank = self.memory_bank(train)
        net = self.adapter(align_from_train=True, train_data=train)

        # 1. Verify legacy backend.alpha is NEVER called inside net.forward (even on TAV!)
        ids = torch.arange(7)
        masks = torch.stack([self.mode_masks[m] for m in ('TAV', 'TA', 'TV', 'AV', 'T', 'A', 'V')])
        lsr = self.batch_lsr(valid, zero_valid, ids, masks)
        orig_alpha_fn = self.backend.alpha
        try:
            self.backend.alpha = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('Legacy alpha must not be called!'))
            out = net(self.backend, lsr, masks, bank, exclude_ids=None, return_details=True)
        finally:
            self.backend.alpha = orig_alpha_fn
        assert out['final'].shape == (7, 6) and out['alpha'].shape == (7, 3, 6, 256)
        assert torch.isfinite(out['final']).all() and torch.isfinite(out['alpha']).all()

        # 2. Verify batch_size=1 fixed AV gets full K training-bank donor hits
        av1 = self.mode_masks['AV'][None].expand(1, -1)
        out1 = net(self.backend, lsr[:1], av1, bank, exclude_ids=None, return_details=True)
        assert int(out1['counts'][0, 0]) == self.plan['neighbor_count']

        # 3. Verify hidden-input zero leakage (perturbing masked modalities to 99999 changes NOTHING!)
        perturbed = lsr.masked_fill(~masks[..., None, None], 99999.)
        out_p = net(self.backend, perturbed, masks, bank, exclude_ids=None, return_details=True)
        torch.testing.assert_close(out_p['alpha'], out['alpha'], atol=0, rtol=0)
        torch.testing.assert_close(out_p['final'], out['final'], atol=0, rtol=0)
        torch.testing.assert_close(out_p['proto_diff'], out['proto_diff'], atol=0, rtol=0)

        # 4. Verify observed-only prototype EMA matches literal reference & ignores hidden slots
        ref_protos = net.bank_protos.clone()
        labels = valid['labels'][ids].to(self.device, dtype=out['final'].dtype)
        mom = self.plan['ema_rate']
        obs_lsr = lsr.masked_fill(~masks[..., None, None], 0.)
        vecs = F.normalize(self.backend.project(obs_lsr), dim=-1)
        for i in range(len(lsr)):
            used = masks[i, :, None, None] & torch.stack((labels[i] > 0, labels[i] == 0), -1)[None]
            ref_protos = torch.where(used[..., None], ref_protos * mom + vecs[i, :, :, None] * (1. - mom), ref_protos)
        net_p1 = self.adapter(align_from_train=False)
        net_p2 = self.adapter(align_from_train=False)
        net_p1.ema_update_prototypes(self.backend, lsr, masks, labels, mom)
        net_p2.ema_update_prototypes(self.backend, perturbed, masks, labels, mom)
        torch.testing.assert_close(net_p1.bank_protos, ref_protos, rtol=0, atol=3e-6)
        torch.testing.assert_close(net_p1.bank_protos, net_p2.bank_protos, rtol=0, atol=0)

        # 5. Verify Stage-1 (frozen beta) & Stage-2 (unfrozen beta) nonzero gradients on all modules
        with torch.no_grad():
            t_own, t_pad = self.backend.components(valid['features'][ids].to(self.device))
            target_alpha = torch.stack(self.backend.alpha(t_own, t_pad), dim=1)
            target_tav_logits = out['beta_logits'].detach() + 0.1
        net.set_downstream_trainable(False)
        out_s1 = net(self.backend, lsr, masks, bank, exclude_ids=None, return_details=True)
        loss_s1, *_ = self.compute_loss(out_s1, labels, target_alpha, target_tav_logits, masks)
        grads_s1 = torch.autograd.grad(
            loss_s1,
            (
                net.self_skip[0].weight,
                net.semantic.prompts,
                net.proto_queries[0].weight,
                net.donor_gate[0][0].weight,
                net.donor_gate[0][-1].weight,
                net.first_attn.in_proj_weight,
                net.second_attn.in_proj_weight,
                net.hmg_outputs[0].weight,
            ),
        )
        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads_s1)
        assert not any(p.requires_grad for p in net.beta.parameters())
        assert all(p.grad is None for p in self.frontend.model.parameters())

        net.set_downstream_trainable(True)
        out_s2 = net(self.backend, lsr, masks, bank, exclude_ids=None, return_details=True)
        loss_s2, *_ = self.compute_loss(out_s2, labels, target_alpha, target_tav_logits, masks)
        g_beta, g_agg, g_clf = torch.autograd.grad(
            loss_s2, (next(net.beta[0].parameters()), next(net.agg.parameters()), net.clf_weights[0])
        )
        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in (g_beta, g_agg, g_clf))

        # 6. Verify Training Memory Bank self-exclusion
        t_ids = torch.arange(4)
        t_mask = self.mode_masks['AV'][None].expand(4, -1)
        _, stats_excl, _ = bank.retrieve(train['features'][t_ids].to(self.device), t_mask, self.backend,
                                         k=self.plan['neighbor_count'], mix=self.plan['retrieval_mix'],
                                         temp=self.plan['retrieval_temp'], exclude_ids=t_ids)
        assert bool((stats_excl[..., 0] < 0.99999).any())

        self.frontend.assert_unchanged()
        hmg.write(ROOT / f'preflight-{self.device.type}.json', dict(
            legacy_alpha_never_called=True,
            batch1_fixed_av_bank_hit=True,
            hidden_input_zero_leakage=True,
            observed_only_ema_verified=True,
            stage1_and_stage2_all_gradients=True,
            train_self_exclusion=True,
        ))
        self.progress('prepared')

    def _set_lrs(self, opt, epoch):
        total = self.plan['epochs']
        warm = self.plan['warmup_epochs']
        if epoch <= warm:
            opt.param_groups[0]['lr'] = self.plan['warmup_alpha_lr']
            opt.param_groups[1]['lr'] = 0.0
        else:
            prog = (epoch - warm - 1) / max(1, total - warm - 1)
            cos = 0.5 * (1.0 + math.cos(math.pi * prog))
            a_hi, a_lo = self.plan['joint_alpha_lr'], self.plan['min_alpha_lr']
            b_hi, b_lo = self.plan['beta_lr'], self.plan['min_beta_lr']
            opt.param_groups[0]['lr'] = a_lo + (a_hi - a_lo) * cos
            opt.param_groups[1]['lr'] = b_lo + (b_hi - b_lo) * cos

    def train_arm(self, resume=False):
        train, valid = self.cache_split('train'), self.cache_split('valid')
        zero, zero_valid = self.load_zero('train', train), self.load_zero('valid', valid)
        bank = self.memory_bank(train)
        alpha_targets, tav_logit_targets = self.train_clean_targets(train)
        net = self.adapter(align_from_train=not resume, train_data=train)

        downstream = list(net.beta.parameters()) + list(net.clf_weights) + list(net.agg.parameters())
        dst_ids = {id(p) for p in downstream}
        alpha_params = [p for p in net.parameters() if id(p) not in dst_ids]
        all_params = alpha_params + downstream

        warmup_epochs = self.plan['warmup_epochs']
        net.set_downstream_trainable(False)
        opt = torch.optim.AdamW(
            [
                {'params': alpha_params, 'lr': self.plan['warmup_alpha_lr'], 'weight_decay': self.plan['weight_decay']},
                {'params': downstream, 'lr': 0.0, 'weight_decay': self.plan['beta_weight_decay']},
            ]
        )

        folder = self.arm_dir(ARM)
        gen = torch.Generator().manual_seed(self.plan['seed'])
        epoch = 0
        if resume:
            ckpt = torch.load(folder / 'latest.pt', map_location='cpu', weights_only=True)
            rows = json.loads((folder / 'history.json').read_text())
            epoch, best_epoch, best_score = ckpt['epoch'], ckpt['best_epoch'], ckpt['best_score']
            if [r['epoch'] for r in rows] != list(range(epoch + 1)):
                raise ValueError('Training history and checkpoint disagree')
            net.load_state_dict(ckpt['model'])
            opt.load_state_dict(ckpt['optimizer'])
            gen.set_state(ckpt['generator'])
            net.set_downstream_trainable(epoch >= warmup_epochs)
            self.progress('resumed', arm=ARM, epoch=epoch, best_epoch=best_epoch)
        else:
            folder.mkdir(parents=True, exist_ok=False)
            baseline = self.mixed_eval(valid, zero_valid, ARM, 'validation', net)
            best_epoch, best_score = 0, hmg.legacy.missing_score(baseline)
            hmg.save_state(folder / 'best.pt', net.state_dict())
            rows = [dict(epoch=0, stage='aligned_init', validation=baseline, validation_mixed_missing=best_score)]
            hmg.write(folder / 'history.json', rows)

        for next_epoch in range(epoch + 1, self.plan['epochs'] + 1):
            if epoch >= self.plan['minimum_epochs'] and epoch - best_epoch >= self.plan['patience']:
                break
            epoch = next_epoch
            warmup = epoch <= warmup_epochs
            net.set_downstream_trainable(not warmup)
            self._set_lrs(opt, epoch)
            stage = 'warmup_frozen_beta' if warmup else 'joint_cosine_finetune'

            net.train()
            rng = np.random.default_rng(np.random.SeedSequence([1000000 + self.plan['seed'], epoch - 1]))
            pair = hashlib.sha256()
            meter = []
            steps = len(zero) // self.width
            self.progress('training', arm=ARM, epoch=epoch, stage=stage, step=0, total_steps=steps)
            for step, ids in enumerate(torch.randperm(len(zero), generator=gen).split(self.width), 1):
                if len(ids) != self.width:
                    break
                self.pacer.begin()
                mask = sample_gated_availability(len(ids), self.plan, rng, self.device)
                pair.update(ids.numpy().tobytes())
                pair.update(mask.cpu().numpy().tobytes())
                lsr = self.batch_lsr(train, zero, ids, mask)
                out = net(self.backend, lsr, mask, bank, exclude_ids=ids, return_details=True)

                labels = train['labels'][ids].to(self.device, dtype=out['final'].dtype)
                target_a = alpha_targets[ids].to(self.device)
                target_tav = tav_logit_targets[ids].to(self.device)
                loss, l_beta, l_agg, l_alpha_m, l_mse_m, l_mse_v, l_proto = self.compute_loss(
                    out, labels, target_a, target_tav, mask
                )
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss')
                opt.zero_grad(set_to_none=True)
                loss.backward()
                active_params = alpha_params if warmup else all_params
                nn.utils.clip_grad_norm_(active_params, 1., error_if_nonfinite=True)
                opt.step()
                net.ema_update_prototypes(self.backend, lsr, mask, labels, self.plan['ema_rate'])

                meter.append((
                    float(l_beta.detach()), float(l_agg.detach()), float(l_alpha_m.detach()),
                    float(l_mse_m.detach()), float(l_mse_v.detach()), float(l_proto.detach()),
                ))
                if step % 50 == 0:
                    self.progress('training', arm=ARM, epoch=epoch, stage=stage, step=step, total_steps=steps)
                self.pacer.finish()

            validation = self.mixed_eval(valid, zero_valid, ARM, 'validation', net)
            score = hmg.legacy.missing_score(validation)
            if score > best_score:
                best_epoch, best_score = epoch, score
                hmg.save_state(folder / 'best.pt', net.state_dict())
            m_avg = np.mean(meter, axis=0)
            rows.append(dict(
                epoch=epoch,
                stage=stage,
                lr_alpha=float(opt.param_groups[0]['lr']),
                lr_beta=float(opt.param_groups[1]['lr']),
                beta_bce=float(m_avg[0]),
                agg_bce=float(m_avg[1]),
                missing_alpha_bce=float(m_avg[2]),
                mse_missing=float(m_avg[3]),
                mse_visible=float(m_avg[4]),
                proto_bce=float(m_avg[5]),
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
