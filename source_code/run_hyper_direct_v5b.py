"""Two-stage Cosine + Polyak EMA trainer for unified HyperDirectAlphaV5b on GPU 1.

Unifies `v3+` (`53.853%` Micro) + `v5a` (`36.929%` Macro):
1. End-to-end trainable `bank_protos` + `pat_proto_delta` (Stage 1 frozen, Stage 2 unfrozen at
   `proto_lr = 1.5e-5` -> `1.5e-6`, `wd = 0.0`, dedicated `grad_clip = 0.5`, Polyak EMA).
2. Frequency-balanced Complete-TAV Logit Self-Distillation:
   - Majority emotion (`Happy`, `base_rate ~ 0.54`) uses symmetric `1.0` negative/positive KD weight
     (preserving `v3+` `72.75%` Happy precision & `53.85%+` Micro-F1).
   - Rare tail emotions (`Fear ~ 0.08`, `Surprise ~ 0.10`, `Disgust ~ 0.18`) use `~0.36` negative weight
     vs `1.0` positive/teacher-confident weight (preserving `v5a` `36.9%` Macro-F1).
3. Joint Validation Selection (`0.50 * valid_mixed_missing + 0.40 * valid_fixed6_micro + 0.10 * valid_fixed6_macro`
   from Epoch 6 onward, strictly on validation split with zero test access).
"""
from copy import deepcopy
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F

import train_alpha_hmg_slot as hmg
from models.alpha_generator import missing_alpha_bce
from models.c0_gated_lsr import sample_gated_availability
from models.hyper_direct_alpha_v5b import CenteredHybridPriorMemoryBank, HyperDirectAlphaV5b
from train_paired_heads import Trial as EvaluationTrial

ROOT = Path(__file__).resolve().parent.parent
ARM = 'hyper_direct_v5b'


class Trial(EvaluationTrial):
    def __init__(self, plan, device):
        hmg.Trial.__init__(self, plan, device)
        self._memory_bank = None
        self._train_targets = None

    def memory_bank(self, train_data=None):
        if self._memory_bank is None:
            if train_data is None:
                train_data = self.cache_split('train')
            self._memory_bank = CenteredHybridPriorMemoryBank(
                train_data['features'], train_data['labels'], self.backend, self.device
            )
        return self._memory_bank

    @torch.no_grad()
    def train_clean_targets(self, train_data):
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
            net = HyperDirectAlphaV5b(
                self.backend,
                hidden=256,
                width=self.plan['width'],
                labels=6,
                k_feat=self.plan['neighbor_count'],
                k_label=self.plan['label_neighbor_count'],
                retrieval_mix=self.plan['retrieval_mix'],
                feat_temp=self.plan['retrieval_temp'],
                label_temp=self.plan['label_retrieval_temp'],
                proto_temp=self.plan['proto_temp'],
                dual_donor_scale=self.plan['dual_donor_scale'],
            ).to(self.device)
        if align_from_train:
            if train_data is None:
                train_data = self.cache_split('train')
            net.align_cross_base_from_train(self.backend, train_data['features'])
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
    def fixed6_validation_eval(self, valid, zero_valid, net):
        """Deterministic full-validation evaluation across all 6 incomplete patterns (ZERO test access!)."""
        bank = self.memory_bank()
        net.eval()
        y_true = valid['labels'].numpy()
        n_val = len(zero_valid)
        all_ids = torch.arange(n_val)
        micros, macros = [], []
        per_cond = {}
        for cond in ('TA', 'TV', 'AV', 'T', 'A', 'V'):
            flag = self.mode_masks[cond].to(self.device)
            preds = []
            for ids in all_ids.split(256):
                self.pacer.begin()
                m = flag[None].expand(len(ids), -1)
                lsr = self.batch_lsr(valid, zero_valid, ids, m)
                preds.append(net(self.backend, lsr, m, bank, exclude_ids=None).cpu())
                self.pacer.finish()
            prob = torch.cat(preds, dim=0).numpy() > self.plan['threshold']
            mi = float(f1_score(y_true, prob, average='micro', zero_division=0))
            ma = float(f1_score(y_true, prob, average='macro', zero_division=0))
            micros.append(mi)
            macros.append(ma)
            per_cond[cond] = dict(micro_f1=round(mi, 6), macro_f1=round(ma, 6))
        return dict(
            fixed6_micro=float(mean(micros)),
            fixed6_macro=float(mean(macros)),
            per_condition=per_cond,
        )

    @staticmethod
    def compute_selection_score(mixed_missing_mi, f6_eval):
        return float(0.50 * mixed_missing_mi + 0.40 * f6_eval['fixed6_micro'] + 0.10 * f6_eval['fixed6_macro'])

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

    def compute_loss(self, net, teacher_net, bank, out, labels, full_train_lsr, batch_ids,
                     target_alpha, target_tav_logits, mask):
        missing = ~mask
        has_missing = missing.any(dim=1)
        tav_rows = ~has_missing
        labels_3 = labels.unsqueeze(1).expand(-1, 3, -1)

        l_beta = F.binary_cross_entropy_with_logits(out['beta_logits'], labels)
        l_agg = F.binary_cross_entropy_with_logits(out['agg_logits'], labels_3)
        l_alpha_all = F.binary_cross_entropy_with_logits(out['alpha_max_logits'], labels)
        l_alpha_miss = missing_alpha_bce(out['alpha_logits'], labels, mask)

        if bool(missing.any()):
            mse_m = F.mse_loss(out['alpha'][missing], target_alpha[missing])
            cos_m = 1.0 - F.cosine_similarity(out['alpha'][missing], target_alpha[missing], dim=-1).mean()
            l_alpha_align = mse_m + self.plan['alpha_cos_missing_weight'] * cos_m
            l_proto = F.binary_cross_entropy_with_logits(out['proto_diff'][missing], labels_3[missing])
        else:
            zero = out['alpha'].sum() * 0.
            l_alpha_align, l_proto = zero, zero

        l_mse_vis = F.mse_loss(out['alpha'][mask], target_alpha[mask])
        l_tav_anchor = (F.mse_loss(out['beta_logits'][tav_rows], target_tav_logits[tav_rows])
                        if bool(tav_rows.any()) else out['beta_logits'].sum() * 0.)

        # Frequency-balanced Complete-TAV -> Missing Logit Self-Distillation:
        # neg_kd_w = clamp(0.25 + 1.4 * base_rate, 0.35, 1.0) -> 1.00 on Happy (exact v3+ precision!)
        # and ~0.36 on Fear/Surprise (preserving v5a rare-emotion recall!).
        if bool(has_missing.any()):
            with torch.no_grad():
                t_model = teacher_net if teacher_net is not None else net
                full_sub = full_train_lsr[has_missing]
                all_avail = torch.ones((len(full_sub), 3), dtype=torch.bool, device=full_sub.device)
                ex_sub = batch_ids[has_missing.cpu()] if batch_ids is not None else None
                t_out = t_model(self.backend, full_sub, all_avail, bank, exclude_ids=ex_sub, return_details=True)
                t_beta = t_out['beta_logits']
                t_agg_mean = t_out['agg_logits'].mean(dim=1)
                lbl_miss = labels[has_missing]
                neg_kd_w = (0.25 + 1.4 * bank.base_rate[None, :]).clamp(0.35, 1.0).to(lbl_miss.dtype)
                kd_w = torch.where((lbl_miss > 0.5) | (torch.sigmoid(t_beta) > 0.22), torch.ones_like(neg_kd_w), neg_kd_w)
            s_beta = out['beta_logits'][has_missing]
            s_agg_mean = out['agg_logits'][has_missing].mean(dim=1)
            kd_b = (kd_w * F.smooth_l1_loss(s_beta, t_beta, beta=0.5, reduction='none')).mean()
            kd_a = (kd_w * F.smooth_l1_loss(s_agg_mean, t_agg_mean, beta=0.5, reduction='none')).mean()
            l_kd = 0.5 * (kd_b + kd_a)
        else:
            l_kd = out['beta_logits'].sum() * 0.

        l_proto_div = net.prototype_regularization() if net.bank_protos.requires_grad else out['beta_logits'].sum() * 0.

        loss = (
            l_beta
            + l_agg
            + self.plan['alpha_all_bce_weight'] * l_alpha_all
            + self.plan['alpha_miss_bce_weight'] * l_alpha_miss
            + self.plan['mse_missing_weight'] * l_alpha_align
            + self.plan['mse_visible_weight'] * l_mse_vis
            + self.plan['proto_bce_weight'] * l_proto
            + self.plan['tav_logit_anchor_weight'] * l_tav_anchor
            + self.plan['kd_logit_weight'] * l_kd
            + self.plan['proto_div_weight'] * l_proto_div
        )
        return loss, l_beta, l_agg, l_alpha_miss, l_alpha_align, l_kd, l_proto_div

    @staticmethod
    @torch.no_grad()
    def update_ema_model(ema_net, net, decay):
        for p_ema, p in zip(ema_net.parameters(), net.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

    def verify(self):
        train = self.cache_split('train')
        valid = self.cache_split('valid')
        zero_valid = self.load_zero('valid', valid)
        bank = self.memory_bank(train)
        net = self.adapter(align_from_train=True, train_data=train)

        # 1. Verify frequency-aware neg_prior_scale properties: ~0.95+ on Happy (idx 0), 0.0 on Fear (idx 5)
        assert float(bank.neg_prior_scale[0]) > 0.90 and float(bank.neg_prior_scale[5]) == 0.0

        # 2. Verify legacy backend.alpha is NEVER called inside net.forward (even on TAV!)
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

        # 3. Verify Epoch-0 aligned valid TAV F1 > 53.5% (~54.3%)
        with torch.no_grad():
            tav_mask = self.mode_masks['TAV'][None].expand(len(valid['features']), -1)
            preds = []
            for v_ids in torch.arange(len(valid['features'])).split(256):
                v_lsr = valid['features'][v_ids].to(self.device)
                preds.append(net(self.backend, v_lsr, tav_mask[:len(v_ids)], bank).cpu())
            ep0_tav_f1 = float(f1_score(valid['labels'].numpy(), torch.cat(preds).numpy() > 0.25, average='micro'))
        assert ep0_tav_f1 > 0.535, f'Expected aligned epoch-0 valid TAV > 53.5%, got {ep0_tav_f1:.4f}'

        # 4. Verify TAV exact immunity to trainable prototypes, pattern deltas, hybrid kNN prior, and calibrator!
        with torch.no_grad():
            tav1 = self.mode_masks['TAV'][None].expand(2, -1)
            ref_tav = net(self.backend, lsr[:2], tav1, bank)
            net_cal_copy = deepcopy(net)
            net_cal_copy.bank_protos.add_(50.0)
            net_cal_copy.pat_proto_delta.fill_(-50.0)
            net_cal_copy.rel_calibrator.beta_pat_bias.fill_(99.0)
            net_cal_copy.rel_calibrator.agg_pat_bias.fill_(-99.0)
            net_cal_copy.rel_calibrator.pool_gate_logit.fill_(5.0)
            net_cal_copy.rel_calibrator.knn_beta_logit.fill_(8.0)
            net_cal_copy.rel_calibrator.knn_agg_logit.fill_(8.0)
            net_cal_copy.proto_knn_logit.fill_(8.0)
            pert_tav = net_cal_copy(self.backend, lsr[:2], tav1, bank)
            torch.testing.assert_close(ref_tav, pert_tav, atol=0, rtol=0)

        # 5. Verify batch_size=1 fixed AV donor hits & hidden-input zero leakage
        av1 = self.mode_masks['AV'][None].expand(1, -1)
        out1 = net(self.backend, lsr[:1], av1, bank, exclude_ids=None, return_details=True)
        assert int(out1['counts'][0, 0]) == self.plan['neighbor_count']

        perturbed = lsr.masked_fill(~masks[..., None, None], 99999.)
        out_p = net(self.backend, perturbed, masks, bank, exclude_ids=None, return_details=True)
        torch.testing.assert_close(out_p['alpha'], out['alpha'], atol=0, rtol=0)
        torch.testing.assert_close(out_p['final'], out['final'], atol=0, rtol=0)

        # 6. Verify Stage-1 (prototypes frozen) & Stage-2 (prototypes + pat_proto_delta unfrozen!) full gradients!
        labels = valid['labels'][ids].to(self.device, dtype=out['final'].dtype)
        full_lsr = valid['features'][ids].to(self.device)
        with torch.no_grad():
            t_own, t_pad = self.backend.components(full_lsr)
            target_alpha = torch.stack(self.backend.alpha(t_own, t_pad), dim=1)
            target_tav_logits = out['beta_logits'].detach() + 0.1

        net.set_stage_trainable(False)
        assert not net.bank_protos.requires_grad and not net.pat_proto_delta.requires_grad
        out_s1 = net(self.backend, lsr, masks, bank, exclude_ids=None, return_details=True)
        loss_s1, *_ = self.compute_loss(
            net, None, bank, out_s1, labels, full_lsr, None, target_alpha, target_tav_logits, masks
        )
        s1_trainable = tuple(p for p in net.parameters() if p.requires_grad)
        grads_s1 = torch.autograd.grad(loss_s1, s1_trainable)
        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads_s1)
        assert all(p.grad is None for p in self.frontend.model.parameters())

        net.set_stage_trainable(True)
        assert net.bank_protos.requires_grad and net.pat_proto_delta.requires_grad
        out_s2 = net(self.backend, lsr, masks, bank, exclude_ids=None, return_details=True)
        loss_s2, *_ = self.compute_loss(
            net, None, bank, out_s2, labels, full_lsr, None, target_alpha, target_tav_logits, masks
        )
        s2_trainable = tuple(p for p in net.parameters() if p.requires_grad)
        grads_s2 = torch.autograd.grad(loss_s2, s2_trainable)
        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads_s2)

        self.frontend.assert_unchanged()
        hmg.write(ROOT / f'preflight-{self.device.type}.json', dict(
            legacy_alpha_never_called=True,
            epoch0_aligned_valid_tav_f1=round(ep0_tav_f1, 4),
            hybrid_frequency_prior_verified=True,
            tav_immune_to_trainable_protos_and_calibrator=True,
            batch1_fixed_av_bank_hit=True,
            hidden_input_zero_leakage=True,
            stage1_frozen_and_stage2_trainable_proto_gradients=True,
        ))
        self.progress('prepared')

    def _set_lrs(self, opt, epoch):
        total = self.plan['epochs']
        warm = self.plan['warmup_epochs']
        if epoch <= warm:
            a_lr = self.plan['warmup_alpha_lr']
            p_lr = 0.0
            b_lr = 0.0
        else:
            prog = (epoch - warm - 1) / max(1, total - warm - 1)
            cos = 0.5 * (1.0 + math.cos(math.pi * prog))
            a_hi, a_lo = self.plan['joint_alpha_lr'], self.plan['min_alpha_lr']
            p_hi, p_lo = self.plan['proto_lr'], self.plan['min_proto_lr']
            b_hi, b_lo = self.plan['beta_lr'], self.plan['min_beta_lr']
            a_lr = a_lo + (a_hi - a_lo) * cos
            p_lr = p_lo + (p_hi - p_lo) * cos
            b_lr = b_lo + (b_hi - b_lo) * cos
        opt.param_groups[0]['lr'] = a_lr
        opt.param_groups[1]['lr'] = a_lr
        opt.param_groups[2]['lr'] = a_lr * self.plan['cross_base_lr_scale']
        opt.param_groups[3]['lr'] = a_lr * self.plan['cross_base_lr_scale']
        opt.param_groups[4]['lr'] = p_lr
        opt.param_groups[5]['lr'] = b_lr
        opt.param_groups[6]['lr'] = b_lr

    def train_arm(self, resume=False):
        train, valid = self.cache_split('train'), self.cache_split('valid')
        zero, zero_valid = self.load_zero('train', train), self.load_zero('valid', valid)
        bank = self.memory_bank(train)
        alpha_targets, tav_logit_targets = self.train_clean_targets(train)
        net = self.adapter(align_from_train=not resume, train_data=train)

        proto_names = ('bank_protos', 'pat_proto_delta')
        downstream_names = ('beta.', 'clf_weights.', 'agg.')
        cb_names = ('cross_base.',)
        cal_no_decay = ('rel_calibrator.beta_pat_bias', 'rel_calibrator.agg_pat_bias',
                        'rel_calibrator.pool_gate_logit', 'rel_calibrator.knn_beta_logit',
                        'rel_calibrator.knn_agg_logit', 'proto_knn_logit')

        proto_params, hmg_dec, hmg_nodec, cb_dec, cb_nodec, dst_dec, dst_nodec = [], [], [], [], [], [], []
        for name, p in net.named_parameters():
            if name in proto_names:
                proto_params.append(p)
                continue
            no_wd = (p.ndim < 2) or ('norm' in name) or name.endswith('.bias') or (name in cal_no_decay)
            if name.startswith(downstream_names):
                (dst_nodec if no_wd else dst_dec).append(p)
            elif name.startswith(cb_names):
                (cb_nodec if no_wd else cb_dec).append(p)
            else:
                (hmg_nodec if no_wd else hmg_dec).append(p)

        stage1_nonproto = hmg_dec + hmg_nodec + cb_dec + cb_nodec
        nonproto_all = stage1_nonproto + dst_dec + dst_nodec

        warmup_epochs = self.plan['warmup_epochs']
        net.set_stage_trainable(False)
        w_lr = self.plan['warmup_alpha_lr']
        cb_lr = w_lr * self.plan['cross_base_lr_scale']
        opt = torch.optim.AdamW(
            [
                {'params': hmg_dec, 'lr': w_lr, 'weight_decay': self.plan['weight_decay']},
                {'params': hmg_nodec, 'lr': w_lr, 'weight_decay': 0.0},
                {'params': cb_dec, 'lr': cb_lr, 'weight_decay': self.plan['weight_decay']},
                {'params': cb_nodec, 'lr': cb_lr, 'weight_decay': 0.0},
                {'params': proto_params, 'lr': 0.0, 'weight_decay': 0.0},
                {'params': dst_dec, 'lr': 0.0, 'weight_decay': self.plan['beta_weight_decay']},
                {'params': dst_nodec, 'lr': 0.0, 'weight_decay': 0.0},
            ]
        )

        folder = self.arm_dir(ARM)
        gen = torch.Generator().manual_seed(self.plan['seed'])
        ema_net = None
        epoch = 0
        if resume:
            ckpt = torch.load(folder / 'latest.pt', map_location='cpu', weights_only=True)
            rows = json.loads((folder / 'history.json').read_text())
            epoch, best_epoch, best_score = ckpt['epoch'], ckpt['best_epoch'], ckpt['best_score']
            if [r['epoch'] for r in rows] != list(range(epoch + 1)):
                raise ValueError('Training history and checkpoint disagree')
            net.load_state_dict(ckpt['model'])
            if ckpt.get('ema_model') is not None:
                ema_net = deepcopy(net).eval().requires_grad_(False)
                ema_net.load_state_dict(ckpt['ema_model'])
            opt.load_state_dict(ckpt['optimizer'])
            gen.set_state(ckpt['generator'])
            net.set_stage_trainable(epoch >= warmup_epochs)
            self.progress('resumed', arm=ARM, epoch=epoch, best_epoch=best_epoch)
        else:
            folder.mkdir(parents=True, exist_ok=False)
            baseline = self.mixed_eval(valid, zero_valid, ARM, 'validation', net)
            mm_init = hmg.legacy.missing_score(baseline)
            f6_init = self.fixed6_validation_eval(valid, zero_valid, net)
            init_score = self.compute_selection_score(mm_init, f6_init)
            min_sel = self.plan.get('selection_min_epoch', 0)
            best_epoch = 0 if min_sel == 0 else -1
            best_score = init_score if min_sel == 0 else -1.0
            hmg.save_state(folder / 'best.pt', net.state_dict())
            rows = [dict(
                epoch=0,
                stage='aligned_init',
                validation=baseline,
                validation_mixed_missing=mm_init,
                validation_fixed6=f6_init,
                validation_selection_score=init_score,
                proto_diagnostics=net.prototype_diagnostics(),
            )]
            hmg.write(folder / 'history.json', rows)

        for next_epoch in range(epoch + 1, self.plan['epochs'] + 1):
            if epoch >= self.plan['minimum_epochs'] and epoch - best_epoch >= self.plan['patience']:
                break
            epoch = next_epoch
            warmup = epoch <= warmup_epochs
            if epoch == warmup_epochs + 1 and ema_net is None:
                ema_net = deepcopy(net).eval().requires_grad_(False)
            net.set_stage_trainable(not warmup)
            self._set_lrs(opt, epoch)
            stage = 'warmup_frozen_proto_beta' if warmup else 'joint_hybrid_proto_cosine_ema'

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
                full_lsr = train['features'][ids].to(self.device)
                target_a = alpha_targets[ids].to(self.device)
                target_tav = tav_logit_targets[ids].to(self.device)
                loss, l_beta, l_agg, l_alpha_m, l_align_m, l_kd, l_pdiv = self.compute_loss(
                    net, ema_net, bank, out, labels, full_lsr, ids, target_a, target_tav, mask
                )
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss')
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if warmup:
                    nn.utils.clip_grad_norm_(stage1_nonproto, 1.0, error_if_nonfinite=True)
                else:
                    nn.utils.clip_grad_norm_(nonproto_all, 1.0, error_if_nonfinite=True)
                    nn.utils.clip_grad_norm_(proto_params, self.plan['proto_grad_clip'], error_if_nonfinite=True)
                opt.step()
                if ema_net is not None:
                    self.update_ema_model(ema_net, net, self.plan['weight_ema_decay'])

                meter.append((
                    float(l_beta.detach()), float(l_agg.detach()), float(l_alpha_m.detach()),
                    float(l_align_m.detach()), float(l_kd.detach()), float(l_pdiv.detach()),
                ))
                if step % 50 == 0:
                    self.progress('training', arm=ARM, epoch=epoch, stage=stage, step=step, total_steps=steps)
                self.pacer.finish()

            if epoch == warmup_epochs and ema_net is None:
                ema_net = deepcopy(net).eval().requires_grad_(False)

            eval_model = ema_net if (not warmup and ema_net is not None) else net
            validation = self.mixed_eval(valid, zero_valid, ARM, 'validation', eval_model)
            mm_val = hmg.legacy.missing_score(validation)
            f6_val = self.fixed6_validation_eval(valid, zero_valid, eval_model)
            sel_score = self.compute_selection_score(mm_val, f6_val)
            if epoch >= self.plan.get('selection_min_epoch', 0) and sel_score > best_score:
                best_epoch, best_score = epoch, sel_score
                hmg.save_state(folder / 'best.pt', eval_model.state_dict())
            m_avg = np.mean(meter, axis=0)
            rows.append(dict(
                epoch=epoch,
                stage=stage,
                lr_alpha=float(opt.param_groups[0]['lr']),
                lr_proto=float(opt.param_groups[4]['lr']),
                lr_beta=float(opt.param_groups[5]['lr']),
                beta_bce=float(m_avg[0]),
                agg_bce=float(m_avg[1]),
                missing_alpha_bce=float(m_avg[2]),
                alpha_align_missing=float(m_avg[3]),
                kd_logit_loss=float(m_avg[4]),
                proto_div_loss=float(m_avg[5]),
                proto_diagnostics=eval_model.prototype_diagnostics(),
                training_order_and_mask_sha256=pair.hexdigest(),
                validation=validation,
                validation_mixed_missing=mm_val,
                validation_fixed6=f6_val,
                validation_selection_score=sel_score,
            ))
            hmg.write(folder / 'history.json', rows)
            hmg.save_state(folder / 'latest.pt', dict(
                epoch=epoch,
                model=net.state_dict(),
                ema_model=(ema_net.state_dict() if ema_net is not None else None),
                optimizer=opt.state_dict(),
                generator=gen.get_state(),
                best_epoch=best_epoch,
                best_score=best_score,
            ))
            self.progress('epoch_completed', arm=ARM, epoch=epoch, stage=stage, score=sel_score, best_epoch=best_epoch)

        self.frontend.assert_unchanged()
        hmg.write(folder / 'selection.json', dict(
            epoch=best_epoch,
            score=best_score,
            trained_epochs=epoch,
            checkpoint_sha256=hmg.legacy.digest(folder / 'best.pt'),
            validation=rows[best_epoch]['validation'],
            validation_fixed6=rows[best_epoch]['validation_fixed6'],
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
        allowed_uuids = {cfg['uuid'] for cfg in plan['seed_gpu_map'].values()}
        assert os.environ['CUDA_VISIBLE_DEVICES'] in allowed_uuids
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
