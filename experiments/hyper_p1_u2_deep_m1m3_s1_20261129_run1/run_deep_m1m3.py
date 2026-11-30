"""Seed-1 Runner for Deepened M1 (Learnable Retrieval + Top-K Token Attn) & M3 (KD + Stage-2 Proj-Head MI-CL)."""
from copy import deepcopy
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / 'plan.json').read_text())
REF_ROOT = ROOT.parent / PLAN['reference_run']
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REF_ROOT / 'source_code'))

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F

import train_alpha_hmg_slot as hmg
from models.alpha_generator import missing_alpha_bce
from models.c0_gated_lsr import sample_gated_availability
from model_deep_m1m3 import CandidateMemoryBank, HyperDirectDeepM1M3
from train_alpha_residual import log, write
from train_paired_heads import Trial as EvaluationTrial

ARMS = ('M3_KD_ProjMICL', 'M1_LearnRet_TopKAttn', 'M1M3_Deep')


class NoopPacer:
    def begin(self):
        pass

    def finish(self):
        pass


class Trial(EvaluationTrial):
    def __init__(self, plan, device, arm):
        hmg.ROOT = ROOT
        hmg.Trial.__init__(self, plan, device)
        self.arm = arm
        self.pacer = NoopPacer()
        self._memory_bank = None
        self._train_targets = None

    def arm_dir(self, variant=None):
        return ROOT / f"seed{self.plan['seed']}" / (variant or self.arm)

    def memory_bank(self, train_data=None):
        if self._memory_bank is None:
            if train_data is None:
                train_data = self.cache_split('train')
            self._memory_bank = CandidateMemoryBank(
                train_data['features'], train_data['labels'], self.backend, self.device,
                beta_prior_weight=self.plan['beta_prior_weight'],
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

    def adapter(self, align_from_train=False, train_data=None):
        use_deep_m1 = self.arm in ('M1_LearnRet_TopKAttn', 'M1M3_Deep')
        use_proj_micl = self.arm in ('M3_KD_ProjMICL', 'M1M3_Deep')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.plan['seed'])
            net = HyperDirectDeepM1M3(
                self.backend,
                use_deep_m1=use_deep_m1,
                use_proj_micl=use_proj_micl,
                cand_k=self.plan['candidate_count'],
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
            net.align_cross_base_from_train(self.backend, train_data['features'])
        return net

    def batch_lsr(self, data, zero, ids, mask):
        return torch.where(mask[..., None, None], data['features'][ids].to(self.device), zero[ids].to(self.device))

    @torch.no_grad()
    def fixed6_validation_eval(self, valid, zero_valid, net):
        bank = self.memory_bank()
        net.eval()
        y_true = valid['labels'].numpy()
        all_ids = torch.arange(len(zero_valid))
        micros, macros, per_cond = [], [], {}
        for cond in ('TA', 'TV', 'AV', 'T', 'A', 'V'):
            flag = self.mode_masks[cond].to(self.device)
            preds = []
            for ids in all_ids.split(256):
                m = flag[None].expand(len(ids), -1)
                lsr = self.batch_lsr(valid, zero_valid, ids, m)
                preds.append(net(self.backend, lsr, m, bank, exclude_ids=None).cpu())
            prob = torch.cat(preds, dim=0).numpy() > self.plan['threshold']
            mi = float(f1_score(y_true, prob, average='micro', zero_division=0))
            ma = float(f1_score(y_true, prob, average='macro', zero_division=0))
            micros.append(mi)
            macros.append(ma)
            per_cond[cond] = dict(micro_f1=round(mi, 6), macro_f1=round(ma, 6))
        return dict(fixed6_micro=float(mean(micros)), fixed6_macro=float(mean(macros)), per_condition=per_cond)

    @staticmethod
    def compute_selection_score(mixed_missing_mi, f6_eval):
        return float(0.50 * mixed_missing_mi + 0.40 * f6_eval['fixed6_micro'] + 0.10 * f6_eval['fixed6_macro'])

    @torch.no_grad()
    def mixed_eval(self, data, zero, split, net):
        seed = self.plan['mixed_' + split + '_seed']
        order = torch.randperm(len(zero), generator=torch.Generator().manual_seed(seed))
        masks = sample_gated_availability(len(zero), self.plan, np.random.default_rng(seed), 'cpu')
        bank = self.memory_bank()
        net.eval()
        predictions, counts = [], []
        for ids in order.split(self.width):
            mask = masks[ids].to(self.device)
            lsr = self.batch_lsr(data, zero, ids, mask)
            out = net(self.backend, lsr, mask, bank, exclude_ids=None, return_details=True)
            predictions.append(out['final'].cpu())
            counts.append(out['counts'].cpu())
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
    def test_rows(self, data, zero, net):
        net.eval()
        bank = self.memory_bank()
        length = len(zero)
        order = torch.arange(length)
        rows = []

        def predict(indices, mask):
            probabilities = []
            for ids, m in zip(indices.split(self.width), mask.split(self.width)):
                m = m.to(self.device)
                lsr = self.batch_lsr(data, zero, ids, m)
                probabilities.append(net(self.backend, lsr, m, bank, exclude_ids=None).cpu())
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
            'mixed_single_missing': (~mask).sum(1) == 1,
            'mixed_double_missing': (~mask).sum(1) == 2,
            'mixed_missing_text': ~mask[:, 0],
            'mixed_AV_only': ~mask[:, 0] & mask[:, 1:].all(1),
            'mixed_A_only': mask[:, 1] & ~mask[:, 0] & ~mask[:, 2],
        }
        for name, take in groups.items():
            if int(take.sum()) > 0:
                rows.append(self.row(name, labels[take.numpy()], result[take.numpy()]))
        return rows

    def compute_loss(self, net, teacher_net, bank, out, labels, full_train_lsr, batch_ids,
                     target_alpha, target_tav_logits, mask, warmup=False):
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

        n_miss = int(has_missing.sum())
        l_kd = out['beta_logits'].sum() * 0.
        l_micl = out['beta_logits'].sum() * 0.

        if n_miss > 0:
            with torch.no_grad():
                t_model = teacher_net if teacher_net is not None else net
                full_sub = full_train_lsr[has_missing]
                all_avail = torch.ones((n_miss, 3), dtype=torch.bool, device=full_sub.device)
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

            # Projection-Head MI-CL active in Stage 2 (when EMA teacher is live)
            if net.use_proj_micl and (not warmup) and n_miss >= 2:
                s_z = F.normalize(out['micl_z'][has_missing], dim=-1).transpose(0, 1)    # [6, M, 128]
                t_z = F.normalize(t_out['micl_z'], dim=-1).transpose(0, 1)               # [6, M, 128]
                sim = torch.bmm(s_z, t_z.transpose(1, 2)) / self.plan['micl_temp']       # [6, M, M]
                targets = torch.arange(n_miss, device=sim.device).unsqueeze(0).expand(6, -1).reshape(-1)
                l_m2f = F.cross_entropy(sim.reshape(6 * n_miss, n_miss), targets)
                l_f2m = F.cross_entropy(sim.transpose(1, 2).reshape(6 * n_miss, n_miss), targets)
                l_micl = 0.5 * (l_m2f + l_f2m)

        l_proto_div = net.prototype_regularization()
        loss = (
            l_beta + l_agg
            + self.plan['alpha_all_bce_weight'] * l_alpha_all
            + self.plan['alpha_miss_bce_weight'] * l_alpha_miss
            + self.plan['mse_missing_weight'] * l_alpha_align
            + self.plan['mse_visible_weight'] * l_mse_vis
            + self.plan['proto_bce_weight'] * l_proto
            + self.plan['tav_logit_anchor_weight'] * l_tav_anchor
            + self.plan['kd_logit_weight'] * l_kd
            + (self.plan['micl_weight'] * l_micl if net.use_proj_micl else 0.0)
            + self.plan['proto_div_weight'] * l_proto_div
        )
        return loss, l_beta, l_agg, l_kd, l_micl

    @staticmethod
    @torch.no_grad()
    def update_ema_model(ema_net, net, decay):
        for p_ema, p in zip(ema_net.parameters(), net.parameters()):
            p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)

    def verify(self):
        train, valid = self.cache_split('train'), self.cache_split('valid')
        zero_valid = self.load_zero('valid', valid)
        bank = self.memory_bank(train)
        net = self.adapter(align_from_train=True, train_data=train)

        ids = torch.arange(16)
        mode_names = ('TAV', 'TA', 'TV', 'AV', 'T', 'A', 'V')
        masks = torch.stack([self.mode_masks[mode_names[i % 7]] for i in range(16)])
        lsr = self.batch_lsr(valid, zero_valid, ids, masks)
        full_lsr = valid['features'][ids].to(self.device)
        with torch.no_grad():
            t_own, t_pad = self.backend.components(full_lsr)
            target_alpha = torch.stack(self.backend.alpha(t_own, t_pad), dim=1)

        net.set_stage_trainable(True)
        out = net(self.backend, lsr, masks, bank, exclude_ids=None, return_details=True)
        labels = valid['labels'][ids].to(self.device, dtype=out['final'].dtype)
        target_tav_logits = out['beta_logits'].detach() + 0.1
        loss, _, _, l_kd, l_micl = self.compute_loss(
            net, None, bank, out, labels, full_lsr, None, target_alpha, target_tav_logits, masks, warmup=False
        )
        assert torch.isfinite(loss)
        if net.use_proj_micl:
            assert torch.isfinite(l_micl) and float(l_micl) > 0.0
        s2_tr = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
        grads = torch.autograd.grad(loss, [p for _, p in s2_tr], allow_unused=True)
        bad = [n for (n, _), g in zip(s2_tr, grads) if g is None or not torch.isfinite(g).all()]
        assert not bad, f'Missing/nonfinite grads: {bad}'
        # Note: ret_proj[-1] is zero-init so first step ret_proj[1] has zero grad until last layer moves; last layer itself MUST have nonzero grad
        if net.use_deep_m1:
            last_grads = [g for (n, _), g in zip(s2_tr, grads) if n.startswith('ret_proj.') and n.endswith('.3.weight')]
            assert all(g.abs().sum() > 0 for g in last_grads), 'ret_proj output weights have zero grad!'
            attn_grads = [g for (n, _), g in zip(s2_tr, grads) if n.startswith('donor_token_attn.')]
            assert all(g.abs().sum() > 0 for g in attn_grads), 'donor_token_attn has zero grad!'
        self.frontend.assert_unchanged()
        print(f'Preflight PASS [{self.arm}]: {len(s2_tr)} trainable tensors verified, l_kd={float(l_kd):.4f}, l_micl={float(l_micl):.4f}', flush=True)

    def _set_lrs(self, opt, epoch):
        total, warm = self.plan['epochs'], self.plan['warmup_epochs']
        if epoch <= warm:
            a_lr, p_lr, b_lr = self.plan['warmup_alpha_lr'], self.plan['warmup_proto_lr'], 0.0
        else:
            prog = (epoch - warm - 1) / max(1, total - warm - 1)
            cos = 0.5 * (1.0 + math.cos(math.pi * prog))
            a_lr = self.plan['min_alpha_lr'] + (self.plan['joint_alpha_lr'] - self.plan['min_alpha_lr']) * cos
            p_lr = self.plan['min_proto_lr'] + (self.plan['proto_lr'] - self.plan['min_proto_lr']) * cos
            b_lr = self.plan['min_beta_lr'] + (self.plan['beta_lr'] - self.plan['min_beta_lr']) * cos
        for group in opt.param_groups:
            tag = group['tag']
            if tag == 'hmg':
                group['lr'] = a_lr
            elif tag == 'cb':
                group['lr'] = a_lr * self.plan['cross_base_lr_scale']
            elif tag == 'proto':
                group['lr'] = p_lr
            elif tag == 'dst':
                group['lr'] = b_lr

    def train_and_test(self):
        train, valid = self.cache_split('train'), self.cache_split('valid')
        zero, zero_valid = self.load_zero('train', train), self.load_zero('valid', valid)
        bank = self.memory_bank(train)
        alpha_targets, tav_logit_targets = self.train_clean_targets(train)
        net = self.adapter(align_from_train=True, train_data=train)

        proto_names = ('bank_protos', 'pat_proto_delta')
        downstream_names = ('beta.', 'clf_weights.', 'agg.')
        cb_names = ('cross_base.',)
        cal_no_decay = (
            'proto_pos_logit', 'proto_neg_logit', 'ret_mix_logit',
            'rel_calibrator.pos_beta_logit', 'rel_calibrator.neg_beta_logit',
            'rel_calibrator.pos_agg_logit', 'rel_calibrator.neg_agg_logit',
        )

        proto_p, hmg_d, hmg_nd, cb_d, cb_nd, dst_d, dst_nd = ([] for _ in range(7))
        for name, p in net.named_parameters():
            if name in proto_names:
                proto_p.append(p)
                continue
            no_wd = (p.ndim < 2) or ('norm' in name) or name.endswith('.bias') or (name in cal_no_decay)
            if name.startswith(downstream_names):
                (dst_nd if no_wd else dst_d).append(p)
            elif name.startswith(cb_names):
                (cb_nd if no_wd else cb_d).append(p)
            else:
                (hmg_nd if no_wd else hmg_d).append(p)

        stage1_nonproto = hmg_d + hmg_nd + cb_d + cb_nd
        nonproto_all = stage1_nonproto + dst_d + dst_nd

        warmup_epochs = self.plan['warmup_epochs']
        net.set_stage_trainable(False)
        w_lr = self.plan['warmup_alpha_lr']
        cb_lr = w_lr * self.plan['cross_base_lr_scale']
        opt = torch.optim.AdamW([
            {'params': hmg_d, 'lr': w_lr, 'weight_decay': self.plan['weight_decay'], 'tag': 'hmg'},
            {'params': hmg_nd, 'lr': w_lr, 'weight_decay': 0.0, 'tag': 'hmg'},
            {'params': cb_d, 'lr': cb_lr, 'weight_decay': self.plan['weight_decay'], 'tag': 'cb'},
            {'params': cb_nd, 'lr': cb_lr, 'weight_decay': 0.0, 'tag': 'cb'},
            {'params': proto_p, 'lr': self.plan['warmup_proto_lr'], 'weight_decay': 0.0, 'tag': 'proto'},
            {'params': dst_d, 'lr': 0.0, 'weight_decay': self.plan['beta_weight_decay'], 'tag': 'dst'},
            {'params': dst_nd, 'lr': 0.0, 'weight_decay': 0.0, 'tag': 'dst'},
        ])

        ref_hashes = {r['epoch']: r['training_order_and_mask_sha256']
                      for r in json.loads((REF_ROOT / 'seed1/Full/history.json').read_text()) if r['epoch'] > 0}

        folder = self.arm_dir()
        folder.mkdir(parents=True, exist_ok=False)
        gen = torch.Generator().manual_seed(self.plan['seed'])
        ema_net = None
        best_epoch, best_score = -1, -1.0
        rows = [dict(epoch=0, arm=self.arm, stage='init')]
        hmg.write(folder / 'history.json', rows)

        for epoch in range(1, self.plan['epochs'] + 1):
            warmup = epoch <= warmup_epochs
            if epoch == warmup_epochs + 1 and ema_net is None:
                ema_net = deepcopy(net).eval().requires_grad_(False)
            net.set_stage_trainable(not warmup)
            self._set_lrs(opt, epoch)
            stage = 'warmup' if warmup else 'joint_ema'

            net.train()
            rng = np.random.default_rng(np.random.SeedSequence([1000000 + self.plan['seed'], epoch - 1]))
            pair = hashlib.sha256()
            meter = []
            for ids in torch.randperm(len(zero), generator=gen).split(self.width):
                if len(ids) != self.width:
                    break
                mask = sample_gated_availability(len(ids), self.plan, rng, self.device)
                pair.update(ids.numpy().tobytes())
                pair.update(mask.cpu().numpy().tobytes())
                lsr = self.batch_lsr(train, zero, ids, mask)
                out = net(self.backend, lsr, mask, bank, exclude_ids=ids, return_details=True)

                labels = train['labels'][ids].to(self.device, dtype=out['final'].dtype)
                full_lsr = train['features'][ids].to(self.device)
                target_a = alpha_targets[ids].to(self.device)
                target_tav = tav_logit_targets[ids].to(self.device)
                loss, l_beta, l_agg, l_kd, l_micl = self.compute_loss(
                    net, ema_net, bank, out, labels, full_lsr, ids, target_a, target_tav, mask, warmup=warmup
                )
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite loss')
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(stage1_nonproto if warmup else nonproto_all, 1.0, error_if_nonfinite=True)
                nn.utils.clip_grad_norm_(proto_p, self.plan['proto_grad_clip'], error_if_nonfinite=True)
                opt.step()
                if ema_net is not None:
                    self.update_ema_model(ema_net, net, self.plan['weight_ema_decay'])
                meter.append((float(l_beta.detach()), float(l_kd.detach()), float(l_micl.detach())))

            assert pair.hexdigest() == ref_hashes[epoch], f'Epoch {epoch} mask hash mismatch!'
            if epoch == warmup_epochs and ema_net is None:
                ema_net = deepcopy(net).eval().requires_grad_(False)

            eval_model = ema_net if (not warmup and ema_net is not None) else net
            validation = self.mixed_eval(valid, zero_valid, 'validation', eval_model)
            mm_val = hmg.legacy.missing_score(validation)
            f6_val = self.fixed6_validation_eval(valid, zero_valid, eval_model)
            sel_score = self.compute_selection_score(mm_val, f6_val)
            if epoch >= self.plan['selection_min_epoch'] and sel_score > best_score:
                best_epoch, best_score = epoch, sel_score
                hmg.save_state(folder / 'best.pt', eval_model.state_dict())
            m_avg = np.mean(meter, axis=0)
            extra = dict(ret_mix=round(float(torch.sigmoid(eval_model.ret_mix_logit)), 4)) if eval_model.use_deep_m1 else {}
            rows.append(dict(
                epoch=epoch, arm=self.arm, stage=stage,
                beta_bce=float(m_avg[0]), kd_loss=float(m_avg[1]), micl_loss=float(m_avg[2]),
                training_order_and_mask_sha256=pair.hexdigest(),
                validation=validation, validation_mixed_missing=mm_val,
                validation_fixed6=f6_val, validation_selection_score=sel_score, **extra,
            ))
            hmg.write(folder / 'history.json', rows)
            print(f'[{self.arm}] ep={epoch:02d} score={sel_score:.5f} best_ep={best_epoch} kd={m_avg[1]:.4f} micl={m_avg[2]:.4f} {extra}', flush=True)

        self.frontend.assert_unchanged()
        pick = dict(
            epoch=best_epoch, score=best_score, trained_epochs=self.plan['epochs'],
            checkpoint_sha256=hmg.legacy.digest(folder / 'best.pt'),
            validation=rows[best_epoch]['validation'], validation_fixed6=rows[best_epoch]['validation_fixed6'],
        )
        hmg.write(folder / 'selection.json', pick)

        test = self.cache_split('test')
        zero_test = self.load_zero('test', test)
        net.load_state_dict(torch.load(folder / 'best.pt', map_location='cpu', weights_only=True))
        test_rows = self.test_rows(test, zero_test, net)
        hmg.write(folder / 'test-results.json', dict(variant=self.arm, rows=test_rows, selection=pick))
        print(f'[{self.arm}] DONE! best_ep={best_epoch} score={best_score:.5f}', flush=True)


def summarize():
    def to_map(rows):
        m = {r['condition']: r for r in rows}
        for name, cs in [('fixed_single_mean', ('TA', 'TV', 'AV')),
                         ('fixed_double_mean', ('T', 'A', 'V')),
                         ('fixed_six_mean', ('TA', 'TV', 'AV', 'T', 'A', 'V'))]:
            m[name] = {k: float(mean(m[c][k] for c in cs)) for k in ('micro_f1', 'macro_f1')}
        return m

    c0_m = to_map(json.loads((REF_ROOT / 'c0-u2-test-results.json').read_text())['rows'])
    full_m = to_map(json.loads((REF_ROOT / 'seed1/Full/test-results.json').read_text())['rows'])
    micl_m = to_map(json.loads((ROOT.parent / PLAN['micl_run'] / 'seed1/Full_MICL/test-results.json').read_text())['rows'])
    arm_maps = {a: to_map(json.loads((ROOT / f'seed1/{a}/test-results.json').read_text())['rows']) for a in ARMS}

    lines = [
        '# Seed 1 · 冻结前端深化 M1（可学习检索 + Top-16 Token 注意力）与 M3（KD + 投影头 MI-CL）对比报告',
        '',
        '| 条件 | 冻结 C0 | 原 Full (KD) | 旧 Full_MICL | **M3_KD_ProjMICL** | **M1_LearnRet_TopKAttn** | **M1M3_Deep** | Deep − 原Full (pp) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for cond in ('TAV', 'TA', 'TV', 'AV', 'T', 'A', 'V',
                 'fixed_single_mean', 'fixed_double_mean', 'fixed_six_mean',
                 'mixed_all', 'mixed_missing', 'mixed_single_missing', 'mixed_double_missing',
                 'mixed_missing_text', 'mixed_AV_only', 'mixed_A_only'):
        cols = [c0_m, full_m, micl_m, arm_maps['M3_KD_ProjMICL'], arm_maps['M1_LearnRet_TopKAttn'], arm_maps['M1M3_Deep']]
        vals = [(100 * c[cond]['micro_f1'], 100 * c[cond]['macro_f1']) for c in cols]
        d_mi, d_ma = vals[5][0] - vals[1][0], vals[5][1] - vals[1][1]
        cells = ' | '.join(f'{mi:.2f} / {ma:.2f}' for mi, ma in vals)
        lines.append(f'| {cond} | {cells} | {d_mi:+.2f} / {d_ma:+.2f} |')
    (ROOT / 'RESULTS_ANALYSIS.md').write_text('\n'.join(lines) + '\n')
    print(f"Summary written to {ROOT / 'RESULTS_ANALYSIS.md'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('op', choices=('verify', 'run', 'summarize'))
    p.add_argument('--arm', choices=ARMS, default='M3_KD_ProjMICL')
    args = p.parse_args()
    if args.op == 'summarize':
        return summarize()
    cfg = PLAN['arm_gpu_map'][args.arm]
    assert os.environ['CUDA_VISIBLE_DEVICES'] == cfg['uuid']
    assert os.getpriority(os.PRIO_PROCESS, 0) == 0
    torch.set_num_threads(4)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    trial = Trial(PLAN, device, arm=args.arm)
    if args.op == 'verify':
        trial.verify()
    else:
        trial.train_and_test()


if __name__ == '__main__':
    main()
