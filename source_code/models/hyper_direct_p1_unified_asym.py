"""Scheme-1 Simplified Prior on P1_scratch_proj (`HyperDirectP1UnifiedAsym`).

Eliminates ALL hand-crafted prior heuristics from v5b / v5-clean / P1:
- NO dual scales (`Top-8` + `Top-32`) -> ONE unified `Top-16` centered retrieval (`k = 16`, `temp = 0.08`)
- NO magic frequency thresholds (`0.20`, `0.35`, `neg_prior_scale`) -> Beta-Binomial conjugate smoothing (`m = 0.25`)
- NO magic `1.5 * miss_frac` multiplier -> Pure learnable per-class positive / negative asymmetric gates:
      delta_c = logit(p_hat_c) - logit(pi_c)
      shift_c = softplus(lambda_pos_c) * ReLU(delta_c) - softplus(lambda_neg_c) * ReLU(-delta_c)
- Retains P1's zero-C0-prototype from-scratch orthogonal 64-d missing-state prototypes (trained from Epoch 1).
"""
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from models.es_proto_bank_alpha import CompactSharedSemantic
from models.hyper_direct_alpha_v5b import PerLabelLinear
from models.hyper_direct_v5_scratch_proto import _init_orthogonal_protos


class UnifiedCenteredMemoryBank:
    """Single-scale (`Top-K`, single temperature) centered memory bank with Beta-Binomial smoothed log-odds."""

    def __init__(self, features, labels, backend, device, beta_prior_weight=0.25):
        self.device = device
        self.size, _, self.labels, self.hidden = features.shape
        self.beta_prior_weight = float(beta_prior_weight)
        self.features = features.to(device=device, dtype=torch.float16)
        self.train_labels = labels.to(device=device, dtype=torch.float32)       # [N, 6], TRAIN ONLY
        base_rate = self.train_labels.mean(dim=0).clamp(1e-4, 1.0 - 1e-4)       # [6]
        self.base_rate = base_rate
        self.base_logit = torch.logit(base_rate)                                # [6]

        with torch.no_grad():
            lsr_mu = features.mean(dim=0, keepdim=True)
            proj_chunks = []
            for chunk in features.split(512):
                proj_chunks.append(backend.project(chunk.to(device)).cpu())
            proj_all = torch.cat(proj_chunks, dim=0)
            proj_mu = proj_all.mean(dim=0, keepdim=True)

            self.lsr_mu = lsr_mu.to(device=device, dtype=torch.float32)
            self.proj_mu = proj_mu.to(device=device, dtype=torch.float32)

            c_proj = F.normalize(proj_all - proj_mu, dim=-1)
            c_lsr = F.normalize(features - lsr_mu, dim=-1)

            self.proj_label_keys = c_proj.to(device=device, dtype=torch.float16)
            self.proj_global_keys = F.normalize(c_proj.flatten(2), dim=-1).to(device=device, dtype=torch.float16)
            self.lsr_label_keys = c_lsr.to(device=device, dtype=torch.float16)
            self.lsr_global_keys = F.normalize(c_lsr.flatten(2), dim=-1).to(device=device, dtype=torch.float16)

    @torch.no_grad()
    def retrieve(self, lsr, available, backend, k=16, mix=0.5, temp=0.08, exclude_ids=None):
        """Single unified Top-K retrieval producing BOTH donor features and Beta-smoothed label log-odds."""
        batch = lsr.shape[0]
        observed = lsr.masked_fill(~available[..., None, None], 0.)
        raw_proj = backend.project(observed)

        qp = F.normalize(raw_proj - self.proj_mu, dim=-1)
        qg = F.normalize(qp.flatten(2), dim=-1)
        qu = F.normalize(observed - self.lsr_mu, dim=-1)
        qu_g = F.normalize(qu.flatten(2), dim=-1)

        avail_f = available.to(lsr.dtype)
        denom = avail_f.sum(dim=1, keepdim=True).clamp_min(1.0)

        g_sim = lsr.new_zeros((batch, self.size))
        l_sim = lsr.new_zeros((batch, self.labels, self.size))
        for m in range(3):
            if bool(available[:, m].any()):
                w_m = avail_f[:, m:m + 1]
                gp_m = (qg[:, m] @ self.proj_global_keys[:, m].float().T).clamp(-1., 1.)
                gu_m = (qu_g[:, m] @ self.lsr_global_keys[:, m].float().T).clamp(-1., 1.)
                g_sim = g_sim + 0.5 * (gp_m + gu_m) * w_m

                w_ml = avail_f[:, m, None, None]
                lp_m = torch.einsum('bld,nld->bln', qp[:, m], self.proj_label_keys[:, m].float()).clamp(-1., 1.)
                lu_m = torch.einsum('bld,nld->bln', qu[:, m], self.lsr_label_keys[:, m].float()).clamp(-1., 1.)
                l_sim = l_sim + 0.5 * (lp_m + lu_m) * w_ml

        g_sim = g_sim / denom
        l_sim = l_sim / denom[:, :, None]
        combined = (1.0 - mix) * g_sim[:, None, :] + mix * l_sim

        if exclude_ids is not None:
            row = torch.arange(batch, device=lsr.device)
            combined[row, :, exclude_ids.to(lsr.device)] = -torch.inf

        max_avail = self.size - (1 if exclude_ids is not None else 0)
        k_eff = min(k, max_avail)

        top_sim, top_idx = combined.topk(k_eff, dim=-1)    # [B, 6, K]
        w = F.softmax(top_sim / temp, dim=-1)              # [B, 6, K]

        # 1) Donor feature pooling & 2) Beta-Binomial conjugate smoothed label posterior using SAME w!
        pooled_feats, p_hat_list = [], []
        m_prior = self.beta_prior_weight
        for l in range(self.labels):
            feat_l = self.features[:, :, l, :]             # [N, 3, 256]
            gathered_f = feat_l[top_idx[:, l]].float()     # [B, K, 3, 256]
            pooled_feats.append(torch.einsum('bk,bkmd->bmd', w[:, l], gathered_f))

            lbl_l = self.train_labels[:, l][top_idx[:, l]] # [B, K]
            emp_p = (w[:, l] * lbl_l).sum(dim=-1)          # [B]
            p_hat_l = (emp_p + m_prior * self.base_rate[l]) / (1.0 + m_prior)
            p_hat_list.append(p_hat_l)

        donor_targets = torch.stack(pooled_feats, dim=2)   # [B, 3, 6, 256]
        p_hat = torch.stack(p_hat_list, dim=-1).clamp(1e-4, 1.0 - 1e-4)  # [B, 6]
        delta_odds = (torch.logit(p_hat) - self.base_logit[None, :]).clamp(-4.0, 4.0)

        sim_top1 = top_sim[..., 0]
        sim_mean = (w * top_sim).sum(dim=-1)
        entropy = -(w * w.clamp_min(1e-8).log()).sum(dim=-1) / math.log(max(2, k_eff))
        sim_stats = torch.stack((sim_top1, sim_mean, 1.0 - entropy), dim=-1)
        counts = torch.full((batch, 3), float(k_eff), device=lsr.device)
        return donor_targets, sim_stats, delta_odds, counts


class AsymmetricPriorCalibrator(nn.Module):
    """Zero-magic-threshold learnable positive/negative asymmetric prior calibrator (24 scalars)."""

    def __init__(self, labels=6):
        super().__init__()
        self.pos_beta_logit = nn.Parameter(torch.full((labels,), -2.2))
        self.neg_beta_logit = nn.Parameter(torch.full((labels,), -2.8))
        self.pos_agg_logit = nn.Parameter(torch.full((labels,), -2.5))
        self.neg_agg_logit = nn.Parameter(torch.full((labels,), -3.0))

    def forward(self, raw_branch_logits, raw_agg_logits, delta_odds, available):
        beta_max = raw_branch_logits.amax(dim=-1)
        has_missing = (~available.all(dim=1))
        if not bool(has_missing.any()):
            return beta_max, raw_agg_logits

        miss_mask = has_missing.to(raw_branch_logits.dtype)[:, None]
        pos_d = F.relu(delta_odds)
        neg_d = F.relu(-delta_odds)

        shift_b = miss_mask * (
            F.softplus(self.pos_beta_logit)[None, :] * pos_d
            - F.softplus(self.neg_beta_logit)[None, :] * neg_d
        )
        shift_a = miss_mask * (
            F.softplus(self.pos_agg_logit)[None, :] * pos_d
            - F.softplus(self.neg_agg_logit)[None, :] * neg_d
        )
        return beta_max + shift_b, raw_agg_logits + shift_a[:, None, :]


class HyperDirectP1UnifiedAsym(nn.Module):
    """P1_scratch_proj + Scheme-1 Unified Top-16 Beta-Smoothed kNN & Learnable Asymmetric Pos/Neg Gates."""

    def __init__(self, backend, hidden=256, width=64, labels=6,
                 k=16, retrieval_mix=0.5, retrieval_temp=0.08,
                 proto_temp=0.5, dual_donor_scale=0.35):
        super().__init__()
        self.hidden, self.width, self.labels = hidden, width, labels
        self.k = k
        self.retrieval_mix = retrieval_mix
        self.retrieval_temp = retrieval_temp
        self.proto_temp = proto_temp
        self.dual_donor_scale = dual_donor_scale

        # Zero C0 prototype inheritance: 64-d orthogonal scratch prototypes trained from Epoch 1!
        self.proto_dim = 64
        init_protos = _init_orthogonal_protos(3, labels, self.proto_dim)
        self.register_buffer('init_scratch_protos', init_protos.clone())
        self.bank_protos = nn.Parameter(init_protos.clone())
        self.pat_proto_delta = nn.Parameter(torch.zeros(8, 3, labels, 2, self.proto_dim))

        self.semantic = CompactSharedSemantic(hidden, labels, width)
        self.proto_queries = nn.ModuleList(nn.Linear(width, self.proto_dim, bias=False) for _ in range(3))
        # Learnable asymmetric pos/neg gates for prototype query prior (12 scalars)
        self.proto_pos_logit = nn.Parameter(torch.full((labels,), -1.8))
        self.proto_neg_logit = nn.Parameter(torch.full((labels,), -2.5))

        self.donor_gate = nn.ModuleList(
            nn.Sequential(nn.Linear(width + 4, width // 2), nn.GELU(), nn.Linear(width // 2, 1))
            for _ in range(3)
        )
        for gate_net in self.donor_gate:
            nn.init.normal_(gate_net[-1].weight, std=0.02)
            nn.init.constant_(gate_net[-1].bias, -0.7)

        self.cross_base = nn.ModuleList(nn.Linear(hidden * 3, hidden) for _ in range(3))

        self.src_embed = nn.Linear(hidden, width)
        self.q_embed = nn.Linear(hidden, width)
        self.donor_embed = nn.Linear(hidden, width)
        self.modality_emb = nn.Parameter(torch.randn(3, width) * 0.02)
        self.donor_mod_emb = nn.Parameter(torch.randn(3, width) * 0.02)
        self.target_emb = nn.Parameter(torch.randn(3, width) * 0.02)
        self.label_emb = nn.Parameter(torch.randn(labels, width) * 0.02)

        self.token_norm = nn.LayerNorm(width)
        self.q1_norm = nn.LayerNorm(width)
        self.first_attn = nn.MultiheadAttention(width, 4, dropout=0., batch_first=True)
        self.pair_norm = nn.LayerNorm(width)

        self.es_norm = nn.LayerNorm(width)
        self.second_attn = nn.MultiheadAttention(width, 4, dropout=0., batch_first=True)
        self.out_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.ffn_norm = nn.LayerNorm(width)

        self.hmg_outputs = nn.ModuleList(
            PerLabelLinear(labels, width, hidden, init_std=0.002) for _ in range(3)
        )

        self.rel_calibrator = AsymmetricPriorCalibrator(labels=labels)

        model = backend.model
        self.beta = deepcopy(nn.ModuleList([model.va2t, model.tv2a, model.ta2v]))
        self.clf_weights = nn.ParameterList(
            nn.Parameter(getattr(model, m + '_clf_weight').detach().clone())
            for m in ('text', 'audio', 'visual')
        )
        self.agg = deepcopy(model.agg)

    def set_stage_trainable(self, stage2_active: bool):
        self.bank_protos.requires_grad_(True)
        self.pat_proto_delta.requires_grad_(True)
        for p in self.beta.parameters():
            p.requires_grad_(stage2_active)
        for p in self.clf_weights:
            p.requires_grad_(stage2_active)
        for p in self.agg.parameters():
            p.requires_grad_(stage2_active)

    def prototype_regularization(self):
        centered = self.bank_protos - self.bank_protos.mean(dim=(1, 2), keepdim=True)
        norm_c = F.normalize(centered.reshape(3, 12, -1), dim=-1)
        sim_mat = torch.bmm(norm_c, norm_c.transpose(1, 2))
        off_mask = ~torch.eye(12, dtype=torch.bool, device=sim_mat.device)
        div_loss = sim_mat[:, off_mask].abs().mean()
        cur_pn_cos = F.cosine_similarity(centered[:, :, 0], centered[:, :, 1], dim=-1)
        polarity_loss = F.relu(cur_pn_cos - 0.10).mean()
        pat_reg = 0.5 * self.pat_proto_delta.square().mean()
        return div_loss + polarity_loss + pat_reg

    @torch.no_grad()
    def prototype_diagnostics(self):
        drift_l2 = float((self.bank_protos - self.init_scratch_protos).norm(dim=-1).mean())
        pat_l2 = float(self.pat_proto_delta[1:7].norm(dim=-1).mean())
        centered = self.bank_protos - self.bank_protos.mean(dim=(1, 2), keepdim=True)
        pn_cos = float(F.cosine_similarity(centered[:, :, 0], centered[:, :, 1], dim=-1).mean())
        return dict(
            proto_drift_l2=round(drift_l2, 5),
            pat_delta_l2=round(pat_l2, 5),
            proto_centered_pn_cos=round(pn_cos, 4),
            pos_beta_w=[round(float(x), 4) for x in F.softplus(self.rel_calibrator.pos_beta_logit)],
            neg_beta_w=[round(float(x), 4) for x in F.softplus(self.rel_calibrator.neg_beta_logit)],
        )

    @torch.no_grad()
    def align_cross_base_from_train(self, backend, train_features, ridge=1e-2):
        own_chunks, alpha_chunks = [], []
        dev = self.bank_protos.device
        for chunk in train_features.split(512):
            chunk = chunk.to(dev)
            own_c, pad_c = backend.components(chunk)
            alpha_c = torch.stack(backend.alpha(own_c, pad_c), dim=1)
            own_chunks.append(own_c.cpu())
            alpha_chunks.append(alpha_c.cpu())
        own_all = torch.cat(own_chunks, dim=0)
        alpha_all = torch.cat(alpha_chunks, dim=0)
        rows = own_all.shape[0] * self.labels
        x_tva = torch.cat((own_all[:, 0], own_all[:, 2], own_all[:, 1]), dim=-1).reshape(rows, self.hidden * 3)
        ones = torch.ones((rows, 1), dtype=own_all.dtype)
        xb = torch.cat((x_tva, ones), dim=-1)
        reg = ridge * torch.eye(self.hidden * 3 + 1, dtype=own_all.dtype)
        reg[-1, -1] = 0.0
        xtx = xb.T @ xb / rows + reg
        for m in range(3):
            y = alpha_all[:, m].reshape(rows, self.hidden)
            sol = torch.linalg.solve(xtx, xb.T @ y / rows)
            self.cross_base[m].weight.copy_(sol[:-1].T.to(dev))
            self.cross_base[m].bias.copy_(sol[-1].to(dev))

    def conditional_prototypes(self, backend, shared, delta_odds, available):
        has_missing = (~available.all(dim=1)).to(shared.dtype)
        pat_id = (available[:, 0].long() * 4 + available[:, 1].long() * 2 + available[:, 2].long())
        eff_protos = self.bank_protos.unsqueeze(0) + has_missing[:, None, None, None, None] * self.pat_proto_delta[pat_id]
        norm_protos = F.normalize(eff_protos, dim=-1)

        pos_d = F.relu(delta_odds)
        neg_d = F.relu(-delta_odds)
        knn_bias = 0.5 * has_missing[:, None] * (
            F.softplus(self.proto_pos_logit)[None, :] * pos_d
            - F.softplus(self.proto_neg_logit)[None, :] * neg_d
        )
        priors, diffs = [], []
        for m, q_layer in enumerate(self.proto_queries):
            q = F.normalize(q_layer(shared), dim=-1)
            raw_logits = torch.einsum('bld,blsd->bls', q, norm_protos[:, m]) / self.proto_temp
            adj_logits = torch.stack((raw_logits[..., 0] + knn_bias, raw_logits[..., 1] - knn_bias), dim=-1)
            diffs.append(adj_logits[..., 0] - adj_logits[..., 1])
            weights = F.softmax(adj_logits, dim=-1)
            selected = torch.einsum('bls,blsd->bld', weights, eff_protos[:, m])
            priors.append(backend.decoders[m](selected))
        return torch.stack(priors, dim=1), torch.stack(diffs, dim=1)

    def generate_alpha(self, backend, lsr, available, memory_bank, exclude_ids=None):
        observed_lsr = lsr.detach().masked_fill(~available[..., None, None], 0.)
        with torch.no_grad():
            own_obs = backend.decode(backend.project(observed_lsr))
            own_obs = own_obs.masked_fill(~available[..., None, None], 0.)

        donor_lsr, sim_stats, delta_odds, counts = memory_bank.retrieve(
            observed_lsr, available, backend,
            k=self.k, mix=self.retrieval_mix, temp=self.retrieval_temp,
            exclude_ids=exclude_ids,
        )
        with torch.no_grad():
            donor_own = backend.decode(backend.project(donor_lsr))

        shared = self.semantic(observed_lsr, available)
        cond_proto, proto_diff = self.conditional_prototypes(backend, shared, delta_odds, available)

        vis_tokens = self.token_norm(
            self.src_embed(own_obs) + self.modality_emb[None, :, None] + self.label_emb[None, None]
        )
        avail_frac = (available.to(lsr.dtype).sum(dim=1, keepdim=True) / 3.0)[:, :, None].expand(-1, self.labels, 1)
        is_dual_missing = ((~available).sum(dim=1) >= 2)
        dual_scale = torch.where(is_dual_missing, self.dual_donor_scale, 1.0)[:, None, None].to(lsr.dtype)

        bases, r_list = [], []
        for m in range(3):
            is_vis = available[:, m]
            gate_in = torch.cat((shared, sim_stats, avail_frac), dim=-1)
            g_donor = torch.sigmoid(self.donor_gate[m](gate_in)) * dual_scale
            miss_base = cond_proto[:, m] + g_donor * (donor_own[:, m] - cond_proto[:, m])
            base_m = torch.where(is_vis[:, None, None], own_obs[:, m], miss_base)
            bases.append(base_m)

            q1 = self.q1_norm(self.q_embed(base_m) + self.target_emb[None, m:m + 1] + self.label_emb[None])
            pair_tokens, pair_valid = [], []
            for s in range(3):
                kv_s = vis_tokens[:, s]
                attn_s, _ = self.first_attn(q1, kv_s, kv_s, need_weights=False)
                pair_tokens.append(self.pair_norm(q1 + attn_s))
                pair_valid.append(available[:, s])

            donor_kv = self.token_norm(
                self.donor_embed(donor_own[:, m]) + self.donor_mod_emb[None, m:m + 1] + self.label_emb[None]
            )
            attn_d, _ = self.first_attn(q1, donor_kv, donor_kv, need_weights=False)
            pair_tokens.append(self.pair_norm(q1 + attn_d))
            pair_valid.append(torch.ones_like(is_vis))

            evidence = torch.stack(pair_tokens, dim=1).flatten(1, 2)
            valid_4 = torch.stack(pair_valid, dim=1)
            pad_mask_2 = (~valid_4[:, :, None]).expand(-1, -1, self.labels).flatten(1)

            q2 = self.es_norm(shared + self.target_emb[None, m:m + 1] + self.label_emb[None])
            gathered, _ = self.second_attn(q2, evidence, evidence, key_padding_mask=pad_mask_2, need_weights=False)
            r_m = self.out_norm(q2 + gathered)
            r_m = self.ffn_norm(r_m + self.ffn(r_m))
            r_list.append(r_m)

        base_tva = torch.cat((bases[0], bases[2], bases[1]), dim=-1)
        alphas = [
            self.cross_base[m](base_tva) + self.hmg_outputs[m](r_list[m])
            for m in range(3)
        ]
        alpha = torch.stack(alphas, dim=1)
        return alpha, proto_diff, delta_odds, counts

    def forward(self, backend, lsr, available, memory_bank, exclude_ids=None, return_details=False):
        alpha, proto_diff, delta_odds, counts = self.generate_alpha(
            backend, lsr, available, memory_bank, exclude_ids=exclude_ids
        )
        t_a, a_a, v_a = alpha.unbind(1)
        joined = torch.cat((t_a, v_a, a_a), dim=-1)
        bt = self.beta[0](joined)
        ba = self.beta[1](joined)
        bv = self.beta[2](joined)

        raw_branch_logits = torch.stack([
            torch.einsum('bld,ld->bl', bt, self.clf_weights[0]),
            torch.einsum('bld,ld->bl', ba, self.clf_weights[1]),
            torch.einsum('bld,ld->bl', bv, self.clf_weights[2]),
        ], dim=-1)
        raw_agg_logits = self.agg(torch.stack((bt, bv, ba), dim=1).flatten(2))

        beta_logits, agg_logits = self.rel_calibrator(
            raw_branch_logits, raw_agg_logits, delta_odds, available
        )
        final_prob = (torch.sigmoid(beta_logits) + torch.sigmoid(agg_logits).mean(dim=1)) / 2.
        if not return_details:
            return final_prob

        alpha_branch_logits = (
            torch.einsum('bld,ld->bl', t_a, self.clf_weights[0]),
            torch.einsum('bld,ld->bl', a_a, self.clf_weights[1]),
            torch.einsum('bld,ld->bl', v_a, self.clf_weights[2]),
        )
        alpha_max_logits = torch.stack(alpha_branch_logits, dim=-1).amax(dim=-1)
        return dict(
            final=final_prob,
            alpha=alpha,
            proto_diff=proto_diff,
            beta_logits=beta_logits,
            agg_logits=agg_logits,
            alpha_logits=alpha_branch_logits,
            alpha_max_logits=alpha_max_logits,
            counts=counts,
        )
