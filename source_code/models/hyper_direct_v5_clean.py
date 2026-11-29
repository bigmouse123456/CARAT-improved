"""Streamlined Final Architecture: HyperDirectAlpha v5-clean (3 Core Modules, Zero Auxiliary Bloat).

Removes all 4,908 near-identity auxiliary calibration parameters verified redundant in Seed-1 screening:
- Removed `branch_damp` (2,403 params)
- Removed `pool_attn + pool_gate_logit` (2,409 params)
- Removed `beta_pat_bias` & `agg_pat_bias` (96 params)

Retains ONLY the 3 Core Methodological Modules (`2,121,819` trainable params total):
1. M1 — Train-Mean-Centered Dual-Scale Donor Retrieval & Frequency-Aware Bayes Label Prior:
   - `CenteredHybridPriorMemoryBank`: removes C0 cone collapse (`cos ~ 0.994`), retrieves crisp `Top-8`
     donor feature residuals and `Top-32` frequency-aware Bayes training-label log-odds (`neg_prior_scale`
     symmetric on majority `Happy`, one-sided positive on sparse tail emotions), injected via minimal
     per-class scalar gates (`proto_knn_logit`, `knn_beta_logit`, `knn_agg_logit` — 18 scalars total).
2. M2 — Missing-Conditioned End-to-End Trainable Prototypes:
   - Unfrozen `bank_protos` + missing-pattern residual `pat_proto_delta` + centered polarity/diversity
     regularization (`proto_div`), separating C0's `0.997` pos/neg prototype overlap to `~0.895`.
3. M3 — Frequency-Balanced Complete-TAV Output Self-Distillation:
   - Transfers fine-grained decision boundaries from clean Complete-TAV teacher to missing-modality student.
"""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from models.es_proto_bank_alpha import CompactSharedSemantic
from models.hyper_direct_alpha_v5b import CenteredHybridPriorMemoryBank, PerLabelLinear


class LeanPriorCalibrator(nn.Module):
    """Minimal 12-scalar (`2 x 6`) frequency-aware kNN Bayes prior injection on missing modalities."""

    def __init__(self, width=64, labels=6):
        super().__init__()
        # Consume exact v5b RNG draws so shared layers start bit-identical across seeds 1/2/3
        in_dim = width + 7
        _unused_damp = nn.Sequential(nn.Linear(in_dim, 32), nn.GELU(), nn.Linear(32, 3))
        nn.init.normal_(_unused_damp[-1].weight, std=0.01)
        nn.init.zeros_(_unused_damp[-1].bias)
        _unused_pool = nn.Sequential(nn.Linear(in_dim, 32), nn.GELU(), nn.Linear(32, 3))
        nn.init.normal_(_unused_pool[-1].weight, std=0.01)
        nn.init.zeros_(_unused_pool[-1].bias)
        del _unused_damp, _unused_pool

        self.knn_beta_logit = nn.Parameter(torch.full((labels,), -2.2))
        self.knn_agg_logit = nn.Parameter(torch.full((labels,), -2.5))

    def forward(self, raw_branch_logits, raw_agg_logits, knn_hybrid_odds, available):
        beta_max = raw_branch_logits.amax(dim=-1)
        has_missing = (~available.all(dim=1))
        if not bool(has_missing.any()):
            return beta_max, raw_agg_logits

        avail_f = available.to(raw_branch_logits.dtype)
        miss_mask = has_missing.to(raw_branch_logits.dtype)
        miss_frac = (1.0 - avail_f.mean(dim=1, keepdim=True)) * miss_mask[:, None]

        w_knn_b = F.softplus(self.knn_beta_logit)[None, :]
        w_knn_a = F.softplus(self.knn_agg_logit)[None, :]
        knn_b_shift = (1.5 * miss_frac) * w_knn_b * knn_hybrid_odds
        knn_a_shift = ((1.5 * miss_frac) * w_knn_a * knn_hybrid_odds)[:, None, :]
        return beta_max + knn_b_shift, raw_agg_logits + knn_a_shift


class HyperDirectAlphaV5Clean(nn.Module):
    """Streamlined 3-module HyperDirect alpha replacement (`hyper_direct_v5_clean`)."""

    def __init__(self, backend, hidden=256, width=64, labels=6,
                 k_feat=8, k_label=32, retrieval_mix=0.5, feat_temp=0.07,
                 label_temp=0.12, proto_temp=0.5, dual_donor_scale=0.35):
        super().__init__()
        self.hidden, self.width, self.labels = hidden, width, labels
        self.k = k_feat
        self.k_label = k_label
        self.retrieval_mix = retrieval_mix
        self.feat_temp = feat_temp
        self.label_temp = label_temp
        self.proto_temp = proto_temp
        self.dual_donor_scale = dual_donor_scale

        protos = backend.prototypes.detach().clone()
        proj_size = protos.shape[-1]
        self.register_buffer('init_c0_protos', protos.clone())
        with torch.no_grad():
            p_center = protos - protos.mean(dim=(1, 2), keepdim=True)
            init_pn_cos = F.cosine_similarity(p_center[:, :, 0], p_center[:, :, 1], dim=-1)
        self.register_buffer('init_pn_cos', init_pn_cos)

        # M2: Missing-conditioned trainable prototypes
        self.bank_protos = nn.Parameter(protos.clone())
        self.pat_proto_delta = nn.Parameter(torch.zeros(8, 3, labels, 2, proj_size))

        self.semantic = CompactSharedSemantic(hidden, labels, width)
        self.proto_queries = nn.ModuleList(nn.Linear(width, proj_size, bias=False) for _ in range(3))
        # M1: Per-class prior scalar gate into prototype query logits (6 scalars, essential in Stage 1)
        self.proto_knn_logit = nn.Parameter(torch.full((labels,), -1.8))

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

        # M1: Minimal 12-scalar output prior calibrator (replaces 4,920-param bloated calibrator)
        self.rel_calibrator = LeanPriorCalibrator(width=width, labels=labels)

        model = backend.model
        self.beta = deepcopy(nn.ModuleList([model.va2t, model.tv2a, model.ta2v]))
        self.clf_weights = nn.ParameterList(
            nn.Parameter(getattr(model, m + '_clf_weight').detach().clone())
            for m in ('text', 'audio', 'visual')
        )
        self.agg = deepcopy(model.agg)

    def set_stage_trainable(self, stage2_active: bool):
        self.bank_protos.requires_grad_(stage2_active)
        self.pat_proto_delta.requires_grad_(stage2_active)
        for p in self.beta.parameters():
            p.requires_grad_(stage2_active)
        for p in self.clf_weights:
            p.requires_grad_(stage2_active)
        for p in self.agg.parameters():
            p.requires_grad_(stage2_active)

    def prototype_regularization(self):
        if not self.bank_protos.requires_grad:
            return self.bank_protos.sum() * 0.
        centered = self.bank_protos - self.bank_protos.mean(dim=(1, 2), keepdim=True)
        norm_c = F.normalize(centered.reshape(3, 12, -1), dim=-1)
        sim_mat = torch.bmm(norm_c, norm_c.transpose(1, 2))
        off_mask = ~torch.eye(12, dtype=torch.bool, device=sim_mat.device)
        div_loss = sim_mat[:, off_mask].abs().mean()
        cur_pn_cos = F.cosine_similarity(centered[:, :, 0], centered[:, :, 1], dim=-1)
        polarity_loss = F.relu(cur_pn_cos - (self.init_pn_cos + 0.02)).mean()
        pat_reg = 0.5 * self.pat_proto_delta.square().mean()
        return div_loss + polarity_loss + pat_reg

    @torch.no_grad()
    def prototype_diagnostics(self):
        drift_l2 = float((self.bank_protos - self.init_c0_protos).norm(dim=-1).mean())
        pat_l2 = float(self.pat_proto_delta[1:7].norm(dim=-1).mean())
        centered = self.bank_protos - self.bank_protos.mean(dim=(1, 2), keepdim=True)
        pn_cos = float(F.cosine_similarity(centered[:, :, 0], centered[:, :, 1], dim=-1).mean())
        return dict(
            proto_drift_l2=round(drift_l2, 5),
            pat_delta_l2=round(pat_l2, 5),
            proto_centered_pn_cos=round(pn_cos, 4),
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

    def conditional_prototypes(self, backend, shared, knn_hybrid_odds, available):
        has_missing = (~available.all(dim=1)).to(shared.dtype)
        pat_id = (available[:, 0].long() * 4 + available[:, 1].long() * 2 + available[:, 2].long())
        eff_protos = self.bank_protos.unsqueeze(0) + has_missing[:, None, None, None, None] * self.pat_proto_delta[pat_id]
        norm_protos = F.normalize(eff_protos, dim=-1)

        knn_scale = F.softplus(self.proto_knn_logit)[None, :]
        knn_bias = 0.5 * knn_scale * knn_hybrid_odds * has_missing[:, None]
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

        donor_lsr, sim_stats, knn_hybrid_odds, counts = memory_bank.retrieve(
            observed_lsr, available, backend,
            k_feat=self.k, k_label=self.k_label,
            mix=self.retrieval_mix, feat_temp=self.feat_temp, label_temp=self.label_temp,
            exclude_ids=exclude_ids,
        )
        with torch.no_grad():
            donor_own = backend.decode(backend.project(donor_lsr))

        shared = self.semantic(observed_lsr, available)
        cond_proto, proto_diff = self.conditional_prototypes(backend, shared, knn_hybrid_odds, available)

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
        return alpha, proto_diff, knn_hybrid_odds, counts

    def forward(self, backend, lsr, available, memory_bank, exclude_ids=None, return_details=False):
        alpha, proto_diff, knn_hybrid_odds, counts = self.generate_alpha(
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
            raw_branch_logits, raw_agg_logits, knn_hybrid_odds, available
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
