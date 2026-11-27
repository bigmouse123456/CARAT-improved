"""Hyper-Modality Direct-Alpha v5a: End-to-End Trainable Missing-Adaptive Prototypes & Positive Bayes Prior.

Upgrades HyperDirectAlphaV3Plus (`53.853%` mixed_missing / `52.301%` fixed AV) to resolve two bottlenecks:
1. End-to-End Trainable Missing-Adaptive Prototypes (`bank_protos` + `pat_proto_delta` as `nn.Parameter`):
   - Replaces ineffective 0.99-EMA frozen buffer with end-to-end learnable emotion prototypes initialized
     from C0 (`Stage 1` frozen during warmup, `Stage 2` unfrozen with 10x smaller `proto_lr = 1.5e-5`,
     `weight_decay = 0.0`, dedicated `grad_clip = 0.5`, and smooth Polyak model-EMA averaging).
   - Adds zero-initialized missing-pattern prototype residual `pat_proto_delta[8, 3, 6, 2, D]` so
     `AV-only`, `TA-only`, `A-only`, etc. adapt distinct partial-context emotion anchors.
   - Includes centered off-diagonal diversity & pos/neg polarity margin regularization to prevent collapse.
2. Strictly Non-Negative Bayes kNN Support (`F.relu(knn_log_odds)`):
   - Boosts missing-modality recall & precision when Top-32 training neighbors show above-prior emotion
     density, while never applying negative log-odds penalties to sparse tail emotions (`Fear`, `Disgust`).
"""
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from models.es_proto_bank_alpha import CompactSharedSemantic


class CenteredPositivePriorMemoryBank:
    """Train-mean-centered memory bank with Top-8 crisp donors & Top-32 positive-only Bayes label support."""

    def __init__(self, features, labels, backend, device):
        self.device = device
        self.size, _, self.labels, self.hidden = features.shape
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
    def retrieve(self, lsr, available, backend, k_feat=8, k_label=32,
                 mix=0.5, feat_temp=0.07, label_temp=0.12, laplace_pseudo=2.0, exclude_ids=None):
        """Retrieve Top-8 crisp feature donors + Top-32 strictly positive Bayes label support (`>= 0`)."""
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
        k_lbl_eff = min(max(k_label, k_feat), max_avail)
        k_ft_eff = min(k_feat, k_lbl_eff)

        top_sim_all, top_idx_all = combined.topk(k_lbl_eff, dim=-1)

        # Scale 1: Sharp Top-8 feature donor pooling
        sim_ft = top_sim_all[..., :k_ft_eff]
        idx_ft = top_idx_all[..., :k_ft_eff]
        w_ft = F.softmax(sim_ft / feat_temp, dim=-1)
        pooled = []
        for l in range(self.labels):
            feat_l = self.features[:, :, l, :]
            gathered_l = feat_l[idx_ft[:, l]].float()
            pooled.append(torch.einsum('bk,bkmd->bmd', w_ft[:, l], gathered_l))
        donor_targets = torch.stack(pooled, dim=2)

        max_s = sim_ft[..., 0]
        mean_s = sim_ft.mean(dim=-1)
        sim_stats = torch.stack((max_s, mean_s, max_s - mean_s), dim=-1)

        # Scale 2: Strictly non-negative Bayes label support F.relu(logit(p_knn) - logit(base_rate))
        w_lbl = F.softmax(top_sim_all / label_temp, dim=-1)
        nbr_y = torch.stack(
            [self.train_labels[:, l][top_idx_all[:, l]] for l in range(self.labels)],
            dim=1
        )
        p_knn = (w_lbl * nbr_y).sum(dim=-1)
        n_eff = float(k_lbl_eff)
        p_shrunk = (n_eff * p_knn + laplace_pseudo * self.base_rate[None, :]) / (n_eff + laplace_pseudo)
        p_shrunk = p_shrunk.clamp(1e-4, 1.0 - 1e-4)
        knn_pos_odds = F.relu(torch.logit(p_shrunk) - self.base_logit[None, :]).clamp(max=2.2)

        counts = torch.where(
            available,
            torch.zeros_like(available, dtype=torch.long),
            torch.full_like(available, k_ft_eff, dtype=torch.long),
        )
        return donor_targets, sim_stats, knn_pos_odds, counts


class PerLabelLinear(nn.Module):
    """Independent linear projection per emotion label [..., L, in_dim] -> [..., L, out_dim]."""

    def __init__(self, num_labels, in_features, out_features, init_std=None):
        super().__init__()
        self.num_labels = num_labels
        self.weight = nn.Parameter(torch.empty(num_labels, in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(num_labels, out_features))
        if init_std is not None:
            nn.init.normal_(self.weight, std=init_std)
        else:
            bound = 1.0 / math.sqrt(in_features)
            nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x):
        return torch.einsum('...li,lio->...lo', x, self.weight) + self.bias


class ReliabilityPositivePriorCalibrator(nn.Module):
    """Missing-aware reliability branch pooling + positive Bayes kNN support (exact identity on TAV)."""

    def __init__(self, width=64, labels=6):
        super().__init__()
        in_dim = width + 7                                               # E_S (64) + sim_stats (3) + avail (3) + knn_pos (1)
        self.branch_damp = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.GELU(),
            nn.Linear(32, 3),
        )
        nn.init.normal_(self.branch_damp[-1].weight, std=0.01)
        nn.init.zeros_(self.branch_damp[-1].bias)

        self.pool_attn = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.GELU(),
            nn.Linear(32, 3),
        )
        nn.init.normal_(self.pool_attn[-1].weight, std=0.01)
        nn.init.zeros_(self.pool_attn[-1].bias)

        self.pool_gate_logit = nn.Parameter(torch.full((labels,), -1.6))
        self.knn_beta_logit = nn.Parameter(torch.full((labels,), -2.2))   # softplus(-2.2) ~ 0.105 positive boost
        self.knn_agg_logit = nn.Parameter(torch.full((labels,), -2.5))    # softplus(-2.5) ~ 0.079 positive boost
        self.beta_pat_bias = nn.Parameter(torch.zeros(8, labels))
        self.agg_pat_bias = nn.Parameter(torch.zeros(8, labels))

    def forward(self, raw_branch_logits, raw_agg_logits, shared, sim_stats, knn_pos_odds, available):
        has_missing = (~available.all(dim=1))
        if not bool(has_missing.any()):
            return raw_branch_logits.amax(dim=-1), raw_agg_logits

        avail_f = available.to(raw_branch_logits.dtype)
        avail_exp = avail_f[:, None, :].expand(-1, shared.size(1), -1)
        ctx = torch.cat((shared, sim_stats, avail_exp, knn_pos_odds.unsqueeze(-1)), dim=-1)

        miss_mask = has_missing.to(raw_branch_logits.dtype)
        miss_frac = (1.0 - avail_f.mean(dim=1, keepdim=True)) * miss_mask[:, None]

        delta = self.branch_damp(ctx) * miss_mask[:, None, None]
        z_adj = raw_branch_logits + delta
        hard_max = z_adj.amax(dim=-1)

        pool_logits = self.pool_attn(ctx) + 0.75 * avail_exp
        w_pool = F.softmax(pool_logits, dim=-1)
        soft_pool = (w_pool * z_adj).sum(dim=-1)

        g_pool = torch.sigmoid(self.pool_gate_logit)[None, :]
        w_knn_b = F.softplus(self.knn_beta_logit)[None, :]
        w_knn_a = F.softplus(self.knn_agg_logit)[None, :]

        pat_id = (available[:, 0].long() * 4 + available[:, 1].long() * 2 + available[:, 2].long())
        b_pat = self.beta_pat_bias[pat_id] * miss_mask[:, None]
        a_pat = self.agg_pat_bias[pat_id][:, None, :] * miss_mask[:, None, None]

        # Strictly >= 0 boost when Top-32 neighbors support the emotion; never penalizes sparse tail classes!
        knn_b_boost = (1.5 * miss_frac) * w_knn_b * knn_pos_odds
        knn_a_boost = ((1.5 * miss_frac) * w_knn_a * knn_pos_odds)[:, None, :]

        beta_logits = hard_max + miss_mask[:, None] * g_pool * (soft_pool - hard_max) + b_pat + knn_b_boost
        agg_logits = raw_agg_logits + a_pat + knn_a_boost
        return beta_logits, agg_logits


class HyperDirectAlphaV5a(nn.Module):
    """Hyper-Modality Direct-Alpha v5a with End-to-End Trainable Missing-Adaptive Prototypes."""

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

        protos = backend.prototypes.detach().clone()                     # [3, 6, 2, proj_size]
        proj_size = protos.shape[-1]
        # Reference C0 anchor buffer (for drift diagnostics & polarity margin reference)
        self.register_buffer('init_c0_protos', protos.clone())
        with torch.no_grad():
            p_center = protos - protos.mean(dim=(1, 2), keepdim=True)
            init_pn_cos = F.cosine_similarity(p_center[:, :, 0], p_center[:, :, 1], dim=-1)  # [3, 6]
        self.register_buffer('init_pn_cos', init_pn_cos)

        # UPGRADE 1: End-to-end trainable base prototypes + missing-pattern conditioned prototype offsets!
        self.bank_protos = nn.Parameter(protos.clone())                  # [3, 6, 2, proj_size]
        self.pat_proto_delta = nn.Parameter(torch.zeros(8, 3, labels, 2, proj_size))

        # 1. Compact 64-dim shared semantic E_S from visible LSRs
        self.semantic = CompactSharedSemantic(hidden, labels, width)

        # 2. E_S + positive-kNN conditioned soft positive/negative prototype query heads
        self.proto_queries = nn.ModuleList(nn.Linear(width, proj_size, bias=False) for _ in range(3))
        self.proto_knn_logit = nn.Parameter(torch.full((labels,), -1.8))

        # 3. Active similarity-confidence gate for Training Memory Bank donor target modality
        self.donor_gate = nn.ModuleList(
            nn.Sequential(nn.Linear(width + 4, width // 2), nn.GELU(), nn.Linear(width // 2, 1))
            for _ in range(3)
        )
        for gate_net in self.donor_gate:
            nn.init.normal_(gate_net[-1].weight, std=0.02)
            nn.init.constant_(gate_net[-1].bias, -0.7)

        # 4. Compact label-shared 3-way cross-modal linear base [base_T, base_V, base_A] -> 256
        self.cross_base = nn.ModuleList(nn.Linear(hidden * 3, hidden) for _ in range(3))

        # 5. Two-level Hyper-Modality Cross-Attention (Level 1: source->target; Level 2: E_S gather)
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

        # 6. Reliability & Positive Bayes kNN Prior Calibrator (strictly identity on complete TAV)
        self.rel_calibrator = ReliabilityPositivePriorCalibrator(width=width, labels=labels)

        # 7. Retain CARAT's beta stage & classification heads (C0 init, jointly optimized in Stage 2)
        model = backend.model
        self.beta = deepcopy(nn.ModuleList([model.va2t, model.tv2a, model.ta2v]))
        self.clf_weights = nn.ParameterList(
            nn.Parameter(getattr(model, m + '_clf_weight').detach().clone())
            for m in ('text', 'audio', 'visual')
        )
        self.agg = deepcopy(model.agg)

    def set_stage_trainable(self, stage2_active: bool):
        """Stage 1 freezes prototypes & downstream beta/heads; Stage 2 unfreezes both for joint adaptation."""
        self.bank_protos.requires_grad_(stage2_active)
        self.pat_proto_delta.requires_grad_(stage2_active)
        for p in self.beta.parameters():
            p.requires_grad_(stage2_active)
        for p in self.clf_weights:
            p.requires_grad_(stage2_active)
        for p in self.agg.parameters():
            p.requires_grad_(stage2_active)

    def prototype_regularization(self):
        """Manifold-preserving prototype diversity + pos/neg polarity margin regularizer."""
        # Center per modality before measuring 12-anchor cosine diversity (avoids fighting C0 cone mean!)
        centered = self.bank_protos - self.bank_protos.mean(dim=(1, 2), keepdim=True)  # [3, 6, 2, D]
        norm_c = F.normalize(centered.reshape(3, 12, -1), dim=-1)                     # [3, 12, D]
        sim_mat = torch.bmm(norm_c, norm_c.transpose(1, 2))                           # [3, 12, 12]
        off_mask = ~torch.eye(12, dtype=torch.bool, device=sim_mat.device)
        div_loss = sim_mat[:, off_mask].abs().mean()

        # Prevent pos/neg prototypes of the same emotion from collapsing closer than C0 init
        cur_pn_cos = F.cosine_similarity(centered[:, :, 0], centered[:, :, 1], dim=-1)
        polarity_loss = F.relu(cur_pn_cos - (self.init_pn_cos + 0.02)).mean()

        # Keep pattern-specific offsets compact
        pat_reg = 0.5 * self.pat_proto_delta.square().mean()
        return div_loss + polarity_loss + pat_reg

    @torch.no_grad()
    def prototype_diagnostics(self):
        drift_l2 = float((self.bank_protos - self.init_c0_protos).norm(dim=-1).mean())
        pat_l2 = float(self.pat_proto_delta[1:7].norm(dim=-1).mean())
        centered = self.bank_protos - self.bank_protos.mean(dim=(1, 2), keepdim=True)
        pn_cos = float(F.cosine_similarity(centered[:, :, 0], centered[:, :, 1], dim=-1).mean())
        return dict(proto_drift_l2=round(drift_l2, 5), pat_delta_l2=round(pat_l2, 5), proto_centered_pn_cos=round(pn_cos, 4))

    @torch.no_grad()
    def align_cross_base_from_train(self, backend, train_features, ridge=1e-2):
        """Initialize compact 768->256 `cross_base[m]` (`[own_T, own_V, own_A] -> clean_alpha_m`) on TRAIN split ONLY."""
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

    def conditional_prototypes(self, backend, shared, knn_pos_odds, available):
        """Missing-pattern-conditioned & trainable prototype lookup (used ONLY on missing modalities!)."""
        has_missing = (~available.all(dim=1)).to(shared.dtype)           # [B], 0 on complete TAV
        pat_id = (available[:, 0].long() * 4 + available[:, 1].long() * 2 + available[:, 2].long())
        # Effective per-sample prototypes: [B, 3, L, 2, D]
        eff_protos = self.bank_protos.unsqueeze(0) + has_missing[:, None, None, None, None] * self.pat_proto_delta[pat_id]
        norm_protos = F.normalize(eff_protos, dim=-1)

        knn_scale = F.softplus(self.proto_knn_logit)[None, :]            # [1, L]
        knn_boost = 0.5 * knn_scale * knn_pos_odds                       # [B, L] >= 0
        priors, diffs = [], []
        for m, q_layer in enumerate(self.proto_queries):
            q = F.normalize(q_layer(shared), dim=-1)                     # [B, L, D]
            raw_logits = torch.einsum('bld,blsd->bls', q, norm_protos[:, m]) / self.proto_temp
            adj_logits = torch.stack((raw_logits[..., 0] + knn_boost, raw_logits[..., 1] - knn_boost), dim=-1)
            diffs.append(adj_logits[..., 0] - adj_logits[..., 1])
            weights = F.softmax(adj_logits, dim=-1)
            selected = torch.einsum('bls,blsd->bld', weights, eff_protos[:, m])
            priors.append(backend.decoders[m](selected))                 # Gradient flows cleanly to eff_protos!
        return torch.stack(priors, dim=1), torch.stack(diffs, dim=1)

    def generate_alpha(self, backend, lsr, available, memory_bank, exclude_ids=None):
        """Directly generate all 3 label-wise alpha representations [B, 3, L, 256] without legacy alpha."""
        observed_lsr = lsr.detach().masked_fill(~available[..., None, None], 0.)
        with torch.no_grad():
            own_obs = backend.decode(backend.project(observed_lsr))
            own_obs = own_obs.masked_fill(~available[..., None, None], 0.)

        donor_lsr, sim_stats, knn_pos_odds, counts = memory_bank.retrieve(
            observed_lsr, available, backend,
            k_feat=self.k, k_label=self.k_label, mix=self.retrieval_mix,
            feat_temp=self.feat_temp, label_temp=self.label_temp, exclude_ids=exclude_ids,
        )
        with torch.no_grad():
            donor_own = backend.decode(backend.project(donor_lsr))

        shared = self.semantic(observed_lsr, available)
        cond_proto, proto_diff = self.conditional_prototypes(backend, shared, knn_pos_odds, available)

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
        return alpha, proto_diff, shared, sim_stats, knn_pos_odds, counts

    def forward(self, backend, lsr, available, memory_bank, exclude_ids=None, return_details=False):
        alpha, proto_diff, shared, sim_stats, knn_pos_odds, counts = self.generate_alpha(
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
            raw_branch_logits, raw_agg_logits, shared, sim_stats, knn_pos_odds, available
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
