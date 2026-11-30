"""Frozen-Frontend Deepened M1 (Learnable Reranker + Top-K Token Cross-Attention) & M3 (Projection-Head MI-CL + KD)."""
import math
import torch
from torch import nn
from torch.nn import functional as F

from models.hyper_direct_p1_unified_asym import UnifiedCenteredMemoryBank
from models.hyper_p1_paper_ablation import HyperDirectPaperAblation


class CandidateMemoryBank(UnifiedCenteredMemoryBank):
    """Extends UnifiedCenteredMemoryBank with pre-decoded own features and Top-C candidate retrieval."""

    def __init__(self, features, labels, backend, device, beta_prior_weight=0.25):
        super().__init__(features, labels, backend, device, beta_prior_weight=beta_prior_weight)
        with torch.no_grad():
            own_chunks = []
            for chunk in features.split(512):
                c = chunk.to(device)
                own_chunks.append(backend.decode(backend.project(c)).half().cpu())
            self.own_features = torch.cat(own_chunks, dim=0).to(device)  # [N, 3, 6, 256] fp16

    @torch.no_grad()
    def retrieve_candidates(self, lsr, available, backend, cand_k=64, mix=0.5, exclude_ids=None):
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

        k_eff = min(cand_k, self.size - (1 if exclude_ids is not None else 0))
        cand_sim, cand_idx = combined.topk(k_eff, dim=-1)  # [B, 6, C]
        return cand_sim, cand_idx


class HyperDirectDeepM1M3(HyperDirectPaperAblation):
    def __init__(self, backend, use_deep_m1=False, use_proj_micl=False, cand_k=64, **kwargs):
        super().__init__(backend, arm='Full', **kwargs)
        self.use_deep_m1 = use_deep_m1
        self.use_proj_micl = use_proj_micl
        self.cand_k = cand_k

        if self.use_deep_m1:
            # Residual learnable retrieval key/query projector per modality (zero-init last layer)
            self.ret_proj = nn.ModuleList()
            for _ in range(3):
                net = nn.Sequential(
                    nn.LayerNorm(self.hidden),
                    nn.Linear(self.hidden, self.hidden // 2),
                    nn.GELU(),
                    nn.Linear(self.hidden // 2, self.hidden),
                )
                nn.init.zeros_(net[-1].weight)
                nn.init.zeros_(net[-1].bias)
                self.ret_proj.append(net)
            self.ret_mix_logit = nn.Parameter(torch.tensor(0.0))
            self.donor_token_attn = nn.MultiheadAttention(self.width, 4, dropout=0., batch_first=True)
            self.donor_token_norm = nn.LayerNorm(self.width)

        if self.use_proj_micl:
            # Training-only projection head for MI-CL (zero inference overhead)
            self.micl_proj = nn.Sequential(
                nn.Linear(self.hidden * 3, self.hidden),
                nn.LayerNorm(self.hidden),
                nn.GELU(),
                nn.Linear(self.hidden, 128),
            )

    def _deep_retrieve(self, observed_lsr, available, backend, memory_bank, exclude_ids=None):
        B, _, L, D = observed_lsr.shape
        cand_sim, cand_idx = memory_bank.retrieve_candidates(
            observed_lsr, available, backend,
            cand_k=self.cand_k, mix=self.retrieval_mix, exclude_ids=exclude_ids,
        )  # [B, 6, C]
        C = cand_idx.shape[-1]

        # Differentiable reranking over Top-C candidates using residual modality projectors
        avail_f = available.to(observed_lsr.dtype)
        denom = avail_f.sum(dim=1, keepdim=True).clamp_min(1.0)  # [B, 1]
        learn_sim = observed_lsr.new_zeros((B, L, C))
        label_idx = torch.arange(L, device=observed_lsr.device)[None, :, None]  # [1, L, 1]

        for m in range(3):
            if bool(available[:, m].any()):
                q_raw = observed_lsr[:, m] - memory_bank.lsr_mu[:, m]  # [B, L, D]
                q_emb = F.normalize(q_raw + self.ret_proj[m](q_raw), dim=-1)  # [B, L, D]

                # Gather candidate LSR for modality m at each emotion slot: [B, L, C, D]
                k_raw = memory_bank.features[:, m][cand_idx, label_idx].float() - memory_bank.lsr_mu[:, m][:, :, None, :]
                k_emb = F.normalize(k_raw + self.ret_proj[m](k_raw), dim=-1)  # [B, L, C, D]

                sim_m = torch.einsum('bld,blcd->blc', q_emb, k_emb).clamp(-1., 1.)
                learn_sim = learn_sim + sim_m * avail_f[:, m, None, None]

        learn_sim = learn_sim / denom[:, :, None]
        mix_w = torch.sigmoid(self.ret_mix_logit)
        total_sim = (1.0 - mix_w) * cand_sim + mix_w * learn_sim

        k_eff = min(self.k, C)
        top_sim, sub_idx = total_sim.topk(k_eff, dim=-1)  # [B, L, K]
        top_idx = torch.gather(cand_idx, dim=-1, index=sub_idx)  # [B, L, K]
        w = F.softmax(top_sim / self.retrieval_temp, dim=-1)  # [B, L, K]

        # Gather pre-decoded own features for all K=16 neighbors: [B, 3, L, K, D]
        own_t = memory_bank.own_features.permute(0, 2, 1, 3)  # [N, L, 3, D]
        top_own_blkm = own_t[top_idx, label_idx].float()  # [B, L, K, 3, D]
        donor_own = torch.einsum('blk,blkmd->bmld', w, top_own_blkm)  # [B, 3, L, D]
        top16_own = top_own_blkm.permute(0, 3, 1, 2, 4).contiguous()  # [B, 3, L, K, D]

        # Differentiable Beta-Binomial label prior with same weights w
        m_prior = memory_bank.beta_prior_weight
        lbl_blk = memory_bank.train_labels[top_idx, label_idx]  # [B, L, K]
        emp_p = (w * lbl_blk).sum(dim=-1)  # [B, L]
        p_hat = ((emp_p + m_prior * memory_bank.base_rate[None, :]) / (1.0 + m_prior)).clamp(1e-4, 1.0 - 1e-4)
        delta_odds = (torch.logit(p_hat) - memory_bank.base_logit[None, :]).clamp(-4.0, 4.0)

        sim_top1 = top_sim[..., 0]
        sim_mean = (w * top_sim).sum(dim=-1)
        entropy = -(w * w.clamp_min(1e-8).log()).sum(dim=-1) / math.log(max(2, k_eff))
        sim_stats = torch.stack((sim_top1, sim_mean, 1.0 - entropy), dim=-1)
        counts = torch.full((B, 3), float(k_eff), device=observed_lsr.device)
        return donor_own, top16_own, sim_stats, delta_odds, counts

    def generate_alpha(self, backend, lsr, available, memory_bank, exclude_ids=None):
        if not self.use_deep_m1:
            return super().generate_alpha(backend, lsr, available, memory_bank, exclude_ids=exclude_ids)

        observed_lsr = lsr.detach().masked_fill(~available[..., None, None], 0.)
        with torch.no_grad():
            own_obs = backend.decode(backend.project(observed_lsr))
            own_obs = own_obs.masked_fill(~available[..., None, None], 0.)

        donor_own, top16_own, sim_stats, delta_odds, counts = self._deep_retrieve(
            observed_lsr, available, backend, memory_bank, exclude_ids=exclude_ids
        )

        shared = self.semantic(observed_lsr, available)
        cond_proto, proto_diff = self.conditional_prototypes(backend, shared, delta_odds, available)

        vis_tokens = self.token_norm(
            self.src_embed(own_obs) + self.modality_emb[None, :, None] + self.label_emb[None, None]
        )
        avail_frac = (available.to(lsr.dtype).sum(dim=1, keepdim=True) / 3.0)[:, :, None].expand(-1, self.labels, 1)
        is_dual_missing = ((~available).sum(dim=1) >= 2)
        dual_scale = torch.where(is_dual_missing, self.dual_donor_scale, 1.0)[:, None, None].to(lsr.dtype)

        B, L = lsr.shape[0], self.labels
        K = top16_own.shape[3]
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

            # Top-K Token Cross-Attention over all K=16 distinct neighbor tokens per (b, l)!
            kv_tok = self.donor_token_norm(
                self.donor_embed(top16_own[:, m])
                + self.donor_mod_emb[None, m:m + 1, None, :]
                + self.label_emb[None, :, None, :]
            )  # [B, L, K, width]
            q1_flat = q1.reshape(B * L, 1, self.width)
            kv_flat = kv_tok.reshape(B * L, K, self.width)
            attn_d, _ = self.donor_token_attn(q1_flat, kv_flat, kv_flat, need_weights=False)
            attn_d = attn_d.reshape(B, L, self.width)
            pair_tokens.append(self.pair_norm(q1 + attn_d))
            pair_valid.append(torch.ones_like(is_vis))

            evidence = torch.stack(pair_tokens, dim=1).flatten(1, 2)
            valid_k = torch.stack(pair_valid, dim=1)
            pad_mask_2 = (~valid_k[:, :, None]).expand(-1, -1, self.labels).flatten(1)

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
        beta_logits, agg_logits = self.rel_calibrator(raw_branch_logits, raw_agg_logits, delta_odds, available)
        final_prob = (torch.sigmoid(beta_logits) + torch.sigmoid(agg_logits).mean(dim=1)) / 2.
        if not return_details:
            return final_prob

        alpha_branch_logits = (
            torch.einsum('bld,ld->bl', t_a, self.clf_weights[0]),
            torch.einsum('bld,ld->bl', a_a, self.clf_weights[1]),
            torch.einsum('bld,ld->bl', v_a, self.clf_weights[2]),
        )
        alpha_max_logits = torch.stack(alpha_branch_logits, dim=-1).amax(dim=-1)
        beta_repr = torch.cat((bt, ba, bv), dim=-1)
        out = dict(
            final=final_prob,
            alpha=alpha,
            beta_repr=beta_repr,
            proto_diff=proto_diff,
            beta_logits=beta_logits,
            agg_logits=agg_logits,
            alpha_logits=alpha_branch_logits,
            alpha_max_logits=alpha_max_logits,
            counts=counts,
        )
        if self.use_proj_micl:
            out['micl_z'] = self.micl_proj(beta_repr)
        return out
