"""RNG-Locked 5-Arm Paper Ablation Suite for Finalized HyperDirect (`P1_unified_asym` under `U2`).

Arms (`VALID_ARMS`):
- `Full`: Complete finalized model (M1 Unified Top-16 Centered Retrieval + Asymmetric Beta-kNN Prior,
          M2 From-Scratch 64-d Orthogonal Missing-Conditioned Prototypes, M3 EMA Complete-TAV KD).
- `wo_M1_prior`: Removes ONLY the asymmetric Beta-kNN label prior (keeps centered Top-16 donor features).
- `wo_M1_all`: Removes the ENTIRE M1 memory bank retrieval & prior (no donor features, no label prior).
- `wo_M2_proto`: Replaces M2 from-scratch orthogonal prototypes with frozen C0 prototypes (no `pat_proto_delta`,
                 no `proto_div`).
- `wo_M3_kd`: Removes M3 EMA Complete-TAV self-distillation (`kd_logit_weight = 0.0`).
"""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from models.es_proto_bank_alpha import CompactSharedSemantic
from models.hyper_direct_alpha_v5b import PerLabelLinear
from models.hyper_direct_p1_unified_asym import AsymmetricPriorCalibrator
from models.hyper_direct_v5_scratch_proto import _init_orthogonal_protos

VALID_ARMS = ('Full', 'wo_M1_prior', 'wo_M1_all', 'wo_M2_proto', 'wo_M3_kd')


class HyperDirectPaperAblation(nn.Module):
    """Unified 5-arm ablation model with bit-identical RNG initialization on shared layers."""

    def __init__(self, backend, arm, hidden=256, width=64, labels=6,
                 k=16, retrieval_mix=0.5, retrieval_temp=0.08,
                 proto_temp=0.5, dual_donor_scale=0.35):
        super().__init__()
        assert arm in VALID_ARMS, f'Unknown arm: {arm}'
        self.arm = arm
        self.hidden, self.width, self.labels = hidden, width, labels
        self.k = k
        self.retrieval_mix = retrieval_mix
        self.retrieval_temp = retrieval_temp
        self.proto_temp = proto_temp
        self.dual_donor_scale = dual_donor_scale
        self.proto_dim = 64

        # Consume exact orthogonal init RNG draws for all arms so shared layers are bit-identical!
        init_scratch = _init_orthogonal_protos(3, labels, self.proto_dim)
        if arm == 'wo_M2_proto':
            c0_protos = backend.prototypes.detach().clone()
            self.register_buffer('init_ref_protos', c0_protos.clone())
            self.register_buffer('bank_protos', c0_protos.clone())
        else:
            self.register_buffer('init_ref_protos', init_scratch.clone())
            self.bank_protos = nn.Parameter(init_scratch.clone())
            self.pat_proto_delta = nn.Parameter(torch.zeros(8, 3, labels, 2, self.proto_dim))

        self.semantic = CompactSharedSemantic(hidden, labels, width)
        self.proto_queries = nn.ModuleList(nn.Linear(width, self.proto_dim, bias=False) for _ in range(3))

        if self.uses_prior():
            self.proto_pos_logit = nn.Parameter(torch.full((labels,), -1.8))
            self.proto_neg_logit = nn.Parameter(torch.full((labels,), -2.5))

        # Initialize donor_gate in same RNG order, only register when M1 retrieval is active
        donor_gate = nn.ModuleList(
            nn.Sequential(nn.Linear(width + 4, width // 2), nn.GELU(), nn.Linear(width // 2, 1))
            for _ in range(3)
        )
        for gate_net in donor_gate:
            nn.init.normal_(gate_net[-1].weight, std=0.02)
            nn.init.constant_(gate_net[-1].bias, -0.7)
        if self.uses_retrieval():
            self.donor_gate = donor_gate

        self.cross_base = nn.ModuleList(nn.Linear(hidden * 3, hidden) for _ in range(3))

        self.src_embed = nn.Linear(hidden, width)
        self.q_embed = nn.Linear(hidden, width)
        donor_embed = nn.Linear(hidden, width)
        if self.uses_retrieval():
            self.donor_embed = donor_embed
        self.modality_emb = nn.Parameter(torch.randn(3, width) * 0.02)
        donor_mod_emb = torch.randn(3, width) * 0.02
        if self.uses_retrieval():
            self.donor_mod_emb = nn.Parameter(donor_mod_emb)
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

        if self.uses_prior():
            self.rel_calibrator = AsymmetricPriorCalibrator(labels=labels)

        model = backend.model
        self.beta = deepcopy(nn.ModuleList([model.va2t, model.tv2a, model.ta2v]))
        self.clf_weights = nn.ParameterList(
            nn.Parameter(getattr(model, m + '_clf_weight').detach().clone())
            for m in ('text', 'audio', 'visual')
        )
        self.agg = deepcopy(model.agg)

    def uses_retrieval(self) -> bool:
        return self.arm != 'wo_M1_all'

    def uses_prior(self) -> bool:
        return self.arm not in ('wo_M1_prior', 'wo_M1_all')

    def has_trainable_protos(self) -> bool:
        return self.arm != 'wo_M2_proto'

    def set_stage_trainable(self, stage2_active: bool):
        if self.has_trainable_protos():
            self.bank_protos.requires_grad_(True)
            self.pat_proto_delta.requires_grad_(True)
        for p in self.beta.parameters():
            p.requires_grad_(stage2_active)
        for p in self.clf_weights:
            p.requires_grad_(stage2_active)
        for p in self.agg.parameters():
            p.requires_grad_(stage2_active)

    def prototype_regularization(self):
        if not self.has_trainable_protos():
            return self.modality_emb.sum() * 0.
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
        drift_l2 = float((self.bank_protos - self.init_ref_protos).norm(dim=-1).mean())
        pat_l2 = float(self.pat_proto_delta[1:7].norm(dim=-1).mean()) if self.has_trainable_protos() else 0.0
        centered = self.bank_protos - self.bank_protos.mean(dim=(1, 2), keepdim=True)
        pn_cos = float(F.cosine_similarity(centered[:, :, 0], centered[:, :, 1], dim=-1).mean())
        return dict(proto_drift_l2=round(drift_l2, 5), pat_delta_l2=round(pat_l2, 5), proto_centered_pn_cos=round(pn_cos, 4))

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
        if self.has_trainable_protos():
            pat_id = (available[:, 0].long() * 4 + available[:, 1].long() * 2 + available[:, 2].long())
            eff_protos = self.bank_protos.unsqueeze(0) + has_missing[:, None, None, None, None] * self.pat_proto_delta[pat_id]
        else:
            eff_protos = self.bank_protos.unsqueeze(0).expand(len(shared), -1, -1, -1, -1)
        norm_protos = F.normalize(eff_protos, dim=-1)

        if self.uses_prior():
            pos_d = F.relu(delta_odds)
            neg_d = F.relu(-delta_odds)
            knn_bias = 0.5 * has_missing[:, None] * (
                F.softplus(self.proto_pos_logit)[None, :] * pos_d
                - F.softplus(self.proto_neg_logit)[None, :] * neg_d
            )
        else:
            knn_bias = None

        priors, diffs = [], []
        for m, q_layer in enumerate(self.proto_queries):
            q = F.normalize(q_layer(shared), dim=-1)
            raw_logits = torch.einsum('bld,blsd->bls', q, norm_protos[:, m]) / self.proto_temp
            if knn_bias is not None:
                adj_logits = torch.stack((raw_logits[..., 0] + knn_bias, raw_logits[..., 1] - knn_bias), dim=-1)
            else:
                adj_logits = raw_logits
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

        if self.uses_retrieval():
            donor_lsr, sim_stats, delta_odds, counts = memory_bank.retrieve(
                observed_lsr, available, backend,
                k=self.k, mix=self.retrieval_mix, temp=self.retrieval_temp,
                exclude_ids=exclude_ids,
            )
            with torch.no_grad():
                donor_own = backend.decode(backend.project(donor_lsr))
            if not self.uses_prior():
                delta_odds = torch.zeros_like(delta_odds)
        else:
            donor_own = None
            sim_stats = None
            delta_odds = lsr.new_zeros((lsr.shape[0], self.labels))
            counts = torch.zeros((lsr.shape[0], 3), device=lsr.device)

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
            if self.uses_retrieval():
                gate_in = torch.cat((shared, sim_stats, avail_frac), dim=-1)
                g_donor = torch.sigmoid(self.donor_gate[m](gate_in)) * dual_scale
                miss_base = cond_proto[:, m] + g_donor * (donor_own[:, m] - cond_proto[:, m])
            else:
                miss_base = cond_proto[:, m]
            base_m = torch.where(is_vis[:, None, None], own_obs[:, m], miss_base)
            bases.append(base_m)

            q1 = self.q1_norm(self.q_embed(base_m) + self.target_emb[None, m:m + 1] + self.label_emb[None])
            pair_tokens, pair_valid = [], []
            for s in range(3):
                kv_s = vis_tokens[:, s]
                attn_s, _ = self.first_attn(q1, kv_s, kv_s, need_weights=False)
                pair_tokens.append(self.pair_norm(q1 + attn_s))
                pair_valid.append(available[:, s])

            if self.uses_retrieval():
                donor_kv = self.token_norm(
                    self.donor_embed(donor_own[:, m]) + self.donor_mod_emb[None, m:m + 1] + self.label_emb[None]
                )
                attn_d, _ = self.first_attn(q1, donor_kv, donor_kv, need_weights=False)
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

        if self.uses_prior():
            beta_logits, agg_logits = self.rel_calibrator(
                raw_branch_logits, raw_agg_logits, delta_odds, available
            )
        else:
            beta_logits = raw_branch_logits.amax(dim=-1)
            agg_logits = raw_agg_logits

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
            beta_repr=torch.cat((bt, ba, bv), dim=-1),
            proto_diff=proto_diff,
            beta_logits=beta_logits,
            agg_logits=agg_logits,
            alpha_logits=alpha_branch_logits,
            alpha_max_logits=alpha_max_logits,
            counts=counts,
        )
