"""Hyper-Modality Direct-Alpha v3: 3-Way Cross-Modal Base + Reliability Beta Pooling.

Builds directly on HyperDirectAlphaV2 with three targeted upgrades:
1. Compact label-shared 3-way cross-modal base `cross_base[m]: nn.Linear(768, 256)` taking
   `[base_T, base_V, base_A]` (initialized via train-only ridge alignment to ~54.1% valid TAV
   at Epoch 0) + per-label two-layer Hyper-Modality residual `W_m(R_m)`, eliminating the 64-dim
   cross-modal bandwidth bottleneck on TA/TV/AV without calling legacy alpha or overfitting.
2. Missing- & confidence-aware Reliability Beta Pooling + Missing-Pattern Logit Calibration:
   strictly identical to original CARAT `amax` + `agg` on complete TAV, while dynamically damping
   uncertain reconstructed branch spikes and calibrating decision thresholds per missing pattern.
3. Paired with tight 16-epoch two-stage Cosine annealing + post-warmup Polyak EMA weight averaging.
"""
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F

from models.es_proto_bank_alpha import CompactSharedSemantic, TrainingMemoryBank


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


class ReliabilityBetaCalibrator(nn.Module):
    """Missing-aware reliability branch pooling & pattern calibration (exact identity on TAV)."""

    def __init__(self, width=64, labels=6):
        super().__init__()
        in_dim = width + 6                                               # E_S (64) + sim_stats (3) + avail (3)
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

        # Blend gate between hard max and reliability-weighted branch pooling on incomplete inputs
        self.pool_gate_logit = nn.Parameter(torch.full((labels,), -1.6))  # ~0.17 initial soft blend
        # Pattern-specific per-label logit calibration for the 7 incomplete patterns (index 7 = TAV unused)
        self.beta_pat_bias = nn.Parameter(torch.zeros(8, labels))
        self.agg_pat_bias = nn.Parameter(torch.zeros(8, labels))

    def forward(self, raw_branch_logits, raw_agg_logits, shared, sim_stats, available):
        # raw_branch_logits: [B, L, 3] in (T, A, V) order; raw_agg_logits: [B, 3, L]
        has_missing = (~available.all(dim=1))                            # [B]
        if not bool(has_missing.any()):
            return raw_branch_logits.amax(dim=-1), raw_agg_logits

        avail_f = available.to(raw_branch_logits.dtype)                  # [B, 3]
        avail_exp = avail_f[:, None, :].expand(-1, shared.size(1), -1)   # [B, L, 3]
        ctx = torch.cat((shared, sim_stats, avail_exp), dim=-1)          # [B, L, W+6]

        miss_mask = has_missing.to(raw_branch_logits.dtype)              # [B]
        delta = self.branch_damp(ctx) * miss_mask[:, None, None]         # [B, L, 3]
        z_adj = raw_branch_logits + delta
        hard_max = z_adj.amax(dim=-1)                                    # [B, L]

        # Favor truly available branches in soft reliability pooling
        pool_logits = self.pool_attn(ctx) + 0.75 * avail_exp
        w_pool = F.softmax(pool_logits, dim=-1)                          # [B, L, 3]
        soft_pool = (w_pool * z_adj).sum(dim=-1)                         # [B, L]

        g_pool = torch.sigmoid(self.pool_gate_logit)[None, :]            # [1, L]
        pat_id = (available[:, 0].long() * 4 + available[:, 1].long() * 2 + available[:, 2].long())
        b_pat = self.beta_pat_bias[pat_id] * miss_mask[:, None]          # [B, L], strictly 0 on TAV
        a_pat = self.agg_pat_bias[pat_id][:, None, :] * miss_mask[:, None, None]

        beta_logits = hard_max + miss_mask[:, None] * g_pool * (soft_pool - hard_max) + b_pat
        agg_logits = raw_agg_logits + a_pat
        return beta_logits, agg_logits


class HyperDirectAlphaV3(nn.Module):
    """Hyper-Modality Direct-Alpha v3 + Reliability Beta Calibrator."""

    def __init__(self, backend, hidden=256, width=64, labels=6,
                 k=8, retrieval_mix=0.5, retrieval_temp=0.07, proto_temp=0.5,
                 dual_donor_scale=0.35):
        super().__init__()
        self.hidden, self.width, self.labels = hidden, width, labels
        self.k = k
        self.retrieval_mix = retrieval_mix
        self.retrieval_temp = retrieval_temp
        self.proto_temp = proto_temp
        self.dual_donor_scale = dual_donor_scale

        protos = backend.prototypes.detach().clone()                     # [3, 6, 2, proj_size]
        proj_size = protos.shape[-1]
        self.register_buffer('bank_protos', protos)

        # 1. Compact 64-dim shared semantic E_S from current sample's truly visible LSRs
        self.semantic = CompactSharedSemantic(hidden, labels, width)

        # 2. E_S-conditioned soft positive/negative prototype query heads
        self.proto_queries = nn.ModuleList(nn.Linear(width, proj_size, bias=False) for _ in range(3))

        # 3. Active similarity-confidence gate for Training Memory Bank donor target modality
        self.donor_gate = nn.ModuleList(
            nn.Sequential(nn.Linear(width + 4, width // 2), nn.GELU(), nn.Linear(width // 2, 1))
            for _ in range(3)
        )
        for gate_net in self.donor_gate:
            nn.init.normal_(gate_net[-1].weight, std=0.02)
            nn.init.constant_(gate_net[-1].bias, -0.7)

        # 4. Compact label-shared 3-way cross-modal linear base [base_T, base_V, base_A] -> 256
        #    Only 196K params/modality (matches CARAT MLLinear capacity without 4.7M overfitting!)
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

        # Per-label 64->256 Hyper-Modality residual W_m(R_m) (tiny nonzero init preserves ep0 alignment)
        self.hmg_outputs = nn.ModuleList(
            PerLabelLinear(labels, width, hidden, init_std=0.002) for _ in range(3)
        )

        # 6. Reliability-guided Beta calibrator (strictly zero-effect on complete TAV)
        self.rel_calibrator = ReliabilityBetaCalibrator(width=width, labels=labels)

        # 7. Retain CARAT's beta stage & classification heads (C0 init, jointly optimized in Stage 2)
        model = backend.model
        self.beta = deepcopy(nn.ModuleList([model.va2t, model.tv2a, model.ta2v]))  # T, A, V outputs
        self.clf_weights = nn.ParameterList(
            nn.Parameter(getattr(model, m + '_clf_weight').detach().clone())
            for m in ('text', 'audio', 'visual')
        )
        self.agg = deepcopy(model.agg)

    def set_downstream_trainable(self, trainable: bool):
        for p in self.beta.parameters():
            p.requires_grad_(trainable)
        for p in self.clf_weights:
            p.requires_grad_(trainable)
        for p in self.agg.parameters():
            p.requires_grad_(trainable)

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
        own_all = torch.cat(own_chunks, dim=0)                           # [N, 3, 6, 256]
        alpha_all = torch.cat(alpha_chunks, dim=0)                       # [N, 3, 6, 256]
        rows = own_all.shape[0] * self.labels
        x_tva = torch.cat((own_all[:, 0], own_all[:, 2], own_all[:, 1]), dim=-1).reshape(rows, self.hidden * 3)
        ones = torch.ones((rows, 1), dtype=own_all.dtype)
        xb = torch.cat((x_tva, ones), dim=-1)                            # [N*6, 769]
        reg = ridge * torch.eye(self.hidden * 3 + 1, dtype=own_all.dtype)
        reg[-1, -1] = 0.0
        xtx = xb.T @ xb / rows + reg
        for m in range(3):
            y = alpha_all[:, m].reshape(rows, self.hidden)
            sol = torch.linalg.solve(xtx, xb.T @ y / rows)               # [769, 256]
            self.cross_base[m].weight.copy_(sol[:-1].T.to(dev))
            self.cross_base[m].bias.copy_(sol[-1].to(dev))

    @torch.no_grad()
    def ema_update_prototypes(self, backend, lsr, available, labels, momentum=0.99):
        """Observed-only positive/negative prototype EMA update."""
        valid = available[:, :, None, None]
        polarity = torch.stack((labels > 0, labels == 0), dim=-1)[:, None]
        use = valid & polarity
        observed = lsr.masked_fill(~available[..., None, None], 0.)
        vectors = F.normalize(backend.project(observed), dim=-1)
        after = use.flip(0).cumsum(0).flip(0) - use.long()
        mom = self.bank_protos.new_tensor(momentum)
        weights = use.to(vectors.dtype) * (1. - mom) * mom.pow(after)
        self.bank_protos.mul_(mom.pow(use.sum(0))[..., None])
        self.bank_protos.add_(torch.einsum('bmls,bmld->mlsd', weights, vectors))

    def conditional_prototypes(self, backend, shared):
        """E_S-conditioned soft prototype lookup in decoded `own` space + pos/neg logit diff."""
        norm_protos = F.normalize(self.bank_protos, dim=-1)
        priors, diffs = [], []
        for m, q_layer in enumerate(self.proto_queries):
            q = F.normalize(q_layer(shared), dim=-1)
            logits = torch.einsum('bld,lsd->bls', q, norm_protos[m]) / self.proto_temp
            diffs.append(logits[..., 0] - logits[..., 1])
            weights = F.softmax(logits, dim=-1)
            selected = torch.einsum('bls,lsd->bld', weights, self.bank_protos[m])
            priors.append(backend.decoders[m](selected))
        return torch.stack(priors, dim=1), torch.stack(diffs, dim=1)

    def generate_alpha(self, backend, lsr, available, memory_bank, exclude_ids=None):
        """Directly generate all 3 label-wise alpha representations [B, 3, L, 256] without legacy alpha."""
        observed_lsr = lsr.detach().masked_fill(~available[..., None, None], 0.)
        with torch.no_grad():
            own_obs = backend.decode(backend.project(observed_lsr))
            own_obs = own_obs.masked_fill(~available[..., None, None], 0.)

        # 1. Shared semantic E_S & sample-conditioned positive/negative prototypes
        shared = self.semantic(observed_lsr, available)                  # [B, L, W]
        cond_proto, proto_diff = self.conditional_prototypes(backend, shared)

        # 2. Retrieve Top-K donor target LSRs from full Training Memory Bank & decode to `own` space
        donor_lsr, sim_stats, counts = memory_bank.retrieve(
            observed_lsr, available, backend,
            k=self.k, mix=self.retrieval_mix, temp=self.retrieval_temp, exclude_ids=exclude_ids
        )
        with torch.no_grad():
            donor_own = backend.decode(backend.project(donor_lsr))       # [B, 3, L, 256]

        # 3. Construct clean per-modality 256-dim base states [T, A, V]
        vis_tokens = self.token_norm(
            self.src_embed(own_obs) + self.modality_emb[None, :, None] + self.label_emb[None, None]
        )
        avail_frac = (available.to(lsr.dtype).sum(dim=1, keepdim=True) / 3.0)[:, :, None].expand(-1, self.labels, 1)
        is_dual_missing = ((~available).sum(dim=1) >= 2)
        dual_scale = torch.where(is_dual_missing, self.dual_donor_scale, 1.0)[:, None, None].to(lsr.dtype)

        bases = []
        r_list = []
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

        # 4. Combine 3-way 256-dim cross-modal base [T, V, A] + per-label Hyper-Modality residual W_m(R_m)
        base_tva = torch.cat((bases[0], bases[2], bases[1]), dim=-1)     # [B, L, 768]
        alphas = [
            self.cross_base[m](base_tva) + self.hmg_outputs[m](r_list[m])
            for m in range(3)
        ]
        alpha = torch.stack(alphas, dim=1)                               # [B, 3, L, 256]
        return alpha, proto_diff, shared, sim_stats, counts

    def forward(self, backend, lsr, available, memory_bank, exclude_ids=None, return_details=False):
        alpha, proto_diff, shared, sim_stats, counts = self.generate_alpha(
            backend, lsr, available, memory_bank, exclude_ids=exclude_ids
        )
        t_a, a_a, v_a = alpha.unbind(1)
        joined = torch.cat((t_a, v_a, a_a), dim=-1)                      # CARAT beta concatenates T, V, A
        bt = self.beta[0](joined)                                        # va2t -> text_beta
        ba = self.beta[1](joined)                                        # tv2a -> audio_beta
        bv = self.beta[2](joined)                                        # ta2v -> visual_beta

        raw_branch_logits = torch.stack([
            torch.einsum('bld,ld->bl', bt, self.clf_weights[0]),
            torch.einsum('bld,ld->bl', ba, self.clf_weights[1]),
            torch.einsum('bld,ld->bl', bv, self.clf_weights[2]),
        ], dim=-1)                                                       # [B, 6, 3] in (T, A, V)
        raw_agg_logits = self.agg(torch.stack((bt, bv, ba), dim=1).flatten(2))  # [B, 3, 6]

        beta_logits, agg_logits = self.rel_calibrator(
            raw_branch_logits, raw_agg_logits, shared, sim_stats, available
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
