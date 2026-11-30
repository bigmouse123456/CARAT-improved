"""HyperDirectPaperAblation ('Full') with trainable deepcopied En/De (proj_* & de_proj_*)."""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F

from models.hyper_p1_paper_ablation import HyperDirectPaperAblation

NAMES = ('text', 'audio', 'visual')


class HyperDirectUnfreezeEnDe(HyperDirectPaperAblation):
    def __init__(self, backend, **kwargs):
        super().__init__(backend, arm='Full', **kwargs)
        model = backend.model
        # Deepcopy En/De so self.backend.model remains strictly untouched & EMA tracks En/De
        self.en_proj = nn.ModuleList(deepcopy(getattr(model, 'proj_' + m)) for m in NAMES)
        self.de_proj = nn.ModuleList(deepcopy(getattr(model, 'de_proj_' + m)) for m in NAMES)

    def _project(self, lsr):
        return torch.stack([proj(lsr[:, i]) for i, proj in enumerate(self.en_proj)], dim=1)

    def _decode(self, projected):
        return torch.stack([dec(projected[:, i]) for i, dec in enumerate(self.de_proj)], dim=1)

    def set_stage_trainable(self, stage2_active: bool):
        super().set_stage_trainable(stage2_active)
        for p in self.en_proj.parameters():
            p.requires_grad_(stage2_active)
        for p in self.de_proj.parameters():
            p.requires_grad_(stage2_active)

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
            priors.append(self.de_proj[m](selected))
        return torch.stack(priors, dim=1), torch.stack(diffs, dim=1)

    def generate_alpha(self, backend, lsr, available, memory_bank, exclude_ids=None):
        observed_lsr = lsr.detach().masked_fill(~available[..., None, None], 0.)
        # Gradients flow through self.en_proj & self.de_proj!
        own_obs = self._decode(self._project(observed_lsr))
        own_obs = own_obs.masked_fill(~available[..., None, None], 0.)

        donor_lsr, sim_stats, delta_odds, counts = memory_bank.retrieve(
            observed_lsr, available, backend,
            k=self.k, mix=self.retrieval_mix, temp=self.retrieval_temp,
            exclude_ids=exclude_ids,
        )
        donor_own = self._decode(self._project(donor_lsr))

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
