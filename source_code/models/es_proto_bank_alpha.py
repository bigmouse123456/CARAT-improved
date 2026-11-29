"""ES-conditioned prototype & training memory-bank donor target reconstructor (v2).

Upgrades over ESProtoBank v1 based on 3-seed diagnostics:
1. Breaks the 0x0 saddle point: keeps `own_gate=0` & `pad_gate=0` for exact C0 Epoch-0
   equivalence and TAV lock, while giving `lsr_heads` (std=0.01) and `donor_gate`
   (std=0.02, bias=-0.7, 3 similarity stats) immediate nonzero gradients from Step 1.
2. Direct emotion-polarity prototype supervision (`proto_diff` BCE on missing slots)
   so E_S explicitly learns to select positive vs. negative prototypes for rare & common labels.
3. Unattenuated auxiliary alpha/beta reconstruction pass (`aux_beta_logits`, `aux_agg_logits`,
   `aux_alpha_logits`) so internal modules align to frozen alpha/beta decision boundaries
   during 2-epoch warmup BEFORE `own_gate` / `pad_gate` open (eliminating the cold-start valley).
4. Conservative dual-missing `own_gate` ceiling (`dual_own_max=0.08`) to protect single-modality
   Audio (`A`-only) Macro-F1 while allowing full single-missing (`AV`/`TA`/`TV`) cleanup.
"""
import torch
from torch import nn
from torch.nn import functional as F


class TrainingMemoryBank:
    """Fixed inductive memory bank built solely from training-split observed LSRs."""

    def __init__(self, features, backend, device):
        self.device = device
        self.size, _, self.labels, self.hidden = features.shape
        self.features = features.to(device=device, dtype=torch.float16)
        global_keys, label_keys = [], []
        with torch.no_grad():
            for chunk in features.split(512):
                chunk = chunk.to(device)
                projected = F.normalize(backend.project(chunk), dim=-1)  # [b, 3, 6, 64]
                label_keys.append(projected.to(torch.float16))
                global_keys.append(F.normalize(projected.flatten(2), dim=-1).to(torch.float16))
        self.label_keys = torch.cat(label_keys, dim=0)    # [N, 3, 6, 64]
        self.global_keys = torch.cat(global_keys, dim=0)  # [N, 3, 384]

    @torch.no_grad()
    def retrieve(self, lsr, available, backend, k=8, mix=0.5, temp=0.07, exclude_ids=None):
        """Retrieve Top-K training donors using ONLY query's visible modalities."""
        batch = lsr.shape[0]
        observed = lsr.masked_fill(~available[..., None, None], 0.)
        q_proj = F.normalize(backend.project(observed), dim=-1)         # [B, 3, 6, 64]
        q_global = F.normalize(q_proj.flatten(2), dim=-1)               # [B, 3, 384]

        avail_f = available.to(lsr.dtype)
        denom = avail_f.sum(dim=1, keepdim=True).clamp_min(1.)          # [B, 1]

        g_sim = lsr.new_zeros((batch, self.size))
        for m in range(3):
            if bool(available[:, m].any()):
                sim_m = (q_global[:, m] @ self.global_keys[:, m].float().T).clamp(-1., 1.)
                g_sim = g_sim + sim_m * avail_f[:, m:m + 1]
        g_sim = g_sim / denom

        l_sim = lsr.new_zeros((batch, self.labels, self.size))
        for m in range(3):
            if bool(available[:, m].any()):
                sim_ml = torch.einsum('bld,nld->bln', q_proj[:, m], self.label_keys[:, m].float()).clamp(-1., 1.)
                l_sim = l_sim + sim_ml * avail_f[:, m, None, None]
        l_sim = l_sim / denom[:, :, None]

        combined = (1. - mix) * g_sim[:, None, :] + mix * l_sim          # [B, L, N]
        if exclude_ids is not None:
            row = torch.arange(batch, device=lsr.device)
            combined[row, :, exclude_ids.to(lsr.device)] = -torch.inf

        k_eff = min(k, self.size - (1 if exclude_ids is not None else 0))
        top_sim, top_idx = combined.topk(k_eff, dim=-1)                  # [B, L, K]
        weights = F.softmax(top_sim / temp, dim=-1)                      # [B, L, K]

        pooled = []
        for l in range(self.labels):
            feat_l = self.features[:, :, l, :]                           # [N, 3, 256] fp16
            gathered_l = feat_l[top_idx[:, l]].float()                   # [B, K, 3, 256]
            pooled.append(torch.einsum('bk,bkmd->bmd', weights[:, l], gathered_l))
        donor_targets = torch.stack(pooled, dim=2)                       # [B, 3, L, 256]
        max_s = top_sim[..., 0]
        mean_s = top_sim.mean(dim=-1)
        sim_stats = torch.stack((max_s, mean_s, max_s - mean_s), dim=-1)  # [B, L, 3]
        counts = torch.where(available, torch.zeros_like(available, dtype=torch.long),
                             torch.full_like(available, k_eff, dtype=torch.long))
        return donor_targets, sim_stats, counts


class CompactSharedSemantic(nn.Module):
    """Compact 64-dim label-shared semantic extractor E_S."""

    def __init__(self, hidden_size=256, num_labels=6, width=64, heads=4):
        super().__init__()
        self.hidden_size, self.num_labels, self.width = hidden_size, num_labels, width
        self.input_maps = nn.ModuleList(nn.Linear(hidden_size, width) for _ in range(3))
        self.modality_embedding = nn.Parameter(torch.randn(3, width) * 0.02)
        self.label_embedding = nn.Parameter(torch.randn(num_labels, width) * 0.02)
        self.prompts = nn.Parameter(torch.randn(num_labels, width) * 0.02)
        self.token_norm = nn.LayerNorm(width)
        self.query_norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(width, heads, dropout=0., batch_first=True)
        self.cross_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )
        self.self_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, heads, dropout=0., batch_first=True)
        self.out_norm = nn.LayerNorm(width)

    def forward(self, observed_lsr, available):
        tokens = torch.stack([layer(observed_lsr[:, m]) for m, layer in enumerate(self.input_maps)], dim=1)
        tokens = tokens + self.modality_embedding[None, :, None] + self.label_embedding[None, None]
        tokens = self.token_norm(tokens.flatten(1, 2))
        padding = (~available[:, :, None]).expand(-1, -1, self.num_labels).flatten(1)
        queries = self.prompts[None].expand(len(observed_lsr), -1, -1)
        update, _ = self.cross_attention(
            self.query_norm(queries), tokens, tokens, key_padding_mask=padding, need_weights=False
        )
        shared = queries + update
        shared = shared + self.feed_forward(self.cross_norm(shared))
        normed = self.self_norm(shared)
        update, _ = self.self_attention(normed, normed, normed, need_weights=False)
        return self.out_norm(shared + update)


class ESProtoBankAlpha(nn.Module):
    """Reconstructs missing modality LSRs via E_S prototypes + Training Memory Bank donors."""

    def __init__(self, backend, hidden=256, width=64, labels=6,
                 k=8, retrieval_mix=0.5, retrieval_temp=0.07, proto_temp=0.5,
                 dual_own_max=0.08):
        super().__init__()
        self.hidden, self.width, self.labels = hidden, width, labels
        self.k = k
        self.retrieval_mix = retrieval_mix
        self.retrieval_temp = retrieval_temp
        self.proto_temp = proto_temp
        self.dual_own_max = dual_own_max

        protos = backend.prototypes.detach().clone()                     # [3, 6, 2, proj_size]
        proj_size = protos.shape[-1]
        self.register_buffer('bank_protos', protos)
        self.register_buffer('norm_protos', F.normalize(protos, dim=-1))

        # 1. Compact E_S from visible modalities only
        self.semantic = CompactSharedSemantic(hidden, labels, width)

        # 2. E_S-conditioned soft prototype query heads
        self.proto_queries = nn.ModuleList(nn.Linear(width, proj_size, bias=False) for _ in range(3))

        # 3. Cross-modal self-evidence cross-attention
        self.embed = nn.Linear(hidden, width)
        self.proto_embed = nn.Linear(hidden, width)
        self.modality_emb = nn.Parameter(torch.randn(3, width) * 0.02)
        self.target_emb = nn.Parameter(torch.randn(3, width) * 0.02)
        self.label_emb = nn.Parameter(torch.randn(labels, width) * 0.02)
        self.q_norm = nn.LayerNorm(width)
        self.kv_norm = nn.LayerNorm(width)
        self.cross_attn = nn.MultiheadAttention(width, 4, dropout=0., batch_first=True)
        self.res_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.ffn_norm = nn.LayerNorm(width)

        # 4. Active similarity-driven confidence gate (nonzero init avoids dead first layer)
        self.donor_gate = nn.ModuleList(
            nn.Sequential(nn.Linear(width + 3, width // 2), nn.GELU(), nn.Linear(width // 2, 1))
            for _ in range(3)
        )
        for gate_net in self.donor_gate:
            nn.init.normal_(gate_net[-1].weight, std=0.02)
            nn.init.constant_(gate_net[-1].bias, -0.7)                   # ~0.33 initial donor blend

        # 5. Small nonzero init on residual heads so cross_attn & ffn learn from Step 1
        #    (Exact C0 init is still strictly guaranteed by own_gate=0 and pad_gate=0)
        self.lsr_heads = nn.ModuleList(nn.Linear(width, hidden) for _ in range(3))
        for head in self.lsr_heads:
            nn.init.normal_(head.weight, std=0.01)
            nn.init.zeros_(head.bias)

        # 6. Severity-aware missing-only gates (0 at init -> exact C0 epoch-0 anchor)
        self.own_gate = nn.Parameter(torch.zeros(2, 3, labels))
        self.pad_gate = nn.Parameter(torch.zeros(2, 3, labels))

    @torch.no_grad()
    def project_gates(self):
        self.own_gate.data[0].clamp_(0., 1.)
        self.own_gate.data[1].clamp_(0., self.dual_own_max)
        self.pad_gate.clamp_(0., 1.)

    def conditional_prototypes(self, backend, shared):
        """Query positive/negative prototypes using E_S (returns priors and pos-neg logit diff)."""
        priors, diffs = [], []
        for m, q_layer in enumerate(self.proto_queries):
            q = F.normalize(q_layer(shared), dim=-1)                     # [B, L, proj]
            logits = torch.einsum('bld,lsd->bls', q, self.norm_protos[m]) / self.proto_temp
            diffs.append(logits[..., 0] - logits[..., 1])                # [B, L]
            weights = F.softmax(logits, dim=-1)                          # [B, L, 2]
            selected = torch.einsum('bls,lsd->bld', weights, self.bank_protos[m])
            priors.append(backend.decoders[m](selected))                 # [B, L, 256]
        return torch.stack(priors, dim=1), torch.stack(diffs, dim=1)     # [B, 3, L, 256], [B, 3, L]

    def reconstruct_missing(self, backend, lsr, available, memory_bank, exclude_ids=None):
        """Generate candidate LSR reconstructions [B, 3, L, 256] using ONLY visible modalities."""
        observed = lsr.detach().masked_fill(~available[..., None, None], 0.)
        shared = self.semantic(observed, available)                      # [B, L, W]
        cond_proto, proto_diff = self.conditional_prototypes(backend, shared)

        donor_targets, sim_stats, counts = memory_bank.retrieve(
            observed, available, backend,
            k=self.k, mix=self.retrieval_mix, temp=self.retrieval_temp, exclude_ids=exclude_ids
        )

        kv = self.embed(observed) + self.modality_emb[None, :, None] + self.label_emb[None, None]
        kv = self.kv_norm(kv.flatten(1, 2))
        kv_pad_mask = (~available[:, :, None]).expand(-1, -1, self.labels).flatten(1)

        recon_list = []
        for m in range(3):
            q = self.q_norm(
                self.proto_embed(cond_proto[:, m]) + shared + self.target_emb[None, m:m + 1] + self.label_emb[None]
            )
            attn_out, _ = self.cross_attn(q, kv, kv, key_padding_mask=kv_pad_mask, need_weights=False)
            h = self.res_norm(q + attn_out)
            h = self.ffn_norm(h + self.ffn(h))
            delta = self.lsr_heads[m](h)                                 # [B, L, 256]

            g_donor = torch.sigmoid(self.donor_gate[m](torch.cat((shared, sim_stats), dim=-1)))
            base_m = cond_proto[:, m] + g_donor * (donor_targets[:, m] - cond_proto[:, m])
            recon_list.append(base_m + delta)

        recon_missing = torch.stack(recon_list, dim=1)                   # [B, 3, L, 256]
        return recon_missing, cond_proto, proto_diff, counts

    @staticmethod
    def _score_alpha_beta(model, alpha):
        t_a, a_a, v_a = alpha
        merged = torch.cat((t_a, v_a, a_a), dim=-1)
        bt, bv, ba = model.va2t(merged), model.ta2v(merged), model.tv2a(merged)
        beta_branch_logits = torch.stack([
            torch.einsum('bld,ld->bl', bt, model.text_clf_weight),
            torch.einsum('bld,ld->bl', bv, model.visual_clf_weight),
            torch.einsum('bld,ld->bl', ba, model.audio_clf_weight),
        ], dim=-1)
        beta_logits = model.max_pool(beta_branch_logits).squeeze(-1)
        agg_logits = model.agg(torch.stack((bt, bv, ba), dim=1).flatten(2))
        final_prob = (model.sigmoid(beta_logits) + model.sigmoid(agg_logits).mean(dim=1)) / 2.
        alpha_logits = (
            torch.einsum('bld,ld->bl', t_a, model.text_clf_weight),
            torch.einsum('bld,ld->bl', a_a, model.audio_clf_weight),
            torch.einsum('bld,ld->bl', v_a, model.visual_clf_weight),
        )
        return final_prob, beta_logits, agg_logits, alpha_logits

    def forward(self, backend, lsr, available, own, padding, memory_bank,
                exclude_ids=None, return_details=False):
        model = backend.model
        if bool(available.all()):
            alpha = backend.alpha(own, padding)
            final_prob, beta_logits, agg_logits, alpha_logits = self._score_alpha_beta(model, alpha)
            if not return_details:
                return final_prob
            return dict(
                final=final_prob,
                beta_logits=beta_logits,
                agg_logits=agg_logits,
                alpha_logits=alpha_logits,
                aux_beta_logits=beta_logits,
                aux_agg_logits=agg_logits,
                aux_alpha_logits=alpha_logits,
                proto_diff=lsr.new_zeros((lsr.shape[0], 3, self.labels)),
                recon_missing=lsr.detach(),
                counts=torch.zeros_like(available, dtype=torch.long),
            )

        recon_missing, _, proto_diff, counts = self.reconstruct_missing(
            backend, lsr, available, memory_bank, exclude_ids=exclude_ids
        )
        severity = ((~available).sum(dim=1) - 1).clamp(0, 1)
        own_max = torch.tensor([1.0, self.dual_own_max], device=lsr.device, dtype=lsr.dtype)[:, None, None]
        g_own_table = torch.minimum(self.own_gate.clamp(0., 1.), own_max)
        g_own = g_own_table[severity].masked_fill(available[..., None], 0.)
        g_pad = self.pad_gate.clamp(0., 1.)[severity].masked_fill(available[..., None], 0.)

        clean_lsr = lsr.detach() + g_own[..., None] * (recon_missing - lsr.detach())
        decoded_clean = backend.decode(backend.project(clean_lsr))
        own_clean = torch.where(available[..., None, None], own.detach(), decoded_clean)
        pad_clean = padding.detach() + g_pad[..., None] * (recon_missing - padding.detach())

        alpha = backend.alpha(own_clean, pad_clean)
        final_prob, beta_logits, agg_logits, alpha_logits = self._score_alpha_beta(model, alpha)
        if not return_details:
            return final_prob

        # Unattenuated auxiliary forward pass (g=1 on missing pad & single-missing own, dual_own_max on dual-missing)
        # Ensures internal reconstructor aligns to frozen alpha/beta decision boundary even while gates are 0!
        aux_own_scale = torch.where(severity == 0, 1.0, self.dual_own_max)[:, None, None, None].to(lsr.dtype)
        aux_lsr = torch.where(
            available[..., None, None],
            lsr.detach(),
            lsr.detach() + aux_own_scale * (recon_missing - lsr.detach()),
        )
        aux_own = torch.where(available[..., None, None], own.detach(), backend.decode(backend.project(aux_lsr)))
        aux_pad = torch.where(available[..., None, None], padding.detach(), recon_missing)
        aux_alpha = backend.alpha(aux_own, aux_pad)
        _, aux_beta_logits, aux_agg_logits, aux_alpha_logits = self._score_alpha_beta(model, aux_alpha)

        return dict(
            final=final_prob,
            beta_logits=beta_logits,
            agg_logits=agg_logits,
            alpha_logits=alpha_logits,
            aux_beta_logits=aux_beta_logits,
            aux_agg_logits=aux_agg_logits,
            aux_alpha_logits=aux_alpha_logits,
            proto_diff=proto_diff,
            recon_missing=recon_missing,
            counts=counts,
        )
