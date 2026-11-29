"""Three label-specific HME generation routes inside the frozen CARAT alpha replay."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from models.es_gated_lsr import LabelSharedSemantic
from models.joint_donor_es import joint_neighbors, label_neighbors


class AlphaHMG(nn.Module):
    def __init__(self, count=4, observed_gate=.25, hidden=256, width=64, labels=6):
        super().__init__()
        self.count, self.observed_gate = count, observed_gate
        self.semantic = LabelSharedSemantic(hidden, labels, width)
        self.embed = nn.Linear(hidden, width)
        self.slot = nn.Linear(hidden, width)
        self.shared = nn.Linear(hidden, width)
        self.modality = nn.Parameter(torch.randn(3, width) * .02)
        self.target = nn.Parameter(torch.randn(3, width) * .02)
        self.labels = nn.Parameter(torch.randn(labels, width) * .02)
        self.first = nn.MultiheadAttention(width, 4, batch_first=True)
        self.second = nn.MultiheadAttention(width, 4, batch_first=True)
        self.token_norm = nn.LayerNorm(width)
        self.pair_norm = nn.LayerNorm(width)
        self.shared_norm = nn.LayerNorm(width)
        self.result_norm = nn.LayerNorm(width)
        self.last = nn.Linear(width, hidden)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)
        self.register_buffer('bank', torch.empty(0))
        self.classifier = None
        self.retrieval_mix = 0.0
        self.missing_only = False
        self.replace_inputs = False
        self.donor_generator = None  # Eval protocol sets this field; Top-4 is deterministic.

    def install_bank(self, backend):
        self.bank = backend.prototypes.detach().clone()

    def install_classifier(self, backend):
        self.classifier = ClassificationHead(backend.model)

    @torch.no_grad()
    def ema_update(self, backend, lsr, available, labels, momentum):
        """Equivalent to C0's per-example EMA in row order; absent slots have weight zero."""
        valid = available[:, :, None, None]
        polarity = torch.stack((labels > 0, labels == 0), dim=-1)[:, None]
        use = valid & polarity
        observed = lsr.masked_fill(~available[..., None, None], 0.)
        vectors = F.normalize(backend.project(observed), dim=-1)
        after = use.flip(0).cumsum(0).flip(0) - use.long()
        momentum = self.bank.new_tensor(momentum)
        weights = use.to(vectors.dtype) * (1 - momentum) * momentum.pow(after)
        self.bank.mul_(momentum.pow(use.sum(0))[..., None])
        self.bank.add_(torch.einsum('bmls,bmld->mlsd', weights, vectors))

    @torch.no_grad()
    def read_bank(self, backend, lsr, padding, available):
        if not self.bank.numel():
            return padding
        latent = F.normalize(backend.project(lsr), dim=-1)
        prob = torch.einsum('bmld,mlsd->bmls', latent, self.bank).softmax(dim=-1)
        pos = (prob[..., 0] > prob[..., 1]).to(latent.dtype).unsqueeze(-1)
        chosen = pos * self.bank[:, :, 0] + (1 - pos) * self.bank[:, :, 1]
        decoded = backend.decode(chosen)
        # Do not change full-input behavior in phase A; phase B may change classifier output.
        return torch.where(available.all(1)[:, None, None, None], padding, decoded)

    def forward(self, backend, lsr, available, own, padding, variant, keys=None, details=False, alpha_logits=False):
        original = torch.stack(backend.alpha(own, padding), dim=1)
        counts = torch.zeros_like(available, dtype=torch.long)
        alpha = original
        if keys is not None:
            with torch.no_grad():
                observed = lsr.masked_fill(~available[..., None, None], 0.)
                if self.retrieval_mix == 0:
                    chosen = joint_neighbors(keys, available, self.count)
                    counts = chosen.sum(-1)
                    weights = chosen.to(lsr.dtype) / counts.clamp_min(1).unsqueeze(-1)
                    pooled = torch.einsum('btj,jmld->btmld', weights, observed)
                else:
                    chosen = label_neighbors(keys, available, self.count, lsr.shape[2], self.retrieval_mix)
                    label_counts = chosen.sum(-1)
                    counts = label_counts[..., 0]
                    weights = chosen.to(lsr.dtype) / label_counts.clamp_min(1).unsqueeze(-1)
                    pooled = torch.einsum('btlj,jmld->btmld', weights, observed)
                # Observed targets are only active when there is exactly one missing route.
                same_query_donors = pooled.sum(1, keepdim=True)
                same_query_has_donors = counts.sum(1, keepdim=True) > 0
                if self.replace_inputs:
                    donor_pools = (counts > 0).sum(1, keepdim=True).clamp_min(1)
                    same_query_donors = same_query_donors / donor_pools[..., None, None, None]
                pooled = torch.where(available[..., None, None, None], same_query_donors, pooled)
                has_donors = torch.where(available, same_query_has_donors, counts > 0)
                context = torch.where(has_donors[..., None, None, None], .5*(pooled+observed[:, None]),
                                      observed[:, None])
            padding = self.read_bank(backend, lsr, padding, available)
            diag = torch.eye(3, dtype=torch.bool, device=available.device)[None]
            pair_mask = available[:, None, :] & ~diag
            if self.replace_inputs:
                # A visible target in a single-modality sample can attend to its own tokens.
                pair_mask = torch.where(pair_mask.any(-1, keepdim=True), pair_mask, available[:, None, :])
                targets = pair_mask.any(-1)
            else:
                targets = (~available.all(1, keepdim=True)) & pair_mask.any(-1)
                if variant == 'slot_missing' or self.missing_only:
                    targets = targets & ~available
            pb, pm, ps = (targets[..., None] & pair_mask).nonzero(as_tuple=True)
            tb, tm = targets.nonzero(as_tuple=True)
            if len(tb):
                n, _, labels, hidden = lsr.shape
                label_tokens = self.labels[None, :, :]
                values = self.token_norm(self.embed(context[pb, pm, ps]) + self.modality[ps, None] + label_tokens)
                query_in = torch.where(available[pb, pm, None, None], self.embed(context[pb, pm, pm]),
                                       self.slot(padding[pb, pm]))
                query = self.token_norm(query_in + self.target[pm, None] + label_tokens)
                pair, _ = self.first(query, values, values, need_weights=False)
                pair = self.pair_norm(query + pair)
                # Gather all six label tokens per source; single-source branches still have six K/Vs.
                grid = pair.new_zeros((n*9, labels, pair.shape[-1]))
                grid = grid.index_copy(0, pb*9+pm*3+ps, pair).view(n, 3, 3*labels, -1)
                evidence = grid[tb, tm]
                mask = (~pair_mask[tb, tm, :, None]).expand(-1, -1, labels).flatten(1)
                shared = self.semantic(observed, available)
                query = self.shared_norm(self.shared(shared[tb]) + self.target[tm, None] + label_tokens)
                gathered, _ = self.second(query, evidence, evidence, key_padding_mask=mask, need_weights=False)
                residual = self.last(self.result_norm(query + gathered))
                if self.replace_inputs:
                    delta = lsr.new_zeros((n*3, labels, hidden)).index_copy(0, tb*3+tm, residual)
                    # The base contains only observed features and the existing C0
                    # placeholder computed from zeroed inputs for hidden modalities.
                    hyper = lsr + delta.view_as(lsr)
                    decoded_hyper = backend.decode(backend.project(hyper))
                    alpha = torch.stack(backend.alpha(decoded_hyper, padding), dim=1)
                else:
                    scale = torch.where(available[tb, tm], self.observed_gate, 1.)
                    delta = lsr.new_zeros((n*3, labels, hidden)).index_copy(0, tb*3+tm, residual * scale[:, None, None])
                    alpha = torch.stack(backend.alpha(own, padding + delta.view_as(lsr)), dim=1)
        scores = (backend.predict_from_alpha(tuple(alpha.unbind(1)), diagnostics=details) if self.classifier is None
                  else self.classifier(backend, alpha, details, lsr, available))
        if not details:
            return scores
        if alpha_logits:
            scores['alpha_logits'] = tuple(
                torch.einsum('bld,ld->bl', alpha[:, m], getattr(backend.model, name + '_clf_weight'))
                for m, name in enumerate(('text', 'audio', 'visual'))
            )
        active = ~available if variant == 'slot_missing' or self.missing_only else ~available.all(1)
        changed, reference = alpha[active], original[active]
        energy = ((changed-reference).square().sum(-1) /
                  reference.detach().square().sum(-1).clamp_min(1e-8)).mean() if changed.numel() else alpha.new_zeros(())
        return scores, energy, counts


class ClassificationHead(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.weights = nn.ParameterList([nn.Parameter(getattr(model, m+'_clf_weight').detach().clone())
                                         for m in ('text', 'visual', 'audio')])
        self.agg = deepcopy(model.agg).requires_grad_(True)

    def forward(self, backend, alpha, details, lsr=None, available=None):
        model = backend.model
        t, a, v = alpha.unbind(1)
        merged = torch.cat((t, v, a), dim=-1)
        beta = (model.va2t(merged), model.ta2v(merged), model.tv2a(merged))
        def score(features):
            logits = torch.stack([torch.einsum('bld,ld->bl', x, w) for x, w in zip(features,self.weights)], -1)
            return model.sigmoid(model.max_pool(logits).squeeze(-1))
        main = score(beta)
        agg = model.sigmoid(self.agg(torch.stack(beta, dim=1).flatten(2))).mean(1)
        final = self.adjust((main + agg) / 2, beta, lsr, available)
        return dict(final=final, alpha=score((t,v,a)), beta=main) if details else final

    def adjust(self, final, beta, lsr, available):
        return final
