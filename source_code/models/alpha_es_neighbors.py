"""Frozen C0 alpha padding with sample-conditioned and retrieved prototype weights."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.es_gated_lsr import LabelSharedSemantic


class FrozenAlphaReplay:
    """Reproduce the C0 inference path after MLAttention, in public T/A/V order."""

    def __init__(self, model):
        self.model = model.eval().requires_grad_(False)
        names = ('text', 'audio', 'visual')
        self.projections = tuple(getattr(model, 'proj_' + m) for m in names)
        self.decoders = tuple(getattr(model, 'de_proj_' + m) for m in names)
        self.prototypes = torch.stack([torch.stack((getattr(model, m + '_pos_protos'),
                                                    getattr(model, m + '_neg_protos')), dim=1)
                                       for m in names]).detach()
        self.normalized_prototypes = F.normalize(self.prototypes, dim=-1)

    def project(self, lsr):
        return torch.stack([proj(lsr[:, i]) for i, proj in enumerate(self.projections)], dim=1)

    def decode(self, projected):
        return torch.stack([decoder(projected[:, i]) for i, decoder in enumerate(self.decoders)], dim=1)

    @torch.no_grad()
    def components(self, lsr):
        latent = self.project(lsr)
        scores = torch.einsum('bmld,mlsd->bmls', F.normalize(latent, dim=-1), self.prototypes)
        probabilities = scores.softmax(dim=-1)
        pos = (probabilities[..., 0] > probabilities[..., 1]).to(latent.dtype).unsqueeze(-1)
        left, right = self.prototypes[:, :, 0], self.prototypes[:, :, 1]
        baseline_latent = pos * left + (1 - pos) * right
        return self.decode(latent), self.decode(baseline_latent)

    def alpha(self, own, padding):
        model = self.model
        t, a, v = own.unbind(1)
        pt, pa, pv = padding.unbind(1)
        return (model.va2t(torch.cat((pt, v, a), dim=-1)),
                model.tv2a(torch.cat((t, v, pa), dim=-1)),
                model.ta2v(torch.cat((t, pv, a), dim=-1)))

    def predict(self, own, padding):
        return self.predict_from_alpha(self.alpha(own, padding))

    def predict_from_alpha(self, alpha, diagnostics=False):
        model = self.model
        t, a, v = alpha
        merged = torch.cat((t, v, a), dim=-1)
        t, v, a = model.va2t(merged), model.ta2v(merged), model.tv2a(merged)
        logits = [torch.einsum('bld,ld->bl', features, classifier) for features, classifier in
                  ((t, model.text_clf_weight), (v, model.visual_clf_weight), (a, model.audio_clf_weight))]
        main = model.sigmoid(model.max_pool(torch.stack(logits, dim=-1)).squeeze(-1))
        stacked = torch.stack((t, v, a), dim=1)
        aggregated = model.sigmoid(model.agg(stacked.flatten(2))).mean(dim=1)
        score = (main + aggregated) / 2
        if not diagnostics:
            return score
        alpha_logits = torch.stack([
            torch.einsum('bld,ld->bl', alpha[i], head) for i, head in
            ((0, model.text_clf_weight), (2, model.visual_clf_weight), (1, model.audio_clf_weight))
        ], dim=-1)
        alpha_score = model.sigmoid(model.max_pool(alpha_logits).squeeze(-1))
        return dict(final=score, alpha=alpha_score, beta=main)

    @torch.no_grad()
    def index_features(self, full_lsr):
        return F.normalize(F.normalize(self.project(full_lsr), dim=-1).flatten(2), dim=-1)

    @torch.no_grad()
    def donor_probabilities(self, full_lsr):
        scores = torch.einsum('bmld,mlsd->bmls', F.normalize(self.project(full_lsr), dim=-1),
                              self.normalized_prototypes)
        return scores.softmax(dim=-1)


class AlphaESAdapter(nn.Module):
    def __init__(self, hidden_size, labels, projection_size, neighbor_weight):
        super().__init__()
        self.semantic = LabelSharedSemantic(hidden_size, labels)
        self.query_maps = nn.ModuleList(nn.Linear(hidden_size, projection_size, bias=False) for _ in range(3))
        self.gates = nn.Parameter(torch.zeros(2, 3, labels))
        self.neighbor_weight = neighbor_weight

    def forward(self, backend, lsr, available, own, baseline, neighbors=None):
        if bool(available.all()):
            return backend.predict(own, baseline)
        shared = self.semantic(lsr, available)
        query = torch.stack([F.normalize(layer(shared), dim=-1) for layer in self.query_maps], dim=1)
        logits = torch.einsum('bmld,mlsd->bmls', query, backend.normalized_prototypes)
        weights = logits.softmax(dim=-1)
        if neighbors is not None:
            neighbor_weights, valid = neighbors
            weight = self.neighbor_weight * valid[:, None, None, None].to(weights.dtype)
            weights = weights + weight * (neighbor_weights - weights)
        alternative = backend.decode(torch.einsum('bmls,mlsd->bmld', weights, backend.prototypes))
        severity = ((~available).sum(dim=1) - 1).clamp(0, 1)
        gates = self.gates.clamp(0, 1)[severity].masked_fill(available[:, :, None], 0.)
        padding = baseline + gates[..., None] * (alternative - baseline)
        return backend.predict(own, padding)


class TrainingNeighbors:
    """Fixed, ordered training bank. Test samples only contribute query evidence."""

    def __init__(self, bank_keys, bank_probabilities, count, threshold, temperature):
        if (len(bank_keys) <= 2 * count or bank_keys.shape[1] != 3
                or bank_probabilities.shape[:2] != bank_keys.shape[:2]):
            raise ValueError('Unexpected training donor dimensions or insufficient donors')
        self.keys, self.probabilities = bank_keys, bank_probabilities
        self.count, self.threshold, self.temperature = count, threshold, temperature

    @torch.no_grad()
    def lookup(self, queries, available, ids=None):
        observed = queries.masked_fill(~available[..., None], 0.)
        scores = sum(observed[:, m] @ self.keys[:, m].T for m in range(3))
        scores = scores / available.sum(1, keepdim=True)
        if ids is not None:
            scores.scatter_(1, ids[:, None], -torch.inf)
        values, indices = scores.topk(self.count, dim=1)
        eligible = values >= self.threshold
        weights = ((values-values[:, :1])/self.temperature).exp() * eligible
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-12)
        return indices, weights, eligible.any(1)

    def random_indices(self, nearest, ids, seed, query_ids):
        selected = []
        identity = ids.cpu().tolist() if ids is not None else [None] * len(nearest)
        for row, own_id, query_id in zip(nearest.cpu().tolist(), identity, query_ids.cpu().tolist()):
            rng = np.random.default_rng(np.random.SeedSequence([seed, query_id]))
            blocked = set(row) | {own_id}
            donor = []
            while len(donor) < self.count:
                i = int(rng.integers(len(self.keys)))
                if i not in blocked:
                    donor.append(i)
                    blocked.add(i)
            selected.append(donor)
        return torch.tensor(selected, device=nearest.device, dtype=torch.long)

    @torch.no_grad()
    def mix(self, queries, available, variant, query_ids, ids=None, seed=0):
        idx, weight, valid = self.lookup(queries, available, ids)
        if variant == 'ES_random':
            idx = self.random_indices(idx, ids, seed, query_ids)
        probabilities = (self.probabilities[idx] * weight[:, :, None, None, None]).sum(1)
        return probabilities, valid
