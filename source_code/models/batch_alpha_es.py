"""Separate same-batch donor context and per-sample ES query; combine at alpha."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from models.es_gated_lsr import LabelSharedSemantic


@torch.no_grad()
def batch_neighborhood(keys, available, threshold, variant=None, neighbor_count=4, generator=None):
    """Per-modality cosine matrices. Return the common selection and fallback mask."""
    keys = keys.masked_fill(~available[..., None], 0.)
    similarity = torch.einsum('imd,jmd->mij', keys, keys).clamp(-1, 1)
    observed = available.T
    diagonal = torch.eye(len(keys), device=keys.device, dtype=torch.bool)
    eligible = observed[:, :, None] & observed[:, None, :] & ~diagonal
    if variant in ('ES_modal_top4', 'ES_modal_random4'):
        ranks = similarity
        if variant == 'ES_modal_random4':
            ranks = torch.rand(similarity.shape, device=keys.device, generator=generator)
        ranks = ranks.masked_fill(~eligible, -torch.inf)
        indices = ranks.topk(min(neighbor_count, len(keys)), dim=-1).indices
        selected = torch.zeros_like(eligible).scatter_(-1, indices, True) & eligible
    else:
        selected = eligible & (similarity >= threshold)
    found = selected.any(dim=-1)
    # HME's fallback averages every observed donor from that modality in this batch.
    allowed = torch.where(found[:, :, None], selected, observed[:, None, :])
    return similarity, selected, found, allowed


class BatchAlphaES(nn.Module):
    def __init__(self, hidden_size=256, labels=6, width=64, threshold=.6, neighbor_count=4):
        super().__init__()
        self.semantic = LabelSharedSemantic(hidden_size, labels, latent_size=width)
        self.neighbor_query = nn.Linear(hidden_size, width, bias=False)
        self.neighbor_key = nn.Linear(hidden_size, width, bias=False)
        self.context_map = nn.Linear(hidden_size, width)
        self.context_modality = nn.Parameter(torch.empty(3, width))
        self.semantic_map = nn.Linear(hidden_size, width)
        self.target = nn.Parameter(torch.empty(3, width))
        nn.init.normal_(self.context_modality, std=.02)
        nn.init.normal_(self.target, std=.02)
        self.read = nn.MultiheadAttention(width, 4, batch_first=True, dropout=0.)
        self.head = nn.Sequential(nn.Linear(2*width, width), nn.GELU(), nn.Linear(width, hidden_size))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.threshold = threshold
        self.neighbor_count = neighbor_count
        self.donor_generator = None

    def context(self, observed, available, keys, variant):
        if variant == 'ES_self':
            return observed, available, None
        if variant not in ('ES_batch_mean', 'ES_batch_label', 'ES_modal_top4', 'ES_modal_random4') or keys is None:
            raise ValueError('Batch arms require current-batch keys')
        similarity, selected, found, allowed = batch_neighborhood(
            keys, available, self.threshold, variant, self.neighbor_count, self.donor_generator)
        valid = allowed.any(dim=2)
        mask = allowed.to(observed.dtype)
        mean = mask / mask.sum(-1, keepdim=True).clamp_min(1.)
        if variant != 'ES_batch_label':
            aggregate = torch.einsum('mij,jmld->imld', mean, observed)
        else:
            query = self.neighbor_query(observed)
            key = self.neighbor_key(observed)
            logits = torch.einsum('imld,jmld->mlij', query, key) / math.sqrt(query.shape[-1])
            logits = logits + similarity[:, None]
            logits = logits.masked_fill(~allowed[:, None], torch.finfo(logits.dtype).min)
            learned = logits.softmax(-1).masked_fill(~allowed[:, None], 0.)
            # Same context on all fallback rows, independent of the label reweighting.
            weights = torch.where(found[:, None, :, None], learned, mean[:, None])
            aggregate = torch.einsum('mlij,jmld->imld', weights, observed)
        return aggregate, valid.T, selected.sum(dim=-1).T

    def forward(self, backend, lsr, available, own, padding, variant='ES_self', keys=None, details=False):
        alpha = backend.alpha(own, padding)
        if bool(available.all()):
            scores = backend.predict_from_alpha(alpha, diagnostics=details)
            return (scores, lsr.new_zeros(()), None) if details else scores
        observed = lsr.detach().masked_fill(~available[:, :, None, None], 0.)
        shared = self.semantic(observed, available)
        context, valid, counts = self.context(observed, available, keys, variant)
        b, labels, _ = shared.shape
        values = self.context_map(context) + self.context_modality[None, :, None]
        values = values.permute(0, 2, 1, 3).reshape(b * labels, 3, -1)
        semantic = self.semantic_map(shared)[:, :, None] + self.target[None, None]
        semantic = semantic.reshape(b * labels, 3, -1)
        mask = ~valid[:, None].expand(b, labels, 3).reshape(b * labels, 3)
        update, _ = self.read(semantic, values, values, key_padding_mask=mask, need_weights=False)
        delta = self.head(torch.cat((semantic, update), dim=-1)).reshape(b, labels, 3, -1)
        delta = delta.permute(0, 2, 1, 3).masked_fill(available[:, :, None, None], 0.)
        original = torch.stack(alpha, dim=1)
        revised = tuple((original + delta).unbind(1))
        scores = backend.predict_from_alpha(revised, diagnostics=details)
        if not details:
            return scores
        energy = (delta[~available].square().sum(-1) /
                  original[~available].detach().square().sum(-1).clamp_min(1e-8)).mean()
        return scores, energy, counts
