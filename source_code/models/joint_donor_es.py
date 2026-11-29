"""Retrieve another sample using all available query modalities, then read its LSRs."""
import torch
from torch.nn import functional as F

from models.batch_alpha_es import BatchAlphaES


def valid_donors(available):
    common = available[:, None, :] & available[None, :, :]
    comparable = common.sum(-1) == available.sum(-1, keepdim=True)
    comparable.fill_diagonal_(False)
    eligible = comparable[:, None, :] & ~available[:, :, None] & available.T[None]
    return common, eligible


def global_similarity(keys, common):
    cosine = torch.einsum('imk,jmk->ijm', keys, keys).clamp(-1, 1)
    return (cosine * common).sum(-1) / common.sum(-1).clamp_min(1)


def take_top_k(scores, eligible, count):
    eligible = eligible.expand_as(scores)
    idx = scores.masked_fill(~eligible, -torch.inf).topk(min(scores.shape[-1], count), dim=-1).indices
    return torch.zeros_like(eligible).scatter_(-1, idx, True) & eligible


@torch.no_grad()
def joint_neighbors(keys, available, count, generator=None):
    common, eligible = valid_donors(available)
    ranks = global_similarity(keys, common)[:, None, :].expand_as(eligible)
    if generator is not None:
        ranks = torch.rand(ranks.shape, device=keys.device, generator=generator)
    return take_top_k(ranks, eligible, count)


@torch.no_grad()
def label_neighbors(keys, available, count, labels, mix):
    """Return [query, target modality, label, donor]; keys use frozen C0 projections."""
    if mix == 0:
        return joint_neighbors(keys, available, count)[:, :, None, :].expand(-1, -1, labels, -1)
    common, eligible = valid_donors(available)
    per_label = F.normalize(keys.unflatten(-1, (labels, -1)), dim=-1)
    cosine = torch.einsum('imld,jmld->ijlm', per_label, per_label).clamp(-1, 1)
    local = (cosine * common[:, :, None, :]).sum(-1) / common.sum(-1, keepdim=True).clamp_min(1)
    mixed = (1 - mix) * global_similarity(keys, common)[..., None] + mix * local
    ranks = mixed.transpose(1, 2)[:, None].expand_as(eligible[:, :, None, :].expand(-1, -1, labels, -1))
    return take_top_k(ranks, eligible[:, :, None, :], count)


class JointDonorES(BatchAlphaES):
    def forward(self, backend, lsr, available, own, padding, variant, keys=None, details=False):
        if variant == 'ES_self' or bool(available.all()):
            return super().forward(backend, lsr, available, own, padding, 'ES_self', details=details)
        random_selection = variant in ('joint_random_target', 'joint_random_observed')
        if random_selection and self.donor_generator is None:
            raise ValueError('Random control requires a dedicated seeded generator')
        generator = self.donor_generator if random_selection else None
        selected = joint_neighbors(keys, available, self.neighbor_count, generator)
        counts = selected.sum(-1)
        weights = selected.to(lsr.dtype) / counts.clamp_min(1).unsqueeze(-1)
        observed = lsr.detach().masked_fill(~available[:, :, None, None], 0.)
        pooled = torch.einsum('itj,jmld->itmld', weights, observed)
        shared = self.semantic(observed, available)
        semantic = self.semantic_map(shared)[:, None] + self.target[None, :, None]
        target_slot = torch.eye(3, dtype=torch.bool, device=lsr.device)[None]
        present = available[:, None, :]
        hits = counts[:, :, None] > 0
        if variant in ('joint_top_observed', 'joint_random_observed'):
            use_donor = hits & present
        elif variant in ('joint_top_target', 'joint_random_target'):
            use_donor = hits & target_slot
        else:
            raise ValueError(variant)
        valid = present | use_donor
        context = torch.where(use_donor[..., None, None], pooled, observed[:, None])
        values = self.context_map(context) + self.context_modality[None, None, :, None]
        batch, targets, labels, width = semantic.shape
        values = values.transpose(2, 3).reshape(-1, 3, width)
        query = semantic.reshape(-1, 1, width)
        mask = ~valid[:, :, None].expand(batch, targets, labels, 3).reshape(-1, 3)
        update, _ = self.read(query, values, values, key_padding_mask=mask, need_weights=False)
        delta = self.head(torch.cat((query, update), dim=-1)).reshape(batch, targets, labels, -1)
        delta = delta.masked_fill(available[:, :, None, None], 0.)
        original = torch.stack(backend.alpha(own, padding), dim=1)
        scores = backend.predict_from_alpha(tuple((original + delta).unbind(1)), diagnostics=details)
        if not details:
            return scores
        energy = (delta[~available].square().sum(-1) /
                  original[~available].detach().square().sum(-1).clamp_min(1e-8)).mean()
        return scores, energy, counts
