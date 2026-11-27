"""G2: label-conditioned generation using observed encoded tokens only.

Every public tuple and availability mask uses T/A/V. No ground-truth labels,
teacher features, missing-branch encodings or prototypes enter the generator.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class LabelEvidenceGenerator(nn.Module):
    def __init__(self, hidden_size, num_labels, width=128, heads=4):
        super().__init__()
        if width < 2 or width % 2 or heads < 1 or width % heads:
            raise ValueError('Generator width must be positive, even and divisible by heads')
        self.width = width
        self.num_labels = num_labels
        # Adding this module must not perturb legacy parameter/data/dropout RNG.
        with torch.random.fork_rng(devices=[]):
            self.label_queries = nn.Embedding(num_labels, width)
            self.modality_embeddings = nn.Embedding(3, width)
            self.mask_embedding = nn.Linear(3, width)
            self.source_projections = nn.ModuleList([nn.Linear(hidden_size, width) for _ in range(3)])
            self.query_norm = nn.LayerNorm(width)
            self.memory_norm = nn.LayerNorm(width)
            self.cross_attention = nn.MultiheadAttention(width, heads, dropout=0., batch_first=True)
            self.attention_norm = nn.LayerNorm(width)
            self.feed_forward = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                              nn.Linear(2 * width, width))
            self.output_heads = nn.ModuleList([nn.Sequential(nn.Linear(width, hidden_size),
                                                            nn.LayerNorm(hidden_size)) for _ in range(3)])

    def forward(self, sequences, token_masks, available):
        if len(sequences) != 3 or len(token_masks) != 3:
            raise ValueError('Expected T/A/V sequences and token masks')
        batch = sequences[0].shape[0]
        if available.shape != (batch, 3) or available.dtype != torch.bool:
            raise ValueError('Availability must be [B,3] bool in T/A/V order')
        memories, validities = [], []
        for index, (sequence, token_mask, projection) in enumerate(
                zip(sequences, token_masks, self.source_projections)):
            if sequence.ndim != 3 or sequence.shape[0] != batch or token_mask.shape != sequence.shape[:2]:
                raise ValueError('Sequence/token mask dimensions differ')
            valid = token_mask.bool() & available[:, index, None]
            # Select before arithmetic: unavailable/invalid NaNs cannot enter K/V.
            safe = sequence.masked_fill(~valid[..., None], 0)
            memory = projection(safe)
            positions = torch.arange(sequence.shape[1], device=sequence.device, dtype=memory.dtype)[:, None]
            rates = torch.exp(torch.arange(0, self.width, 2, device=sequence.device,
                                           dtype=memory.dtype) * (-math.log(10000.) / self.width))
            phases = positions * rates
            positional = torch.stack([phases.sin(), phases.cos()], dim=-1).flatten(-2)
            memory = self.memory_norm(memory + positional + self.modality_embeddings.weight[index])
            memories.append(memory.masked_fill(~valid[..., None], 0))
            validities.append(valid)
        memory = torch.cat(memories, dim=1)
        valid = torch.cat(validities, dim=1)
        if not bool(valid.any(dim=1).all()):
            raise ValueError('Every sample needs at least one observed valid token')
        query = self.label_queries.weight[None, None] + self.modality_embeddings.weight[None, :, None]
        query = query + self.mask_embedding(available.to(memory.dtype))[:, None, None]
        query = self.query_norm(query.reshape(batch, 3 * self.num_labels, self.width))
        # No query-only residual: generated evidence must pass through observed V.
        attended, _ = self.cross_attention(query, memory, memory, key_padding_mask=~valid, need_weights=False)
        evidence = self.attention_norm(attended)
        evidence = evidence + self.feed_forward(evidence)
        evidence = evidence.reshape(batch, 3, self.num_labels, self.width)
        return tuple(head(evidence[:, index]) for index, head in enumerate(self.output_heads))


def observed_alpha_mse_legacy_scale(predictions, targets, available):
    """Keep the original B*L*H denominator, rather than reweighting subsets."""
    losses = []
    for index in (0, 2, 1):  # legacy reduction order T/V/A
        prediction, target = predictions[index], targets[index]
        observed = available[:, index]
        selected = prediction[observed]
        losses.append(F.mse_loss(selected, target[observed], reduction='sum') / prediction.numel()
                      if bool(observed.any()) else selected.sum())
    return sum(losses)


def missing_alpha_bce(logits, labels, available):
    """Mean over missing sample/modality/label entries; differentiable empty 0."""
    stacked = torch.stack(logits, dim=1)  # [B, T/A/V, labels]
    missing = ~available
    selected = stacked[missing]
    if not bool(missing.any()):
        return selected.sum()
    targets = labels[:, None, :].expand_as(stacked)[missing]
    return F.binary_cross_entropy_with_logits(selected, targets)
