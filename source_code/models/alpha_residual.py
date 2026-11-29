"""R1-F: label-conditioned residual correction inside first-level reconstruction.

Original C0 alpha is preserved; only missing targets receive a correction.
No LayerNorm follows the zero-initialized final projections. No zero scalar gate.
"""
import math
import torch
from torch import nn
from .alpha_generator import LabelEvidenceGenerator

class LabelResidualCompensator(LabelEvidenceGenerator):
    def __init__(self, hidden_size, num_labels, width=128, heads=4):
        super().__init__(hidden_size,num_labels,width,heads)
        self.hidden_size=hidden_size
        with torch.random.fork_rng(devices=[]):
            self.original_projections=nn.ModuleList([nn.Linear(hidden_size,width) for _ in range(3)])
            self.output_heads=nn.ModuleList([nn.Linear(width,hidden_size) for _ in range(3)])
            for head in self.output_heads:
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    def forward(self, sequences, token_masks, available, original_alpha):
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
        if len(original_alpha) != 3 or any(x.shape != (batch, self.num_labels, self.hidden_size) for x in original_alpha):
            raise ValueError('Original alpha must be T/A/V [B,labels,hidden]')
        original_query = torch.stack([p(x) for p,x in zip(self.original_projections, original_alpha)],dim=1)
        query = self.query_norm((query + original_query).reshape(batch, 3 * self.num_labels, self.width))
        # No query-only residual: generated evidence must pass through observed V.
        attended, _ = self.cross_attention(query, memory, memory, key_padding_mask=~valid, need_weights=False)
        evidence = self.attention_norm(attended)
        evidence = evidence + self.feed_forward(evidence)
        evidence = evidence.reshape(batch, 3, self.num_labels, self.width)
        delta = tuple(head(evidence[:, index]).masked_fill(available[:,index,None,None],0)
                      for index,head in enumerate(self.output_heads))
        return tuple(original + correction for original,correction in zip(original_alpha,delta))

