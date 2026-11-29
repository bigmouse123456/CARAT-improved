"""C1: observed evidence queries the original target-modality prototypes.
All inputs/outputs use public T/A/V order. No labels or missing target values enter queries.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ConditionalPrototypeQuery(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        # Identity initialization does not consume RNG or perturb baseline initialization.
        self.maps = nn.ParameterDict({f'{source}to{target}': nn.Parameter(torch.eye(dimension))
            for target in range(3) for source in range(3) if source != target})

    def forward(self, latents, available):
        queries = []
        for target in range(3):
            total = torch.zeros_like(latents[target])
            count = torch.zeros_like(available[:, :1], dtype=latents[target].dtype)
            for source in range(3):
                if source == target:
                    continue
                observed = available[:, source, None, None]
                evidence = latents[source].masked_fill(~observed, 0)
                total = total + F.linear(evidence, self.maps[f'{source}to{target}'])
                count = count + available[:, source, None].to(count.dtype)
            cross_query = total / count.clamp_min(1).unsqueeze(-1)
            query = torch.where(available[:, target, None, None], latents[target], cross_query)
            queries.append(F.normalize(query, p=2, dim=-1))
        return tuple(queries)
