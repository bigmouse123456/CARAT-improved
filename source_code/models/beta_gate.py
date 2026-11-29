"""Sample-level target/source gates before original beta MLPs; alpha order T/V/A."""
import torch
from torch import nn
from torch.nn import functional as F


class MissingAwareBetaGate(nn.Module):
    def __init__(self, hidden_size, bottleneck=32):
        super().__init__()
        # Preserve the baseline CPU RNG stream (data order, dropout, initial parameters).
        with torch.random.fork_rng(devices=[]):
            self.net = nn.Sequential(nn.Linear(3 * hidden_size + 3, bottleneck),
                                     nn.Tanh(), nn.Linear(bottleneck, 9))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, alpha_tva, available_tav):
        if bool(available_tav.all()):
            return alpha_tva[0].new_ones((alpha_tva[0].shape[0], 3, 3))
        # Sample summary, no label-dependent final fusion. Alpha branches are
        # reconstructed representations: never hard-mask a branch based on M.
        summary = torch.cat([F.normalize(x.mean(dim=1), dim=-1) for x in alpha_tva], dim=-1)
        features = torch.cat([summary, available_tav.to(summary.dtype)], dim=-1)
        weights = (2 * torch.sigmoid(self.net(features))).reshape(-1, 3, 3)
        observed = available_tav.all(dim=-1)[:, None, None]
        return torch.where(observed, torch.ones_like(weights), weights)
