"""Label-wise residual classifiers sharing a frozen CARAT prediction."""
import torch
from torch import nn

from models.alpha_hmg_slot import ClassificationHead


class PairedHead(ClassificationHead):
    def __init__(self, model, dual, hidden=256, width=32):
        super().__init__(model)
        self.requires_grad_(False)
        self.dual = dual
        if dual:
            self.common = nn.Linear(hidden, width)
            self.specific = nn.ModuleList(nn.Linear(hidden, width) for _ in range(3))
            self.common_score = nn.Linear(width, 1)
            self.specific_score = nn.Linear(width + 3, 1)
            outputs = (self.common_score, self.specific_score)
        else:
            # 21 * (6 * 256 + 3) is close to the dual arm's 4 * 256 * 32.
            self.dense = nn.Linear(6 * hidden + 3, 21)
            self.dense_score = nn.Linear(21, 1)
            outputs = (self.dense_score,)
        for layer in outputs:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def adjust(self, final, beta, lsr, available):
        beta = torch.stack((beta[0], beta[2], beta[1]), dim=2)  # T/A/V
        source = lsr.masked_fill(~available[:, :, None, None], 0).transpose(1, 2)
        mask = available[:, None, :].expand(-1, source.shape[1], -1)
        if self.dual:
            shared = self.common(beta).tanh().mean(dim=2)
            evidence = torch.stack([
                projection(source[:, :, m]).tanh()
                for m, projection in enumerate(self.specific)
            ], dim=2)
            evidence = evidence.masked_fill(~mask.unsqueeze(-1), 0)
            private = evidence.sum(dim=2) / mask.sum(dim=2, keepdim=True).clamp_min(1)
            correction = (self.common_score(shared)
                          + self.specific_score(torch.cat((private, mask), dim=-1)))
        else:
            inputs = torch.cat((beta.flatten(2), source.flatten(2), mask), dim=-1)
            correction = self.dense_score(self.dense(inputs).tanh())
        # Algebraically sigmoid(logit(final) + correction), with exact zero identity.
        shift = correction.squeeze(-1).clamp(-12, 12)
        return final / (final + (1 - final) * (-shift).exp())

    def requires_grad_(self, requires_grad=True):
        super().requires_grad_(requires_grad)
        self.weights.requires_grad_(False)
        self.agg.requires_grad_(False)
        return self
