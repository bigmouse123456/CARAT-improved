"""P0/P1: observed label-specific evidence, optional deterministic LSR completion.

No CARAT alpha/beta, prototypes, true labels, or unavailable target features are
inputs to this backend. Public modality order is always T/A/V.
"""
import torch
from torch import nn
from torch.nn import functional as F


def validate_inputs(features, available):
    if features.ndim != 4 or features.shape[1] != 3:
        raise ValueError('Expected features [B,3,L,D] in T/A/V order')
    if available.shape != features.shape[:2] or available.dtype != torch.bool:
        raise ValueError('Expected boolean availability [B,3]')
    if not bool(available.any(1).all()):
        raise ValueError('At least one observed modality is required')


class LabelLSRReconstructor(nn.Module):
    def __init__(self, feature_size=256, labels=6, width=128, embedding_size=16):
        super().__init__()
        self.feature_size, self.labels = feature_size, labels
        self.label_embedding = nn.Parameter(torch.empty(labels, embedding_size))
        self.target_embedding = nn.Parameter(torch.empty(3, embedding_size))
        nn.init.normal_(self.label_embedding, std=.02)
        nn.init.normal_(self.target_embedding, std=.02)
        self.network = nn.Sequential(
            nn.Linear(3 * feature_size + 3 + 2 * embedding_size, width),
            nn.GELU(), nn.Linear(width, feature_size))

    def forward(self, features, available):
        validate_inputs(features, available)
        # masked_fill also excludes NaN/Inf in unavailable features.
        observed = features.masked_fill(~available[:, :, None, None], 0.)
        b, _, labels, d = observed.shape
        if (labels, d) != (self.labels, self.feature_size):
            raise ValueError('Wrong label or feature dimension')
        context = observed.permute(0, 2, 1, 3).reshape(b, labels, 3*d)
        context = context[:, None].expand(-1, 3, -1, -1)
        mask = available[:, None, None].expand(-1, 3, labels, -1).to(features.dtype)
        le = self.label_embedding[None, None].expand(b, 3, -1, -1)
        te = self.target_embedding[None, :, None].expand(b, -1, labels, -1)
        return self.network(torch.cat((context, mask, le, te), -1))


class LabelMaskFusion(nn.Module):
    """Minimal trainable mean of modality-specific label logits.

Heads start from C0's LSR classifiers. Six explicit source indicators identify
real versus reconstructed tokens; their linear bias starts at zero. This is
not a reliability estimator, attention fusion, or confidence gate.
"""
    def __init__(self, labels=6, feature_size=256, initial_heads=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(3, labels, feature_size))
        if initial_heads is None:
            nn.init.normal_(self.weight, std=.02)
        else:
            if initial_heads.shape != self.weight.shape:
                raise ValueError('Initial C0 heads have wrong shape')
            with torch.no_grad():
                self.weight.copy_(initial_heads)
        self.bias = nn.Parameter(torch.zeros(labels))
        self.source_bias = nn.Linear(6, labels, bias=False)
        nn.init.zeros_(self.source_bias.weight)

    def forward(self, evidence, observed, generated):
        active = observed | generated
        safe = evidence.masked_fill(~active[:, :, None, None], 0.)
        per_modality = torch.einsum('bmld,mld->bml', safe, self.weight)
        logits = per_modality.sum(1) / active.sum(1, keepdim=True).clamp_min(1)
        source = torch.cat((observed, generated), -1).to(evidence.dtype)
        return logits + self.bias + self.source_bias(source)


class LabelCompletionBackend(nn.Module):
    def __init__(self, completion=True, feature_size=256, labels=6, width=128,
                 initial_heads=None):
        super().__init__()
        self.completion = completion
        # Construction is identical in P0/P1, so fusion initialization matches.
        self.reconstructor = LabelLSRReconstructor(feature_size, labels, width)
        self.fusion = LabelMaskFusion(labels, feature_size, initial_heads)
        self.reconstructor.requires_grad_(completion)

    def forward(self, features, available):
        validate_inputs(features, available)
        observed = features.masked_fill(~available[:, :, None, None], 0.)
        generated = ~available if self.completion else torch.zeros_like(available)
        predicted = self.reconstructor(observed, available) if self.completion else torch.zeros_like(observed)
        evidence = torch.where(available[:, :, None, None], observed, predicted)
        logits = self.fusion(evidence, available, generated)
        return dict(logits=logits, scores=logits.sigmoid(), reconstruction=predicted,
                    evidence=evidence, observed=available, generated=generated)


def completion_objective(outputs, full_target, labels, reconstruction_weight=1.):
    classification = F.binary_cross_entropy_with_logits(outputs['logits'], labels.float())
    selected = outputs['generated']
    if bool(selected.any()):
        error = (outputs['reconstruction'] - full_target.detach()).square().mean((-1, -2))
        reconstruction = error[selected].mean()
    else:
        reconstruction = classification.new_zeros(())
    return classification + reconstruction_weight * reconstruction, classification, reconstruction
