"""C0-anchored LSR blending with a separately supervised reconstruction branch.

Zero gates reproduce missing-input C0, rather than decoded prototypes. Gates
are shared across samples with the same missing count, target and label; the
reconstruction itself is sample-conditioned. No emotion truth enters forward.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .prototype_residual import PrototypePlusResidual


class C0GatedReconstructor(PrototypePlusResidual):
    def __init__(self, hidden_size=256, num_labels=6, width=128):
        super().__init__(hidden_size, num_labels, width)
        # Separate gates for one vs two missing modalities, then T/A/V x label.
        # Direct, projected parameters have a nonzero derivative at zero.
        self.gate_values = nn.Parameter(torch.zeros(2, 3, num_labels))

    @torch.no_grad()
    def project_gates(self):
        self.gate_values.clamp_(0., 1.)

    def forward(self, masked_lsr, available, prototype_lsr, mode='prototype_residual'):
        stages = super().forward(masked_lsr, available, prototype_lsr, mode)
        if not bool(torch.isfinite(masked_lsr).all()):
            raise ValueError('C0 anchor must be the finite actual raw-masked LSR')
        candidate = stages['reconstruction']
        severity = ((~available).sum(1) - 1).clamp(0, 1)
        gates = self.gate_values.clamp(0., 1.)[severity]
        gates = gates.masked_fill(available[:, :, None], 0.)
        baseline = masked_lsr.detach()
        reconstruction = baseline + gates[..., None] * (candidate - baseline)
        stages.update(candidate_reconstruction=candidate,
                      candidate_residual=stages['residual'], gates=gates,
                      reconstruction=reconstruction,
                      residual=reconstruction - baseline)
        return stages


def gated_lsr_objective(stages, complete_lsr, labels, mse_weight=1., bce_weight=1.):
    """Train UNGATED candidates by MSE, and gates/mixed predictions by BCE.

This keeps the reconstruction output layer learning with gates closed. BCE
can move a gate at initialization; only the residual body is zero-gradient on
the first update, as expected for a zero-initialized output linear layer.
"""
    if any(not math.isfinite(w) or w < 0 for w in (mse_weight, bce_weight)):
        raise ValueError('Loss weights must be finite and nonnegative')
    if mse_weight + bce_weight == 0:
        raise ValueError('At least one loss weight is required')
    selected = ~stages['available']
    candidate = stages.get('candidate_reconstruction', stages['reconstruction'])
    chosen = candidate[selected]
    mse = (F.mse_loss(chosen, complete_lsr.detach()[selected])
           if bool(selected.any()) else chosen.sum())
    scores = stages['scores']
    bce = F.binary_cross_entropy(scores, labels.detach().to(scores.dtype))
    return mse_weight * mse + bce_weight * bce, mse, bce


def sample_gated_availability(size, plan, rng, device):
    """Fixed 50% full, 35% single-missing, 15% double-missing by default.

Single drops retain text-biased .6/.2/.2; double drops keep T/A/V uniformly.
Use an independent NumPy RNG, identical across separately trained arms.
"""
    rm = float(plan['rm_probability'])
    double = float(plan['double_missing_conditional_probability'])
    weights = np.asarray(plan['conditional_single_drop_TAV'], dtype=float)
    if (not 0 <= rm <= 1 or not 0 <= double <= 1 or weights.shape != (3,)
            or not np.isfinite(weights).all() or (weights < 0).any()
            or not np.isclose(weights.sum(), 1.)):
        raise ValueError('Invalid missing-pattern probabilities')
    available = np.ones((size, 3), dtype=bool)
    missing = rng.random(size) < rm
    doubles = missing & (rng.random(size) < double)
    single_ids = np.flatnonzero(missing & ~doubles)
    available[single_ids, rng.choice(3, len(single_ids), p=weights)] = False
    double_ids = np.flatnonzero(doubles)
    available[double_ids] = False
    available[double_ids, rng.integers(0, 3, len(double_ids))] = True
    return torch.as_tensor(available, device=device, dtype=torch.bool)
