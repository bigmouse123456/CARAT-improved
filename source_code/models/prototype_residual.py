"""PR1: frozen C0 prototype prior plus a label/target-specific LSR residual.

Public tensors use [B, T/A/V, labels, hidden]. No true emotion labels enter
retrieval or prediction. Zero residual means prototype-only, NOT original C0.
"""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from .lsr_completion import validate_inputs


class FrozenC0PrototypeBank(nn.Module):
    """Copy C0's actual projection, decoder and positive/negative prototypes.

The query must be C0 LSR extracted AFTER raw modality masking. In particular,
do not supply cached complete target LSR here. Retrieval deliberately retains
C0 inference's hard positive-vs-negative choice, including negative on ties.
It introduces neither a C1 cross-modal query nor true-label oracle selection.
"""

    def __init__(self, carat):
        super().__init__()
        self.num_labels = carat.num_classes
        self.hidden_size = carat.va2t.output.out_features
        names = ('text', 'audio', 'visual')
        self.projections = nn.ModuleList([
            copy.deepcopy(getattr(carat, 'proj_' + name)) for name in names])
        self.decoders = nn.ModuleList([
            copy.deepcopy(getattr(carat, 'de_proj_' + name)) for name in names])
        prototypes = torch.stack([
            torch.stack((getattr(carat, name + '_pos_protos'),
                         getattr(carat, name + '_neg_protos')), dim=1)
            for name in names])  # [3, labels, positive/negative, projection]
        if not bool(torch.isfinite(prototypes).all()):
            raise ValueError('C0 prototypes must be finite')
        self.register_buffer('prototypes', prototypes.detach().clone())
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, masked_lsr):
        if masked_lsr.ndim != 4 or tuple(masked_lsr.shape[1:]) != (
                3, self.num_labels, self.hidden_size):
            raise ValueError('Expected actual raw-masked C0 LSR [B,3,labels,hidden]')
        if not bool(torch.isfinite(masked_lsr).all()):
            raise ValueError('Raw-masked C0 LSR must be finite')
        self.eval()
        decoded, choices, similarities = [], [], []
        for i, (projection, decoder) in enumerate(zip(self.projections, self.decoders)):
            query = F.normalize(projection(masked_lsr[:, i]), p=2, dim=-1)
            pos, neg = self.prototypes[i, :, 0], self.prototypes[i, :, 1]
            # Match models.py arithmetic and tie handling; do not normalize the
            # stored EMA prototypes or use the actual sample's emotion labels.
            scores = torch.einsum('bld,nld->bln', query, torch.stack((pos, neg)))
            probabilities = scores.softmax(dim=-1)
            choose_positive = probabilities[..., 0] > probabilities[..., 1]
            positive = choose_positive.to(query.dtype).unsqueeze(-1)
            selected = positive * pos.unsqueeze(0) + (1 - positive) * neg.unsqueeze(0)
            decoded.append(decoder(selected))
            choices.append(choose_positive)
            similarities.append(scores)
        return dict(prototype_lsr=torch.stack(decoded, dim=1),
                    positive_selected=torch.stack(choices, dim=1),
                    prototype_similarities=torch.stack(similarities, dim=1))


class PrototypePlusResidual(nn.Module):
    """One independent MLP for each target modality and label (18 on MOSEI).

Each network reads the OTHER TWO observed LSRs and two availability bits.
Missing source entries are removed before arithmetic. The last linear layer
is zero initialized, with no subsequent LayerNorm or second zero-valued gate.
"""

    def __init__(self, hidden_size=256, num_labels=6, width=128):
        super().__init__()
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
               for v in (hidden_size, num_labels, width)):
            raise ValueError('hidden_size, num_labels and width must be positive integers')
        self.hidden_size, self.num_labels, self.width = hidden_size, num_labels, width
        # Keep construction from consuming the caller's data/dropout RNG stream.
        with torch.random.fork_rng(devices=[]):
            self.residual_nets = nn.ModuleList([
                nn.Sequential(nn.Linear(2 * hidden_size + 2, width), nn.ReLU(),
                              nn.Linear(width, hidden_size))
                for _ in range(3 * num_labels)])
            for network in self.residual_nets:
                nn.init.zeros_(network[-1].weight)
                nn.init.zeros_(network[-1].bias)

    def forward(self, masked_lsr, available, prototype_lsr, mode='prototype_residual'):
        validate_inputs(masked_lsr, available)
        if tuple(masked_lsr.shape[1:]) != (3, self.num_labels, self.hidden_size):
            raise ValueError('LSR shape does not match this reconstructor')
        if prototype_lsr.shape != masked_lsr.shape or prototype_lsr.device != masked_lsr.device:
            raise ValueError('Prototype LSR shape/device differs from input')
        if mode not in ('prototype', 'residual', 'prototype_residual'):
            raise ValueError('Unknown PR1 ablation mode')
        observed = masked_lsr.detach().masked_fill(~available[:, :, None, None], 0.)
        if not bool(torch.isfinite(observed).all()) or not bool(torch.isfinite(prototype_lsr).all()):
            raise ValueError('Observed evidence and prototype prior must be finite')
        prior = prototype_lsr.detach()
        if mode == 'prototype':
            residual = torch.zeros_like(prior)
        else:
            outputs = []
            for target in range(3):
                sources = [i for i in range(3) if i != target]
                context = torch.cat([observed[:, i] for i in sources], dim=-1)
                bits = available[:, sources].to(context.dtype)[:, None].expand(
                    -1, self.num_labels, -1)
                context = torch.cat((context, bits), dim=-1)
                labels = [self.residual_nets[target * self.num_labels + label](
                    context[:, label]) for label in range(self.num_labels)]
                outputs.append(torch.stack(labels, dim=1))
            residual = torch.stack(outputs, dim=1).masked_fill(available[:, :, None, None], 0.)
        candidate = residual if mode == 'residual' else prior + residual
        reconstructed = torch.where(available[:, :, None, None], masked_lsr.detach(), candidate)
        return dict(reconstruction=reconstructed, residual=residual, prototype_lsr=prior,
                    available=available, mode=mode)


def prototype_residual_objective(stages, complete_lsr, labels,
                                 mse_weight=1., bce_weight=1.):
    """MSE only at removed targets; BCE on original final probabilities.

Setting bce_weight=0 gives the pure-MSE PR1 control. With BCE enabled its graph
must pass through frozen CARAT to the residual. Targets/labels are detached.
"""
    for weight in (mse_weight, bce_weight):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError('Loss weights must be finite and nonnegative')
    if not mse_weight and not bce_weight:
        raise ValueError('At least one loss weight must be positive')
    prediction, available = stages['reconstruction'], stages['available']
    validate_inputs(prediction, available)
    if prediction.shape != complete_lsr.shape or prediction.device != complete_lsr.device:
        raise ValueError('Complete LSR reference shape/device differs')
    selected = ~available
    chosen = prediction[selected]
    # Select before arithmetic: unused observed reference placeholders may be NaN.
    mse = F.mse_loss(chosen, complete_lsr.detach()[selected]) if bool(selected.any()) else chosen.sum()
    if bce_weight:
        scores = stages['scores']
        if scores.shape != labels.shape:
            raise ValueError('Classification scores and labels differ in shape')
        bce = F.binary_cross_entropy(scores, labels.detach().to(scores.dtype))
    else:
        bce = chosen.sum() * 0.
    return mse_weight * mse + bce_weight * bce, mse, bce
