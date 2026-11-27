"""Training-mean anchored conditional LSR prediction, with no classifier loss."""
import torch
from torch.nn import functional as F
from models.lsr_completion import LabelLSRReconstructor, validate_inputs


class MeanAnchoredLSR(LabelLSRReconstructor):
    def __init__(self, means, width=128):
        if means.ndim != 3 or means.shape[0] != 3 or not bool(torch.isfinite(means).all()):
            raise ValueError('Expected finite means [3,L,D] in T/A/V order')
        super().__init__(means.shape[-1], means.shape[-2], width)
        self.register_buffer('training_means', means.detach().clone())
        # One zero-initialized output layer only. Upstream learns after step 1.
        torch.nn.init.zeros_(self.network[-1].weight)
        torch.nn.init.zeros_(self.network[-1].bias)

    def forward(self, features, available):
        validate_inputs(features, available)
        centered=(features-self.training_means[None]).masked_fill(~available[:,:,None,None],0.)
        residual=super().forward(centered,available)
        return self.training_means[None]+residual


def missing_lsr_mse(prediction, full_target, available):
    validate_inputs(prediction, available)
    if full_target.shape != prediction.shape:
        raise ValueError('Target shape differs from predicted LSR')
    selected=~available
    if not bool(selected.any()):
        return prediction.sum()*0.
    # Detach the complete reference. True emotion labels are never inputs.
    return F.mse_loss(prediction[selected],full_target.detach()[selected])
