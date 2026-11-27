"""E1 alpha supervision. Every tuple and availability mask uses T/A/V order."""
import torch
from torch.nn import functional as F


def alpha_supervision_losses(predictions, original_targets, available, reference=None):
    if len(predictions) != 3 or len(original_targets) != 3:
        raise ValueError('Expected three alpha/target tensors in T/A/V order.')
    if reference is not None and len(reference) != 3:
        raise ValueError('Expected three teacher alpha tensors in T/A/V order.')
    observed_losses, missing_losses, cosine_sum = [], [], predictions[0].new_zeros(())
    cosine_count = 0
    # Match legacy T/V/A reduction order to retain all-observed arithmetic exactly.
    for i in (0, 2, 1):
        prediction, target = predictions[i], original_targets[i]
        if prediction.shape != target.shape or prediction.ndim != 3:
            raise ValueError('Alpha/target must share [B, labels, hidden] shape.')
        observed = available[:, i]
        selected = prediction[observed]
        observed_losses.append(F.mse_loss(selected, target[observed]) if observed.any() else selected.sum())
        missing = ~observed
        selected_missing = prediction[missing]
        if reference is not None:
            teacher = reference[i].detach()
            if teacher.shape != prediction.shape or teacher.device != prediction.device:
                raise ValueError('Teacher alpha shape/device differs from student.')
            # Select before arithmetic; invalid/unselected placeholders cannot contaminate loss.
            missing_losses.append(F.mse_loss(selected_missing, teacher[missing])
                                  if missing.any() else selected_missing.sum())
            if missing.any():
                similarities = F.cosine_similarity(selected_missing.detach(), teacher[missing], dim=-1)
                cosine_sum = cosine_sum + similarities.sum()
                cosine_count += similarities.numel()
        else:
            missing_losses.append(selected_missing.sum() * 0)
    return sum(observed_losses), sum(missing_losses), cosine_sum / max(cosine_count, 1)
