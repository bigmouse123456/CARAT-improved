"""C0-S rules. Public masks use T/A/V; model feature stacks use T/V/A."""
import torch
import torch.nn.functional as F


def validate_availability(mask, batch_size, device):
    if mask is None:
        return torch.ones(batch_size, 3, device=device, dtype=torch.bool)
    available = torch.as_tensor(mask, device=device)
    if available.shape != (batch_size, 3):
        raise ValueError('modality_available must have shape [batch, 3] in T/A/V order.')
    if not ((available == 0) | (available == 1)).all():
        raise ValueError('modality_available entries must be 0/1 or boolean.')
    available = available.bool()
    if not available.any(dim=1).all():
        raise ValueError('Every sample must have at least one observed modality.')
    return available


def contrastive_observation_mask(available_tav, num_classes):
    """Exclude only unavailable raw o-level entries; retain alpha/beta synthetics.

    Flatten order matches [B, 9, C] = o(T,V,A), alpha(T,V,A), beta(T,V,A).
    It applies to current anchors, keys, and enqueue entries, not just writes.
    """
    valid = torch.ones(available_tav.shape[0], 9, num_classes,
                       dtype=torch.bool, device=available_tav.device)
    valid[:, :3] = available_tav[:, [0, 2, 1], None]
    return valid.reshape(-1)


def observed_reconstruction_loss(predictions, targets, observed_tva):
    """Sum per-modality MSE means over observed samples, labels and hidden dims.

    A modality with no observed targets contributes differentiable zero. No inverse
    missing-rate weighting is applied. All-observed scale matches legacy sum MSE.
    Exclude unavailable targets BEFORE arithmetic (including NaN placeholder data).
    Targets remain attached, matching the original observed-view loss semantics.
    """
    losses = []
    for index, (prediction, target) in enumerate(zip(predictions, targets)):
        observed = observed_tva[:, index]
        selected = prediction[observed]
        losses.append(F.mse_loss(selected, target[observed]) if observed.any() else selected.sum())
    return sum(losses)
