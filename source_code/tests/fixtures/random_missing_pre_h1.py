"""Sample-level random removal of one raw input modality (T/A/V order)."""
import numpy as np
import torch


def zero_random_modality(text, audio, visual, probability, rng, modality_probabilities=None):
    """Keep complete samples with 1-p probability; otherwise drop one modality.

    Use a dedicated NumPy Generator so RM does not consume the RNG used by
    minibatch shuffling, dropout or the model's shuffle augmentation.
    Optional modality_probabilities select T/A/V conditional on a missing sample.
    Attention masks and targets are deliberately left to the original model.
    """
    if not 0 <= probability <= 1:
        raise ValueError('RM probability must be within [0, 1].')
    probabilities = None
    if modality_probabilities is not None:
        probabilities = np.asarray(modality_probabilities, dtype=np.float64)
        if (probabilities.shape != (3,) or not np.isfinite(probabilities).all()
                or (probabilities < 0).any() or not np.isclose(probabilities.sum(), 1.0, rtol=0, atol=1e-8)):
            raise ValueError('RM modality probabilities must be three finite nonnegative T/A/V values summing to 1.')
        probabilities = probabilities / probabilities.sum()
    size = text.shape[0]
    if audio.shape[0] != size or visual.shape[0] != size:
        raise ValueError('Modality batch sizes differ.')
    available = np.ones((size, 3), dtype=np.bool_)
    if probability:
        selected = np.flatnonzero(rng.random(size) < probability)
        # Keep the historical RNG path exactly unchanged when no bias is requested.
        dropped = (rng.integers(0, 3, size=len(selected)) if probabilities is None
                   else rng.choice(3, size=len(selected), p=probabilities))
        available[selected, dropped] = False
    outputs = []
    for index, tensor in enumerate((text, audio, visual)):
        mask = torch.as_tensor(available[:, index], device=tensor.device)
        shape = (size,) + (1,) * (tensor.ndim - 1)
        outputs.append(tensor * mask.reshape(shape))
    return (*outputs, available)
