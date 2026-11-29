"""Sample-level single/double raw modality removal in public T/A/V order."""
import numpy as np
import torch


def zero_random_modality(text, audio, visual, probability, rng, modality_probabilities=None,
                         double_missing_prob=0.0):
    """Keep complete samples with 1-p probability; otherwise drop one or two modalities.

    double_missing_prob is conditional on triggering RM. Double-missing samples
    uniformly retain T, A or V; modality_probabilities bias single drops only.
    Zero retains the historical algorithm and dedicated RNG stream exactly.

    Use a dedicated NumPy Generator so RM does not consume the RNG used by
    minibatch shuffling, dropout or the model's shuffle augmentation.
    Optional modality_probabilities select T/A/V conditional on a missing sample.
    Attention masks and targets are deliberately left to the original model.
    """
    if not 0 <= probability <= 1:
        raise ValueError('RM probability must be within [0, 1].')
    if not np.isfinite(double_missing_prob) or not 0 <= double_missing_prob <= 1:
        raise ValueError('Double missing probability must be finite and within [0, 1].')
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
        if double_missing_prob == 0:
            # No extra RNG draws: default H0/dynamic-RM behavior is bitwise unchanged.
            dropped = (rng.integers(0, 3, size=len(selected)) if probabilities is None
                       else rng.choice(3, size=len(selected), p=probabilities))
            available[selected, dropped] = False
        else:
            double = rng.random(len(selected)) < double_missing_prob
            single_indices, double_indices = selected[~double], selected[double]
            dropped = (rng.integers(0, 3, size=len(single_indices)) if probabilities is None
                       else rng.choice(3, size=len(single_indices), p=probabilities))
            available[single_indices, dropped] = False
            # Uniformly choosing the survivor equals uniformly dropping two modalities.
            retained = rng.integers(0, 3, size=len(double_indices))
            available[double_indices] = False
            available[double_indices, retained] = True
    outputs = []
    for index, tensor in enumerate((text, audio, visual)):
        mask = torch.as_tensor(available[:, index], device=tensor.device)
        shape = (size,) + (1,) * (tensor.ndim - 1)
        outputs.append(tensor * mask.reshape(shape))
    return (*outputs, available)


def rm_pattern_probabilities(probability, modality_probabilities=None, double_missing_prob=0.0):
    """Expected sample fractions for seven nonempty input patterns (T/A/V order)."""
    if not 0 <= probability <= 1:
        raise ValueError('RM probability must be within [0, 1].')
    if not np.isfinite(double_missing_prob) or not 0 <= double_missing_prob <= 1:
        raise ValueError('Double missing probability must be finite and within [0, 1].')
    probabilities = np.asarray([1/3] * 3 if modality_probabilities is None
                               else modality_probabilities, dtype=np.float64)
    if (probabilities.shape != (3,) or not np.isfinite(probabilities).all() or
            (probabilities < 0).any() or not np.isclose(probabilities.sum(), 1., rtol=0, atol=1e-8)):
        raise ValueError('RM modality probabilities must be three finite nonnegative T/A/V values summing to 1.')
    probabilities = probabilities / probabilities.sum()
    single = probability * (1 - double_missing_prob)
    double = probability * double_missing_prob / 3
    return dict(TAV=1 - probability, TA=float(single * probabilities[2]),
                TV=float(single * probabilities[1]), AV=float(single * probabilities[0]),
                T=double, A=double, V=double)
