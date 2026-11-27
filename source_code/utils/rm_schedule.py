"""Conditional modality-drop schedules in T/A/V order; sample drop probability is separate."""
import numpy as np


def validate_probabilities(values, name):
    probs = np.asarray(values, dtype=np.float64)
    if (probs.shape != (3,) or not np.isfinite(probs).all() or
            (probs < 0).any() or not np.isclose(probs.sum(), 1., rtol=0, atol=1e-8)):
        raise ValueError(f'{name} must be three finite nonnegative T/A/V values summing to1.')
    return probs / probs.sum()


def conditional_rm_probabilities(epoch, epochs, schedule='fixed', fixed_probs=None,
                                 start_probs=None, end_probs=None):
    if not isinstance(epoch, (int, np.integer)) or not isinstance(epochs, (int, np.integer)) or not 0 <= epoch < epochs:
        raise ValueError('Require integer epoch in [0, epochs).')
    if schedule == 'fixed':
        if start_probs is not None or end_probs is not None:
            raise ValueError('Start/end probabilities require linear schedule.')
        # None retains the historical rng.integers uniform sampling path.
        if fixed_probs is None:
            return None
        validate_probabilities(fixed_probs, 'fixed_probs')
        return list(fixed_probs)
    if schedule != 'linear':
        raise ValueError('Unknown RM schedule: ' + str(schedule))
    if epochs < 2 or fixed_probs is not None or start_probs is None or end_probs is None:
        raise ValueError('Linear schedule needs >=2epochs, explicit start/end, and no fixed_probs.')
    start = validate_probabilities(start_probs, 'start_probs')
    end = validate_probabilities(end_probs, 'end_probs')
    progress = epoch / (epochs - 1)
    probs = (1 - progress) * start + progress * end
    return (probs / probs.sum()).tolist()
