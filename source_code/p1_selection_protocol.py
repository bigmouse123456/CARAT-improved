"""Shared selection protocol, independent of the training arm's missing distribution."""
import hashlib
import numpy as np
import torch
from models.c0_gated_lsr import sample_gated_availability

FIXED6 = ('TA', 'TV', 'AV', 'T', 'A', 'V')
VERSION = 'fixed6_shared_mixed_v2'
DEFAULT_SELECTION = dict(
    rm_probability=0.5, double_missing_conditional_probability=0.3,
    conditional_single_drop_TAV=[1.0 / 3] * 3, seed=4119,
)


def selection_config(plan):
    # Never fall back to arm-specific training fields, including the seed.
    return dict(DEFAULT_SELECTION, **plan.get('selection_missing_cfg', {}))


def evaluation_schedule(plan, size, split, selection=True):
    if split == 'validation' and selection:
        config = selection_config(plan)
        seed = int(config['seed'])
    else:
        config = plan
        seed = int(plan['mixed_' + split + '_seed'])
    order = torch.randperm(size, generator=torch.Generator().manual_seed(seed))
    masks = sample_gated_availability(size, config, np.random.default_rng(seed), 'cpu')
    return order, masks


def selection_metadata(plan, size):
    order, masks = evaluation_schedule(plan, size, 'validation')
    return dict(version=VERSION, fixed_conditions=list(FIXED6),
                mixed_distribution=selection_config(plan), samples=size,
                threshold=plan['threshold'], weights=[0.50, 0.40, 0.10],
                order_and_masks_sha256=hashlib.sha256(
                    order.numpy().tobytes() + masks.numpy().tobytes()).hexdigest())
