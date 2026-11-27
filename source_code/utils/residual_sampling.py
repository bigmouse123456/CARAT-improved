"""Plan-driven RM for matched R1-F/R1-S frozen residual experiments."""
from .random_missing import zero_random_modality,rm_pattern_probabilities


def residual_pattern_probabilities(plan):
    return rm_pattern_probabilities(plan['rm_probability'],plan['conditional_single_drop_TAV'],
                                    plan.get('double_missing_prob',0.))


def sample_residual_batch(batch,plan,rng):
    # Existing sampler validates parameters and preserves its historical RNG
    # stream exactly when double_missing_prob=0. Attention masks/labels retained.
    text,audio,visual,available=zero_random_modality(batch[0],batch[4],batch[2],
        plan['rm_probability'],rng,plan['conditional_single_drop_TAV'],
        double_missing_prob=plan.get('double_missing_prob',0.))
    return (text,batch[1],visual,batch[3],audio,batch[5],batch[6]),available
