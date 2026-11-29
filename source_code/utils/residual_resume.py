"""Explicit user-authorized R1 migration; never an automatic restart mechanism."""
import random
import numpy as np
import torch

PROTOCOL_KEYS=('seed','epochs','batch_size','lr','alpha_weight','residual_weight',
               'rm_probability','rm_seed','conditional_single_drop_TAV','double_missing_prob',
               'c0_checkpoint_sha256','shared_test_masks_sha256')

def restore_residual_training(path,receiver,optimizer,loader_generator,plan):
    # Trusted local checkpoint created by this experiment; includes Python/NumPy
    # RNG tuples, which cannot be loaded with the weights-only format.
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state['receiver_digest']!=receiver.reference_digest:
        raise ValueError('Resume receiver differs from frozen C0')
    for key in PROTOCOL_KEYS:
        if state['plan'].get(key)!=plan.get(key):raise ValueError('Resume protocol differs: '+key)
    epoch=state['epoch']
    if not isinstance(epoch,int) or not 0<=epoch<plan['epochs']:
        raise ValueError('No remaining epochs in resume state')
    receiver.model.alpha_evidence_generator.load_state_dict(state['generator'],strict=True)
    optimizer.load_state_dict(state['optimizer'])
    random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'].cpu())
    loader_generator.set_state(state['train_loader_rng'].cpu())
    if next(receiver.model.parameters()).device.type=='cuda':
        if len(state['cuda_rng'])!=torch.cuda.device_count():raise ValueError('Logical CUDA device count differs')
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
    receiver.assert_unchanged()
    return epoch,state['best']
