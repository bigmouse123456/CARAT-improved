"""Frozen C0 teacher, kept separate from student parameters and optimizer."""
import copy
import hashlib
from pathlib import Path
import torch


def load_alpha_teacher(args, device, build_model):
    teacher_args = copy.deepcopy(args)
    for name in ('use_label_fusion', 'conditional_proto', 'beta_gate', 'missing_isolation',
                 'isolate_prototypes', 'isolate_queue', 'mask_missing_mse'):
        setattr(teacher_args, name, False)
    teacher_args.alpha_supervision = 'none'
    path = Path(args.alpha_teacher_checkpoint)
    state = torch.load(path, map_location='cpu', weights_only=True)
    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    # Building a second network must not change student dropout/data-order streams.
    with torch.random.fork_rng(devices=cuda_devices):
        teacher = build_model(teacher_args)
        teacher.load_state_dict(state, strict=True)
        teacher.to(device)
    teacher.requires_grad_(False)
    teacher.eval()
    metadata = dict(checkpoint=str(path.resolve()), checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    target='complete-input alpha, T/A/V', prototype_retrieval='original inference hard selection',
                    updates='none: eval and return_alpha early exit')
    return teacher, metadata


@torch.no_grad()
def complete_alpha_reference(teacher, inputs, label_input, label_mask):
    if teacher.training or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError('E1 teacher must be frozen and in eval mode')
    return teacher(*inputs, label_input, label_mask, training=False, return_alpha=True)
