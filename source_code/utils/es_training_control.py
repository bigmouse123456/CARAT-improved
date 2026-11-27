"""Explicit ES checkpoint migration and validation-only early stopping."""
import hashlib
import json
from pathlib import Path
import random
import shutil

import numpy as np
import torch


RESUME_KEYS = ('seed', 'width', 'variant', 'architecture', 'rm_policy', 'es_latent_size',
               'prototype_temperature', 'batch_size', 'lr', 'gate_lr', 'mse_weight', 'bce_weight',
               'selection', 'c0_checkpoint_sha256', 'shared_test_masks_sha256', 'rm_probability',
               'rm_seed', 'conditional_single_drop_TAV', 'double_missing_conditional_probability')


class ValidationPlateau:
    def __init__(self, initial_score, minimum_epochs=5, patience=5, min_delta=1e-6):
        if minimum_epochs < 1 or patience < 1 or not np.isfinite(min_delta) or min_delta < 0:
            raise ValueError('Invalid early stopping configuration')
        self.meaningful_best = float(initial_score)
        self.minimum_epochs, self.patience, self.min_delta = minimum_epochs, patience, min_delta
        self.bad_epochs = 0
        self.last_epoch = 0

    def observe(self, epoch, score):
        if epoch != self.last_epoch + 1 or not np.isfinite(score):
            raise ValueError('Early stopping requires finite, consecutive validation epochs')
        self.last_epoch = epoch
        if score > self.meaningful_best + self.min_delta:
            self.meaningful_best, self.bad_epochs = float(score), 0
        else:
            self.bad_epochs += 1
        return self.should_stop()

    def should_stop(self):
        return self.last_epoch >= self.minimum_epochs and self.bad_epochs >= self.patience

    def state(self):
        return dict(meaningful_best=self.meaningful_best, bad_epochs=self.bad_epochs,
                    last_epoch=self.last_epoch, minimum_epochs=self.minimum_epochs,
                    patience=self.patience, min_delta=self.min_delta)


def restore_es_training(source, receiver, optimizer, loader_generator, plan, device):
    """Restore a trusted local epoch boundary; only epoch budget/device may change.

This function is invoked solely by an explicit --resume-from, never after a
resource stop automatically. Original model and sampling settings must match.
"""
    source = Path(source)
    checkpoint = source / 'training-state-latest.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    for key in RESUME_KEYS:
        if key not in state['plan'] or state['plan'][key] != plan.get(key):
            raise ValueError('Resume protocol differs: ' + key)
    frozen = json.loads((source / 'frozen-reference.json').read_text())
    if frozen['C0'] != receiver.reference_digest or frozen['prototype_bank'] != receiver.prototype_digest:
        raise ValueError('Resume frozen C0/prototype differs')
    epoch = state['epoch']
    if isinstance(epoch, bool) or not isinstance(epoch, int) or not 0 < epoch < plan['epochs']:
        raise ValueError('Resume has no valid remaining epoch budget')
    history = json.loads((source / 'training-history.json').read_text())[:epoch]
    if len(history) != epoch or [h['epoch'] for h in history] != list(range(1, epoch + 1)):
        raise ValueError('Resume history is incomplete')
    if history[-1]['best'] != state['best']:
        raise ValueError('Resume best checkpoint metadata is inconsistent')
    receiver.reconstructor.load_state_dict(state['residual'], strict=True)
    receiver.assert_unchanged()
    optimizer.load_state_dict(state['optimizer'])
    loader_generator.set_state(state['loader_rng'].cpu())
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'].cpu())
    if device.type == 'cuda':
        if state['cuda_rng'] is None:
            raise ValueError('CUDA resume requires the original CUDA RNG state')
        torch.cuda.set_rng_state(state['cuda_rng'].cpu(), device)
    metadata = dict(source=str(source.resolve()), epoch=epoch,
                    state_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    best_sha256=hashlib.sha256((source / 'best-residual.pt').read_bytes()).hexdigest(),
                    optimizer_and_rng_restored=True, explicit_user_reconfiguration=True)
    return epoch, state['best'], history, metadata


def copy_resume_artifacts(source, destination, epoch):
    source, destination = Path(source), Path(destination)
    for i in range(epoch + 1):
        folder = source / f'validation-epoch-{i:02d}'
        if not folder.is_dir():
            raise ValueError('Resume validation artifacts missing: ' + str(folder))
        shutil.copytree(folder, destination / folder.name)
        gates = source / f'gates-epoch-{i:02d}.json'
        if gates.exists():
            shutil.copy2(gates, destination / gates.name)
    shutil.copy2(source / 'best-residual.pt', destination / 'best-residual.pt')
