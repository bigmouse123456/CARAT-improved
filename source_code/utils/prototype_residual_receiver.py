"""PR1: inject missing LSR with autograd through an immutable C0 backend."""
import torch

from models.missing_policy import validate_availability
from models.prototype_residual import FrozenC0PrototypeBank
from utils.frozen_receiver import receiver_digest
from utils.lsr_frontend import FrozenLSRFrontend


class PrototypeResidualReceiver:
    def __init__(self, model, reconstructor):
        forbidden = ('conditional_proto', 'use_beta_gate', 'isolate_prototypes',
                     'isolate_queue', 'mask_missing_mse')
        if (not model.aligned or model.alpha_generator_mode != 'none'
                or model.alpha_supervision != 'none'
                or any(getattr(model, name, False) for name in forbidden)
                or getattr(model.task_config, 'use_label_fusion', False)):
            raise ValueError('PR1 requires an original aligned C0, without other modules')
        if (reconstructor.hidden_size != model.va2t.output.out_features
                or reconstructor.num_labels != model.num_classes):
            raise ValueError('Residual dimensions must match the frozen C0')
        self.model = model.eval().requires_grad_(False)
        for parameter in self.model.parameters():
            parameter.grad = None
        self.frontend = FrozenLSRFrontend(self.model)
        self.reconstructor = reconstructor
        self.prototype_bank = FrozenC0PrototypeBank(self.model).to(next(model.parameters()).device)
        self.reference_digest = receiver_digest(self.model)
        self.prototype_digest = receiver_digest(self.prototype_bank)

    @property
    def parameters(self):
        return [p for p in self.reconstructor.parameters() if p.requires_grad]

    def assert_unchanged(self):
        self.frontend.assert_unchanged()
        if receiver_digest(self.model) != self.reference_digest:
            raise AssertionError('C0 parameters or buffers changed')
        if receiver_digest(self.prototype_bank) != self.prototype_digest:
            raise AssertionError('Frozen prototype/projection/decoder snapshot changed')
        if any(p.requires_grad or p.grad is not None for p in self.prototype_bank.parameters()):
            raise AssertionError('Frozen prototype bank received gradients')

    @torch.no_grad()
    def complete_reference(self, full_batch):
        """Privileged complete LSR is a training target only, never a query."""
        return self.frontend.extract(full_batch).detach()

    def forward(self, batch, label_input, label_mask, available,
                mode='prototype_residual', capture=False):
        if mode not in ('c0', 'prototype', 'residual', 'prototype_residual'):
            raise ValueError('Unknown PR1 ablation mode')
        available = validate_availability(available, len(batch[0]), batch[0].device)
        # Do not multiply by masks: masked_fill excludes hidden NaN/Inf values.
        masked = list(batch[:6])
        for column, index in ((0, 0), (1, 4), (2, 2)):
            masked[index] = masked[index].masked_fill(~available[:, column, None, None], 0.)
        self.model.eval()
        with torch.no_grad():
            context = self.frontend.extract(masked)
            bank = self.prototype_bank(context)
        if mode == 'c0' or bool(available.all()):
            stages = dict(reconstruction=context, residual=torch.zeros_like(context),
                          prototype_lsr=bank['prototype_lsr'], available=available, mode=mode)
        else:
            stages = self.reconstructor(context, available, bank['prototype_lsr'], mode)
        handles, revised = [], {}
        if mode != 'c0' and not bool(available.all()):
            for index, name in enumerate(('text', 'audio', 'visual')):
                def replace(module, inputs, output, i=index):
                    old, attention = output
                    # Keep replacement attached: BCE must train the residual via
                    # frozen proj/alpha/beta/aggregation/classification modules.
                    new = torch.where(available[:, i, None, None], old,
                                      stages['reconstruction'][:, i])
                    if capture:
                        revised[i] = new.detach()
                    return new, attention
                handles.append(getattr(self.model, name + '_attention').register_forward_hook(replace))
        try:
            # No groundTruth_labels is passed to CARAT. It cannot influence the
            # query/reconstruction; labels are supplied only to the external loss.
            pred, _, scores = self.model(*masked, label_input, label_mask,
                training=False, modality_available=available)
        finally:
            for handle in handles:
                handle.remove()
        stages.update(scores=scores, predictions=pred,
                      positive_selected=bank['positive_selected'],
                      prototype_similarities=bank['prototype_similarities'])
        if capture:
            stages['original_lsr'] = context
            stages['revised_lsr'] = (torch.stack([revised[i] for i in range(3)], 1)
                                     if revised else context)
        return stages
