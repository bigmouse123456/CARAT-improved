"""Read-only LSR mean intervention before the unchanged CARAT reconstruction.

Availability and means use public T/A/V order. No target labels, optimizer,
prototype updates, new fusion head, or new model parameters are introduced.
"""
import math
import torch
from models.missing_policy import validate_availability
from utils.frozen_receiver import receiver_digest


def training_lsr_mean(features, ids):
    if features.ndim != 4 or features.shape[1] != 3:
        raise ValueError('Expected ordered training LSR [N,3,L,D]')
    if not torch.equal(ids.cpu(), torch.arange(len(features))):
        raise ValueError('Training cache IDs must retain original sample order')
    if not len(features) or not bool(torch.isfinite(features).all()):
        raise ValueError('Training LSR must be nonempty and finite')
    # Float64 accumulation, then return the original feature dtype. No labels.
    return features.double().mean(0).to(features.dtype)


class LSRMeanReceiver:
    def __init__(self, model, means):
        if not model.aligned or model.alpha_generator_mode != 'none':
            raise ValueError('Requires aligned original C0 with no generator')
        expected=(3, model.num_classes, model.va2t.output.out_features)
        if tuple(means.shape) != expected or not bool(torch.isfinite(means).all()):
            raise ValueError('Wrong or nonfinite mean LSR')
        self.model=model.eval().requires_grad_(False)
        for p in model.parameters(): p.grad=None
        self.means=means.detach().clone().to(next(model.parameters()).device)
        self.reference_digest=receiver_digest(model)

    def assert_unchanged(self):
        if receiver_digest(self.model) != self.reference_digest:
            raise AssertionError('C0 parameters or buffers changed')
        if any(p.requires_grad or p.grad is not None for p in self.model.parameters()):
            raise AssertionError('Unexpected C0 gradient')

    @torch.no_grad()
    def forward(self, batch, label_input, label_mask, available, coefficient=0., capture=False):
        coefficient=float(coefficient)
        if not math.isfinite(coefficient) or not 0 <= coefficient <= 1:
            raise ValueError('Coefficient must be finite and within [0,1]')
        available=validate_availability(available,len(batch[0]),batch[0].device)
        original={}; revised={}; handles=[]
        for index,name in enumerate(('text','audio','visual')):
            def hook(module,inputs,output,i=index):
                old,attention=output
                # Exact identity, including mixed-batch observed elements.
                if coefficient==0. or bool(available[:,i].all()):
                    new=old
                else:
                    target=self.means[i].unsqueeze(0).expand_as(old)
                    candidate=target if coefficient==1. else old+coefficient*(target-old)
                    new=torch.where(available[:,i,None,None],old,candidate)
                if capture:
                    original[i]=old.detach();revised[i]=new.detach()
                return new,attention
            handles.append(getattr(self.model,name+'_attention').register_forward_hook(hook))
        try:
            self.model.eval()
            predictions,labels,scores=self.model(*batch[:6],label_input,label_mask,
                groundTruth_labels=batch[6],training=False,modality_available=available)
        finally:
            for h in handles:h.remove()
        result=dict(predictions=predictions,labels=labels,scores=scores,available=available)
        if capture:
            result.update(original_lsr=tuple(original[i] for i in range(3)),
                          revised_lsr=tuple(revised[i] for i in range(3)))
        return result
