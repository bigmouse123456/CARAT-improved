"""Supply predicted missing LSR to the immutable original CARAT pipeline."""
import math
import torch
from models.missing_policy import validate_availability
from utils.frozen_receiver import receiver_digest


class ConditionalLSRReceiver:
    def __init__(self, model):
        if not model.aligned or model.alpha_generator_mode != 'none':
            raise ValueError('Requires original aligned C0')
        self.model=model.eval().requires_grad_(False)
        for p in model.parameters():p.grad=None
        self.reference_digest=receiver_digest(model)

    def assert_unchanged(self):
        if receiver_digest(self.model)!=self.reference_digest:
            raise AssertionError('C0 parameters or buffers changed')
        if any(p.requires_grad or p.grad is not None for p in self.model.parameters()):
            raise AssertionError('C0 received gradients')

    @torch.no_grad()
    def forward(self,batch,li,lm,available,replacement=None,coefficient=0.,capture=False):
        c=float(coefficient)
        if not math.isfinite(c) or not 0<=c<=1:raise ValueError('Invalid coefficient')
        available=validate_availability(available,len(batch[0]),batch[0].device)
        if c and not bool(available.all()):
            shape=(len(batch[0]),3,self.model.num_classes,self.model.va2t.output.out_features)
            if replacement is None or tuple(replacement.shape)!=shape or not bool(torch.isfinite(replacement).all()):
                raise ValueError('Expected finite batch-specific replacement [B,3,L,D]')
        original={};revised={};handles=[]
        for i,name in enumerate(('text','audio','visual')):
            def hook(module,inputs,output,index=i):
                old,attention=output
                if not c or bool(available[:,index].all()):new=old
                else:
                    target=replacement[:,index].detach()
                    candidate=target if c==1. else old+c*(target-old)
                    new=torch.where(available[:,index,None,None],old,candidate)
                if capture:original[index]=old.detach();revised[index]=new.detach()
                return new,attention
            handles.append(getattr(self.model,name+'_attention').register_forward_hook(hook))
        try:
            self.model.eval()
            pred,labels,scores=self.model(*batch[:6],li,lm,groundTruth_labels=batch[6],
                training=False,modality_available=available)
        finally:
            for handle in handles:handle.remove()
        result=dict(predictions=pred,labels=labels,scores=scores,available=available)
        if capture:result.update(original_lsr=tuple(original[i] for i in range(3)),
                                 revised_lsr=tuple(revised[i] for i in range(3)))
        return result
