"""R1-F read-only integration into the existing CARAT inference path."""
import torch
from .frozen_receiver import FrozenReceiver, f1_objective
from models.alpha_residual import LabelResidualCompensator

class ResidualReceiver(FrozenReceiver):
    def __init__(self,model):
        if not isinstance(model.alpha_evidence_generator,LabelResidualCompensator):
            raise ValueError('Install the R1 compensator before freezing the receiver')
        super().__init__(model)

    def forward(self,batch,label_input,label_mask,available,enabled=True):
        available=torch.as_tensor(available,device=batch[0].device,dtype=torch.bool)
        original={};handles=[]
        for name in ('va2t','tv2a','ta2v'):
            def observe(module,inputs,output,key=name):
                if key not in original:original[key]=output
            handles.append(getattr(self.model,name).register_forward_hook(observe))
        def provide_reference(module,inputs):
            if len(original)!=3:raise AssertionError('Original alpha not available')
            return tuple(inputs)+(tuple(original[k] for k in ('va2t','tv2a','ta2v')),)
        handles.append(self.model.alpha_evidence_generator.register_forward_pre_hook(provide_reference))
        try:
            stages=super().forward(batch,label_input,label_mask,available,enabled)
        finally:
            for handle in handles:handle.remove()
        stages['available']=available
        stages['original_alpha']=tuple(original[k] for k in ('va2t','tv2a','ta2v'))
        stages['delta']=tuple(new-old for new,old in zip(stages['alpha'],stages['original_alpha']))
        return stages


def relative_residual_loss(stages,available,epsilon=1e-8):
    delta=torch.stack(stages['delta'],dim=1)  # B,T/A/V,label,hidden
    original=torch.stack(stages['original_alpha'],dim=1).detach()
    selected=~available
    energy=delta.square().sum(-1)/(original.square().sum(-1)+epsilon)
    return energy[selected].mean() if bool(selected.any()) else energy[selected].sum()


def residual_objective(stages,available,alpha_weight=.1,residual_weight=.01):
    base,final,alpha=f1_objective(stages,available,alpha_weight)
    regularizer=relative_residual_loss(stages,available)
    return base+residual_weight*regularizer,final,alpha,regularizer


def residual_samples(stages,available):
    delta=torch.stack(stages['delta'],1).detach()
    original=torch.stack(stages['original_alpha'],1).detach()
    selected=~available
    absolute=delta.norm(dim=-1)[selected].flatten()
    ratio=(delta.norm(dim=-1)/(original.norm(dim=-1)+1e-8))[selected].flatten()
    return absolute.cpu(),ratio.cpu()


def sample_summary(values):
    if not len(values):return dict(count=0,mean=0.,median=0.,p90=0.,p99=0.,maximum=0.)
    values=torch.as_tensor(values,dtype=torch.float64)
    return dict(count=values.numel(),mean=float(values.mean()),median=float(values.quantile(.5)),
        p90=float(values.quantile(.9)),p99=float(values.quantile(.99)),maximum=float(values.max()))
