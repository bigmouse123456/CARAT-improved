"""R1 zero-init, gradient, reference-query and observation-isolation invariants."""
from pathlib import Path
import sys,copy,unittest
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from models.models import CARAT
from models.alpha_residual import LabelResidualCompensator
from test_missing_isolation import make_model,batch
from utils.residual_receiver import (ResidualReceiver,residual_objective,relative_residual_loss,sample_summary)
from utils.frozen_receiver import PREFIX,assert_replacement,gradient_diagnostics

class ResidualTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(74)
        self.base,configs,task=make_model(False);task=copy.deepcopy(task)
        task.alpha_generator='cross_attention';task.alpha_generator_width=16;task.alpha_generator_heads=2
        self.model=CARAT(*configs,task);self.model.alpha_evidence_generator=LabelResidualCompensator(8,2,16,2)
        loaded=self.model.load_state_dict(self.base.state_dict(),strict=False)
        self.assertFalse(loaded.unexpected_keys)
        self.assertTrue(all(k.startswith(PREFIX) for k in loaded.missing_keys))
        self.receiver=ResidualReceiver(self.model)
        inputs=batch();self.data=tuple(inputs[:6])+(torch.tensor([[1.,0.],[0.,1.],[1.,1.]]),)
        self.li,self.lm=inputs[6:]
    def call(self,mask,enabled=True):return self.receiver.forward(self.data,self.li,self.lm,mask,enabled)
    def test_zero_init_equals_C0_for_all_seven_and_mixed_modes(self):
        masks=[torch.tensor([[c in mode for c in 'TAV']]*3) for mode in ['TAV','TA','TV','AV','T','A','V']]
        masks.append(torch.tensor([[1,1,1],[0,1,1],[1,0,0]],dtype=torch.bool))
        self.base.eval()
        with torch.no_grad():
            for mask in masks:
                on=self.call(mask);off=self.call(mask,False)
                for key in ['beta_input','scores','predictions']:self.assertTrue(torch.equal(on[key],off[key]))
                original=self.base(*self.data[:6],self.li,self.lm,groundTruth_labels=self.data[6],training=False,modality_available=mask)
                self.assertTrue(torch.equal(on['scores'],original[2]))
                self.assertTrue(all(not x.count_nonzero() for x in on['delta']))
        self.receiver.assert_unchanged()
    def test_first_step_trains_output_then_body_without_double_zero(self):
        mask=torch.tensor([[0,1,1],[1,0,1],[1,1,0]],dtype=torch.bool)
        optimizer=torch.optim.AdamW(self.receiver.parameters,lr=.01,weight_decay=0)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True);stages=self.call(mask)
            total,final,aux,penalty=residual_objective(stages,mask)
            if step==0:
                self.assertEqual(float(penalty),0.)
                diag=gradient_diagnostics(final,aux,stages,self.receiver.parameters)
                self.assertGreater(diag['generator_grad_final'],0)
            total.backward()
            heads=self.model.alpha_evidence_generator.output_heads
            self.assertTrue(all(h.weight.grad is not None and h.weight.grad.abs().sum()>0 for h in heads))
            projection=self.model.alpha_evidence_generator.original_projections[0].weight
            if step==0:self.assertEqual(float(projection.grad.abs().sum()),0.)
            else:self.assertGreater(float(projection.grad.abs().sum()),0.)
            optimizer.step();self.receiver.assert_unchanged()
        with torch.no_grad():
            on=self.call(mask);off=self.call(mask,False)
            assert_replacement(on,off,mask)
            self.assertTrue(any(d.abs().sum()>0 for d in on['delta']))
            full=torch.ones_like(mask);assert_replacement(self.call(full),self.call(full,False),full)
        self.assertFalse(self.model.alpha_evidence_generator._forward_pre_hooks)
    def test_relative_regularizer_scales_and_masks(self):
        original=[torch.full((2,2,4),2.) for _ in range(3)]
        delta=[torch.full((2,2,4),.2,requires_grad=True) for _ in range(3)]
        mask=torch.tensor([[0,1,1],[1,0,1]],dtype=torch.bool)
        value=relative_residual_loss(dict(original_alpha=original,delta=delta),mask)
        self.assertAlmostEqual(float(value),.01,places=6);value.backward()
        for i,d in enumerate(delta):self.assertEqual(float(d.grad[mask[:,i]].abs().sum()),0.)
    def test_missing_sequences_cannot_enter_evidence(self):
        g=self.model.alpha_evidence_generator
        with torch.no_grad():
            for h in g.output_heads:h.weight.normal_();h.bias.normal_()
        sequences=[torch.randn(3,4,8,requires_grad=True) for _ in range(3)]
        masks=[torch.ones(3,4,dtype=torch.bool)]*3;available=torch.tensor([[0,1,1]]*3,dtype=torch.bool)
        original=[torch.randn(3,2,8) for _ in range(3)]
        clean=g(sequences,masks,available,original)
        corrupted=[sequences[0].detach().fill_(float('nan'))]+[x.detach() for x in sequences[1:]]
        dirty=g(corrupted,masks,available,original)
        for a,b in zip(clean,dirty):self.assertTrue(torch.equal(a,b))
        # Recompute after deliberately altering detached source storage.
        sequences[0]=torch.zeros(3,4,8,requires_grad=True)
        g(sequences,masks,available,original)[0].sum().backward()
        self.assertEqual(float(sequences[0].grad.abs().sum()),0.)
        self.assertGreater(float(sequences[1].grad.abs().sum()),0.)
    def test_new_constructor_preserves_rng_and_has_no_output_norm(self):
        torch.manual_seed(25);before=torch.get_rng_state()
        g=LabelResidualCompensator(8,2,16,2)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertTrue(all(isinstance(h,torch.nn.Linear) for h in g.output_heads))
        self.assertTrue(all(not h.weight.count_nonzero() and not h.bias.count_nonzero() for h in g.output_heads))
    def test_summary_handles_empty(self):self.assertEqual(sample_summary([])['count'],0)

if __name__=='__main__':unittest.main()
