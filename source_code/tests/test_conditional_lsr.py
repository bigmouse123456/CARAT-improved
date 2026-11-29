import unittest
from unittest.mock import patch
import numpy as np
import torch
import test_missing_isolation as fixture
from models.conditional_lsr import MeanAnchoredLSR,missing_lsr_mse
from utils.conditional_lsr_receiver import ConditionalLSRReceiver


class ConditionalLSRTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(51);np.random.seed(51)
        self.means=torch.randn(3,2,8);self.predictor=MeanAnchoredLSR(self.means,12)
        self.x=torch.randn(3,3,2,8)
        self.a=torch.tensor([[1,1,1],[0,1,1],[1,0,0]],dtype=torch.bool)
        model,_,_=fixture.make_model(False);self.receiver=ConditionalLSRReceiver(model)
        raw=fixture.batch();self.batch=tuple(raw[:6])+(torch.tensor([[1.,0.],[0.,1.],[1.,1.]]),)
        self.li,self.lm=raw[6:8]

    def update(self):
        optimizer=torch.optim.AdamW(self.predictor.parameters(),lr=1e-3,weight_decay=0.)
        optimizer.zero_grad(set_to_none=True)
        missing_lsr_mse(self.predictor(self.x,self.a),self.x,self.a).backward();optimizer.step()

    def test_initial_prediction_is_exact_training_mean_all_patterns(self):
        for mode in ('TAV','TA','TV','AV','T','A','V'):
            a=torch.tensor([[m in mode for m in 'TAV']]*3)
            self.assertTrue(torch.equal(self.predictor(self.x,a),self.means[None].expand_as(self.x)))
        self.assertFalse(self.predictor.training_means.requires_grad)

    def test_single_zero_output_layer_allows_body_learning_on_second_step(self):
        def grad_norms():
            self.predictor.zero_grad(set_to_none=True)
            missing_lsr_mse(self.predictor(self.x,self.a),self.x,self.a).backward()
            head=sum(float(p.grad.square().sum()) for p in self.predictor.network[-1].parameters())
            body=sum(float(p.grad.square().sum()) for n,p in self.predictor.named_parameters() if not n.startswith('network.2.'))
            return head,body
        h,b=grad_norms();self.assertGreater(h,0);self.assertEqual(b,0)
        self.update();h,b=grad_norms();self.assertGreater(h,0);self.assertGreater(b,0)

    def test_hidden_cache_poison_has_no_effect_after_learning(self):
        self.update();poison=self.x.masked_fill(~self.a[:,:,None,None],float('nan'))
        self.assertTrue(torch.equal(self.predictor(self.x,self.a),self.predictor(poison,self.a)))

    def test_prediction_has_zero_input_gradient_at_hidden_positions(self):
        self.update();x=self.x.clone().requires_grad_()
        self.predictor(x,self.a).sum().backward()
        self.assertEqual(int(x.grad[~self.a].count_nonzero()),0)
        self.assertGreater(float(x.grad[self.a].norm()),0)

    def test_MSE_uses_only_missing_targets_and_detaches_reference(self):
        target=self.x.clone().requires_grad_();p=self.predictor(self.x,self.a)
        loss=missing_lsr_mse(p,target,self.a)
        torch.testing.assert_close(loss,(p[~self.a]-target.detach()[~self.a]).square().mean())
        modified=target.detach().clone();modified[self.a]+=100
        torch.testing.assert_close(loss,missing_lsr_mse(p,modified,self.a))
        loss.backward();self.assertIsNone(target.grad)

    def test_no_missing_pairs_have_finite_zero_loss(self):
        a=torch.ones_like(self.a);p=self.predictor(self.x,a)
        loss=missing_lsr_mse(p,self.x,a);self.assertEqual(float(loss),0);loss.backward()
        self.assertTrue(all(p.grad is None or int(p.grad.count_nonzero())==0 for p in self.predictor.parameters()))

    def test_receiver_zero_coefficient_is_original_C0(self):
        for mode in ('TAV','TA','TV','AV','T','A','V'):
            a=torch.tensor([[m in mode for m in 'TAV']]*3)
            got=self.receiver.forward(self.batch,self.li,self.lm,a,None,0.)
            with torch.no_grad():
                ref=self.receiver.model(*self.batch[:6],self.li,self.lm,groundTruth_labels=self.batch[6],training=False,modality_available=a)
            self.assertTrue(torch.equal(got['scores'],ref[2]))

    def test_full_input_all_coefficients_exact_C0(self):
        a=torch.ones_like(self.a);p=self.predictor(self.x,a)
        baseline=self.receiver.forward(self.batch,self.li,self.lm,a,None,0.)
        for c in (.1,.3,1.):
            got=self.receiver.forward(self.batch,self.li,self.lm,a,p,c)
            self.assertTrue(torch.equal(got['scores'],baseline['scores']))

    def test_only_missing_replacements_reach_LSR(self):
        self.update();p=self.predictor(self.x,self.a)
        out=self.receiver.forward(self.batch,self.li,self.lm,self.a,p,1.,True)
        for i in range(3):
            old,new=out['original_lsr'][i],out['revised_lsr'][i]
            self.assertTrue(torch.equal(old[self.a[:,i]],new[self.a[:,i]]))
            self.assertTrue(torch.equal(new[~self.a[:,i]],p.detach()[:,i][~self.a[:,i]]))
        self.receiver.assert_unchanged()

    def test_C0_never_receives_reconstructor_gradients(self):
        self.update();p=self.predictor(self.x,self.a)
        got=self.receiver.forward(self.batch,self.li,self.lm,self.a,p,.3)
        self.assertFalse(got['scores'].requires_grad);self.receiver.assert_unchanged()

    def test_receiver_cleans_hooks_after_exception(self):
        with patch.object(self.receiver.model.proj_text,'forward',side_effect=RuntimeError('probe')):
            with self.assertRaisesRegex(RuntimeError,'probe'):
                self.receiver.forward(self.batch,self.li,self.lm,self.a,self.x,.3)
        for m in ('text','audio','visual'):self.assertFalse(getattr(self.receiver.model,m+'_attention')._forward_hooks)

    def test_invalid_replacement_or_coefficient_rejected(self):
        for c in (-1.,1.1,float('nan')):
            with self.assertRaises(ValueError):self.receiver.forward(self.batch,self.li,self.lm,self.a,self.x,c)
        with self.assertRaises(ValueError):self.receiver.forward(self.batch,self.li,self.lm,self.a,None,.3)
        with self.assertRaises(ValueError):MeanAnchoredLSR(torch.zeros(2,2,8))

    def test_reconstructor_checkpoint_roundtrip_exact(self):
        self.update();other=MeanAnchoredLSR(self.means,12);other.load_state_dict(self.predictor.state_dict(),strict=True)
        self.assertTrue(torch.equal(other(self.x,self.a),self.predictor(self.x,self.a)))


if __name__=='__main__':unittest.main()
