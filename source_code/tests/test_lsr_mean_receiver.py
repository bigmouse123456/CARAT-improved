import unittest
from unittest.mock import patch
import numpy as np
import torch
import test_missing_isolation as fixture
from utils.lsr_mean_receiver import LSRMeanReceiver,training_lsr_mean


class LSRMeanTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(37);np.random.seed(37)
        self.model,_,_=fixture.make_model(False)
        self.means=torch.randn(3,2,8)
        self.receiver=LSRMeanReceiver(self.model,self.means)
        inputs=fixture.batch();self.batch=tuple(inputs[:6])+(torch.tensor([[1.,0.],[0.,1.],[1.,1.]]),)
        self.li,self.lm=inputs[6:8]

    def call(self,mode,coefficient,capture=False):
        a=torch.tensor([[m in mode for m in 'TAV']]*3)
        return self.receiver.forward(self.batch,self.li,self.lm,a,coefficient,capture)

    def test_zero_intervention_equals_ordinary_C0_all_modes(self):
        for mode in ('TAV','TA','TV','AV','T','A','V'):
            a=torch.tensor([[m in mode for m in 'TAV']]*3)
            got=self.call(mode,0.)
            with torch.no_grad():
                ref=self.model(*self.batch[:6],self.li,self.lm,groundTruth_labels=self.batch[6],
                               training=False,modality_available=a)
            self.assertTrue(torch.equal(got['scores'],ref[2]))
        self.receiver.assert_unchanged()

    def test_full_input_exact_C0_every_coefficient(self):
        baseline=self.call('TAV',0.)
        for c in (.1,.3,1.):
            out=self.call('TAV',c,True)
            self.assertTrue(torch.equal(out['scores'],baseline['scores']))
            for a,b in zip(out['original_lsr'],out['revised_lsr']):self.assertTrue(torch.equal(a,b))

    def test_only_missing_lsr_changes_correct_TAV_order(self):
        for mode in ('TA','TV','AV','T','A','V'):
            for c in (.1,.3,1.):
                out=self.call(mode,c,True)
                for i,m in enumerate('TAV'):
                    old,new=out['original_lsr'][i],out['revised_lsr'][i]
                    expected=old if m in mode else old+c*(self.means[i]-old)
                    torch.testing.assert_close(new,expected,rtol=1e-6,atol=1e-7)
                    if m in mode:self.assertTrue(torch.equal(old,new))
                    if m not in mode and c==1.:self.assertTrue(torch.equal(new,self.means[i][None].expand_as(new)))
        self.receiver.assert_unchanged()

    def test_mixed_batch_full_and_observed_elements_preserved(self):
        a=torch.tensor([[1,1,1],[0,1,1],[1,0,0]],dtype=torch.bool)
        out=self.receiver.forward(self.batch,self.li,self.lm,a,.3,True)
        for i in range(3):self.assertTrue(torch.equal(out['original_lsr'][i][a[:,i]],out['revised_lsr'][i][a[:,i]]))

    def test_missing_raw_sentinel_never_leaks(self):
        a=torch.tensor([[0,1,1]]*3,dtype=torch.bool)
        old=self.receiver.forward(self.batch,self.li,self.lm,a,.3)
        poisoned=list(self.batch);poisoned[0]=torch.full_like(poisoned[0],float('nan'))
        got=self.receiver.forward(poisoned,self.li,self.lm,a,.3)
        self.assertTrue(torch.equal(old['scores'],got['scores']))

    def test_hooks_removed_even_after_exception(self):
        with patch.object(self.model.proj_text,'forward',side_effect=RuntimeError('probe')):
            with self.assertRaisesRegex(RuntimeError,'probe'):self.call('AV',.3)
        for m in ('text','audio','visual'):self.assertFalse(getattr(self.model,m+'_attention')._forward_hooks)
        self.call('AV',.3)

    def test_no_trainable_parameters_and_missing_lsr_not_assumed_zero(self):
        out=self.call('AV',.3,True)
        self.assertFalse(out['scores'].requires_grad)
        self.assertGreater(int(out['original_lsr'][0].count_nonzero()),0)
        self.assertFalse(any(p.requires_grad for p in self.model.parameters()))
        self.receiver.assert_unchanged()

    def test_bad_coefficients_and_empty_availability_rejected(self):
        for c in (-.1,1.1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):self.call('AV',c)
        with self.assertRaises(ValueError):self.call('',.3)

    def test_bad_mean_shape_and_nan_rejected(self):
        for mean in (torch.zeros(3,2,7),torch.full((3,2,8),float('nan'))):
            with self.assertRaises(ValueError):LSRMeanReceiver(self.model,mean)

    def test_training_mean_preserves_modality_label_and_dimension(self):
        x=torch.arange(5*3*2*8,dtype=torch.float32).reshape(5,3,2,8)
        mean=training_lsr_mean(x,torch.arange(5))
        self.assertTrue(torch.equal(mean,x.mean(0)))
        with self.assertRaises(ValueError):training_lsr_mean(x,torch.arange(5).flip(0))


if __name__=='__main__':unittest.main()
