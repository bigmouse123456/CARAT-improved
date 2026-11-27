"""F1 invariants using real, small CARAT networks on CPU."""
from pathlib import Path
import sys, copy, unittest
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]
from models.models import CARAT
from test_missing_isolation import make_model, batch
from utils.frozen_receiver import (FrozenReceiver, PREFIX, receiver_digest, f1_objective,
                                    assert_replacement, gradient_diagnostics)

class FrozenTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(21);np.random.seed(21)
        self.base, configs, task = make_model(False)
        task = copy.deepcopy(task);task.alpha_generator='cross_attention'
        task.alpha_generator_width=16;task.alpha_generator_heads=2
        self.model=CARAT(*configs, task)
        loaded=self.model.load_state_dict(self.base.state_dict(), strict=False)
        self.assertFalse(loaded.unexpected_keys)
        self.assertEqual(set(loaded.missing_keys), {k for k in self.model.state_dict() if k.startswith(PREFIX)})
        self.receiver=FrozenReceiver(self.model)
        inputs=batch()
        self.inputs=tuple(inputs[:6])+(torch.tensor([[1.,0.],[0.,1.],[1.,1.]]),)
        self.li,self.lm=inputs[6:8]

    def call(self, mask, enabled=True):
        return self.receiver.forward(self.inputs,self.li,self.lm,mask,enabled)

    def test_complete_input_equals_c0_and_hooks_do_not_change_output(self):
        self.base.eval();mask=torch.ones(3,3,dtype=torch.bool)
        with torch.no_grad():
            on=self.call(mask);off=self.call(mask,False)
            expected=self.base(*self.inputs[:6],self.li,self.lm,groundTruth_labels=self.inputs[6],training=False)
        assert_replacement(on,off,mask)
        self.assertTrue(torch.equal(on['scores'],expected[2]))
        self.assertFalse(on['scores'].requires_grad)
        self.receiver.assert_unchanged()
        self.assertFalse(self.model.va2t._forward_hooks)
        self.assertFalse(self.model.max_pool._forward_pre_hooks)

    def test_all_seven_modes_and_mixed_batch_replace_only_missing_segments(self):
        for name in ['TAV','TA','TV','AV','T','A','V']:
            mask=torch.tensor([[s in name for s in 'TAV']]*3)
            with torch.no_grad():on=self.call(mask);off=self.call(mask,False)
            assert_replacement(on,off,mask)
            for i in range(3):
                if not mask[:,i].all():self.assertFalse(torch.equal(on['alpha'][i],off['alpha'][i]))
        mask=torch.tensor([[1,1,1],[0,1,1],[1,0,0]],dtype=torch.bool)
        with torch.no_grad():on=self.call(mask);off=self.call(mask,False)
        assert_replacement(on,off,mask)
        self.receiver.assert_unchanged()

    def test_bce_and_gradient_diagnostics_update_only_generator(self):
        mask=torch.tensor([[0,1,1],[1,0,1],[1,1,0]],dtype=torch.bool)
        before={k:v.clone() for k,v in self.model.state_dict().items()}
        optimizer=torch.optim.AdamW(self.receiver.parameters,lr=1e-3,weight_decay=0.)
        stages=self.call(mask);total,final,aux=f1_objective(stages,mask)
        self.assertTrue(torch.isfinite(total))
        self.assertAlmostEqual(float(total.detach()),float((final+.1*aux).detach()),places=6)
        metrics=gradient_diagnostics(final,aux,stages,self.receiver.parameters)
        self.assertGreater(metrics['generator_grad_final'],0.)
        self.assertGreater(metrics['generator_grad_weighted_alpha'],0.)
        self.assertGreater(metrics['beta_input_grad_final'],0.)
        self.assertGreater(metrics['alpha_logits_grad_weighted_aux'],0.)
        total.backward();optimizer.step()
        self.receiver.assert_unchanged()
        changed=[k for k,v in self.model.state_dict().items() if not torch.equal(before[k],v)]
        self.assertTrue(changed);self.assertTrue(all(k.startswith(PREFIX) for k in changed))
        self.assertEqual(receiver_digest(self.model),receiver_digest(self.base))

    def test_final_loss_alone_reaches_generator_through_frozen_beta(self):
        mask=torch.tensor([[0,1,1]]*3,dtype=torch.bool)
        stages=self.call(mask);_,final,_=f1_objective(stages,mask)
        final.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in self.receiver.parameters))
        self.receiver.assert_unchanged()

    def test_empty_missing_auxiliary_is_finite_zero(self):
        mask=torch.ones(3,3,dtype=torch.bool)
        stages=self.call(mask);total,_,aux=f1_objective(stages,mask)
        self.assertEqual(float(aux),0.);self.assertTrue(torch.isfinite(total))
        self.assertFalse(total.requires_grad)

    def test_state_drift_is_detected(self):
        self.model.text_pos_protos.add_(1.)
        with self.assertRaisesRegex(AssertionError,'buffers changed'):self.receiver.assert_unchanged()

if __name__=='__main__':unittest.main()
