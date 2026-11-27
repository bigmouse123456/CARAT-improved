import copy
import unittest
import numpy as np
import torch
from models.lsr_completion import LabelCompletionBackend, completion_objective
from train_lsr_completion import build_backend, sample_availability


class LSRCompletionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.x=torch.randn(7,3,6,8)
        self.a=torch.tensor([[1,1,1],[1,1,0],[1,0,1],[0,1,1],[1,0,0],[0,1,0],[0,0,1]],dtype=torch.bool)
        self.y=torch.randint(0,2,(7,6)).float()
        self.model=LabelCompletionBackend(True,8,6,12)

    def test_unavailable_target_poison_cannot_change_predictions(self):
        expected=self.model(self.x,self.a)['logits']
        poison=self.x.masked_fill(~self.a[:,:,None,None],float('nan'))
        torch.testing.assert_close(expected,self.model(poison,self.a)['logits'],rtol=0,atol=0)

    def test_observed_evidence_is_preserved_exactly(self):
        outputs=self.model(self.x,self.a)
        self.assertTrue(torch.equal(outputs['evidence'][self.a],self.x[self.a]))

    def test_no_input_gradient_to_missing_ground_truth(self):
        x=self.x.clone().requires_grad_()
        self.model(x,self.a)['logits'].sum().backward()
        self.assertEqual(int(x.grad[~self.a].count_nonzero()),0)
        self.assertGreater(float(x.grad[self.a].norm()),0)

    def test_missing_only_mse_matches_manual_and_detaches_targets(self):
        target=self.x.clone().requires_grad_(); outputs=self.model(self.x,self.a)
        _,_,mse=completion_objective(outputs,target,self.y)
        expected=(outputs['reconstruction'][~self.a]-target.detach()[~self.a]).square().mean()
        torch.testing.assert_close(mse,expected)
        mse.backward();self.assertIsNone(target.grad)

    def test_observed_target_changes_do_not_change_missing_mse(self):
        outputs=self.model(self.x,self.a)
        target=self.x.clone();target[self.a]+=1000
        old=completion_objective(outputs,self.x,self.y)[2]
        new=completion_objective(outputs,target,self.y)[2]
        torch.testing.assert_close(old,new,rtol=0,atol=0)

    def test_classification_and_reconstruction_both_train_reconstructor(self):
        out=self.model(self.x,self.a)
        _,cls,rec=completion_objective(out,self.x,self.y)
        params=tuple(self.model.reconstructor.parameters())
        for loss in (cls,rec):
            grads=torch.autograd.grad(loss,params,retain_graph=True)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(float(g.square().sum()) for g in grads),0)

    def test_p0_has_no_reconstruction_loss_or_trainable_reconstructor(self):
        model=LabelCompletionBackend(False,8,6,12)
        out=model(self.x,self.a);loss,_,rec=completion_objective(out,self.x,self.y)
        self.assertEqual(float(rec),0);loss.backward()
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.reconstructor.parameters()))

    def test_initial_fusion_and_complete_predictions_match(self):
        plan={'seed':1,'width':12};heads=torch.randn(3,6,8)
        p0=build_backend(plan,heads,'P0',torch.device('cpu'))
        p1=build_backend(plan,heads,'P1',torch.device('cpu'))
        self.assertTrue(all(torch.equal(v,p1.state_dict()[k]) for k,v in p0.state_dict().items()))
        a=torch.ones_like(self.a)
        self.assertTrue(torch.equal(p0(self.x,a)['logits'],p1(self.x,a)['logits']))

    def test_all_observed_has_zero_reconstruction_gradient(self):
        out=self.model(self.x,torch.ones_like(self.a))
        total,_,rec=completion_objective(out,self.x,self.y)
        self.assertEqual(float(rec),0);total.backward()
        self.assertTrue(all(p.grad is None or int(p.grad.count_nonzero())==0 for p in self.model.reconstructor.parameters()))

    def test_mask_mean_is_manual_mean_of_active_modality_logits(self):
        model=LabelCompletionBackend(False,8,6,12)
        out=model(self.x,self.a)
        per=torch.einsum('bmld,mld->bml',self.x,model.fusion.weight)
        expected=per.masked_fill(~self.a[:,:,None],0).sum(1)/self.a.sum(1,keepdim=True)
        torch.testing.assert_close(out['logits'],expected)

    def test_optimizer_changes_reconstructor_and_fusion(self):
        before=copy.deepcopy(self.model.state_dict())
        optimizer=torch.optim.AdamW(self.model.parameters(),lr=1e-3)
        loss,*_=completion_objective(self.model(self.x,self.a),self.x,self.y)
        loss.backward();optimizer.step()
        for prefix in ('reconstructor.','fusion.'):
            self.assertTrue(any(not torch.equal(v,before[k]) for k,v in self.model.state_dict().items() if k.startswith(prefix)))

    def test_checkpoint_roundtrip_predictions_exact(self):
        other=LabelCompletionBackend(True,8,6,12);other.load_state_dict(self.model.state_dict(),strict=True)
        self.assertTrue(torch.equal(self.model(self.x,self.a)['logits'],other(self.x,self.a)['logits']))

    def test_empty_or_non_boolean_mask_rejected(self):
        for mask in (torch.zeros_like(self.a),self.a.float()):
            with self.assertRaises(ValueError): self.model(self.x,mask)

    def test_fixed_sampler_is_paired_and_never_double_missing(self):
        plan=dict(rm_probability=.5,conditional_single_drop_TAV=[.6,.2,.2])
        g1=np.random.default_rng(1000001);g2=np.random.default_rng(1000001)
        for _ in range(10):
            a=sample_availability(64,plan,g1,torch.device('cpu'))
            b=sample_availability(64,plan,g2,torch.device('cpu'))
            self.assertTrue(torch.equal(a,b));self.assertTrue(bool((a.sum(1)>=2).all()))


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
