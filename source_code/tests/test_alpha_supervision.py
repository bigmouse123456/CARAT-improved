"""E1 CPU tests: losses, full-view teacher isolation, and actual training entry."""
import contextlib
import copy
import io
import logging
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from test_missing_isolation import make_model,batch
from models.models import CARAT
from models.alpha_supervision import alpha_supervision_losses
from utils.alpha_teacher import load_alpha_teacher,complete_alpha_reference

class AlphaSupervisionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(17);np.random.seed(17)
        self.labels=torch.tensor([[1.,0.],[0.,1.],[1.,1.]])

    def model(self,mode='none'):
        model,configs,task=make_model(False)
        if mode!='none':
            task.alpha_supervision=mode;task.alpha_distill_weight=.3
            other=CARAT(*configs,task);other.load_state_dict(model.state_dict(),strict=True);model=other
        return model,configs,task

    def test_loss_values_masks_and_teacher_detachment(self):
        pred=[torch.randn(3,2,4,requires_grad=True) for _ in range(3)]
        target=[torch.randn(3,2,4,requires_grad=True) for _ in range(3)]
        teacher=[torch.randn(3,2,4,requires_grad=True) for _ in range(3)]
        mask=torch.tensor([[0,1,1],[1,0,1],[1,1,0]],dtype=torch.bool)
        observed,missing,cosine=alpha_supervision_losses(pred,target,mask,teacher)
        expected_observed=sum(F.mse_loss(pred[i][mask[:,i]],target[i][mask[:,i]]) for i in [0,2,1])
        expected_missing=sum(F.mse_loss(pred[i][~mask[:,i]],teacher[i][~mask[:,i]]) for i in [0,2,1])
        torch.testing.assert_close(observed,expected_observed,rtol=0,atol=0)
        torch.testing.assert_close(missing,expected_missing,rtol=0,atol=0)
        self.assertTrue(torch.isfinite(cosine));(observed+.3*missing).backward()
        for i in range(3):
            self.assertIsNone(teacher[i].grad)
            self.assertTrue((target[i].grad[~mask[:,i]]==0).all())
            self.assertGreater(float(pred[i].grad[~mask[:,i]].abs().sum()),0)

    def test_empty_subsets_and_unselected_nan_are_safe(self):
        for mask in [torch.ones(3,3,dtype=torch.bool),torch.tensor([[0,1,1]]*3,dtype=torch.bool)]:
            pred=[torch.randn(3,2,4,requires_grad=True) for _ in range(3)]
            target=[torch.randn_like(x) for x in pred];ref=[torch.randn_like(x) for x in pred]
            for i in range(3):target[i][~mask[:,i]]=float('nan');ref[i][mask[:,i]]=float('nan')
            a,b,c=alpha_supervision_losses(pred,target,mask,ref)
            self.assertTrue(torch.isfinite(a+b+c));(a+b).backward()
            self.assertTrue(all(torch.isfinite(x.grad).all() for x in pred))

    def test_all_observed_matches_original_loss_gradients_state(self):
        base,_,_=self.model();e1,_,_=self.model('distill');e1.load_state_dict(base.state_dict())
        inputs=batch();results=[]
        for m in [base,e1]:
            np.random.seed(10)
            loss,*_,scores=m(*inputs,groundTruth_labels=self.labels,training=True)
            loss.backward();results.append((loss,scores))
        for a,b in zip(*results):torch.testing.assert_close(a,b,rtol=0,atol=0)
        for (n,p),(n2,q) in zip(base.named_parameters(),e1.named_parameters()):
            self.assertEqual(n,n2)
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
        for n,v in base.state_dict().items():torch.testing.assert_close(v,e1.state_dict()[n],rtol=0,atol=0)

    def test_mask_changes_only_alpha_loss_and_keeps_queue_prototypes(self):
        base,_,_=self.model();masked,_,_=self.model('mask');masked.load_state_dict(base.state_dict())
        inputs=batch();mask=torch.tensor([[0,1,1],[1,0,1],[1,1,0]],dtype=torch.bool)
        results=[]
        for m in [base,masked]:
            np.random.seed(10)
            results.append(m(*inputs,groundTruth_labels=self.labels,modality_available=mask)[0])
        expected=(masked.last_missing_metrics['alpha_mse']-base.last_missing_metrics['alpha_mse'])
        self.assertAlmostEqual(float(results[1]-results[0]),expected,places=5)
        for key in ['recon_mse','beta_mse','contrastive_current_entries']:
            self.assertEqual(base.last_missing_metrics[key],masked.last_missing_metrics[key])
        for n,v in base.state_dict().items():torch.testing.assert_close(v,masked.state_dict()[n],rtol=0,atol=0)

    def test_teacher_early_exit_is_frozen_ordered_and_rng_neutral(self):
        teacher,_,_=self.model();teacher.requires_grad_(False).eval();inputs=batch()
        old={k:v.clone() for k,v in teacher.state_dict().items()};rng=torch.get_rng_state();np_rng=np.random.get_state()
        captured={};handles=[]
        for key,layer in [('t',teacher.va2t),('a',teacher.tv2a),('v',teacher.ta2v)]:
            handles.append(layer.register_forward_hook(lambda mod,inp,out,key=key:captured.setdefault(key,out)))
        alpha=complete_alpha_reference(teacher,tuple(inputs[:6]),inputs[6],inputs[7])
        self.assertEqual(len(alpha),3)
        for a,key in zip(alpha,['t','a','v']):
            torch.testing.assert_close(a,captured[key],rtol=0,atol=0);self.assertFalse(a.requires_grad)
        for n,v in old.items():torch.testing.assert_close(v,teacher.state_dict()[n],rtol=0,atol=0)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(np.array_equal(np_rng[1],np.random.get_state()[1]))
        for h in handles:h.remove()
        teacher.train()
        with self.assertRaises(ValueError):complete_alpha_reference(teacher,tuple(inputs[:6]),inputs[6],inputs[7])

    def test_distillation_all_patterns_finite_gradients_teacher_no_updates(self):
        teacher,_,_=self.model();teacher.requires_grad_(False).eval();inputs=batch()
        ref=complete_alpha_reference(teacher,tuple(inputs[:6]),inputs[6],inputs[7])
        old={k:v.clone() for k,v in teacher.state_dict().items()}
        for pattern in ['TAV','TA','TV','AV','T','A','V']:
            student,_,_=self.model('distill');mask=[[x in pattern for x in 'TAV']]*3
            loss,*_=student(*inputs,groundTruth_labels=self.labels,modality_available=mask,alpha_reference=ref)
            self.assertTrue(torch.isfinite(loss));loss.backward()
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in student.va2t.parameters() if p.grad is not None),0)
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in student.parameters() if p.grad is not None))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        for n,v in old.items():torch.testing.assert_close(v,teacher.state_dict()[n],rtol=0,atol=0)

    def test_teacher_checkpoint_strict_loading_freezes_without_consuming_rng(self):
        teacher,configs,task=self.model()
        with tempfile.TemporaryDirectory() as d:
            checkpoint=Path(d)/'teacher.pt';torch.save(teacher.state_dict(),checkpoint)
            task.alpha_teacher_checkpoint=str(checkpoint);task.alpha_supervision='distill'
            rng=torch.get_rng_state()
            loaded,metadata=load_alpha_teacher(task,torch.device('cpu'),lambda args:CARAT(*configs,args))
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            self.assertFalse(loaded.training);self.assertTrue(all(not p.requires_grad for p in loaded.parameters()))
            self.assertEqual(loaded.alpha_supervision,'none')
            for n,v in teacher.state_dict().items():torch.testing.assert_close(v,loaded.state_dict()[n],rtol=0,atol=0)
            self.assertEqual(len(metadata['checkpoint_sha256']),64)

    def test_actual_training_entry_teacher_receives_complete_input_once(self):
        import main
        student,_,_=self.model('distill');teacher,_,_=self.model();teacher.requires_grad_(False).eval()
        inputs=batch();full=tuple(x.clone() for x in inputs[:6])
        train_batch=tuple(inputs[:6])+ (self.labels,)
        args=SimpleNamespace(n_display=1000,rm_seed=1000001,rm_prob=1.,rm_modality_probs=[1.,0.,0.],epochs=20,
            use_label_fusion=False,gradient_accumulation_steps=1,alpha_supervision='distill')
        main.logger=logging.getLogger('E1-entry')
        opt=torch.optim.SGD(student.parameters(),lr=.001)
        with patch.object(main,'complete_alpha_reference',wraps=complete_alpha_reference) as reference,patch.object(student,'forward',wraps=student.forward) as forward:
            main.train_epoch(0,args,student,[train_batch],torch.device('cpu'),1,opt,None,0,
                label_input=inputs[6],label_mask=inputs[7],alpha_teacher=teacher)
            self.assertEqual(reference.call_count,1)
            for a,b in zip(reference.call_args.args[1],full):torch.testing.assert_close(a,b,rtol=0,atol=0)
            self.assertTrue((forward.call_args.args[0]==0).all())
            self.assertIn('alpha_reference',forward.call_args.kwargs)
        for a,b in zip(train_batch[:6],full):torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_cli_modes_and_conflicting_switches(self):
        import main
        base=['main.py','--do_train','--rm_prob','.5','--aligned']
        with patch.object(sys,'argv',base+['--alpha_supervision','mask']):self.assertEqual(main.get_args().alpha_supervision,'mask')
        invalid=[['--alpha_supervision','distill'],['--alpha_supervision','mask','--beta_gate'],
                 ['--alpha_supervision','mask','--mask_missing_mse'],['--alpha_distill_weight','nan']]
        for extra in invalid:
            with patch.object(sys,'argv',base+extra),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):main.get_args()

if __name__=='__main__':
    logging.disable(logging.CRITICAL)
    unittest.main(verbosity=2)
