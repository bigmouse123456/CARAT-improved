"""CPU-only E1-add checks: exact additive objective, retained old loss and teacher wiring."""
from pathlib import Path
import sys,copy,logging,contextlib,io,tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from test_missing_isolation import make_model,batch
from models.models import CARAT
from utils.alpha_teacher import complete_alpha_reference,load_alpha_teacher

class AlphaAddTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(21);np.random.seed(21)
        self.labels=torch.tensor([[1.,0.],[0.,1.],[1.,1.]])

    def pair(self,weight=.3,aug_weight=.7):
        base,configs,task=make_model(False);task.aug_mse_weight=aug_weight
        task=copy.deepcopy(task);task.alpha_supervision='add';task.alpha_distill_weight=weight
        added=CARAT(*configs,task);added.load_state_dict(base.state_dict(),strict=True)
        return base,added,configs,task

    def test_original_losses_retained_and_extra_kd_not_scaled_by_aug_weight(self):
        for pattern in ['TAV','TA','TV','AV','T','A','V']:
            base,added,_,_=self.pair();inputs=batch();mask=[[m in pattern for m in 'TAV']]*3
            ref=tuple(torch.randn(3,2,8,requires_grad=True) for _ in range(3))
            np.random.seed(10);base_loss,*_=base(*inputs,groundTruth_labels=self.labels,modality_available=mask)
            np.random.seed(10);add_loss,*_=added(*inputs,groundTruth_labels=self.labels,modality_available=mask,alpha_reference=ref)
            for key in ['alpha_mse','recon_mse','beta_mse','contrastive_current_entries']:
                self.assertEqual(base.last_missing_metrics[key],added.last_missing_metrics[key])
            self.assertEqual(added.last_missing_metrics['alpha_original_mse'],base.last_missing_metrics['alpha_mse'])
            kd=added.last_missing_metrics['alpha_distill_mse']
            self.assertAlmostEqual(float(add_loss-base_loss),.3*kd,places=5)
            add_loss.backward();self.assertTrue(all(x.grad is None for x in ref))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in added.parameters() if p.grad is not None))
            for key,val in base.state_dict().items():torch.testing.assert_close(val,added.state_dict()[key],rtol=0,atol=0)

    def test_zero_kd_weight_recovers_baseline_loss_gradients_and_buffers(self):
        base,added,_,_=self.pair(weight=0)
        inputs=batch();mask=[[0,1,1]]*3;ref=tuple(torch.randn(3,2,8) for _ in range(3))
        outputs=[]
        for m in [base,added]:
            np.random.seed(10);loss,*_,scores=m(*inputs,groundTruth_labels=self.labels,modality_available=mask,alpha_reference=ref)
            loss.backward();outputs.append((loss,scores))
        for x,y in zip(*outputs):torch.testing.assert_close(x,y,rtol=0,atol=0)
        for (name,p),(name2,q) in zip(base.named_parameters(),added.named_parameters()):
            self.assertEqual(name,name2)
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
        for key,val in base.state_dict().items():torch.testing.assert_close(val,added.state_dict()[key],rtol=0,atol=0)

    def test_missing_reference_rejected_before_state_updates(self):
        _,added,_,_=self.pair();before={k:v.clone() for k,v in added.state_dict().items()}
        with self.assertRaises(ValueError):added(*batch(),groundTruth_labels=self.labels,modality_available=[[0,1,1]]*3)
        for key,val in before.items():torch.testing.assert_close(val,added.state_dict()[key],rtol=0,atol=0)

    def test_actual_add_training_entry_full_teacher_view_and_no_updates(self):
        import main
        _,student,_,_=self.pair();teacher,_,_=make_model(False);teacher.requires_grad_(False).eval()
        inputs=batch();full=[v.clone() for v in inputs[:6]];before={k:v.clone() for k,v in teacher.state_dict().items()}
        args=SimpleNamespace(n_display=1000,rm_seed=1000001,rm_prob=1.,rm_modality_probs=[1.,0.,0.],epochs=20,
            use_label_fusion=False,gradient_accumulation_steps=1,alpha_supervision='add')
        opt=torch.optim.SGD(student.parameters(),lr=.001);main.logger=logging.getLogger('E1-add-test')
        with patch.object(main,'complete_alpha_reference',wraps=complete_alpha_reference) as reference,patch.object(student,'forward',wraps=student.forward) as forward:
            main.train_epoch(0,args,student,[tuple(inputs[:6])+(self.labels,)],torch.device('cpu'),1,opt,None,0,
                 label_input=inputs[6],label_mask=inputs[7],alpha_teacher=teacher)
            self.assertEqual(reference.call_count,1)
            for x,y in zip(reference.call_args.args[1],full):torch.testing.assert_close(x,y,rtol=0,atol=0)
            self.assertTrue((forward.call_args.args[0]==0).all());self.assertIn('alpha_reference',forward.call_args.kwargs)
        for key,val in before.items():torch.testing.assert_close(val,teacher.state_dict()[key],rtol=0,atol=0)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_full_batch_no_teacher_needed_and_exact_original_loss(self):
        import main
        base,added,_,_=self.pair();inputs=batch();outputs=[]
        for model in [base,added]:
            np.random.seed(10);outputs.append(model(*inputs,groundTruth_labels=self.labels)[0])
        torch.testing.assert_close(*outputs,rtol=0,atol=0)
        args=SimpleNamespace(n_display=1000,rm_seed=1000001,rm_prob=0.,rm_modality_probs=None,epochs=20,
            use_label_fusion=False,gradient_accumulation_steps=1,alpha_supervision='add')
        opt=torch.optim.SGD(added.parameters(),lr=.001);main.logger=logging.getLogger('E1-add-full')
        with patch.object(main,'complete_alpha_reference',side_effect=AssertionError('teacher should be skipped')):
            main.train_epoch(0,args,added,[tuple(inputs[:6])+(self.labels,)],torch.device('cpu'),1,opt,None,0,
                 label_input=inputs[6],label_mask=inputs[7])

    def test_add_teacher_load_strict_frozen_and_rng_preserved(self):
        base,_,configs,task=self.pair()
        with tempfile.TemporaryDirectory() as d:
            checkpoint=Path(d)/'teacher.pt';torch.save(base.state_dict(),checkpoint)
            task.alpha_teacher_checkpoint=str(checkpoint);state=torch.get_rng_state()
            teacher,meta=load_alpha_teacher(task,torch.device('cpu'),lambda a:CARAT(*configs,a))
            self.assertTrue(torch.equal(state,torch.get_rng_state()));self.assertEqual(teacher.alpha_supervision,'none')
            self.assertFalse(teacher.training);self.assertTrue(all(not p.requires_grad for p in teacher.parameters()))
            for key,val in base.state_dict().items():torch.testing.assert_close(val,teacher.state_dict()[key],rtol=0,atol=0)

    def test_add_cli_and_conflicting_flags(self):
        import main
        base=['main.py','--do_train','--aligned','--rm_prob','.5','--alpha_supervision','add']
        with tempfile.TemporaryDirectory() as d:
            checkpoint=Path(d)/'teacher.pt';checkpoint.touch()
            valid=base+['--alpha_teacher_checkpoint',str(checkpoint),'--alpha_distill_weight','.3']
            with patch.object(sys,'argv',valid):
                parsed=main.get_args();self.assertEqual(parsed.alpha_supervision,'add');self.assertEqual(parsed.alpha_distill_weight,.3)
            for argv in [base,valid+['--beta_gate'],valid+['--missing_isolation'],valid+['--alpha_distill_weight','0']]:
                with patch.object(sys,'argv',argv),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):main.get_args()

if __name__=='__main__':
    logging.disable(logging.CRITICAL);unittest.main(verbosity=2)
