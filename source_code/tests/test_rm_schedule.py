"""Tests of schedule budgets, reproducibility, and actual training-entry wiring."""
import contextlib
import io
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.rm_schedule import conditional_rm_probabilities as probs
from utils.random_missing import zero_random_modality

START=[1/3]*3
END=[.6,.2,.2]

def linear(e):return probs(e,20,'linear',None,START,END)

class ScheduleTests(unittest.TestCase):
    def test_endpoints(self):
        np.testing.assert_allclose(linear(0),START,rtol=0,atol=1e-15)
        np.testing.assert_allclose(linear(19),END,rtol=0,atol=1e-15)
    def test_normalization_monotonicity_and_mean_budget(self):
        q=np.array([linear(e) for e in range(20)])
        np.testing.assert_allclose(q.sum(1),1)
        self.assertTrue((q>=0).all())
        self.assertTrue((np.diff(q[:,0])>0).all())
        self.assertTrue((np.diff(q[:,1])<0).all())
        np.testing.assert_allclose(q.mean(0),[7/15,4/15,4/15])
    def test_fixed_sampling_remains_bitwise_unchanged(self):
        x=[torch.ones(32,2,3)]*3
        for fixed in [None,END]:
            old=zero_random_modality(*x,.5,np.random.default_rng(1),fixed)
            new=zero_random_modality(*x,.5,np.random.default_rng(1),probs(5,20,fixed_probs=fixed))
            self.assertTrue(np.array_equal(old[-1],new[-1]))
    def test_schedule_does_not_change_missing_sample_selection(self):
        x=[torch.ones(64,2,3)]*3
        for e in [0,5,10,19]:
            fixed=np.random.default_rng(np.random.SeedSequence([1000001,e]))
            scheduled=np.random.default_rng(np.random.SeedSequence([1000001,e]))
            for _ in range(3):
                a=zero_random_modality(*x,.5,fixed,END)[-1]
                b=zero_random_modality(*x,.5,scheduled,linear(e))[-1]
                self.assertTrue(np.array_equal(a.all(1),b.all(1)))
                if e==19:self.assertTrue(np.array_equal(a,b))
    def test_schedule_does_not_consume_global_rng(self):
        np.random.seed(11);state=np.random.get_state()
        linear(10)
        self.assertTrue(np.array_equal(state[1],np.random.get_state()[1]))
    def test_invalid_arguments(self):
        cases=[(-1,20,'fixed',None,None,None),(20,20,'fixed',None,None,None),
               (0,1,'linear',None,START,END),(0,20,'linear',END,START,END),
               (0,20,'fixed',None,START,None),(0,20,'linear',None,[.5,.5,.5],END),
               (0,20,'linear',None,[float('nan'),0,1],END),
               (0,20,'linear',None,None,END)]
        for values in cases:
            with self.subTest(values=values),self.assertRaises(ValueError):probs(*values)
    def test_training_entry_uses_epoch_probabilities(self):
        import main
        class SmallModel(torch.nn.Module):
            def __init__(self):
                super().__init__();self.p=torch.nn.Parameter(torch.tensor(.5));self.last_missing_metrics={}
            def forward(self,*inputs,groundTruth_labels,**kwargs):
                score=self.p.sigmoid().expand_as(groundTruth_labels)
                return self.p.square(),(score>.25).float(),groundTruth_labels,score
        args=SimpleNamespace(n_display=1000,rm_seed=1000001,rm_prob=.5,
            rm_modality_probs=None,rm_schedule='linear',rm_start_probs=START,rm_end_probs=END,
            epochs=20,use_label_fusion=False,gradient_accumulation_steps=1)
        inputs=(torch.ones(4,2,3),torch.ones(4,2),torch.ones(4,2,3),torch.ones(4,2),torch.ones(4,2,3),torch.ones(4,2),torch.ones(4,6))
        model=SmallModel();optimizer=torch.optim.SGD(model.parameters(),lr=.01)
        main.logger=logging.getLogger('schedule-test')
        for e in [0,10,19]:
            with patch.object(main,'zero_random_modality',wraps=zero_random_modality) as sampler:
                main.train_epoch(e,args,model,[inputs],torch.device('cpu'),1,optimizer,None,0,label_input=None,label_mask=None)
                np.testing.assert_allclose(sampler.call_args.args[-1],linear(e))
    def test_cli_disambiguation(self):
        import main
        args=['main.py','--do_train','--rm_prob','.5','--rm_schedule','linear','--rm_start_probs',*map(str,START),'--rm_end_probs',*map(str,END)]
        with patch.object(sys,'argv',args):
            parsed=main.get_args();self.assertEqual(parsed.rm_schedule,'linear')
            self.assertFalse(parsed.missing_isolation);self.assertFalse(parsed.use_label_fusion)
        with patch.object(sys,'argv',args+['--rm_modality_probs','.6','.2','.2']),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):main.get_args()

if __name__=='__main__':
    logging.disable(logging.CRITICAL)
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
