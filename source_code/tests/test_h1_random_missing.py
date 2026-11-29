"""H1 coverage, legacy RNG equivalence, CLI isolation and actual CPU train-entry checks."""
import contextlib
import importlib.util
import io
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from utils.random_missing import zero_random_modality,rm_pattern_probabilities
from utils.rm_schedule import conditional_rm_probabilities
from test_missing_isolation import make_model,batch
spec=importlib.util.spec_from_file_location('pre_h1_rm',ROOT/'tests/fixtures/random_missing_pre_h1.py')
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
BIAS=[.6,.2,.2]
PATTERNS={'TAV':(1,1,1),'TA':(1,1,0),'TV':(1,0,1),'AV':(0,1,1),
          'T':(1,0,0),'A':(0,1,0),'V':(0,0,1)}


class H1Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(29);np.random.seed(29)

    def test_zero_double_matches_frozen_legacy_outputs_and_rng_across_batches(self):
        for probability in [0.,.5,1.]:
            for probs in [None,BIAS,[1.,0.,0.]]:
                for explicit in [False,True]:
                    old_rng=np.random.default_rng(np.random.SeedSequence([1000001,3]))
                    new_rng=np.random.default_rng(np.random.SeedSequence([1000001,3]))
                    for n in [1,64,7,0,32]:
                        x=[torch.arange(n*6,dtype=torch.float32).reshape(n,2,3)+i+1 for i in range(3)]
                        old=legacy.zero_random_modality(*x,probability,old_rng,probs)
                        kwargs={'double_missing_prob':0.} if explicit else {}
                        new=zero_random_modality(*x,probability,new_rng,probs,**kwargs)
                        for a,b in zip(old[:3],new[:3]):torch.testing.assert_close(a,b,rtol=0,atol=0)
                        np.testing.assert_array_equal(old[3],new[3])
                        self.assertEqual(old_rng.bit_generator.state,new_rng.bit_generator.state)

    def test_h1_empirical_seven_pattern_distribution(self):
        n=150000
        x=[torch.ones(n,1,1)]*3
        available=zero_random_modality(*x,.5,np.random.default_rng(211),BIAS,.2)[-1]
        expected={'TAV':.5,'TA':.08,'TV':.08,'AV':.24,'T':1/30,'A':1/30,'V':1/30}
        for name,pattern in PATTERNS.items():
            actual=np.all(available==pattern,axis=1).mean()
            self.assertAlmostEqual(actual,expected[name],delta=.004)
        self.assertTrue(available.any(1).all())
        self.assertAlmostEqual(float((~available).sum(1).mean()),.6,delta=.01)

    def test_double_only_retains_exactly_one_uniform_source(self):
        n=12000;x=[torch.ones(n,1,1)]*3
        available=zero_random_modality(*x,1.,np.random.default_rng(51),[1.,0.,0.],1.)[-1]
        np.testing.assert_array_equal(available.sum(1),np.ones(n))
        np.testing.assert_allclose(available.mean(0),[1/3]*3,atol=.015,rtol=0)

    def test_single_bias_does_not_bias_double_survivor(self):
        n=15000;x=[torch.ones(n,1,1)]*3
        available=zero_random_modality(*x,1.,np.random.default_rng(19),[1.,0.,0.],.4)[-1]
        singles=available.sum(1)==2;doubles=available.sum(1)==1
        np.testing.assert_array_equal(available[singles],np.tile([False,True,True],(singles.sum(),1)))
        np.testing.assert_allclose(available[doubles].mean(0),[1/3]*3,atol=.025,rtol=0)

    def test_mask_order_inputs_and_gradients_are_preserved(self):
        x=[(torch.arange(120,dtype=torch.float32).reshape(20,2,3)+10*i+1).requires_grad_() for i in range(3)]
        snapshots=[v.detach().clone() for v in x]
        result=zero_random_modality(*x,1.,np.random.default_rng(3),BIAS,.6)
        available=result[-1]
        self.assertEqual(available.dtype,np.bool_)
        for i,value in enumerate(result[:3]):
            observed=torch.as_tensor(available[:,i])
            torch.testing.assert_close(value[observed],snapshots[i][observed],rtol=0,atol=0)
            self.assertEqual(float(value[~observed].abs().sum()),0.)
            torch.testing.assert_close(x[i],snapshots[i],rtol=0,atol=0)
        sum(v.sum() for v in result[:3]).backward()
        for i,value in enumerate(x):
            expected=torch.as_tensor(available[:,i]).float()[:,None,None].expand_as(value)
            torch.testing.assert_close(value.grad,expected,rtol=0,atol=0)

    def test_zero_sample_probability_and_empty_batches_do_not_consume_rng(self):
        rng=np.random.default_rng(4);state=rng.bit_generator.state
        x=[torch.ones(5,2,3)]*3
        actual=zero_random_modality(*x,0.,rng,BIAS,1.)
        self.assertTrue(actual[-1].all());self.assertEqual(state,rng.bit_generator.state)
        empty=[torch.ones(0,2,3)]*3
        self.assertEqual(zero_random_modality(*empty,.5,rng,BIAS,.2)[-1].shape,(0,3))
        self.assertEqual(state,rng.bit_generator.state)

    def test_dedicated_reproducible_rng_leaves_global_rng_untouched(self):
        x=[torch.ones(64,2,3)]*3
        np_state=np.random.get_state();torch_state=torch.get_rng_state()
        first=zero_random_modality(*x,.5,np.random.default_rng(np.random.SeedSequence([1000001,0])),BIAS,.2)[-1]
        again=zero_random_modality(*x,.5,np.random.default_rng(np.random.SeedSequence([1000001,0])),BIAS,.2)[-1]
        next_epoch=zero_random_modality(*x,.5,np.random.default_rng(np.random.SeedSequence([1000001,1])),BIAS,.2)[-1]
        np.testing.assert_array_equal(first,again)
        self.assertFalse(np.array_equal(first,next_epoch))
        current=np.random.get_state()
        self.assertEqual(np_state[0],current[0]);np.testing.assert_array_equal(np_state[1],current[1])
        self.assertEqual(np_state[2:],current[2:]);self.assertTrue(torch.equal(torch_state,torch.get_rng_state()))

    def test_invalid_values_rejected_before_rng_draws(self):
        x=[torch.ones(3,2,3)]*3
        for p,d,probs in [(-.1,.2,BIAS),(float('nan'),.2,BIAS),(.5,-.1,BIAS),(.5,1.1,BIAS),
                (.5,float('nan'),BIAS),(.5,float('inf'),BIAS),(.5,.2,[.6,.2]),
                (.5,.2,[1.,1.,1.]),(.5,.2,[-1.,1.,1.]),(.5,.2,[float('nan'),.2,.2])]:
            rng=np.random.default_rng(1);before=rng.bit_generator.state
            with self.subTest(p=p,d=d,probs=probs),self.assertRaises(ValueError):
                zero_random_modality(*x,p,rng,probs,d)
            self.assertEqual(before,rng.bit_generator.state)
        with self.assertRaises(ValueError):zero_random_modality(x[0],x[1][:2],x[2],.5,np.random.default_rng(1),BIAS,.2)

    def test_expected_probabilities_and_budgets(self):
        expected=rm_pattern_probabilities(.5,BIAS,.2)
        for name,value in {'TAV':.5,'TA':.08,'TV':.08,'AV':.24,'T':1/30,'A':1/30,'V':1/30}.items():
            self.assertAlmostEqual(expected[name],value)
        self.assertAlmostEqual(sum(expected.values()),1.)
        old=rm_pattern_probabilities(.5,BIAS,0.)
        self.assertAlmostEqual(old['AV'],.3);self.assertEqual(old['T'],0.)
        for p,d in [(0.,.2),(1.,1.)]:self.assertAlmostEqual(sum(rm_pattern_probabilities(p,None,d).values()),1.)
        for d in [float('nan'),-.1,2.]:
            with self.assertRaises(ValueError):rm_pattern_probabilities(.5,BIAS,d)

    def test_cli_minimal_h1_and_legacy_defaults(self):
        import main
        argv=['main.py','--do_train','--aligned','--rm_prob','.5','--rm_modality_probs','.6','.2','.2',
              '--double_missing_prob','.2']
        with patch.object(sys,'argv',argv):
            args=main.get_args()
        self.assertEqual(args.double_missing_prob,.2);self.assertEqual(args.rm_schedule,'fixed')
        self.assertEqual(args.alpha_generator,'none');self.assertEqual(args.alpha_supervision,'none')
        self.assertFalse(args.beta_gate or args.conditional_proto or args.missing_isolation or args.use_label_fusion)
        for extra in [['--alpha_generator','control'],['--alpha_generator','cross_attention'],['--alpha_supervision','mask'],
                      ['--beta_gate'],['--conditional_proto'],['--use_label_fusion'],['--missing_isolation'],
                      ['--isolate_prototypes'],['--isolate_queue'],['--mask_missing_mse'],
                      ['--rm_schedule','linear'],['--rm_prob','0'],['--double_missing_prob','nan'],
                      ['--double_missing_prob','-1'],['--double_missing_prob','1.1']]:
            with self.subTest(extra=extra),patch.object(sys,'argv',argv+extra),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):main.get_args()
        with patch.object(sys,'argv',['main.py','--do_train']):self.assertEqual(main.get_args().double_missing_prob,0.)

    def test_double_zero_retains_dynamic_schedule_cli(self):
        import main
        argv=['main.py','--do_train','--rm_prob','.5','--rm_schedule','linear',
              '--rm_start_probs',*map(str,[1/3]*3),'--rm_end_probs',*map(str,BIAS),'--double_missing_prob','0']
        with patch.object(sys,'argv',argv):args=main.get_args()
        self.assertEqual(args.double_missing_prob,0.);self.assertEqual(args.rm_schedule,'linear')
        for epoch in [0,10,19]:
            probs=conditional_rm_probabilities(epoch,20,'linear',None,[1/3]*3,BIAS)
            x=[torch.ones(20,2,3)]*3
            old=legacy.zero_random_modality(*x,.5,np.random.default_rng(epoch),probs)
            new=zero_random_modality(*x,.5,np.random.default_rng(epoch),probs,0.)
            np.testing.assert_array_equal(old[-1],new[-1])

    def test_actual_carat_training_entry_double_masks_optimizer_and_logging(self):
        import main
        # Keep queue larger than the synthetic minibatch's 12*2*9 entries,
        # matching the production relationship (64*6*9 < 8192).
        model,_,_=make_model(False,queue=512)
        inputs=batch();labels=torch.tensor([[1.,0.],[0.,1.],[1.,1.]])
        minibatch=tuple(torch.cat([value]*4) for value in inputs[:6])+(torch.cat([labels]*4),)
        snapshots=[value.clone() for value in minibatch]
        args=SimpleNamespace(n_display=1000,rm_seed=1000001,rm_prob=1.,rm_modality_probs=BIAS,
            double_missing_prob=1.,rm_schedule='fixed',epochs=20,use_label_fusion=False,
            gradient_accumulation_steps=1,alpha_supervision='none',lr=.001,warmup_proportion=.1)
        optimizer,scheduler,model=main.prep_optimizer(args,model,5100)
        before={name:value.detach().clone() for name,value in model.named_parameters()}
        seen=[];finite_gradients=[]
        def observe(module,args_in,kwargs):
            available=kwargs['modality_available'];seen.append(available.copy())
            self.assertTrue((available.sum(1)==1).all())
            for column,index in [(0,0),(1,4),(2,2)]:
                self.assertEqual(float(args_in[index][~available[:,column]].abs().sum()),0.)
            for index in [1,3,5]:torch.testing.assert_close(args_in[index],snapshots[index],rtol=0,atol=0)
            self.assertNotIn('alpha_reference',kwargs)
        handle=model.register_forward_pre_hook(observe,with_kwargs=True)
        grad_handles=[value.register_hook(lambda grad:finite_gradients.append(bool(torch.isfinite(grad).all())))
                      for value in model.parameters() if value.requires_grad]
        main.logger=logging.getLogger('h1-cpu-integration')
        try:
            with patch.object(main.logger,'info') as log,patch.object(main,'complete_alpha_reference',side_effect=AssertionError('H1 has no teacher')):
                result=main.train_epoch(0,args,model,[minibatch]*2,torch.device('cpu'),1,optimizer,scheduler,0,
                                       label_input=inputs[6],label_mask=inputs[7])
                messages=[call.args[0]%call.args[1:] for call in log.call_args_list]
        finally:
            handle.remove()
            for handle in grad_handles:handle.remove()
        self.assertEqual(len(seen),2);self.assertEqual(result[1].shape,(24,2))
        self.assertTrue(np.isfinite(result[0]));self.assertTrue(finite_gradients and all(finite_gradients))
        self.assertTrue(any(not torch.equal(value,before[name]) for name,value in model.named_parameters()))
        self.assertTrue(any(state.get('step')==2 for state in optimizer.state.values()))
        self.assertEqual(model.alpha_generator_mode,'none');self.assertEqual(model.alpha_supervision,'none')
        combined=np.concatenate(seen)
        self.assertEqual(set(map(tuple,combined)),{(True,False,False),(False,True,False),(False,False,True)})
        self.assertTrue(any('RM patterns epoch 1:' in line and 'average_missing_modalities=2.0' in line for line in messages))
        for x,y in zip(minibatch,snapshots):torch.testing.assert_close(x,y,rtol=0,atol=0)


if __name__=='__main__':
    unittest.main(verbosity=2)
