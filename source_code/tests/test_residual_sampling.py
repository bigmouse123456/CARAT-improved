"""R1-S training-entry wiring and exact R1-F compatibility."""
from pathlib import Path
import sys,unittest
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils.residual_sampling import sample_residual_batch,residual_pattern_probabilities
from utils.random_missing import zero_random_modality

class ResidualSamplingTests(unittest.TestCase):
    def make_batch(self,n):
        return (torch.ones(n,2,3),torch.ones(n,2,dtype=torch.long),
            torch.ones(n,2,4)*2,torch.ones(n,2,dtype=torch.long),
            torch.ones(n,2,5)*3,torch.ones(n,2,dtype=torch.long),torch.ones(n,6))
    def plan(self,double):return dict(rm_probability=.5,conditional_single_drop_TAV=[.6,.2,.2],double_missing_prob=double)
    def test_R1F_exact_historical_stream_and_tensor_order(self):
        a=np.random.default_rng(31);b=np.random.default_rng(31);batch=self.make_batch(64)
        for _ in range(12):
            actual,available=sample_residual_batch(batch,self.plan(0),a)
            text,audio,visual,expected=zero_random_modality(batch[0],batch[4],batch[2],.5,b,[.6,.2,.2])
            for first,second in zip((actual[0],actual[4],actual[2]),(text,audio,visual)):self.assertTrue(torch.equal(first,second))
            self.assertTrue(np.array_equal(available,expected));self.assertEqual(a.bit_generator.state,b.bit_generator.state)
            for index in [1,3,5,6]:self.assertIs(actual[index],batch[index])
    def test_R1S_expected_fractions_and_all_nonempty_patterns(self):
        torch.set_num_threads(2);n=120000;batch=self.make_batch(n)
        masked,available=sample_residual_batch(batch,self.plan(.2),np.random.default_rng(1000001))
        expected=residual_pattern_probabilities(self.plan(.2))
        self.assertTrue(available.any(1).all())
        for name,probability in expected.items():
            fraction=np.all(available==[m in name for m in 'TAV'],axis=1).mean()
            self.assertLess(abs(fraction-probability),.004,(name,fraction,probability))
        self.assertAlmostEqual(float((3-available.sum(1)).mean()),.6,delta=.008)
        for column,index in [(0,0),(1,4),(2,2)]:self.assertEqual(float(masked[index][~available[:,column]].abs().sum()),0.)
        for index in [1,3,5,6]:self.assertIs(masked[index],batch[index])
    def test_invalid_sampling_plan_rejected(self):
        for value in [-.1,1.1,float('nan')]:
            with self.assertRaises(ValueError):residual_pattern_probabilities(self.plan(value))

if __name__=='__main__':unittest.main()
