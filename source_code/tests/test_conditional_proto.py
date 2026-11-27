import copy
from pathlib import Path
import sys
import unittest
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from test_missing_isolation import make_model,batch
from models.models import CARAT
from models.conditional_proto import ConditionalPrototypeQuery

class C1Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(7);np.random.seed(7)
        self.labels=torch.tensor([[1.,0.],[0.,1.],[1.,1.]])

    def pair(self,isolation=False):
        state=torch.get_rng_state();base,configs,task=make_model(isolation)
        torch.set_rng_state(state);task.conditional_proto=True
        c1=CARAT(*configs,task)
        for n,v in base.state_dict().items():
            torch.testing.assert_close(v,c1.state_dict()[n],rtol=0,atol=0)
        return base,c1

    def seed_prototypes(self,model):
        with torch.no_grad():
            for n,b in model.named_buffers():
                if 'protos' in n:b.copy_(torch.randn_like(b))

    def test_all_observed_exact_training_eval_gradients_buffers_rng(self):
        for training in [False,True]:
            base,c1=self.pair();inputs=batch();state=torch.get_rng_state();results=[]
            for m in [base,c1]:
                m.train(training);torch.set_rng_state(state);np.random.seed(10)
                out=m(*inputs,groundTruth_labels=self.labels,training=training,
                      modality_available=[[1,1,1]]*3)
                if training:out[0].backward()
                results.append((out[-1],out[0],torch.get_rng_state()))
            torch.testing.assert_close(results[0][0],results[1][0],rtol=0,atol=0)
            self.assertTrue(torch.equal(results[0][2],results[1][2]))
            if training:
                torch.testing.assert_close(results[0][1],results[1][1],rtol=0,atol=0)
                params=dict(c1.named_parameters())
                for n,p in base.named_parameters():
                    if p.grad is not None:torch.testing.assert_close(p.grad,params[n].grad,rtol=0,atol=0)
            for n,v in base.state_dict().items():
                torch.testing.assert_close(v,c1.state_dict()[n],rtol=0,atol=0)

    def test_query_source_order_and_no_missing_source_leak(self):
        q=ConditionalPrototypeQuery(4);lat=[torch.randn(3,2,4) for _ in range(3)]
        avail=torch.tensor([[0,1,1],[1,0,0],[0,0,1]],dtype=torch.bool)
        actual=q(lat,avail)
        torch.testing.assert_close(actual[0][0],torch.nn.functional.normalize((lat[1][0]+lat[2][0])/2,dim=-1))
        torch.testing.assert_close(actual[0][2],torch.nn.functional.normalize(lat[2][2],dim=-1))
        changed=[v.masked_fill(~avail[:,i,None,None],999) for i,v in enumerate(lat)]
        for a,b in zip(actual,q(changed,avail)):torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_seven_patterns_backward_and_missing_query_gradients(self):
        for isolation in [False,True]:
            for pattern in ['TAV','TA','TV','AV','T','A','V']:
                _,m=self.pair(isolation);self.seed_prototypes(m)
                mask=torch.tensor([[x in pattern for x in 'TAV']]*3)
                loss,*_=m(*batch(),groundTruth_labels=self.labels,modality_available=mask)
                self.assertTrue(torch.isfinite(loss));loss.backward()
                for target in range(3):
                    for source in range(3):
                        if target==source:continue
                        grad=m.prototype_query.maps[f'{source}to{target}'].grad
                        if not mask[0,target] and mask[0,source]:
                            self.assertIsNotNone(grad);self.assertGreater(float(grad.abs().sum()),0)
                        elif grad is not None:self.assertEqual(float(grad.abs().sum()),0)

    def test_missing_content_and_labels_do_not_affect_eval(self):
        _,m=self.pair();self.seed_prototypes(m);m.eval();inputs=batch()
        mask=torch.tensor([[0,1,1]]*3)
        with torch.no_grad():
            a=m(*inputs,groundTruth_labels=self.labels,training=False,modality_available=mask)[-1]
            inputs[0].fill_(999)
            b=m(*inputs,groundTruth_labels=1-self.labels,training=False,modality_available=mask)[-1]
        torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_available_evidence_changes_missing_query(self):
        q=ConditionalPrototypeQuery(4);lat=[torch.randn(2,2,4) for _ in range(3)]
        mask=torch.tensor([[0,1,1]]*2,dtype=torch.bool)
        a=q(lat,mask)[0];lat[1]=lat[1]+torch.randn_like(lat[1])*2
        self.assertFalse(torch.equal(a,q(lat,mask)[0]))

if __name__=='__main__':unittest.main(verbosity=2)
