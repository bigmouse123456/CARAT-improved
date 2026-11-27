import sys
from pathlib import Path
import unittest
import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from test_missing_isolation import make_model,batch
from models.models import CARAT
from models.beta_gate import MissingAwareBetaGate

class BetaGateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(9);np.random.seed(9)
        self.labels=torch.tensor([[1.,0.],[0.,1.],[1.,1.]])

    def pair(self):
        rng=torch.get_rng_state();base,configs,task=make_model(False)
        after=torch.get_rng_state();torch.set_rng_state(rng);task.beta_gate=True
        gated=CARAT(*configs,task)
        self.assertTrue(torch.equal(after,torch.get_rng_state()))
        for n,v in base.state_dict().items():torch.testing.assert_close(v,gated.state_dict()[n],rtol=0,atol=0)
        return base,gated

    def test_identity_initialization_all_seven_patterns(self):
        for pattern in ['TAV','TA','TV','AV','T','A','V']:
            base,gated=self.pair();inputs=batch();mask=[[x in pattern for x in 'TAV']]*3
            out=[]
            for m in [base,gated]:
                np.random.seed(10)
                result=m(*inputs,groundTruth_labels=self.labels,training=True,modality_available=mask)
                out.append((result[0],result[-1]))
            for a,b in zip(*out):torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_full_input_bypasses_trained_gate_loss_gradients_buffers(self):
        base,gated=self.pair();inputs=batch()
        with torch.no_grad():gated.reconstruction_source_gate.net[-1].bias.fill_(2)
        results=[]
        for m in [base,gated]:
            np.random.seed(11)
            loss,*_,score=m(*inputs,groundTruth_labels=self.labels,training=True,modality_available=[[1,1,1]]*3)
            loss.backward();results.append((loss,score))
        for a,b in zip(*results):torch.testing.assert_close(a,b,rtol=0,atol=0)
        for n,p in base.named_parameters():
            q=dict(gated.named_parameters())[n]
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
        for n,v in base.state_dict().items():torch.testing.assert_close(v,gated.state_dict()[n],rtol=0,atol=0)
        self.assertTrue(all(p.grad is None for p in gated.reconstruction_source_gate.parameters()))

    def test_trainable_all_patterns_and_hidden_layer_after_first_update(self):
        for pattern in ['TA','TV','AV','T','A','V']:
            _,m=self.pair();inputs=batch();mask=[[x in pattern for x in 'TAV']]*3
            opt=torch.optim.SGD(m.parameters(),lr=.1)
            for step in range(2):
                opt.zero_grad();loss,*_=m(*inputs,groundTruth_labels=self.labels,modality_available=mask)
                self.assertTrue(torch.isfinite(loss));loss.backward()
                grads=[p.grad for p in m.reconstruction_source_gate.parameters()]
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
                self.assertGreater(float(grads[-1].abs().sum()),0)
                if step==1:self.assertGreater(float(grads[0].abs().sum()),0)
                opt.step()

    def test_mixed_batch_full_sample_bypass_and_no_hard_mask(self):
        g=MissingAwareBetaGate(8)
        with torch.no_grad():g.net[-1].bias.fill_(1)
        alpha=[torch.randn(3,2,8) for _ in range(3)]
        mask=torch.tensor([[1,1,1],[0,1,1],[0,0,1]],dtype=torch.bool)
        w=g(alpha,mask)
        self.assertTrue(torch.equal(w[0],torch.ones(3,3)))
        self.assertTrue((w[1:]>1).all());self.assertTrue((w[1:]<2).all())

    def test_target_source_tva_order(self):
        _,m=self.pair();inputs=batch();records={k:[] for k in ['t','v','a']}
        handles=[]
        for k,layer in [('t',m.va2t),('v',m.ta2v),('a',m.tv2a)]:
            handles.append(layer.register_forward_hook(lambda mod,inp,out,k=k:records[k].append((inp[0].detach().clone(),out.detach().clone()))))
        gates=torch.tensor([[[.1,.2,.3],[.4,.5,.6],[.7,.8,.9]]]*3)
        class Fixed(nn.Module):
            def forward(self,alpha,available):return gates
        m.reconstruction_source_gate=Fixed()
        m(*inputs,groundTruth_labels=self.labels,training=False,modality_available=[[0,1,1]]*3)
        alpha=[records[k][0][1] for k in ['t','v','a']]
        for target,k in enumerate(['t','v','a']):
            expected=torch.cat([x*gates[:,target,source,None,None] for source,x in enumerate(alpha)],dim=-1)
            torch.testing.assert_close(records[k][1][0],expected,rtol=0,atol=0)
        for h in handles:h.remove()

    def test_native_checkpoint_loader_preserves_trained_gate(self):
        import copy
        _,trained=self.pair();_,loaded=self.pair()
        with torch.no_grad():
            trained.reconstruction_source_gate.net[-1].weight.fill_(.12)
            trained.reconstruction_source_gate.net[-1].bias.fill_(.31)
        loaded=CARAT.init_preweight(loaded,copy.deepcopy(trained.state_dict()))
        for n,v in trained.state_dict().items():
            torch.testing.assert_close(v,loaded.state_dict()[n],rtol=0,atol=0)

    def test_missing_raw_input_and_eval_labels_do_not_leak(self):
        _,m=self.pair();m.eval();inputs=batch();mask=[[0,1,1]]*3
        with torch.no_grad():
            m.reconstruction_source_gate.net[-1].bias.fill_(.2)
            a=m(*inputs,groundTruth_labels=self.labels,training=False,modality_available=mask)[-1]
            inputs[0].fill_(999)
            b=m(*inputs,groundTruth_labels=1-self.labels,training=False,modality_available=mask)[-1]
        torch.testing.assert_close(a,b,rtol=0,atol=0)

if __name__=='__main__':unittest.main(verbosity=2)
