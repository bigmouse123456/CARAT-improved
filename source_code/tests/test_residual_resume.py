"""CPU proof that explicit device migration restores optimizer and RNG streams."""
from pathlib import Path
import sys,tempfile,unittest,random,copy
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
import test_alpha_residual as residual_fixture
from utils.residual_receiver import residual_objective
from utils.residual_resume import restore_residual_training,PROTOCOL_KEYS
from train_alpha_residual import save_training

class ResumeTests(unittest.TestCase):
    def test_optimizer_rng_and_next_update_restored(self):
        fixture=residual_fixture.ResidualTests();fixture.setUp();receiver=fixture.receiver
        optimizer=torch.optim.AdamW(receiver.parameters,lr=1e-3,weight_decay=0.)
        mask=torch.tensor([[0,1,1],[1,0,1],[1,1,0]],dtype=torch.bool)
        loss,*_=residual_objective(fixture.call(mask),mask);loss.backward();optimizer.step();optimizer.zero_grad(set_to_none=True)
        loader=torch.Generator().manual_seed(57)
        plan={key:None for key in PROTOCOL_KEYS};plan.update(epochs=5,seed=1,physical_gpu=2)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'state.pt'
            save_training(path,receiver,optimizer,1,dict(epoch=1,score=.5),plan,loader)
            expected=(random.random(),np.random.random(),torch.rand(4),torch.rand(4,generator=loader))
            loss,*_=residual_objective(fixture.call(mask),mask);loss.backward();optimizer.step()
            expected_state={k:v.clone() for k,v in receiver.model.alpha_evidence_generator.state_dict().items()}
            changed_plan=dict(plan,physical_gpu=1)
            epoch,best=restore_residual_training(path,receiver,optimizer,loader,changed_plan)
            self.assertEqual(epoch,1);self.assertEqual(best['score'],.5)
            actual=(random.random(),np.random.random(),torch.rand(4),torch.rand(4,generator=loader))
            self.assertEqual(actual[:2],expected[:2])
            for a,b in zip(actual[2:],expected[2:]):self.assertTrue(torch.equal(a,b))
            optimizer.zero_grad(set_to_none=True);loss,*_=residual_objective(fixture.call(mask),mask);loss.backward();optimizer.step()
            for k,v in receiver.model.alpha_evidence_generator.state_dict().items():self.assertTrue(torch.equal(v,expected_state[k]),k)
            receiver.assert_unchanged()
            with self.assertRaisesRegex(ValueError,'protocol differs'):
                restore_residual_training(path,receiver,optimizer,loader,dict(changed_plan,seed=9))

if __name__=='__main__':unittest.main()
