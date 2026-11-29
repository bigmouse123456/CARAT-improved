"""Train the direct alpha generator, original beta maps, and CARAT heads jointly."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import train_alpha_hmg_slot as hmg
from models.c0_gated_lsr import sample_gated_availability
from models.full_direct_alpha import FullDirectAlpha
from train_paired_heads import Trial as EvaluationTrial

ROOT = Path(__file__).resolve().parent.parent
ARM = 'full_direct'


class Trial(EvaluationTrial):
    def __init__(self, plan, device):
        hmg.Trial.__init__(self,plan,device)

    def adapter(self, variant=ARM):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.plan['seed'])
            return FullDirectAlpha(self.backend,self.plan['neighbor_count'],self.plan['retrieval_mix']).to(self.device)

    def keys(self, lsr, available, variant):
        return self.backend.index_features(lsr.masked_fill(~available[...,None,None],0.))

    def batch_inputs(self,data,zero,ids,mask):
        lsr = torch.where(mask[...,None,None],data['features'][ids].to(self.device),zero[ids].to(self.device))
        unused, padding = self.backend.components(lsr)
        return lsr, None, padding

    def load_selected(self, variant, net=None):
        return hmg.Trial.load_selected(self,variant,net)

    def verify(self):
        net = self.adapter()
        data = self.cache_split('valid')
        zero = self.load_zero('valid',data)
        ids = torch.arange(7)
        masks = torch.stack([self.mode_masks[m] for m in ('TAV','TA','TV','AV','T','A','V')])
        lsr,own,pad = self.batch_inputs(data,zero,ids,masks)
        keys = self.keys(lsr,masks,ARM)
        heads = [p for layer in net.beta for p in layer.parameters()]
        for cloned,m in zip(net.beta,('va2t','tv2a','ta2v')):
            assert all(torch.equal(x,y) and x.data_ptr()!=y.data_ptr()
                       for x,y in zip(cloned.parameters(),getattr(self.backend.model,m).parameters()))
        fused_beta = net.classify(lsr)
        torch.testing.assert_close(fused_beta,self.backend.predict_from_alpha(tuple(lsr.unbind(1))),atol=2e-7,rtol=1e-6)

        # Capture the literal tensor received by beta. Its only inputs must be generated alpha.
        received=[]
        hook=net.beta[0].register_forward_pre_hook(lambda _,args: received.append(args[0]))
        try:
            prob,alpha = net(self.backend,lsr,masks,own,pad,ARM,keys,True)
        finally:
            hook.remove()
        assert prob.shape==(7,6) and alpha.shape==(7,3,6,256)
        torch.testing.assert_close(received[0],torch.cat((alpha[:,0],alpha[:,2],alpha[:,1]),dim=-1))
        assert torch.isfinite(alpha).all() and (alpha.abs().sum((2,3))>0).all()
        # Exercise the inherited validation signature as well as the train path.
        diagnostic, _, counts = net(self.backend,lsr,masks,own,pad,ARM,keys,details=True)
        torch.testing.assert_close(diagnostic['final'],prob)
        assert counts.shape==masks.shape and (counts<=self.plan['neighbor_count']).all()
        true = data['features'][ids].to(self.device)
        labels = data['labels'][ids].to(self.device,dtype=prob.dtype)
        bce = F.binary_cross_entropy(prob,labels)
        reconstruction = F.mse_loss(alpha[~masks],true[~masks])
        gs=torch.autograd.grad(bce+reconstruction,(net.first.in_proj_weight,*heads,net.weights[0],net.outputs[0].weight))
        assert all(torch.isfinite(g).all() and g.abs().sum()>0 for g in gs)
        # Changing a hidden target never changes alpha when prototype padding and masks are held constant.
        hidden = lsr.masked_fill(~masks[...,None,None],12345.)
        torch.testing.assert_close(net(self.backend,hidden,masks,None,pad,ARM,keys,True)[1],alpha,atol=0,rtol=0)
        with torch.no_grad():
            only_a = self.mode_masks['A'].expand(len(ids),-1)
            x,_,p = self.batch_inputs(data,zero,ids,only_a)
            k=self.keys(x,only_a,ARM)
            y=net.generate(self.backend,x,only_a,p,k)
            x_changed=x.clone()
            x_changed[:,1]*=-.25
            z=net.generate(self.backend,x_changed,only_a,p,k)
            assert not torch.allclose(y[:,1],z[:,1])
            before=net.bank.clone()
            net.ema_update(self.backend,x,only_a,labels,self.plan['ema_rate'])
            assert torch.equal(net.bank[[0,2]],before[[0,2]]) and not torch.equal(net.bank[1],before[1])
        self.frontend.assert_unchanged()
        hmg.write(ROOT/f'preflight-{self.device.type}.json',dict(direct_alpha=True,all_seven_masks=True,
            c0_beta_initial_output=True,gradients_to_beta_and_alpha=True,validation_interface=True,hidden_feature_isolation=True,
            only_a_reads_itself=True,observed_only_ema=True))
        self.progress('prepared')

    def train_full(self):
        train, valid = self.cache_split('train'),self.cache_split('valid')
        zero, zero_valid = self.load_zero('train',train),self.load_zero('valid',valid)
        net = self.adapter()
        downstream = list(net.beta.parameters())+list(net.weights)+list(net.agg.parameters())
        dst = {id(p) for p in downstream}
        params = list(net.parameters())
        opt = torch.optim.AdamW([{'params':[p for p in params if id(p) not in dst],'lr':self.plan['lr']},
                                 {'params':downstream,'lr':self.plan['beta_lr']}],weight_decay=0.)
        folder = self.arm_dir(ARM)
        folder.mkdir(parents=True,exist_ok=False)
        gen = torch.Generator().manual_seed(self.plan['seed'])
        rows = []
        best_epoch,best_score=0,-1.
        for epoch in range(1,self.plan['epochs']+1):
            net.train()
            rng=np.random.default_rng(np.random.SeedSequence([1000000+self.plan['seed'],epoch-1]))
            pair=hashlib.sha256()
            meter=[]
            steps=len(zero)//self.width
            self.progress('training',arm=ARM,epoch=epoch,step=0,total_steps=steps)
            for step,ids in enumerate(torch.randperm(len(zero),generator=gen).split(self.width),1):
                if len(ids)!=self.width: break
                self.pacer.begin()
                mask=sample_gated_availability(len(ids),self.plan,rng,self.device)
                pair.update(ids.numpy().tobytes())
                pair.update(mask.cpu().numpy().tobytes())
                lsr,own,pad=self.batch_inputs(train,zero,ids,mask)
                probability,alpha=net(self.backend,lsr,mask,own,pad,ARM,self.keys(lsr,mask,ARM),True)
                labels=train['labels'][ids].to(self.device,dtype=probability.dtype)
                bce=F.binary_cross_entropy(probability,labels)
                missing=~mask
                complete=train['features'][ids].to(self.device)
                mse=F.mse_loss(alpha[missing],complete[missing]) if bool(missing.any()) else alpha.sum()*0.
                loss=bce+self.plan['reconstruction_weight']*mse
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
                net.ema_update(self.backend,lsr,mask,labels,self.plan['ema_rate'])
                meter.append((float(bce.detach()),float(mse.detach())))
                if step%50==0: self.progress('training',arm=ARM,epoch=epoch,step=step,total_steps=steps)
                self.pacer.finish()
            with torch.no_grad():
                validation=self.mixed_eval(valid,zero_valid,ARM,'validation',net)
            score=hmg.legacy.missing_score(validation)
            if score>best_score:
                best_epoch,best_score=epoch,score
                hmg.save_state(folder/'best.pt',net.state_dict())
            metrics=np.mean(meter,axis=0)
            rows.append(dict(epoch=epoch,bce=float(metrics[0]),missing_mse=float(metrics[1]),
                training_order_and_mask_sha256=pair.hexdigest(),validation=validation,validation_mixed_missing=score))
            hmg.write(folder/'history.json',rows)
            hmg.save_state(folder/'latest.pt',dict(epoch=epoch,model=net.state_dict(),optimizer=opt.state_dict(),
                                                  generator=gen.get_state(),best_epoch=best_epoch,best_score=best_score))
            self.progress('epoch_completed',arm=ARM,epoch=epoch,score=score,best_epoch=best_epoch)
            if epoch>=self.plan['minimum_epochs'] and epoch-best_epoch>=self.plan['patience']: break
        self.frontend.assert_unchanged()
        hmg.write(folder/'selection.json',dict(epoch=best_epoch,score=best_score,trained_epochs=epoch,
            checkpoint_sha256=hmg.legacy.digest(folder/'best.pt'),validation=rows[best_epoch-1]['validation']))
        self.progress('selected',arm=ARM,epoch=best_epoch,trained_epochs=epoch,score=best_score)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('operation',choices=('cpu-check','prepare','train','test'))
    p.add_argument('seed',type=int)
    p.add_argument('arm',nargs='*')
    args=p.parse_args()
    plan=json.loads((ROOT/'plan.json').read_text())
    assert args.seed in plan['seeds']
    plan['seed']=args.seed
    torch.set_num_threads(4)
    if args.operation=='cpu-check':
        device=torch.device('cpu')
    else:
        assert os.environ['CUDA_VISIBLE_DEVICES']==plan['physical_gpu_uuid']
        device=torch.device('cuda:0')
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(plan['allocator_fraction'],device)
    trial=Trial(plan,device)
    if args.operation in ('cpu-check','prepare'): trial.verify()
    elif args.operation=='train': trial.train_full()
    else: trial.final_test()


if __name__=='__main__':
    main()
