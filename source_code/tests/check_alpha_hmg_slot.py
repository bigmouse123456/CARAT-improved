"""Targeted mask, zero anchor, and EMA checks using a cheap synthetic receiver."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from models.alpha_es_neighbors import FrozenAlphaReplay
from models.alpha_hmg_slot import AlphaHMG
from models.joint_donor_es import joint_neighbors


def check():
    torch.manual_seed(12)
    torch.set_num_threads(2)
    m = nn.Module()
    for kind in ('text','audio','visual'):
        setattr(m,'proj_'+kind,nn.Linear(8,4)); setattr(m,'de_proj_'+kind,nn.Linear(4,8))
        setattr(m,kind+'_clf_weight',nn.Parameter(torch.rand(6,8)))
        for sign in ('pos','neg'):
            m.register_buffer(kind+'_'+sign+'_protos',torch.rand(6,4))
    for name in ('va2t','tv2a','ta2v'):
        setattr(m,name,nn.Linear(24,8))
    m.agg=nn.Linear(48,6); m.max_pool=nn.MaxPool1d(3); m.sigmoid=nn.Sigmoid()
    backend=FrozenAlphaReplay(m)
    net=AlphaHMG(hidden=8,width=8)
    bank_variant=AlphaHMG(hidden=8,width=8)
    bank_variant.install_bank(backend); bank_variant.install_classifier(backend)
    mask=torch.tensor([[1,0,0],[0,1,1],[1,1,1],[1,1,1],[1,1,0],[1,0,1],[0,1,0]],dtype=torch.bool)
    data=torch.randn(len(mask),3,6,8)
    own,pad=backend.components(data)
    key=backend.index_features(data.masked_fill(~mask[...,None,None],0.))
    base=backend.predict(own,pad)
    for model in (net,bank_variant):
        for arm in ('slot_missing','slot_all'):
            out,energy,count=model(backend,data,mask,own,pad,arm,key,True)
            torch.testing.assert_close(out['final'],base,rtol=0,atol=0)
            assert energy == 0 and torch.equal(count,joint_neighbors(key,mask,4).sum(-1))
            out['final'].mean().backward()
        assert model.last.weight.grad is not None and torch.isfinite(model.last.weight.grad).all()
    with torch.no_grad():
        net.last.bias.fill_(.2)
        captured=[]
        alpha=backend.alpha
        def capture(own,slot):
            captured.append(slot.detach().clone()); return alpha(own,slot)
        backend.alpha=capture
        net(backend,data,mask,own,pad,'slot_missing',key)
        delta=captured[-1]-pad
        torch.testing.assert_close(delta[~mask],torch.full_like(delta[~mask],.2))
        assert torch.count_nonzero(delta[mask]) == 0
        net(backend,data,mask,own,pad,'slot_all',key)
        delta=captured[-1]-pad
        assert torch.count_nonzero(delta[mask.all(1)]) == 0
        assert torch.count_nonzero(delta[mask & (mask.sum(1)==1)[:,None]]) == 0
        observed=mask&(mask.sum(1)==2)[:,None]
        torch.testing.assert_close(delta[observed],torch.full_like(delta[observed],.05))
        # Perturb absent slots without rebuilding padding: they cannot affect HMG context.
        net(backend,data.masked_fill(~mask[...,None,None],200.),mask,own,pad,'slot_all',key)
        torch.testing.assert_close(captured[-1],pad+delta)
        labels=torch.randint(0,2,(len(mask),6))
        original_bank=bank_variant.bank.clone()
        bank_variant.ema_update(backend,data,mask,labels,.99)
        one=bank_variant.bank.clone()
        bank_variant.bank.copy_(original_bank)
        bank_variant.ema_update(backend,data.masked_fill(~mask[...,None,None],999.),mask,labels,.99)
        torch.testing.assert_close(bank_variant.bank,one,rtol=0,atol=0)
        assert not torch.equal(one,original_bank)
    print('passed: exact C0, paired Top-4, mask routing, observed gate, hidden-token and EMA isolation, backward')


if __name__=='__main__':
    check()
