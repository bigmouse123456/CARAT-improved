"""R1-F diagnostic: immutable fixed-RM C0 receiver, zero-init label-conditioned alpha residuals only.

Run from a frozen experiment snapshot using --run-dir. Selection deliberately
uses the complete, ordered validation set and six missing modes, NOT the
historical author full-input shuffle/drop protocol. Test is evaluated only once
at the validation-selected checkpoint. This is not a paired G2 ablation.
"""
from pathlib import Path
import argparse, copy, hashlib, json, os, random, sys, time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, average_precision_score
import main
from dataloaders.cmu_dataloader import AlignedMoseiDataset
from utils.frozen_receiver import (PREFIX, receiver_digest,
                                    assert_replacement, gradient_diagnostics)
from utils.residual_sampling import sample_residual_batch,residual_pattern_probabilities
from utils.residual_resume import restore_residual_training
from models.alpha_residual import LabelResidualCompensator
from utils.residual_receiver import (ResidualReceiver, residual_objective, residual_samples, sample_summary)

MODES = ['TAV','TA','TV','AV','T','A','V']

def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False));temporary.replace(path)

def log(event, **values):
    print(json.dumps(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'),event=event,**values),allow_nan=False),flush=True)

class Pacer:
    def __init__(self,device):
        self.device=device;self.fraction=float(os.environ.get('CARAT_GPU_ACTIVE_FRACTION','1'))
        if not 0<self.fraction<=1:raise ValueError('Invalid active fraction')
    def begin(self):
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        self.started=time.monotonic()
    def finish(self):
        if self.device.type=='cuda':
            torch.cuda.synchronize(self.device)
            time.sleep(max(0.,(time.monotonic()-self.started)*(1/self.fraction-1)))


def construct(run, device):
    plan=json.loads((run/'plan.json').read_text())
    assert hashlib.sha256((run/'shared-test-masks.npz').read_bytes()).hexdigest()==plan['shared_test_masks_sha256']
    command=plan['c0_command'][3:].copy()
    for flag in ['--text_model','--visual_model','--audio_model']:
        command[command.index(flag)+1]=str(Path(__file__).resolve().parent/'models/configs')
    command[command.index('--output_dir')+1]=str(run/'unused-main-output')
    previous=sys.argv;sys.argv=['main.py']+command+['--alpha_generator','cross_attention']
    try:args=main.get_args()
    finally:sys.argv=previous
    args.gpu_id=str(plan['physical_gpu'])
    assert args.rm_prob==plan['rm_probability']
    assert args.rm_modality_probs==plan['conditional_single_drop_TAV']
    assert args.rm_seed==plan['rm_seed']
    args.double_missing_prob=plan.get('double_missing_prob',0.)
    residual_pattern_probabilities(plan)  # validate standalone R1 sampling protocol
    state=torch.load(plan['c0_checkpoint'],map_location='cpu',weights_only=True)
    digest=hashlib.sha256(Path(plan['c0_checkpoint']).read_bytes()).hexdigest()
    assert digest==plan['c0_checkpoint_sha256']
    random.seed(plan['seed']);np.random.seed(plan['seed']);torch.manual_seed(plan['seed'])
    if device.type=='cuda':torch.cuda.manual_seed_all(plan['seed'])
    model=main.build_carat(args)
    model.alpha_evidence_generator=LabelResidualCompensator(args.hidden_size,args.num_classes,128,4)
    loaded=model.load_state_dict(state,strict=False)
    assert not loaded.unexpected_keys
    assert set(loaded.missing_keys)=={k for k in model.state_dict() if k.startswith(PREFIX)}
    for name,value in state.items():assert torch.equal(value,model.state_dict()[name]),name
    model.to(device);receiver=ResidualReceiver(model)
    return plan,args,receiver


def arrays(stages):
    return dict(labels=stages['labels'].detach().cpu().numpy(),
        scores=stages['scores'].detach().cpu().numpy(),
        alpha_logits=torch.stack(stages['alpha_logits'],dim=-1).detach().cpu().numpy(),
        beta_logits=torch.stack(stages['beta_logits'],dim=-1).detach().cpu().numpy(),
        available=stages['available'].detach().cpu().numpy(),
        delta_l2=torch.stack([x.detach().norm(dim=-1) for x in stages['delta']],dim=1).cpu().numpy(),
        delta_relative_l2=torch.stack([d.detach().norm(dim=-1)/(a.detach().norm(dim=-1)+1e-8)
            for d,a in zip(stages['delta'],stages['original_alpha'])],dim=1).cpu().numpy())

def score_row(data, condition, enabled):
    labels=data['labels'];scores=data['scores'];alpha=data['alpha_logits'];beta=data['beta_logits']
    metric=lambda y,p:float(f1_score(y,p,average='micro',zero_division=0))
    selected=~data['available']
    return dict(condition=condition,generator_enabled=enabled,residual_enabled=enabled,samples=len(labels),
        residual_absolute=sample_summary(data['delta_l2'][selected].reshape(-1)),
        residual_relative=sample_summary(data['delta_relative_l2'][selected].reshape(-1)),
        micro_f1=metric(labels,scores>.25),
        macro_ap=float(average_precision_score(labels,scores,average='macro')),
        alpha_pooled_micro_f1=metric(labels,alpha.max(-1)>np.log(.25/.75)),
        beta_pooled_micro_f1=metric(labels,beta.max(-1)>np.log(.25/.75)),
        alpha_modality_micro_f1={m:metric(labels,alpha[...,i]>np.log(.25/.75)) for i,m in enumerate('TAV')},
        beta_modality_micro_f1={m:metric(labels,beta[...,i]>np.log(.25/.75)) for i,m in enumerate('TAV')})


def evaluate(receiver, dataset, li, lm, device, destination, enabled_values=(False,True), masks=None):
    destination.mkdir(parents=True,exist_ok=True)
    if masks is None:masks={name:np.tile([m in name for m in 'TAV'],(len(dataset),1)) for name in MODES}
    loader=DataLoader(dataset,batch_size=64,shuffle=False,drop_last=False,num_workers=0)
    rows=[];pacer=Pacer(device)
    for condition,mask in masks.items():
        assert mask.shape==(len(dataset),3) and mask.any(1).all()
        collected={flag:[] for flag in enabled_values};offset=0
        # Label-specific statistics pooled over sample and feature axes. Raw
        # logits are also saved; these summaries alone cannot establish causality.
        stats={flag:{m:dict(count=0,sum=np.zeros(receiver.model.num_classes),
            sumsq=np.zeros(receiver.model.num_classes),norm=np.zeros(receiver.model.num_classes))
            for m in 'TAV'} for flag in enabled_values}
        delta_norm={m:0. for m in 'TAV'};delta_count=0
        with torch.no_grad():
            for raw in loader:
                pacer.begin();batch=tuple(x.to(device) for x in raw);size=len(batch[0])
                available=torch.as_tensor(mask[offset:offset+size],dtype=torch.bool,device=device)
                outputs={}
                for enabled in enabled_values:
                    stages=receiver.forward(batch,li,lm,available,enabled)
                    assert torch.isfinite(stages['scores']).all()
                    outputs[enabled]=stages;collected[enabled].append(arrays(stages))
                    for i,m in enumerate('TAV'):
                        a=stages['alpha'][i].double();item=stats[enabled][m]
                        item['count']+=size
                        item['sum']+=a.sum((0,2)).cpu().numpy()
                        item['sumsq']+=a.square().sum((0,2)).cpu().numpy()
                        item['norm']+=a.norm(dim=-1).sum(0).cpu().numpy()
                if False in outputs and True in outputs:
                    assert_replacement(outputs[True],outputs[False],available)
                    delta=outputs[True]['beta_input']-outputs[False]['beta_input']
                    for i,m in enumerate('TAV'):
                        actual=outputs[True]['beta'][i]-outputs[False]['beta'][i]
                        mapping=getattr(receiver.model,('va2t','tv2a','ta2v')[i])
                        predicted=F.linear(delta,mapping.output.weight,None)
                        torch.testing.assert_close(actual,predicted,rtol=1e-3,atol=2e-5)
                        delta_norm[m]+=float(actual.norm(dim=-1).sum())
                    delta_count+=size*receiver.model.num_classes
                offset+=size;pacer.finish()
        assert offset==len(dataset)
        for enabled in enabled_values:
            data={key:np.concatenate([x[key] for x in collected[enabled]]) for key in collected[enabled][0]}
            row=score_row(data,condition,enabled)
            row['alpha_statistics']={}
            for m,item in stats[enabled].items():
                count=item['count'];features=receiver.model.task_config.hidden_size if hasattr(receiver.model,'task_config') else receiver.model.va2t.output.out_features
                mean=item['sum']/(count*features)
                var=np.maximum(item['sumsq']/(count*features)-mean**2,0)
                row['alpha_statistics'][m]=dict(mean_per_label=mean.tolist(),variance_per_label=var.tolist(),mean_l2_norm_per_label=(item['norm']/count).tolist())
            if delta_count:row['on_off_beta_delta_mean_l2']={m:v/delta_count for m,v in delta_norm.items()}
            rows.append(row)
            np.savez_compressed(destination/(condition+('-on' if enabled else '-off')+'.npz'),**data)
            log('evaluation_mode',condition=condition,enabled=enabled,micro_f1=row['micro_f1'])
        write(destination/'results.json',rows)
    receiver.assert_unchanged()
    summaries={}
    for enabled in enabled_values:
        lookup={r['condition']:r for r in rows if r['generator_enabled']==enabled}
        missing=np.array([lookup[m]['micro_f1'] for m in MODES[1:]])
        summary=dict(full_micro_f1=lookup['TAV']['micro_f1'],av_micro_f1=lookup['AV']['micro_f1'],
            fixed_mean_micro_f1=float(missing.mean()),fixed_std_ddof0=float(missing.std()),
            fixed_worst_micro_f1=float(missing.min()),
            single_available_mean_micro_f1=float(np.mean([lookup[m]['micro_f1'] for m in ['T','A','V']])),
            double_available_mean_micro_f1=float(np.mean([lookup[m]['micro_f1'] for m in ['TA','TV','AV']])))
        if 'random_000' in lookup:
            x=np.arange(11)/10;y=np.array([lookup[f'random_{n:03d}']['micro_f1'] for n in range(0,101,10)])
            trap=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
            summary.update(curve_auc=float(trap(y,x)),curve_ols_slope=float(np.polyfit(x,y,1)[0]))
        summaries['on' if enabled else 'off']=summary
    write(destination/'summary.json',summaries)
    return summaries


def save_training(path, receiver, optimizer, epoch, best, plan, loader_generator):
    state=dict(generator=receiver.model.alpha_evidence_generator.state_dict(),optimizer=optimizer.state_dict(),
        epoch=epoch,best=best,plan=plan,receiver_digest=receiver.reference_digest,
        python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if next(receiver.model.parameters()).device.type=='cuda' else [],
        train_loader_rng=loader_generator.get_state())
    temporary=path.with_suffix('.tmp');torch.save(state,temporary);temporary.replace(path)


def preflight(run, plan, args, receiver, device):
    dataset=AlignedMoseiDataset(args.data_path,'train',args)
    li,lm=[x.to(device) for x in dataset._get_label_input()]
    batch=tuple(x.to(device) for x in next(iter(DataLoader(dataset,batch_size=64))))
    mask=torch.tensor([[1,1,1],[0,1,1],[1,0,1],[1,1,0],[1,0,0],[0,1,0],[0,0,1]],device=device,dtype=torch.bool).repeat(10,1)[:len(batch[0])]
    with torch.no_grad():
        on=receiver.forward(batch,li,lm,mask);off=receiver.forward(batch,li,lm,mask,False)
        assert_replacement(on,off,mask)
        for key in ['beta_input','scores','predictions']:
            assert torch.equal(on[key],off[key]),'Zero-init changed C0 '+key
        for delta in on['delta']:assert not bool(delta.count_nonzero())
        full=torch.ones_like(mask)
        complete=receiver.forward(batch,li,lm,full)
        assert_replacement(complete,receiver.forward(batch,li,lm,full,False),full)
        base_args=copy.deepcopy(args);base_args.alpha_generator='none'
        base=main.build_carat(base_args).to(device).eval()
        base.load_state_dict({k:v for k,v in receiver.model.state_dict().items() if not k.startswith(PREFIX)},strict=True)
        ordinary=base(*batch[:6],li,lm,groundTruth_labels=batch[6],training=False,modality_available=full)
        assert torch.equal(complete['scores'],ordinary[2]);del base
    optimizer=torch.optim.AdamW(receiver.parameters,lr=plan['lr'],weight_decay=0.)
    start={k:v.detach().clone() for k,v in receiver.model.alpha_evidence_generator.state_dict().items()}
    gradients=None
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        stages=receiver.forward(batch,li,lm,mask)
        total,final,aux,regularizer=residual_objective(stages,mask,plan['alpha_weight'],plan['residual_weight'])
        gradients=gradient_diagnostics(final,aux,stages,receiver.parameters,plan['alpha_weight'])
        assert gradients['generator_grad_final']>0 and gradients['generator_grad_weighted_alpha']>0
        total.backward();torch.nn.utils.clip_grad_norm_(receiver.parameters,1.,error_if_nonfinite=True);optimizer.step()
        receiver.assert_unchanged()
    assert any(not torch.equal(v,start[k]) for k,v in receiver.model.alpha_evidence_generator.state_dict().items())
    saved=run/'preflight-generator.pt';torch.save(receiver.model.alpha_evidence_generator.state_dict(),saved)
    loaded=torch.load(saved,map_location=device,weights_only=True)
    receiver.model.alpha_evidence_generator.load_state_dict(loaded,strict=True)
    with torch.no_grad():assert_replacement(receiver.forward(batch,li,lm,full),complete,full)
    probe=torch.utils.data.Subset(dataset,range(64))
    evaluate(receiver,probe,li,lm,device,run/'preflight-evaluation',(False,True))
    sampling_rng=np.random.default_rng(np.random.SeedSequence([plan['rm_seed'],0]))
    sampled=[]
    for _ in range(4):
        masked,availability=sample_residual_batch(batch,plan,sampling_rng)
        available_sample=torch.as_tensor(availability,device=device,dtype=torch.bool)
        assert bool(available_sample.any(1).all())
        for column,index in [(0,0),(1,4),(2,2)]:assert bool((masked[index][~available_sample[:,column]]==0).all())
        sampled.append(availability)
        optimizer.zero_grad(set_to_none=True)
        sampled_stages=receiver.forward(masked,li,lm,available_sample)
        sampled_loss,*_=residual_objective(sampled_stages,available_sample,plan['alpha_weight'],plan['residual_weight'])
        assert torch.isfinite(sampled_loss)
        if sampled_loss.requires_grad:
            sampled_loss.backward();torch.nn.utils.clip_grad_norm_(receiver.parameters,1.,error_if_nonfinite=True);optimizer.step()
        receiver.assert_unchanged()
    all_available=np.concatenate(sampled)
    actual_counts={name:int(np.all(all_available==[m in name for m in 'TAV'],axis=1).sum()) for name in MODES}
    if plan.get('double_missing_prob',0)>0:
        assert (all_available.sum(1)==1).any() and all(actual_counts.values()),actual_counts
    else:assert not (all_available.sum(1)==1).any()
    result=dict(status='passed',real_aligned_data=True,steps=2,all_seven_patterns=True,
        complete_bypass_bitwise_equal=True,observed_alpha_bitwise_equal=True,
        receiver_parameters_buffers_unchanged=True,generator_changed=True,strict_generator_roundtrip=True,evaluation_pipeline_all_modes=True,
        loss=float(total.detach()),gradient_diagnostics=gradients,zero_init_equals_C0=True,
        actual_sampler_optimization_steps=4,actual_sampler_pattern_counts=actual_counts,
        frozen_parameters=sum(p.numel() for p in receiver.model.parameters() if not p.requires_grad),
        trainable_parameters=sum(p.numel() for p in receiver.parameters),
        peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2 if device.type=='cuda' else None)
    if plan.get('resume_from'):
        loader_generator=torch.Generator()
        epoch,best=restore_residual_training(plan['resume_from'],receiver,optimizer,loader_generator,plan)
        incoming=torch.load(plan['resume_from'],map_location='cpu',weights_only=False)
        for key,value in receiver.model.alpha_evidence_generator.state_dict().items():
            assert torch.equal(value.detach().cpu(),incoming['generator'][key]),key
        assert torch.equal(loader_generator.get_state(),incoming['train_loader_rng'])
        result['migration_resume_verified']=dict(completed_epochs=epoch,best=best,
            optimizer_max_step=max(float(item['step']) for item in optimizer.state.values()),
            generator_checkpoint_bitwise_loaded=True,loader_rng_loaded=True)
    write(run/'preflight-results.json',result);log('preflight_passed',**result)


def train(run, plan, args, receiver, device):
    folder=run/plan.get('variant','R1-F-residual');folder.mkdir(exist_ok=True)
    datasets={split:AlignedMoseiDataset(args.data_path,split,args) for split in ['train','valid']}
    assert [len(datasets[s]) for s in ['train','valid']]==[16326,1871]
    li,lm=[x.to(device) for x in datasets['train']._get_label_input()]
    loader_generator=torch.Generator().manual_seed(plan['seed'])
    loader=DataLoader(datasets['train'],batch_size=64,shuffle=True,drop_last=True,generator=loader_generator)
    optimizer=torch.optim.AdamW(receiver.parameters,lr=plan['lr'],weight_decay=0.)
    baseline=evaluate(receiver,datasets['valid'],li,lm,device,folder/'validation-baseline',(False,))
    write(folder/'receiver-reference.json',dict(digest=receiver.reference_digest,baseline=baseline))
    history=[];best=None;start_epoch=0;pacer=Pacer(device)
    if plan.get('resume_from'):
        import hashlib
        resume_path=Path(plan['resume_from'])
        assert hashlib.sha256(resume_path.read_bytes()).hexdigest()==plan['resume_sha256']
        history=json.loads((folder/'validation-history.json').read_text())
        start_epoch,best=restore_residual_training(resume_path,receiver,optimizer,loader_generator,plan)
        assert [item['epoch'] for item in history]==list(range(1,start_epoch+1))
        assert (folder/'best-generator.pt').exists()
        log('explicit_migration_resume',completed_epochs=start_epoch,next_epoch=start_epoch+1,best=best,optimizer_restored=True,rng_restored=True)
    for epoch in range(start_epoch,plan['epochs']):
        rng=np.random.default_rng(np.random.SeedSequence([args.rm_seed,epoch]))
        losses=[];counts={m:0 for m in MODES};gradients=[];updates=0;residual_abs=[];residual_ratios=[]
        for step,raw in enumerate(loader):
            pacer.begin();batch=tuple(x.to(device) for x in raw)
            batch,available=sample_residual_batch(batch,plan,rng)
            available=torch.as_tensor(available,device=device,dtype=torch.bool)
            for m in MODES:
                expected=torch.tensor([c in m for c in 'TAV'],device=device)
                counts[m]+=int((available==expected).all(1).sum())
            optimizer.zero_grad(set_to_none=True)
            stages=receiver.forward(batch,li,lm,available)
            total,final,aux,regularizer=residual_objective(stages,available,plan['alpha_weight'],plan['residual_weight'])
            if not torch.isfinite(total):raise RuntimeError('Nonfinite R1 objective')
            absolute,relative=residual_samples(stages,available)
            residual_abs.append(absolute);residual_ratios.append(relative)
            if total.requires_grad:
                if step%50==0:
                    diag=gradient_diagnostics(final,aux,stages,receiver.parameters,plan['alpha_weight'])
                    penalty_grad=torch.autograd.grad(plan['residual_weight']*regularizer,receiver.parameters,retain_graph=True,allow_unused=True)
                    diag['weighted_regularizer_grad_norm']=sum(float(g.detach().double().square().sum()) for g in penalty_grad if g is not None)**.5
                    gradients.append(diag)
                    log('gradient_diagnostics',epoch=epoch+1,step=step+1,**diag)
                before=[p.detach().clone() for p in receiver.parameters] if step%50==0 else None
                total.backward()
                norm=torch.nn.utils.clip_grad_norm_(receiver.parameters,1.,error_if_nonfinite=True)
                optimizer.step();updates+=1
                if before is not None:
                    update_norm=sum(float((p.detach()-b).double().square().sum()) for p,b in zip(receiver.parameters,before))**.5
                    log('optimizer_update',epoch=epoch+1,step=step+1,gradient_norm=float(norm),parameter_update_l2=update_norm)
            losses.append([float(x.detach()) for x in (total,final,aux,regularizer)])
            if (step+1)%10==0 or step==0:log('training',epoch=epoch+1,epochs=plan['epochs'],step=step+1,steps=len(loader),loss=losses[-1][0],final_bce=losses[-1][1],alpha_bce=losses[-1][2],relative_energy_penalty=losses[-1][3])
            pacer.finish()
        receiver.assert_unchanged()
        validation=evaluate(receiver,datasets['valid'],li,lm,device,folder/f'validation-epoch-{epoch+1:02d}',(False,True))
        assert validation['off']==baseline['off'],'Frozen C0 baseline predictions drifted'
        score=validation['on']['fixed_mean_micro_f1']
        if best is None or score>best['score']:
            best=dict(epoch=epoch+1,score=score,selection='complete validation six-mode mean micro-F1; earliest tie')
            temporary=folder/'best-generator.tmp';torch.save(receiver.model.alpha_evidence_generator.state_dict(),temporary);temporary.replace(folder/'best-generator.pt')
        row=dict(epoch=epoch+1,losses=np.mean(losses,axis=0).tolist(),pattern_counts=counts,optimizer_updates=updates,validation=validation,best=copy.deepcopy(best),gradient_samples=gradients,train_residual_absolute=sample_summary(torch.cat(residual_abs)),train_residual_relative=sample_summary(torch.cat(residual_ratios)))
        history.append(row);write(folder/'validation-history.json',history)
        save_training(folder/'training_state_latest.pt',receiver,optimizer,epoch+1,best,plan,loader_generator)
        log('epoch_completed',epoch=epoch+1,validation=validation,best=best,receiver_unchanged=True)
    receiver.model.alpha_evidence_generator.load_state_dict(torch.load(folder/'best-generator.pt',map_location=device,weights_only=True),strict=True)
    receiver.assert_unchanged()
    dataset=AlignedMoseiDataset(args.data_path,'test',args);assert len(dataset)==4659
    with np.load(run/'shared-test-masks.npz',allow_pickle=False) as archive:masks={key:archive[key] for key in archive.files}
    result=evaluate(receiver,dataset,li,lm,device,folder/'evaluation',(False,True),masks)
    historical=json.loads((Path(plan['baseline_directory'])/'evaluation/summary.json').read_text())
    for key,value in historical.items():
        if isinstance(value,(float,int)) and key in result['off']:assert abs(result['off'][key]-value)<1e-10,(key,result['off'][key],value)
    comparison={key:dict(baseline=value,candidate=result['on'][key],difference=result['on'][key]-value) for key,value in result['off'].items()}
    write(folder/'comparison.json',comparison);write(run/'comparison.json',comparison)
    write(folder/'results.json',dict(status='completed',epochs=plan['epochs'],best=best,test=result,receiver_unchanged=True,residual_weight=plan['residual_weight'],
        full_input_bitwise_bypass=True,zero_init_all_missing_modes_equal_C0=True,baseline_test_reproduced=True,c0_sha256=plan['c0_checkpoint_sha256']))
    write(run/'training-completed.json',dict(status='completed',best=best))
    log('training_and_test_completed',best=best,comparison=comparison)


def entry():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--preflight',action='store_true');parser.add_argument('--cpu',action='store_true')
    options=parser.parse_args();run=options.run_dir.resolve()
    torch.set_num_threads(4)
    device=torch.device('cpu' if options.cpu else 'cuda:0')
    if device.type=='cuda':
        torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(float(os.environ.get('CARAT_GPU_MEMORY_FRACTION','.75')))
    plan,args,receiver=construct(run,device)
    log('initialized',expected_training_patterns=residual_pattern_probabilities(plan),receiver_digest=receiver.reference_digest,trainable_parameters=sum(p.numel() for p in receiver.parameters),plan=plan)
    if options.preflight:preflight(run,plan,args,receiver,device)
    else:train(run,plan,args,receiver,device)

if __name__=='__main__':entry()
