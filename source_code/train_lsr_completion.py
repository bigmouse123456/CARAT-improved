"""Matched P0/P1 diagnostic with immutable CARAT frontend and cached LSR.

Five epochs, fixed RM, full ordered seven-mode validation, six-mode mean
selection, one selected-checkpoint test. Neither alpha nor beta is used.
"""
from pathlib import Path
import argparse, copy, hashlib, json, os, random, sys
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, average_precision_score
import main
from dataloaders.cmu_dataloader import AlignedMoseiDataset
from models.lsr_completion import LabelCompletionBackend, completion_objective
from utils.lsr_frontend import FrozenLSRFrontend
from utils.random_missing import zero_random_modality, rm_pattern_probabilities
from train_alpha_residual import Pacer, write, log, MODES


def digest_tensors(state):
    h = hashlib.sha256()
    for name, value in state.items():
        v = value.detach().cpu().contiguous()
        h.update(name.encode()); h.update(str((v.dtype, tuple(v.shape))).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def build_frontend(run, device):
    plan = json.loads((run/'plan.json').read_text())
    checkpoint = Path(plan['c0_checkpoint'])
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == plan['c0_checkpoint_sha256']
    command = plan['c0_command'][3:].copy()
    for flag in ('--text_model', '--audio_model', '--visual_model'):
        command[command.index(flag)+1] = str(Path(__file__).resolve().parent/'models/configs')
    command[command.index('--output_dir')+1] = str(run/'unused-main-output')
    previous = sys.argv; sys.argv = ['main.py'] + command
    try:
        args = main.get_args()
    finally:
        sys.argv = previous
    assert args.aligned and args.alpha_generator == 'none'
    assert args.rm_prob == plan['rm_probability']
    assert list(args.rm_modality_probs) == plan['conditional_single_drop_TAV']
    random.seed(plan['seed']); np.random.seed(plan['seed']); torch.manual_seed(plan['seed'])
    model = main.build_carat(args)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    return plan, args, FrozenLSRFrontend(model.to(device))


def build_backend(plan, heads, variant, device):
    # Isolate identical initialization from data iteration or previous variant.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(plan['seed'])
        model = LabelCompletionBackend(variant == 'P1', heads.shape[-1], heads.shape[1],
                                       plan['width'], heads.cpu())
    return model.to(device)


def sample_availability(size, plan, rng, device):
    dummy = torch.zeros(size, 1)
    _, _, _, available = zero_random_modality(dummy, dummy, dummy,
        plan['rm_probability'], rng, plan['conditional_single_drop_TAV'], double_missing_prob=0.)
    return torch.as_tensor(available, dtype=torch.bool, device=device)


def prepare_cache(run, plan, args, frontend, device):
    cache = run/'feature-cache'; cache.mkdir(exist_ok=True)
    manifest = dict(checkpoint_sha256=plan['c0_checkpoint_sha256'],
        frontend_digest=frontend.reference_digest, order='T/A/V', labels=6, feature_size=256,
        data_path=args.data_path, dtype='float32', cache_is_full_target_not_model_input=True,
        splits={})
    pacer = Pacer(device)
    for split, count in (('train', 16326), ('valid', 1871), ('test', 4659)):
        dataset = AlignedMoseiDataset(args.data_path, split, args)
        assert len(dataset) == count
        features, labels = [], []
        for step, raw in enumerate(DataLoader(dataset, batch_size=64, shuffle=False, drop_last=False)):
            pacer.begin()
            batch = tuple(x.to(device) for x in raw)
            value = frontend.extract(batch)
            assert value.shape[1:] == (3, 6, 256) and bool(torch.isfinite(value).all())
            features.append(value.cpu()); labels.append(batch[6].cpu())
            if step == 0 or (step+1) % 50 == 0:
                log('feature_cache', split=split, step=step+1, samples=min((step+1)*64,count), total=count)
            pacer.finish()
        payload = dict(features=torch.cat(features), labels=torch.cat(labels), ids=torch.arange(count))
        path = cache/(split+'.pt'); temporary = path.with_suffix('.tmp')
        torch.save(payload, temporary); temporary.replace(path)
        manifest['splits'][split] = dict(samples=count, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        frontend.assert_unchanged(); del dataset, features, labels, payload
    torch.save(frontend.classifier_weights().cpu(), cache/'initial-classifier-heads.pt')
    manifest['initial_heads_sha256'] = hashlib.sha256((cache/'initial-classifier-heads.pt').read_bytes()).hexdigest()
    write(cache/'manifest.json', manifest)
    log('feature_cache_completed', receiver_unchanged=True)


def load_cache(run, split):
    manifest = json.loads((run/'feature-cache/manifest.json').read_text())
    plan = json.loads((run/'plan.json').read_text())
    assert manifest['checkpoint_sha256'] == plan['c0_checkpoint_sha256']
    path = run/'feature-cache'/(split+'.pt')
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['splits'][split]['sha256']
    value = torch.load(path, map_location='cpu', weights_only=True)
    assert torch.equal(value['ids'], torch.arange(len(value['labels'])))
    return value


def summarize(rows):
    lookup = {r['condition']: r for r in rows}
    missing = np.array([lookup[m]['micro_f1'] for m in MODES[1:]])
    result = dict(full_micro_f1=lookup['TAV']['micro_f1'], av_micro_f1=lookup['AV']['micro_f1'],
        fixed_mean_micro_f1=float(missing.mean()), fixed_std_ddof0=float(missing.std()),
        fixed_worst_micro_f1=float(missing.min()),
        single_available_mean_micro_f1=float(np.mean([lookup[m]['micro_f1'] for m in ('T','A','V')])),
        double_available_mean_micro_f1=float(np.mean([lookup[m]['micro_f1'] for m in ('TA','TV','AV')])))
    if 'random_000' in lookup:
        x=np.arange(11)/10; y=np.array([lookup[f'random_{n:03d}']['micro_f1'] for n in range(0,101,10)])
        trap=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
        result.update(curve_auc=float(trap(y,x)), curve_ols_slope=float(np.polyfit(x,y,1)[0]))
    return result


@torch.no_grad()
def evaluate(model, data, device, destination, masks=None, record=True):
    destination.mkdir(parents=True, exist_ok=True)
    if masks is None:
        masks = {m:np.tile([x in m for x in 'TAV'], (len(data['labels']),1)) for m in MODES}
    model.eval(); rows=[]; pacer=Pacer(device)
    loader=DataLoader(TensorDataset(data['features'], data['labels'], data['ids']),
                      batch_size=64, shuffle=False, drop_last=False)
    for condition, mask in masks.items():
        assert mask.shape == (len(data['labels']),3) and mask.any(1).all()
        predictions=[]; errors=[]; selected_labels=[]; offset=0
        modality_errors={m:[] for m in 'TAV'}
        for full, labels, ids in loader:
            pacer.begin(); full=full.to(device)
            available=torch.as_tensor(mask[offset:offset+len(full)],device=device,dtype=torch.bool)
            outputs=model(full, available)
            assert bool(torch.isfinite(outputs['scores']).all())
            predictions.append(outputs['scores'].cpu().numpy())
            if model.completion:
                err=(outputs['reconstruction']-full).square().mean(-1)
                for index,m in enumerate('TAV'):
                    selected=~available[:,index]
                    if bool(selected.any()): modality_errors[m].append(err[:,index][selected].cpu().numpy())
                selected=~available
                if bool(selected.any()): errors.append(err[selected].cpu().numpy())
            selected_labels.append(labels.numpy()); offset+=len(full); pacer.finish()
        scores=np.concatenate(predictions); labels=np.concatenate(selected_labels)
        assert offset == len(data['labels']) and np.array_equal(labels,data['labels'].numpy())
        row=dict(condition=condition,samples=len(labels),micro_f1=float(f1_score(labels,scores>.25,average='micro',zero_division=0)),
                 macro_ap=float(average_precision_score(labels,scores,average='macro')),
                 missing_reconstruction_mse=float(np.concatenate(errors).mean()) if errors else None,
                 missing_mse_per_target_label={m:np.concatenate(v).mean(0).tolist() for m,v in modality_errors.items() if v})
        rows.append(row)
        if record:
            np.savez_compressed(destination/(condition+'-predictions.npz'),labels=labels,scores=scores,
                                predictions=scores>.25,available=mask,ids=data['ids'].numpy())
        write(destination/'results.json',rows)
        log('evaluation_mode',variant='P1' if model.completion else 'P0',**{k:row[k] for k in ('condition','micro_f1','missing_reconstruction_mse')})
    result=summarize(rows); write(destination/'summary.json',result)
    return result


def preflight(run, plan, args, frontend, device):
    dataset=AlignedMoseiDataset(args.data_path,'train',args)
    raw=next(iter(DataLoader(dataset,batch_size=64,shuffle=False)))
    batch=tuple(x.to(device) for x in raw)
    full=frontend.extract(batch); captured={}; handles=[]
    for name in ('text','audio','visual'):
        def hook(module,inputs,output,key=name): captured[key]=output[0]
        handles.append(getattr(frontend.model,name+'_attention').register_forward_hook(hook))
    li,lm=[x.to(device) for x in dataset._get_label_input()]
    with torch.no_grad():
        frontend.model(*batch[:6],li,lm,groundTruth_labels=batch[6],training=False,
                       modality_available=torch.ones(64,3,device=device,dtype=torch.bool))
    for h in handles:h.remove()
    assert torch.equal(full,torch.stack([captured[m] for m in ('text','audio','visual')],1))
    mask=torch.tensor([[m in mode for m in 'TAV'] for mode in MODES],device=device).repeat(10,1)[:64]
    masked=list(batch)
    for column,index in ((0,0),(1,4),(2,2)):
        masked[index]=batch[index].masked_fill(~mask[:,column,None,None],0)
    actual=frontend.extract(masked)
    assert torch.equal(actual[mask],full[mask]), 'Observed cache differs from actual masked raw encoding'
    heads=frontend.classifier_weights()
    p0=build_backend(plan,heads,'P0',device); p1=build_backend(plan,heads,'P1',device)
    for key,value in p0.fusion.state_dict().items(): assert torch.equal(value,p1.fusion.state_dict()[key])
    poisoned=full.clone().masked_fill(~mask[:,:,None,None],float('nan'))
    with torch.no_grad():
        assert torch.equal(p1(full,mask)['scores'],p1(poisoned,mask)['scores'])
        assert torch.equal(p0(full,mask)['scores'],p0(poisoned,mask)['scores'])
        all_on=torch.ones_like(mask)
        assert torch.equal(p0(full,all_on)['scores'],p1(full,all_on)['scores'])
    optimizer=torch.optim.AdamW([p for p in p1.parameters() if p.requires_grad],lr=plan['lr'],weight_decay=0.)
    before=digest_tensors(p1.state_dict()); first=None
    for step in range(3):
        optimizer.zero_grad(set_to_none=True); outputs=p1(full,mask)
        loss,classification,reconstruction=completion_objective(outputs,full,batch[6],plan['reconstruction_weight'])
        if step==0:
            rg=torch.autograd.grad(classification,tuple(p1.reconstructor.parameters()),retain_graph=True)
            ag=torch.autograd.grad(reconstruction,tuple(p1.reconstructor.parameters()),retain_graph=True)
            first=dict(classification_to_reconstructor_grad=sum(float(g.square().sum()) for g in rg)**.5,
                       reconstruction_grad=sum(float(g.square().sum()) for g in ag)**.5)
            assert min(first.values())>0
        loss.backward(); torch.nn.utils.clip_grad_norm_(p1.parameters(),1.,error_if_nonfinite=True); optimizer.step()
        frontend.assert_unchanged()
    assert digest_tensors(p1.state_dict()) != before
    path=run/'preflight-backend.pt';torch.save(p1.state_dict(),path)
    saved=build_backend(plan,heads,'P1',device)
    saved.load_state_dict(torch.load(path,map_location=device,weights_only=True),strict=True)
    with torch.no_grad(): assert torch.equal(saved(full,mask)['scores'],p1(full,mask)['scores'])
    probe=dict(features=full.cpu(),labels=batch[6].cpu(),ids=torch.arange(64))
    evaluate(p1,probe,device,run/'preflight-evaluation',record=False)
    result=dict(status='passed',real_aligned_train_samples=64,all_seven_patterns=True,
        cached_observed_equals_real_masked_encoding=True,LSR_equals_original_CARAT_attention=True,
        missing_target_NaN_poison_does_not_change_prediction=True,frozen_parameters_buffers_unchanged=True,
        P0_P1_initial_fusion_equal=True,initial_complete_predictions_equal=True,
        new_full_predictions_not_guaranteed_equal_C0=True,gradient_diagnostics=first,
        P0_trainable=sum(p.numel() for p in p0.parameters() if p.requires_grad),
        P1_trainable=sum(p.numel() for p in p1.parameters() if p.requires_grad),
        peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2 if device.type=='cuda' else None)
    write(run/'preflight-results.json',result);log('preflight_passed',**result)


def train_variant(run,plan,variant,device):
    folder=run/variant;folder.mkdir(exist_ok=True)
    train=load_cache(run,'train'); valid=load_cache(run,'valid')
    heads=torch.load(run/'feature-cache/initial-classifier-heads.pt',weights_only=True)
    model=build_backend(plan,heads,variant,device)
    initial=dict(model=digest_tensors(model.state_dict()),fusion=digest_tensors(model.fusion.state_dict()))
    loader_rng=torch.Generator().manual_seed(plan['seed'])
    loader=DataLoader(TensorDataset(train['features'],train['labels'],train['ids']),batch_size=64,
                      shuffle=True,drop_last=True,generator=loader_rng)
    parameters=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=plan['lr'],weight_decay=0.)
    history=[];best=None;pacer=Pacer(device);training_trace=hashlib.sha256()
    write(folder/'initialization.json',initial)
    log('variant_initialized',variant=variant,trainable=sum(p.numel() for p in parameters),initial=initial)
    for epoch in range(plan['epochs']):
        model.train(); rng=np.random.default_rng(np.random.SeedSequence([plan['rm_seed'],epoch]))
        losses=[]; counts={m:0 for m in MODES}; gradients=[]
        for step,(full,labels,ids) in enumerate(loader):
            pacer.begin(); full=full.to(device);labels=labels.to(device)
            available=sample_availability(len(full),plan,rng,device)
            training_trace.update(ids.numpy().tobytes()); training_trace.update(available.cpu().numpy().tobytes())
            for mode in MODES:
                expected=torch.tensor([m in mode for m in 'TAV'],device=device)
                counts[mode]+=int((available==expected).all(1).sum())
            optimizer.zero_grad(set_to_none=True); outputs=model(full,available)
            total,classification,reconstruction=completion_objective(outputs,full,labels,plan['reconstruction_weight'])
            if not bool(torch.isfinite(total)): raise RuntimeError('Nonfinite P objective')
            if variant=='P1' and step%50==0 and bool((~available).any()):
                rp=tuple(model.reconstructor.parameters())
                cg=torch.autograd.grad(classification,rp,retain_graph=True)
                rg=torch.autograd.grad(plan['reconstruction_weight']*reconstruction,rp,retain_graph=True)
                diag=dict(step=step+1,classification_grad=sum(float(g.square().sum()) for g in cg)**.5,
                          weighted_reconstruction_grad=sum(float(g.square().sum()) for g in rg)**.5)
                gradients.append(diag);log('gradient_diagnostics',variant=variant,epoch=epoch+1,**diag)
            total.backward(); norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);optimizer.step()
            losses.append([float(x.detach()) for x in (total,classification,reconstruction)])
            if step==0 or (step+1)%10==0:
                log('training',variant=variant,epoch=epoch+1,epochs=plan['epochs'],step=step+1,steps=len(loader),
                    loss=losses[-1][0],classification_bce=losses[-1][1],missing_lsr_mse=losses[-1][2],gradient_norm=float(norm))
            pacer.finish()
        validation=evaluate(model,valid,device,folder/f'validation-epoch-{epoch+1:02d}',record=False)
        if best is None or validation['fixed_mean_micro_f1']>best['score']:
            best=dict(epoch=epoch+1,score=validation['fixed_mean_micro_f1'],selection='complete validation six-mode mean; earliest tie')
            temporary=folder/'best.tmp';torch.save(model.state_dict(),temporary);temporary.replace(folder/'best-backend.pt')
        history.append(dict(epoch=epoch+1,losses=np.mean(losses,axis=0).tolist(),pattern_counts=counts,
                            validation=validation,best=copy.deepcopy(best),gradient_samples=gradients,
                            training_order_mask_sha256=training_trace.hexdigest()))
        write(folder/'validation-history.json',history)
        checkpoint=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch+1,best=best,plan=plan,
            train_loader_rng=loader_rng.get_state(),torch_rng=torch.get_rng_state(),python_rng=random.getstate(),
            numpy_rng=np.random.get_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [])
        temporary=folder/'latest.tmp';torch.save(checkpoint,temporary);temporary.replace(folder/'training_state_latest.pt')
        log('epoch_completed',variant=variant,epoch=epoch+1,validation=validation,best=best)
    model.load_state_dict(torch.load(folder/'best-backend.pt',map_location=device,weights_only=True),strict=True)
    test=load_cache(run,'test')
    assert hashlib.sha256((run/'shared-test-masks.npz').read_bytes()).hexdigest()==plan['shared_test_masks_sha256']
    with np.load(run/'shared-test-masks.npz',allow_pickle=False) as archive: masks={k:archive[k] for k in archive.files}
    result=evaluate(model,test,device,folder/'evaluation',masks)
    write(folder/'results.json',dict(status='completed',variant=variant,epochs=plan['epochs'],best=best,test=result,
        training_order_mask_sha256=training_trace.hexdigest(),frozen_feature_cache=True,
        reconstruction_target='complete-input single-modality LSR [B,6,256]; target detached',
        alpha_beta_not_used=True,full_input_C0_equality_not_promised=True))
    log('variant_completed',variant=variant,best=best,test=result)


def compare(run,plan):
    results={v:json.loads((run/v/'results.json').read_text()) for v in ('P0','P1')}
    init={v:json.loads((run/v/'initialization.json').read_text()) for v in ('P0','P1')}
    assert init['P0']==init['P1'], 'P0/P1 initial parameters differ'
    for v in ('P0','P1'):
        with np.load(run/v/'evaluation/AV-predictions.npz') as archive:
            with np.load(Path(plan['source_r1f_reference'])/'R1-F-residual/evaluation/AV-on.npz') as reference:
                assert np.array_equal(archive['labels'],reference['labels'])
    assert results['P0']['training_order_mask_sha256']==results['P1']['training_order_mask_sha256']
    history={v:json.loads((run/v/'validation-history.json').read_text()) for v in ('P0','P1')}
    assert [x['pattern_counts'] for x in history['P0']]==[x['pattern_counts'] for x in history['P1']]
    c0=json.loads((Path(plan['baseline_directory'])/'evaluation/summary.json').read_text())
    r1=json.loads((Path(plan['source_r1f_reference'])/'R1-F-residual/evaluation/summary.json').read_text())['on']
    summary=dict(C0=c0,R1F=r1,P0=results['P0']['test'],P1=results['P1']['test'])
    write(run/'comparison.json',summary)
    lines=['# P0/P1 最小标签表示重建实验','',
        '对齐 MOSEI，seed1，各5轮；固定C0编码/标签注意力。P0/P1采用相同融合初值、样本顺序、RM掩码和选模规则。',
        'P0直接融合可用LSR；P1补充由可用LSR预测的缺失LSR。替换原α/β后端，完整输入不保证等于C0。','',
        '| 指标 | C0 | R1-F | P0 | P1 |','|---|---:|---:|---:|---:|']
    for key,name in [('full_micro_f1','完整输入'),('av_micro_f1','缺文本AV'),('fixed_mean_micro_f1','六缺失平均'),
                     ('fixed_worst_micro_f1','最差模式'),('fixed_std_ddof0','跨模式标准差'),
                     ('single_available_mean_micro_f1','单模态平均'),('curve_auc','随机单缺失曲线AUC')]:
        values=[f'{summary[v][key]*100:.3f}' if key in summary[v] else '—' for v in ('C0','R1F','P0','P1')]
        lines.append('| '+name+' | '+' | '.join(values)+' |')
    lines+=['','## 解释边界','',
        'P1-P0检验同一新后端下增加重建的收益；P1-C0/R1-F是整套方法比较，不能孤立归因重建位置。',
        '单seed五轮筛选，不证明概率模型/标签重建路线的上限。固定RM仅覆盖完整和单缺失，单模态测试仍为未覆盖条件。',
        '随机曲线每样本最多删除一个模态，不替代六固定缺失模式检验。',
        '融合为可训练模态分类头的mask归一化均值和显式来源偏置，无概率、动态可靠性、EMA或新课程。',
        '仅最终验证选中的检查点评估测试集；未使用测试集调阈值、选择超参数或选择训练轮次。']
    (run/'RESULTS_ANALYSIS.md').write_text('\n'.join(lines)+'\n')
    write(run/'training-completed.json',dict(status='completed',variants=['P0','P1'],
        matched_initialization=True,matched_training_order_and_masks=True))
    log('paired_experiment_completed',comparison=summary)


def entry():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--phase',choices=('preflight','cache','train','compare'),required=True)
    parser.add_argument('--variant',choices=('P0','P1'));parser.add_argument('--cpu',action='store_true')
    options=parser.parse_args();run=options.run_dir.resolve();torch.set_num_threads(4)
    device=torch.device('cpu' if options.cpu else 'cuda:0')
    if device.type=='cuda':
        torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(float(os.environ.get('CARAT_GPU_MEMORY_FRACTION','.75')))
    if options.phase in ('preflight','cache'):
        plan,args,frontend=build_frontend(run,device)
        if options.phase=='preflight':preflight(run,plan,args,frontend,device)
        else:prepare_cache(run,plan,args,frontend,device)
    else:
        plan=json.loads((run/'plan.json').read_text())
        if options.phase=='compare':compare(run,plan)
        else:
            if options.variant is None:parser.error('--variant required for training')
            train_variant(run,plan,options.variant,device)


if __name__=='__main__':entry()
