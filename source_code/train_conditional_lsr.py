"""Mean + sample residual LSR: pure reconstruction, then immutable C0 testing."""
from pathlib import Path
import argparse,copy,hashlib,json,os,random
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from sklearn.metrics import f1_score,average_precision_score
from dataloaders.cmu_dataloader import AlignedMoseiDataset
from models.conditional_lsr import MeanAnchoredLSR,missing_lsr_mse
from utils.conditional_lsr_receiver import ConditionalLSRReceiver
from train_lsr_completion import build_frontend,load_cache,sample_availability,summarize,digest_tensors
from train_alpha_residual import write,log,Pacer,MODES


def key(c):return f'g{round(float(c)*100):03d}'


def build_predictor(run,plan,device):
    path=run/'training-lsr-means.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==plan['means_sha256']
    means=torch.load(path,map_location='cpu',weights_only=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(plan['seed']);model=MeanAnchoredLSR(means,plan['width'])
    return model.to(device)


@torch.no_grad()
def reconstruction_validation(model,data,device,destination):
    model.eval();rows=[];pacer=Pacer(device)
    loader=DataLoader(TensorDataset(data['features']),batch_size=64,shuffle=False,drop_last=False)
    for mode in MODES[1:]:
        total=0.;reference=0.;pairs=0;per_target=np.zeros(3);counts=np.zeros(3)
        for (full,) in loader:
            pacer.begin();full=full.to(device)
            a=torch.tensor([[m in mode for m in 'TAV']]*len(full),device=device,dtype=torch.bool)
            prediction=model(full,a)
            e=(prediction-full).square().mean((-1,-2))
            base=(model.training_means[None]-full).square().mean((-1,-2))
            total+=float(e[~a].double().sum());reference+=float(base[~a].double().sum());pairs+=int((~a).sum())
            for i in range(3):
                chosen=~a[:,i]
                per_target[i]+=float(e[:,i][chosen].double().sum());counts[i]+=int(chosen.sum())
            pacer.finish()
        row=dict(condition=mode,mse=total/pairs,training_mean_mse=reference/pairs,
                 ratio_to_mean=total/reference,pairs=pairs,
                 per_target_mse={m:per_target[i]/counts[i] for i,m in enumerate('TAV') if counts[i]})
        rows.append(row)
    result=dict(six_mode_mean_mse=float(np.mean([r['mse'] for r in rows])),
        six_mode_mean_reference_mse=float(np.mean([r['training_mean_mse'] for r in rows])),modes=rows)
    write(destination,result)
    return result


def preflight(run,plan,device):
    _,args,frontend=build_frontend(run,device);receiver=ConditionalLSRReceiver(frontend.model)
    model=build_predictor(run,plan,device);cache=load_cache(run,'train')
    dataset=AlignedMoseiDataset(args.data_path,'train',args)
    batch=tuple(x.to(device) for x in next(iter(DataLoader(dataset,batch_size=64,shuffle=False))))
    full=cache['features'][:64].to(device)
    li,lm=[x.to(device) for x in dataset._get_label_input()]
    assert torch.equal(frontend.extract(batch),full),'Cached feature order or values differ'
    a=torch.tensor([[m in mode for m in 'TAV'] for mode in MODES],device=device).repeat(10,1)[:64]
    pacer=Pacer(device);pacer.begin()
    with torch.no_grad():
        original=receiver.forward(batch,li,lm,a,None,0.,True)
        for i in range(3):assert torch.equal(original['original_lsr'][i][a[:,i]],full[:,i][a[:,i]])
        zero=model(full,a)
        assert torch.equal(zero,model.training_means[None].expand_as(full))
        poisoned=full.masked_fill(~a[:,:,None,None],float('nan'))
        assert torch.equal(zero,model(poisoned,a))
    pacer.finish()
    optimizer=torch.optim.AdamW(model.parameters(),lr=plan['lr'],weight_decay=0.)
    norms=[]
    for step in range(2):
        pacer.begin();optimizer.zero_grad(set_to_none=True)
        loss=missing_lsr_mse(model(full,a),full,a);loss.backward()
        output=sum(float(p.grad.square().sum()) for p in model.network[-1].parameters())**.5
        body=sum(float(p.grad.square().sum()) for n,p in model.named_parameters() if not n.startswith('network.2.') and p.grad is not None)**.5
        norms.append(dict(output=output,body=body))
        assert output>0 and (body==0. if step==0 else body>0)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
        receiver.assert_unchanged();pacer.finish()
    pacer.begin()
    with torch.no_grad():
        predicted=model(full,a);assert torch.equal(predicted,model(poisoned,a))
        masked=list(batch)
        for i,index in ((0,0),(1,4),(2,2)):masked[index]=batch[index].masked_fill(~a[:,i,None,None],0)
        actual=frontend.extract(masked)
        assert torch.equal(model(actual,a),predicted),'Cached hidden targets leaked into prediction'
        on=receiver.forward(batch,li,lm,a,predicted,.3,True)
        for i in range(3):assert torch.equal(on['original_lsr'][i][a[:,i]],on['revised_lsr'][i][a[:,i]])
        ones=torch.ones_like(a);base=receiver.forward(batch,li,lm,ones,None,0.)
        for c in plan['coefficient_grid']:
            assert torch.equal(receiver.forward(batch,li,lm,ones,predicted,c)['scores'],base['scores'])
        assert torch.equal(receiver.forward(batch,li,lm,a,predicted,0.)['scores'],original['scores'])
    pacer.finish();receiver.assert_unchanged()
    result=dict(status='passed',zero_initialization_exact_training_mean=True,
        cache_matches_original_frozen_encoding=True,cached_and_actual_masked_context_predictions_equal=True,
        missing_cache_NaN_does_not_affect_prediction=True,zero_coefficient_exact_C0=True,
        complete_input_all_coefficients_exact_C0=True,observed_LSR_unchanged=True,
        C0_parameters_buffers_unchanged=True,pure_MSE_gradients=norms,
        trainable_reconstructor_parameters=sum(p.numel() for p in model.parameters()),
        trainable_C0_parameters=0,peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2 if device.type=='cuda' else None)
    write(run/'preflight-results.json',result);log('preflight_passed',**result)


def train(run,plan,device):
    model=build_predictor(run,plan,device);train=load_cache(run,'train');valid=load_cache(run,'valid')
    rng_loader=torch.Generator().manual_seed(plan['seed'])
    loader=DataLoader(TensorDataset(train['features'],train['ids']),batch_size=64,shuffle=True,
        drop_last=True,generator=rng_loader)
    optimizer=torch.optim.AdamW(model.parameters(),lr=plan['lr'],weight_decay=0.)
    initial=reconstruction_validation(model,valid,device,run/'reconstruction-validation-epoch-00.json')
    assert abs(initial['six_mode_mean_mse']-initial['six_mode_mean_reference_mse'])<1e-12
    best=dict(epoch=0,score=initial['six_mode_mean_mse'],criterion='lowest complete validation six-mode mean MSE; earliest tie')
    torch.save(model.state_dict(),run/'best-reconstructor.pt')
    history=[];wait=0;patience_reference=best['score'];pacer=Pacer(device)
    for epoch in range(plan['max_epochs']):
        model.train();rng=np.random.default_rng(np.random.SeedSequence([plan['rm_seed'],epoch]))
        loss_sum=0.;pairs=0;updates=0;counts={m:0 for m in MODES}
        for step,(full,ids) in enumerate(loader):
            pacer.begin();full=full.to(device);a=sample_availability(len(full),plan,rng,device)
            for mode in MODES:
                expected=torch.tensor([m in mode for m in 'TAV'],device=device)
                counts[mode]+=int((a==expected).all(1).sum())
            optimizer.zero_grad(set_to_none=True);prediction=model(full,a)
            loss=missing_lsr_mse(prediction,full,a)
            n=int((~a).sum());assert bool(torch.isfinite(loss))
            if n:
                loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step();updates+=1
                loss_sum+=float(loss.detach())*n;pairs+=n
            if step==0 or (step+1)%25==0:
                log('training',epoch=epoch+1,max_epochs=plan['max_epochs'],step=step+1,steps=len(loader),
                    pure_missing_lsr_mse=float(loss.detach()),missing_pairs=n,classification_loss_used=False)
            pacer.finish()
        validation=reconstruction_validation(model,valid,device,run/f'reconstruction-validation-epoch-{epoch+1:02d}.json')
        score=validation['six_mode_mean_mse']
        if score<best['score']:
            best=dict(epoch=epoch+1,score=score,criterion=best['criterion'])
            temp=run/'best-reconstructor.tmp';torch.save(model.state_dict(),temp);temp.replace(run/'best-reconstructor.pt')
        if score<patience_reference-plan['early_stop_min_delta']:
            wait=0;patience_reference=score
        else:wait+=1
        row=dict(epoch=epoch+1,training_mse=loss_sum/pairs,missing_pairs=pairs,optimizer_updates=updates,
            pattern_counts=counts,validation=validation,best=copy.deepcopy(best),early_stop_wait=wait)
        history.append(row);write(run/'training-history.json',history)
        state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch+1,best=best,plan=plan,
            wait=wait,patience_reference=patience_reference,loader_rng=rng_loader.get_state(),
            torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [])
        temp=run/'latest.tmp';torch.save(state,temp);temp.replace(run/'training_state_latest.pt')
        log('epoch_completed',epoch=epoch+1,training_mse=row['training_mse'],validation_mse=score,
            mean_reference_mse=validation['six_mode_mean_reference_mse'],best=best,early_stop_wait=wait)
        if epoch+1>=plan['minimum_epochs'] and wait>=plan['early_stop_patience']:break
    model.load_state_dict(torch.load(run/'best-reconstructor.pt',map_location=device,weights_only=True),strict=True)
    selected=reconstruction_validation(model,valid,device,run/'selected-reconstruction-validation.json')
    result=dict(status='completed',epochs_completed=len(history),max_epochs=plan['max_epochs'],best=best,
        stopped_early=len(history)<plan['max_epochs'],selected_validation=selected,
        beats_training_mean=best['score']<initial['six_mode_mean_mse'],classification_loss_used=False,
        cache_frontend_frozen=True,initial_checkpoint_is_mean=True,
        checkpoint_sha256=hashlib.sha256((run/'best-reconstructor.pt').read_bytes()).hexdigest())
    write(run/'reconstruction-training-completed.json',result);log('reconstruction_training_completed',**result)


def task_evaluate(run,receiver,predictor,dataset,cached,li,lm,device,folder,coefficients,masks,reference,suffix):
    loader=DataLoader(dataset,batch_size=64,shuffle=False,drop_last=False)
    folder.mkdir(parents=True,exist_ok=True);pacer=Pacer(device);rows={key(c):[] for c in coefficients}
    predictor.eval().requires_grad_(False);frozen_predictor=digest_tensors(predictor.state_dict())
    for condition,mask in masks.items():
        assert mask.shape==(len(dataset),3) and mask.any(1).all()
        offset=0;values={key(c):[] for c in coefficients};labels=[]
        with torch.no_grad():
            for raw in loader:
                pacer.begin();batch=tuple(x.to(device) for x in raw);n=len(batch[0])
                a=torch.as_tensor(mask[offset:offset+n],device=device,dtype=torch.bool)
                context=cached['features'][offset:offset+n].to(device)
                replacement=predictor(context,a) if not bool(a.all()) else None
                base=receiver.forward(batch,li,lm,a,None,0.)
                values[key(0.)].append(base['scores'].cpu().numpy());labels.append(base['labels'].cpu().numpy())
                for c in coefficients:
                    if not c:continue
                    result=base if bool(a.all()) else receiver.forward(batch,li,lm,a,replacement,c)
                    assert bool(torch.isfinite(result['scores']).all())
                    if bool(a.all()):assert torch.equal(result['scores'],base['scores'])
                    values[key(c)].append(result['scores'].cpu().numpy())
                offset+=n;pacer.finish()
        assert offset==len(dataset);y=np.concatenate(labels)
        assert np.array_equal(y,cached['labels'].numpy())
        scores={k:np.concatenate(v) for k,v in values.items()}
        with np.load(reference/(condition+suffix),allow_pickle=False) as ref:
            assert np.array_equal(y,ref['labels'])
            assert np.array_equal(scores[key(0.)]>.25,ref['scores']>.25)
            np.testing.assert_allclose(scores[key(0.)],ref['scores'],atol=1e-5,rtol=0)
        for c in coefficients:
            target=folder/key(c);target.mkdir(exist_ok=True)
            p=scores[key(c)];row=dict(condition=condition,coefficient=c,samples=len(y),
                micro_f1=float(f1_score(y,p>.25,average='micro',zero_division=0)),
                macro_ap=float(average_precision_score(y,p,average='macro')))
            rows[key(c)].append(row);write(target/'results.json',rows[key(c)])
            np.savez_compressed(target/(condition+'-predictions.npz'),scores=p,labels=y,predictions=p>.25,
                available=mask,ids=np.arange(len(y)))
            log('task_evaluation_mode',**row)
        receiver.assert_unchanged();assert digest_tensors(predictor.state_dict())==frozen_predictor
    summaries={k:summarize(v) for k,v in rows.items()}
    for k,v in summaries.items():write(folder/k/'summary.json',v)
    write(folder/'summary.json',summaries);return summaries


def evaluate(run,plan,device):
    training=json.loads((run/'reconstruction-training-completed.json').read_text())
    assert training['status']=='completed'
    checkpoint=run/'best-reconstructor.pt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==training['checkpoint_sha256']
    predictor=build_predictor(run,plan,device)
    predictor.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True),strict=True)
    _,args,frontend=build_frontend(run,device);receiver=ConditionalLSRReceiver(frontend.model)
    cache=load_cache(run,'valid');dataset=AlignedMoseiDataset(args.data_path,'valid',args)
    assert len(dataset)==1871;li,lm=[x.to(device) for x in dataset._get_label_input()]
    masks={m:np.tile([c in m for c in 'TAV'],(len(dataset),1)) for m in MODES}
    validation=task_evaluate(run,receiver,predictor,dataset,cache,li,lm,device,run/'task-validation',
        plan['coefficient_grid'],masks,Path(plan['source_r1f_reference'])/'R1-F-residual/validation-baseline','-off.npz')
    chosen=max(plan['coefficient_grid'],key=lambda c:validation[key(c)]['fixed_mean_micro_f1'])
    write(run/'selection.json',dict(coefficient=chosen,reconstruction_checkpoint_epoch=training['best']['epoch'],
        criterion='Reconstructor selected by validation MSE; then global gamma by validation six-mode mean F1,smaller exact tie',test_not_used=True))
    log('coefficient_selected',coefficient=chosen)
    del dataset,cache
    cache=load_cache(run,'test');dataset=AlignedMoseiDataset(args.data_path,'test',args)
    assert len(dataset)==4659
    assert hashlib.sha256((run/'shared-test-masks.npz').read_bytes()).hexdigest()==plan['shared_test_masks_sha256']
    with np.load(run/'shared-test-masks.npz',allow_pickle=False) as data:masks={k:data[k] for k in data.files}
    test=task_evaluate(run,receiver,predictor,dataset,cache,li,lm,device,run/'evaluation',
        sorted(set([0.,1.,chosen])),masks,Path(plan['baseline_directory'])/'evaluation','-predictions.npz')
    mean=json.loads((Path(plan['mean_run_reference'])/'comparison.json').read_text())['mean_replacement']
    r1=json.loads((Path(plan['source_r1f_reference'])/'R1-F-residual/evaluation/summary.json').read_text())['on']
    comparison=dict(C0=test[key(0.)],training_mean_gamma1=mean,R1F=r1,
        conditional_gamma1=test[key(1.)],conditional_selected=test[key(chosen)],selected_coefficient=chosen,
        reconstruction_validation=training['selected_validation'])
    write(run/'comparison.json',comparison)
    lines=['# 训练均值＋样本残差LSR：纯重建训练与原CARAT任务验证','',
        f'对齐MOSEI，seed1，纯MSE训练{training["epochs_completed"]}轮，选中第{training["best"]["epoch"]}轮（0为均值初始化）。验证选择gamma={chosen}。',
        '固定完整C0及其原α/β/原型/聚合；无新融合器、分类损失、teacher更新、方差或扩散。','',
        '| 指标 | C0 | 均值γ=1 | R1-F | 条件重建γ=1 | 条件重建验证选择 |','|---|---:|---:|---:|---:|---:|']
    for metric,name in [('full_micro_f1','完整输入'),('av_micro_f1','缺文本AV'),('fixed_mean_micro_f1','六缺失平均'),
        ('fixed_worst_micro_f1','最差模式'),('fixed_std_ddof0','跨模式标准差'),('single_available_mean_micro_f1','单模态平均')]:
        keys=['C0','training_mean_gamma1','R1F','conditional_gamma1','conditional_selected']
        lines.append('| '+name+' | '+' | '.join(f'{comparison[k][metric]*100:.3f}%' for k in keys)+' |')
    lines+=['','## 重建质量（验证集）','', '| 模式 | 训练均值MSE | 条件重建MSE | 比值 |','|---|---:|---:|---:|']
    for row in training['selected_validation']['modes']:
        lines.append(f'| {row["condition"]} | {row["training_mean_mse"]:.6f} | {row["mse"]:.6f} | {row["ratio_to_mean"]:.3f} |')
    lines+=['','## 边界','',
        '前端缓存来自同一固定C0。重建网络在进入任何条件计算前屏蔽缺失缓存；真实GPU验证其输出与实际原始缺失编码一致。',
        '完整输入强制旁路。gamma0逐模式复现历史C0。参数与缓冲不变。没有更换或训练原CARAT后端。',
        '固定RM50%完整50%单缺失，条件删T/A/V=.6/.2/.2；单模态/双缺失没有训练覆盖，单独报告，不能把其退化泛化为信息论不可重建。',
        '训练只有重建MSE；epoch0均值是合法候选，未超过均值时不会强选较差训练检查点。系数只由验证选择，测试不调参。',
        '单seed，最多20轮并早停；当前结果不证明性能上限。随机曲线最多删除一个模态，不代替固定六缺失评估。']
    (run/'RESULTS_ANALYSIS.md').write_text('\n'.join(lines)+'\n')
    receiver.assert_unchanged()
    write(run/'experiment-completed.json',dict(status='completed',selected_coefficient=chosen,
        training_epochs=training['epochs_completed'],best_reconstructor_epoch=training['best']['epoch'],
        full_input_exact_C0=True,all18_test_conditions=True,C0_unchanged=True))
    log('experiment_completed',comparison=comparison)


def entry():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--phase',choices=['preflight','train','evaluate'],required=True)
    parser.add_argument('--cpu',action='store_true');options=parser.parse_args()
    run=options.run_dir.resolve();plan=json.loads((run/'plan.json').read_text());torch.set_num_threads(4)
    device=torch.device('cpu' if options.cpu else 'cuda:0')
    if device.type=='cuda':
        torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(float(os.environ.get('CARAT_GPU_MEMORY_FRACTION','.25')))
    if options.phase=='preflight':preflight(run,plan,device)
    elif options.phase=='train':train(run,plan,device)
    else:evaluate(run,plan,device)


if __name__=='__main__':entry()
