"""Immutable C0, missing-LSR training-mean interpolation; no training.

Selection is validation-only from the preregistered global coefficient grid.
Test arms are C0, fixed full-mean replacement, and the validation-selected arm.
"""
from pathlib import Path
import argparse,gc,hashlib,json,os
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score,average_precision_score
from dataloaders.cmu_dataloader import AlignedMoseiDataset
from train_lsr_completion import build_frontend,summarize
from train_alpha_residual import Pacer,write,log,MODES
from utils.lsr_mean_receiver import LSRMeanReceiver,training_lsr_mean


def key(c):return f'g{round(float(c)*100):03d}'


def build(run,device):
    plan,args,frontend=build_frontend(run,device)
    path=run/'training-lsr-means.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==plan['means_sha256']
    metadata=json.loads((run/'training-means-metadata.json').read_text())
    assert metadata['checkpoint_sha256']==plan['c0_checkpoint_sha256']
    assert metadata['frontend_digest']==frontend.reference_digest
    assert metadata['samples']==16326 and metadata['source_split']=='train'
    receiver=LSRMeanReceiver(frontend.model,torch.load(path,map_location='cpu',weights_only=True))
    assert not any(p.requires_grad for p in receiver.model.parameters())
    return plan,args,receiver


def preflight(run,plan,args,receiver,device):
    dataset=AlignedMoseiDataset(args.data_path,'train',args)
    li,lm=[x.to(device) for x in dataset._get_label_input()]
    batch=tuple(x.to(device) for x in next(iter(DataLoader(dataset,batch_size=64,shuffle=False))))
    a=torch.tensor([[m in mode for m in 'TAV'] for mode in MODES],device=device).repeat(10,1)[:64]
    pacer=Pacer(device)
    with torch.no_grad():
        pacer.begin()
        baseline=receiver.forward(batch,li,lm,a,0.,True)
        ordinary=receiver.model(*batch[:6],li,lm,groundTruth_labels=batch[6],training=False,modality_available=a)
        assert torch.equal(baseline['scores'],ordinary[2])
        full=torch.ones_like(a);complete=receiver.forward(batch,li,lm,full,0.)
        pacer.finish()
        for c in plan['coefficient_grid']:
            pacer.begin()
            got=receiver.forward(batch,li,lm,a,c,True)
            for i in range(3):
                old,new=got['original_lsr'][i],got['revised_lsr'][i]
                assert torch.equal(old[a[:,i]],new[a[:,i]])
                if c==1.:
                    expected=receiver.means[i][None].expand_as(new)
                    assert torch.equal(new[~a[:,i]],expected[~a[:,i]])
            assert torch.equal(receiver.forward(batch,li,lm,full,c)['scores'],complete['scores'])
            receiver.assert_unchanged()
            pacer.finish()
        pacer.begin()
        poison=list(batch)
        for i,index in ((0,0),(1,4),(2,2)):
            poison[index]=batch[index].masked_fill(~a[:,i,None,None],float('nan'))
        assert torch.equal(receiver.forward(batch,li,lm,a,.3)['scores'],
                           receiver.forward(poison,li,lm,a,.3)['scores'])
        pacer.finish()
    for name in ('text','audio','visual'):
        assert not getattr(receiver.model,name+'_attention')._forward_hooks
    metadata=json.loads((run/'training-means-metadata.json').read_text())
    result=dict(status='passed',real_aligned_train_samples=64,all_seven_patterns=True,
        zero_coefficient_equals_original_C0=True,full_input_all_coefficients_bitwise_C0=True,
        only_missing_LSR_intervened=True,observed_LSR_bitwise_unchanged=True,
        C0_parameters_buffers_unchanged=True,missing_raw_NaN_excluded=True,
        hooks_removed=True,trainable_parameters=0,training_means_samples=metadata['samples'],
        peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2 if device.type=='cuda' else None)
    write(run/'preflight-results.json',result);log('preflight_passed',**result)


def evaluate(run,receiver,dataset,li,lm,device,destination,coefficients,masks,reference,reference_suffix):
    assert 0. in coefficients
    pacer=Pacer(device);rows={key(c):[] for c in coefficients};destination.mkdir(parents=True,exist_ok=True)
    loader=DataLoader(dataset,batch_size=64,shuffle=False,drop_last=False)
    for condition,mask in masks.items():
        assert mask.shape==(len(dataset),3) and mask.any(1).all()
        values={key(c):[] for c in coefficients};labels=[];offset=0
        for step,raw in enumerate(loader):
            pacer.begin();batch=tuple(x.to(device) for x in raw);size=len(batch[0])
            available=torch.as_tensor(mask[offset:offset+size],device=device,dtype=torch.bool)
            base=receiver.forward(batch,li,lm,available,0.)
            values[key(0.)].append(base['scores'].cpu().numpy())
            labels.append(base['labels'].cpu().numpy())
            for c in coefficients:
                if c==0.:continue
                if bool(available.all()):result=base
                else:result=receiver.forward(batch,li,lm,available,c)
                assert bool(torch.isfinite(result['scores']).all())
                if bool(available.all()):assert torch.equal(result['scores'],base['scores'])
                values[key(c)].append(result['scores'].cpu().numpy())
            offset+=size;pacer.finish()
        assert offset==len(dataset)
        y=np.concatenate(labels);scores={k:np.concatenate(v) for k,v in values.items()}
        historical=reference/(condition+reference_suffix)
        with np.load(historical,allow_pickle=False) as archive:
            assert np.array_equal(y,archive['labels'])
            assert np.array_equal(scores[key(0.)]>.25,archive['scores']>.25),condition+' baseline predictions changed'
            np.testing.assert_allclose(scores[key(0.)],archive['scores'],atol=1e-5,rtol=0)
        for c in coefficients:
            folder=destination/key(c);folder.mkdir(exist_ok=True)
            score=scores[key(c)]
            row=dict(condition=condition,coefficient=float(c),samples=len(y),
                micro_f1=float(f1_score(y,score>.25,average='micro',zero_division=0)),
                macro_ap=float(average_precision_score(y,score,average='macro')),
                mean_abs_score_shift_vs_C0=float(np.abs(score-scores[key(0.)]).mean()))
            rows[key(c)].append(row)
            np.savez_compressed(folder/(condition+'-predictions.npz'),scores=score,labels=y,
                predictions=score>.25,available=mask,ids=np.arange(len(y)))
            write(folder/'results.json',rows[key(c)])
            log('evaluation_mode',**row)
        receiver.assert_unchanged()
    summaries={}
    for c in coefficients:
        summaries[key(c)]=summarize(rows[key(c)])
        write(destination/key(c)/'summary.json',summaries[key(c)])
    write(destination/'summary.json',summaries)
    return summaries


def run_diagnostic(run,plan,args,receiver,device):
    dataset=AlignedMoseiDataset(args.data_path,'valid',args);assert len(dataset)==1871
    li,lm=[x.to(device) for x in dataset._get_label_input()]
    masks={mode:np.tile([m in mode for m in 'TAV'],(len(dataset),1)) for mode in MODES}
    reference=Path(plan['source_r1f_reference'])/'R1-F-residual/validation-baseline'
    coefficients=sorted(plan['coefficient_grid']);assert coefficients==[0.,.1,.3,1.]
    validation=evaluate(run,receiver,dataset,li,lm,device,run/'validation',coefficients,masks,reference,'-off.npz')
    # Ascending grid gives a preregistered smaller-coefficient exact-tie rule.
    selected=max(coefficients,key=lambda c:validation[key(c)]['fixed_mean_micro_f1'])
    selection=dict(coefficient=selected,validation_six_mean=validation[key(selected)]['fixed_mean_micro_f1'],
        criterion='complete ordered validation1871, six missing mean micro-F1, smaller coefficient exact tie',
        grid=coefficients,test_not_used=True)
    write(run/'selection.json',selection);log('coefficient_selected',**selection)
    del dataset;gc.collect()
    dataset=AlignedMoseiDataset(args.data_path,'test',args);assert len(dataset)==4659
    assert hashlib.sha256((run/'shared-test-masks.npz').read_bytes()).hexdigest()==plan['shared_test_masks_sha256']
    with np.load(run/'shared-test-masks.npz',allow_pickle=False) as archive:masks={k:archive[k] for k in archive.files}
    test_coefficients=sorted(set([0.,1.,selected]))
    test=evaluate(run,receiver,dataset,li,lm,device,run/'evaluation',test_coefficients,masks,
                  Path(plan['baseline_directory'])/'evaluation','-predictions.npz')
    baseline=test[key(0.)]
    historical=json.loads((Path(plan['baseline_directory'])/'evaluation/summary.json').read_text())
    for k,v in historical.items():
        if isinstance(v,(float,int)) and k in baseline:assert abs(baseline[k]-v)<1e-10,(k,baseline[k],v)
    assert all(test[key(c)]['full_micro_f1']==baseline['full_micro_f1'] for c in test_coefficients)
    receiver.assert_unchanged()
    comparison=dict(C0=baseline,mean_replacement=test[key(1.)],selected_mean_residual=test[key(selected)],
        selected_coefficient=selected,validation=validation,
        note='No training. Selected may equal C0 or full replacement; these are not independent runs.')
    write(run/'comparison.json',comparison)
    lines=['# CARAT 原后端＋缺失LSR均值补偿诊断','',
        '对齐MOSEI，固定RM C0 seed1检查点，无训练。原编码、投影、原型查询、α/β、聚合、分类器和缓冲全部保留并冻结。',
        '仅在缺失模态MLAttention输出后修改LSR：H_new=H_C0+gamma*(training_mean-H_C0)。可用LSR与完整输入不变。',
        f'验证集预设全局gamma={coefficients}，按六缺失平均选中gamma={selected}；精确平局选较小值，包含不干预gamma=0。','',
        '| 指标 | C0 | 完全均值替换γ=1 | 验证选择的均值残差 |','|---|---:|---:|---:|']
    for k,name in [('full_micro_f1','完整输入'),('av_micro_f1','缺文本AV'),('fixed_mean_micro_f1','六缺失平均'),
                   ('fixed_worst_micro_f1','最差模式'),('fixed_std_ddof0','跨模式标准差'),('single_available_mean_micro_f1','单模态平均')]:
        lines.append('| '+name+' | '+' | '.join(f'{x[k]*100:.3f}%' for x in [baseline,test[key(1.)],test[key(selected)]])+' |')
    lines+=['','## 七模式测试','', '| 模式 | C0 | 均值替换 | 验证选择 |','|---|---:|---:|---:|']
    all_rows={k:json.loads((run/'evaluation'/k/'results.json').read_text()) for k in test}
    for mode in MODES:
        vals=[next(row['micro_f1'] for row in all_rows[key(c)] if row['condition']==mode) for c in [0.,1.,selected]]
        lines.append('| '+mode+' | '+' | '.join(f'{v*100:.3f}%' for v in vals)+' |')
    lines+=['','## 解释边界','',
        '训练均值按模态和标签位置对全部训练样本取均值，不按样本真实标签选择，没有验证/测试特征参与统计。',
        '原始缺失LSR来自零输入编码，不假定LSR本身为零。修改缺失LSR可经跨模态α/β影响其他分支，这是干预效应；只保证直接可用LSR和完整输入不变。',
        'C0全18模式预测与历史样本/掩码逐元素对照，预测一致，分数误差<=1e-5；参数与缓冲摘要未变。',
        '均值若无效，只否定当前常数补偿，不否定样本条件重建或LSR空间。若有效，可能包含先验/校准效应，不能声称恢复了样本级缺失信息。',
        '本轮无新训练、无学习式重建器、无新融合、无方差、无扩散、无H1重跑；随机曲线最多单缺失，不替代双缺失评估。']
    (run/'RESULTS_ANALYSIS.md').write_text('\n'.join(lines)+'\n')
    write(run/'diagnostic-completed.json',dict(status='completed',selected_coefficient=selected,
        trainable_parameters=0,C0_historical_predictions_reproduced=True,
        complete_input_exact_C0=True,all18_test_conditions=True,model_unchanged=True))
    log('diagnostic_completed',comparison=comparison)


def entry():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--preflight',action='store_true');parser.add_argument('--cpu',action='store_true')
    options=parser.parse_args();run=options.run_dir.resolve();torch.set_num_threads(4)
    device=torch.device('cpu' if options.cpu else 'cuda:0')
    if device.type=='cuda':
        torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(float(os.environ.get('CARAT_GPU_MEMORY_FRACTION','.75')))
    plan,args,receiver=build(run,device)
    log('initialized',device=str(device),physical_gpu=plan['physical_gpu'],trainable_parameters=0,coefficient_grid=plan['coefficient_grid'])
    if options.preflight:preflight(run,plan,args,receiver,device)
    else:run_diagnostic(run,plan,args,receiver,device)


if __name__=='__main__':entry()
