"""Immutable stage receipts and final report, from this experiment only."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
NAMES = {'slot_missing':'缺失分支', 'slot_all':'三路写入', 'slot_all_ema':'三路 + EMA',
         'slot_all_head':'冻结原型 + 分类重训', 'slot_all_ema_head':'EMA 原型 + 分类重训'}
KEYS = ('mixed_missing','mixed_missing_text','mixed_AV_only','AV','A','V','TAV','mixed_all')
PAIRS = (('slot_missing', 'slot_all'), ('slot_all','slot_all_ema'),
         ('slot_all','slot_all_head'), ('slot_all_ema','slot_all_ema_head'),
         ('slot_all_head','slot_all_ema_head'))


def read(path):
    return json.loads(path.read_text())


def put(path, text):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def write(path, value):
    put(path,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def seed_dir(seed, arm):
    return ROOT / f'seed{seed}' / arm


def audit(plan, arms):
    stages = {}
    for arm in arms:
        picks = {}
        for seed in plan['seeds']:
            folder = seed_dir(seed,arm)
            pick, hist = (read(folder/f'{name}.json') for name in ('selection','history'))
            size = pick['trained_epochs']; prefix = 'head_' if arm.endswith('_head') else ''
            assert plan[prefix+'minimum_epochs'] <= size <= plan[prefix+'epochs']
            assert [row['epoch'] for row in hist] == list(range(size+1))
            selected = max(hist, key=lambda r: r['validation_mixed_missing'])
            assert selected['epoch']==pick['epoch'] and selected['validation']==pick['validation']
            assert hashlib.sha256((folder/'best.pt').read_bytes()).hexdigest()==pick['checkpoint_sha256']
            if arm.endswith('_head'):
                assert pick['parent_selection'] == read(seed_dir(seed,pick['parent'])/'selection.json')
                assert hist[0]['validation'] == pick['parent_selection']['validation']
            picks[str(seed)]=pick
        stages[arm]=picks
    for seed in plan['seeds']:
        hashes = {}
        for arm in arms:
            for row in read(seed_dir(seed,arm)/'history.json')[1:]:
                hashes.setdefault(row['epoch'],set()).add(row['training_order_and_mask_sha256'])
        assert all(len(v)==1 for v in hashes.values()), f'Mismatch in seed {seed} sample order or mask'
    return stages


def stats(values):
    return f'{mean(values):.3f} ± {stdev(values):.3f}'


def save_validation(index, plan, arms, completed):
    picks = audit(plan, completed)
    write(ROOT/f'stage-{index}-validation.json',{a:picks[a] for a in arms})
    lines = [f'# 第 {index} 项：验证集记录', '', '测试集在所有配置选定后统一评估。', '',
             '| 方案 | 种子 | 最优轮次 / 已训练 | 混合缺失 micro-F1 |', '|---|---:|---:|---:|']
    for arm in arms:
        for seed,pick in picks[arm].items():
            lines.append(f"| {NAMES[arm]} | {seed} | {pick['epoch']} / {pick['trained_epochs']} | {100*pick['score']:.3f}% |")
    put(ROOT/f'stage-{index}-validation.md','\n'.join(lines)+'\n')


def final(plan):
    arms, seeds = plan['train_arms'], plan['seeds']
    picks = audit(plan,arms)
    results = {a:{} for a in arms}
    conditions = None
    for arm in arms:
        for seed in seeds:
            entry = read(seed_dir(seed,arm)/'test-results.json')
            assert entry['selection']==picks[arm][str(seed)]
            rows = {r['condition']:r for r in entry['rows']}
            if conditions is None: conditions = tuple(rows)
            assert tuple(rows)==conditions
            results[arm][str(seed)]=rows
    for cond in conditions:
        examples = [results[a][str(s)][cond] for a in arms for s in seeds]
        for k in ('samples','neighbor_hit_rate','mean_selected_neighbors'):
            assert all(r.get(k)==examples[0].get(k) for r in examples), f'Unpaired test cohort {cond} {k}'
    assert len({results[a][str(s)]['TAV']['micro_f1'] for a in arms[:3] for s in seeds}) == 1
    with (ROOT/'paired-results.csv.tmp').open('w') as stream:
        rows = [dict(seed=s,arm=a,selected_epoch=picks[a][str(s)]['epoch'],**r)
                for a in arms for s in seeds for r in results[a][str(s)].values()]
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader(); writer.writerows(rows)
    (ROOT/'paired-results.csv.tmp').replace(ROOT/'paired-results.csv')
    write(ROOT/'results.json',dict(test=results,selections=picks))
    lines = ['# CARAT α 阶段超模态重建：卡 2 顺序验证总报告','',
             '本报告只比较本次方案。沿用上一轮的批内 Top-4 邻居规则与混合 RM 配对协议。', '',
             '| 测试条件 | '+' | '.join(NAMES[a] for a in arms)+' |',
             '|---|'+'---:|'*len(arms)]
    def vals(arm,condition):
        return [100*results[arm][str(s)][condition]['micro_f1'] for s in seeds]
    for cond in (*KEYS, *(c for c in conditions if c not in KEYS)):
        lines.append('| '+' | '.join((cond,*(stats(vals(a,cond)) for a in arms)))+' |')
    lines.extend(['','各项为三个种子的 micro-F1 均值 ± 样本标准差（%）。','',
                  '| 配对差值（百分点） | 混合缺失 | 缺文字 | 固定 AV | 完整 TAV | 混合缺失胜出种子 |',
                  '|---|---:|---:|---:|---:|---:|'])
    for x,y in PAIRS:
        deltas = [[b-a for a,b in zip(vals(x,c),vals(y,c))] for c in ('mixed_missing','mixed_missing_text','AV','TAV')]
        lines.append('| '+ ' | '.join([NAMES[y]+' − '+NAMES[x],*(stats(v) for v in deltas),
                      f'{sum(d>0 for d in deltas[0])}/{len(seeds)}'])+' |')
    lines.extend(['','## 结果解读',''])
    for x,y in (PAIRS[0],PAIRS[1],PAIRS[-1]):
        ds=[b-a for a,b in zip(vals(x,'mixed_missing'),vals(y,'mixed_missing'))]
        signal='三个种子方向一致' if all(d>0 for d in ds) or all(d<0 for d in ds) else '种子间方向不一致或持平'
        lines.append(f'- {NAMES[y]} 相对 {NAMES[x]}：混合缺失平均变化 {mean(ds):+.3f} 个百分点，{signal}。')
    # Report the Phase-A reconstruction choice without selecting weights or feeding back into training.
    x,y = 'slot_missing','slot_all'
    ds=[b-a for a,b in zip(vals(x,'mixed_missing'),vals(y,'mixed_missing'))]
    recommendation = '保留三路写入作为下一轮候选' if all(d>0 for d in ds) else '优先保留缺失分支，继续核对三路写入的收益'
    lines.extend(['',f'按照三种子混合缺失收益均为正的保守规则，{recommendation}。这是实验解读，所有已保存的权重均由验证集决定。', '',
        '## 产物', '', '[原始指标](results.json) · [逐种子 CSV](paired-results.csv) · [实验配置](plan.json) · [GPU 预检](hmg-preflight.json)', ''])
    for index, phase in enumerate(plan['phase_order'],1):
        lines.append(f'- [第 {index} 项验证集记录](stage-{index}-validation.md)：'+ '、'.join(NAMES[a] for a in phase))
    lines.append('')
    for seed in seeds:
        lines.append(f'- 种子 {seed}：'+'、'.join(f'[{NAMES[a]}](seed{seed}/{a}/selection.json)' for a in arms))
    put(ROOT/'RESULTS_ANALYSIS.md','\n'.join(lines)+'\n')
