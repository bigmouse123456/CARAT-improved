"""Run unified HyperDirectAlphaV5b across Physical GPUs 1, 2, 3 (1 seed per GPU) with per-GPU RiskGuard v4."""
import csv
import fcntl
import os
from pathlib import Path
import signal
from statistics import mean, stdev
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'experiment_tools'))

from launch import now, read, stop, write
from finish_remaining import cache_valid, digest
from pr1_stability import StabilityControl
from resource_guard import RiskGuard, resource_snapshot
from summarize import put

ARM = 'hyper_direct_v5b'


class MultiGPU123Queue:
    """Schedules Seed 1 -> GPU 1, Seed 2 -> GPU 2, Seed 3 -> GPU 3 with independent per-GPU guards."""

    def __init__(self, plan):
        self.plan = plan
        self.seed_map = {int(s): cfg for s, cfg in plan['seed_gpu_map'].items()}
        self.cards = sorted({int(cfg['card']) for cfg in self.seed_map.values()})
        self.guards = {c: RiskGuard() for c in self.cards}
        self.stabilities = {c: StabilityControl() for c in self.cards}
        self.jobs = {}
        self.state = dict(
            status='initializing',
            seed_gpu_map=plan['seed_gpu_map'],
            launcher_pid=os.getpid(),
            started_at=now(),
            completed=[],
            running={},
            experiment=plan['experiment'],
            seeds=plan['seeds'],
        )

    def save(self, **kw):
        self.state.update(kw)
        write(ROOT / 'status.json', self.state)

    def signal_workers(self, sig, target_card=None):
        for seed, (_, p, _) in self.jobs.items():
            if target_card is not None and int(self.seed_map[seed]['card']) != target_card:
                continue
            if p.poll() is None:
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    pass

    def monitor_all_cards(self):
        admissible_cards = set()
        monitors = {}
        total_rss = 0
        for card in self.cards:
            card_pids = [
                job.pid for s, (_, job, _) in self.jobs.items()
                if int(self.seed_map[s]['card']) == card and job.poll() is None
            ]
            info = resource_snapshot(card_pids, card)
            rss = []
            for pid in card_pids:
                try:
                    rss.append(next(int(line.split()[1]) // 1024
                                    for line in Path(f'/proc/{pid}/status').read_text().splitlines()
                                    if line.startswith('VmRSS:')))
                except (FileNotFoundError, StopIteration):
                    continue
            total_rss += sum(rss)
            temperature = int(subprocess.check_output(
                ['nvidia-smi', '-i', str(card), '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits'],
                text=True, timeout=6
            ).strip())
            stab = self.stabilities[card]
            guard = self.guards[card]
            action, message = stab.observe(info, max(rss, default=0), time.monotonic())
            kind, reason = guard.evaluate(info)
            info.update(own_rss_mib=sum(rss), temperature_c=temperature, stability_action=action)
            monitors[str(card)] = info
            if kind or action == 'stop' or (card_pids and temperature >= 84) or total_rss > 24000:
                write(ROOT / 'gpu-monitor.json', monitors)
                raise RuntimeError(f'GPU {card} resource protection: {kind or action or "ceiling"}; {reason or message or info}')
            if action in ('pause', 'resume'):
                self.signal_workers(signal.SIGSTOP if action == 'pause' else signal.SIGCONT, target_card=card)
            if (
                not stab.paused
                and info['gpu_free_mib'] >= 14000
                and info['host_available_mib'] >= 92160
                and info['memory_pressure_full_avg10'] < 1
                and temperature <= 76
            ):
                admissible_cards.add(card)
        write(ROOT / 'gpu-monitor.json', monitors)
        return admissible_cards

    def start(self, tag, seed, op, args, expected):
        cfg = self.seed_map[seed]
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=cfg['uuid'],
            CARAT_GPU_ACTIVE_FRACTION=str(self.plan['gpu_active_duty_fraction']),
            OMP_NUM_THREADS='4',
            MKL_NUM_THREADS='4',
            OPENBLAS_NUM_THREADS='4',
            PYTHONDONTWRITEBYTECODE='1',
            PYTHONUNBUFFERED='1',
        )
        log = ROOT / f'{tag}-seed{seed}-gpu{cfg["card"]}.log'
        with log.open('x') as out:
            p = subprocess.Popen(
                ['nice', '-n', '10', 'ionice', '-c', '3', sys.executable, '-Bu',
                 str(ROOT / 'source_code/run_hyper_direct_v5b.py'), op, str(seed), *args],
                stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True,
            )
        self.jobs[seed] = (tag, p, expected)
        self.state['running'][str(seed)] = dict(
            pid=p.pid, gpu=cfg['card'], log=str(log), progress=str(ROOT / f'progress-seed{seed}.json')
        )
        self.save(admission='worker_started', wait_reason=None, heartbeat=now())

    def reap(self):
        for seed, (tag, p, expected) in list(self.jobs.items()):
            code = p.poll()
            if code is None:
                continue
            del self.jobs[seed]
            self.state['running'].pop(str(seed), None)
            if code != 0:
                raise RuntimeError(f'{tag} seed{seed} failed with exit code {code}')
            prog = read(ROOT / f'progress-seed{seed}.json')
            phase_ok = prog.get('phase') == expected or prog.get('event') == expected
            if not phase_ok:
                raise RuntimeError(f'Unexpected progress state for {tag} seed{seed}: {prog}')
            self.state['completed'].append(f'{tag}:seed{seed}@gpu{self.seed_map[seed]["card"]}')
            self.save(heartbeat=now())

    def phase(self, tag, seeds, op, args, expected):
        pending = list(seeds)
        self.save(phase=tag, heartbeat=now())
        while pending or self.jobs:
            admissible_cards = self.monitor_all_cards()
            self.reap()
            busy_cards = {int(self.seed_map[s]['card']) for s in self.jobs}
            for seed in list(pending):
                card = int(self.seed_map[seed]['card'])
                if card in admissible_cards and card not in busy_cards:
                    pending.remove(seed)
                    busy_cards.add(card)
                    self.start(tag, seed, op, args, expected)
            if pending or self.jobs:
                time.sleep(3.0)

    def compare(self, after_test=False):
        ref_h = Path(self.plan['comparison_root'])
        ref_d = Path(self.plan['comparison_d_root'])
        ref_hdv3p = Path(self.plan['comparison_hd_v3p_root'])
        ref_hdv5a = Path(self.plan['comparison_hd_v5a_root'])
        records = []
        conditions = None
        paired = {}
        for seed in self.plan['seeds']:
            here = ROOT / f'seed{seed}/{ARM}'
            source_h = ref_h / f'seed{seed}/H'
            source_d = ref_d / f'seed{seed}/D'
            source_hdv3p = ref_hdv3p / f'seed{seed}/hyper_direct_v3plus'
            source_hdv5a = ref_hdv5a / f'seed{seed}/hyper_direct_v5a'
            selection = read(here / 'selection.json')
            hist = read(here / 'history.json')
            n = selection['trained_epochs']
            assert [r['epoch'] for r in hist] == list(range(0, n + 1))
            assert self.plan['minimum_epochs'] <= n <= self.plan['epochs']
            min_sel = self.plan.get('selection_min_epoch', 0)
            eligible = [r for r in hist if r['epoch'] >= min_sel]
            pick = max(eligible, key=lambda r: r['validation_selection_score'])
            assert pick['epoch'] == selection['epoch'] and pick['validation'] == selection['validation']
            assert selection['score'] == pick['validation_selection_score']
            assert digest(here / 'best.pt') == selection['checkpoint_sha256']
            old = {r['epoch']: r for r in read(source_h / 'history.json') if r['epoch'] > 0}
            for r in hist:
                if r['epoch'] in old:
                    assert r['training_order_and_mask_sha256'] == old[r['epoch']]['training_order_and_mask_sha256']
            if not after_test:
                continue
            results = {}
            for folder, name in (
                (source_d, 'D'),
                (source_hdv3p, 'HyperDirect_v3plus'),
                (source_hdv5a, 'HyperDirect_v5a'),
                (here, ARM),
            ):
                data = read(folder / 'test-results.json')
                assert data['selection'] == read(folder / 'selection.json')
                rows = data['rows']
                index = [(r['condition'], r['samples']) for r in rows]
                if conditions is None:
                    conditions = index
                assert conditions == index
                records.extend(dict(seed=seed, arm=name, selected_epoch=data['selection']['epoch'], **r) for r in rows)
                results[name] = {r['condition']: r for r in rows}
            paired[seed] = results
        if not after_test:
            return
        out = ROOT / 'paired-test.csv'
        with out.with_suffix('.tmp').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        out.with_suffix('.tmp').replace(out)

        lines = [
            '# 超模态直接取代 α v5b（融合 v3+ 与 v5a）：卡 1/2/3 并行三随机种子配对结果',
            '',
            '核心设计：1) 端到端可训练缺失条件原型（`bank_protos` + `pat_proto_delta`，Stage 2 `lr=1.5e-5` + 防坍缩多样性正则）；'
            '2) 频率自适应贝叶斯标签先验与频率平衡 TAV 自蒸馏（高频类保持 v3+ 对称去噪精准度，稀疏类保持 v5a 单侧正向保护）；'
            '3) 混合验证与六种固定缺失联合确定性评分选模（Seed 1 @ 卡 1，Seed 2 @ 卡 2，Seed 3 @ 卡 3）。',
            '',
            '| 条件 | 指标 | D | HyperDirect_v3+ | HyperDirect_v5a | HyperDirect_v5b | v5b − v3+ (pp) | v5b − v5a (pp) | v5b − D (pp) |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|',
        ]

        def stats(x):
            return f'{x[0]:.3f}' if len(x) == 1 else f'{mean(x):.3f} ± {stdev(x):.3f}'

        for k, _ in (*conditions, ('fixed_six_mean', None)):
            for metric in ('micro_f1', 'macro_f1'):
                def val(seed, arm):
                    rows = paired[seed][arm]
                    x = (mean(rows[c][metric] for c in ('TA', 'TV', 'AV', 'T', 'A', 'V'))
                         if k == 'fixed_six_mean' else rows[k][metric])
                    return 100 * x
                vd = [val(s, 'D') for s in paired]
                vv3p = [val(s, 'HyperDirect_v3plus') for s in paired]
                vv5a = [val(s, 'HyperDirect_v5a') for s in paired]
                vv5b = [val(s, ARM) for s in paired]
                lines.append(
                    f'| {k} | {metric} | {stats(vd)} | {stats(vv3p)} | {stats(vv5a)} | {stats(vv5b)} | '
                    f'{stats([b - a for a, b in zip(vv3p, vv5b)])} | {stats([b - a for a, b in zip(vv5a, vv5b)])} | '
                    f'{stats([b - a for a, b in zip(vd, vv5b)])} |'
                )
        lines += ['', '[逐种子结果](paired-test.csv) · [配置](plan.json) · [GPU 预检](preflight-cuda.json)']
        put(ROOT / 'RESULTS_ANALYSIS.md', '\n'.join(lines) + '\n')

    def run(self):
        try:
            assert all(cache_valid(self.plan, k) for k in ('train', 'valid', 'test'))
            self.phase('gpu-preflight', [1], 'prepare', [], 'prepared')
            self.phase('train-hyper-direct-v5b', self.plan['seeds'], 'train', [], 'selected')
            self.compare()
            self.phase('paired-test', self.plan['seeds'], 'test', [], 'evaluation_complete')
            self.compare(after_test=True)
            self.save(status='completed', phase='completed', finished_at=now(), report=str(ROOT / 'RESULTS_ANALYSIS.md'))
        except BaseException:
            self.signal_workers(signal.SIGTERM)
            for card, stab in self.stabilities.items():
                if stab.paused:
                    self.signal_workers(signal.SIGCONT, target_card=card)
            for _, p, _ in self.jobs.values():
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    p.wait()
            self.save(status='stopped', finished_at=now(), error=traceback.format_exc())
            raise


def main():
    plan = read(ROOT / 'plan.json')
    for seed_str, cfg in plan['seed_gpu_map'].items():
        card = int(cfg['card'])
        uuid = subprocess.check_output(
            ['nvidia-smi', '-i', str(card), '--query-gpu=uuid', '--format=csv,noheader'], text=True, timeout=6
        ).strip()
        assert cfg['uuid'] == uuid, (seed_str, card, uuid)
    assert all(read(ROOT / 'preflight-cpu.json').values())
    subprocess.run(['sha256sum', '--quiet', '-c', 'source-sha256.txt'], cwd=ROOT, check=True)
    for ref_key, arm_name in (
        ('comparison_root', 'H'),
        ('comparison_d_root', 'D'),
        ('comparison_hd_v3p_root', 'hyper_direct_v3plus'),
        ('comparison_hd_v5a_root', 'hyper_direct_v5a'),
    ):
        ref = Path(plan[ref_key])
        old = read(ref / 'plan.json')
        for k in ('dataset', 'cache_manifest_sha256', 'batch_size', 'threshold',
                  'mixed_validation_seed', 'mixed_test_seed', 'rm_probability',
                  'conditional_single_drop_TAV', 'double_missing_conditional_probability'):
            assert plan[k] == old[k], (ref_key, k)
        assert set(plan['seeds']).issubset(set(old['seeds']))
        for seed in plan['seeds']:
            assert (ref / f'seed{seed}/{arm_name}/test-results.json').is_file()
    if sys.argv[1:] == ['--verify-only']:
        print('Verified source manifest, CPU preflight, GPUs 1/2/3 UUIDs and paired D/H/HDv3+/HDv5a files')
        return
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    q = MultiGPU123Queue(plan)
    with (ROOT / 'launcher.lock').open('a') as own, \
         (ROOT.parent / '.carat-gpu1-v5b.lock').open('a') as l1, \
         (ROOT.parent / '.carat-gpu2-v5b.lock').open('a') as l2, \
         (ROOT.parent / '.carat-gpu3-v5b.lock').open('a') as l3:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for lk in (l1, l2, l3):
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (ROOT / 'launcher.pid').write_text(str(os.getpid()) + '\n')
        q.save(status='running', phase='admission', heartbeat=now())
        q.run()


if __name__ == '__main__':
    main()
