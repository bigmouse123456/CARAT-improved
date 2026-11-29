"""Launch U1_uniform_single & U2_uniform_single_double in parallel on GPU 3 with opt-in resource controls."""
import argparse
import csv
import fcntl
import os
from pathlib import Path
import signal
from statistics import mean
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'experiment_tools'))
sys.path.insert(0, str(ROOT / 'source_code'))
from p1_runtime import add_runtime_arguments, runtime_options, worker_arguments, worker_environment
from source_manifest import verify_manifest

from launch import now, read, stop, write
from finish_remaining import cache_valid, digest
from pr1_stability import StabilityControl
from resource_guard import RiskGuard, resource_snapshot
from summarize import put

ARMS = ('U1_uniform_single', 'U2_uniform_single_double')


class UniformMissingQueue:
    def __init__(self, plan, runtime=None):
        self.runtime = runtime if runtime is not None else runtime_options(plan)
        self.plan = plan
        self.arm_map = plan['arm_gpu_map']
        self.cards = sorted({int(cfg['card']) for cfg in self.arm_map.values()})
        self.guards = {c: RiskGuard() for c in self.cards} if self.runtime['resource_guard'] else {}
        self.stabilities = {c: StabilityControl() for c in self.cards} if self.runtime['resource_guard'] else {}
        self.jobs = {}
        self.state = dict(
            status='initializing',
            arm_gpu_map=self.arm_map,
            launcher_pid=os.getpid(),
            started_at=now(),
            completed=[],
            running={},
            experiment=plan['experiment'],
        )

    def save(self, **kw):
        self.state.update(kw)
        write(ROOT / 'status.json', self.state)

    def signal_workers(self, sig, target_card=None):
        for arm, (_, p, _) in self.jobs.items():
            if target_card is not None and int(self.arm_map[arm]['card']) != target_card:
                continue
            if p.poll() is None:
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    pass

    def monitor_all_cards(self):
        if not self.runtime['resource_guard']:
            return set(self.cards)
        admissible_cards = set()
        monitors = {}
        total_rss = 0
        for card in self.cards:
            card_pids = [
                job.pid for arm, (_, job, _) in self.jobs.items()
                if int(self.arm_map[arm]['card']) == card and job.poll() is None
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
            if kind or action == 'stop' or (card_pids and temperature >= 84) or total_rss > 28000:
                write(ROOT / 'gpu-monitor.json', monitors)
                raise RuntimeError(f'GPU {card} resource protection: {kind or action}; {reason or message}')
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

    def start(self, tag, arm, op, expected):
        cfg = self.arm_map[arm]
        env = worker_environment(
            self.runtime,
            CUDA_VISIBLE_DEVICES=cfg['uuid'],
            OMP_NUM_THREADS='4',
            MKL_NUM_THREADS='4',
            OPENBLAS_NUM_THREADS='4',
            PYTHONDONTWRITEBYTECODE='1',
            PYTHONUNBUFFERED='1',
        )
        log = ROOT / f'{tag}-{arm}-seed1-gpu{cfg["card"]}.log'
        with log.open('x') as out:
            p = subprocess.Popen(
                [sys.executable, '-Bu',
                 str(ROOT / 'source_code/run_p1_uniform_missing.py'), op, '1', arm] + worker_arguments(self.runtime),
                stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True,
            )
        self.jobs[arm] = (tag, p, expected)
        self.state['running'][arm] = dict(
            pid=p.pid, gpu=cfg['card'], log=str(log), progress=str(ROOT / f'progress-{arm}-seed1.json')
        )
        self.save(admission='worker_started', heartbeat=now())

    def reap(self):
        for arm, (tag, p, expected) in list(self.jobs.items()):
            code = p.poll()
            if code is None:
                continue
            del self.jobs[arm]
            self.state['running'].pop(arm, None)
            if code != 0:
                raise RuntimeError(f'{tag} {arm} failed with exit code {code}')
            prog = read(ROOT / f'progress-{arm}-seed1.json')
            phase_ok = prog.get('phase') == expected or prog.get('event') == expected
            if not phase_ok:
                raise RuntimeError(f'Unexpected progress state for {tag} {arm}: {prog}')
            self.state['completed'].append(f'{tag}:{arm}@gpu{self.arm_map[arm]["card"]}')
            self.save(heartbeat=now())

    def phase(self, tag, arms, op, expected):
        pending = list(arms)
        self.save(phase=tag, heartbeat=now())
        while pending or self.jobs:
            admissible_cards = self.monitor_all_cards()
            self.reap()
            for arm in list(pending):
                card = int(self.arm_map[arm]['card'])
                if card in admissible_cards:
                    pending.remove(arm)
                    self.start(tag, arm, op, expected)
            if pending or self.jobs:
                time.sleep(2.5)

    def summarize(self):
        ref_p1 = read(Path(self.plan['comparison_p1asym_root']) / 'seed1/P1_unified_asym/test-results.json')
        p1_map = {r['condition']: r for r in ref_p1['rows']}
        u1 = read(ROOT / 'seed1/U1_uniform_single/test-results.json')
        u1_c0 = read(ROOT / 'seed1/U1_uniform_single/c0-test-results.json')
        u2 = read(ROOT / 'seed1/U2_uniform_single_double/test-results.json')
        u2_c0 = read(ROOT / 'seed1/U2_uniform_single_double/c0-test-results.json')

        u1_map = {r['condition']: r for r in u1['rows']}
        u1_c0_map = {r['condition']: r for r in u1_c0['rows']}
        u2_map = {r['condition']: r for r in u2['rows']}
        u2_c0_map = {r['condition']: r for r in u2_c0['rows']}

        records = []
        for name, data in (('C0@U1', u1_c0), ('U1_uniform_single', u1), ('C0@U2', u2_c0), ('U2_uniform_single_double', u2)):
            ep = data.get('selection', {}).get('epoch', 0)
            records.extend(dict(seed=1, arm=name, selected_epoch=ep, **r) for r in data['rows'])
        out = ROOT / 'uniform-missing-seed1.csv'
        with out.with_suffix('.tmp').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        out.with_suffix('.tmp').replace(out)

        def val(m, cond, metric):
            if cond == 'fixed_six_mean':
                return 100.0 * mean(m[c][metric] for c in ('TA', 'TV', 'AV', 'T', 'A', 'V'))
            if cond == 'fixed_single_mean':
                return 100.0 * mean(m[c][metric] for c in ('TA', 'TV', 'AV'))
            return 100.0 * m[cond][metric]

        lines = [
            '# 三模态均匀缺失分布对比报告（Seed 1，卡 3，基于 P1_unified_asym）',
            '',
            f"- **`U1_uniform_single`（三模态均匀单缺失）**：`rm=0.5, double=0.0, drop_TAV=[1/3,1/3,1/3]`（选模 `ep={u1['selection']['epoch']}`）",
            f"- **`U2_uniform_single_double`（三模态均匀单+双缺失）**：`rm=0.5, double=0.3, drop_TAV=[1/3,1/3,1/3]`（选模 `ep={u2['selection']['epoch']}`）",
            '',
            '## 表 1：7 种固定模态组合对比（Micro / Macro，%）',
            '',
            '| 固定条件 | C0 (零填充) | 原文本偏重 [0.6/0.2/0.2] | **U1 (均匀单缺失)** | **U2 (均匀单+双缺失)** | U2 − C0 (pp) |',
            '|---|---:|---:|---:|---:|---:|',
        ]
        for cond in ('TAV', 'TA', 'TV', 'AV', 'T', 'A', 'V', 'fixed_single_mean', 'fixed_six_mean'):
            c0_mi, c0_ma = val(u2_c0_map, cond, 'micro_f1'), val(u2_c0_map, cond, 'macro_f1')
            p1_mi, p1_ma = val(p1_map, cond, 'micro_f1'), val(p1_map, cond, 'macro_f1')
            u1_mi, u1_ma = val(u1_map, cond, 'micro_f1'), val(u1_map, cond, 'macro_f1')
            u2_mi, u2_ma = val(u2_map, cond, 'micro_f1'), val(u2_map, cond, 'macro_f1')
            lines.append(
                f'| {cond} | {c0_mi:.2f} / {c0_ma:.2f} | {p1_mi:.2f} / {p1_ma:.2f} | '
                f'**{u1_mi:.2f} / {u1_ma:.2f}** | **{u2_mi:.2f} / {u2_ma:.2f}** | '
                f'{u2_mi - c0_mi:+.2f} / {u2_ma - c0_ma:+.2f} |'
            )

        lines += [
            '',
            '## 表 2：各自混合测试集配对对比（同分布随机掩码，Micro / Macro，%）',
            '',
            '### 2.1 `U1_uniform_single`（50% TAV + 50% 均匀单缺失）',
            '| 混合子集 | 样本数 | C0 零填充 | **U1 模型** | 净提升 (pp) |',
            '|---|---:|---:|---:|---:|',
        ]
        for cond in ('mixed_all', 'mixed_missing', 'mixed_single_missing', 'mixed_missing_text', 'mixed_AV_only'):
            if cond in u1_map:
                n = u1_map[cond]['samples']
                c_mi, c_ma = 100 * u1_c0_map[cond]['micro_f1'], 100 * u1_c0_map[cond]['macro_f1']
                m_mi, m_ma = 100 * u1_map[cond]['micro_f1'], 100 * u1_map[cond]['macro_f1']
                lines.append(f'| {cond} | {n} | {c_mi:.2f} / {c_ma:.2f} | **{m_mi:.2f} / {m_ma:.2f}** | **{m_mi - c_mi:+.2f} / {m_ma - c_ma:+.2f}** |')

        lines += [
            '',
            '### 2.2 `U2_uniform_single_double`（50% TAV + 35% 均匀单缺失 + 15% 均匀双缺失）',
            '| 混合子集 | 样本数 | C0 零填充 | **U2 模型** | 净提升 (pp) |',
            '|---|---:|---:|---:|---:|',
        ]
        for cond in ('mixed_all', 'mixed_missing', 'mixed_single_missing', 'mixed_double_missing', 'mixed_missing_text', 'mixed_AV_only', 'mixed_A_only'):
            if cond in u2_map:
                n = u2_map[cond]['samples']
                c_mi, c_ma = 100 * u2_c0_map[cond]['micro_f1'], 100 * u2_c0_map[cond]['macro_f1']
                m_mi, m_ma = 100 * u2_map[cond]['micro_f1'], 100 * u2_map[cond]['macro_f1']
                lines.append(f'| {cond} | {n} | {c_mi:.2f} / {c_ma:.2f} | **{m_mi:.2f} / {m_ma:.2f}** | **{m_mi - c_mi:+.2f} / {m_ma - c_ma:+.2f}** |')

        put(ROOT / 'RESULTS_ANALYSIS.md', '\n'.join(lines) + '\n')

    def run(self):
        try:
            assert all(cache_valid(self.plan, k) for k in ('train', 'valid', 'test'))
            self.phase('gpu-preflight', ['U1_uniform_single'], 'prepare', 'prepared')
            self.phase('train-uniform', ARMS, 'train', 'selected')
            self.phase('test-uniform', ARMS, 'test', 'evaluation_complete')
            self.summarize()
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
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-only', action='store_true',
                        help='Verify full manifest and CPU protocol regression tests; start no workers.')
    add_runtime_arguments(parser, launcher=True)
    args = parser.parse_args()
    plan = read(ROOT / 'plan.json')
    runtime = runtime_options(plan, args)
    count = verify_manifest(ROOT)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.executable, '-B', str(ROOT / 'source_code/tests/test_p1_protocol.py')],
                   cwd=ROOT, env=env, check=True)
    print(f'Verified {count} source/config files and shared selection protocol', flush=True)
    if args.verify_only:
        if any(ROOT.glob('seed*/**/selection.json')):
            print('Existing checkpoints are historical; verification does not reselect or retrain them.')
        return
    for cfg in plan['arm_gpu_map'].values():
        uuid = subprocess.check_output(
            ['nvidia-smi', '-i', str(cfg['card']), '--query-gpu=uuid', '--format=csv,noheader'],
            text=True, timeout=6).strip()
        if cfg['uuid'] != uuid:
            raise ValueError(f'GPU UUID mismatch: {cfg} != {uuid}')
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    queue = UniformMissingQueue(plan, runtime=runtime)
    # Prevent duplicate launch of THIS run; sharing a GPU with other runs is allowed.
    with (ROOT / 'launcher.lock').open('a') as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue.run()


if __name__ == '__main__':
    main()
