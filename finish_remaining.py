"""Recover the unfinished HMG stages on physical GPU 2, retaining completed runs."""
import fcntl
import hashlib
import os
import signal
import subprocess
import sys
import time
import traceback

from launch import Queue, ROOT, now, read, stop, write
from summarize import audit, final, put, save_validation, seed_dir


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def selected(plan, seed, arm):
    folder = seed_dir(seed, arm)
    path = folder/'selection.json'
    if not path.exists():
        return False
    pick, hist = read(path), read(folder/'history.json')
    size = pick['trained_epochs']
    prefix = 'head_' if arm.endswith('_head') else ''
    assert plan[prefix+'minimum_epochs'] <= size <= plan[prefix+'epochs']
    assert [r['epoch'] for r in hist] == list(range(size+1))
    best = max(hist, key=lambda r:r['validation_mixed_missing'])
    assert (best['epoch'],best['validation'],best['validation_mixed_missing']) == (
        pick['epoch'],pick['validation'],pick['score'])
    assert digest(folder/'best.pt') == pick['checkpoint_sha256']
    return True


def cache_valid(plan, split):
    folder = ROOT/'zero-cache'
    meta = folder/f'{split}.json'
    pt = folder/f'{split}.pt'
    return (meta.exists() and pt.exists() and read(meta)['reference'] == plan['cache_manifest_sha256']
            and read(meta)['sha256'] == digest(pt))


class Remaining(Queue):
    def __init__(self, plan, archive):
        super().__init__(plan)
        self.archive = archive
        self.healthy = 0
        self.last_status_wait = 0.

    def monitor(self):
        limit = super().monitor()
        info = read(ROOT/'gpu-monitor.json')
        own = set(info['own_pid'])
        # Query compute contexts directly; pmon may temporarily omit competing workers.
        lines = subprocess.check_output(['nvidia-smi','-i','2','--query-compute-apps=pid',
            '--format=csv,noheader,nounits'],text=True,timeout=6).splitlines()
        others = sorted(int(x.strip()) for x in lines if x.strip().isdigit() and int(x.strip()) not in own)
        power_text = subprocess.check_output(['nvidia-smi','-i','2','--query-gpu=power.draw',
            '--format=csv,noheader,nounits'],text=True,timeout=6).strip()
        power = float(power_text)
        sharing = bool(others or info['prior_gpu2_job'])
        safe = (limit > 0 and info['memory_pressure_full_avg10'] < .5
                and info['temperature_c'] <= 70 and info['gpu_free_mib'] >= (22000 if sharing else 16000)
                and info['gpu_util_pct'] <= (50 if sharing else 75)
                and info['memory_util_pct'] <= (30 if sharing else 60)
                and power <= (370 if sharing else 440))
        self.healthy = self.healthy + 1 if safe else 0
        room = min(1 if sharing else self.plan['max_jobs'], limit) if self.healthy >= 6 else 0
        info.update(power_w=power,other_compute_pids=others,consecutive_admission_samples=self.healthy,
                    recovery_admission_cap=room)
        write(ROOT/'gpu-monitor.json',info)
        # The monitor is authoritative even while pending and the progress files are old.
        if not self.jobs and not room and time.monotonic()-self.last_status_wait >= 12:
            self.save(wait_reason='Awaiting 6 consecutive headroom samples on physical GPU 2',
                      other_compute_pids=others)
            self.last_status_wait = time.monotonic()
        return room

    def preserve(self, src):
        if not src.exists():
            return
        dst = self.archive/src.relative_to(ROOT)
        dst.parent.mkdir(parents=True,exist_ok=True)
        src.rename(dst)

    def run(self):
        try:
            completed = []
            reused = []
            self.save(phase='recovery_audit',recovery_archive=str(self.archive))
            assert read(ROOT/'hmg-preflight.json')['exact_zero_slot_and_head']
            for split in ('train','valid'):
                assert cache_valid(self.plan,split), f'Invalid existing {split} cache'
            self.state['completed'].append('preflight:seed1')
            for index, arms in enumerate(self.plan['phase_order'],1):
                for arm in arms:
                    seeds = []
                    for seed in self.plan['seeds']:
                        if selected(self.plan,seed,arm):
                            reused.append(f'{arm}:seed{seed}')
                            continue
                        self.preserve(seed_dir(seed,arm))
                        self.preserve(ROOT/f'stage-{index}-seed{seed}.log')
                        seeds.append(seed)
                    if seeds:
                        tag = f'recovery-stage-{index}-{arm}'
                        self.save(reused_selected=reused)
                        self.phase(tag,seeds,'train',[arm],'selected')
                    completed.append(arm)
                save_validation(index,self.plan,arms,completed)
                self.save(last_validation=str(ROOT/f'stage-{index}-validation.md'),reused_selected=reused)
            audit(self.plan,completed)
            if not cache_valid(self.plan,'test'):
                self.phase('recovery-test-cache',[1],'prepare-test',[],'test_prepared')
            pending = []
            for seed in self.plan['seeds']:
                if any(not (seed_dir(seed,arm)/'test-results.json').exists() for arm in completed):
                    pending.append(seed)
            if pending:
                self.phase('recovery-final-test',pending,'test',[],'evaluation_complete')
            final(self.plan)
            report = ROOT/'RESULTS_ANALYSIS.md'
            text = report.read_text()
            put(report,text+'\n## 恢复记录\n\n第三项种子 3 在第 9 轮中断，只留下历史最优权重。'
                '恢复时沿用原种子、掩码和训练配置从头补跑；前两项以及第三项种子 1、2 保留。'
                '中断尝试未参与最终汇总。\n')
            self.save(status='completed',phase='completed',finished_at=now(),report=str(report))
        except BaseException:
            self.signal_workers(signal.SIGTERM)
            if self.stability.paused:
                self.signal_workers(signal.SIGCONT)
            for _,job,_ in self.jobs.values():
                try:
                    job.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    try: os.killpg(job.pid,signal.SIGKILL)
                    except ProcessLookupError: pass
                    job.wait()
            self.save(status='stopped',finished_at=now(),error=traceback.format_exc())
            raise


def check_unchanged(plan):
    assert plan['physical_gpu']==2
    assert subprocess.check_output(['nvidia-smi','-i','2','--query-gpu=uuid','--format=csv,noheader'],
                                  text=True,timeout=6).strip() == plan['physical_gpu_uuid']
    subprocess.run(['sha256sum','--quiet','-c',str(ROOT/'run-source-SHA256SUMS')],cwd=ROOT,check=True)
    audit(plan,['slot_missing','slot_all'])
    for seed in (1,2):
        assert selected(plan,seed,'slot_all_ema')


if __name__=='__main__':
    plan=read(ROOT/'plan.json')
    check_unchanged(plan)
    if sys.argv[1:] == ['--verify-only']:
        print('Passed: original hashes, GPU 2 UUID, 8 completed selections')
        raise SystemExit(0)
    signal.signal(signal.SIGINT,stop)
    signal.signal(signal.SIGTERM,stop)
    with (ROOT.parent/'.carat-gpu2-hmg.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        archived = ROOT/('interruption-'+now()[:19].replace(':','').replace('-',''))
        archived.mkdir()
        for name in ('status.json','launcher.pid','gpu-monitor.json','progress-seed3.json'):
            p = ROOT/name
            if p.is_file():
                (archived/name).write_bytes(p.read_bytes())
        (ROOT/'launcher.pid').write_text(str(os.getpid())+'\n')
        Remaining(plan,archived).run()
