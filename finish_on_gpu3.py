"""Resume the existing HMG run on GPU 3 under a single experiment lock."""
from collections import deque
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from finish_remaining import Remaining, ROOT, check_unchanged, now, read, stop, write
from launch import resource_snapshot
from summarize import put


class GPU3Remaining(Remaining):
    def __init__(self,plan,archive):
        super().__init__(plan,archive)
        self.state['physical_gpu']=3
        self.healthy_window=deque(maxlen=8)
        self.load_window=deque(maxlen=6)
        self.load_paused=False
        self.paused_workers=False

    def signal_workers(self,sig):
        super().signal_workers(sig)
        # The inherited cleanup checks PSI only. Release workers paused for GPU load as well.
        if sig==signal.SIGTERM and self.paused_workers:
            super().signal_workers(signal.SIGCONT)

    def save(self,**updates):
        if updates.get('admission')=='waiting_for_gpu2_headroom':
            updates['admission']='waiting_for_gpu3_headroom'
        if updates.get('admission')=='worker_started':
            updates.update(wait_reason=None)
        if updates.get('status')=='completed':
            report=Path(updates['report'])
            text=report.read_text()
            text=text.replace('卡 2 顺序验证总报告','顺序验证总报告',1)
            text += '\n原实验在卡 2 完成八组训练；卡 3 补跑 EMA 种子 3、分类重训和统一测试。\n'
            put(report,text)
        super().save(**updates)

    def launch_gpu3(self,seed,tag,op,args,expected):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=self.plan['physical_gpu_uuid'],
            CARAT_GPU_ACTIVE_FRACTION=str(self.plan['gpu_active_duty_fraction']),
            OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',
            PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
        log=ROOT/f'{tag}-gpu3-seed{seed}.log'
        with log.open('x') as out:
            p=subprocess.Popen(['nice','-n','10','ionice','-c','3',sys.executable,'-Bu',
                 str(ROOT/'run_hmg_on_gpu3.py'),op,str(seed),*args], stdout=out,stderr=subprocess.STDOUT,
                 env=env,start_new_session=True)
        self.jobs[seed]=(tag,p,expected)
        self.state['running'][str(seed)]=dict(pid=p.pid,log=str(log),progress=str(ROOT/f'progress-seed{seed}.json'))
        self.save(admission='worker_started')

    def start(self,tag,seed,op,args,expected):
        return self.launch_gpu3(seed,tag,op,args,expected)

    def monitor(self):
        card=self.plan['physical_gpu']
        pids=[p.pid for _,p,_ in self.jobs.values() if p.poll() is None]
        info=resource_snapshot(pids,card)
        rss=[]
        for pid in pids:
            try:
                rss.append(next(int(s.split()[1])//1024 for s in Path(f'/proc/{pid}/status').read_text().splitlines() if s.startswith('VmRSS:')))
            except (FileNotFoundError,StopIteration):
                pass
        temp,power=(float(v) for v in subprocess.check_output(['nvidia-smi','-i',str(card),
            '--query-gpu=temperature.gpu,power.draw','--format=csv,noheader,nounits'],text=True,timeout=6).strip().split(','))
        others_output=subprocess.check_output(['nvidia-smi','-i',str(card),'--query-compute-apps=pid',
            '--format=csv,noheader,nounits'],text=True,timeout=6).splitlines()
        others=sorted(int(s.strip()) for s in others_output if s.strip().isdigit() and int(s.strip()) not in pids)
        sharing=bool(others)
        action,message=self.stability.observe(info,max(rss,default=0),time.monotonic())
        kind,reason=self.guard.evaluate(info)
        max_power = (420 if card == 2 else 385) if sharing else 440
        max_util = (85 if card == 2 else 74) if sharing else 80
        card0_paced = card == 0 and self.plan['max_jobs'] == 1 and self.plan['gpu_active_duty_fraction'] <= .02
        if card == 0 and not card0_paced:
            raise RuntimeError('Card 0 requires a single low-duty worker')
        if card0_paced:
            power_limit=float(subprocess.check_output(['nvidia-smi','-i',str(card),
                '--query-gpu=power.limit','--format=csv,noheader,nounits'],text=True,timeout=6).strip())
            # Treat compute utilization as a throughput cost, retaining power and thermal limits.
            safe=(temp<=76 and power<=power_limit-10 and info['memory_util_pct']<=60
                  and info['gpu_free_mib']>=20000 and info['host_available_mib']>=92160
                  and info['memory_pressure_full_avg10']<.5 and not self.stability.paused)
            self.healthy_window.append(safe)
            healthy=(sum(self.healthy_window)>=3 and all(list(self.healthy_window)[-2:]))
            hot_or_busy=(temp>=79 or power>=power_limit-4 or info['gpu_free_mib']<12288)
            info.update(power_limit_w=power_limit,card0_paced=True,gpu_active_duty_fraction=self.plan['gpu_active_duty_fraction'])
        else:
            safe=(temp<=70 and power<=max_power
                  and info['gpu_util_pct']<=max_util and info['memory_util_pct']<=55
                  and info['gpu_free_mib']>=(22000 if sharing else 16000) and info['host_available_mib']>=92160
                  and info['memory_pressure_full_avg10']<.5 and not self.stability.paused)
            self.healthy_window.append(safe)
            healthy=(sum(self.healthy_window)>=6 and all(list(self.healthy_window)[-2:]))
            hot_or_busy=sharing and (temp>=75 or power>=485 or info['gpu_util_pct']>=94)
        self.load_window.append(hot_or_busy)
        if sum(self.load_window)>=5 and pids:
            self.load_paused=True
        if self.load_paused and healthy:
            self.load_paused=False
        pause=self.load_paused or self.stability.paused
        if pause!=self.paused_workers:
            self.signal_workers(signal.SIGSTOP if pause else signal.SIGCONT)
            self.paused_workers=pause
        limit = self.plan['max_jobs']
        if sharing:
            limit = min(limit, self.plan.get('max_shared_jobs', 1))
        room = limit if healthy and not pause else 0
        info.update(own_rss_mib=sum(rss),temperature_c=temp,power_w=power,other_compute_pids=others,
                    recovery_admission_cap=room,healthy_samples=sum(self.healthy_window),
                    stability_action=action,load_paused=self.load_paused)
        write(ROOT/'gpu-monitor.json',info)
        if kind or action=='stop' or (pids and temp>=84) or sum(rss)>18000:
            raise RuntimeError(f'Resource protection: {kind or action or "resource ceiling"}; {reason or message or info}')
        if pause:
            self.save(admission=f'paused_for_gpu{card}_headroom',wait_reason=f'Waiting for shared GPU {card} load or host pressure to recover')
        elif self.state.get('admission')==f'paused_for_gpu{card}_headroom':
            self.save(admission='worker_started' if pids else f'waiting_for_gpu{card}_headroom')
        if not self.jobs and not room and time.monotonic()-self.last_status_wait>=12:
            self.save(wait_reason=f'Waiting for sustained safe load on physical GPU {card}',other_compute_pids=others)
            self.last_status_wait=time.monotonic()
        return room


if __name__=='__main__':
    exp=read(ROOT/'plan.json')
    runtime=read(ROOT/'gpu3-runtime.json')
    assert runtime['physical_gpu']==3
    actual=subprocess.check_output(['nvidia-smi','-i','3','--query-gpu=uuid','--format=csv,noheader'],
                                   text=True,timeout=6).strip()
    assert actual==runtime['physical_gpu_uuid']
    check_unchanged(exp)
    if sys.argv[1:]==['--verify-only']:
        print('passed: frozen source, 8 selections, physical GPU 3 UUID')
        raise SystemExit(0)
    signal.signal(signal.SIGINT,stop)
    signal.signal(signal.SIGTERM,stop)
    with (ROOT.parent/'.carat-gpu2-hmg.lock').open('a') as same_run, (ROOT.parent/'.carat-gpu3-hmg.lock').open('a') as gpu3:
        fcntl.flock(same_run,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(gpu3,fcntl.LOCK_EX|fcntl.LOCK_NB)
        archive=ROOT/('migration-to-gpu3-'+now()[:19].replace(':','').replace('-',''))
        archive.mkdir()
        for name in ('status.json','launcher.pid','gpu-monitor.json'):
            src=ROOT/name
            if src.exists():
                (archive/name).write_bytes(src.read_bytes())
        exp.update(runtime)
        (ROOT/'launcher.pid').write_text(str(os.getpid())+'\n')
        q=GPU3Remaining(exp,archive)
        q.state['original_gpu2_archive']=str(read(archive/'status.json').get('recovery_archive'))
        q.run()
