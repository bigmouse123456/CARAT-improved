"""Run stage barriers on physical GPU 2 with independent resource protection."""
import errno
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from summarize import ROOT, read, write, save_validation, final
sys.path.insert(0,str(ROOT/'experiment_tools'))
from resource_guard import resource_snapshot, RiskGuard, now
from pr1_stability import StabilityControl


def stop(signum, frame):
    raise KeyboardInterrupt(f'Coordinator received signal {signum}')


class Queue:
    def __init__(self, plan):
        self.plan, self.jobs = plan, {}
        self.guard, self.stability = RiskGuard(), StabilityControl()
        self.state = dict(status='running',physical_gpu=2,launcher_pid=os.getpid(),started_at=now(),completed=[],running={})

    def save(self, **updates):
        self.state.update(updates)
        write(ROOT/'status.json',self.state)

    def prior_card_lock_held(self):
        # Observe the previous launcher locks; leave the jobs and their handoff alone.
        for name in ('.carat-gpu2-parallel.lock','.carat-gpu2.lock'):
            with (ROOT.parent/name).open('a') as handle:
                try:
                    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except OSError as exc:
                    if exc.errno not in (errno.EACCES,errno.EAGAIN): raise
                    return True
        return False

    def signal_workers(self, sig):
        for _, job, _ in self.jobs.values():
            if job.poll() is None:
                try: os.killpg(job.pid,sig)
                except ProcessLookupError: pass

    def monitor(self):
        pids = [job.pid for _,job,_ in self.jobs.values() if job.poll() is None]
        info = resource_snapshot(pids,2)
        rss=[]
        for pid in pids:
            try:
                rss.append(next(int(line.split()[1])//1024 for line in Path(f'/proc/{pid}/status').read_text().splitlines() if line.startswith('VmRSS:')))
            except (FileNotFoundError,StopIteration):
                continue
        temperature, = subprocess.check_output(['nvidia-smi','-i','2','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=6).strip().split(',')
        action,message=self.stability.observe(info,max(rss,default=0),time.monotonic())
        kind,reason=self.guard.evaluate(info)
        prior = self.prior_card_lock_held()
        info.update(own_rss_mib=sum(rss),temperature_c=int(temperature),stability_action=action,prior_gpu2_job=prior)
        write(ROOT/'gpu-monitor.json',info)
        if kind or action=='stop' or (pids and int(temperature)>=84) or sum(rss)>18000:
            raise RuntimeError(f'Resource protection: {kind or action or "resource ceiling"}; {reason or message or info}')
        if action in ('pause','resume'):
            self.signal_workers(signal.SIGSTOP if action=='pause' else signal.SIGCONT)
        # While another CARAT run has the regular GPU2 lock, allow one new worker with ample headroom.
        room = 1 if prior else self.plan['max_jobs']
        admission = (not self.stability.paused and info['gpu_free_mib'] >= (20000 if prior else 16000)
                     and info['host_available_mib']>=92160 and info['memory_pressure_full_avg10']<1
                     and int(temperature)<=72)
        return room if admission else 0

    def start(self, tag, seed, op, args, expected):
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=self.plan['physical_gpu_uuid'], CARAT_GPU_ACTIVE_FRACTION=str(self.plan['gpu_active_duty_fraction']),
                 OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
        log=ROOT/f'{tag}-seed{seed}.log'
        with log.open('x') as stream:
            process=subprocess.Popen(['nice','-n','10','ionice','-c','3',sys.executable,'-Bu',str(ROOT/'source_code/train_alpha_hmg_slot.py'),op,str(seed),*args],
                                stdout=stream,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        self.jobs[seed]=(tag,process,expected)
        self.state['running'][str(seed)]=dict(pid=process.pid,log=str(log),progress=str(ROOT/f'progress-seed{seed}.json'))
        self.save(admission='worker_started')

    def phase(self, tag, seeds, op, args, expected):
        self.save(phase=tag)
        pending=list(seeds)
        next_launch=0.
        while pending or self.jobs:
            for seed,(_,job,expected) in list(self.jobs.items()):
                rc=job.poll()
                if rc is None: continue
                path=ROOT/f'progress-seed{seed}.json'
                if rc or not path.exists() or read(path).get('phase')!=expected:
                    raise RuntimeError(f'{tag} seed {seed} did not finish; exit {rc}. See {tag}-seed{seed}.log')
                del self.jobs[seed],self.state['running'][str(seed)]
                self.state['completed'].append(f'{tag}:seed{seed}'); self.save()
            room=self.monitor()
            if pending and len(self.jobs)<room and time.monotonic()>=next_launch:
                self.start(tag,pending.pop(0),op,args,expected)
                next_launch=time.monotonic()+10
            elif pending and room==0:
                self.save(admission='waiting_for_gpu2_headroom')
            time.sleep(2)

    def run(self):
        try:
            self.phase('preflight',[1],'prepare',[],'prepared')
            completed=[]
            for index,arms in enumerate(self.plan['phase_order'],1):
                self.phase(f'stage-{index}',self.plan['seeds'],'train',arms,'selected')
                completed.extend(arms)
                save_validation(index,self.plan,arms,completed)
                self.save(last_validation=str(ROOT/f'stage-{index}-validation.md'))
            self.phase('test-cache',[1],'prepare-test',[],'test_prepared')
            self.phase('final-test',self.plan['seeds'],'test',[],'evaluation_complete')
            final(self.plan)
            self.save(status='completed',phase='completed',finished_at=now(),report=str(ROOT/'RESULTS_ANALYSIS.md'))
        except BaseException:
            self.signal_workers(signal.SIGTERM)
            if self.stability.paused: self.signal_workers(signal.SIGCONT)
            for _,job,_ in self.jobs.values():
                try: job.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    try: os.killpg(job.pid,signal.SIGKILL)
                    except ProcessLookupError: pass
                    job.wait()
            self.save(status='stopped',finished_at=now(),error=traceback.format_exc())
            raise


if __name__=='__main__':
    plan=read(ROOT/'plan.json')
    physical=subprocess.check_output(['nvidia-smi','-i','2','--query-gpu=uuid','--format=csv,noheader'],text=True,timeout=6).strip()
    if physical!=plan['physical_gpu_uuid']:
        raise RuntimeError('GPU2 UUID does not match plan')
    signal.signal(signal.SIGINT,stop)
    signal.signal(signal.SIGTERM,stop)
    with (ROOT.parent/'.carat-gpu2-hmg.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        Queue(plan).run()
