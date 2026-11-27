"""Run paired experiments with instability-first and slowdown-risk resource protection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import traceback
from zoneinfo import ZoneInfo
from run_rm_comparison import collect_training_results
from validation_protocol import record_policy, AUTHOR

PYTHON='/home/lyz/.conda/envs/carat/bin/python'


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def write(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2))
    temporary.replace(path)


def process_info(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return dict(state=fields[0],starttime=fields[19])
    except (FileNotFoundError,ProcessLookupError):
        return None


def active_foreign(rows,gpu_uuid,own,tolerated,inspect=process_info):
    result=[]
    for uuid,pid in rows:
        if uuid!=gpu_uuid or pid in own:
            continue
        info=inspect(pid)
        if info is None:
            continue
        if info['state'] in ('T','t') and tolerated.get(str(pid))==info['starttime']:
            continue
        result.append(pid)
    return sorted(set(result))


def gpu_rows():
    output=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
        '--format=csv,noheader,nounits'],text=True,timeout=5)
    return [(line.split(',')[0].strip(),int(line.split(',')[1].strip())) for line in output.splitlines() if line.strip()]


def memory_available_mib():
    values=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
    return int(values['MemAvailable'].split()[0])//1024



def proc(pid):
 try:
  fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
  return dict(state=fields[0],starttime=fields[19],exitcode=os.waitstatus_to_exitcode(int(fields[49])) if fields[0]=='Z' else None)
 except (FileNotFoundError,ProcessLookupError):return None

def risk(snapshot):
 # These are conservative risk proxies, not measurements of another user's slowdown.
 if snapshot['gpu_free_mib']<4096 or snapshot['host_available_mib']<32768:
  return 'crash_risk','Insufficient memory headroom: GPU <4GiB or host <32GiB'
 if snapshot.get('memory_pressure_full_avg10',0)>10:
  return 'crash_risk','Sustained host memory stalls indicate severe memory pressure'
 if snapshot.get('measured_other_slowdown_fraction',0)>=.60:
  return 'slowdown_risk','Observed external throughput degradation reaches 60%'
 external=snapshot['external_gpu_active_pids']
 if external and snapshot['gpu_util_pct']>=90 and snapshot['own_sm_pct']>=60:
  return 'slowdown_risk','GPU saturated while our process materially consumes SM time; >=60% external slowdown is plausible, not measured'
 if external and snapshot['memory_util_pct']>=90 and snapshot['own_mem_pct']>=60:
  return 'slowdown_risk','Memory activity saturated while our process materially uses memory; >=60% external slowdown is plausible, not measured'
 if external and not snapshot['process_utilization_available'] and snapshot['gpu_util_pct']>=90:
  return 'slowdown_risk','Saturated shared GPU without process-level attribution; cannot rule out >=60% slowdown'
 return None,None

def resource_snapshot(own_pid, physical_gpu=1):
 own_pids=set(own_pid) if isinstance(own_pid,(list,tuple,set)) else {own_pid}
 gpu=subprocess.check_output(['nvidia-smi','-i',str(physical_gpu),'--query-gpu=memory.free,utilization.gpu,utilization.memory','--format=csv,noheader,nounits'],text=True,timeout=5).strip().split(',')
 memory=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
 pressure=Path('/proc/pressure/memory').read_text().splitlines()
 full=float(next(line for line in pressure if line.startswith('full ')).split('avg10=')[1].split()[0])
 pmon=subprocess.check_output(['nvidia-smi','pmon','-i',str(physical_gpu),'-s','um','-c','1'],text=True,timeout=5)
 own_sm=own_mem=0;active=[];others=[];attribution=False
 for line in pmon.splitlines():
  fields=line.split()
  if not fields or fields[0].startswith('#') or len(fields)<5 or fields[2]!='C':continue
  pid=int(fields[1]);sm=int(fields[3]) if fields[3].isdigit() else None;mem=int(fields[4]) if fields[4].isdigit() else None
  info=proc(pid)
  if pid in own_pids:
   if sm is not None:attribution=True;own_sm+=sm
   if mem is not None:own_mem+=mem
  else:
   others.append(dict(pid=pid,state=info['state'] if info else None,sm_pct=sm,memory_activity_pct=mem))
   if info and info['state'] not in ['T','t','Z'] and ((sm or 0)>0 or (mem or 0)>0 or (sm is None and mem is None)):
    active.append(pid)
 return dict(time_local=now(),physical_gpu=physical_gpu,gpu_free_mib=int(gpu[0]),gpu_util_pct=int(gpu[1]),memory_util_pct=int(gpu[2]),
  host_available_mib=int(memory['MemAvailable'].split()[0])//1024,memory_pressure_full_avg10=full,
  own_pid=sorted(own_pids),own_sm_pct=own_sm,own_mem_pct=own_mem,external_processes=others,external_gpu_active_pids=active,
  process_utilization_available=attribution,slowdown_is_measured=False,slowdown_limit_fraction=.60,
  rule_order=['crash_risk','slowdown_risk'],new_process_presence_alone_causes_stop=False)

def main(root):
    handle=(root/'launcher.lock').open('w')
    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert json.loads((root/'status.json').read_text())['status']=='prepared_shared_gpu'
    for name,digest in json.loads((root/'source-sha256.json').read_text()).items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
    config=json.loads((root/'config.json').read_text())
    all_jobs=json.loads((root/'plan.json').read_text())
    jobs=[job for job in all_jobs if job.get('execution_required',True)]
    physical_gpu=int(config.get('physical_gpu',1))
    jobs.sort(key=lambda j:(j['seed'],j['variant']!='carat',j['dataset']!='m3ed'))
    gpu_uuid=subprocess.check_output(['nvidia-smi','-i',str(physical_gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True,timeout=5).strip()
    tolerated=config.get('tolerated_stopped_process_starttimes',{})
    stopped,finished=threading.Event(),threading.Event()
    lock=threading.RLock()
    own=set();processes={}
    state=dict(status='running',launcher_pid=os.getpid(),started_at=now(),physical_gpu=physical_gpu,
               gpu_uuid=gpu_uuid,current={},completed=[j['key'] for j in all_jobs if not j.get('execution_required',True)],failed=[],
               pending=[j['key'] for j in jobs],tolerated_stopped_pids=list(tolerated),
               no_auto_resume=True,validation_protocol=AUTHOR,new_training_jobs=sum(j['training_required'] for j in all_jobs),reused_training_jobs=sum(not j['training_required'] for j in all_jobs))

    def persist():
        write(root/'status.json',state)

    def stop(reason,external=None):
        with lock:
            if stopped.is_set(): return
            stopped.set()
            state.update(status='stopped_for_resource_protection',stop_reason=reason,
                         foreign_active_pids=external or [],stopped_at=now())
            targets=list(processes.values())
            for process in targets:
                if process.poll() is None:
                    try: os.killpg(process.pid,signal.SIGTERM)
                    except ProcessLookupError: pass
            persist();write(root/'resource-stop-event.json',state)
        for process in targets:
            try: process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try: os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError: pass
        print('STOP',reason,external,flush=True)

    def check():
        with lock:
            snapshot=resource_snapshot(sorted(own),physical_gpu)
            kind,reason=risk(snapshot)
            snapshot.update(status='watching',monitor_pid=os.getpid(),interval_seconds=2,
                            no_auto_resume=True,guard_policy_version=2)
            write(root/f'gpu{physical_gpu}-monitor.json',snapshot)
        if kind:
            with lock:
                state['stop_category']=kind
            stop(reason,snapshot['external_gpu_active_pids'])
        return not stopped.is_set()

    def guard():
        failures=0
        while not stopped.is_set() and not finished.is_set():
            try: check();failures=0
            except Exception as error:
                failures+=1
                if failures>=3: stop('Resource monitoring failed three times: '+str(error))
            finished.wait(2)

    def spawn(command,log_path,key,stage):
        with lock:
            if stopped.is_set() or not check(): return None
            environment=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1')
            if config.get('gpu_allocator_fraction') is not None:
                environment['CARAT_GPU_MEMORY_FRACTION']=str(config['gpu_allocator_fraction'])
            with log_path.open('x') as log:
                process=subprocess.Popen(command,cwd=root/'source_code',stdout=log,
                    stderr=subprocess.STDOUT,start_new_session=True,env=environment)
            own.add(process.pid);processes[key]=process
            state['current'][key]=dict(stage=stage,pid=process.pid)
            persist()
        code=process.wait()
        with lock:
            own.discard(process.pid)
            processes.pop(key,None)
        if stopped.is_set(): return None
        if code: raise RuntimeError(f'{stage} exited with code {code}')
        return process.pid

    def run_job(job):
        folder=Path(job['directory']);record=None;key=job['key']
        try:
            with lock:
                if stopped.is_set(): return
                folder.mkdir(parents=True,exist_ok=False)
                if not job['training_required']:
                    prior=Path(job['reuse_training_from'])
                    record=json.loads((prior/'experiment.json').read_text())
                    assert record['status']=='completed'
                    record_policy(record,AUTHOR)
                    record.update(status='evaluating',training_reused=True,reuse_training_from=str(prior),
                        evaluation_gpu=physical_gpu,evaluation_started_at=now(),key=key)
                    for name in ['results.json','validation-history.json','command.json']:
                        (folder/name).write_bytes((prior/name).read_bytes())
                else:
                    record=dict(job,status='running',started_at=now(),physical_gpu=physical_gpu)
                    write(folder/'command.json',job['command'])
                write(folder/'experiment.json',record)
            if job['training_required']:
                pid=spawn(job['command'],folder/'console.log',key,'training')
                if pid is None: return
                record['training_pid']=pid
                collect_training_results(folder,job,20)
            with lock:
                if stopped.is_set(): return
                record.update(status='evaluating',evaluation_gpu=physical_gpu)
                write(folder/'experiment.json',record)
            pid=spawn(job['evaluation_command'],folder/'evaluation.log',key,'evaluation')
            if pid is None: return
            with lock:
                record.update(status='completed',finished_at=now(),evaluation_pid=pid)
                state['completed'].append(key);state['pending'].remove(key)
                state['current'].pop(key,None)
                write(folder/'experiment.json',record);persist()
                print('COMPLETED',key,flush=True)
        except Exception:
            with lock:
                if stopped.is_set(): return
                if record is None: record=dict(job)
                record.update(status='failed',error=traceback.format_exc(),finished_at=now())
                state['failed'].append(key);state['current'].pop(key,None)
                if folder.exists(): write(folder/'experiment.json',record)
                persist();print(record['error'],flush=True)
            stop('Experiment failed; halt remaining jobs to avoid wasting resources')
        finally:
            if stopped.is_set() and record is not None and record.get('status') not in ('completed','failed'):
                with lock:
                    record.update(status=state['status'],stop_reason=state['stop_reason'],no_auto_resume=True)
                    write(folder/'experiment.json',record)

    persist()
    if not check(): return
    monitor=threading.Thread(target=guard,daemon=True);monitor.start()
    try:
        with ThreadPoolExecutor(max_workers=int(config.get('max_concurrent_jobs',2))) as pool:
            list(pool.map(run_job,jobs))
        if not stopped.is_set():
            state['status']='summarizing';persist()
            subprocess.run([PYTHON,str(root/'experiment_tools'/config.get('summary_script','summarize_rm_comparison.py')),'--root',str(root)],check=True)
            state.update(status='completed',finished_at=now());persist()
    except BaseException:
        stop('Launcher failure: '+traceback.format_exc())
        raise
    finally:
        finished.set();monitor.join(timeout=12)
        write(root/f'gpu{physical_gpu}-monitor.json',dict(status=state['status'],time_local=now(),physical_gpu=physical_gpu,
            own_pids=sorted(own),monitoring_finished=True,no_auto_resume=True))
    print(json.dumps(state,ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True)
    main(parser.parse_args().root.resolve())
