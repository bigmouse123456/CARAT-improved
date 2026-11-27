"""Resource protection v4: sustained evidence, distinct idle and unavailable telemetry.

SM% and GPU utilization are risk proxies, never external throughput slowdown.
"""
from collections import deque
from pathlib import Path
import subprocess
import time
from run_guarded_confirmation import proc, now


def parse_pmon(output, own_pids, inspect=proc):
    own_pids = set(own_pids)
    entries = []
    for line in output.splitlines():
        fields = line.split()
        if len(fields) < 5 or not fields[0].isdigit() or not fields[1].isdigit() or 'C' not in fields[2]:
            continue
        entries.append((int(fields[1]),
                        int(fields[3]) if fields[3].isdigit() else None,
                        int(fields[4]) if fields[4].isdigit() else None))
    supported = any(sm is not None or mem is not None for _, sm, mem in entries)
    own_rows = [e for e in entries if e[0] in own_pids]
    own_sm_valid = bool(own_rows) and all(e[1] is not None for e in own_rows)
    own_mem_valid = bool(own_rows) and all(e[2] is not None for e in own_rows)
    if own_rows:
        status = 'numeric' if own_sm_valid and own_mem_valid else 'unknown'
    elif supported:
        # A successfully sampled interface can omit an idle/paced process.
        # Record the absence explicitly rather than declaring the API unsupported.
        status = 'absent_this_sample'
        own_sm_valid = own_mem_valid = True
    else:
        status = 'unavailable'
    others, active = [], []
    for pid, sm, mem in entries:
        if pid in own_pids:
            continue
        info = inspect(pid)
        state = info['state'] if info else None
        others.append(dict(pid=pid, state=state, sm_pct=sm, memory_activity_pct=mem))
        if state not in (None, 'T', 't', 'Z') and ((sm or 0) > 0 or (mem or 0) > 0 or (sm is None and mem is None)):
            active.append(pid)
    return dict(own_sm_pct=sum(e[1] or 0 for e in own_rows),
                own_mem_pct=sum(e[2] or 0 for e in own_rows),
                own_sm_sample_valid=own_sm_valid, own_mem_sample_valid=own_mem_valid,
                own_sample_status=status, own_pid_seen=bool(own_rows),
                process_utilization_available=supported,
                external_processes=others, external_gpu_active_pids=active)


def resource_snapshot(own_pids, physical_gpu=0):
    own_pids = list(own_pids)
    fields = subprocess.check_output([
        'nvidia-smi', '-i', str(physical_gpu),
        '--query-gpu=memory.free,utilization.gpu,utilization.memory',
        '--format=csv,noheader,nounits'], text=True, timeout=5).strip().split(',')
    memory = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    pressure = Path('/proc/pressure/memory').read_text().splitlines()
    full = float(next(line for line in pressure if line.startswith('full ')).split('avg10=')[1].split()[0])
    error = None
    try:
        output = subprocess.check_output(['nvidia-smi','pmon','-i',str(physical_gpu),'-s','um','-c','1'],
                                         text=True, stderr=subprocess.STDOUT, timeout=5)
    except (subprocess.SubprocessError, OSError) as exc:
        output, error = '', str(exc)
    parsed = parse_pmon(output, own_pids)
    if error:
        parsed['pmon_error'] = error
    # Health data are still usable if pmon transiently fails.
    return dict(time_local=now(), physical_gpu=physical_gpu, own_pid=own_pids,
        gpu_free_mib=int(fields[0]),gpu_util_pct=int(fields[1]),memory_util_pct=int(fields[2]),
        host_available_mib=int(memory['MemAvailable'].split()[0])//1024,
        memory_pressure_full_avg10=full, slowdown_is_measured=False,
        slowdown_limit_fraction=.60, guard_policy_version=4,
        rule_order=['crash_risk','measured_slowdown','sustained_contention_risk'], **parsed)


class RiskGuard:
    def __init__(self, window_seconds=20., minimum_span=15., minimum_samples=6,
                 telemetry_timeout=60.):
        self.window_seconds, self.minimum_span = window_seconds, minimum_span
        self.minimum_samples, self.telemetry_timeout = minimum_samples, telemetry_timeout
        self.history = deque()
        self.unavailable_since = None

    def evaluate(self, snapshot, timestamp=None):
        t = time.monotonic() if timestamp is None else timestamp
        if snapshot['gpu_free_mib'] < 4096 or snapshot['host_available_mib'] < 32768:
            return 'crash_risk', 'Insufficient memory headroom: GPU <4GiB or host <32GiB'
        if snapshot.get('memory_pressure_full_avg10',0) > 10:
            return 'crash_risk', 'Severe sustained host memory pressure'
        if snapshot.get('measured_other_slowdown_fraction',0) >= .60:
            return 'slowdown_risk', 'Measured external throughput degradation reaches60%'
        if not snapshot['own_pid']:
            self.history.clear(); self.unavailable_since = None
            snapshot['guard_decision'] = 'health_only_no_own_process'
            return None, None
        saturated = snapshot['gpu_util_pct'] >= 90 or snapshot['memory_util_pct'] >= 90
        unavailable = not snapshot['process_utilization_available']
        if unavailable:
            if self.unavailable_since is None:
                self.unavailable_since = t
            if t - self.unavailable_since >= self.telemetry_timeout and saturated:
                return 'monitoring_unavailable', 'Process telemetry unavailable for60s on a saturated GPU; this is NOT a measured60% slowdown'
        else:
            self.unavailable_since = None
        self.history.append((t, dict(snapshot)))
        while self.history and t - self.history[0][0] > self.window_seconds:
            self.history.popleft()
        span = t - self.history[0][0]
        active = [s for _, s in self.history if s['external_gpu_active_pids']]
        fraction = len(active) / len(self.history)
        averages = {}
        for name in ['sm', 'mem']:
            valid = [s for _, s in self.history if s[f'own_{name}_sample_valid']]
            averages[name] = sum(s[f'own_{name}_pct'] for s in valid) / len(valid) if valid else None
        gpu_avg = sum(s['gpu_util_pct'] for _,s in self.history)/len(self.history)
        mem_avg = sum(s['memory_util_pct'] for _,s in self.history)/len(self.history)
        snapshot['window'] = dict(span_seconds=span,samples=len(self.history),
            gpu_util_mean=gpu_avg,memory_util_mean=mem_avg,
            own_sm_mean=averages['sm'],own_mem_mean=averages['mem'],external_active_fraction=fraction)
        snapshot['guard_decision'] = 'watching'
        if len(self.history) < self.minimum_samples or span < self.minimum_span or fraction < .5:
            return None, None
        for name, utilization in [('sm',gpu_avg),('mem',mem_avg)]:
            valid_count = sum(s[f'own_{name}_sample_valid'] for _,s in self.history)
            if valid_count < self.minimum_samples or valid_count/len(self.history) < .75:
                continue
            if utilization >= 90 and averages[name] >= 60:
                return 'slowdown_risk', f'Sustained {span:.1f}s shared saturation with own {name} mean>=60%; external slowdown is a risk proxy, not measured'
        return None, None
