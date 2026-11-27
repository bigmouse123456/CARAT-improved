"""Additional conservative headroom and pause policy for this PR1 run."""


class StabilityControl:
    def __init__(self):
        self.paused = False
        self.healthy_since = None

    def observe(self, snapshot, own_rss_mib, timestamp):
        if snapshot['host_available_mib'] < 65536:
            return 'stop', 'Host available memory below64GiB reserve'
        if snapshot['gpu_free_mib'] < 6144:
            return 'stop', 'GPU free memory below6GiB reserve'
        if own_rss_mib > 12288:
            return 'stop', 'Own resident memory exceeds12GiB bound'
        pressure = snapshot['memory_pressure_full_avg10']
        if pressure >= 10:
            return 'stop', 'Host memory PSI full avg10 reaches10%'
        if not self.paused and pressure >= 2:
            self.paused = True
            self.healthy_since = None
            return 'pause', 'Pause own process while host memory PSI full avg10>=2%'
        if self.paused:
            if pressure >= .5:
                self.healthy_since = None
            elif self.healthy_since is None:
                self.healthy_since = timestamp
            elif timestamp - self.healthy_since >= 10:
                self.paused = False
                self.healthy_since = None
                return 'resume', 'Host pressure below0.5% for10s; continue same process'
        return None, None
