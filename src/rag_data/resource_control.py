"""Outcome-blind resource admission control. No access to answers or experiment scores."""
import json
import os
from pathlib import Path
import threading
import time

import psutil


class ResourceMonitor:
    def __init__(self, config, path, measure=None, clock=time.monotonic):
        self.config,self.path,self.measure,self.clock=config,Path(path),measure or self.resources,clock
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.stop=threading.Event()
        self.lock=threading.Lock()
        self.warning_since=self.critical_since=self.safe_since=self.last=None
        self.latched=False
        self.latest={}

    @staticmethod
    def resources():
        import shutil
        r=psutil.virtual_memory()
        process=psutil.Process()
        return dict(ram_available_bytes=r.available,ram_total_bytes=r.total,
            disk_free_bytes=shutil.disk_usage('.').free,runner_rss_bytes=process.memory_info().rss,
            cpu_percent=psutil.cpu_percent())

    def update(self, reading, now=None):
        now=self.clock() if now is None else now
        c=self.config
        with self.lock:
            gap=self.last is not None and now-self.last>c['telemetry_gap_seconds']
            if gap:
                self.safe_since=self.warning_since=self.critical_since=None
                self.latched=True
            self.last=now
            def since(old,condition):
                return (now if old is None else old) if condition else None
            self.warning_since=since(self.warning_since,reading['ram_available_bytes']<c['warning_ram_bytes'])
            self.critical_since=since(self.critical_since,reading['ram_available_bytes']<c['critical_ram_bytes'])
            safe=reading['ram_available_bytes']>=c['resume_ram_bytes'] and reading['disk_free_bytes']>=c['disk_floor_bytes']
            self.safe_since=since(self.safe_since,safe)
            warning=self.warning_since is not None and now-self.warning_since>=c['warning_duration_seconds']
            critical=self.critical_since is not None and now-self.critical_since>=c['critical_duration_seconds']
            low_disk=reading['disk_free_bytes']<c['disk_floor_bytes']
            if warning or critical or low_disk:
                self.latched=True
            self.latest=dict(**reading,utc=time.time(),monotonic=now,telemetry_gap=gap,
                warning_sustained=warning,critical_sustained=critical,low_disk=low_disk,
                must_pause=self.latched,safe_seconds=now-self.safe_since if self.safe_since is not None else 0)
            return dict(self.latest)

    def snapshot(self):
        with self.lock:
            return dict(self.latest)

    def acknowledge_resume(self):
        with self.lock:
            if self.latest.get('safe_seconds',0)<self.config['resume_stable_seconds']:
                raise RuntimeError('Resource recovery is not stable')
            self.latched=False
            self.latest['must_pause']=False

    def start(self):
        def sample():
            while not self.stop.is_set():
                try:
                    value=self.update(self.measure())
                    with self.path.open('a',encoding='utf-8')as log:
                        log.write(json.dumps(value)+'\n')
                        log.flush()
                        os.fsync(log.fileno())
                except Exception:
                    with self.lock:
                        self.latched=True
                        self.latest={**self.latest,'must_pause':True,'monitor_error':True,'safe_seconds':0}
                    self.stop.set()
                    return
                self.stop.wait(self.config['sample_seconds'])
        self.thread=threading.Thread(target=sample,daemon=True)
        self.thread.start()
        return self

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)
