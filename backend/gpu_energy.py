"""Whole-device accounting around one measured workload, including startup when applicable."""

import statistics
import threading
import time

from . import gpu_monitor


def _peak(values):
    return max((v for v in values if v is not None), default=None)


class Measurement:
    def __init__(self, uuids):
        self.uuids = uuids
        self.frames = []
        self.stop = threading.Event()

    def _read(self):
        rows = {s["uuid"]: s for s in gpu_monitor.sample() if s["uuid"] in self.uuids}
        self.frames.append((time.monotonic(), rows))

    def _loop(self):
        while not self.stop.wait(0.2):
            self._read()

    def __enter__(self):
        self._read()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        self._read()

    def summary(self, total_tokens):
        duration = self.frames[-1][0] - self.frames[0][0]
        stats = []
        for uuid in self.uuids:
            rows = [frame.get(uuid, {}) for _, frame in self.frames]
            powers = [r.get("power_w") for r in rows]
            joules = None
            # Integrate the same power samples used for the peak; NVML energy
            # counters can cover a different sensor domain and time window.
            if None not in powers:
                joules = sum((b[0]-a[0]) * (p+q) / 2
                             for a, b, p, q in zip(self.frames, self.frames[1:], powers, powers[1:]))
            util = [r["util_pct"] for r in rows if r.get("util_pct") is not None]
            mem_util = [r["memory_util_pct"] for r in rows if r.get("memory_util_pct") is not None]
            temps = [r["temperature_c"] for r in rows if r.get("temperature_c") is not None]
            clocks = [r["core_mhz"] for r in rows if r.get("core_mhz") is not None]
            limits = [r["power_limit_w"] for r in rows if r.get("power_limit_w") is not None]
            stats.append(dict(
                uuid=uuid,
                peak_mib=_peak(r.get("memory_used_mib") for r in rows),
                avg_power_w=joules/duration if joules and duration else None,
                peak_power_w=_peak(powers),
                power_limit_w=_peak(limits),
                util_pct=statistics.mean(util) if util else None,
                peak_util_pct=_peak(util),
                mem_util_pct=statistics.mean(mem_util) if mem_util else None,
                peak_temp_c=_peak(temps),
                avg_core_mhz=statistics.mean(clocks) if clocks else None,
                throttle_reasons=sorted({s for r in rows for s in r.get("throttle_reasons") or []}),
            ))
        def total(frame, field):
            values = [frame.get(u, {}).get(field) for u in self.uuids]
            return sum(values) if None not in values else None

        avg = (sum(s["avg_power_w"] for s in stats)
               if all(s["avg_power_w"] is not None for s in stats) else None)
        return dict(duration_s=duration, per_gpu=stats, avg_power_w=avg,
                    peak_mib=_peak(total(r, "memory_used_mib") for _, r in self.frames),
                    peak_power_w=_peak(total(r, "power_w") for _, r in self.frames),
                    tokens_per_j=total_tokens / (avg * duration) if avg and total_tokens else None)
