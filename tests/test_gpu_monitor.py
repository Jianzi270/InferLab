import ctypes as ct
import json
import subprocess
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from backend import gpu_monitor as gm


class FakeNvml:
    """32-bit indices, pointer-sized handles and 64-bit counters."""

    def nvmlDeviceGetCount_v2(self, count):
        count._obj.value = 3
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, index, ptr):
        ptr._obj.value = 10 + index
        return int(index == 1)  # Device hidden by a permissions boundary.

    def nvmlSystemGetDriverVersion(self, out, size):
        out.value = b"555"
        return 0

    def nvmlDeviceGetUUID(self, device, out, size):
        out.value = f"GPU-{device.value}".encode()
        return 0

    def nvmlDeviceGetName(self, device, out, size):
        out.value = b"test"
        return 0

    def nvmlDeviceGetMemoryInfo_v2(self, device, mem):
        assert mem._obj.version == (2 << 24) | ct.sizeof(gm._MemoryV2)
        mem._obj.total = 24 * 2**30
        mem._obj.used = 6 * 2**30
        mem._obj.free = 17 * 2**30
        return 0

    def nvmlDeviceGetTotalEnergyConsumption(self, device, mj):
        mj._obj.value = 2**40
        return 0

    def nvmlDeviceGetPowerUsage(self, device, mw):
        mw._obj.value = 121250
        return 0

    def nvmlDeviceGetCurrentClocksThrottleReasons(self, device, mask):
        mask._obj.value = 1 if device.value == 10 else 0x44
        return 0


class MonitorTests(unittest.TestCase):
    def test_multigpu_partial_support_and_units(self):
        with patch.object(gm, "_library", return_value=FakeNvml()):
            devices, readings = gm._nvml()
        self.assertEqual([d["index"] for d in devices], [0, 2])
        self.assertEqual([r["uuid"] for r in readings], ["GPU-10", "GPU-12"])
        self.assertEqual(readings[0]["energy_mj"], 2**40)
        self.assertEqual(readings[0]["power_w"], 121.25)
        self.assertEqual(readings[0]["memory_used_mib"], 6144)
        self.assertEqual(readings[0]["memory_free_mib"], 17408)
        self.assertIsNone(readings[0]["util_pct"])
        self.assertFalse(readings[0]["throttled"])
        self.assertTrue(readings[1]["throttled"])
        self.assertEqual(readings[1]["throttle_reasons"], ["功耗限制", "硬件温度限制"])

    def test_fallback_absent_fields_and_bad_rows(self):
        line = ('0, GPU-A, "NVIDIA, GPU", 00000000:01:00.0, 581, 6144, 3121, 2876, 0, [N/A], NaN, '
                '[N/A], 49, 405, 405, 2100, 7001, 2, 4, 8, 16')
        with patch.object(subprocess, "check_output", side_effect=[
            subprocess.CalledProcessError(1, "smi"), "invalid\n" + line
        ]):
            (info,), (sample,) = gm._smi()
        self.assertEqual(info["name"], "NVIDIA, GPU")
        self.assertEqual(sample["util_pct"], 0)
        self.assertIsNone(sample["power_w"])
        self.assertIsNone(sample["memory_util_pct"])
        self.assertIsNone(sample["throttled"])
        json.dumps([info, sample], allow_nan=False)

    def test_concurrent_cache_and_missing_driver(self):
        with patch.object(gm, "_expiry", 0), patch.object(gm, "_snapshot", ([], [], None)), \
                patch.object(gm.time, "monotonic", return_value=100) as clock, \
                patch.object(gm, "_nvml", side_effect=OSError) as nvml, \
                patch.object(gm, "_smi", side_effect=[FileNotFoundError, ([{}], [{"uuid": "GPU-0"}])]):
            with ThreadPoolExecutor(4) as pool:
                self.assertEqual(list(pool.map(lambda _: gm.sample(), range(8))), [[]] * 8)
            self.assertTrue(gm.error())
            self.assertEqual(nvml.call_count, 1)
            clock.return_value = 110
            gm.sample()[0]["uuid"] = "changed"
            self.assertEqual(gm.sample()[0]["uuid"], "GPU-0")
            self.assertIsNone(gm.error())
