import json
import os
import subprocess
import unittest
from concurrent.futures import CancelledError
from threading import Event
from unittest.mock import Mock, patch

from backend import gpu_probe as gp


UUID = "GPU-12345678-abcd-4321-a001-123456789abc"


def sample():
    return {
        "mode": "quick",
        "device": {"index": 1, "uuid": UUID.upper()},
        "bandwidth": [{"read_gbs": 100.0}, {"read_gbs": 102.0}],
        "summary": {"measured_read_gbs": 102.0},
    }


class ProbeTests(unittest.TestCase):
    def setUp(self):
        launcher = patch.object(gp.subprocess, "Popen")
        self.launch = launcher.start()
        self.addCleanup(launcher.stop)
        self.proc = self.launch.return_value.__enter__.return_value
        self.proc.returncode = self.proc.poll.return_value = 0
        self.proc.communicate.return_value = (json.dumps(sample()).encode(), b"")

    def test_modes_and_device_ids_checked_before_launch(self):
        for device, mode in ((0, "run"), (-1, "quick"), (True, "full"), ("GPU-a", "quick")):
            with self.subTest(device=device, mode=mode), self.assertRaises(RuntimeError):
                gp.run_probe(device, mode)
        stop = Event()
        stop.set()
        with self.assertRaises(CancelledError):
            gp.run_probe(0, "quick", cancel=stop)
        self.launch.assert_not_called()

    def test_ordinal_and_uuid(self):
        for selector in (UUID, UUID.upper(), 1):
            data = gp.run_probe(selector, "quick")
            self.assertEqual(data["device"]["uuid"], UUID)
            self.assertEqual(self.launch.call_args.args[0][-2:], [str(selector), "quick"])
        for mismatch in (0, UUID[:-1] + "f"):
            with self.assertRaisesRegex(RuntimeError, "设备与选择"):
                gp.run_probe(mismatch, "quick")

    def test_invalid_or_inconsistent_measurements_are_rejected(self):
        for value in (-1, 99, None, float("inf"), float("nan")):
            result = sample()
            result["summary"]["measured_read_gbs"] = value
            self.proc.communicate.return_value = json.dumps(result).encode(), b""
            with self.assertRaisesRegex(RuntimeError, "无效数据"):
                gp.run_probe(UUID, "quick")
        self.proc.communicate.return_value = b"invalid", b""
        with self.assertRaisesRegex(RuntimeError, "无效数据"):
            gp.run_probe(UUID, "quick")

    def test_child_errors_reach_the_caller(self):
        self.proc.returncode = 1
        self.proc.communicate.return_value = b"", "未找到 NVIDIA CUDA 驱动".encode()
        with self.assertRaisesRegex(RuntimeError, "未找到 NVIDIA CUDA 驱动"):
            gp.run_probe(1, "quick")

    def test_cancellation_kills_live_child_and_drains_pipes(self):
        stop = Event()
        self.proc.poll.return_value = None

        def communicate(timeout=None):
            if timeout:
                stop.set()
                raise subprocess.TimeoutExpired("child", timeout)
            return b"", b""

        self.proc.communicate.side_effect = communicate
        with self.assertRaises(CancelledError):
            gp.run_probe(1, "full", cancel=stop)
        self.proc.kill.assert_called_once()
        self.assertEqual(self.proc.communicate.call_count, 2)

    def test_timeout_kills_live_child(self):
        self.proc.poll.return_value = None
        with patch.object(gp.time, "monotonic", side_effect=[0, 300]):
            with self.assertRaisesRegex(RuntimeError, "超时"):
                gp.run_probe(1, "full")
        self.proc.kill.assert_called_once()
        self.proc.communicate.assert_called_once()

    def test_bounded_bandwidth_sizes(self):
        probe = gp._Probe.__new__(gp._Probe)
        probe.device = {"l2_bytes": 72 * gp.MIB}
        probe.free = 1024 * gp.MIB
        with self.assertRaisesRegex(RuntimeError, "显存不足"):
            probe.bandwidth()

    def test_optional_missing_components_yield_warnings_not_fake_peaks(self):
        probe = gp._Probe.__new__(gp._Probe)
        probe.device = {"memory_bus_bits": 128, "memory_clock_mhz": 5000}
        probe.count = 0
        probe.warnings = []
        probe.bandwidth = lambda: [{"read_gbs": 102}, {"read_gbs": 101}]

        def missing(*_args):
            raise RuntimeError("not supported")

        probe.gemms = probe.transfers = probe.cache = missing
        data = probe.run("quick")
        self.assertEqual(len(data["warnings"]), 3)
        self.assertEqual(data["summary"]["theoretical_bw_gbs"], 160.0)
        self.assertEqual(data["summary"]["measured_read_gbs"], 102)
        self.assertIsNone(data["summary"]["peak_fp32_tflops"])
        self.assertIsNone(data["summary"]["peak_fp16_tflops"])
        self.assertIsNone(data["pcie"])

    def test_full_mode_only_reports_supported_peer_links(self):
        probe = gp._Probe.__new__(gp._Probe)
        probe.device = {"index": 1, "memory_bus_bits": 128, "memory_clock_mhz": 5000}
        probe.count, probe.dev, probe.warnings = 3, 1, []
        probe.bandwidth = lambda: [{"read_gbs": 100}]
        probe.gemms = Mock()
        probe.transfers = Mock(return_value=None)
        probe.cache = Mock(return_value=([], None))
        probe.get_int = Mock(side_effect=[0, 0, 2, 1])
        probe.call = Mock()
        probe.peer_copy = Mock(return_value=20.0)
        probe.quick = True
        self.assertEqual(probe.run("quick")["p2p"], [])
        probe.get_int.assert_not_called()
        probe.quick = False
        result = probe.run("full")
        probe.peer_copy.assert_called_once_with(2, 16 * gp.MIB)
        self.assertIn("CUDA:0", result["warnings"][0])
        self.assertEqual(result["p2p"], [{"peer_index": 2, "name": "", "gbs": 20.0}])


@unittest.skipUnless(os.getenv("INFERLAB_TEST_GPU") == "1", "opt-in CUDA hardware test")
class RealCudaTests(unittest.TestCase):
    def test_quick_probe(self):
        data = gp.run_probe(0, "quick")
        self.assertEqual(data["warnings"], [])
        self.assertGreater(data["summary"]["measured_read_gbs"], 0)
        self.assertGreater(data["summary"]["shared_latency_ns"], 0)
        self.assertGreater(data["summary"]["peak_fp32_tflops"], 0)
        self.assertGreater(data["pcie"]["h2d_gbs"], 0)
        self.assertGreater(data["cache"][-1]["latency_ns"], 0)
        for row in data["bandwidth"]:
            self.assertGreater(row["size_mib"] * gp.MIB, data["device"]["l2_bytes"])
            for key in ("read_gbs", "write_gbs", "copy_gbs", "triad_gbs"):
                self.assertGreater(row[key], 0)
