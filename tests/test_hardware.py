import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from statistics import median
from unittest.mock import patch

from backend import hardware as hw


class HardwareTests(unittest.TestCase):
    def test_dedicated_memory_only_and_software_adapters_excluded(self):
        desc = hw._AdapterDesc(description="Integrated Graphics", shared_system=8 * 2**30)
        self.assertIsNone(hw._adapter_info(desc)["vram_bytes"])
        desc.dedicated_video = 128 * 2**20
        self.assertEqual(hw._adapter_info(desc)["vram_bytes"], 128 * 2**20)
        desc.flags = 2
        self.assertIsNone(hw._adapter_info(desc))

    def test_driver_capacity_preserves_other_adapters(self):
        adapters = [
            {"name": "Integrated", "vram_bytes": None, "source": "DXGI"},
            {"name": "NVIDIA GPU", "vram_bytes": 5996 * 2**20, "source": "DXGI"},
        ]
        with patch.object(hw, "_dxgi", return_value=adapters), patch.object(
            subprocess, "check_output", return_value="NVIDIA GPU, 6144\n"
        ):
            gpus = hw._gpus()
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0]["name"], "Integrated")
        self.assertEqual(gpus[1]["vram_bytes"], 6 * 2**30)
        self.assertEqual(gpus[1]["source"], "nvidia-smi")

    def test_no_dxgi_with_unknown_and_large_vram(self):
        with patch.object(hw, "_dxgi", side_effect=OSError), patch.object(
            subprocess, "check_output", return_value="GPU 0, [N/A]\nGPU 1, 16384\n"
        ):
            self.assertEqual([g["vram_bytes"] for g in hw._gpus()], [None, 16 * 2**30])

    def test_environment_still_works_without_graphics_tools(self):
        with patch.object(hw, "environment", return_value={"cpu": "CPU"}), \
             patch.object(hw, "_dxgi", return_value=[]), \
             patch.object(hw, "_nvidia", side_effect=subprocess.TimeoutExpired("nvidia-smi", 3)), \
             patch.object(hw, "_lspci", return_value=[]):
            actual = hw.snapshot()
        self.assertEqual(actual["cpu"], "CPU")
        self.assertEqual(actual["gpus"], [])
        self.assertIn("machine", actual)

    def test_two_dimms_on_one_bus_do_not_double_its_bandwidth(self):
        modules = [
            {"speed_mts": 3200, "data_width_bits": 64, "locator": slot}
            for slot in ("Controller0-ChannelA-DIMM0", "Controller0-ChannelA-DIMM1")
        ]
        spec = hw.summarize_memory_spec(modules)
        self.assertEqual(spec["channels"], 1)
        self.assertEqual(spec["theoretical_bandwidth_gbs"], 25.6)
        self.assertTrue(spec["channels_estimated"])
        modules[1]["locator"] = "Controller1-ChannelA-DIMM0"
        self.assertEqual(hw.summarize_memory_spec(modules)["channels"], 2)

    def test_narrow_subchannels_and_incomplete_inventory(self):
        module = {"speed_mts": 6400, "data_width_bits": 32, "type": "LPDDR5"}
        spec = hw.summarize_memory_spec([module] * 4)
        self.assertEqual(spec["theoretical_bandwidth_gbs"], 102.4)
        self.assertIn("4 B × 4", spec["formula"])
        for field in ("speed_mts", "data_width_bits"):
            for bad in (None, 0, 65535):
                self.assertIsNone(hw.summarize_memory_spec([module, module | {field: bad}]))

    @unittest.skipUnless(os.environ.get("INFERLAB_TEST_NATIVE") and shutil.which("g++"),
                         "Set INFERLAB_TEST_NATIVE=1 to compile and run the optional probe")
    def test_native_probe_quick(self):
        src = Path(__file__).resolve().parents[1] / "core" / "inferlab_probe.cpp"
        with tempfile.TemporaryDirectory() as folder:
            exe = str(Path(folder) / "probe.exe")
            subprocess.run(["g++", "-O3", "-fopenmp", "-std=c++17", str(src), "-o", exe],
                           check=True, timeout=60)
            env = dict(os.environ, OMP_THREAD_LIMIT="1")
            for threads in ("2", "0", "1,x", "1,"):
                proc = subprocess.run([exe, "--compute", "--threads", threads], env=env,
                                      capture_output=True, timeout=5)
                self.assertNotEqual(proc.returncode, 0)
            result = json.loads(subprocess.check_output(
                [exe, "--all", "--size-mb", "64", "--iters", "3", "--cache-iters", "2",
                 "--threads", "1"], timeout=90,
            ))
        flags = result["simd"]["flags"]
        if flags["AVX2"]:
            self.assertTrue(flags["AVX"])
        for point in result["cache_sweep"]:
            self.assertGreater(point["read_bw_gbs"], 0)
            self.assertGreater(point["latency_ns"], 0)
        self.assertEqual(len(result["cache_sweep"]), 21)
        bw, = result["bandwidth"]["sweep"]
        for op in ("read", "copy", "triad"):
            samples = bw[f"{op}_samples_gbs"]
            self.assertEqual(len(samples), 3)
            self.assertEqual(median(samples), bw[f"{op}_gbs"])
        compute, = result["compute"]["sweep"]
        self.assertEqual(compute["gflops"], median(compute["samples_gflops"]))
