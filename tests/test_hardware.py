import subprocess
import unittest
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
        with patch.object(hw, "environment", return_value={"cpu": "CPU"}), patch.object(
            hw, "_dxgi", return_value=[]
        ), patch.object(hw, "_nvidia", side_effect=subprocess.TimeoutExpired("nvidia-smi", 3)):
            actual = hw.snapshot()
        self.assertEqual(actual["cpu"], "CPU")
        self.assertEqual(actual["gpus"], [])
        self.assertIn("machine", actual)
