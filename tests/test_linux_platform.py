"""Linux platform inventory tests, run on any host through mocks.

Covers the Linux branches added to hardware/runtime/capabilities: /proc/cpuinfo
parsing, dmidecode DIMM parsing, lspci GPU fallback, and platform-specific
gpu_hint wording. No real dmidecode/lspci/nvidia-smi binary is required.
"""

import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import mock_open, patch

from backend import capabilities, hardware, runtime

CPUINFO_X86 = """\
processor\t: 0
vendor_id\t: GenuineIntel
cpu family\t: 6
model\t\t: 143
model name\t: Intel(R) Xeon(R) Gold 6430 CPU @ 2.10GHz
stepping\t: 8

processor\t: 1
vendor_id\t: GenuineIntel
cpu family\t: 6
model\t\t: 143
model name\t: Intel(R) Xeon(R) Gold 6430 CPU @ 2.10GHz
stepping\t: 8
"""

CPUINFO_ARM_BOARD = """\
processor\t: 0
model name\t: ARMv7 Processor rev 3 (v7l)
BogoMIPS\t: 108.00
Hardware\t: BCM2711
Model\t\t: Raspberry Pi 4 Model B Rev 1.4
"""

CPUINFO_ARM_HARDWARE = """\
processor\t: 0
BogoMIPS\t: 50.00
Hardware\t: Ampere Altra
"""

DMI_MEMORY_OUTPUT = """\
# dmidecode 3.5
Getting SMBIOS data from sysfs.
SMBIOS 3.2.0 present.

Handle 0x0040, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x003F
\tError Information Handle: Not Provided
\tTotal Width: 72 bits
\tData Width: 64 bits
\tSize: 16 GB
\tForm Factor: DIMM
\tSet: None
\tLocator: DIMM 0
\tBank Locator: P0 CHANNEL A
\tType: DDR5
\tType Detail: Synchronous
\tSpeed: 4800 MT/s
\tManufacturer: Samsung
\tSerial Number: 12345678
\tPart Number: M321R2GA3BB6-CQK
\tConfigured Memory Speed: 4800 MT/s

Handle 0x0041, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x003F
\tTotal Width: Unknown
\tData Width: Unknown
\tSize: No Module Installed
\tLocator: DIMM 1
\tBank Locator: P0 CHANNEL B
\tType: Unknown
\tSpeed: Unknown
\tManufacturer: Not Specified
\tConfigured Memory Speed: Unknown

Handle 0x0042, DMI type 17, 92 bytes
Memory Device
\tArray Handle: 0x003F
\tTotal Width: 72 bits
\tData Width: 64 bits
\tSize: 32768 MB
\tLocator: DIMM 2
\tBank Locator: P0 CHANNEL B
\tType: DDR5
\tSpeed: 4800 MT/s
\tManufacturer: SK Hynix
\tConfigured Memory Speed: 4400 MT/s
"""

DMI_MEMORY_UNKNOWN_OUTPUT = """\
Handle 0x0050, DMI type 17, 92 bytes
Memory Device
\tData Width: 72 bits
\tSize: 8 GB
\tLocator: DIMM 3
\tType: Other
\tSpeed: Unknown
\tConfigured Memory Speed: Unknown

Handle 0x0051, DMI type 17, 92 bytes
Memory Device
\tSize: 0 MB
\tData Width: 64 bits
\tLocator: DIMM 4
\tType: DDR4
\tSpeed: 3200 MT/s
"""

LSPCI_OUTPUT = """\
00:00.0 Host bridge: Intel Corporation Device 9a14 (rev 01)
00:02.0 VGA compatible controller: Intel Corporation UHD Graphics (rev 02)
01:00.0 3D controller: NVIDIA Corporation GA100 [A100 PCIe 80GB] (rev a1)
02:00.0 Display controller: Advanced Micro Devices, Inc. [AMD/ATI] Navi 21 [Radeon RX 6800] (rev c3)
00:1f.3 Audio device: Intel Corporation Device 43c8 (rev 01)
"""

LSPCI_GPUS = [
    {"name": "Intel Corporation UHD Graphics", "vram_bytes": None, "source": "lspci"},
    {"name": "NVIDIA Corporation GA100 [A100 PCIe 80GB]", "vram_bytes": None, "source": "lspci"},
    {"name": "Advanced Micro Devices, Inc. [AMD/ATI] Navi 21 [Radeon RX 6800]",
     "vram_bytes": None, "source": "lspci"},
]


class PlatformDetectionTests(unittest.TestCase):
    def test_is_windows_helper_requires_both_platform_signals(self):
        cases = (
            ("nt", "Windows", True),
            ("posix", "Linux", False),
            ("nt", "Linux", False),
            ("posix", "Windows", False),
        )
        for module in (runtime, hardware, capabilities):
            for os_name, system, expected in cases:
                with self.subTest(module=module.__name__, os_name=os_name, system=system):
                    with patch.object(module.os, "name", os_name), \
                         patch.object(module.platform, "system", return_value=system):
                        self.assertEqual(module._is_windows(), expected)


class RuntimeCpuNameTests(unittest.TestCase):
    def test_parse_cpuinfo_x86_ignores_numeric_model_id(self):
        self.assertEqual(runtime._parse_cpuinfo(CPUINFO_X86),
                         "Intel(R) Xeon(R) Gold 6430 CPU @ 2.10GHz")

    def test_parse_cpuinfo_arm_prefers_board_model_then_hardware(self):
        self.assertEqual(runtime._parse_cpuinfo(CPUINFO_ARM_BOARD),
                         "Raspberry Pi 4 Model B Rev 1.4")
        self.assertEqual(runtime._parse_cpuinfo(CPUINFO_ARM_HARDWARE), "Ampere Altra")
        self.assertEqual(runtime._parse_cpuinfo("processor : 0\nModel : Custom Board\n"),
                         "Custom Board")

    def test_parse_cpuinfo_strips_whitespace_and_returns_none_when_missing(self):
        self.assertEqual(runtime._parse_cpuinfo("model name\t:   AMD EPYC 9654  \n"),
                         "AMD EPYC 9654")
        self.assertIsNone(runtime._parse_cpuinfo(""))
        self.assertIsNone(runtime._parse_cpuinfo("processor : 0\nBogoMIPS : 50.00\n"))

    def test_linux_cpu_name_reads_cpuinfo_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cpuinfo"
            path.write_text(CPUINFO_X86, encoding="utf-8")
            self.assertEqual(runtime._linux_cpu_name(str(path)),
                             "Intel(R) Xeon(R) Gold 6430 CPU @ 2.10GHz")
            self.assertIsNone(runtime._linux_cpu_name(str(Path(folder) / "missing")))

    def test_cpu_name_linux_reads_proc_cpuinfo(self):
        with patch.object(runtime.platform, "system", return_value="Linux"), \
             patch("builtins.open", mock_open(read_data=CPUINFO_X86)) as opened:
            self.assertEqual(runtime.cpu_name(), "Intel(R) Xeon(R) Gold 6430 CPU @ 2.10GHz")
        opened.assert_called_once_with("/proc/cpuinfo", encoding="utf-8", errors="replace")

    def test_cpu_name_linux_falls_back_to_platform_processor(self):
        with patch.object(runtime.platform, "system", return_value="Linux"), \
             patch.object(runtime.platform, "processor", return_value="x86_64"):
            with patch("builtins.open", side_effect=OSError("no /proc/cpuinfo")):
                self.assertEqual(runtime.cpu_name(), "x86_64")
            with patch("builtins.open", mock_open(read_data="")):
                self.assertEqual(runtime.cpu_name(), "x86_64")
            with patch("builtins.open", mock_open(read_data="processor : 0\n")), \
                 patch.object(runtime.platform, "processor", return_value=""):
                self.assertIsNone(runtime.cpu_name())

    def _winreg_module(self, value=("  AMD Ryzen 9 7950X  ", 1), error=None):
        module = types.ModuleType("winreg")
        module.HKEY_LOCAL_MACHINE = object()

        class _Key:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def open_key(hive, path):
            if error:
                raise error
            return _Key()

        module.OpenKey = open_key
        module.QueryValueEx = lambda key, name: value
        return module

    def test_cpu_name_windows_registry_path_unchanged(self):
        with patch.object(runtime, "_is_windows", return_value=True), \
             patch.dict(sys.modules, {"winreg": self._winreg_module()}), \
             patch.object(runtime.platform, "processor", return_value="fallback"):
            self.assertEqual(runtime.cpu_name(), "AMD Ryzen 9 7950X")

        broken = self._winreg_module(error=OSError("denied"))
        with patch.object(runtime, "_is_windows", return_value=True), \
             patch.dict(sys.modules, {"winreg": broken}), \
             patch.object(runtime.platform, "processor", return_value="fallback"):
            self.assertEqual(runtime.cpu_name(), "fallback")


class HardwareMemoryTests(unittest.TestCase):
    def test_parse_dmidecode_memory_skips_empty_slots_and_reads_fields(self):
        modules = hardware._parse_dmidecode_memory(DMI_MEMORY_OUTPUT)
        self.assertEqual(modules, [
            {"manufacturer": "Samsung", "capacity_bytes": 16 * 2**30, "speed_mts": 4800,
             "type": "DDR5", "data_width_bits": 64, "locator": "DIMM 0"},
            {"manufacturer": "SK Hynix", "capacity_bytes": 32 * 2**30, "speed_mts": 4400,
             "type": "DDR5", "data_width_bits": 64, "locator": "DIMM 2"},
        ])
        spec = hardware.summarize_memory_spec(modules)
        self.assertEqual(spec["dimm_count"], 2)
        self.assertEqual(spec["channels"], 2)
        self.assertEqual(spec["theoretical_bandwidth_gbs"], 70.4)

    def test_parse_dmidecode_keeps_module_with_unknown_attributes(self):
        modules = hardware._parse_dmidecode_memory(DMI_MEMORY_UNKNOWN_OUTPUT)
        self.assertEqual(modules, [{
            "manufacturer": None,
            "capacity_bytes": 8 * 2**30,
            "speed_mts": None,
            "type": None,
            "data_width_bits": None,
            "locator": "DIMM 3",
        }])
        self.assertIsNone(hardware.summarize_memory_spec(modules))

    def test_parse_memory_field_variants(self):
        self.assertEqual(hardware._memory_capacity_bytes("16 GB"), 16 * 2**30)
        self.assertEqual(hardware._memory_capacity_bytes("16384 MB"), 16 * 2**30)
        self.assertEqual(hardware._memory_capacity_bytes("1 TB"), 2**40)
        for value in ("No Module Installed", "0 MB", "Unknown", ""):
            self.assertIsNone(hardware._memory_capacity_bytes(value))
        self.assertEqual(hardware._memory_speed_mts("4800 MT/s"), 4800)
        self.assertEqual(hardware._memory_speed_mts("3200 MHz"), 3200)
        for value in ("Unknown", "0 MT/s", "70000 MT/s", ""):
            self.assertIsNone(hardware._memory_speed_mts(value))
        self.assertEqual(hardware._memory_data_width_bits("64 bits"), 64)
        self.assertEqual(hardware._memory_data_width_bits("32 bit"), 32)
        for value in ("72 bits", "Unknown", ""):
            self.assertIsNone(hardware._memory_data_width_bits(value))
        for value, expected in (("DDR4", "DDR4"), ("DDR5", "DDR5"), ("LPDDR5", "LPDDR5"),
                                ("DDR4 SDRAM", "DDR4"), ("Unknown", None), ("Other", None)):
            self.assertEqual(hardware._memory_type_name(value), expected)

    def test_memory_modules_linux_uses_dmidecode(self):
        with patch.object(hardware.platform, "system", return_value="Linux"), \
             patch.object(hardware.subprocess, "check_output",
                          return_value=DMI_MEMORY_OUTPUT) as run:
            modules = hardware._memory_modules()
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0], ["dmidecode", "-t", "memory"])
        self.assertEqual(modules, hardware._parse_dmidecode_memory(DMI_MEMORY_OUTPUT))

    def test_memory_modules_linux_degrades_silently(self):
        failures = (
            FileNotFoundError("dmidecode"),
            PermissionError("no root"),
            subprocess.CalledProcessError(1, ["dmidecode"], stderr=b"Permission denied"),
            subprocess.TimeoutExpired(["dmidecode"], 5),
        )
        with patch.object(hardware.platform, "system", return_value="Linux"):
            for failure in failures:
                with self.subTest(failure=type(failure).__name__):
                    with patch.object(hardware.subprocess, "check_output", side_effect=failure):
                        self.assertEqual(hardware._memory_modules(), [])
            malformed = (
                "",
                "garbage\nnot dmidecode output",
                "Memory Device\n\tSize: No Module Installed\n",
            )
            for output in malformed:
                with self.subTest(output=output[:24]):
                    with patch.object(hardware.subprocess, "check_output", return_value=output):
                        self.assertEqual(hardware._memory_modules(), [])

    def test_memory_modules_windows_cim_unchanged(self):
        payload = [{
            "Manufacturer": "Micron",
            "Capacity": 34359738368,
            "Speed": 4800,
            "ConfiguredClockSpeed": 4400,
            "SMBIOSMemoryType": 34,
            "DataWidth": 64,
            "DeviceLocator": "DIMM_A1",
        }]
        with patch.object(hardware, "_is_windows", return_value=True), \
             patch.object(hardware.subprocess, "check_output",
                          return_value=json.dumps(payload)) as run:
            modules = hardware._memory_modules()
        argv = run.call_args.args[0]
        self.assertEqual(argv[:2], ["powershell", "-NoProfile"])
        self.assertIn("Get-CimInstance Win32_PhysicalMemory", argv[-1])
        self.assertEqual(modules, [{
            "manufacturer": "Micron",
            "capacity_bytes": 32 * 2**30,
            "speed_mts": 4400,
            "type": "DDR5",
            "data_width_bits": 64,
            "locator": "DIMM_A1",
        }])


class HardwareGpuTests(unittest.TestCase):
    def test_parse_lspci_gpus(self):
        self.assertEqual(hardware._parse_lspci_gpus(LSPCI_OUTPUT), LSPCI_GPUS)
        self.assertEqual(hardware._parse_lspci_gpus(LSPCI_OUTPUT.encode("utf-8")), LSPCI_GPUS)
        self.assertEqual(
            hardware._parse_lspci_gpus(
                "01:00.0 VGA compatible controller [0300]: NVIDIA Corporation GA106 (rev a1)\n"
            ),
            [{"name": "NVIDIA Corporation GA106", "vram_bytes": None, "source": "lspci"}],
        )
        self.assertEqual(hardware._parse_lspci_gpus(""), [])
        self.assertEqual(
            hardware._parse_lspci_gpus("00:1f.3 Audio device: Intel Corporation Device 43c8\n"),
            [],
        )

    def test_gpus_falls_back_to_lspci_on_linux(self):
        with patch.object(hardware.platform, "system", return_value="Linux"), \
             patch.object(hardware, "_nvidia", side_effect=FileNotFoundError("nvidia-smi")), \
             patch.object(hardware.subprocess, "check_output",
                          return_value=LSPCI_OUTPUT) as run:
            gpus = hardware._gpus()
        self.assertEqual(gpus, LSPCI_GPUS)
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0], ["lspci"])

    def test_gpus_lspci_missing_or_failing_returns_empty(self):
        with patch.object(hardware.platform, "system", return_value="Linux"), \
             patch.object(hardware, "_nvidia", side_effect=FileNotFoundError("nvidia-smi")):
            for failure in (
                FileNotFoundError("lspci"),
                subprocess.CalledProcessError(1, ["lspci"]),
                subprocess.TimeoutExpired(["lspci"], 3),
            ):
                with self.subTest(failure=type(failure).__name__):
                    with patch.object(hardware.subprocess, "check_output", side_effect=failure):
                        self.assertEqual(hardware._gpus(), [])
            with patch.object(hardware.subprocess, "check_output",
                              return_value="no display controllers here\n"):
                self.assertEqual(hardware._gpus(), [])

    def test_gpus_prefers_nvidia_smi_over_lspci(self):
        driver = [{"name": "NVIDIA A100-SXM4-80GB", "vram_bytes": 80 * 2**30,
                   "source": "nvidia-smi"}]
        with patch.object(hardware.platform, "system", return_value="Linux"), \
             patch.object(hardware, "_nvidia", return_value=driver), \
             patch.object(hardware.subprocess, "check_output") as run:
            self.assertEqual(hardware._gpus(), driver)
        run.assert_not_called()

    def test_gpus_keeps_dxgi_adapters_without_lspci(self):
        adapters = [{"name": "AMD Radeon Pro W6800", "vram_bytes": 32 * 2**30, "source": "DXGI"}]
        with patch.object(hardware, "_is_windows", return_value=True), \
             patch.object(hardware, "_dxgi", return_value=adapters), \
             patch.object(hardware, "_nvidia") as nvidia, \
             patch.object(hardware.subprocess, "check_output") as run:
            self.assertEqual(hardware._gpus(), adapters)
        nvidia.assert_not_called()
        run.assert_not_called()

    def test_lspci_is_skipped_on_windows(self):
        with patch.object(hardware, "_is_windows", return_value=True), \
             patch.object(hardware.subprocess, "check_output") as run:
            self.assertEqual(hardware._lspci(), [])
        run.assert_not_called()

    def test_snapshot_linux_includes_memory_spec_and_lspci_gpus(self):
        def fake_output(argv, **kwargs):
            if argv[0] == "dmidecode":
                return DMI_MEMORY_OUTPUT
            if argv[0] == "lspci":
                return LSPCI_OUTPUT
            self.fail(f"unexpected subprocess call: {argv}")

        with patch.object(hardware, "environment", return_value={"cpu": "Mock Xeon"}), \
             patch.object(hardware.platform, "system", return_value="Linux"), \
             patch.object(hardware, "_nvidia", side_effect=FileNotFoundError("nvidia-smi")), \
             patch.object(hardware, "_probe_static_info", return_value={}), \
             patch.object(hardware.subprocess, "check_output", side_effect=fake_output):
            snapshot = hardware.snapshot()
        self.assertEqual(snapshot["cpu"], "Mock Xeon")
        self.assertEqual(snapshot["gpus"], LSPCI_GPUS)
        self.assertEqual(snapshot["memory_spec"]["theoretical_bandwidth_gbs"], 70.4)
        self.assertIn("machine", snapshot)


class CapabilitiesGpuHintTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.bench = self.root / "llama-bench"
        self.bench.touch()

    def _inspect_cpu_only(self, gpus):
        help_out = "usage: -m -ngl -t -p -n -b -ub -ctk -ctv -fa -dev -r -o json --no-warmup"
        with patch.object(capabilities, "_run_quick", side_effect=[
            (0, "Available devices:\n  (none)\n",
             "load_backend: loaded CPU backend from /opt/llama.cpp/ggml-cpu.so\n"),
            (0, help_out, ""),
        ]):
            return capabilities.inspect_bench_capabilities(self.bench, self.root, gpus=gpus)

    def test_linux_gpu_hint_uses_linux_package_wording(self):
        with patch.object(capabilities.platform, "system", return_value="Linux"):
            cap = self._inspect_cpu_only([{"name": "NVIDIA RTX 3060", "vram_bytes": 6 * 2**30}])
        hint = cap["gpu_hint"]
        self.assertFalse(cap["gpu_offload_supported"])
        self.assertIn("RTX 3060", hint)
        self.assertIn("6.0 GiB", hint)
        self.assertIn("Linux CUDA 或 Vulkan 发布包", hint)
        self.assertIn("llama-bench", hint)
        self.assertIn("INFERLAB_BENCH", hint)
        self.assertNotIn("Windows", hint)
        self.assertNotIn(".exe", hint)

    def test_windows_gpu_hint_text_unchanged(self):
        expected = (
            "检测到独立显卡 NVIDIA RTX 3060（6.0 GiB 显存），当前 llama-bench 为 CPU 版。"
            "如需测试 GPU 卸载（-ngl），将 llama.cpp 的 Windows CUDA 或 Vulkan 发布包解压到 .tools/ "
            "并通过 INFERLAB_BENCH 指向对应 llama-bench.exe 后重启即可自动解锁。"
        )
        with patch.object(capabilities, "_is_windows", return_value=True):
            cap = self._inspect_cpu_only([{"name": "NVIDIA RTX 3060", "vram_bytes": 6 * 2**30}])
        self.assertEqual(cap["gpu_hint"], expected)


if __name__ == "__main__":
    unittest.main()
