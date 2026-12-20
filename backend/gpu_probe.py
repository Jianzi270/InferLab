"""Isolated NVIDIA microbenchmarks using the CUDA driver, NVRTC and cuBLAS.

Only the subprocess loads native libraries or owns CUDA resources. This keeps
the server usable if the GPU driver fails and frees all contexts on timeout.
"""
from __future__ import annotations

import ctypes as ct
import ctypes.util
from concurrent.futures import CancelledError
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from threading import Event
import time
import uuid

KERNELS = Path(__file__).resolve().parents[1] / "core" / "inferlab_gpu.cu"
MIB = 1 << 20
Ptr = ct.c_void_p
Int = ct.c_int
ref = ct.byref
_UUID = re.compile(r"GPU-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", re.I)


def run_probe(device: int | str, mode: str, *, cancel: Event | None = None) -> dict:
    """Accept a CUDA ordinal or a full GPU UUID, respecting CUDA_VISIBLE_DEVICES."""
    if mode not in ("quick", "full"):
        raise RuntimeError("硬件微基准模式必须为 quick 或 full。")
    ordinal = type(device) is int and 0 <= device < (1 << 31)
    if not ordinal and not (isinstance(device, str) and _UUID.fullmatch(device)):
        raise RuntimeError("需要有效的 CUDA 设备序号或完整 GPU UUID。")
    if cancel is not None and cancel.is_set():
        raise CancelledError()
    deadline = time.monotonic() + (90 if mode == "quick" else 240)
    try:
        with subprocess.Popen(
            [sys.executable, "-I", str(Path(__file__).resolve()), str(device), mode],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as proc:
            try:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise CancelledError()
                    if time.monotonic() >= deadline:
                        raise RuntimeError("GPU 微基准超时，已停止测试。请检查 GPU 负载与驱动。")
                    try:
                        out, err = proc.communicate(timeout=0.2)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()
    except OSError as exc:
        raise RuntimeError(f"无法启动 GPU 微基准进程：{exc}") from exc
    if proc.returncode:
        detail = err.decode("utf-8", "replace").strip()[-1200:]
        raise RuntimeError(detail or f"GPU 微基准异常退出（{proc.returncode}），请检查 NVIDIA 驱动与 CUDA。")
    try:
        data = json.loads(out)
        gpu = data["device"]
        if not _UUID.fullmatch(gpu["uuid"]):
            raise ValueError("CUDA 设备 UUID 无效")
        gpu["uuid"] = "GPU-" + str(uuid.UUID(gpu["uuid"][4:]))
        identity = gpu["index"] if ordinal else gpu["uuid"].lower()
        if identity != (device if ordinal else device.lower()):
            raise RuntimeError("测试设备与选择的 GPU 不一致，已丢弃结果。")
        rate = data["summary"]["measured_read_gbs"]
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
            raise ValueError("无有效的实测读带宽")
        if data["mode"] != mode or rate != max(row["read_gbs"] for row in data["bandwidth"]):
            raise ValueError("带宽测量不完整")
        json.dumps(data, allow_nan=False)
        return data
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise RuntimeError(f"GPU 微基准返回无效数据：{exc}") from exc


def _toolkit_dirs():
    roots = [Path(path) for key in ("CUDA_PATH", "CUDA_HOME") if (path := os.getenv(key))]
    if os.name == "nt":
        installed = Path(os.environ["ProgramFiles"]) / "NVIDIA GPU Computing Toolkit" / "CUDA"
        roots.extend(sorted(installed.glob("v*"), reverse=True))
    else:
        roots.append(Path("/usr/local/cuda"))
    for root in roots:
        for suffix in ("bin/x64", "bin") if os.name == "nt" else ("lib64", "lib/x86_64-linux-gnu"):
            yield root / suffix
    # Optional NVIDIA pip distributions place shared objects under site-packages.
    for base in sys.path:
        nvidia = Path(base) / "nvidia"
        if nvidia.is_dir():
            yield from nvidia.glob("*/bin" if os.name == "nt" else "*/lib")


def _load(name):
    """Resolve toolkit libraries without adding paths to the server process."""
    if name == "cuda":
        candidates = ["nvcuda.dll" if os.name == "nt" else "libcuda.so.1"]
    else:
        pattern = f"{name}64_*.dll" if os.name == "nt" else f"lib{name}.so*"
        candidates = [str(p) for d in _toolkit_dirs() for p in sorted(d.glob(pattern), reverse=True)
                      if ".alt." not in p.name]
        if os.name != "nt":
            candidates.append(ct.util.find_library(name) or f"lib{name}.so")
    for path in dict.fromkeys(candidates):
        try:
            return ct.CDLL(path)
        except OSError:
            continue
    if name == "cuda":
        raise RuntimeError("未找到 NVIDIA CUDA 驱动，请检查显卡和驱动安装。")
    raise RuntimeError(f"未能加载 {name}，请安装 CUDA Toolkit（NVRTC 与 cuBLAS）并检查 CUDA_PATH / CUDA_HOME。")


def _check(fn, *args):
    code = fn(*args)
    if code:
        raise RuntimeError(f"{fn.__name__} 返回错误 {code}")


def _version(v):
    return f"{v // 1000}.{v % 1000 // 10}"


def _arch(major, minor):
    arch = {(7, 5): "Turing", (8, 9): "Ada Lovelace", (8, 0): "Ampere",
            (8, 6): "Ampere", (8, 7): "Ampere", (9, 0): "Hopper"}
    return arch.get((major, minor), {6: "Pascal", 7: "Volta", 10: "Blackwell",
                                    12: "Blackwell"}.get(major, f"SM {major}.{minor}"))


_CORES_PER_SM = {
    (6, 0): 64, (6, 1): 128, (6, 2): 128,
    (7, 0): 64, (7, 2): 64, (7, 5): 64,
    (8, 0): 64, (8, 6): 128, (8, 7): 128, (8, 9): 128,
    (9, 0): 128, (10, 0): 128, (12, 0): 128,
}
_TENSOR_PER_SM = {
    (7, 0): (8, "1st Gen"), (7, 2): (8, "1st Gen"), (7, 5): (8, "2nd Gen"),
    (8, 0): (4, "3rd Gen"), (8, 6): (4, "3rd Gen"), (8, 7): (4, "3rd Gen"),
    (8, 9): (4, "4th Gen"), (9, 0): (4, "4th Gen"),
    (10, 0): (4, "5th Gen"), (12, 0): (4, "5th Gen"),
}


def _sm_specs(major: int, minor: int, sm_count: int) -> dict:
    sm = major * 10 + minor
    per_sm = _CORES_PER_SM.get((major, minor))
    tc_per_sm, tc_gen = _TENSOR_PER_SM.get((major, minor), (None, None))
    return dict(
        cuda_cores=sm_count * per_sm if per_sm and sm_count else None,
        tensor_cores=sm_count * tc_per_sm if tc_per_sm and sm_count else None,
        tensor_core_gen=tc_gen,
        features=dict(
            cuda=True,
            tensor_core=sm >= 70,
            fp16=sm >= 53,
            int8=sm >= 61,
            bf16=sm >= 80,
            tf32=sm >= 80,
            fp8=sm >= 89,
            flash_attn=sm >= 80,
        ),
    )


def _summarize_gpu_cache(cache_rows: list[dict], l2_bytes: int | None, shared_ns: float | None) -> dict:
    if not cache_rows:
        return {"shared_latency_ns": shared_ns} if shared_ns is not None else {}
    l2_kib = (l2_bytes / 1024) if l2_bytes else 2048

    def pick(low: float, high: float) -> dict | None:
        pts = [r for r in cache_rows if low <= (r.get("size_kib") or 0) <= high]
        if not pts:
            return None
        lats = [r["latency_ns"] for r in pts if r.get("latency_ns") is not None]
        bws = [r["read_bw_gbs"] for r in pts if r.get("read_bw_gbs") is not None]
        return dict(
            latency_ns=round(median(lats), 2) if lats else None,
            read_bw_gbs=round(max(bws), 1) if bws else None,
        )

    return dict(
        shared_latency_ns=shared_ns,
        l1=pick(4, 64),
        l2=pick(96, max(128, l2_kib * 0.85)),
        vram=pick(max(l2_kib * 2.0, 4096), math.inf),
    )


def _compile(sm: int):
    """Compile for the selected device. PTX permits newer cards with an older toolkit."""
    rtc = _load("nvrtc")
    program, num = Ptr(), Int()
    _check(rtc.nvrtcGetNumSupportedArchs, ref(num))
    supported = (Int * num.value)()
    _check(rtc.nvrtcGetSupportedArchs, supported)
    supported_sm = [arch for arch in supported if arch <= sm]
    if not supported_sm:
        raise RuntimeError(f"本机 NVRTC 不支持 SM {sm}，请安装适配该显卡的 CUDA Toolkit。")
    target = max(supported_sm)
    _check(rtc.nvrtcCreateProgram, ref(program), KERNELS.read_bytes(), b"inferlab_gpu.cu", 0, None, None)
    try:
        options = (ct.c_char_p * 2)(b"--std=c++17", f"--gpu-architecture=compute_{target}".encode())
        size = ct.c_size_t()
        if rtc.nvrtcCompileProgram(program, len(options), options):
            _check(rtc.nvrtcGetProgramLogSize, program, ref(size))
            log = ct.create_string_buffer(size.value)
            _check(rtc.nvrtcGetProgramLog, program, log)
            raise RuntimeError("CUDA 内核编译失败：" + log.value.decode("utf-8", "replace"))
        _check(rtc.nvrtcGetPTXSize, program, ref(size))
        ptx = ct.create_string_buffer(size.value)
        _check(rtc.nvrtcGetPTX, program, ptx)
        return ptx
    finally:
        rtc.nvrtcDestroyProgram(ref(program))


class _Probe:
    """One device per short-lived process. All pointer arguments are explicitly typed."""
    def __init__(self, selector, mode):
        self.quick = mode == "quick"
        self.warnings = []
        self.cu = _load("cuda")
        self.call("cuInit", 0)
        self.count = self.get_int("cuDeviceGetCount")
        for index in range(self.count):
            dev = self.get_int("cuDeviceGet", index)
            uid = ct.create_string_buffer(16)
            self.call("cuDeviceGetUuid_v2", uid, dev)
            tag = "GPU-" + str(uuid.UUID(bytes=uid.raw))
            if selector.lower() in (str(index), tag.lower()):
                break
        else:
            raise RuntimeError(f"CUDA 无法访问设备 {selector}，请检查 CUDA_VISIBLE_DEVICES 和 GPU UUID。")
        self.dev, self.ctx = dev, Ptr()
        self.call("cuDevicePrimaryCtxRetain", ref(self.ctx), dev)
        self.call("cuCtxSetCurrent", self.ctx)
        name, pci = ct.create_string_buffer(256), ct.create_string_buffer(32)
        self.call("cuDeviceGetName", name, len(name), dev)
        self.call("cuDeviceGetPCIBusId", pci, len(pci), dev)
        free, total = ct.c_size_t(), ct.c_size_t()
        self.call("cuMemGetInfo_v2", ref(free), ref(total))
        self.free = free.value
        attr = lambda key: self.get_int("cuDeviceGetAttribute", key, dev)
        major, minor = attr(75), attr(76)
        self.sm = major * 10 + minor
        sm_count = attr(16)
        self.device = dict(
            index=index, name=name.value.decode("utf-8", "replace"), uuid=tag,
            pci_bus_id=pci.value.decode(), architecture=_arch(major, minor),
            compute_capability=f"{major}.{minor}", sm_count=sm_count, warp_size=attr(10),
            l2_bytes=attr(38), shared_mem_per_sm_bytes=attr(81), total_bytes=total.value,
            memory_bus_bits=attr(37), memory_clock_mhz=attr(36) / 1000, max_clock_mhz=attr(13) / 1000,
            driver_version=_version(self.get_int("cuDriverGetVersion")), runtime_version=None,
            **_sm_specs(major, minor, sm_count),
        )
        try:
            version = Int()
            _check(_load("cudart").cudaRuntimeGetVersion, ref(version))
            self.device["runtime_version"] = _version(version.value)
        except RuntimeError as exc:
            self.warnings.append(str(exc))
        self.module = Ptr()
        self.call("cuModuleLoadData", ref(self.module), _compile(self.sm))
        self.functions = {}
        self.start, self.stop = Ptr(), Ptr()
        for event in (self.start, self.stop):
            self.call("cuEventCreate", ref(event), 0)

    def call(self, symbol, *args):
        status = getattr(self.cu, symbol)(*args)
        if status:
            error = ct.c_char_p()
            self.cu.cuGetErrorString(status, ref(error))
            msg = error.value.decode("utf-8", "replace") if error.value else str(status)
            raise RuntimeError(f"{symbol}：{msg}")

    def get_int(self, symbol, *args):
        value = Int()
        self.call(symbol, ref(value), *args)
        return value.value

    def allocate(self, size):
        buf = Ptr()
        self.call("cuMemAlloc_v2", ref(buf), ct.c_size_t(size))
        return buf

    def kernel(self, name, count, *args):
        if name not in self.functions:
            handle = Ptr()
            self.call("cuModuleGetFunction", ref(handle), self.module, name.encode())
            self.functions[name] = handle
        threads = min(count, 256)
        argv = (Ptr * len(args))(*(ct.addressof(arg) for arg in args))
        self.call("cuLaunchKernel", self.functions[name], count // threads, 1, 1,
                  threads, 1, 1, 0, None, argv, None)

    def seconds(self, work, repeats=1):
        # CUDA events exclude Python wall time outside the submitted work.
        work()
        samples = []
        for _ in range(3 if self.quick else 5):
            self.call("cuEventRecord", self.start, None)
            for _ in range(repeats):
                work()
            self.call("cuEventRecord", self.stop, None)
            self.call("cuEventSynchronize", self.stop)
            elapsed = ct.c_float()
            self.call("cuEventElapsedTime", ref(elapsed), self.start, self.stop)
            samples.append(elapsed.value * 1e-3 / repeats)
        result = median(samples)
        if result <= 0:
            raise RuntimeError("CUDA 计时器未返回正的耗时。")
        return result

    def bandwidth(self):
        # Every working set must be larger than L2. Three equal allocations
        # together use at most half of the free VRAM observed at startup.
        l2 = self.device["l2_bytes"]
        first = 1 << (max(16 * MIB, 2 * l2) - 1).bit_length()
        cap = min(self.free // 6, 512 * MIB)
        if first > cap:
            raise RuntimeError("可用显存不足，无法在大于 L2 的工作集上测带宽。请先释放显存。")
        sizes = [first]
        target = max(first * 2, (64 if self.quick else 256) * MIB)
        while sizes[-1] * 2 <= min(cap, target):
            sizes.append(sizes[-1] * 2)
        if self.quick:
            sizes = sizes[-2:]
        a, b, c = [self.allocate(sizes[-1]) for _ in range(3)]
        self.kernel("seed", sizes[-1] // 16, a, Int(37))
        self.kernel("seed", sizes[-1] // 16, b, Int(109))
        result = []
        for size in sizes:
            row = dict(size_mib=size // MIB)
            for field, fn, traffic, params in (
                ("read_gbs", "read_vram", 1, (a, c)),
                ("write_gbs", "write_vram", 1, (c,)),
                ("copy_gbs", "copy_vram", 2, (a, c)),
                ("triad_gbs", "triad", 3, (a, b, c)),
            ):
                seconds = self.seconds(lambda: self.kernel(fn, size // 16, *params),
                                       max(2, 128 * MIB // size))
                row[field] = round(traffic * size / seconds / 1e9, 3)
            result.append(row)
        for buf in (a, b, c):
            self.call("cuMemFree_v2", buf)
        return result

    def gemms(self, rows):
        lib = _load("cublas")
        handle = Ptr()
        _check(lib.cublasCreate_v2, ref(handle))
        sizes = [1024, 2048] if self.quick else [1024, 2048, 4096]
        sizes = [n for n in sizes if n * n * 4 <= self.free // 6]
        buffers = []
        try:
            for seed in (19, 73, 127):
                buf = self.allocate(sizes[-1] ** 2 * 4)
                buffers.append(buf)
                self.kernel("seed", sizes[-1] ** 2 // 4, buf, Int(seed))
            a, b, c = buffers
            # CUDA data type and cublasComputeType_t constants. FP32 uses
            # PEDANTIC; TF32 is explicitly opted into, never inferred.
            for precision, min_sm, dtype, output, compute in (
                ("FP32", 50, 0, 0, 69), ("FP16", 53, 2, 0, 68),
                ("BF16", 80, 14, 0, 68), ("TF32", 80, 0, 0, 77),
                ("INT8", 61, 3, 10, 72),
            ):
                if self.sm < min_sm:
                    continue
                scale = Int if precision == "INT8" else ct.c_float
                alpha, beta = scale(1), scale(0)
                try:
                    for n in sizes:
                        def gemm():
                            _check(lib.cublasGemmEx, handle, 1, 0, n, n, n, ref(alpha), a, dtype, n,
                                   b, dtype, n, ref(beta), c, output, n, compute, -1)
                        seconds = self.seconds(gemm, max(2, (4096 // n) ** 2))
                        rows.append(dict(precision=precision, n=n,
                                         rate=round(2 * n**3 / seconds / 1e12, 4),
                                         unit="TOPS" if precision == "INT8" else "TFLOP/s"))
                except RuntimeError as exc:
                    self.warnings.append(f"cuBLAS {precision}：{exc}")
        finally:
            lib.cublasDestroy_v2(handle)
            for buf in buffers:
                self.call("cuMemFree_v2", buf)

    def cache(self):
        rows = []
        limit = min(256 * MIB, max(self.device["l2_bytes"] * 2, 32 * MIB), self.free // 4)
        chain = self.allocate(limit)
        bw_threads = 65536
        cursor = self.allocate(bw_threads // 32 * 4)
        steps = Int(8192 if self.quick else 32768)
        target_traffic = (32 if self.quick else 64) * MIB
        try:
            shared_steps = Int(65536)
            dt = self.seconds(lambda: self.kernel("chase_shared", 256, cursor, shared_steps))
            shared_ns = round(dt * 1e9 / shared_steps.value, 3)
            powers = list(range(13, limit.bit_length(), 2 if self.quick else 1))
            if powers[-1] < limit.bit_length() - 1:
                powers.append(limit.bit_length() - 1)
            for power in powers:
                size = 1 << power
                sectors = size // 32
                self.kernel("link_chain", sectors, chain, Int(sectors - 1))
                self.call("cuMemsetD32_v2", cursor, 0, 1)
                seconds = self.seconds(lambda: self.kernel("chase", 1, chain, cursor, steps))
                vec_mask = Int(size // 16 - 1)
                traffic = max(size, target_traffic)
                passes = Int(max(1, traffic // (bw_threads * 16)))
                bw_sec = self.seconds(
                    lambda: self.kernel("read_cache_bw", bw_threads, chain, cursor, vec_mask, passes),
                    repeats=2,
                )
                read_bw = round((bw_threads * 16 * passes.value) / bw_sec / 1e9, 2)
                rows.append(dict(
                    size_kib=size // 1024,
                    latency_ns=round(seconds * 1e9 / steps.value, 3),
                    read_bw_gbs=read_bw,
                ))
        finally:
            for buf in (chain, cursor):
                self.call("cuMemFree_v2", buf)
        return rows, shared_ns

    def transfers(self):
        size = min((16 if self.quick else 64) * MIB, self.free // 6 // MIB * MIB)
        # Distinct host and device ranges avoid read/write hazards in duplex mode.
        host, stream = Ptr(), Ptr()
        self.call("cuMemAllocHost_v2", ref(host), 2 * size)
        buffers = []
        try:
            for _ in range(2):
                buffers.append(self.allocate(size))
            src, dst = buffers
            ct.memset(host, 7, 2 * size)
            self.call("cuMemcpyHtoD_v2", src, host, size)
            target = Ptr(host.value + size)
            self.call("cuStreamCreate", ref(stream), 1)
            other = Ptr()
            self.call("cuStreamCreate", ref(other), 1)
            try:
                def upload(s=None):
                    self.call("cuMemcpyHtoDAsync_v2", dst, host, size, s)

                def download(s=None):
                    self.call("cuMemcpyDtoHAsync_v2", target, src, size, s)

                def duplex():
                    for _ in range(3):
                        upload(stream)
                        download(other)
                    self.call("cuStreamSynchronize", stream)
                    self.call("cuStreamSynchronize", other)

                result = dict(size_mib=size // MIB,
                              h2d_gbs=round(size / self.seconds(upload, 3) / 1e9, 3),
                              d2h_gbs=round(size / self.seconds(download, 3) / 1e9, 3),
                              bidirectional_gbs=round(6 * size / self.seconds(duplex) / 1e9, 3))
                for field, direction, output, source in (
                    ("h2d_us", "cuMemcpyHtoD_v2", dst, host),
                    ("d2h_us", "cuMemcpyDtoH_v2", target, src),
                ):
                    samples = []
                    for _ in range(40):
                        start = time.perf_counter_ns()
                        self.call(direction, output, source, 1)
                        samples.append((time.perf_counter_ns() - start) / 1000)
                    result[field] = round(median(samples), 3)
                return result
            finally:
                self.call("cuStreamDestroy_v2", other)
        finally:
            if stream.value:
                self.call("cuStreamDestroy_v2", stream)
            for buf in buffers:
                self.call("cuMemFree_v2", buf)
            self.call("cuMemFreeHost", host)

    def peer_copy(self, peer, size):
        """Copy from the selected GPU to an accessible peer; never count host staging."""
        other_ctx = Ptr()
        self.call("cuDevicePrimaryCtxRetain", ref(other_ctx), peer)
        dst = src = None
        enabled = False
        try:
            self.call("cuCtxSetCurrent", other_ctx)
            dst = self.allocate(size)
            self.call("cuCtxSetCurrent", self.ctx)
            self.call("cuCtxEnablePeerAccess", other_ctx, 0)
            enabled = True
            src = self.allocate(size)
            self.kernel("seed", size // 16, src, Int(23))
            dt = self.seconds(lambda: self.call("cuMemcpyPeerAsync", dst, other_ctx, src,
                                                self.ctx, size, None), repeats=3)
            return round(size / dt / 1e9, 3)
        finally:
            self.call("cuCtxSetCurrent", self.ctx)
            if enabled:
                self.call("cuCtxDisablePeerAccess", other_ctx)
            if src:
                self.call("cuMemFree_v2", src)
            if dst:
                self.call("cuCtxSetCurrent", other_ctx)
                try:
                    self.call("cuMemFree_v2", dst)
                finally:
                    self.call("cuCtxSetCurrent", self.ctx)
            self.call("cuDevicePrimaryCtxRelease_v2", peer)

    def run(self, mode):
        bandwidth = self.bandwidth()
        compute, p2p, cache, pcie, shared_ns = [], [], [], None, None
        try:
            self.gemms(compute)
        except RuntimeError as exc:
            self.warnings.append(f"矩阵计算测试不可用：{exc}")
        try:
            cache, shared_ns = self.cache()
        except RuntimeError as exc:
            self.warnings.append(f"缓存测试不可用：{exc}")
        try:
            pcie = self.transfers()
        except RuntimeError as exc:
            self.warnings.append(f"主机与显卡传输测试不可用：{exc}")
        for index in range(self.count):
            if self.quick or index == self.device["index"]:
                continue
            try:
                peer = self.get_int("cuDeviceGet", index)
                if not self.get_int("cuDeviceCanAccessPeer", self.dev, peer):
                    self.warnings.append(f"不支持直接访问 CUDA:{index}，跳过 P2P。")
                    continue
                name = ct.create_string_buffer(256)
                self.call("cuDeviceGetName", name, len(name), peer)
                gbs = self.peer_copy(peer, 16 * MIB)
                p2p.append(dict(peer_index=index, name=name.value.decode("utf-8", "replace"), gbs=gbs))
            except RuntimeError as exc:
                self.warnings.append(f"CUDA:{index} P2P 测试不可用：{exc}")
        theoretical = self.device["memory_bus_bits"] / 8 * self.device["memory_clock_mhz"] * 2 / 1000
        summary = dict(
            measured_read_gbs=max(row["read_gbs"] for row in bandwidth),
            measured_write_gbs=max((row["write_gbs"] for row in bandwidth if row.get("write_gbs") is not None), default=None),
            measured_copy_gbs=max((row["copy_gbs"] for row in bandwidth if row.get("copy_gbs") is not None), default=None),
            measured_triad_gbs=max((row["triad_gbs"] for row in bandwidth if row.get("triad_gbs") is not None), default=None),
            shared_latency_ns=shared_ns,
            theoretical_bw_gbs=round(theoretical, 3) or None,
            cache_levels=_summarize_gpu_cache(cache, self.device.get("l2_bytes"), shared_ns),
        )
        for precision, field in (
            ("FP32", "peak_fp32_tflops"),
            ("TF32", "peak_tf32_tflops"),
            ("FP16", "peak_fp16_tflops"),
            ("BF16", "peak_bf16_tflops"),
            ("INT8", "peak_int8_tops"),
        ):
            summary[field] = max(
                (row["rate"] for row in compute if row["precision"] == precision), default=None)
        return dict(engine="CUDA / cuBLAS", mode=mode, device=self.device, summary=summary,
                    bandwidth=bandwidth, compute=compute, cache=cache, pcie=pcie,
                    p2p=p2p, warnings=self.warnings)


if __name__ == "__main__":
    try:
        started = time.perf_counter()
        device, mode = sys.argv[1:]
        result = _Probe(device, mode).run(mode)
        result["duration_s"] = round(time.perf_counter() - started, 3)
        print(json.dumps(result, allow_nan=False))
    except Exception as error:
        sys.stderr.buffer.write(str(error).encode("utf-8", "replace"))
        sys.exit(1)
