"""llama-bench command line and JSON contract for one E001 measurement."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

PREFILL = 512
DECODE = 128
BATCH = 2048
PHASES = {(PREFILL, 0): "prefill", (0, DECODE): "decode"}


@dataclass(frozen=True)
class CpuWorkload:
    """E001 measures independent prompt and generation phases at the same depth."""

    prompt: int = PREFILL
    generation: int = DECODE
    depth: int = 0
    batch: int = BATCH
    ubatch: int | None = None

    def __post_init__(self):
        for field, value, low, high in (
            ("输入长度", self.prompt, 1, 131072),
            ("生成长度", self.generation, 1, 32768),
            ("预填深度", self.depth, 0, 131072),
            ("Batch", self.batch, 1, 8192),
            ("微批", self.microbatch, 1, self.batch),
        ):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{field}应为 {low}–{high} 之间的整数")

    @property
    def microbatch(self):
        return self.ubatch if self.ubatch is not None else min(512, self.batch)


def gguf_header(path: Path) -> bool:
    """Cheap GGUF header check, without the llama-bench comma-path restriction."""
    try:
        with path.open("rb") as f:
            header = f.read(16)
    except OSError:
        return False
    # Ollama stores GGUFs under content hashes without a .gguf suffix.
    return len(header) == 16 and header[:4] == b"GGUF" and any(header[8:16])


def check_model(path: Path) -> None:
    if not path.is_file():
        raise ValueError(f"找不到模型文件 {path}")
    if "," in str(path):
        raise ValueError("llama-bench 会把逗号解释成多个模型，请使用不含逗号的路径")
    # Ollama stores GGUFs under content hashes without a .gguf suffix.
    with path.open("rb") as f:
        header = f.read(16)
    if len(header) != 16 or header[:4] != b"GGUF":
        raise ValueError(f"模型文件缺少有效的 GGUF 文件头 {path}")
    if not any(header[8:16]):
        raise ValueError("此 GGUF 没有权重张量，请选择完整模型")


def benchmark_args(help_text: str, model: Path, workload: CpuWorkload = CpuWorkload()) -> list[str]:
    flags = set(re.findall(r"(?<!\S)-[\w-]+(?=[,\s]|$)", help_text))
    required = {"-m", "-ngl", "-t", "-p", "-n", "-b", "-r", "-o"}
    if workload.depth:
        required.add("-d")
    if workload.ubatch is not None:
        required.add("-ub")
    missing = sorted(required - flags)
    if not re.search(r"(?m)(?<!\S)-o[,\s][^\n]*\bjson\b", help_text):
        missing.append("JSON 输出")
    if missing:
        raise ValueError("llama-bench --help 未列出所需选项 " + ", ".join(missing))
    args = ["-m", str(model), "-ngl", "0", "-b", str(workload.batch),
            "-p", str(workload.prompt), "-n", str(workload.generation), "-r", "1", "-o", "json"]
    if workload.depth:
        args.extend(["-d", str(workload.depth)])
    if "-ub" in flags:
        args.extend(["-ub", str(workload.microbatch)])
    if "-dev" in flags:
        args.extend(["-dev", "none"])
    if "-v" in flags or "--verbose" in flags:
        # Preserve llama.cpp buffer allocations in the existing sample logs.
        args.append("-v" if "-v" in flags else "--verbose")
    return args


def parse_sample(raw: bytes, threads: int, workload: CpuWorkload = CpuWorkload()) -> tuple[dict, dict]:
    """Only accept a complete, single-repetition pair, in either order."""
    rows = json.loads(raw)
    if not isinstance(rows, list) or len(rows) != 2:
        raise ValueError("期望 JSON 数组中恰好有两项独立测试")
    rates = {}
    phases = {(workload.prompt, 0): "prefill", (0, workload.generation): "decode"}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("测试记录应为 JSON 对象")
        for key in ("n_prompt", "n_gen", "n_threads", "n_gpu_layers"):
            if type(row.get(key)) is not int:
                raise ValueError(f"缺少或无效的字段 {key}")
        if row["n_threads"] != threads or row["n_gpu_layers"] != 0:
            raise ValueError("返回的线程数或 GPU 层数与 CPU 测试配置不符")
        # Older builds can omit the fields for the original default settings.
        for key, expected, fallback in (("n_batch", workload.batch, BATCH),
                                        ("n_depth", workload.depth, 0),
                                        ("n_ubatch", workload.microbatch, 512 if workload.ubatch is None else None)):
            value = row.get(key, fallback)
            if type(value) is not int or value != expected:
                raise ValueError(f"返回的 {key} 缺失或与 CPU 测试配置不符")
        phase = phases.get((row["n_prompt"], row["n_gen"]))
        if not phase or phase in rates:
            raise ValueError(f"需要独立的 pp{workload.prompt} 和 tg{workload.generation} 结果")
        # Every invocation uses -r 1. Older builds may only report avg_ts.
        values = row.get("samples_ts", [row.get("avg_ts")])
        if not isinstance(values, list) or len(values) != 1:
            raise ValueError("samples_ts 必须恰好包含一次测量")
        if "samples_ns" in row and (not isinstance(row["samples_ns"], list)
                                    or len(row["samples_ns"]) != 1):
            raise ValueError("samples_ns 与单次采样不符")
        rate = values[0]
        if type(rate) not in (float, int) or not 0 < rate < math.inf:
            raise ValueError(f"{phase} 的 samples_ts 或 avg_ts 缺失或无效")
        rates[phase] = rate
    keys = ("build_commit", "build_number", "cpu_info", "backends", "model_type",
            "model_size", "n_batch", "n_ubatch", "devices")
    info = {k: rows[0].get(k) for k in keys}
    if any(rows[1].get(k) != v for k, v in info.items()):
        raise ValueError("两阶段的模型、后端或批参数不一致")
    return rates, info
