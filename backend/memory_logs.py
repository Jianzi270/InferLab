"""Read llama.cpp allocation summaries from completed local benchmarks."""

import json
import re
from pathlib import Path


_CONTEXT = re.compile(r"\bllama_context:\s+n_ctx\s*=\s*([1-9][0-9]{0,9})\b")
_BUFFER = re.compile(
    r"\b([\w.-]{1,64})\s+(model|KV|RS|compute|output) buffer size\s*=\s*"
    r"([0-9]{1,12}(?:\.[0-9]{1,8})?)\s+MiB\b"
)
_MAX_FILE = 4 * 1024**2


def _read(path: Path, limit: int = _MAX_FILE) -> bytes:
    """Only accept regular files at their expected locations under a resolved root."""
    try:
        if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size > limit:
            return b""
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
        return data if len(data) <= limit else b""
    except (OSError, RuntimeError):
        return b""


def _segments(data: bytes, label: str) -> list[dict]:
    # A single llama-bench process can build separate contexts for pp and tg,
    # reusing the same model allocations. Never add the two contexts together.
    weights, current, segments = {}, {}, []

    def finish():
        if not weights or not current:
            return
        buffers = [dict(device=device, kind=kind, mib=round(size, 8))
                   for (device, kind), size in (weights | current).items()]
        item = dict(label=label, context=context, buffers=buffers)
        if item not in segments:
            segments.append(item)

    context = None
    for line in data.decode("utf-8", errors="replace").splitlines():
        if "n_ctx" in line and (match := _CONTEXT.search(line)):
            finish()
            context = int(match[1])
            current = {}
            continue
        if "buffer size" not in line or not (match := _BUFFER.search(line)):
            continue
        device, kind, value = match.groups()
        if kind == "model" and context is not None:
            finish()
            weights, current, context = {}, {}, None
        if kind != "model" and context is None:
            continue
        if len(segments) >= 8 or len(weights) + len(current) >= 128:
            return []
        # The same device can have multiple distinct allocations, e.g. CPU_Mapped.
        group = weights if kind == "model" else current
        key = device, kind.lower()
        size = float(value)
        if size > 0:
            group[key] = group.get(key, 0) + size
    finish()
    return segments


def _cases(record: dict, key: str):
    # Reconstruct filenames using the same conventions as the benchmark writers.
    # In particular, never use paths taken from the stored argv / stderr fields.
    if key.startswith("E001-"):
        if record.get("experiment") != "E001" or record.get("status") != "completed":
            return
        for run in record["runs"]:
            if run.get("kind") != "sample" or run.get("status") != "completed":
                continue
            name = run.get("id", "")
            if match := re.fullmatch(r"t([1-9][0-9]{0,5})-s[1-9][0-9]{0,5}", name):
                yield name, f"{match[1]} 线程"
        return

    # Legacy GPU records only exist on success and omit the status field.
    if record.get("id") != key or record.get("status", "completed") != "completed":
        return
    kind = record["kind"]
    rows = record.get("samples") if kind == "standard" else None
    for index, row in enumerate(rows or record["rows"], 1):
        speed = row.get("decode")
        if row.get("error") or type(speed) not in (float, int) or not 0 < speed < float("inf"):
            continue
        if kind == "context" and row.get("verified") is True and type(row.get("context_tokens")) is int:
            yield f"context-{index}", f"预填 {row['context_tokens']} token"
        elif kind == "hybrid":
            layers = row.get("offloaded", row.get("layers"))
            if type(layers) is int:
                yield f"case-{index}", "纯 CPU" if layers == 0 else f"卸载 {layers} 层"
        elif kind in ("standard", "single") and type(row.get("batch")) is int:
            yield f"case-{index}", f"Batch {row['batch']}"
        elif kind == "multi" and isinstance(row.get("devices"), list):
            yield f"case-{index}", f"{len(row['devices'])} 张 GPU"


def read_memory_logs(output: Path, key: str) -> list[dict]:
    """Return one set of allocations per configuration and context, if logged."""
    if not isinstance(key, str) or not re.fullmatch(r"GR-[0-9]{1,26}|E001-[0-9]{1,8}(?:-[0-9]{6}){0,2}", key):
        return []
    try:
        root = output.resolve()
        if key.startswith("GR-"):
            folder = root / "gpu" / key
            # E005 is recorded in attempt.json even on success.
            raw = _read(folder / "record.json")
            if raw:
                record = json.loads(raw)
            else:
                record = json.loads(_read(folder / "attempt.json"))
                if record.get("kind") != "context" or record.get("status") != "completed":
                    return []
        else:
            folder = root / key
            record = json.loads(_read(folder / "experiment.json"))
        result, seen = [], set()
        budget = 16 * 1024**2
        attempts = 0
        for name, label in _cases(record, key):
            if label in seen:
                continue
            if attempts >= 128 or budget <= 0:
                break
            attempts += 1
            data = _read(folder / "raw" / f"{name}.stderr", min(budget, _MAX_FILE))
            budget -= len(data)
            if data and (segments := _segments(data, label)):
                seen.add(label)
                result.extend(segments)
        return result
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
        return []
