"""Pure-Python GGUF metadata & tensor footprint parser for Roofline modeling.

Reads only the GGUF header, selected KV metadata, and tensor descriptors
(typically tens of KiB) without loading model weights into memory.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import BinaryIO

# GGUF metadata value types (gguf.h)
_SCALAR_STRUCT = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}

# llama_ftype enum (llama.h)
FILE_TYPES = {
    0: "ALL_F32",
    1: "MOSTLY_F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
    38: "MXFP4_MOE",
    39: "NVFP4",
    40: "Q1_0",
    41: "Q2_0",
    42: "F8_E4M3",
}

# ggml_type -> (name, block_elements, block_bytes)
GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
}

KV_TYPES = {"f16": 1, "q8_0": 8, "q4_0": 2}

_KEEP_KEYS = {"general.name", "general.architecture", "general.alignment", "general.file_type", "split.count"}
_KEEP_SUFFIXES = (
    ".context_length",
    ".embedding_length",
    ".block_count",
    ".feed_forward_length",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
    ".attention.sliding_window",
    ".full_attention_interval",
    ".ssm.conv_kernel",
    ".ssm.state_size",
    ".ssm.group_count",
    ".ssm.inner_size",
    ".expert_count",
    ".expert_used_count",
    ".vocab_size",
)


def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise ValueError("GGUF 文件头不完整")
    return buf


def _read_str(f: BinaryIO, v1: bool) -> str:
    length = struct.unpack("<I" if v1 else "<Q", _read_exact(f, 4 if v1 else 8))[0]
    if length > 16 * 1024 * 1024:
        raise ValueError("GGUF 字符串字段长度异常")
    return _read_exact(f, length).decode("utf-8", errors="replace")


def _skip_str(f: BinaryIO, v1: bool) -> None:
    length = struct.unpack("<I" if v1 else "<Q", _read_exact(f, 4 if v1 else 8))[0]
    if length > 2**31:
        raise ValueError("GGUF 字符串长度异常")
    f.seek(length, 1)


def _array_header(f: BinaryIO, v1: bool) -> tuple[int, int]:
    elem_type = struct.unpack("<I", _read_exact(f, 4))[0]
    count = struct.unpack("<I" if v1 else "<Q", _read_exact(f, 4 if v1 else 8))[0]
    if count > 2**31 or (elem_type not in _SCALAR_STRUCT and elem_type != 8):
        raise ValueError("不支持的 GGUF 数组类型或长度")
    return elem_type, count


def _skip_elements(f, elem_type, count, v1):
    if elem_type in _SCALAR_STRUCT:
        f.seek(_SCALAR_STRUCT[elem_type][1] * count, 1)
    else:
        for _ in range(count):
            _skip_str(f, v1)


def _skip_value(f: BinaryIO, vtype: int, v1: bool) -> None:
    if vtype in _SCALAR_STRUCT:
        f.seek(_SCALAR_STRUCT[vtype][1], 1)
    elif vtype == 8:
        _skip_str(f, v1)
    elif vtype == 9:
        elem_type, count = _array_header(f, v1)
        _skip_elements(f, elem_type, count, v1)
    else:
        raise ValueError(f"未知的 GGUF 元数据类型 {vtype}")


def _read_value(f: BinaryIO, vtype: int, v1: bool):
    if vtype in _SCALAR_STRUCT:
        fmt, size = _SCALAR_STRUCT[vtype]
        return struct.unpack(fmt, _read_exact(f, size))[0]
    if vtype == 8:
        return _read_str(f, v1)
    if vtype == 9:
        # Don't materialize large arrays; skip them unless tiny
        elem_type, count = _array_header(f, v1)
        if count > 64:
            _skip_elements(f, elem_type, count, v1)
            return f"<array[{count}]>"
        return [_read_value(f, elem_type, v1) for _ in range(count)]
    raise ValueError(f"未知的 GGUF 元数据类型 {vtype}")


def _tensor_nbytes(numel: int, ggml_type: int) -> int | None:
    spec = GGML_TYPES.get(ggml_type)
    if spec is None:
        return None
    _, block_elems, block_bytes = spec
    return (numel // block_elems) * block_bytes if block_elems > 1 else numel * block_bytes


def kv_bytes_per_token(info: dict) -> dict[str, int]:
    """Single sequence, full context, including the scale in each GGML block."""
    layers = info.get("kv_layers", info.get("n_layers"))
    heads, key = info.get("head_count_kv"), info.get("head_dim")
    value = info.get("value_dim", key)
    if not all(type(n) is int and n > 0 for n in (layers, heads, key, value)):
        return {}
    result = {}
    for label, gtype in KV_TYPES.items():
        _, block, nbytes = GGML_TYPES[gtype]
        if key % block == 0 and value % block == 0:
            result[label] = layers * heads * (key + value) // block * nbytes
    return result


def inspect_gguf(path: Path) -> dict:
    """Parse a local GGUF file header and return architecture, quant & footprint."""
    file_bytes = path.stat().st_size
    with path.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != b"GGUF":
            raise ValueError(f"不是有效的 GGUF 文件: {path.name}")
        version = struct.unpack("<I", _read_exact(f, 4))[0]
        if version not in (1, 2, 3):
            raise ValueError(f"不支持的 GGUF 版本 {version}")
        v1 = version == 1
        cnt_fmt, cnt_sz = ("<I", 4) if v1 else ("<Q", 8)
        tensor_count = struct.unpack(cnt_fmt, _read_exact(f, cnt_sz))[0]
        kv_count = struct.unpack(cnt_fmt, _read_exact(f, cnt_sz))[0]
        if not tensor_count or tensor_count > file_bytes // 24 or kv_count > file_bytes // 8:
            raise ValueError("GGUF 缺少权重或文件头计数异常")

        meta: dict[str, object] = {}
        vocab_size_from_tokens: int | None = None

        for _ in range(kv_count):
            key = _read_str(f, v1)
            vtype = struct.unpack("<I", _read_exact(f, 4))[0]
            if key == "tokenizer.ggml.tokens" and vtype == 9:
                elem_type, count = _array_header(f, v1)
                vocab_size_from_tokens = int(count)
                _skip_elements(f, elem_type, count, v1)
                continue
            keep = key in _KEEP_KEYS or key.endswith(_KEEP_SUFFIXES)
            if keep:
                val = _read_value(f, vtype, v1)
                if key.endswith(".attention.head_count_kv") or not isinstance(val, str) or not val.startswith("<array["):
                    meta[key] = val
            else:
                _skip_value(f, vtype, v1)

        arch = str(meta.get("general.architecture") or "")
        def arch_int(suffix: str) -> int | None:
            for key in (f"{arch}.{suffix}", suffix):
                v = meta.get(key)
                if type(v) is int and v > 0:
                    return v
            return None

        expert_count = arch_int("expert_count") or 0
        expert_used = arch_int("expert_used_count") or 0

        # Parse tensor descriptors (still just metadata, typically < 100 KiB)
        tensors = []
        for _ in range(tensor_count):
            tname = _read_str(f, v1)
            n_dims = struct.unpack("<I", _read_exact(f, 4))[0]
            if not 1 <= n_dims <= 4:
                raise ValueError("GGUF 张量维数超出支持范围")
            dims = list(struct.unpack(f"<{n_dims}{cnt_fmt[1]}", _read_exact(f, n_dims * cnt_sz)))
            gtype = struct.unpack("<I", _read_exact(f, 4))[0]
            offset = struct.unpack("<Q", _read_exact(f, 8))[0]
            numel = math.prod(dims)
            if not 0 < numel < 2**63 or dims[0] % GGML_TYPES.get(gtype, ("", 1, 0))[1]:
                raise ValueError("GGUF 张量形状与量化块不匹配")
            tensors.append((tname, dims, gtype, offset, numel))

        alignment = meta.get("general.alignment", 32)
        if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("GGUF 对齐参数异常")
        header_end = f.tell()
        data_start = ((header_end + alignment - 1) // alignment) * alignment
        data_total = max(0, file_bytes - data_start)

    # Compute exact byte sizes per tensor using GGML block table with offset fallback
    tensors_by_offset = sorted(tensors, key=lambda t: t[3])
    offset_sizes: dict[str, int] = {}
    for idx, (tname, _, _, off, _) in enumerate(tensors_by_offset):
        nxt = tensors_by_offset[idx + 1][3] if idx + 1 < len(tensors_by_offset) else data_total
        offset_sizes[tname] = max(0, nxt - off)

    has_output_head = any(t[0] == "output.weight" for t in tensors)
    total_params = 0
    total_weight_bytes = 0
    active_params = 0
    active_weight_bytes = 0
    block_weight_bytes = 0
    output_params = 0
    approximated_sizes = False
    quant_hist: dict[str, int] = {}

    for tname, dims, gtype, _, numel in tensors:
        nbytes = _tensor_nbytes(numel, gtype)
        if nbytes is None:
            nbytes = offset_sizes.get(tname, 0)
            approximated_sizes = True
        total_params += numel
        total_weight_bytes += nbytes
        qlabel = GGML_TYPES.get(gtype, (f"TYPE_{gtype}", 1, 1))[0]
        quant_hist[qlabel] = quant_hist.get(qlabel, 0) + nbytes

        # Embedding lookup reads only 1 row per token unless tied to output head
        is_token_embd = tname == "token_embd.weight"
        if is_token_embd and has_output_head:
            continue
        if is_token_embd or tname == "output.weight":
            output_params += numel

        # Scale MoE expert tensors by active expert ratio
        scale = 1.0
        if expert_count > 1 and expert_used > 0 and ("_exps." in tname or ".exps." in tname):
            scale = min(1.0, expert_used / expert_count)
        active_params += int(round(numel * scale))
        active_weight_bytes += int(round(nbytes * scale))
        if tname.startswith("blk."):
            block_weight_bytes += int(round(nbytes * scale))

    # Fallback if a minimal test GGUF has no parsed tensors
    if total_weight_bytes == 0:
        total_weight_bytes = file_bytes
        active_weight_bytes = file_bytes

    ftype = meta.get("general.file_type")
    quant_type = FILE_TYPES.get(ftype) if isinstance(ftype, int) else None
    if not quant_type and quant_hist:
        quant_type = max(quant_hist.items(), key=lambda kv: kv[1])[0]

    n_layers = arch_int("block_count")
    d_model = arch_int("embedding_length")
    d_ff = arch_int("feed_forward_length")
    n_heads = arch_int("attention.head_count")
    n_kv_heads = arch_int("attention.head_count_kv")
    if f"{arch}.attention.head_count_kv" not in meta and "attention.head_count_kv" not in meta:
        n_kv_heads = n_heads
    head_dim = arch_int("attention.key_length") or (
        d_model // n_heads if d_model and n_heads else None
    )
    value_dim = arch_int("attention.value_length") or head_dim
    context_length = arch_int("context_length")
    vocab_size = arch_int("vocab_size") or vocab_size_from_tokens

    # Hybrid Qwen models keep a fixed FP32 convolution and recurrent state
    # per sequence. Only full-attention layers allocate a growing KV cache.
    kv_layers = n_layers
    recurrent_bytes = None
    if arch in ("qwen35", "qwen35moe", "qwen3next"):
        interval = arch_int("full_attention_interval")
        kv_layers = n_layers // interval if n_layers and interval else None
        kernel, state = arch_int("ssm.conv_kernel"), arch_int("ssm.state_size")
        groups, inner = arch_int("ssm.group_count"), arch_int("ssm.inner_size")
        if kv_layers is not None and kernel and state and groups and inner:
            conv = (kernel - 1) * (inner + 2 * groups * state)
            recurrent_bytes = (n_layers - kv_layers) * (conv + inner * state) * 4

    bits_per_weight = (total_weight_bytes * 8.0 / total_params) if total_params > 0 else None

    info = {
        "version": version,
        "file_bytes": file_bytes,
        "tensor_count": int(tensor_count),
        "architecture": arch or None,
        "name": str(meta.get("general.name") or path.stem),
        "quant_type": quant_type,
        "quant_breakdown": quant_hist,
        "total_params": total_params,
        "active_params": active_params or total_params,
        "weight_bytes": total_weight_bytes,
        "active_weight_bytes": active_weight_bytes or total_weight_bytes,
        "block_weight_bytes": block_weight_bytes or None,
        "output_params": output_params,
        "tied_embeddings": not has_output_head and any(t[0] == "token_embd.weight" for t in tensors),
        "estimated_tensor_sizes": approximated_sizes,
        "split_count": arch_int("split.count") or 1,
        "bits_per_weight": round(bits_per_weight, 2) if bits_per_weight else None,
        "n_layers": n_layers,
        "kv_layers": kv_layers,
        "recurrent_bytes": recurrent_bytes,
        "sliding_window": arch_int("attention.sliding_window"),
        "embedding_length": d_model,
        "feed_forward_length": d_ff,
        "head_count": n_heads,
        "head_count_kv": n_kv_heads,
        "head_dim": head_dim,
        "value_dim": value_dim,
        "context_length": context_length,
        "vocab_size": vocab_size,
        "expert_count": expert_count or None,
        "expert_used_count": expert_used or None,
    }
    info["kv_bytes_per_token"] = kv_bytes_per_token(info)
    return info


def safe_inspect_gguf(path: Path) -> dict | None:
    """Return GGUF metadata or None for minimal/non-standard files."""
    try:
        return inspect_gguf(path)
    except (OSError, ValueError, OverflowError, struct.error):
        return None


def workload_cost(
    model_info: dict | None,
    file_bytes: int,
    phase: str,
    *,
    n_prompt: int = 512,
    n_gen: int = 128,
    n_ubatch: int = 512,
    n_depth: int = 0,
    kv_bytes_per_elem: float = 2,
) -> dict:
    """Estimate FLOPs/token, bytes/token, and arithmetic intensity (FLOP/Byte).

    Methodology:
      - Decode (batch=1, llama-bench tg128): every generated token streams all
        active weights once (~active_weight_bytes) plus the growing KV cache
        (past KV reads plus one write per step). FLOPs/token ~= 2 * active_params
        plus attention dot-products (4 * L * n_heads * head_dim * avg_ctx).
      - Prefill (llama-bench pp512): prompt tokens are batched in chunks of
        min(n_prompt, n_ubatch), amortizing weight reads across tokens in the
        micro-batch. E001 requests logits only at the last position of the
        prompt, so the output projection runs once for the entire prompt.
    """
    if min(n_prompt, n_gen, n_ubatch, kv_bytes_per_elem) <= 0 or n_depth < 0:
        raise ValueError("输入、生成、微批及 KV 元素大小必须为正数，上下文深度不能为负")
    if model_info and model_info.get("active_params") and model_info.get("active_weight_bytes"):
        active_params = float(model_info["active_params"])
        active_w_bytes = float(model_info["active_weight_bytes"])
        n_layers = model_info.get("n_layers") or 0
        n_heads = model_info.get("head_count") or 0
        n_kv_heads = model_info.get("head_count_kv", n_heads) or 0
        head_dim = model_info.get("head_dim") or 0
        d_model = model_info.get("embedding_length") or (n_heads * head_dim)
        source = "gguf_header"
    else:
        # Fallback estimation assuming ~4.8 bits/weight (typical Q4_K_M)
        active_w_bytes = float(file_bytes)
        active_params = active_w_bytes * 8.0 / 4.8
        n_layers = n_heads = n_kv_heads = head_dim = d_model = 0
        source = "file_size_estimate"

    value_dim = (model_info or {}).get("value_dim") or head_dim
    kv_layers = (model_info or {}).get("kv_layers", n_layers) or 0
    kv_per_token_bytes = kv_layers * n_kv_heads * (head_dim + value_dim) * kv_bytes_per_elem
    attention_per_position = 2.0 * kv_layers * n_heads * (head_dim + value_dim)

    if phase == "decode":
        avg_ctx = n_depth + (n_gen + 1) / 2.0
        flops_per_token = 2.0 * active_params + attention_per_position * avg_ctx
        bytes_per_token = active_w_bytes + kv_per_token_bytes * avg_ctx
        effective_batch = 1
    elif phase == "prefill":
        effective_batch = n_prompt / math.ceil(n_prompt / n_ubatch)
        output_params = (model_info or {}).get("output_params") or 0
        attn_flops = attention_per_position * (n_depth + (n_prompt + 1) / 2.0)
        flops_per_token = 2.0 * (active_params - output_params + output_params / n_prompt) + attn_flops
        # Weights amortized across micro-batch + KV write + residual/activation traffic (~4 * L * d * 4B)
        act_bytes = 4.0 * n_layers * d_model * 4.0 if (n_layers and d_model) else 0.0
        bytes_per_token = (active_w_bytes / effective_batch) + kv_per_token_bytes + act_bytes
    else:
        raise ValueError(f"未知阶段 {phase}")

    intensity = flops_per_token / bytes_per_token if bytes_per_token > 0 else 0.0
    return {
        "phase": phase,
        "source": source,
        "active_params": int(round(active_params)),
        "active_weight_bytes": int(round(active_w_bytes)),
        "flops_per_token": flops_per_token,
        "bytes_per_token": bytes_per_token,
        "arithmetic_intensity": intensity,
        "effective_batch": effective_batch,
    }
