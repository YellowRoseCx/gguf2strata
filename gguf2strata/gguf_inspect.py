"""Lightweight pure-Python GGUF v3 inspector for models, shards, and LoRA adapters."""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

GGUF_MAGIC = b"GGUF"

# (name, block_bytes, block_elements) — matches ggml / llama.cpp GGMLQuantizationType
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 4, 1),
    1: ("F16", 2, 1),
    2: ("Q4_0", 18, 32),
    3: ("Q4_1", 20, 32),
    6: ("Q5_0", 22, 32),
    7: ("Q5_1", 24, 32),
    8: ("Q8_0", 34, 32),
    9: ("Q8_1", 36, 32),
    10: ("Q2_K", 84, 256),
    11: ("Q3_K", 110, 256),
    12: ("Q4_K", 144, 256),
    13: ("Q5_K", 176, 256),
    14: ("Q6_K", 210, 256),
    15: ("Q8_K", 292, 256),
    16: ("IQ2_XXS", 66, 256),
    17: ("IQ2_XS", 74, 256),
    18: ("IQ3_XXS", 98, 256),
    19: ("IQ1_S", 50, 256),
    20: ("IQ4_NL", 18, 32),
    21: ("IQ3_S", 110, 256),
    22: ("IQ2_S", 82, 256),
    23: ("IQ4_XS", 136, 256),
    24: ("I8", 1, 1),
    25: ("I16", 2, 1),
    26: ("I32", 4, 1),
    27: ("I64", 8, 1),
    28: ("F64", 8, 1),
    29: ("IQ1_M", 56, 256),
    30: ("BF16", 2, 1),
    34: ("TQ1_0", 54, 256),
    35: ("TQ2_0", 66, 256),
    39: ("MXFP4", 17, 32),
    42: ("Q2_0", 18, 64),
    43: ("F8_E4M3", 1, 1),
}

# Scalar GGUF metadata value types -> struct format
_SCALAR_FMT: dict[int, str] = {
    0: "<B",  # UINT8
    1: "<b",  # INT8
    2: "<H",  # UINT16
    3: "<h",  # INT16
    4: "<I",  # UINT32
    5: "<i",  # INT32
    6: "<f",  # FLOAT32
    7: "<?",  # BOOL
    10: "<Q", # UINT64
    11: "<q", # INT64
    12: "<d", # FLOAT64
}

# GGUF general.architecture -> Strata engine & family mapping
ARCH_TO_STRATA: dict[str, dict[str, Any]] = {
    "qwen4exp": {
        "base_family": "qwen4-35b-a3b",
        "shape_title": "Qwen Qwen4-35B-A3B",
        "exe": "component:strata-q4-lite",
        "arch": "qwen4exp_q4_lite",
        "needs_native_dense_gguf": True,
        "supports_split_trunk": True,
    },
    "qwen35moe": {
        "base_family": "qwen3.8-flash-next",
        "shape_title": "Qwen3.8-Flash-Next",
        "exe": "component:strata-engine",
        "arch": None,
        "needs_native_dense_gguf": False,
        "supports_split_trunk": False,
    },
    "qwen3next": {
        "base_family": "qwen3.8-flash-next",
        "shape_title": "Qwen3.8-Flash-Next",
        "exe": "component:strata-engine",
        "arch": None,
        "needs_native_dense_gguf": False,
        "supports_split_trunk": False,
    },
    "qwen3moe": {
        "base_family": "qwen36",
        "shape_title": "Qwen3.6-35B-A3B",
        "exe": "component:strata-engine",
        "arch": None,
        "needs_native_dense_gguf": False,
        "supports_split_trunk": False,
    },
    "bailingmoe2": {
        "base_family": "ling-3.2-air",
        "shape_title": "Ling-3.2-Air",
        "exe": "component:strata-engine",
        "arch": None,
        "needs_native_dense_gguf": False,
        "supports_split_trunk": False,
    },
    "hy_v4_flash": {
        "base_family": "hy4-flash",
        "shape_title": "Tencent Hy4-Flash",
        "exe": "component:strata-hy4",
        "arch": "hy4flash",
        "needs_native_dense_gguf": False,
        "supports_split_trunk": False,
        "uses_strata_pack": True,
    },
}

SHARD_RE = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)


@dataclass(frozen=True)
class TensorRecord:
    name: str
    dims: tuple[int, ...]   # GGUF order: (ne0, ne1, [ne2, ...])
    type_id: int
    offset: int             # relative to data_start

    @property
    def type_name(self) -> str:
        info = GGML_TYPES.get(self.type_id)
        return info[0] if info else f"TYPE_{self.type_id}"

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def nbytes(self) -> int:
        info = GGML_TYPES.get(self.type_id)
        if info is None:
            raise ValueError(f"Unsupported GGML tensor type id {self.type_id} on {self.name}")
        _, bsize, blck = info
        if self.dims[0] % blck != 0:
            raise ValueError(f"Tensor {self.name} ne0={self.dims[0]} not divisible by block size {blck}")
        return (self.n_elements // blck) * bsize

    @property
    def numpy_shape(self) -> tuple[int, ...]:
        """C-order numpy shape corresponding to GGUF (ne0, ne1, ...)."""
        return tuple(reversed(self.dims))


@dataclass
class GGUFHeader:
    path: Path
    version: int
    n_tensors: int
    n_kv: int
    alignment: int
    tensor_info_start: int
    data_start: int
    file_size: int
    metadata: dict[str, Any]
    tensors: list[TensorRecord]
    by_name: dict[str, TensorRecord]

    @property
    def architecture(self) -> str:
        return str(self.metadata.get("general.architecture", ""))

    @property
    def general_type(self) -> str:
        return str(self.metadata.get("general.type", "model"))

    @property
    def block_count(self) -> int:
        arch = self.architecture
        if arch and f"{arch}.block_count" in self.metadata:
            return int(self.metadata[f"{arch}.block_count"])
        return 0

    @property
    def expert_count(self) -> int:
        arch = self.architecture
        if arch and f"{arch}.expert_count" in self.metadata:
            return int(self.metadata[f"{arch}.expert_count"])
        return 0

    @property
    def has_ple_table(self) -> bool:
        return "per_layer_token_embd.weight" in self.by_name

    @property
    def is_mmproj(self) -> bool:
        return "clip.projector_type" in self.metadata or self.architecture == "clip"

    @property
    def is_lora(self) -> bool:
        return (
            self.general_type == "adapter"
            or self.metadata.get("adapter.type") == "lora"
            or any(t.name.endswith(".lora_a") for t in self.tensors)
        )

    @property
    def is_mtp_sidecar(self) -> bool:
        if self.n_tensors == 0:
            return False
        blk_indices = set()
        for t in self.tensors:
            m = re.match(r"^blk\.(\d+)\.", t.name)
            if m:
                blk_indices.add(int(m.group(1)))
        return len(blk_indices) == 1 and any(".nextn." in t.name for t in self.tensors)

    @property
    def needs_qwen4_split(self) -> bool:
        """True if this qwen4exp GGUF is in unsplit llama.cpp layout (fused tensors or MTP block included)."""
        if self.architecture != "qwen4exp" or self.is_lora or self.is_mtp_sidecar:
            return False
        if int(self.metadata.get("qwen4exp.nextn_predict_layers", 0) or 0) > 0:
            return True
        if self.has_ple_table:
            return True
        fused_markers = (
            "blk.0.hc_attn_down_inject.weight",
            "blk.0.ssm_beta_alpha.weight",
            "blk.3.attn_qkv_gate.weight",
        )
        if any(m in self.by_name for m in fused_markers):
            return True
        if any(t.name.startswith("blk.40.") for t in self.tensors):
            return True
        return False


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _read_val(f, vtype: int, *, skip_large_arrays: bool = True) -> Any:
    if vtype in _SCALAR_FMT:
        fmt = _SCALAR_FMT[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == 8:
        return _read_str(f)
    if vtype == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in _SCALAR_FMT:
            sz = struct.calcsize(_SCALAR_FMT[et])
            if skip_large_arrays and cnt > 256:
                f.seek(cnt * sz, 1)
                return f"<array[{cnt}]>"
            raw = f.read(cnt * sz)
            return list(struct.unpack(f"<{cnt}{_SCALAR_FMT[et][1:]}", raw))
        if et == 8:
            if skip_large_arrays and cnt > 256:
                for _ in range(cnt):
                    n = struct.unpack("<Q", f.read(8))[0]
                    f.seek(n, 1)
                return f"<str_array[{cnt}]>"
            return [_read_str(f) for _ in range(cnt)]
        vals = [_read_val(f, et, skip_large_arrays=skip_large_arrays) for _ in range(cnt)]
        return vals
    raise ValueError(f"Unknown GGUF metadata type {vtype}")


def read_gguf_header(path: str | Path, *, skip_large_arrays: bool = True) -> GGUFHeader:
    p = Path(path)
    st_size = p.stat().st_size
    with open(p, "rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{p} is not a GGUF file (magic={magic!r})")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {ver} in {p}")

        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            meta[key] = _read_val(f, vtype, skip_large_arrays=skip_large_arrays)

        tensor_info_start = f.tell()
        alignment = int(meta.get("general.alignment", 32) or 32)

        tensors: list[TensorRecord] = []
        by_name: dict[str, TensorRecord] = {}
        for _ in range(n_tensors):
            name = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            rec = TensorRecord(name=name, dims=dims, type_id=tt, offset=off)
            tensors.append(rec)
            by_name[name] = rec

        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment

    return GGUFHeader(
        path=p,
        version=ver,
        n_tensors=n_tensors,
        n_kv=n_kv,
        alignment=alignment,
        tensor_info_start=tensor_info_start,
        data_start=data_start,
        file_size=st_size,
        metadata=meta,
        tensors=tensors,
        by_name=by_name,
    )


def find_shards(first_or_any: Path) -> list[Path]:
    """If path matches *-0000K-of-0000N.gguf, return all N shards in order; else [path]."""
    p = Path(first_or_any)
    m = SHARD_RE.match(p.name)
    if not m:
        return [p]
    prefix = m.group("prefix")
    total = int(m.group("total"))
    return [p.with_name(f"{prefix}-{i:05d}-of-{total:05d}.gguf") for i in range(1, total + 1)]


def find_ple_shard(shards: list[Path]) -> Optional[Path]:
    """Return whichever shard contains `per_layer_token_embd.weight`, if any."""
    for s in shards:
        if not s.is_file():
            continue
        hdr = read_gguf_header(s)
        if hdr.has_ple_table:
            return s
    return None


def summarize_lora(hdr: GGUFHeader) -> dict[str, Any]:
    """Summarize target tensor patterns, rank, alpha, and dtypes of a LoRA GGUF."""
    pairs: dict[str, tuple[TensorRecord, TensorRecord]] = {}
    for t in hdr.tensors:
        if t.name.endswith(".lora_a"):
            base = t.name[:-7]
            tb = hdr.by_name.get(base + ".lora_b")
            if tb is not None:
                pairs[base] = (t, tb)

    patterns: dict[str, dict[str, Any]] = {}
    ranks: set[int] = set()
    for base, (ta, tb) in sorted(pairs.items()):
        pat = re.sub(r"^blk\.\d+\.", "blk.N.", base)
        rank = min(ta.dims[0], ta.dims[1]) if len(ta.dims) >= 2 else ta.dims[0]
        ranks.add(rank)
        entry = patterns.setdefault(
            pat,
            {"count": 0, "lora_a_dims": ta.dims, "lora_b_dims": tb.dims, "type": ta.type_name},
        )
        entry["count"] += 1

    return {
        "architecture": hdr.architecture,
        "name": hdr.metadata.get("general.name", hdr.path.stem),
        "alpha": hdr.metadata.get("adapter.lora_alpha"),
        "ranks": sorted(ranks),
        "target_count": len(pairs),
        "tensor_count": hdr.n_tensors,
        "size_mib": round(hdr.file_size / (1024 * 1024), 2),
        "patterns": patterns,
    }


def detect_strata_family(hdr: GGUFHeader) -> Optional[dict[str, Any]]:
    """Map a GGUF's architecture metadata to Strata family/engine settings."""
    arch = hdr.architecture.lower()
    if arch in ARCH_TO_STRATA:
        return dict(ARCH_TO_STRATA[arch])
    return None
