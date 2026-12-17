"""Convert Hy4-Flash (hy_v4_flash) GGUF shards + mmproj + DFly2 drafter into native .strata v1.0 files.

Produces the exact 4 KiB-aligned .strata v1.0 files consumed by Strata's `strata-hy4` engine
(including AMD HIP RX 6000/7000/9000, NVIDIA CUDA, Intel SYCL, and Apple Metal):
  - <name>.strata              (profile 0: GPU Trunk + DFly2 + 64 MiB Hot-Engram Seed + S_K Experts + SelfCheck)
  - Hy4-Flash-Engram-Q8.strata (profile 2: 4 KiB-paged 40 rows/page INT8+F32-scale Engram lookup shard)
  - Hy4-Flash-Vision.strata    (profile 3: 441-tensor SigLIP2-400M ViT + perceive adapter shard)
  - tokenizer/                 (Strata serve tokenizer directory: vocab.json, merges.txt, token_type.json, tokenizer.json, chat_template.jinja)
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import zstandard as zstd

from .gguf_inspect import GGUFHeader, TensorRecord, read_gguf_header

MAGIC = b"STRATA\x00\x01"
PAGE_SIZE = 4096
NUM_SECTIONS = 6

PROFILE_TIERED = 0
PROFILE_UNIFIED = 1
PROFILE_ENGRAM_SHARD = 2
PROFILE_VISION_SHARD = 3

SECTION_ENTRY_FMT = "<QQ32sIIQ"
EXPERT_ENTRY_FMT = "<HBBHHQIIII"

ENGRAM_ROW_DIM = 96
ENGRAM_ROW_BYTES = 100
ROWS_PER_4K_PAGE = 40

QK_S = 256
CODE_IDS: Dict[str, int] = {
    "S2_K": 2,
    "S3_K": 3,
    "S4_K": 4,
    "S5_K": 5,
    "S6_K": 6,
    "S8_K": 8,
}
SUPERBLOCK_BYTES: Dict[str, int] = {
    "S2_K": 70,
    "S3_K": 102,
    "S4_K": 134,
    "S5_K": 166,
    "S6_K": 198,
    "S8_K": 262,
}

_LIB: Optional[ctypes.CDLL] = None


def _load_native_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    pkg_dir = Path(__file__).resolve().parent
    so_path = pkg_dir / "libhy4_native.so"
    src_dir = pkg_dir / "native_src"
    cpp_path = src_dir / "hy4_native.cpp"
    if not so_path.is_file() or (cpp_path.is_file() and cpp_path.stat().st_mtime > so_path.stat().st_mtime):
        if not cpp_path.is_file():
            raise RuntimeError(f"Missing native accelerator source: {cpp_path}")
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            raise RuntimeError("C++ compiler (g++ or clang++) required to build libhy4_native.so")
        cmd = [
            compiler, "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-std=c++17",
            f"-I{src_dir}", str(cpp_path), "-o", str(so_path), "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.hy4_dequant_f32.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.hy4_dequant_f32.restype = ctypes.c_int
    lib.hy4_fwht64_rows.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64]
    lib.hy4_fwht64_rows.restype = None
    lib.hy4_fwht64_cols.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64]
    lib.hy4_fwht64_cols.restype = None
    lib.hy4_encode_sk.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p]
    lib.hy4_encode_sk.restype = ctypes.c_int
    lib.hy4_encode_q8_row.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    lib.hy4_encode_q8_row.restype = None
    lib.hy4_convert_experts_batch.argtypes = [
        ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32,
    ]
    lib.hy4_convert_experts_batch.restype = ctypes.c_int
    lib.hy4_pack_engram_fp8_to_pages.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p]
    lib.hy4_pack_engram_fp8_to_pages.restype = None
    _LIB = lib
    return lib


def expert_body_bytes(gu_code: str, dn_code: str, n_latent: int = 1536, n_inter: int = 1536) -> Tuple[int, int]:
    sb_gu = (2 * n_inter * n_latent) // QK_S  # 18,432
    sb_dn = (n_latent * n_inter) // QK_S      # 9,216
    dn_offset = n_inter * 2 + sb_gu * SUPERBLOCK_BYTES[gu_code]
    raw_total = dn_offset + sb_dn * SUPERBLOCK_BYTES[dn_code]
    aligned = ((raw_total + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
    return aligned, dn_offset


def _dequant_tensor(f, hdr: GGUFHeader, rec: TensorRecord, lib: ctypes.CDLL) -> np.ndarray:
    """Read and dequantize one GGUF tensor into contiguous float32 numpy array (C-order shape)."""
    f.seek(hdr.data_start + rec.offset)
    raw = np.frombuffer(f.read(rec.nbytes), dtype=np.uint8)
    out = np.empty(rec.n_elements, dtype=np.float32)
    rc = lib.hy4_dequant_f32(rec.type_id, raw.ctypes.data, out.ctypes.data, rec.n_elements)
    if rc != 0:
        raise RuntimeError(f"Failed to dequantize tensor {rec.name} (type={rec.type_name}/{rec.type_id}, rc={rc})")
    return out.reshape(rec.numpy_shape)


def _encode_sk_fast(arr: np.ndarray, code_name: str, lib: ctypes.CDLL) -> bytes:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    assert a.size % QK_S == 0
    n_sb = a.size // QK_S
    out = np.empty(n_sb * SUPERBLOCK_BYTES[code_name], dtype=np.uint8)
    rc = lib.hy4_encode_sk(a.ctypes.data, a.size, CODE_IDS[code_name], out.ctypes.data)
    if rc != 0:
        raise RuntimeError(f"hy4_encode_sk failed for {code_name} (rc={rc})")
    return out.tobytes()


def _encode_q8_row_fast(arr: np.ndarray, lib: ctypes.CDLL) -> bytes:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    cols = a.shape[-1]
    rows = a.size // cols
    out = np.empty(rows * 4 + rows * cols, dtype=np.uint8)
    lib.hy4_encode_q8_row(a.ctypes.data, rows, cols, out.ctypes.data)
    return out.tobytes()


def _encode_q8_tensor(arr: np.ndarray, lib: ctypes.CDLL) -> Tuple[bytes, str]:
    if arr.ndim == 2 and arr.shape[1] % QK_S == 0:
        return _encode_sk_fast(arr, "S8_K", lib), "S8_K"
    return _encode_q8_row_fast(arr, lib), "Q8_ROW"


def _encode_trunk_tensor(
    name: str,
    arr: np.ndarray,
    mla_code: str,
    dense0_code: str,
    dfly_code: str,
    lib: ctypes.CDLL,
) -> Tuple[bytes, str]:
    """Encode a Section 1 GPU Trunk tensor following Strata's exact format rules."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    if (
        a.ndim <= 1
        or "norm" in name
        or "bias" in name
        or "hc_" in name
        or "engram_gate" in name
        or "engram_kv_b" in name
        or "engram_hc_scale" in name
        or "engram_pre_gamma" in name
        or "intra_group_ape" in name
        or "learnable_sink" in name
        or "mlp.gate.weight" in name
        or "confidence_head" in name
        or "mtp_fusion.gate" in name
        or "unified_pre_gamma" in name
        or "unified_per_hc_scales" in name
    ):
        return a.tobytes(), "F32"

    if (
        "routed_expert_down_proj" in name
        or "routed_expert_up_proj" in name
        or "shared_experts." in name
        or "engram_layer." in name
        or name == "lm_head.weight"
        or name == "model.embed_tokens.weight"
    ):
        return _encode_q8_tensor(a, lib)

    if "dfly_layers." in name:
        if a.ndim == 2 and a.shape[1] % QK_S == 0:
            return _encode_sk_fast(a, dfly_code, lib), dfly_code
        return _encode_q8_tensor(a, lib)

    if "model.layers.0.mlp." in name:
        if a.ndim == 2 and a.shape[1] % QK_S == 0:
            return _encode_sk_fast(a, dense0_code, lib), dense0_code
        return _encode_q8_tensor(a, lib)

    if a.ndim == 2 and a.shape[1] % QK_S == 0:
        return _encode_sk_fast(a, mla_code, lib), mla_code
    return _encode_q8_tensor(a, lib)


# ---------------------------------------------------------------------------
# .strata v1.0 streaming binary writer
# ---------------------------------------------------------------------------

@dataclass
class _SectionEntry:
    file_offset: int
    byte_length: int
    sha256: bytes
    section_id: int
    flags: int = 0
    reserved: int = 0

    def pack(self) -> bytes:
        return struct.pack(
            SECTION_ENTRY_FMT,
            self.file_offset,
            self.byte_length,
            self.sha256,
            self.section_id,
            self.flags,
            self.reserved,
        )


class _StreamingSection:
    def __init__(self, writer: "_StrataWriter", section_id: int, offset: int, flags: int = 0):
        self.writer = writer
        self.section_id = section_id
        self.offset = offset
        self.flags = flags
        self.hasher = hashlib.sha256()
        self.length = 0

    def write(self, data: bytes | memoryview) -> int:
        rel = self.length
        mv = memoryview(data).cast("B")
        self.writer.f.write(mv)
        self.hasher.update(mv)
        self.length += mv.nbytes
        return rel

    def finish(self) -> _SectionEntry:
        ent = _SectionEntry(self.offset, self.length, self.hasher.digest(), self.section_id, self.flags)
        self.writer.sections[self.section_id] = ent
        return ent


class _StrataWriter:
    def __init__(self, path: Path, profile: int, engram_shard_sha256: bytes = b"\x00" * 32):
        self.path = Path(path)
        self.tmp_path = self.path.with_name(self.path.name + ".tmp")
        self.profile = profile
        self.engram_shard_sha256 = engram_shard_sha256
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.tmp_path, "wb", buffering=8 * 1024 * 1024)
        self.f.write(b"\x00" * PAGE_SIZE)
        self.sections: Dict[int, _SectionEntry] = {}

    def _pad_4k(self) -> int:
        pos = self.f.tell()
        rem = pos % PAGE_SIZE
        if rem:
            self.f.write(b"\x00" * (PAGE_SIZE - rem))
            pos = self.f.tell()
        return pos

    def write_section_bytes(self, section_id: int, data: bytes, flags: int = 0) -> _SectionEntry:
        off = self._pad_4k()
        h = hashlib.sha256(data).digest()
        self.f.write(data)
        ent = _SectionEntry(off, len(data), h, section_id, flags)
        self.sections[section_id] = ent
        return ent

    def begin_streaming_section(self, section_id: int, flags: int = 0) -> _StreamingSection:
        off = self._pad_4k()
        return _StreamingSection(self, section_id, off, flags)

    def write_manifest(self, manifest: Dict[str, Any]) -> _SectionEntry:
        raw = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
        comp = zstd.ZstdCompressor(level=6).compress(raw)
        return self.write_section_bytes(0, comp)

    def finalize(self) -> Path:
        self._pad_4k()
        frame = bytearray(PAGE_SIZE)
        frame[0:8] = MAGIC
        struct.pack_into("<IHH", frame, 8, 0, self.profile, NUM_SECTIONS)
        pos = 0x10
        empty_sha = hashlib.sha256(b"").digest()
        for sid in range(NUM_SECTIONS):
            ent = self.sections.get(sid, _SectionEntry(0, 0, empty_sha, sid, 0))
            frame[pos : pos + 64] = ent.pack()
            pos += 64
        frame[pos : pos + 32] = self.engram_shard_sha256
        self.f.seek(0)
        self.f.write(frame)
        self.f.flush()
        self.f.close()
        os.replace(self.tmp_path, self.path)
        return self.path

    def abort(self) -> None:
        try:
            self.f.close()
        except Exception:
            pass
        try:
            if self.tmp_path.exists():
                self.tmp_path.unlink()
        except Exception:
            pass


def _read_strata_header(path: Path) -> Tuple[int, List[_SectionEntry], bytes]:
    with open(path, "rb") as f:
        frame = f.read(PAGE_SIZE)
    if len(frame) < PAGE_SIZE or frame[:8] != MAGIC:
        raise ValueError(f"{path} is not a valid .strata v1.0 file")
    _, profile, num_sec = struct.unpack_from("<IHH", frame, 8)
    assert num_sec == NUM_SECTIONS
    secs: List[_SectionEntry] = []
    pos = 0x10
    for _ in range(NUM_SECTIONS):
        fo, bl, h, sid, fl, res = struct.unpack_from(SECTION_ENTRY_FMT, frame, pos)
        secs.append(_SectionEntry(fo, bl, h, sid, fl, res))
        pos += 64
    engram_sha = bytes(frame[pos : pos + 32])
    return profile, secs, engram_sha


# ---------------------------------------------------------------------------
# Metadata & tokenizer builders from GGUF
# ---------------------------------------------------------------------------

def build_engram_meta_from_gguf(full_meta: Dict[str, Any]) -> Dict[str, Any]:
    ple_layers = [int(x) for x in full_meta["hy_v4_flash.ple.layers"]]
    n_gram = int(full_meta["hy_v4_flash.ple.ngram_size"])
    n_head = int(full_meta["hy_v4_flash.ple.heads_per_ngram"])
    head_dim = int(full_meta["hy_v4_flash.embedding_length_per_layer_input"])
    assert head_dim == ENGRAM_ROW_DIM
    offsets = [int(x) for x in full_meta["hy_v4_flash.ple.head_offsets"]]
    primes = [int(x) for x in full_meta["hy_v4_flash.ple.head_vocab_sizes"]]
    mults = [int(x) for x in full_meta["hy_v4_flash.ple.layer_multipliers"]]
    pad_id = int(full_meta.get("hy_v4_flash.engram.pad_token_id", 120002))
    token_map = [int(x) for x in full_meta["hy_v4_flash.engram.token_map"]]
    total_rows = int(offsets[-1] + primes[-1])
    n_cols = (n_gram - 1) * n_head
    mod_rows = [sum(primes[m * n_cols : (m + 1) * n_cols]) for m in range(len(ple_layers))]
    compressed = max(token_map) + 1 if token_map else 0
    return {
        "model_type": "hy_v4_flash",
        "format": "Q8_INT8_SCALE_F32",
        "row_dim": ENGRAM_ROW_DIM,
        "row_bytes": ENGRAM_ROW_BYTES,
        "rows_per_4k_page": ROWS_PER_4K_PAGE,
        "total_rows": total_rows,
        "total_pages": (total_rows + ROWS_PER_4K_PAGE - 1) // ROWS_PER_4K_PAGE,
        "ple_layers": ple_layers,
        "ple_ngram_size": n_gram,
        "ple_heads_per_ngram": n_head,
        "ple_head_dim": head_dim,
        "ple_layer_multipliers": mults,
        "ple_head_offsets": offsets,
        "ple_head_vocab_sizes": primes,
        "module_row_counts": mod_rows,
        "engram_pad_id": pad_id,
        "compressed_vocab_size": compressed,
        "engram_token_map": token_map,
    }


def build_hy4_config_from_gguf(full_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Reconstruct exact config dict expected by strata-hy4's hy4_manifest.h parse_manifest()."""
    n_layers = int(full_meta["hy_v4_flash.block_count"])
    swa_pat = [bool(x) for x in full_meta["hy_v4_flash.attention.sliding_window_pattern"]]
    heads_list = [int(x) for x in full_meta["hy_v4_flash.attention.head_count"]]
    heads_sparse = next((h for h, s in zip(heads_list, swa_pat) if not s), 32)
    heads_swa = next((h for h, s in zip(heads_list, swa_pat) if s), 64)
    layer_types = ["sliding_attention" if s else "deepseek_sparse_attention" for s in swa_pat]
    qk_rope = int(full_meta["hy_v4_flash.rope.dimension_count"])
    qk_head = int(full_meta["hy_v4_flash.attention.key_length_mla"])
    qk_nope = qk_head - qk_rope
    v_head = int(full_meta["hy_v4_flash.attention.value_length_mla"])
    swiglu_raw = full_meta.get("hy_v4_flash.swiglu_clamp_exp", [10.0])
    swiglu_limit = float(swiglu_raw[0]) if isinstance(swiglu_raw, list) and swiglu_raw else float(swiglu_raw or 10.0)
    bos = int(full_meta.get("tokenizer.ggml.bos_token_id", 120000))
    eos = int(full_meta.get("tokenizer.ggml.eos_token_id", 120025))
    pad = int(full_meta.get("tokenizer.ggml.padding_token_id", 120002))

    return {
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        "image_token_id": 120120,
        "image_start_token_id": 120118,
        "image_end_token_id": 120119,
        "image_newline_token_id": 120121,
        "spatial_merge_size": 2,
        "text_config": {
            "architectures": ["HYV4FlashForCausalLM"],
            "model_type": "hy_v4_flash",
            "num_hidden_layers": n_layers,
            "hidden_size": int(full_meta["hy_v4_flash.embedding_length"]),
            "hc_mult": int(full_meta["hy_v4_flash.hyper_connection.count"]),
            "hc_eps": float(full_meta["hy_v4_flash.hyper_connection.epsilon"]),
            "hc_magnitude": float(full_meta["hy_v4_flash.hyper_connection.magnitude"]),
            "vocab_size": int(full_meta["hy_v4_flash.vocab_size"]),
            "rms_norm_eps": float(full_meta["hy_v4_flash.attention.layer_norm_rms_epsilon"]),
            "q_lora_rank": int(full_meta["hy_v4_flash.attention.q_lora_rank"]),
            "kv_lora_rank": int(full_meta["hy_v4_flash.attention.kv_lora_rank"]),
            "qk_nope_head_dim": qk_nope,
            "qk_rope_head_dim": qk_rope,
            "qk_head_dim": qk_head,
            "v_head_dim": v_head,
            "sliding_window": int(full_meta["hy_v4_flash.attention.sliding_window"]),
            "compressed_indexer_compress_ratio": int(full_meta["hy_v4_flash.attention.indexer.kpool"]),
            "index_topk": int(full_meta["hy_v4_flash.attention.indexer.top_k"]),
            "compressed_indexer_num_attention_heads": int(full_meta["hy_v4_flash.attention.indexer.head_count"]),
            "compressed_indexer_head_dim": int(full_meta["hy_v4_flash.attention.indexer.key_length"]),
            "swiglu_limit": swiglu_limit,
            "routed_scaling_factor": float(full_meta["hy_v4_flash.expert_weights_scale"]),
            "n_routed_experts": int(full_meta["hy_v4_flash.expert_count"]),
            "num_experts_per_tok": int(full_meta["hy_v4_flash.expert_used_count"]),
            "num_attention_heads": heads_sparse,
            "swa_num_attention_heads": heads_swa,
            "bos_token_id": bos,
            "eos_token_id": eos,
            "pad_token_id": pad,
            "max_position_embeddings": int(full_meta.get("hy_v4_flash.context_length", 1048576)),
            "intermediate_size": int(full_meta["hy_v4_flash.feed_forward_length"]),
            "moe_intermediate_size": int(full_meta["hy_v4_flash.expert_feed_forward_length"]),
            "layer_types": layer_types,
            "rope_parameters": {
                "deepseek_sparse_attention": {
                    "rope_theta": float(full_meta["hy_v4_flash.rope.freq_base"]),
                },
                "sliding_attention": {
                    "rope_theta": float(full_meta["hy_v4_flash.rope.freq_base_swa"]),
                },
            },
        },
    }


def export_hy4_tokenizer_from_gguf(full_meta: Dict[str, Any], out_dir: Path) -> Tuple[Path, str]:
    """Build Strata's serve tokenizer directory directly from GGUF embedded tokenizer metadata."""
    tokens = full_meta["tokenizer.ggml.tokens"]
    merges = full_meta["tokenizer.ggml.merges"]
    types = full_meta.get("tokenizer.ggml.token_type") or [1] * len(tokens)
    chat_template = str(full_meta.get("tokenizer.chat_template") or "")
    bos = int(full_meta.get("tokenizer.ggml.bos_token_id", 120000))
    eos = int(full_meta.get("tokenizer.ggml.eos_token_id", 120025))
    pad = int(full_meta.get("tokenizer.ggml.padding_token_id", 120002))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab = {t: i for i, t in enumerate(tokens)}
    (out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (out_dir / "merges.txt").write_text("\n".join(str(m) for m in merges), encoding="utf-8")
    (out_dir / "token_type.json").write_text(json.dumps([int(x) for x in types]), encoding="utf-8")
    cfg = {
        "model": "gpt2",
        "pre": "deepseek3",
        "vocab_size": len(tokens),
        "n_merges": len(merges),
        "special_ids": {"bos": bos, "eos": eos, "pad": pad},
        "add_bos_token": False,
        "source": "Hy4-Flash GGUF embedded tokenizer (converted by gguf2strata)",
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "chat_template.jinja").write_text(chat_template, encoding="utf-8", newline="\n")
    return out_dir, chat_template


# ---------------------------------------------------------------------------
# 1. Engram Shard Packer (00002-of-00002.gguf -> Hy4-Flash-Engram-Q8.strata)
# ---------------------------------------------------------------------------

def pack_hy4_engram(
    engram_meta: Dict[str, Any],
    shard2_path: Path,
    out_path: Path,
    *,
    overwrite: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Tuple[Path, bytes]:
    """Convert GGUF shard-2 per_layer_token_embd.weight -> Hy4-Flash-Engram-Q8.strata (profile 2)."""
    out_path = Path(out_path)
    expected_pages = int(engram_meta["total_pages"])
    expected_min_size = expected_pages * PAGE_SIZE

    if out_path.is_file() and not overwrite and out_path.stat().st_size >= expected_min_size:
        try:
            prof, secs, _ = _read_strata_header(out_path)
            if prof == PROFILE_ENGRAM_SHARD and secs[4].byte_length == expected_pages * PAGE_SIZE:
                if progress_cb:
                    progress_cb(
                        f"Reusing existing valid Engram shard -> {out_path} "
                        f"(sec4_sha={secs[4].sha256.hex()[:16]}...)"
                    )
                return out_path, secs[4].sha256
        except Exception:
            pass

    lib = _load_native_lib()
    h2 = read_gguf_header(shard2_path)
    rec = h2.by_name.get("per_layer_token_embd.weight")
    if rec is None:
        raise ValueError(f"{shard2_path.name} does not contain per_layer_token_embd.weight")
    total_rows = int(engram_meta["total_rows"])
    if rec.dims[0] != ENGRAM_ROW_DIM or rec.dims[1] != total_rows:
        raise ValueError(
            f"Engram tensor shape {rec.dims} does not match expected ({ENGRAM_ROW_DIM}, {total_rows})"
        )

    t0 = time.time()
    if progress_cb:
        progress_cb(
            f"Packing Engram-Q8 shard ({total_rows:,} rows, {rec.type_name} -> 4K-paged INT8+F32) -> {out_path} ..."
        )

    writer = _StrataWriter(out_path, profile=PROFILE_ENGRAM_SHARD)
    try:
        writer.write_manifest(engram_meta)
        sec = writer.begin_streaming_section(section_id=4)

        # Stream in 400,000-row chunks (exact multiple of 40 rows/page = 10,000 pages = 40.96 MB)
        chunk_rows = 400_000
        out_buf = np.empty((chunk_rows // ROWS_PER_4K_PAGE) * PAGE_SIZE, dtype=np.uint8)
        rows_done = 0
        last_log = t0

        with open(shard2_path, "rb") as f:
            f.seek(h2.data_start + rec.offset)
            while rows_done < total_rows:
                take = min(chunk_rows, total_rows - rows_done)
                n_pages = (take + ROWS_PER_4K_PAGE - 1) // ROWS_PER_4K_PAGE
                if rec.type_id == 43:  # F8_E4M3 (1 byte/elem)
                    raw_bytes = f.read(take * ENGRAM_ROW_DIM)
                    if len(raw_bytes) != take * ENGRAM_ROW_DIM:
                        raise EOFError(f"Short read on {shard2_path} at row {rows_done}")
                    src_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                    lib.hy4_pack_engram_fp8_to_pages(src_arr.ctypes.data, take, out_buf.ctypes.data)
                else:
                    # Generic GGML type fallback: dequant chunk -> f32 -> quantize_engram_rows
                    row_bytes_in = rec.nbytes // total_rows
                    raw_bytes = f.read(take * row_bytes_in)
                    src_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                    f32 = np.empty(take * ENGRAM_ROW_DIM, dtype=np.float32)
                    rc = lib.hy4_dequant_f32(rec.type_id, src_arr.ctypes.data, f32.ctypes.data, take * ENGRAM_ROW_DIM)
                    if rc != 0:
                        raise RuntimeError(f"Failed dequantizing engram type {rec.type_name}")
                    f32_2d = f32.reshape(take, ENGRAM_ROW_DIM)
                    amax = np.max(np.abs(f32_2d), axis=1, keepdims=True)
                    sc = np.maximum(amax / 127.0, 1e-12).astype(np.float32)
                    qi = np.clip(np.rint(f32_2d / sc), -127, 127).astype(np.int8)
                    packed = np.empty((take, ENGRAM_ROW_BYTES), dtype=np.uint8)
                    packed[:, :4] = sc.view(np.uint8)
                    packed[:, 4:] = qi.view(np.uint8)
                    pages_view = out_buf[: n_pages * PAGE_SIZE].reshape(n_pages, PAGE_SIZE)
                    pages_view.fill(0)
                    full_p = take // ROWS_PER_4K_PAGE
                    if full_p:
                        pages_view[:full_p, : ROWS_PER_4K_PAGE * ENGRAM_ROW_BYTES] = packed[
                            : full_p * ROWS_PER_4K_PAGE
                        ].reshape(full_p, -1)
                    rem_r = take - full_p * ROWS_PER_4K_PAGE
                    if rem_r:
                        pages_view[full_p, : rem_r * ENGRAM_ROW_BYTES] = packed[full_p * ROWS_PER_4K_PAGE :].reshape(-1)

                sec.write(memoryview(out_buf)[: n_pages * PAGE_SIZE])
                rows_done += take
                now = time.time()
                if progress_cb and (rows_done == total_rows or now - last_log >= 8.0):
                    dt = max(now - t0, 1e-3)
                    gb = sec.length / 1e9
                    pct = 100.0 * rows_done / total_rows
                    progress_cb(f"  Engram-Q8: {pct:5.1f}% ({gb:.2f} GB, {gb/dt:.2f} GB/s)")
                    last_log = now

        ent = sec.finish()
        writer.finalize()
    except Exception:
        writer.abort()
        raise

    if progress_cb:
        dt = time.time() - t0
        progress_cb(
            f"Engram-Q8 DONE in {dt:.1f}s -> {out_path.stat().st_size/1e9:.2f} GB "
            f"(sec4_sha={ent.sha256.hex()[:16]}...)"
        )
    return out_path, ent.sha256


# ---------------------------------------------------------------------------
# 2. Vision Shard Packer (mmproj-*.gguf -> Hy4-Flash-Vision.strata)
# ---------------------------------------------------------------------------

def _map_vision_name(gname: str) -> str:
    fixed = {
        "v.patch_embd.weight": "vit.embeddings.patch_embedding.weight",
        "v.patch_embd.bias": "vit.embeddings.patch_embedding.bias",
        "v.position_embd.weight": "vit.embeddings.position_embedding.weight",
        "mm.pre_norm.weight": "vit.perceive.norm.weight",
        "mm.0.weight": "vit.perceive.proj.0.weight",
        "mm.0.bias": "vit.perceive.proj.0.bias",
        "mm.2.weight": "vit.perceive.proj.2.weight",
        "mm.2.bias": "vit.perceive.proj.2.bias",
        "v.image_newline": "vit.perceive.image_newline",
    }
    if gname in fixed:
        return fixed[gname]
    if gname.startswith("v.blk."):
        parts = gname.split(".")
        idx = parts[2]
        rest = ".".join(parts[3:])
        sub = {
            "ln1.weight": "input_layernorm.weight",
            "ln1.bias": "input_layernorm.bias",
            "ln2.weight": "post_attention_layernorm.weight",
            "ln2.bias": "post_attention_layernorm.bias",
            "attn_q.weight": "self_attn.q_proj.weight",
            "attn_q.bias": "self_attn.q_proj.bias",
            "attn_k.weight": "self_attn.k_proj.weight",
            "attn_k.bias": "self_attn.k_proj.bias",
            "attn_v.weight": "self_attn.v_proj.weight",
            "attn_v.bias": "self_attn.v_proj.bias",
            "attn_out.weight": "self_attn.o_proj.weight",
            "attn_out.bias": "self_attn.o_proj.bias",
            "ffn_up.weight": "mlp.dense_h_to_4h.weight",
            "ffn_up.bias": "mlp.dense_h_to_4h.bias",
            "ffn_down.weight": "mlp.dense_4h_to_h.weight",
            "ffn_down.bias": "mlp.dense_4h_to_h.bias",
        }
        if rest in sub:
            return f"vit.layers.{idx}.{sub[rest]}"
    raise ValueError(f"Unmapped Hy4 vision GGUF tensor: {gname}")


def pack_hy4_vision(
    mmproj_path: Path,
    out_path: Path,
    *,
    overwrite: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """Convert Hy4-Flash mmproj GGUF -> Hy4-Flash-Vision.strata (profile 3, 441 tensors)."""
    out_path = Path(out_path)
    if out_path.is_file() and not overwrite:
        try:
            prof, _, _ = _read_strata_header(out_path)
            if prof == PROFILE_VISION_SHARD:
                if progress_cb:
                    progress_cb(f"Reusing existing valid Vision shard -> {out_path}")
                return out_path
        except Exception:
            pass

    t0 = time.time()
    lib = _load_native_lib()
    hm = read_gguf_header(mmproj_path)
    m = hm.metadata
    hidden = int(m.get("clip.vision.embedding_length", 1152))
    heads = int(m.get("clip.vision.attention.head_count", 16))
    ffn = int(m.get("clip.vision.feed_forward_length", 4304))
    layers = int(m.get("clip.vision.block_count", 27))
    patch = int(m.get("clip.vision.patch_size", 16))
    merge = int(m.get("clip.vision.spatial_merge_size", 2))
    out_hidden = int(m.get("clip.vision.projection_dim", 3072))
    max_image_size = int(m.get("clip.vision.image_size", 2048))
    eps = float(m.get("clip.vision.attention.layer_norm_epsilon", 1e-5))
    pos_grid_n = (max_image_size // patch) ** 2

    if progress_cb:
        progress_cb(f"Packing Vision shard ({hm.n_tensors} tensors) -> {out_path} ...")

    mapped: List[Tuple[str, TensorRecord]] = sorted(
        [(_map_vision_name(rec.name), rec) for rec in hm.tensors],
        key=lambda kv: kv[0],
    )
    tensor_index: List[Dict[str, Any]] = []
    blobs = bytearray()

    with open(mmproj_path, "rb") as f:
        for hname, rec in mapped:
            arr = _dequant_tensor(f, hm, rec, lib)
            # hy4_vision.hip.h skips row 0 (dummy CLS token) of position_embedding.weight
            if hname == "vit.embeddings.position_embedding.weight" and arr.shape == (pos_grid_n, hidden):
                arr = np.concatenate([np.zeros((1, hidden), dtype=np.float32), arr], axis=0)

            if arr.ndim == 1 or "norm" in hname or "bias" in hname or "newline" in hname:
                out_arr = np.ascontiguousarray(arr, dtype=np.float32)
                dt_str = "F32"
            else:
                out_arr = np.ascontiguousarray(arr, dtype=np.float16)
                dt_str = "F16"

            rem = len(blobs) % 64
            if rem:
                blobs.extend(b"\x00" * (64 - rem))
            off = len(blobs)
            raw = out_arr.tobytes()
            blobs.extend(raw)
            tensor_index.append({
                "name": hname,
                "dtype": dt_str,
                "shape": list(out_arr.shape),
                "offset": off,
                "bytes": len(raw),
            })

    manifest = {
        "model_type": "hy_v4_flash_vision",
        "vision_config": {
            "hidden_size": hidden,
            "num_attention_heads": heads,
            "intermediate_size": ffn,
            "num_hidden_layers": layers,
            "patch_size": patch,
            "spatial_merge_size": merge,
            "out_hidden_size": out_hidden,
            "max_image_size": max_image_size,
            "rms_norm_eps": eps,
            "projector_type": "rmsnorm_mlp_adapter",
            "hidden_act": "gelu",
        },
        "spatial_merge_size": merge,
        "image_token_id": 120120,
        "image_start_token_id": 120118,
        "image_end_token_id": 120119,
        "image_newline_token_id": 120121,
        "tensors": tensor_index,
    }

    writer = _StrataWriter(out_path, profile=PROFILE_VISION_SHARD)
    try:
        writer.write_manifest(manifest)
        writer.write_section_bytes(1, bytes(blobs))
        writer.finalize()
    except Exception:
        writer.abort()
        raise

    if progress_cb:
        progress_cb(
            f"Vision shard DONE in {time.time()-t0:.1f}s -> {out_path.stat().st_size/1e9:.3f} GB "
            f"({len(tensor_index)} tensors)"
        )
    return out_path


# ---------------------------------------------------------------------------
# 3. Section 2 Hot-Engram Seed + Section 5 SelfCheck
# ---------------------------------------------------------------------------

def _build_section2_hot_engram_seed(
    engram_path: Path,
    engram_meta: Dict[str, Any],
    engram_sec4_sha: bytes,
    rows_per_module: int = 131_072,
) -> bytes:
    """Build exact 64 MiB Section 2 Hot-Engram Seed (524,288 rows x 100 B + 12 B sorted index)."""
    _, secs, _ = _read_strata_header(engram_path)
    sec4_off = secs[4].file_offset

    offsets = engram_meta["ple_head_offsets"]
    primes = engram_meta["ple_head_vocab_sizes"]
    n_mod = len(engram_meta["ple_layers"])
    n_cols = (int(engram_meta["ple_ngram_size"]) - 1) * int(engram_meta["ple_heads_per_ngram"])

    selected_ids: List[int] = []
    for m in range(n_mod):
        mod_start = int(offsets[m * n_cols])
        mod_end = int(offsets[m * n_cols + n_cols - 1] + primes[m * n_cols + n_cols - 1])
        count = min(rows_per_module, mod_end - mod_start)
        selected_ids.extend(range(mod_start, mod_start + count))
    selected_ids = sorted(set(selected_ids))
    n_rows = len(selected_ids)

    payload = np.empty((n_rows, ENGRAM_ROW_BYTES), dtype=np.uint8)
    with open(engram_path, "rb") as f:
        # Read contiguous runs of pages per module for fast sequential I/O
        slot = 0
        idx = 0
        while idx < n_rows:
            r0 = selected_ids[idx]
            end = idx + 1
            while end < n_rows and selected_ids[end] == selected_ids[end - 1] + 1 and (end - idx) < 40_000:
                end += 1
            r_last = selected_ids[end - 1]
            p0 = r0 // ROWS_PER_4K_PAGE
            p1 = r_last // ROWS_PER_4K_PAGE
            f.seek(sec4_off + p0 * PAGE_SIZE)
            raw_pages = np.frombuffer(f.read((p1 - p0 + 1) * PAGE_SIZE), dtype=np.uint8).reshape(-1, PAGE_SIZE)
            for rid in range(r0, r_last + 1):
                pi = rid // ROWS_PER_4K_PAGE - p0
                in_p = rid % ROWS_PER_4K_PAGE
                o = in_p * ENGRAM_ROW_BYTES
                payload[slot] = raw_pages[pi, o : o + ENGRAM_ROW_BYTES]
                slot += 1
            idx = end

    sec2_size = 64 * 1024 * 1024
    buf = bytearray(sec2_size)
    struct.pack_into("<4sIII32s", buf, 0, b"ENGR", 8, n_rows, ENGRAM_ROW_BYTES, engram_sec4_sha)
    idx_off = 64
    idx_arr = np.empty(n_rows, dtype=np.dtype([("rid", "<u8"), ("slot", "<u4")]))
    idx_arr["rid"] = np.asarray(selected_ids, dtype=np.uint64)
    idx_arr["slot"] = np.arange(n_rows, dtype=np.uint32)
    idx_bytes = idx_arr.tobytes()
    buf[idx_off : idx_off + len(idx_bytes)] = idx_bytes
    data_off = ((idx_off + len(idx_bytes) + 63) // 64) * 64
    raw_pl = payload.tobytes()
    assert data_off + len(raw_pl) <= sec2_size
    buf[data_off : data_off + len(raw_pl)] = raw_pl
    return bytes(buf)


def _decode_sk_np(raw: bytes, code_name: str) -> np.ndarray:
    sb_b = SUPERBLOCK_BYTES[code_name]
    buf = np.frombuffer(raw, dtype=np.uint8)
    n_sb = buf.size // sb_b
    blocks = buf.reshape(n_sb, sb_b)
    D = np.ascontiguousarray(blocks[:, :2]).view(np.float16).reshape(n_sb).astype(np.float32)
    u = blocks[:, 2:6].astype(np.float32)
    eff = (D[:, None] * (u / 255.0))[:, :, None]
    pl = blocks[:, 6:]
    if code_name == "S8_K":
        q = pl.view(np.int8).astype(np.float32).reshape(n_sb, 4, 64)
        return (q * eff).reshape(n_sb * QK_S)
    bits = int(code_name[1])
    half = ((1 << bits) - 1) / 2.0
    if bits == 2:
        q = np.stack([(pl >> (2 * j)) & 0x03 for j in range(4)], axis=2).reshape(n_sb, QK_S)
    elif bits == 3:
        p_lo, p_hi = pl[:, :64], pl[:, 64:]
        lo = np.stack([(p_lo >> (2 * j)) & 0x03 for j in range(4)], axis=2).reshape(n_sb, QK_S)
        hi = np.stack([(p_hi >> j) & 0x01 for j in range(8)], axis=2).reshape(n_sb, QK_S)
        q = lo | (hi << 2)
    elif bits == 4:
        q = np.stack([pl & 0x0F, (pl >> 4) & 0x0F], axis=2).reshape(n_sb, QK_S)
    elif bits == 5:
        p_lo, p_hi = pl[:, :128], pl[:, 128:]
        lo = np.stack([p_lo & 0x0F, (p_lo >> 4) & 0x0F], axis=2).reshape(n_sb, QK_S)
        hi = np.stack([(p_hi >> j) & 0x01 for j in range(8)], axis=2).reshape(n_sb, QK_S)
        q = lo | (hi << 4)
    elif bits == 6:
        p_lo, p_hi = pl[:, :128], pl[:, 128:]
        lo = np.stack([p_lo & 0x0F, (p_lo >> 4) & 0x0F], axis=2).reshape(n_sb, QK_S)
        hi = np.stack([(p_hi >> (2 * j)) & 0x03 for j in range(4)], axis=2).reshape(n_sb, QK_S)
        q = lo | (hi << 4)
    else:
        raise ValueError(code_name)
    return ((q.astype(np.float32) - half).reshape(n_sb, 4, 64) * eff).reshape(n_sb * QK_S)


def _dot_sk_q8_1(enc: bytes, code_name: str, x: np.ndarray) -> float:
    w = _decode_sk_np(enc, code_name)
    n_g = x.size // 64
    xg = x.reshape(n_g, 64)
    d = np.max(np.abs(xg), axis=1, keepdims=True) / 127.0
    inv = np.where(d > 0.0, 1.0 / d, 0.0)
    xq = np.clip(np.rint(xg * inv), -127, 127).astype(np.float32) * d
    return float(np.sum(w * xq.reshape(-1), dtype=np.float64))


def _pack_selfcheck_section(code_names: List[str], lib: ctypes.CDLL, seed: int = 20261118) -> bytes:
    rng = np.random.default_rng(seed)
    records = []
    blob = bytearray()
    for cname in sorted(set(code_names)):
        w = (rng.standard_normal(1536) * 0.05).astype(np.float32)
        x = rng.standard_normal(1536).astype(np.float32)
        x_h = x.copy()
        lib.hy4_fwht64_rows(x_h.ctypes.data, 1, 1536)
        enc = _encode_sk_fast(w, cname, lib)
        dec = _decode_sk_np(enc, cname)
        dot_q = _dot_sk_q8_1(enc, cname, x)
        dot_qh = _dot_sk_q8_1(enc, cname, x_h)
        enc_off = len(blob)
        blob.extend(enc)
        x_off = len(blob)
        blob.extend(x.tobytes())
        dec_off = len(blob)
        blob.extend(dec.astype(np.float16).tobytes())
        records.append({
            "code": cname,
            "code_id": CODE_IDS[cname],
            "sb_bytes": SUPERBLOCK_BYTES[cname],
            "n_elems": 1536,
            "enc_offset": enc_off,
            "enc_bytes": len(enc),
            "x_offset": x_off,
            "dec_f16_offset": dec_off,
            "dot_q8_1": dot_q,
            "dot_q8_1_hadamard": dot_qh,
        })
    hdr_json = json.dumps({"version": 1, "seed": seed, "records": records}).encode("utf-8")
    return struct.pack("<I", len(hdr_json)) + hdr_json + bytes(blob)


# ---------------------------------------------------------------------------
# 4. Main Model Packer (00001-of-00002.gguf + dfly2 -> <name>.strata)
# ---------------------------------------------------------------------------

def _pick_expert_code(ggml_type_name: str, mode: str) -> str:
    m = mode.strip().lower()
    if m in ("s2", "s2_k"):
        return "S2_K"
    if m in ("s3", "s3_k"):
        return "S3_K"
    if m in ("s4", "s4_k"):
        return "S4_K"
    if m in ("s5", "s5_k"):
        return "S5_K"
    if m in ("s6", "s6_k"):
        return "S6_K"
    if m in ("s8", "s8_k"):
        return "S8_K"
    # auto: match source quant tier without losing precision
    t = ggml_type_name.upper()
    if t.startswith(("IQ2", "Q2", "IQ1", "TQ")):
        return "S2_K"
    if t.startswith(("IQ3", "Q3")):
        return "S3_K"
    return "S4_K"


def pack_hy4_model(
    shard1_path: Path,
    full_meta: Dict[str, Any],
    engram_path: Path,
    engram_meta: Dict[str, Any],
    engram_sec4_sha: bytes,
    out_path: Path,
    *,
    dfly2_path: Optional[Path] = None,
    expert_code: str = "auto",
    mla_code: str = "S5_K",
    dense0_code: str = "S6_K",
    dfly_code: str = "S4_K",
    chat_template: str = "",
    overwrite: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """Convert Hy4-Flash GGUF shard 1 (+ optional DFly2 GGUF) -> main .strata v1.0 file (profile 0)."""
    out_path = Path(out_path)
    if out_path.is_file() and not overwrite:
        try:
            prof, _, esha = _read_strata_header(out_path)
            if prof == PROFILE_TIERED and esha == engram_sec4_sha:
                if progress_cb:
                    progress_cb(f"Reusing existing valid Hy4 model -> {out_path}")
                return out_path
        except Exception:
            pass

    t0 = time.time()
    lib = _load_native_lib()
    h1 = read_gguf_header(shard1_path)
    cfg = build_hy4_config_from_gguf(full_meta)
    tc = cfg["text_config"]
    n_layers = int(tc["num_hidden_layers"])
    n_experts = int(tc["n_routed_experts"])
    n_moe_layers = n_layers - 1

    if progress_cb:
        progress_cb(
            f"Building {out_path.name} (trunk={mla_code}/{dense0_code}, experts={expert_code}, "
            f"dfly2={'yes' if dfly2_path else 'no'}) ..."
        )

    writer = _StrataWriter(out_path, profile=PROFILE_TIERED, engram_shard_sha256=engram_sec4_sha)
    try:
        # ---- Section 1: GPU Trunk Arena (embed_tokens FIRST so host-mapped shift works cleanly!) ----
        sec1 = writer.begin_streaming_section(section_id=1)
        trunk_index: List[Dict[str, Any]] = []

        def emit_trunk(hname: str, arr: np.ndarray) -> None:
            raw, fmt = _encode_trunk_tensor(hname, arr, mla_code, dense0_code, dfly_code, lib)
            rem = sec1.length % 64
            if rem:
                sec1.write(b"\x00" * (64 - rem))
            off = sec1.write(raw)
            trunk_index.append({
                "name": hname,
                "format": fmt,
                "shape": list(arr.shape),
                "offset": off,
                "bytes": len(raw),
            })

        with open(shard1_path, "rb") as f1:
            def load1(gname: str) -> np.ndarray:
                rec = h1.by_name.get(gname)
                if rec is None:
                    raise KeyError(f"Missing expected tensor '{gname}' in {shard1_path.name}")
                return _dequant_tensor(f1, h1, rec, lib)

            # 0. Embedding FIRST (required at offset 0 for strata-hy4's host-mapped embed optimization)
            emit_trunk("model.embed_tokens.weight", load1("token_embd.weight"))

            # 1. Layers 0..41 non-expert trunk tensors
            engram_set = set(engram_meta["ple_layers"])
            for il in range(n_layers):
                p = f"model.layers.{il}"
                bp = f"blk.{il}"

                emit_trunk(f"{p}.input_layernorm.weight", load1(f"{bp}.attn_norm.weight"))
                emit_trunk(f"{p}.post_attention_layernorm.weight", load1(f"{bp}.ffn_norm.weight"))

                # iHC attention & MLP
                emit_trunk(f"{p}.hc_attn_layer.hc_pre.hc_fn", load1(f"{bp}.hc_attn_fn.weight"))
                emit_trunk(f"{p}.hc_attn_layer.hc_pre.hc_scale", load1(f"{bp}.hc_attn_scale.weight"))
                emit_trunk(f"{p}.hc_attn_layer.hc_pre.hc_base", load1(f"{bp}.hc_attn_base.weight"))
                emit_trunk(f"{p}.hc_mlp_layer.hc_pre.hc_fn", load1(f"{bp}.hc_ffn_fn.weight"))
                emit_trunk(f"{p}.hc_mlp_layer.hc_pre.hc_scale", load1(f"{bp}.hc_ffn_scale.weight"))
                emit_trunk(f"{p}.hc_mlp_layer.hc_pre.hc_base", load1(f"{bp}.hc_ffn_base.weight"))

                # MLA self-attention
                emit_trunk(f"{p}.self_attn.q_a_proj.weight", load1(f"{bp}.attn_q_a.weight"))
                emit_trunk(f"{p}.self_attn.q_a_layernorm.weight", load1(f"{bp}.attn_q_a_norm.weight"))
                emit_trunk(f"{p}.self_attn.q_b_proj.weight", load1(f"{bp}.attn_q_b.weight"))
                emit_trunk(f"{p}.self_attn.kv_a_proj_with_mqa.weight", load1(f"{bp}.attn_kv_a_mqa.weight"))
                emit_trunk(f"{p}.self_attn.kv_a_layernorm.weight", load1(f"{bp}.attn_kv_a_norm.weight"))

                # Recombine GGUF split attn_k_b (H, 512, 192) + attn_v_b (H, 256, 512) -> HF kv_b_proj (H*448, 512)
                kb = load1(f"{bp}.attn_k_b.weight")  # (H, 512, 192)
                vb = load1(f"{bp}.attn_v_b.weight")  # (H, 256, 512)
                kv_b = np.concatenate([kb.transpose(0, 2, 1), vb], axis=1).reshape(-1, kb.shape[1])
                emit_trunk(f"{p}.self_attn.kv_b_proj.weight", kv_b)

                emit_trunk(f"{p}.self_attn.o_proj.weight", load1(f"{bp}.attn_output.weight"))
                emit_trunk(f"{p}.self_attn.linear_gate.weight", load1(f"{bp}.attn_gate.weight"))
                emit_trunk(f"{p}.self_attn.learnable_sink_param", load1(f"{bp}.attn_sinks.weight"))
                emit_trunk(f"{p}.self_attn.post_proj_norm.weight", load1(f"{bp}.post_attention_norm.weight"))

                # Compressed Indexer (sparse layers)
                if f"{bp}.indexer.attn_k.weight" in h1.by_name:
                    ci = f"{p}.self_attn.compressed_indexer"
                    emit_trunk(f"{ci}.query_projection.weight", load1(f"{bp}.indexer.attn_q_b.weight"))
                    emit_trunk(f"{ci}.token_key_projection.weight", load1(f"{bp}.indexer.attn_k.weight"))
                    emit_trunk(f"{ci}.token_key_norm.weight", load1(f"{bp}.indexer.k_norm.weight"))
                    emit_trunk(f"{ci}.key_value_projection.weight", load1(f"{bp}.indexer_compressor_value.weight"))
                    emit_trunk(f"{ci}.key_gate_projection.weight", load1(f"{bp}.indexer_compressor_gate.weight"))
                    emit_trunk(f"{ci}.intra_group_ape", load1(f"{bp}.indexer_compressor_ape.weight"))
                    emit_trunk(f"{ci}.key_norm.weight", load1(f"{bp}.indexer_compressor_norm.weight"))
                    emit_trunk(f"{ci}.head_weight_projection.weight", load1(f"{bp}.indexer.proj.weight"))

                # Engram layer weights (layers 1, 11, 21, 31)
                if il in engram_set:
                    ep = f"{p}.engram_layer"
                    lnw = load1(f"{bp}.engram_lookup_norm.weight")   # (16, 96)
                    for ch in range(lnw.shape[0]):
                        emit_trunk(f"{ep}.lookup_per_head_norms.{ch}.weight", lnw[ch])
                    ekv = load1(f"{bp}.engram_kv.weight")            # (15360, 1536) = 5 x (3072, 1536)
                    hid = ekv.shape[0] // 5
                    for j in range(4):
                        emit_trunk(f"{ep}.key_projs.{j}.weight", ekv[j * hid : (j + 1) * hid])
                    emit_trunk(f"{ep}.value_proj.weight", ekv[4 * hid : 5 * hid])
                    ekvb = load1(f"{bp}.engram_kv_b.weight")         # (5, 3072)
                    for j in range(4):
                        emit_trunk(f"{ep}.key_projs.{j}.bias", ekvb[j])
                    emit_trunk(f"{ep}.value_proj.bias", ekvb[4])
                    # GGUF fused norm_key*norm_query -> engram_gate; split as norm_key=engram_gate, norm_query=ones
                    egate = load1(f"{bp}.engram_gate.weight")        # (4, 3072)
                    ones_h = np.ones((egate.shape[1],), dtype=np.float32)
                    for j in range(4):
                        emit_trunk(f"{ep}.norm_key.{j}.weight", egate[j])
                        emit_trunk(f"{ep}.norm_query.{j}.weight", ones_h)
                    hcs = load1(f"{bp}.engram_hc_scale.weight")      # (4, 3072)
                    for j in range(4):
                        emit_trunk(f"{ep}.unified_per_hc_scales.{j}", hcs[j])
                    emit_trunk(f"{ep}.unified_pre_gamma", load1(f"{bp}.engram_pre_gamma.weight"))

                # MLP / LatentMoE trunk weights
                if il == 0:
                    emit_trunk(f"{p}.mlp.gate_proj.weight", load1(f"{bp}.ffn_gate.weight"))
                    emit_trunk(f"{p}.mlp.up_proj.weight", load1(f"{bp}.ffn_up.weight"))
                    emit_trunk(f"{p}.mlp.down_proj.weight", load1(f"{bp}.ffn_down.weight"))
                    emit_trunk(f"{p}.mlp.post_fc2_norm.weight", load1(f"{bp}.post_ffw_norm.weight"))
                else:
                    emit_trunk(f"{p}.mlp.gate.weight", load1(f"{bp}.ffn_gate_inp.weight"))
                    emit_trunk(f"{p}.mlp.gate.e_score_correction_bias", load1(f"{bp}.exp_probs_b.bias"))
                    # Fold zero-cost orthogonal H64 into routed_expert_down_proj rows (paired with H64 on gate_up cols)
                    rdown = np.ascontiguousarray(load1(f"{bp}.ffn_routed_down.weight"), dtype=np.float32)
                    lib.hy4_fwht64_cols(rdown.ctypes.data, rdown.shape[0], rdown.shape[1])
                    emit_trunk(f"{p}.mlp.routed_expert_down_proj.weight", rdown)
                    emit_trunk(f"{p}.mlp.routed_expert_up_proj.weight", load1(f"{bp}.ffn_routed_up.weight"))
                    emit_trunk(f"{p}.mlp.shared_experts.gate_proj.weight", load1(f"{bp}.ffn_gate_shexp.weight"))
                    emit_trunk(f"{p}.mlp.shared_experts.up_proj.weight", load1(f"{bp}.ffn_up_shexp.weight"))
                    emit_trunk(f"{p}.mlp.shared_experts.down_proj.weight", load1(f"{bp}.ffn_down_shexp.weight"))
                    emit_trunk(f"{p}.mlp.combine_output_norm.weight", load1(f"{bp}.post_ffw_norm.weight"))

            # 2. Head & final norm
            emit_trunk("model.hc_head.hc_head_fn", load1("output_hc_fn.weight"))
            emit_trunk("model.hc_head.hc_head_scale", load1("output_hc_scale.weight"))
            emit_trunk("model.hc_head.hc_head_base", load1("output_hc_base.weight"))
            emit_trunk("model.norm.weight", load1("output_norm.weight"))
            emit_trunk("lm_head.weight", load1("output.weight"))

        # 3. Optional 5-layer DFly2 drafter GGUF -> Section 1
        if dfly2_path is not None and Path(dfly2_path).is_file():
            hd = read_gguf_header(dfly2_path)
            if progress_cb:
                progress_cb(f"  Packing DFly2 drafter ({hd.n_tensors} tensors) from {Path(dfly2_path).name} ...")
            with open(dfly2_path, "rb") as fd:
                for rec in sorted(hd.tensors, key=lambda r: r.name):
                    arr = _dequant_tensor(fd, hd, rec, lib)
                    emit_trunk(rec.name, arr)

        sec1_ent = sec1.finish()
        if progress_cb:
            progress_cb(
                f"  Section 1 GPU Trunk: {sec1_ent.byte_length/1e9:.2f} GB "
                f"({len(trunk_index)} tensors) in {time.time()-t0:.1f}s"
            )

        # ---- Section 2: 64 MiB Embedded Hot-Engram Seed Cache ----
        sec2_bytes = _build_section2_hot_engram_seed(engram_path, engram_meta, engram_sec4_sha)
        writer.write_section_bytes(2, sec2_bytes)

        # ---- Section 3 (Expert Directory) — precompute exact offsets first so Sec 3 precedes Sec 4 ----
        layer_codes: List[Tuple[str, str, int, int]] = []
        dir_entries: List[bytes] = []
        used_codes: set[str] = set()
        cur_off = 0
        for il in range(1, n_layers):
            tg = h1.by_name[f"blk.{il}.ffn_gate_exps.weight"]
            td = h1.by_name[f"blk.{il}.ffn_down_exps.weight"]
            cg = _pick_expert_code(tg.type_name, expert_code)
            cd = _pick_expert_code(td.type_name, expert_code)
            used_codes.add(cg)
            used_codes.add(cd)
            body_b, dn_off = expert_body_bytes(cg, cd)
            layer_codes.append((cg, cd, body_b, dn_off))
            gu_id = CODE_IDS[cg]
            dn_id = CODE_IDS[cd]
            for e in range(n_experts):
                dir_entries.append(
                    struct.pack(EXPERT_ENTRY_FMT, e, gu_id, dn_id, 0, 0, cur_off, body_b, dn_off, 0, 0)
                )
                cur_off += body_b

        writer.write_section_bytes(3, b"".join(dir_entries))

        # ---- Section 4: Streaming Routed Experts (41 layers x 512 experts) ----
        t_exp = time.time()
        sec4 = writer.begin_streaming_section(section_id=4)
        with open(shard1_path, "rb") as f1:
            for moe_idx, il in enumerate(range(1, n_layers)):
                cg, cd, body_b, dn_off = layer_codes[moe_idx]
                tg = h1.by_name[f"blk.{il}.ffn_gate_exps.weight"]
                tu = h1.by_name[f"blk.{il}.ffn_up_exps.weight"]
                td = h1.by_name[f"blk.{il}.ffn_down_exps.weight"]
                f1.seek(h1.data_start + tg.offset); bg = np.frombuffer(f1.read(tg.nbytes), dtype=np.uint8)
                f1.seek(h1.data_start + tu.offset); bu = np.frombuffer(f1.read(tu.nbytes), dtype=np.uint8)
                f1.seek(h1.data_start + td.offset); bd = np.frombuffer(f1.read(td.nbytes), dtype=np.uint8)

                out_layer = np.empty((n_experts, body_b), dtype=np.uint8)
                rc = lib.hy4_convert_experts_batch(
                    tg.type_id, bg.ctypes.data,
                    tu.type_id, bu.ctypes.data,
                    td.type_id, bd.ctypes.data,
                    n_experts, CODE_IDS[cg], CODE_IDS[cd], 1,
                    out_layer.ctypes.data, body_b, dn_off,
                )
                if rc != 0:
                    raise RuntimeError(f"hy4_convert_experts_batch failed at layer {il} (rc={rc})")
                sec4.write(memoryview(out_layer))
                if progress_cb and (moe_idx == 0 or (moe_idx + 1) % 5 == 0 or il == n_layers - 1):
                    dt = time.time() - t_exp
                    gb = sec4.length / 1e9
                    eta = (dt / (moe_idx + 1)) * (n_moe_layers - moe_idx - 1)
                    progress_cb(
                        f"  Routed experts layer {il:02d}/{n_layers-1} ({tg.type_name}->{cg}): "
                        f"{gb:.2f} GB written ({dt:.0f}s elapsed, ETA ~{eta:.0f}s)"
                    )

        sec4_ent = sec4.finish()
        assert sec4_ent.byte_length == cur_off

        # ---- Section 5: Golden Self-Check Vectors ----
        sec5_bytes = _pack_selfcheck_section(sorted(used_codes), lib)
        writer.write_section_bytes(5, sec5_bytes)

        # ---- Section 0: ZSTD-compressed Manifest ----
        manifest = {
            "format": "strata/1.0",
            "build": f"GGUF-{full_meta.get('general.name', shard1_path.stem)}",
            "model_repo": str(full_meta.get("general.repo_url") or "local-gguf"),
            "config": cfg,
            "engram_meta": engram_meta,
            "default_engram_shard": engram_path.name,
            "default_engram_shard_sha256": engram_sec4_sha.hex(),
            "s_xform": {"gate_up": 2, "down": 1, "folded_into_routed_down": True},
            "trunk_tensors": trunk_index,
            "n_moe_layers": n_moe_layers,
            "n_experts_per_layer": n_experts,
            "chat_template": chat_template,
            "tokenizer_json": "",
        }
        writer.write_manifest(manifest)
        writer.finalize()
    except Exception:
        writer.abort()
        raise

    if progress_cb:
        progress_cb(
            f"Hy4-Flash .strata model DONE in {time.time()-t0:.1f}s -> "
            f"{out_path} ({out_path.stat().st_size/1e9:.2f} GB)"
        )
    return out_path
