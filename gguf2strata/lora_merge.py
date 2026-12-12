"""Streaming, memory-safe, bit-exact GGUF LoRA merger (2D linear, 3D MoE experts, embeddings)."""

from __future__ import annotations

import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .gguf_inspect import GGML_TYPES, GGUFHeader, TensorRecord, read_gguf_header

# Map GGML type name -> type id
TYPE_NAME_TO_ID: dict[str, int] = {name: tid for tid, (name, _, _) in GGML_TYPES.items()}


@dataclass(frozen=True)
class LoraSpec:
    path: Path
    scale: float = 1.0


@dataclass
class MergeReport:
    base_path: Path
    out_path: Path
    total_tensors: int
    merged_tensors: int
    untouched_tensors: int
    fallback_retyped: list[tuple[str, str, str]]
    unmatched_lora_targets: list[str]
    elapsed_sec: float


def _import_gguf():
    """Import gguf library (provided by Strata's bundled Python or pip-installed `gguf`)."""
    try:
        from _paths import gguf_lib  # type: ignore
        return gguf_lib()
    except Exception:
        import gguf  # type: ignore
        return gguf


def dequantize_bytes(raw: bytes | np.ndarray, type_name: str) -> np.ndarray:
    """Dequantize raw GGML tensor bytes into a 1-D float32 numpy array."""
    if type_name == "F32":
        return np.frombuffer(raw, dtype="<f4").copy()
    if type_name == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if type_name == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        return (u16.astype(np.uint32) << 16).view(np.float32).copy()
    if type_name == "Q8_0":
        # Fast exact vectorized Q8_0 dequant: 34 bytes = fp16 d (2B) + 32 int8 qs
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
        d = arr[:, :2].copy().view("<f2").astype(np.float32)
        qs = arr[:, 2:].view(np.int8).astype(np.float32)
        return (qs * d).reshape(-1)
    gguf = _import_gguf()
    qtype = gguf.GGMLQuantizationType[type_name]
    u8 = np.frombuffer(raw, dtype=np.uint8)
    return gguf.quants.dequantize(u8, qtype).astype(np.float32).reshape(-1)


def quantize_q8_0_exact(x: np.ndarray) -> bytes:
    """Vectorized ggml quantize_row_q8_0_ref (bit-exact with gguf.quants.quantize Q8_0)."""
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    amax = np.abs(b).max(axis=1)
    d = amax / np.float32(127.0)
    safe_d = np.where(d > 0, d, np.float32(1.0))
    inv = np.where(d > 0, np.float32(1.0) / safe_d, np.float32(0.0)).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def quantize_bf16_rne(x: np.ndarray) -> bytes:
    """Round-to-nearest-even float32 -> BF16."""
    u32 = np.ascontiguousarray(x, dtype="<f4").view(np.uint32)
    # Round-to-nearest-even (ties to even), matching ggml_fp32_to_bf16
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    # Preserve NaNs
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = ((u32 + rounding_bias) >> 16).astype("<u2")
    if np.any(is_nan):
        rounded = np.where(is_nan, ((u32 >> 16) | np.uint32(0x0040)).astype("<u2"), rounded)
    return rounded.tobytes()


def quantize_array(x: np.ndarray, type_name: str) -> bytes:
    """Quantize a float32 array into GGML bytes of `type_name`."""
    if type_name == "F32":
        return np.ascontiguousarray(x, dtype="<f4").tobytes()
    if type_name == "F16":
        return np.ascontiguousarray(x, dtype="<f2").tobytes()
    if type_name == "BF16":
        return quantize_bf16_rne(x)
    if type_name == "Q8_0":
        return quantize_q8_0_exact(x)
    gguf = _import_gguf()
    qtype = gguf.GGMLQuantizationType[type_name]
    return gguf.quants.quantize(np.ascontiguousarray(x, dtype=np.float32), qtype).tobytes()


def can_quantize(type_name: str) -> bool:
    if type_name in ("F32", "F16", "BF16", "Q8_0"):
        return True
    try:
        gguf = _import_gguf()
        qtype = gguf.GGMLQuantizationType[type_name]
        probe = np.zeros(256, dtype=np.float32)
        gguf.quants.quantize(probe, qtype)
        return True
    except Exception:
        return False


def _detect_lora_mode(
    tensor_name: str,
    w_shape: tuple[int, ...],
    a_shape: tuple[int, ...],
    b_shape: tuple[int, ...],
) -> tuple[str, int]:
    """Classify LoRA tensor orientation in C-order numpy shapes and return (mode, rank).

    Modes:
      - "linear_2d": W=(out, in), A=(r, in), B=(out, r)        -> delta = B @ A
      - "embd_2d":   W=(vocab, embd), A=(vocab, r), B=(embd, r)-> delta = A @ B.T
      - "moe_3d":    W=(exp, out, in), A=(exp, r, in), B=(exp, out, r) -> delta[e] = B[e] @ A[e]
    """
    if len(w_shape) == 3 and len(a_shape) == 3 and len(b_shape) == 3:
        n_exp, out_d, in_d = w_shape
        if (
            a_shape[0] == n_exp
            and b_shape[0] == n_exp
            and a_shape[2] == in_d
            and b_shape[1] == out_d
            and a_shape[1] == b_shape[2]
        ):
            return "moe_3d", a_shape[1]
        raise ValueError(
            f"Incompatible 3D LoRA shapes for {tensor_name}: W={w_shape}, A={a_shape}, B={b_shape}"
        )

    if len(w_shape) == 2 and len(a_shape) == 2 and len(b_shape) == 2:
        rows, cols = w_shape
        is_embd_name = tensor_name == "token_embd.weight" or tensor_name.endswith("_embd.weight")
        matches_embd = (
            a_shape[0] == rows and b_shape[0] == cols and a_shape[1] == b_shape[1]
        )
        matches_linear = (
            b_shape[0] == rows and a_shape[1] == cols and b_shape[1] == a_shape[0]
        )
        if is_embd_name and matches_embd:
            return "embd_2d", a_shape[1]
        if matches_linear:
            return "linear_2d", a_shape[0]
        if matches_embd:
            return "embd_2d", a_shape[1]
        raise ValueError(
            f"Incompatible 2D LoRA shapes for {tensor_name}: W={w_shape}, A={a_shape}, B={b_shape}"
        )

    raise ValueError(
        f"Unsupported tensor rank for LoRA merge on {tensor_name}: W={w_shape}, A={a_shape}, B={b_shape}"
    )


def _read_tensor_f32(f, hdr: GGUFHeader, rec: TensorRecord) -> np.ndarray:
    f.seek(hdr.data_start + rec.offset)
    raw = f.read(rec.nbytes)
    return dequantize_bytes(raw, rec.type_name).reshape(rec.numpy_shape)


def _merge_tensor_chunked(
    fb,
    base_hdr: GGUFHeader,
    base_rec: TensorRecord,
    target_type: str,
    lora_entries: list[tuple[GGUFHeader, TensorRecord, TensorRecord, float]],
    workers: int,
) -> bytes:
    """Merge 1+ LoRAs into `base_rec`, chunking large 3D MoE / embedding tensors to keep RAM low."""
    w_shape = base_rec.numpy_shape

    # Load LoRA A, B (always small!) and compute mode + effective scale
    loaded: list[tuple[str, np.ndarray, np.ndarray, float]] = []
    for lhdr, ta, tb, user_scale in lora_entries:
        mode, rank = _detect_lora_mode(base_rec.name, w_shape, ta.numpy_shape, tb.numpy_shape)
        alpha = lhdr.metadata.get("adapter.lora_alpha")
        eff_scale = (float(alpha) / float(rank) if alpha is not None else 1.0) * float(user_scale)
        with open(lhdr.path, "rb") as fl:
            a = _read_tensor_f32(fl, lhdr, ta)
            b = _read_tensor_f32(fl, lhdr, tb)
        loaded.append((mode, a, b, eff_scale))

    mode0 = loaded[0][0]
    info = GGML_TYPES[base_rec.type_id]
    _, src_bsize, src_blck = info

    # Case 1: 3D MoE expert tensor — stream in chunks of experts!
    if mode0 == "moe_3d":
        n_exp, out_d, in_d = w_shape
        expert_elems = out_d * in_d
        expert_src_bytes = (expert_elems // src_blck) * src_bsize
        chunk_exps = max(1, min(32, n_exp))

        def process_expert_slice(e0: int, e1: int, raw_slice: bytes) -> bytes:
            w = dequantize_bytes(raw_slice, base_rec.type_name).reshape(e1 - e0, out_d, in_d)
            for _, a, b, sc in loaded:
                w += np.matmul(b[e0:e1], a[e0:e1]) * np.float32(sc)
            return quantize_array(w, target_type)

        out_parts: list[bytes] = []
        fb.seek(base_hdr.data_start + base_rec.offset)
        if workers > 1 and n_exp >= 16:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = []
                for e0 in range(0, n_exp, chunk_exps):
                    e1 = min(n_exp, e0 + chunk_exps)
                    raw_slice = fb.read((e1 - e0) * expert_src_bytes)
                    futs.append(ex.submit(process_expert_slice, e0, e1, raw_slice))
                for fut in futs:
                    out_parts.append(fut.result())
        else:
            for e0 in range(0, n_exp, chunk_exps):
                e1 = min(n_exp, e0 + chunk_exps)
                raw_slice = fb.read((e1 - e0) * expert_src_bytes)
                out_parts.append(process_expert_slice(e0, e1, raw_slice))
        return b"".join(out_parts)

    # Case 2: Large embedding matrix — stream in chunks of vocab rows!
    if mode0 == "embd_2d":
        n_vocab, n_embd = w_shape
        row_src_bytes = (n_embd // src_blck) * src_bsize
        chunk_rows = 16384

        def process_row_slice(r0: int, r1: int, raw_slice: bytes) -> bytes:
            w = dequantize_bytes(raw_slice, base_rec.type_name).reshape(r1 - r0, n_embd)
            for _, a, b, sc in loaded:
                w += (a[r0:r1] @ b.T) * np.float32(sc)
            return quantize_array(w, target_type)

        out_parts = []
        fb.seek(base_hdr.data_start + base_rec.offset)
        if workers > 1 and n_vocab > chunk_rows:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = []
                for r0 in range(0, n_vocab, chunk_rows):
                    r1 = min(n_vocab, r0 + chunk_rows)
                    raw_slice = fb.read((r1 - r0) * row_src_bytes)
                    futs.append(ex.submit(process_row_slice, r0, r1, raw_slice))
                for fut in futs:
                    out_parts.append(fut.result())
        else:
            for r0 in range(0, n_vocab, chunk_rows):
                r1 = min(n_vocab, r0 + chunk_rows)
                raw_slice = fb.read((r1 - r0) * row_src_bytes)
                out_parts.append(process_row_slice(r0, r1, raw_slice))
        return b"".join(out_parts)

    # Case 3: Standard 2D linear matrix
    fb.seek(base_hdr.data_start + base_rec.offset)
    raw = fb.read(base_rec.nbytes)
    w = dequantize_bytes(raw, base_rec.type_name).reshape(w_shape)
    for _, a, b, sc in loaded:
        w += (b @ a) * np.float32(sc)
    return quantize_array(w, target_type)


def _pack_tensor_info(name: str, dims: tuple[int, ...], type_id: int, rel_offset: int) -> bytes:
    nb = name.encode("utf-8")
    parts = [struct.pack("<Q", len(nb)), nb, struct.pack("<I", len(dims))]
    parts.append(struct.pack(f"<{len(dims)}Q", *dims))
    parts.append(struct.pack("<IQ", type_id, rel_offset))
    return b"".join(parts)


def merge_loras_into_gguf(
    base_gguf: str | Path,
    loras: list[LoraSpec],
    out_gguf: str | Path,
    *,
    fallback_dtype: Optional[str] = None,
    workers: int = 0,
    allow_partial: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> MergeReport:
    """Stream-merge one or more LoRA GGUFs onto `base_gguf`, writing `out_gguf` atomically."""
    if not loras:
        raise ValueError("At least one LoRA must be provided")

    t0 = time.perf_counter()
    base_path = Path(base_gguf)
    out_path = Path(out_gguf)
    if base_path.resolve() == out_path.resolve():
        raise ValueError("Output GGUF path must differ from input base GGUF (never overwrite in-place)")

    if workers <= 0:
        workers = max(1, min(8, (os.cpu_count() or 4) // 2))

    base_hdr = read_gguf_header(base_path)
    lora_hdrs = [(read_gguf_header(spec.path), spec.scale) for spec in loras]

    # Map target tensor name -> list of (lora_hdr, lora_a_rec, lora_b_rec, user_scale)
    targets: dict[str, list[tuple[GGUFHeader, TensorRecord, TensorRecord, float]]] = {}
    unmatched: list[str] = []

    for lhdr, user_scale in lora_hdrs:
        if not lhdr.is_lora:
            raise ValueError(f"{lhdr.path} does not appear to be a LoRA adapter GGUF")
        if base_hdr.architecture and lhdr.architecture and base_hdr.architecture != lhdr.architecture:
            raise ValueError(
                f"Architecture mismatch: base GGUF is '{base_hdr.architecture}', "
                f"but LoRA {lhdr.path.name} is '{lhdr.architecture}'"
            )
        for t in lhdr.tensors:
            if not t.name.endswith(".lora_a"):
                continue
            target_name = t.name[:-7]
            tb = lhdr.by_name.get(target_name + ".lora_b")
            if tb is None:
                raise ValueError(f"LoRA {lhdr.path.name} has {t.name} without matching .lora_b")
            if target_name not in base_hdr.by_name:
                unmatched.append(target_name)
                continue
            # Validate shapes upfront before touching disk!
            base_rec = base_hdr.by_name[target_name]
            _detect_lora_mode(target_name, base_rec.numpy_shape, t.numpy_shape, tb.numpy_shape)
            targets.setdefault(target_name, []).append((lhdr, t, tb, user_scale))

    if not targets:
        raise ValueError(
            f"None of the LoRA target tensors matched {base_path.name}. "
            f"(First unmatched: {unmatched[:5]})"
        )
    if unmatched and not allow_partial:
        raise ValueError(
            f"{len(unmatched)} LoRA target tensor(s) not found in {base_path.name} "
            f"(first 5: {unmatched[:5]}). If this is a multi-shard or unsplit Qwen4 GGUF, "
            "split the trunk first or pass --allow-partial."
        )

    # Determine output GGML type for each tensor & verify encoder availability upfront
    out_types: dict[str, tuple[int, str, int]] = {}
    fallback_retyped: list[tuple[str, str, str]] = []
    quant_cache: dict[str, bool] = {}

    for rec in base_hdr.tensors:
        if rec.name not in targets:
            out_types[rec.name] = (rec.type_id, rec.type_name, rec.nbytes)
            continue
        tname = rec.type_name
        if tname not in quant_cache:
            quant_cache[tname] = can_quantize(tname)
        if quant_cache[tname]:
            out_types[rec.name] = (rec.type_id, tname, rec.nbytes)
        elif fallback_dtype:
            fb_upper = fallback_dtype.upper()
            if fb_upper not in TYPE_NAME_TO_ID or not can_quantize(fb_upper):
                raise ValueError(f"Unsupported --fallback-dtype {fallback_dtype!r}")
            fb_id = TYPE_NAME_TO_ID[fb_upper]
            _, bsize, blck = GGML_TYPES[fb_id]
            fb_bytes = (rec.n_elements // blck) * bsize
            out_types[rec.name] = (fb_id, fb_upper, fb_bytes)
            fallback_retyped.append((rec.name, tname, fb_upper))
        else:
            raise ValueError(
                f"Base tensor {rec.name} is quantized as {tname}, which cannot be re-encoded in pure Python. "
                "Re-run with --fallback-dtype Q8_0 (re-encodes only LoRA-touched tensors to Q8_0) "
                "or start from a Q8_0 / BF16 base GGUF."
            )

    # Plan output tensor relative offsets
    align = base_hdr.alignment
    rel_off = 0
    planned: list[tuple[TensorRecord, int, str, int, int]] = []
    for rec in base_hdr.tensors:
        tid, tname, nbytes = out_types[rec.name]
        planned.append((rec, tid, tname, nbytes, rel_off))
        rel_off += nbytes
        pad = (-rel_off) % align
        rel_off += pad

    # Build output header (byte-identical KV metadata + updated tensor info table)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")

    with open(base_path, "rb") as fb:
        kv_prefix = fb.read(base_hdr.tensor_info_start)
        info_chunks = [
            _pack_tensor_info(rec.name, rec.dims, tid, off)
            for rec, tid, _, _, off in planned
        ]
        header_bytes = kv_prefix + b"".join(info_chunks)
        hdr_pad = (-len(header_bytes)) % align
        header_bytes += b"\x00" * hdr_pad

        if progress_cb:
            progress_cb(
                f"Merging {len(targets)} LoRA-touched tensors (copying {len(planned) - len(targets)} untouched) "
                f"using {workers} worker threads..."
            )

        merged_done = 0
        copy_buf_sz = 16 * 1024 * 1024

        try:
            with open(tmp_path, "wb") as fo:
                fo.write(header_bytes)
                for rec, tid, tname, expected_nb, off in planned:
                    if rec.name in targets:
                        merged_bytes = _merge_tensor_chunked(
                            fb, base_hdr, rec, tname, targets[rec.name], workers
                        )
                        if len(merged_bytes) != expected_nb:
                            raise RuntimeError(
                                f"Internal size mismatch on {rec.name}: got {len(merged_bytes)}, expected {expected_nb}"
                            )
                        fo.write(merged_bytes)
                        merged_done += 1
                        if progress_cb and (merged_done % 20 == 0 or merged_done == len(targets)):
                            progress_cb(
                                f"  merged {merged_done}/{len(targets)} tensors ({time.perf_counter() - t0:.1f}s)"
                            )
                    else:
                        fb.seek(base_hdr.data_start + rec.offset)
                        rem = expected_nb
                        while rem > 0:
                            chunk = fb.read(min(rem, copy_buf_sz))
                            if not chunk:
                                raise EOFError(f"Unexpected EOF copying {rec.name} from {base_path}")
                            fo.write(chunk)
                            rem -= len(chunk)
                    pad = (-expected_nb) % align
                    if pad:
                        fo.write(b"\x00" * pad)
                fo.flush()
                os.fsync(fo.fileno())
            tmp_path.replace(out_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    return MergeReport(
        base_path=base_path,
        out_path=out_path,
        total_tensors=len(planned),
        merged_tensors=len(targets),
        untouched_tensors=len(planned) - len(targets),
        fallback_retyped=fallback_retyped,
        unmatched_lora_targets=unmatched,
        elapsed_sec=time.perf_counter() - t0,
    )
