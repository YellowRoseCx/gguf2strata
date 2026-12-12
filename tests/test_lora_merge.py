"""Self-contained synthetic GGUF + LoRA merge tests (2D linear, 3D MoE, token_embd, multi-LoRA, Q8_0)."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gguf2strata.gguf_inspect import GGUF_MAGIC, read_gguf_header, summarize_lora
from gguf2strata.lora_merge import (
    LoraSpec,
    dequantize_bytes,
    merge_loras_into_gguf,
    quantize_bf16_rne,
    quantize_q8_0_exact,
)


def _write_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def _write_synthetic_gguf(
    path: Path,
    metadata: dict[str, tuple[str, object]],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
    alignment: int = 32,
) -> None:
    """Write a minimal GGUF v3 file with scalar/string metadata and raw tensor blobs."""
    buf = bytearray()
    buf.extend(GGUF_MAGIC)
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(metadata)))
    for k, (vkind, val) in metadata.items():
        _write_str(buf, k)
        if vkind == "str":
            buf.extend(struct.pack("<I", 8))
            _write_str(buf, str(val))
        elif vkind == "u32":
            buf.extend(struct.pack("<II", 4, int(val)))
        elif vkind == "f32":
            buf.extend(struct.pack("<If", 6, float(val)))
        else:
            raise ValueError(vkind)

    rel = 0
    offsets = []
    for name, dims, tid, raw in tensors:
        offsets.append(rel)
        rel += len(raw)
        rel += (-rel) % alignment

    for (name, dims, tid, _), off in zip(tensors, offsets):
        _write_str(buf, name)
        buf.extend(struct.pack("<I", len(dims)))
        buf.extend(struct.pack(f"<{len(dims)}Q", *dims))
        buf.extend(struct.pack("<IQ", tid, off))

    pad = (-len(buf)) % alignment
    buf.extend(b"\x00" * pad)

    for _, _, _, raw in tensors:
        buf.extend(raw)
        tpad = (-len(raw)) % alignment
        buf.extend(b"\x00" * tpad)

    path.write_bytes(bytes(buf))


class TestLoraMerge(unittest.TestCase):
    def test_q8_0_exact_matches_gguf_lib_if_available(self) -> None:
        rng = np.random.default_rng(123)
        x = rng.standard_normal((16, 64), dtype=np.float32)
        raw = quantize_q8_0_exact(x)
        dq = dequantize_bytes(raw, "Q8_0").reshape(16, 64)
        self.assertLess(float(np.max(np.abs(dq - x))), 0.05)
        try:
            import gguf  # type: ignore
            ref = gguf.quants.quantize(x, gguf.GGMLQuantizationType.Q8_0).tobytes()
            self.assertEqual(raw, ref)
        except ImportError:
            pass

    def test_bf16_round_nearest_even(self) -> None:
        x = np.array([0.0, 1.0, -2.5, 0.125, 3.14159], dtype=np.float32)
        raw = quantize_bf16_rne(x)
        dq = dequantize_bytes(raw, "BF16")
        self.assertLess(float(np.max(np.abs(dq - x))), 0.02)

    def test_merge_2d_3d_embd_and_untouched(self) -> None:
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            base_path = tmp / "base.gguf"
            lora1_path = tmp / "lora1.gguf"
            lora2_path = tmp / "lora2.gguf"
            out_path = tmp / "merged.gguf"

            # Base tensors (C-order -> GGUF dims are reversed):
            # 1. token_embd.weight: C=(64, 32) -> GGUF (32, 64), Q8_0
            w_embd = rng.standard_normal((64, 32)).astype(np.float32) * 0.5
            # 2. blk.0.ssm_out.weight: C=(32, 64) -> GGUF (64, 32), Q8_0
            w_lin = rng.standard_normal((32, 64)).astype(np.float32) * 0.5
            # 3. blk.0.ffn_down_exps.weight: C=(4, 32, 64) -> GGUF (64, 32, 4), Q8_0
            w_moe = rng.standard_normal((4, 32, 64)).astype(np.float32) * 0.5
            # 4. blk.0.untouched.weight: C=(32,) -> GGUF (32,), F32 (must stay byte-identical)
            w_keep = rng.standard_normal((32,)).astype(np.float32)
            raw_keep = w_keep.tobytes()

            _write_synthetic_gguf(
                base_path,
                metadata={
                    "general.architecture": ("str", "qwen4exp"),
                    "general.name": ("str", "synthetic-base"),
                    "general.alignment": ("u32", 32),
                },
                tensors=[
                    ("token_embd.weight", (32, 64), 8, quantize_q8_0_exact(w_embd)),
                    ("blk.0.ssm_out.weight", (64, 32), 8, quantize_q8_0_exact(w_lin)),
                    ("blk.0.ffn_down_exps.weight", (64, 32, 4), 8, quantize_q8_0_exact(w_moe)),
                    ("blk.0.untouched.weight", (32,), 0, raw_keep),
                ],
            )

            # LoRA 1 (rank=2, alpha=4.0 -> alpha/rank = 2.0)
            r1 = 2
            a_embd = rng.standard_normal((64, r1)).astype(np.float32) * 0.1  # GGUF (2, 64)
            b_embd = rng.standard_normal((32, r1)).astype(np.float32) * 0.1  # GGUF (2, 32)
            a_lin = rng.standard_normal((r1, 64)).astype(np.float32) * 0.1   # GGUF (64, 2)
            b_lin = rng.standard_normal((32, r1)).astype(np.float32) * 0.1   # GGUF (2, 32)
            a_moe = rng.standard_normal((4, r1, 64)).astype(np.float32) * 0.1  # GGUF (64, 2, 4)
            b_moe = rng.standard_normal((4, 32, r1)).astype(np.float32) * 0.1  # GGUF (2, 32, 4)

            _write_synthetic_gguf(
                lora1_path,
                metadata={
                    "general.architecture": ("str", "qwen4exp"),
                    "general.type": ("str", "adapter"),
                    "adapter.type": ("str", "lora"),
                    "adapter.lora_alpha": ("f32", 4.0),
                },
                tensors=[
                    ("token_embd.weight.lora_a", (r1, 64), 0, a_embd.tobytes()),
                    ("token_embd.weight.lora_b", (r1, 32), 0, b_embd.tobytes()),
                    ("blk.0.ssm_out.weight.lora_a", (64, r1), 0, a_lin.tobytes()),
                    ("blk.0.ssm_out.weight.lora_b", (r1, 32), 0, b_lin.tobytes()),
                    ("blk.0.ffn_down_exps.weight.lora_a", (64, r1, 4), 0, a_moe.tobytes()),
                    ("blk.0.ffn_down_exps.weight.lora_b", (r1, 32, 4), 0, b_moe.tobytes()),
                ],
            )

            # LoRA 2 (rank=1, alpha=1.0, applied with scale=0.5 on ssm_out only -> stacked!)
            a_lin2 = rng.standard_normal((1, 64)).astype(np.float32) * 0.2
            b_lin2 = rng.standard_normal((32, 1)).astype(np.float32) * 0.2
            _write_synthetic_gguf(
                lora2_path,
                metadata={
                    "general.architecture": ("str", "qwen4exp"),
                    "general.type": ("str", "adapter"),
                    "adapter.type": ("str", "lora"),
                    "adapter.lora_alpha": ("f32", 1.0),
                },
                tensors=[
                    ("blk.0.ssm_out.weight.lora_a", (64, 1), 0, a_lin2.tobytes()),
                    ("blk.0.ssm_out.weight.lora_b", (1, 32), 0, b_lin2.tobytes()),
                ],
            )

            # Inspect LoRA summary
            l1_summary = summarize_lora(read_gguf_header(lora1_path))
            self.assertEqual(l1_summary["target_count"], 3)
            self.assertEqual(l1_summary["ranks"], [2])

            rep = merge_loras_into_gguf(
                base_path,
                [LoraSpec(lora1_path, scale=1.0), LoraSpec(lora2_path, scale=0.5)],
                out_path,
                workers=2,
            )
            self.assertEqual(rep.merged_tensors, 3)
            self.assertEqual(rep.untouched_tensors, 1)

            # Verify merged GGUF header, metadata, untouched bytes, and numeric accuracy
            out_hdr = read_gguf_header(out_path)
            self.assertEqual(out_hdr.metadata["general.name"], "synthetic-base")
            self.assertEqual(out_hdr.n_tensors, 4)

            base_hdr = read_gguf_header(base_path)
            with open(base_path, "rb") as fb, open(out_path, "rb") as fo:
                def read_dq(f, hdr, name):
                    rec = hdr.by_name[name]
                    f.seek(hdr.data_start + rec.offset)
                    return dequantize_bytes(f.read(rec.nbytes), rec.type_name).reshape(rec.numpy_shape)

                # Untouched tensor must be bit-identical
                rk = out_hdr.by_name["blk.0.untouched.weight"]
                fo.seek(out_hdr.data_start + rk.offset)
                self.assertEqual(fo.read(rk.nbytes), raw_keep)

                # Compare against expected math (accounting for base Q8_0 -> merge -> Q8_0 roundtrip)
                exp_embd = read_dq(fb, base_hdr, "token_embd.weight") + 2.0 * (a_embd @ b_embd.T)
                got_embd = read_dq(fo, out_hdr, "token_embd.weight")
                self.assertLess(float(np.max(np.abs(got_embd - exp_embd))), 0.02)

                exp_lin = (
                    read_dq(fb, base_hdr, "blk.0.ssm_out.weight")
                    + 2.0 * (b_lin @ a_lin)
                    + 0.5 * (b_lin2 @ a_lin2)
                )
                got_lin = read_dq(fo, out_hdr, "blk.0.ssm_out.weight")
                self.assertLess(float(np.max(np.abs(got_lin - exp_lin))), 0.02)

                exp_moe = read_dq(fb, base_hdr, "blk.0.ffn_down_exps.weight") + 2.0 * np.matmul(b_moe, a_moe)
                got_moe = read_dq(fo, out_hdr, "blk.0.ffn_down_exps.weight")
                self.assertLess(float(np.max(np.abs(got_moe - exp_moe))), 0.02)


if __name__ == "__main__":
    unittest.main()
