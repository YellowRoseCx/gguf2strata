"""Pack Qwen4 (BF16/F16/F32/Q8_0) or Flash-Next MTP GGUF sidecars into Strata runtime dirs."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .gguf_inspect import GGUFHeader, read_gguf_header
from .lora_merge import dequantize_bytes, quantize_bf16_rne, quantize_q8_0_exact
from .strata_env import StrataEnv, ensure_strata_on_syspath


class _DenseWriter:
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.lines: list[str] = []
        self.off = 0
        self.f = open(out_dir / "dense.bin", "wb")

    def add(self, name: str, kind: str, rows: int, cols: int, raw: bytes) -> None:
        pad = (-self.off) % 256
        if pad:
            self.f.write(b"\x00" * pad)
            self.off += pad
        self.f.write(raw)
        self.lines.append(f"{name} {kind} {rows} {cols} {self.off} {len(raw)}")
        self.off += len(raw)

    def close(self) -> int:
        self.f.close()
        (self.out_dir / "dense.txt").write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        return self.off


def _read_raw(f, hdr: GGUFHeader, name: str) -> bytes:
    rec = hdr.by_name[name]
    f.seek(hdr.data_start + rec.offset)
    return f.read(rec.nbytes)


def _read_mat(f, hdr: GGUFHeader, name: str) -> np.ndarray:
    rec = hdr.by_name[name]
    raw = _read_raw(f, hdr, name)
    arr = dequantize_bytes(raw, rec.type_name)
    ne0 = rec.dims[0]
    ne1 = rec.dims[1] if len(rec.dims) > 1 else 1
    return arr.reshape(ne1, ne0)


def _f32_bytes(x: np.ndarray) -> bytes:
    return np.ascontiguousarray(x, dtype="<f4").reshape(-1).tobytes()


def _bf16_mat(f, hdr: GGUFHeader, name: str) -> tuple[int, int, bytes]:
    rec = hdr.by_name[name]
    ne0 = rec.dims[0]
    ne1 = rec.dims[1] if len(rec.dims) > 1 else 1
    if rec.type_name == "BF16":
        return ne1, ne0, _read_raw(f, hdr, name)
    m = _read_mat(f, hdr, name)
    return m.shape[0], m.shape[1], quantize_bf16_rne(m)


def _q8_0_mat(f, hdr: GGUFHeader, name: str) -> tuple[int, int, bytes]:
    rec = hdr.by_name[name]
    ne0 = rec.dims[0]
    ne1 = rec.dims[1] if len(rec.dims) > 1 else 1
    if rec.type_name == "Q8_0":
        return ne1, ne0, _read_raw(f, hdr, name)
    m = _read_mat(f, hdr, name)
    return m.shape[0], m.shape[1], quantize_q8_0_exact(m)


def pack_qwen4_mtp(
    env: StrataEnv,
    mtp_gguf: str | Path,
    out_dir: str | Path,
    *,
    plus_one_norms: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """Convert any Qwen4-35B-A3B MTP GGUF (BF16, F16, F32, or Q8_0) into a Strata Q8_0 mtp-rt dir."""
    t0 = time.perf_counter()
    src = Path(mtp_gguf)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    hdr = read_gguf_header(src)
    # Detect MTP block index (normally 40)
    blk = 40
    for name in hdr.by_name:
        if ".nextn.eh_proj.weight" in name:
            blk = int(name.split(".")[1])
            break
    pfx = f"blk.{blk}"

    def norm_vec(f, name: str) -> np.ndarray:
        v = _read_mat(f, hdr, name).reshape(-1)
        return v + np.float32(1.0) if plus_one_norms else v

    with open(src, "rb") as f:
        o = _DenseWriter(out)

        # 1. Input branches: eh_proj -> fc_embedding | fc_hidden
        eh = _read_mat(f, hdr, f"{pfx}.nextn.eh_proj.weight")
        n = eh.shape[0]
        if eh.shape[1] != 2 * n:
            raise ValueError(f"Unexpected eh_proj shape {eh.shape} in {src}")
        o.add("fc_embedding.weight", "q8_0", n, n, quantize_q8_0_exact(eh[:, :n]))
        o.add("fc_hidden.weight", "q8_0", n, n, quantize_q8_0_exact(eh[:, n:]))
        en = norm_vec(f, f"{pfx}.nextn.enorm.weight")
        hn = norm_vec(f, f"{pfx}.nextn.hnorm.weight")
        o.add("pre_fc_norm_embedding.weight", "f32", 1, en.size, _f32_bytes(en))
        o.add("pre_fc_norm_hidden.weight", "f32", 1, hn.size, _f32_bytes(hn))

        # 2. HC head mixer
        r, c, raw = _bf16_mat(f, hdr, f"{pfx}.nextn.hc_head_down.weight")
        o.add("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", r, c, raw)
        r, c, raw = _bf16_mat(f, hdr, f"{pfx}.nextn.hc_head_up.weight")
        o.add("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", r, c, raw)
        hcn = norm_vec(f, f"{pfx}.nextn.hc_head_norm.weight")
        o.add("hyper_connection_mixer.hc_norm.weight", "f32", 1, hcn.size, _f32_bytes(hcn))

        # 3. Attention & FFN hyper-connections (fused or unfused)
        def add_hc(dst_prefix: str, kind: str) -> None:
            fused = f"{pfx}.hc_{kind}_down_inject.weight"
            if fused in hdr.by_name:
                rec = hdr.by_name[fused]
                ne0, ne1 = rec.dims[0], rec.dims[1]
                lr = ne1 - 4
                if rec.type_name == "BF16":
                    raw_all = _read_raw(f, hdr, fused)
                    u16 = np.frombuffer(raw_all, dtype="<u2").reshape(ne1, ne0)
                    o.add(dst_prefix + ".input_mix_weight_down.weight", "bf16", lr, ne0, u16[:lr].tobytes())
                    o.add(dst_prefix + ".block_inject_weight.weight", "bf16", 4, ne0, u16[lr:].tobytes())
                else:
                    x = _read_mat(f, hdr, fused)
                    o.add(dst_prefix + ".input_mix_weight_down.weight", "bf16", lr, ne0, quantize_bf16_rne(x[:lr]))
                    o.add(dst_prefix + ".block_inject_weight.weight", "bf16", 4, ne0, quantize_bf16_rne(x[lr:]))
            else:
                dr, dc, draw = _bf16_mat(f, hdr, f"{pfx}.hc_{kind}_down.weight")
                ir, ic, iraw = _bf16_mat(f, hdr, f"{pfx}.hc_{kind}_inject.weight")
                o.add(dst_prefix + ".input_mix_weight_down.weight", "bf16", dr, dc, draw)
                o.add(dst_prefix + ".block_inject_weight.weight", "bf16", ir, ic, iraw)
            ur, uc, uraw = _bf16_mat(f, hdr, f"{pfx}.hc_{kind}_up.weight")
            o.add(dst_prefix + ".input_mix_weight_up.weight", "bf16", ur, uc, uraw)
            g = norm_vec(f, f"{pfx}.hc_{kind}_norm.weight")
            o.add(dst_prefix + ".hc_norm.weight", "f32", 1, g.size, _f32_bytes(g))

        add_hc("attn_hyper_connection", "attn")
        add_hc("mlp_hyper_connection", "ffn")

        # 4. Attention projections + norms
        for s_name, d_name in (
            (f"{pfx}.attn_q.weight", "self_attn.q_proj.weight"),
            (f"{pfx}.attn_k.weight", "self_attn.k_proj.weight"),
            (f"{pfx}.attn_v.weight", "self_attn.v_proj.weight"),
            (f"{pfx}.attn_output.weight", "self_attn.o_proj.weight"),
        ):
            r, c, raw = _q8_0_mat(f, hdr, s_name)
            o.add(d_name, "q8_0", r, c, raw)
        for s_name, d_name in (
            (f"{pfx}.attn_q_norm.weight", "self_attn.q_norm.weight"),
            (f"{pfx}.attn_k_norm.weight", "self_attn.k_norm.weight"),
        ):
            g = norm_vec(f, s_name)
            o.add(d_name, "f32", 1, g.size, _f32_bytes(g))

        # 5. Optional indexer
        if f"{pfx}.indexer.q_proj.weight" in hdr.by_name and f"{pfx}.indexer.k_proj.weight" in hdr.by_name:
            iq = _read_mat(f, hdr, f"{pfx}.indexer.q_proj.weight")
            ik = _read_mat(f, hdr, f"{pfx}.indexer.k_proj.weight")
            iqk = np.vstack([iq, ik])
            o.add("self_attn.indexer.index_qk_proj.weight", "q8_0", iqk.shape[0], iqk.shape[1], quantize_q8_0_exact(iqk))
            qn = norm_vec(f, f"{pfx}.indexer.q_norm.weight")
            kn = norm_vec(f, f"{pfx}.indexer.k_norm.weight")
            o.add("self_attn.indexer.q_layernorm.weight", "f32", 1, qn.size, _f32_bytes(qn))
            o.add("self_attn.indexer.k_layernorm.weight", "f32", 1, kn.size, _f32_bytes(kn))

        # 6. Shared expert + router + shared gate
        for s_name, d_name in (
            (f"{pfx}.ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
            (f"{pfx}.ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
            (f"{pfx}.ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight"),
        ):
            r, c, raw = _q8_0_mat(f, hdr, s_name)
            o.add(d_name, "q8_0", r, c, raw)
        rg_r, rg_c, rg_raw = _bf16_mat(f, hdr, f"{pfx}.ffn_gate_inp.weight")
        o.add("mlp.gate.weight", "bf16", rg_r, rg_c, rg_raw)
        sg = _read_mat(f, hdr, f"{pfx}.ffn_gate_inp_shexp.weight").reshape(-1)
        o.add("mlp.shared_expert_gate.weight", "bf16", 1, sg.size, quantize_bf16_rne(sg))

        o.close()

        # 7. Routed experts -> Q8_0 NativeExpertLayout [gate | up | down] per expert
        gt = hdr.by_name[f"{pfx}.ffn_gate_exps.weight"]
        ut = hdr.by_name[f"{pfx}.ffn_up_exps.weight"]
        dt = hdr.by_name[f"{pfx}.ffn_down_exps.weight"]
        h, ff, ne = gt.dims[0], gt.dims[1], gt.dims[2]
        gu_row = (h // 32) * 34
        d_row = (ff // 32) * 34
        blob = 2 * ff * gu_row + h * d_row

        g_raw = _read_raw(f, hdr, gt.name)
        u_raw = _read_raw(f, hdr, ut.name)
        d_raw = _read_raw(f, hdr, dt.name)
        g_exp_bytes = gt.nbytes // ne
        u_exp_bytes = ut.nbytes // ne
        d_exp_bytes = dt.nbytes // ne

        with open(out / "experts.bin", "wb") as fe:
            for e in range(ne):
                gs = g_raw[e * g_exp_bytes : (e + 1) * g_exp_bytes]
                us = u_raw[e * u_exp_bytes : (e + 1) * u_exp_bytes]
                ds = d_raw[e * d_exp_bytes : (e + 1) * d_exp_bytes]
                gq = gs if gt.type_name == "Q8_0" else quantize_q8_0_exact(dequantize_bytes(gs, gt.type_name))
                uq = us if ut.type_name == "Q8_0" else quantize_q8_0_exact(dequantize_bytes(us, ut.type_name))
                dq = ds if dt.type_name == "Q8_0" else quantize_q8_0_exact(dequantize_bytes(ds, dt.type_name))
                part = gq + uq + dq
                if len(part) != blob:
                    raise RuntimeError(f"MTP expert blob mismatch: {len(part)} != {blob}")
                fe.write(part)

        (out / "experts.txt").write_text(
            f"format native\n"
            f"gu_type 8\n"
            f"d_type 8\n"
            f"n_expert {ne}\n"
            f"n_embd {h}\n"
            f"n_ff {ff}\n"
            f"blob_bytes {blob}\n",
            encoding="utf-8",
        )

    ensure_strata_on_syspath(env)
    from strata_control import prepared_files  # type: ignore
    prepared_files.stamp(out, "mtp_rt")

    if progress_cb:
        progress_cb(f"Packed Qwen4 MTP runtime -> {out} ({time.perf_counter() - t0:.1f}s)")
    return out


def pack_mtp_auto(
    env: StrataEnv,
    mtp_path: str | Path,
    out_dir: str | Path,
    *,
    arch: str = "qwen4exp",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """Accept either an already-packed mtp-rt folder or an MTP GGUF and return the runtime dir."""
    p = Path(mtp_path)
    if p.is_dir():
        if (p / "dense.txt").is_file() and (p / "experts.txt").is_file():
            return p
        raise ValueError(f"{p} is a directory but does not contain dense.txt & experts.txt")
    if not p.is_file():
        raise FileNotFoundError(f"MTP path not found: {p}")

    if arch == "qwen4exp":
        return pack_qwen4_mtp(env, p, out_dir, progress_cb=progress_cb)

    # Non-Qwen4 architectures: delegate to Strata's bundled tools/mtp_rt.py
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(env.python_bin), str(env.tools_dir / "mtp_rt.py"), "--gguf", str(p), "--out", str(out)]
    subprocess.run(cmd, check=True)
    ensure_strata_on_syspath(env)
    from strata_control import prepared_files  # type: ignore
    prepared_files.stamp(out, "mtp_rt")
    if progress_cb:
        progress_cb(f"Packed MTP runtime via tools/mtp_rt.py -> {out}")
    return out
