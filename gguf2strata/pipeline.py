"""End-to-end GGUF -> Strata pipeline: split, LoRA merge, pack, MTP, profile JSON, and serving."""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .gguf_inspect import (
    ARCH_TO_STRATA,
    detect_strata_family,
    find_ple_shard,
    find_shards,
    read_gguf_header,
)
from .lora_merge import LoraSpec, MergeReport, merge_loras_into_gguf
from .mtp_pack import pack_mtp_auto
from .strata_env import StrataEnv, ensure_strata_on_syspath


def slugify(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    out = re.sub(r"[^a-z0-9]+", "-", norm).strip("-")[:40].strip("-")
    return out or "model"


def write_uniform_profile(path: Path, n_layer: int = 40, n_expert: int = 256) -> Path:
    """Write a neutral STRP v1 expert-cache profile (identical to Strata's qwen4_family.write_uniform_profile)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ranked = [(l, e) for e in range(n_expert) for l in range(n_layer)]
    table = [[-1] * n_expert for _ in range(n_layer)]
    for slot, (l, e) in enumerate(ranked):
        table[l][e] = slot
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(b"STRP" + struct.pack("<5I", 1, n_layer, n_expert, len(ranked), len(ranked)))
        for l, e in ranked:
            f.write(struct.pack("<HH", l, e))
        for l in range(n_layer):
            f.write(struct.pack(f"<{n_expert}i", *table[l]))
    tmp.replace(path)
    return path


def _set_arg(args: list[str], flag: str, value: Any) -> list[str]:
    out = list(args)
    if flag in out and out.index(flag) + 1 < len(out):
        out[out.index(flag) + 1] = str(value)
    else:
        out.extend([flag, str(value)])
    return out


def _get_arg(args: list[str], flag: str) -> Optional[str]:
    if flag in args:
        idx = args.index(flag)
        if idx + 1 < len(args) and not str(args[idx + 1]).startswith("--"):
            return str(args[idx + 1])
    return None


def _strip_flag(args: list[str], flag: str, *, has_val: bool = False) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == flag:
            if has_val and i + 1 < len(args) and not str(args[i + 1]).startswith("--"):
                i += 2
            else:
                i += 1
            continue
        out.append(args[i])
        i += 1
    return out


def run_qwen4_split(
    env: StrataEnv,
    shard1: Path,
    out_trunk: Path,
    *,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    out_trunk.parent.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb(f"Splitting Qwen4 GGUF into 40-layer trunk -> {out_trunk} ...")
    cmd = [
        str(env.python_bin),
        str(env.tools_dir / "qwen4_split_gguf.py"),
        "--gguf",
        str(shard1),
        "--out",
        str(out_trunk),
    ]
    subprocess.run(cmd, check=True)
    ensure_strata_on_syspath(env)
    from strata_control import prepared_files  # type: ignore
    prepared_files.stamp(out_trunk, "qwen4_split_gguf")
    return out_trunk


def run_iq_pack(
    env: StrataEnv,
    model_gguf: Path,
    pack_dir: Path,
    *,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    pack_dir.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb(f"Building Strata companion pack -> {pack_dir} ...")
    cmd = [
        str(env.python_bin),
        str(env.tools_dir / "iq_pack.py"),
        "--gguf",
        str(model_gguf),
        "--out",
        str(pack_dir),
        "--compat-bf16",
    ]
    subprocess.run(cmd, check=True)
    ensure_strata_on_syspath(env)
    from strata_control import prepared_files  # type: ignore
    prepared_files.stamp(pack_dir, "iq_pack")
    return pack_dir


@dataclass
class ProfileSummary:
    alias: str
    model_name: str
    display_name: str
    base_family: str
    profile_path: Path
    native_gguf: Optional[str]
    pack_dir: Optional[str]
    ple_gguf: Optional[str]
    mtp_dir: Optional[str]
    spec: Optional[str]
    vision_on: bool
    kv: Optional[str]
    max_context: Optional[str]
    port: int
    custom: bool


def _short_alias(profile_path: Path, cfg: dict[str, Any]) -> str:
    stem = profile_path.stem
    if stem.startswith("strata-"):
        stem = stem[len("strata-"):]
    if "-custom-" in stem:
        return stem.split("-custom-", 1)[1]
    return stem


def list_profiles(env: StrataEnv) -> list[ProfileSummary]:
    out: list[ProfileSummary] = []
    if not env.install_dir.is_dir():
        return out
    for p in sorted(env.install_dir.glob("strata-*.json")):
        try:
            cfg = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(cfg, dict) or "args" not in cfg:
            continue
        args = [str(x) for x in cfg.get("args", [])]
        out.append(
            ProfileSummary(
                alias=_short_alias(p, cfg),
                model_name=str(cfg.get("model_name", p.stem)),
                display_name=str(cfg.get("display_name", cfg.get("model_name", p.stem))),
                base_family=str(cfg.get("base_family", "")),
                profile_path=p,
                native_gguf=_get_arg(args, "--native"),
                pack_dir=_get_arg(args, "--pack"),
                ple_gguf=_get_arg(args, "--ple-gguf"),
                mtp_dir=_get_arg(args, "--mtp"),
                spec=_get_arg(args, "--spec"),
                vision_on=("--vision" in args and isinstance(cfg.get("vision"), dict)),
                kv=_get_arg(args, "--kv"),
                max_context=_get_arg(args, "--max-context"),
                port=int(cfg.get("port", 9931)),
                custom=bool(cfg.get("custom", False)),
            )
        )
    return out


def resolve_profile(env: StrataEnv, ref: str) -> ProfileSummary:
    p = Path(ref).expanduser()
    if p.is_file() and p.suffix == ".json":
        cfg = json.loads(p.read_text(encoding="utf-8"))
        args = [str(x) for x in cfg.get("args", [])]
        return ProfileSummary(
            alias=_short_alias(p, cfg),
            model_name=str(cfg.get("model_name", p.stem)),
            display_name=str(cfg.get("display_name", cfg.get("model_name", p.stem))),
            base_family=str(cfg.get("base_family", "")),
            profile_path=p,
            native_gguf=_get_arg(args, "--native"),
            pack_dir=_get_arg(args, "--pack"),
            ple_gguf=_get_arg(args, "--ple-gguf"),
            mtp_dir=_get_arg(args, "--mtp"),
            spec=_get_arg(args, "--spec"),
            vision_on=("--vision" in args and isinstance(cfg.get("vision"), dict)),
            kv=_get_arg(args, "--kv"),
            max_context=_get_arg(args, "--max-context"),
            port=int(cfg.get("port", 9931)),
            custom=bool(cfg.get("custom", False)),
        )

    profiles = list_profiles(env)
    q = ref.strip().lower()
    q_slug = slugify(ref)
    for prof in profiles:
        if q in (
            prof.alias.lower(),
            prof.model_name.lower(),
            prof.display_name.lower(),
            prof.profile_path.stem.lower(),
        ) or q_slug == prof.alias.lower():
            return prof

    # Substring fallback if unambiguous
    matches = [
        prof for prof in profiles
        if q in prof.alias.lower() or q in prof.display_name.lower() or q in prof.model_name.lower()
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(m.alias for m in matches)
        raise ValueError(f"Ambiguous profile '{ref}'; matches: {names}")

    avail = ", ".join(pr.alias for pr in profiles) or "(none)"
    raise FileNotFoundError(f"Profile '{ref}' not found. Available profiles: {avail}")


def _build_vision_block(
    env: StrataEnv,
    exe_spec: str,
    mmproj: Path,
    model_gguf: Path,
    *,
    min_tokens: int = 2048,
    max_tokens: int = 4096,
    gpu: bool = True,
    threads: int = 8,
) -> dict[str, Any]:
    vis_exe = env.vision_exe_for(exe_spec)
    if not vis_exe:
        raise RuntimeError(
            f"Could not locate strata-vision binary for {exe_spec}. "
            "Check your Strata engine installation or omit --mmproj."
        )
    if max_tokens > 0 and max_tokens < min_tokens:
        max_tokens = min_tokens
    block: dict[str, Any] = {
        "exe": str(vis_exe),
        "mmproj": str(mmproj),
        "model": str(model_gguf),
        "gpu": bool(gpu),
        "min_tokens": int(min_tokens),
        "max_tokens": int(max_tokens),
        "threads": int(threads),
    }
    if env.is_amd_rx6000 and gpu:
        block["env"] = {"GPU_MAX_HW_QUEUES": "1"}
    return block


@dataclass
class ImportResult:
    profile_path: Path
    alias: str
    model_name: str
    model_gguf: Path
    pack_dir: Path
    mtp_dir: Optional[Path]
    merge_report: Optional[MergeReport]


def import_model(
    env: StrataEnv,
    gguf_path: str | Path,
    *,
    name: str,
    out_dir: Optional[str | Path] = None,
    loras: Optional[list[LoraSpec]] = None,
    ple_gguf: Optional[str | Path] = None,
    mtp: Optional[str | Path] = None,
    mmproj: Optional[str | Path] = None,
    port: int = 9931,
    max_context: int = 131072,
    kv: str = "fp16",
    kv_resident: int = 32768,
    prefill: int = 4096,
    vram_reserve_mib: int = 512,
    spec: int = 3,
    spec_min_p: Optional[float] = 0.5,
    vision_min_tokens: int = 2048,
    vision_max_tokens: int = 4096,
    allowed_hosts: Optional[list[str]] = None,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    fallback_dtype: Optional[str] = None,
    workers: int = 0,
    allow_partial_lora: bool = False,
    overwrite: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> ImportResult:
    """Import any Strata-supported GGUF (with optional LoRAs, MTP, and vision) into a ready-to-serve profile."""
    src = Path(gguf_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Model GGUF not found: {src}")

    hdr = read_gguf_header(src)
    if hdr.is_lora:
        raise ValueError(f"{src.name} is a LoRA adapter, not a base model. Pass it via --lora.")
    if hdr.is_mmproj:
        raise ValueError(f"{src.name} is a vision projector (mmproj), not a base model. Pass it via --mmproj.")

    family = detect_strata_family(hdr)
    if family is None:
        supported = ", ".join(sorted(ARCH_TO_STRATA.keys()))
        raise ValueError(
            f"Architecture '{hdr.architecture}' in {src.name} does not have a known Strata engine. "
            f"Strata currently supports GGUFs with architectures: {supported}"
        )

    slug = slugify(name)
    base_family = family["base_family"]
    model_name = f"{base_family}-custom-{slug}"
    profile_path = env.install_dir / f"strata-{model_name}.json"
    if profile_path.exists() and not overwrite:
        raise FileExistsError(
            f"Profile already exists at {profile_path}. Pick another --name or pass --overwrite."
        )

    work_dir = Path(out_dir).expanduser().resolve() / slug if out_dir else (src.parent / f"strata-{slug}")
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Discover shards & PLE shard
    shards = find_shards(src)
    missing_shards = [s for s in shards if not s.is_file()]
    if missing_shards:
        raise FileNotFoundError(f"Missing model shard(s): {', '.join(str(s) for s in missing_shards)}")

    resolved_ple: Optional[Path] = Path(ple_gguf).expanduser().resolve() if ple_gguf else find_ple_shard(shards)
    if resolved_ple and not resolved_ple.is_file():
        raise FileNotFoundError(f"PLE GGUF not found: {resolved_ple}")

    # 2. Optional Qwen4 trunk split
    active_gguf = shards[0]
    if family["supports_split_trunk"] and hdr.needs_qwen4_split:
        trunk_path = work_dir / f"trunk40-{slug}.gguf"
        active_gguf = run_qwen4_split(env, shards[0], trunk_path, progress_cb=progress_cb)
        # If no explicit PLE was passed and shard 2 held the PLE table, find_ple_shard already caught it.
        if resolved_ple is None and hdr.has_ple_table:
            resolved_ple = shards[0]

    # 3. Optional LoRA merge
    merge_report: Optional[MergeReport] = None
    if loras:
        merged_path = work_dir / f"{active_gguf.stem}-merged.gguf"
        if active_gguf.parent == work_dir and active_gguf.name.startswith("trunk40-"):
            merged_path = work_dir / f"trunk40-{slug}-lora.gguf"
        merge_report = merge_loras_into_gguf(
            active_gguf,
            loras,
            merged_path,
            fallback_dtype=fallback_dtype,
            workers=workers,
            allow_partial=allow_partial_lora,
            progress_cb=progress_cb,
        )
        active_gguf = merged_path

    # 4. Build Strata companion pack folder (dense.bin, index.txt, native_experts.txt, tokenizer/)
    pack_dir = run_iq_pack(env, active_gguf, work_dir / "pack", progress_cb=progress_cb)

    # 5. Expert profile
    if hdr.architecture == "qwen4exp":
        n_layers = hdr.block_count or 40
        if n_layers > 40:
            n_layers = 40
        n_experts = hdr.expert_count or 256
        expert_profile = write_uniform_profile(
            work_dir / f"expert-profile-{n_layers}x{n_experts}.bin",
            n_layer=n_layers,
            n_expert=n_experts,
        )
    else:
        default_prof = env.control_dir / "data" / "expert-profile.bin"
        if default_prof.is_file():
            expert_profile = default_prof
        else:
            expert_profile = write_uniform_profile(
                work_dir / "expert-profile.bin",
                n_layer=hdr.block_count or 48,
                n_expert=hdr.expert_count or 256,
            )

    # 6. Optional MTP packing
    mtp_rt_dir: Optional[Path] = None
    if mtp:
        mtp_rt_dir = pack_mtp_auto(
            env,
            mtp,
            work_dir / "mtp-rt",
            arch=hdr.architecture,
            progress_cb=progress_cb,
        )

    # 7. Assemble engine args
    args: list[str] = [
        "--pack", str(pack_dir),
        "--native", str(active_gguf),
    ]
    if family["needs_native_dense_gguf"]:
        args.extend(["--native-dense-gguf", str(active_gguf)])
    if resolved_ple:
        args.extend(["--ple-gguf", str(resolved_ple)])
    args.extend([
        "--expert-profile", str(expert_profile),
        "--expert-cache", "auto",
        "--prefill", str(prefill),
        "--vram-reserve-mib", str(vram_reserve_mib),
        "--kv", str(kv),
    ])
    if mtp_rt_dir:
        args.extend(["--mtp", str(mtp_rt_dir), "--spec", str(spec)])
        if spec_min_p is not None and spec >= 3:
            args.extend(["--spec-min-p", str(spec_min_p)])
    else:
        # Strata's native qwen4 engine requires --spec >= 2 even without MTP
        if hdr.architecture == "qwen4exp":
            args.extend(["--spec", "2"])

    args.extend(["--max-context", str(max_context)])
    if kv_resident and kv_resident > 0 and max_context >= 65536:
        args.extend(["--kv-resident", str(kv_resident)])

    vision_block: Optional[dict[str, Any]] = None
    mmproj_path: Optional[Path] = None
    if mmproj:
        mmproj_path = Path(mmproj).expanduser().resolve()
        if not mmproj_path.is_file():
            raise FileNotFoundError(f"mmproj GGUF not found: {mmproj_path}")
        vision_block = _build_vision_block(
            env,
            family["exe"],
            mmproj_path,
            active_gguf,
            min_tokens=vision_min_tokens,
            max_tokens=vision_max_tokens,
        )
        args.append("--vision")

    cfg: dict[str, Any] = {
        "exe": family["exe"],
        "args": list(args),
        "cwd": str(env.control_dir),
        "tokenizer": str(pack_dir / "tokenizer"),
        "model_name": model_name,
        "log": str(env.install_dir / f"strata-{model_name}.log"),
        "lib_dirs": [],
        "port": int(port),
        "drafting": "on" if mtp_rt_dir else "off",
        "effort": "xhigh",
        "thinking": "on",
        "ui_thinking_written": "on",
        "answer_room": False,
        "sampling": {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "repetition_penalty": repetition_penalty,
        },
        "backend": env.backend,
        "own_gguf_dir": str(work_dir),
        "own_gguf_files": {
            "shard1": str(active_gguf),
            **({"shard2": str(resolved_ple)} if resolved_ple else {}),
            **({"mmproj": str(mmproj_path)} if mmproj_path else {}),
        },
        "gpu": 0,
        "gpus_asked": True,
        "shape_title": family["shape_title"],
        "custom": True,
        "display_name": name,
        "base_family": base_family,
        "base_model": "custom",
        "custom_bytes": active_gguf.stat().st_size,
        "custom_source": str(work_dir),
        "args_written": list(args),
        "mtp": bool(mtp_rt_dir),
        "state_epoch": 1,
    }
    if family["arch"]:
        cfg["arch"] = family["arch"]
    if allowed_hosts:
        cfg["allowed_hosts"] = list(allowed_hosts)
    if vision_block:
        cfg["vision"] = vision_block
    if hdr.architecture == "qwen4exp" and mtp_rt_dir:
        cfg["qwen4_mtp_spec"] = int(spec)

    profile_path.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    if progress_cb:
        progress_cb(f"Wrote Strata profile -> {profile_path}")

    return ImportResult(
        profile_path=profile_path,
        alias=slug,
        model_name=model_name,
        model_gguf=active_gguf,
        pack_dir=pack_dir,
        mtp_dir=mtp_rt_dir,
        merge_report=merge_report,
    )


def apply_lora_to_model(
    env: StrataEnv,
    base_ref: str,
    loras: list[LoraSpec],
    *,
    name: str,
    inherit_profile: Optional[str] = None,
    out_dir: Optional[str | Path] = None,
    fallback_dtype: Optional[str] = None,
    workers: int = 0,
    allow_partial_lora: bool = False,
    overwrite: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> ImportResult:
    """Apply 1+ LoRAs onto an existing Strata profile (or raw trunk GGUF inheriting a profile's settings)."""
    base_path_cand = Path(base_ref).expanduser()
    inherited_cfg: Optional[dict[str, Any]] = None

    if base_path_cand.is_file() and base_path_cand.suffix.lower() == ".gguf":
        base_gguf = base_path_cand.resolve()
        if inherit_profile:
            prof = resolve_profile(env, inherit_profile)
            inherited_cfg = json.loads(prof.profile_path.read_text(encoding="utf-8"))
        else:
            # Auto-inherit from the first profile matching the same architecture if available
            hdr = read_gguf_header(base_gguf)
            fam = detect_strata_family(hdr)
            if fam:
                for pr in list_profiles(env):
                    if pr.base_family == fam["base_family"]:
                        inherited_cfg = json.loads(pr.profile_path.read_text(encoding="utf-8"))
                        if progress_cb:
                            progress_cb(f"Inheriting PLE/MTP/vision/server settings from profile '{pr.alias}'")
                        break
    else:
        prof = resolve_profile(env, base_ref)
        inherited_cfg = json.loads(prof.profile_path.read_text(encoding="utf-8"))
        if not prof.native_gguf:
            raise ValueError(f"Profile '{prof.alias}' has no --native GGUF in args")
        base_gguf = Path(prof.native_gguf).resolve()

    if inherited_cfg is None:
        # Standalone GGUF with no inherited profile -> run standard import_model with loras!
        return import_model(
            env,
            base_gguf,
            name=name,
            out_dir=out_dir,
            loras=loras,
            fallback_dtype=fallback_dtype,
            workers=workers,
            allow_partial_lora=allow_partial_lora,
            overwrite=overwrite,
            progress_cb=progress_cb,
        )

    slug = slugify(name)
    base_family = str(inherited_cfg.get("base_family", "qwen4-35b-a3b"))
    model_name = f"{base_family}-custom-{slug}"
    profile_path = env.install_dir / f"strata-{model_name}.json"
    if profile_path.exists() and not overwrite:
        raise FileExistsError(
            f"Profile already exists at {profile_path}. Pick another --name or pass --overwrite."
        )

    work_dir = (
        Path(out_dir).expanduser().resolve() / slug
        if out_dir
        else (base_gguf.parent / f"strata-{slug}")
    )
    work_dir.mkdir(parents=True, exist_ok=True)

    merged_gguf = work_dir / f"{slug}.gguf"
    merge_report = merge_loras_into_gguf(
        base_gguf,
        loras,
        merged_gguf,
        fallback_dtype=fallback_dtype,
        workers=workers,
        allow_partial=allow_partial_lora,
        progress_cb=progress_cb,
    )
    pack_dir = run_iq_pack(env, merged_gguf, work_dir / "pack", progress_cb=progress_cb)

    # Clone inherited config cleanly and swap ONLY the model + pack + identity fields
    cfg = copy.deepcopy(inherited_cfg)
    for key in ("args", "args_written"):
        if isinstance(cfg.get(key), list):
            a = [str(x) for x in cfg[key]]
            a = _set_arg(a, "--pack", str(pack_dir))
            a = _set_arg(a, "--native", str(merged_gguf))
            if "--native-dense-gguf" in a:
                a = _set_arg(a, "--native-dense-gguf", str(merged_gguf))
            cfg[key] = a

    cfg["tokenizer"] = str(pack_dir / "tokenizer")
    cfg["model_name"] = model_name
    cfg["display_name"] = name
    cfg["custom"] = True
    cfg["log"] = str(env.install_dir / f"strata-{model_name}.log")
    cfg["custom_bytes"] = merged_gguf.stat().st_size
    cfg["custom_source"] = str(work_dir)
    cfg["own_gguf_dir"] = str(work_dir)
    if isinstance(cfg.get("own_gguf_files"), dict):
        cfg["own_gguf_files"]["shard1"] = str(merged_gguf)
    if isinstance(cfg.get("vision"), dict):
        cfg["vision"]["model"] = str(merged_gguf)

    profile_path.write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    if progress_cb:
        progress_cb(f"Wrote Strata profile -> {profile_path}")

    mtp_str = _get_arg([str(x) for x in cfg.get("args", [])], "--mtp")
    return ImportResult(
        profile_path=profile_path,
        alias=slug,
        model_name=model_name,
        model_gguf=merged_gguf,
        pack_dir=pack_dir,
        mtp_dir=Path(mtp_str) if mtp_str else None,
        merge_report=merge_report,
    )


def _find_default_loop_adapter(cfg: dict[str, Any]) -> Optional[Path]:
    """Auto-discover a Qwen4 Loop safetensors adapter from the profile or nearby prepared folders."""
    saved = cfg.get("qwen4_loop")
    if saved and Path(str(saved)).is_file():
        return Path(str(saved))
    args = [str(x) for x in cfg.get("args", [])]
    from_arg = _get_arg(args, "--loop-adapter")
    if from_arg and Path(from_arg).is_file():
        return Path(from_arg)

    search_dirs: list[Path] = []
    for flag in ("--expert-profile", "--mtp", "--native", "--ple-gguf"):
        val = _get_arg(args, flag)
        if val:
            vp = Path(val)
            d = vp if vp.is_dir() else vp.parent
            for cand_dir in (d, d.parent):
                if cand_dir.is_dir() and cand_dir not in search_dirs:
                    search_dirs.append(cand_dir)

    for d in search_dirs:
        matches = sorted(d.glob("*[Ll]oop*.safetensors"))
        if matches:
            return matches[0]
    return None


def serve_profile(
    env: StrataEnv,
    ref: str,
    *,
    port: Optional[int] = None,
    host: Optional[str] = None,
    vision: Optional[bool] = None,
    min_tokens: Optional[int] = None,
    max_tokens: Optional[int] = None,
    mtp: Optional[str] = None,
    spec: Optional[int] = None,
    spec_min_p: Optional[float] = None,
    kv: Optional[str] = None,
    max_context: Optional[int] = None,
    kv_resident: Optional[int] = None,
    loop: Optional[bool] = None,
    loop_adapter: Optional[str] = None,
    loop_passes: Optional[int] = None,
    loop_coda: Optional[str] = None,
    loop_cd_omega: Optional[float] = None,
    extra_args: Optional[list[str]] = None,
) -> int:
    prof = resolve_profile(env, ref)
    passthrough = list(extra_args or [])
    if host:
        passthrough = ["--host", host] + passthrough

    loop_requested = (
        loop is True
        or loop_adapter is not None
        or loop_passes is not None
        or loop_coda is not None
        or loop_cd_omega is not None
    )

    has_override = any(
        v is not None
        for v in (
            port, vision, min_tokens, max_tokens, mtp, spec, spec_min_p,
            kv, max_context, kv_resident, loop, loop_adapter, loop_passes,
            loop_coda, loop_cd_omega,
        )
    )

    if not has_override:
        cmd = [str(env.strata_bin), "serve", "--profile", str(prof.profile_path), *passthrough]
        os.execv(str(env.strata_bin), cmd)

    cfg = json.loads(prof.profile_path.read_text(encoding="utf-8"))
    if port is not None:
        cfg["port"] = int(port)

    if vision is False:
        cfg.pop("vision", None)
        for key in ("args", "args_written"):
            if isinstance(cfg.get(key), list):
                cfg[key] = _strip_flag(cfg[key], "--vision", has_val=False)
    elif vision is True or min_tokens is not None or max_tokens is not None:
        v = cfg.get("vision") or {}
        if min_tokens is not None:
            v["min_tokens"] = int(min_tokens)
        if max_tokens is not None:
            v["max_tokens"] = int(max_tokens)
        if v.get("min_tokens") and v.get("max_tokens") and int(v["max_tokens"]) > 0 and int(v["max_tokens"]) < int(v["min_tokens"]):
            v["max_tokens"] = int(v["min_tokens"])
        if v:
            cfg["vision"] = v
            for key in ("args", "args_written"):
                if isinstance(cfg.get(key), list) and "--vision" not in cfg[key]:
                    cfg[key].append("--vision")

    if mtp is not None:
        if mtp.lower() in ("off", "none", "false"):
            cfg["mtp"] = False
            cfg["drafting"] = "off"
            for key in ("args", "args_written"):
                if isinstance(cfg.get(key), list):
                    a = _strip_flag(cfg[key], "--mtp", has_val=True)
                    a = _strip_flag(a, "--spec-min-p", has_val=True)
                    if cfg.get("arch") == "qwen4exp_q4_lite":
                        a = _set_arg(a, "--spec", 2)
                    cfg[key] = a
        else:
            cfg["mtp"] = True
            cfg["drafting"] = "on"
            for key in ("args", "args_written"):
                if isinstance(cfg.get(key), list):
                    cfg[key] = _set_arg(cfg[key], "--mtp", mtp)

    if spec is not None:
        if cfg.get("arch") == "qwen4exp_q4_lite":
            cfg["qwen4_mtp_spec"] = int(spec)
        for key in ("args", "args_written"):
            if isinstance(cfg.get(key), list):
                cfg[key] = _set_arg(cfg[key], "--spec", int(spec))

    if spec_min_p is not None:
        for key in ("args", "args_written"):
            if isinstance(cfg.get(key), list):
                cfg[key] = _set_arg(cfg[key], "--spec-min-p", spec_min_p)

    if kv is not None:
        for key in ("args", "args_written"):
            if isinstance(cfg.get(key), list):
                cfg[key] = _set_arg(cfg[key], "--kv", kv)

    if max_context is not None:
        for key in ("args", "args_written"):
            if isinstance(cfg.get(key), list):
                cfg[key] = _set_arg(cfg[key], "--max-context", int(max_context))

    if kv_resident is not None:
        for key in ("args", "args_written"):
            if isinstance(cfg.get(key), list):
                if kv_resident <= 0:
                    cfg[key] = _strip_flag(cfg[key], "--kv-resident", has_val=True)
                else:
                    cfg[key] = _set_arg(cfg[key], "--kv-resident", int(kv_resident))

    if loop is False:
        cfg.pop("qwen4_loop", None)
        for key in ("args", "args_written"):
            if isinstance(cfg.get(key), list):
                a = _strip_flag(cfg[key], "--loop-adapter", has_val=True)
                a = _strip_flag(a, "--loop-passes", has_val=True)
                a = _strip_flag(a, "--loop-coda", has_val=True)
                a = _strip_flag(a, "--loop-cd-omega", has_val=True)
                cfg[key] = a
    elif loop_requested:
        adapter_path = Path(loop_adapter).expanduser().resolve() if loop_adapter else _find_default_loop_adapter(cfg)
        if not adapter_path or not adapter_path.is_file():
            raise FileNotFoundError(
                "Could not locate a Qwen4 Loop adapter (*.safetensors). "
                "Pass --loop-adapter /path/to/Qwen4-35B-A3B-Loop.safetensors."
            )
        passes = int(loop_passes) if loop_passes is not None else 2
        coda = loop_coda or "universal"
        cfg["qwen4_loop"] = str(adapter_path)
        cfg["mtp"] = False
        cfg["drafting"] = "off"
        for key in ("args", "args_written"):
            if isinstance(cfg.get(key), list):
                a = _strip_flag(cfg[key], "--mtp", has_val=True)
                a = _strip_flag(a, "--spec-min-p", has_val=True)
                a = _set_arg(a, "--spec", 2)
                a = _set_arg(a, "--loop-adapter", str(adapter_path))
                a = _set_arg(a, "--loop-passes", passes)
                a = _set_arg(a, "--loop-coda", coda)
                if loop_cd_omega is not None:
                    a = _set_arg(a, "--loop-cd-omega", loop_cd_omega)
                cfg[key] = a

    runtime_dir = Path(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir())
    tmp_profile = runtime_dir / f"gguf2strata-active-{prof.alias}.json"
    fd = os.open(tmp_profile, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)

    cmd = [str(env.strata_bin), "serve", "--profile", str(tmp_profile), *passthrough]
    os.execv(str(env.strata_bin), cmd)
    return 0


def remove_profile(env: StrataEnv, ref: str, *, delete_files: bool = False) -> Path:
    """Remove a Strata custom profile JSON (never deletes model weights unless delete_files=True)."""
    prof = resolve_profile(env, ref)
    if not prof.custom:
        raise ValueError(f"Refusing to remove non-custom Strata profile '{prof.alias}'")
    cfg = json.loads(prof.profile_path.read_text(encoding="utf-8"))
    prof.profile_path.unlink()
    if delete_files:
        src_dir = cfg.get("custom_source")
        if src_dir and Path(src_dir).is_dir():
            shutil.rmtree(src_dir)
    return prof.profile_path
