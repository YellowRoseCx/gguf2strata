"""Command-line interface for gguf2strata."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .gguf_inspect import (
    detect_strata_family,
    find_ple_shard,
    find_shards,
    read_gguf_header,
    summarize_lora,
)
from .lora_merge import LoraSpec, merge_loras_into_gguf
from .pipeline import (
    apply_lora_to_model,
    import_model,
    list_profiles,
    remove_profile,
    serve_profile,
)
from .strata_env import discover_strata, format_env_summary


def _parse_lora_arg(raw: str, default_scale: float = 1.0) -> LoraSpec:
    """Parse `<path>` or `<path>:<scale>` cleanly (handling Windows drive letters safely)."""
    p = Path(raw).expanduser()
    if p.exists():
        return LoraSpec(path=p.resolve(), scale=default_scale)
    if ":" in raw:
        head, tail = raw.rsplit(":", 1)
        try:
            scale = float(tail)
            hp = Path(head).expanduser()
            if hp.exists():
                return LoraSpec(path=hp.resolve(), scale=scale)
        except ValueError:
            pass
    return LoraSpec(path=p.resolve(), scale=default_scale)


def _log(msg: str) -> None:
    print(f"[gguf2strata] {msg}", flush=True)


def _cmd_doctor(args: argparse.Namespace) -> int:
    env = discover_strata(args.strata_home)
    print(format_env_summary(env))
    profs = list_profiles(env)
    print(f"Profiles found:   {len(profs)}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    p = Path(args.file).expanduser()
    if not p.is_file():
        print(f"Error: file not found: {p}", file=sys.stderr)
        return 1
    hdr = read_gguf_header(p)
    print(f"File:          {p}")
    print(f"Size:          {hdr.file_size / (1024**3):.2f} GiB ({hdr.file_size:,} bytes)")
    print(f"GGUF version:  v{hdr.version} | tensors: {hdr.n_tensors} | alignment: {hdr.alignment}")
    print(f"Type:          {hdr.general_type}")
    print(f"Architecture:  {hdr.architecture or '(none)'}")
    if hdr.is_lora:
        info = summarize_lora(hdr)
        print(f"LoRA name:     {info['name']}")
        print(f"LoRA alpha:    {info['alpha']} | ranks: {info['ranks']} | targets: {info['target_count']}")
        print("Target patterns:")
        for pat, d in info["patterns"].items():
            print(f"  {pat:42s} x{d['count']:<3d}  A={list(d['lora_a_dims'])}  B={list(d['lora_b_dims'])}  ({d['type']})")
        return 0

    if hdr.is_mmproj:
        print(f"Vision mmproj: {hdr.metadata.get('clip.projector_type', 'yes')}")
        return 0

    if hdr.is_mtp_sidecar:
        print("Role:          MTP speculative draft sidecar")
        return 0

    fam = detect_strata_family(hdr)
    if fam:
        print(f"Strata family: {fam['shape_title']} ({fam['base_family']}, engine={fam['exe']})")
    else:
        print("Strata family: NOT SUPPORTED by Strata's compiled engines")

    shards = find_shards(p)
    if len(shards) > 1:
        present = sum(1 for s in shards if s.is_file())
        print(f"Shards:        {present}/{len(shards)} present")
    ple = find_ple_shard(shards)
    print(f"PLE table:     {ple if ple else 'not in these shard(s)'}")
    if hdr.architecture == "qwen4exp":
        print(f"Qwen4 split:   {'needed (unsplit llama.cpp layout)' if hdr.needs_qwen4_split else 'already split (40-layer trunk)'}")

    type_counts: dict[str, int] = {}
    for t in hdr.tensors:
        type_counts[t.type_name] = type_counts.get(t.type_name, 0) + 1
    print("Tensor dtypes: " + ", ".join(f"{k}:{v}" for k, v in sorted(type_counts.items())))
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    env = discover_strata(args.strata_home)
    profs = list_profiles(env)
    if not profs:
        print(f"No Strata profiles found in {env.install_dir}")
        return 0
    print(f"{'ALIAS':34s} {'FAMILY':18s} {'PORT':5s} {'KV':5s} {'CTX':7s} {'VIS':4s} {'MTP':5s}")
    print("-" * 84)
    for pr in profs:
        vis = "on" if pr.vision_on else "off"
        mtp = f"s{pr.spec}" if pr.mtp_dir else "off"
        print(
            f"{pr.alias[:34]:34s} {pr.base_family[:18]:18s} {str(pr.port):5s} "
            f"{(pr.kv or '-'):5s} {(pr.max_context or '-'):7s} {vis:4s} {mtp:5s}"
        )
        if args.verbose:
            print(f"    profile: {pr.profile_path}")
            print(f"    gguf:    {pr.native_gguf}")
            print(f"    pack:    {pr.pack_dir}")
            if pr.mtp_dir:
                print(f"    mtp:     {pr.mtp_dir}")
    return 0


def _cmd_merge_lora(args: argparse.Namespace) -> int:
    loras = [_parse_lora_arg(raw, args.lora_scale) for raw in args.lora]
    rep = merge_loras_into_gguf(
        args.base_gguf,
        loras,
        args.out,
        fallback_dtype=args.fallback_dtype,
        workers=args.workers,
        allow_partial=args.allow_partial,
        progress_cb=_log,
    )
    print(
        f"Done in {rep.elapsed_sec:.1f}s: merged {rep.merged_tensors}/{rep.total_tensors} tensors "
        f"-> {rep.out_path}"
    )
    if rep.fallback_retyped:
        print(f"  ({len(rep.fallback_retyped)} tensors re-encoded using --fallback-dtype {args.fallback_dtype})")
    return 0


def _cmd_import(args: argparse.Namespace) -> int:
    env = discover_strata(args.strata_home)
    loras = [_parse_lora_arg(raw, args.lora_scale) for raw in (args.lora or [])]
    res = import_model(
        env,
        args.gguf,
        name=args.name,
        out_dir=args.out_dir,
        loras=loras or None,
        ple_gguf=args.ple_gguf,
        mtp=args.mtp,
        mmproj=args.mmproj,
        port=args.port,
        max_context=args.ctx,
        kv=args.kv,
        kv_resident=args.kv_resident,
        prefill=args.prefill,
        vram_reserve_mib=args.vram_reserve_mib,
        spec=args.spec,
        spec_min_p=args.spec_min_p,
        vision_min_tokens=args.vision_min_tokens,
        vision_max_tokens=args.vision_max_tokens,
        allowed_hosts=args.allowed_host,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        repetition_penalty=args.repetition_penalty,
        fallback_dtype=args.fallback_dtype,
        workers=args.workers,
        allow_partial_lora=args.allow_partial_lora,
        overwrite=args.overwrite,
        progress_cb=_log,
    )
    print("\nReady to serve!")
    print(f"  Alias:   {res.alias}")
    print(f"  Profile: {res.profile_path}")
    print(f"  GGUF:    {res.model_gguf}")
    print(f"  Pack:    {res.pack_dir}")
    print(f"\nRun with:\n  gguf2strata serve {res.alias}")
    return 0


def _cmd_apply_lora(args: argparse.Namespace) -> int:
    env = discover_strata(args.strata_home)
    loras = [_parse_lora_arg(raw, args.lora_scale) for raw in args.lora]
    res = apply_lora_to_model(
        env,
        args.base,
        loras,
        name=args.name,
        inherit_profile=args.inherit,
        out_dir=args.out_dir,
        fallback_dtype=args.fallback_dtype,
        workers=args.workers,
        allow_partial_lora=args.allow_partial_lora,
        overwrite=args.overwrite,
        progress_cb=_log,
    )
    print("\nLoRA merged & packed into Strata!")
    print(f"  Alias:   {res.alias}")
    print(f"  Profile: {res.profile_path}")
    print(f"  GGUF:    {res.model_gguf}")
    print(f"  Pack:    {res.pack_dir}")
    print(f"\nRun with:\n  gguf2strata serve {res.alias}")
    return 0


def _cmd_serve(args: argparse.Namespace, extra: list[str]) -> int:
    env = discover_strata(args.strata_home)
    vision = None
    if args.no_vision:
        vision = False
    elif args.vision:
        vision = True
    loop = None
    if args.no_loop:
        loop = False
    elif args.loop:
        loop = True
    mtp = "off" if args.no_mtp else args.mtp
    return serve_profile(
        env,
        args.model,
        port=args.port,
        host=args.host,
        vision=vision,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        mtp=mtp,
        spec=args.spec,
        spec_min_p=args.spec_min_p,
        kv=args.kv,
        max_context=args.ctx,
        kv_resident=args.kv_resident,
        loop=loop,
        loop_adapter=args.loop_adapter,
        loop_passes=args.loop_passes,
        loop_coda=args.loop_coda,
        loop_cd_omega=args.loop_cd_omega,
        extra_args=extra,
    )


def _cmd_remove(args: argparse.Namespace) -> int:
    env = discover_strata(args.strata_home)
    removed = remove_profile(env, args.model, delete_files=args.delete_files)
    print(f"Removed Strata profile: {removed}")
    if args.delete_files:
        print("Also deleted its prepared model/pack directory.")
    else:
        print("(Model weights and pack folder were kept on disk; pass --delete-files to also remove them.)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gguf2strata",
        description="Easy GGUF + LoRA to Strata pipeline (inspect, merge LoRAs, pack, configure, and serve).",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--strata-home", default=None, help="Override Strata data directory (default: auto-detect)")

    sub = p.add_subparsers(dest="cmd", required=True)

    # doctor
    sp = sub.add_parser("doctor", help="Show detected Strata installation, engines, and backend")
    sp.set_defaults(func=_cmd_doctor)

    # inspect
    sp = sub.add_parser("inspect", help="Inspect any model or LoRA GGUF file")
    sp.add_argument("file", help="Path to .gguf file")
    sp.set_defaults(func=_cmd_inspect)

    # list
    sp = sub.add_parser("list", help="List all installed Strata model profiles")
    sp.add_argument("-v", "--verbose", action="store_true", help="Show full paths to JSON, GGUF, pack, and MTP")
    sp.set_defaults(func=_cmd_list)

    # merge-lora (standalone GGUF LoRA merger)
    sp = sub.add_parser("merge-lora", help="Merge one or more GGUF LoRAs directly into a GGUF file")
    sp.add_argument("base_gguf", help="Base model GGUF")
    sp.add_argument("--lora", action="append", required=True, help="LoRA GGUF path (or path:scale); repeatable")
    sp.add_argument("--lora-scale", type=float, default=1.0, help="Default LoRA multiplier (default: 1.0)")
    sp.add_argument("--out", required=True, help="Output merged GGUF path")
    sp.add_argument("--fallback-dtype", default=None, help="Fallback dtype (e.g. Q8_0) for i-quant tensors")
    sp.add_argument("--workers", type=int, default=0, help="Worker threads (default: auto)")
    sp.add_argument("--allow-partial", action="store_true", help="Allow LoRA targets missing from base GGUF")
    sp.set_defaults(func=_cmd_merge_lora)

    # import
    sp = sub.add_parser("import", help="Import any Strata-supported GGUF (with optional LoRA/MTP/vision)")
    sp.add_argument("gguf", help="Path to model GGUF (shard 1 if multi-shard, or pre-split trunk)")
    sp.add_argument("--name", required=True, help="Short friendly name for this model (e.g. my-qwen4-q8)")
    sp.add_argument("--out-dir", default=None, help="Directory to store prepared GGUF/pack files (default: beside input)")
    sp.add_argument("--lora", action="append", default=None, help="LoRA GGUF path (or path:scale); repeatable")
    sp.add_argument("--lora-scale", type=float, default=1.0, help="Default LoRA multiplier (default: 1.0)")
    sp.add_argument("--ple-gguf", default=None, help="Shard holding per_layer_token_embd.weight (auto-detected if beside shard 1)")
    sp.add_argument("--mtp", default=None, help="MTP draft GGUF (BF16 or Q8_0) or existing mtp-rt folder")
    sp.add_argument("--mmproj", default=None, help="Vision mmproj GGUF file")
    sp.add_argument("--port", type=int, default=9931, help="Default server port (default: 9931)")
    sp.add_argument("--ctx", type=int, default=131072, help="Max context tokens (default: 131072)")
    sp.add_argument("--kv", default="fp16", choices=["fp16", "int8"], help="KV cache precision (default: fp16)")
    sp.add_argument("--kv-resident", type=int, default=32768, help="GPU-resident KV tokens for >=64K ctx (0=off, default: 32768)")
    sp.add_argument("--prefill", type=int, default=4096, help="Prefill batch size (default: 4096)")
    sp.add_argument("--vram-reserve-mib", type=int, default=512, help="VRAM reserve in MiB (default: 512)")
    sp.add_argument("--spec", type=int, default=3, help="MTP verify window width (2=1-tok, 3=2-tok, 4=3-tok; default: 3)")
    sp.add_argument("--spec-min-p", type=float, default=0.5, help="MTP draft confidence floor for spec>=3 (default: 0.5)")
    sp.add_argument("--vision-min-tokens", type=int, default=2048, help="Vision min image tokens (default: 2048)")
    sp.add_argument("--vision-max-tokens", type=int, default=4096, help="Vision max image tokens (default: 4096)")
    sp.add_argument("--allowed-host", action="append", default=None, help="Extra allowed Host header (repeatable, e.g. llama-proxy)")
    sp.add_argument("--temperature", type=float, default=1.0)
    sp.add_argument("--top-p", type=float, default=0.95)
    sp.add_argument("--top-k", type=int, default=20)
    sp.add_argument("--min-p", type=float, default=0.0)
    sp.add_argument("--repetition-penalty", type=float, default=1.0)
    sp.add_argument("--fallback-dtype", default=None, help="Fallback dtype (e.g. Q8_0) when merging LoRAs onto i-quants")
    sp.add_argument("--workers", type=int, default=0, help="Worker threads for LoRA merge (default: auto)")
    sp.add_argument("--allow-partial-lora", action="store_true", help="Ignore LoRA targets absent from base GGUF")
    sp.add_argument("--overwrite", action="store_true", help="Overwrite an existing profile with the same --name")
    sp.set_defaults(func=_cmd_import)

    # apply-lora
    sp = sub.add_parser("apply-lora", help="Apply a LoRA onto an existing Strata profile (or trunk GGUF) as a new model")
    sp.add_argument("base", help="Existing profile alias (from `list`) OR path to a trunk .gguf")
    sp.add_argument("--lora", action="append", required=True, help="LoRA GGUF path (or path:scale); repeatable")
    sp.add_argument("--lora-scale", type=float, default=1.0, help="Default LoRA multiplier (default: 1.0)")
    sp.add_argument("--name", required=True, help="Name for the new LoRA-merged Strata model")
    sp.add_argument("--inherit", default=None, help="Profile alias to inherit PLE/MTP/vision/server settings from (when base is a .gguf)")
    sp.add_argument("--out-dir", default=None, help="Directory to store the merged GGUF & pack (default: beside base GGUF)")
    sp.add_argument("--fallback-dtype", default=None, help="Fallback dtype (e.g. Q8_0) for i-quant tensors")
    sp.add_argument("--workers", type=int, default=0, help="Worker threads (default: auto)")
    sp.add_argument("--allow-partial-lora", action="store_true", help="Ignore LoRA targets absent from base GGUF")
    sp.add_argument("--overwrite", action="store_true", help="Overwrite an existing profile with the same --name")
    sp.set_defaults(func=_cmd_apply_lora)

    # serve
    sp = sub.add_parser("serve", help="Serve any Strata model by short alias with clean CLI overrides")
    sp.add_argument("model", help="Profile alias (from `gguf2strata list`) or path to profile JSON")
    sp.add_argument("--port", type=int, default=None, help="Override listen port")
    sp.add_argument("--host", default=None, help="Override bind host")
    sp.add_argument("--vision", action="store_true", help="Force vision enabled")
    sp.add_argument("--no-vision", action="store_true", help="Disable vision for this run")
    sp.add_argument("--min-tokens", type=int, default=None, help="Override vision.min_tokens")
    sp.add_argument("--max-tokens", type=int, default=None, help="Override vision.max_tokens")
    sp.add_argument("--mtp", default=None, help="Override MTP runtime dir (or 'off')")
    sp.add_argument("--no-mtp", action="store_true", help="Disable MTP for this run")
    sp.add_argument("--spec", type=int, default=None, help="Override --spec window width")
    sp.add_argument("--spec-min-p", type=float, default=None, help="Override --spec-min-p")
    sp.add_argument("--kv", choices=["fp16", "int8"], default=None, help="Override KV precision")
    sp.add_argument("--ctx", type=int, default=None, help="Override --max-context")
    sp.add_argument("--kv-resident", type=int, default=None, help="Override --kv-resident (0=disable)")
    sp.add_argument("--loop", action="store_true", help="Enable Qwen4 recurrent-depth Loop adapter (auto-finds *Loop*.safetensors, turns MTP off)")
    sp.add_argument("--no-loop", action="store_true", help="Disable Loop adapter for this run")
    sp.add_argument("--loop-adapter", default=None, help="Explicit path to Qwen4 Loop .safetensors adapter (implies --loop)")
    sp.add_argument("--loop-passes", type=int, default=None, help="Loop passes (2 or 3; implies --loop)")
    sp.add_argument("--loop-coda", default=None, help="Loop coda mode (default: universal; implies --loop)")
    sp.add_argument("--loop-cd-omega", type=float, default=None, help="Optional LoopCD-Hidden weight (implies --loop)")

    # remove
    sp = sub.add_parser("remove", help="Remove a custom Strata profile (keeps GGUF files unless --delete-files)")
    sp.add_argument("model", help="Profile alias to remove")
    sp.add_argument("--delete-files", action="store_true", help="Also delete the prepared model/pack directory")
    sp.set_defaults(func=_cmd_remove)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    # Allow passthrough flags (like --plan, --output json) on `serve`
    args, extra = parser.parse_known_args(argv)
    if args.cmd == "serve":
        return _cmd_serve(args, extra)
    if extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
