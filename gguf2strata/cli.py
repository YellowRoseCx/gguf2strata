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
    pack_dflash2,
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


class _FullHelpParser(argparse.ArgumentParser):
    """Top-level parser whose `--help` displays every subcommand and all of its grouped options."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._subcommand_specs: list[tuple[str, str, argparse.ArgumentParser]] = []

    def register_subcommand(self, name: str, summary: str, subparser: argparse.ArgumentParser) -> None:
        self._subcommand_specs.append((name, summary, subparser))

    def format_help(self) -> str:
        formatter = self._get_formatter()
        formatter.add_usage(self.usage, self._actions, self._mutually_exclusive_groups)
        formatter.add_text(self.description)

        # Global options only (skip the default subparsers table; we render every command in full below)
        for group in self._action_groups:
            actions = [
                a for a in group._group_actions
                if not isinstance(a, argparse._SubParsersAction)
            ]
            if not actions:
                continue
            title = "global options" if group.title == "options" else group.title
            formatter.start_section(title)
            formatter.add_text(group.description)
            formatter.add_arguments(actions)
            formatter.end_section()

        parts = [formatter.format_help().rstrip()]
        parts.append("")
        parts.append("commands (all options shown; run `gguf2strata <command> --help` for one command):")

        for name, summary, sp in self._subcommand_specs:
            parts.append("")
            parts.append("=" * 78)
            pos_args = [
                (a.metavar if isinstance(a.metavar, str) else a.dest)
                for a in sp._actions
                if not a.option_strings
            ]
            has_opts = any(a.option_strings and a.option_strings != ["-h", "--help"] for a in sp._actions)
            syn = f"gguf2strata {name}"
            if pos_args:
                syn += " " + " ".join(f"<{p}>" for p in pos_args)
            if has_opts:
                syn += " [options]"
            parts.append(f"{name}  -  {summary}")
            parts.append(f"  usage: {syn}")
            sf = sp._get_formatter()
            for grp in sp._action_groups:
                g_actions = [a for a in grp._group_actions if a.option_strings != ["-h", "--help"]]
                if not g_actions:
                    continue
                sf.start_section(grp.title)
                sf.add_text(grp.description)
                sf.add_arguments(g_actions)
                sf.end_section()
            body = sf.format_help().strip("\n")
            if body:
                for line in body.splitlines():
                    parts.append("  " + line if line else "")
            if sp.epilog:
                parts.append("")
                for line in sp.epilog.strip("\n").splitlines():
                    parts.append("  " + line if line else "")

        parts.append("")
        return "\n".join(parts)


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
    print(f"{'ALIAS':34s} {'FAMILY':18s} {'PORT':5s} {'KV':5s} {'CTX':7s} {'VIS':4s} {'DRAFT':6s}")
    print("-" * 85)
    for pr in profs:
        vis = "on" if pr.vision_on else "off"
        if pr.drafting == "dflash2" and pr.dflash2_pack:
            draft = "df2"
        elif pr.drafting == "dfly2":
            draft = "dfly2"
        elif pr.mtp_dir and pr.drafting != "off":
            draft = f"mtp{pr.spec or ''}"
        else:
            draft = "off"
        print(
            f"{pr.alias[:34]:34s} {pr.base_family[:18]:18s} {str(pr.port):5s} "
            f"{(pr.kv or '-'):5s} {(pr.max_context or '-'):7s} {vis:4s} {draft:6s}"
        )
        if args.verbose:
            print(f"    profile: {pr.profile_path}")
            print(f"    gguf:    {pr.native_gguf}")
            print(f"    pack:    {pr.pack_dir}")
            if pr.mtp_dir:
                print(f"    mtp:     {pr.mtp_dir}")
            if pr.dflash2_pack:
                print(f"    dflash2: {pr.dflash2_pack}")
    return 0


def _cmd_pack_dflash2(args: argparse.Namespace) -> int:
    env = discover_strata(args.strata_home)
    q4_weights = args.weights == "q4_0"
    q4_selector = args.selector == "q4_0"
    out, target = pack_dflash2(
        env,
        args.source,
        args.out,
        q4=q4_weights,
        q4_selector=q4_selector,
        progress_cb=_log,
    )
    size_mb = out.stat().st_size / 1e6
    print(f"\nPacked DFlash2 ({args.weights} weights, {args.selector} selector) -> {out} ({size_mb:.1f} MB)")
    print(f"  Target geometry: hidden={target.get('hidden')} vocab={target.get('vocab')} taps={target.get('taps')}")
    return 0


def _cmd_merge_lora(args: argparse.Namespace) -> int:
    loras = [_parse_lora_arg(raw, args.lora_scale) for raw in args.lora]
    rep = merge_loras_into_gguf(
        args.base_gguf,
        loras,
        args.out,
        fallback_dtype=args.fallback_dtype,
        workers=args.workers,
        allow_partial=args.allow_partial_lora,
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
        dflash2=args.dflash2,
        draft_tap=args.dflash2_tap,
        dflash2_weights=args.dflash2_weights,
        dflash2_selector=args.dflash2_selector,
        mmproj=args.mmproj,
        dfly2=args.dfly2,
        hy4_expert_code=args.hy4_expert_code,
        hy4_trunk_dir=args.hy4_trunk_dir,
        port=args.port,
        max_context=args.ctx,
        kv=args.kv,
        kv_resident=args.kv_resident,
        prefill=args.prefill,
        vram_reserve_mib=args.vram_reserve_mib,
        spec=args.spec,
        spec_min_p=args.mtp_min_p,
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


def _validate_serve_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.vision and args.no_vision:
        parser.error("cannot combine --vision and --no-vision")
    if args.no_vision and (args.vision_min_tokens is not None or args.vision_max_tokens is not None):
        parser.error("cannot combine --no-vision with --vision-min-tokens / --vision-max-tokens")

    mtp_on = args.mtp or args.mtp_dir is not None or args.mtp_min_p is not None
    if mtp_on and args.no_mtp:
        parser.error("cannot combine --no-mtp with --mtp / --mtp-dir / --mtp-min-p")

    dflash2_on = (
        args.dflash2
        or args.dflash2_pack is not None
        or args.dflash2_tap is not None
        or args.dflash2_conf is not None
        or args.dflash2_vocab is not None
    )
    if dflash2_on and args.no_dflash2:
        parser.error("cannot combine --no-dflash2 with --dflash2* options")

    loop_on = (
        args.loop
        or args.loop_adapter is not None
        or args.loop_passes is not None
        or args.loop_coda is not None
        or args.loop_cd_omega is not None
    )
    if loop_on and args.no_loop:
        parser.error("cannot combine --no-loop with --loop* options")

    active_modes = [
        name
        for name, on in (("MTP", mtp_on), ("DFlash2", dflash2_on), ("Loop", loop_on))
        if on
    ]
    if len(active_modes) > 1:
        parser.error(
            f"cannot combine {' and '.join(active_modes)} in the same serve command "
            "(MTP, DFlash2, and Loop are mutually exclusive)"
        )


def _cmd_serve(args: argparse.Namespace, extra: list[str], parser: argparse.ArgumentParser) -> int:
    _validate_serve_args(args, parser)
    env = discover_strata(args.strata_home)

    vision = False if args.no_vision else (True if args.vision else None)
    loop = False if args.no_loop else (True if args.loop else None)
    dflash2 = False if args.no_dflash2 else (True if args.dflash2 else None)

    mtp: str | None = None
    if args.no_mtp:
        mtp = "off"
    elif args.mtp_dir is not None:
        mtp = args.mtp_dir
    elif args.mtp:
        mtp = "on"

    return serve_profile(
        env,
        args.model,
        port=args.port,
        host=args.host,
        vram_reserve_mib=args.vram_reserve_mib,
        vision=vision,
        min_tokens=args.vision_min_tokens,
        max_tokens=args.vision_max_tokens,
        mtp=mtp,
        spec=args.spec,
        spec_min_p=args.mtp_min_p,
        kv=args.kv,
        max_context=args.ctx,
        kv_resident=args.kv_resident,
        loop=loop,
        loop_adapter=args.loop_adapter,
        loop_passes=args.loop_passes,
        loop_coda=args.loop_coda,
        loop_cd_omega=args.loop_cd_omega,
        dflash2=dflash2,
        dflash2_pack=args.dflash2_pack,
        draft_tap=args.dflash2_tap,
        draft_conf=args.dflash2_conf,
        draft_vocab=args.dflash2_vocab,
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


def build_parser() -> _FullHelpParser:
    p = _FullHelpParser(
        prog="gguf2strata",
        description="Easy GGUF + LoRA + DFlash2 to Strata pipeline (inspect, merge LoRAs, pack, import, and serve).",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--strata-home", default=None, help="Override Strata data directory (default: auto-detect)")

    sub = p.add_subparsers(dest="cmd", required=True)

    def add_cmd(name: str, summary: str, *, epilog: str | None = None) -> argparse.ArgumentParser:
        sp = sub.add_parser(
            name,
            help=summary,
            description=summary,
            epilog=epilog,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        p.register_subcommand(name, summary, sp)
        return sp

    # 1. doctor
    sp = add_cmd("doctor", "Show detected Strata installation, engines, and backend")
    sp.set_defaults(func=_cmd_doctor)

    # 2. inspect
    sp = add_cmd("inspect", "Inspect any model, LoRA, mmproj, or MTP GGUF file")
    sp.add_argument("file", help="Path to .gguf file")
    sp.set_defaults(func=_cmd_inspect)

    # 3. list
    sp = add_cmd("list", "List all installed Strata model profiles")
    sp.add_argument("-v", "--verbose", action="store_true", help="Show full paths to JSON, GGUF, pack, MTP, and DFlash2")
    sp.set_defaults(func=_cmd_list)

    # 4. serve
    sp = add_cmd(
        "serve",
        "Serve any Strata model by short alias with clean per-run CLI overrides",
        epilog=(
            "Strata passthrough options:\n"
            "  Any extra flags not listed above are forwarded directly to `strata serve`,\n"
            "  such as --plan, --output json, or --shutdown-timeout N."
        ),
    )
    sp.add_argument("model", help="Profile alias (from `gguf2strata list`) or path to profile JSON")

    g_srv = sp.add_argument_group("Server")
    g_srv.add_argument("--port", type=int, default=None, help="Override listen port")
    g_srv.add_argument("--host", default=None, help="Override bind host (e.g. 0.0.0.0)")
    g_srv.add_argument("--vram-reserve-mib", type=int, default=None, help="Override VRAM reserve in MiB")

    g_ctx = sp.add_argument_group("Context & KV Cache")
    g_ctx.add_argument("--ctx", type=int, default=None, help="Override max context tokens (--max-context)")
    g_ctx.add_argument("--kv", choices=["fp16", "int8"], default=None, help="Override KV cache precision")
    g_ctx.add_argument("--kv-resident", type=int, default=None, help="Override GPU-resident KV tokens (0=disable)")

    g_vis = sp.add_argument_group("Vision")
    g_vis.add_argument("--vision", action="store_true", help="Force vision enabled")
    g_vis.add_argument("--no-vision", action="store_true", help="Disable vision for this run")
    g_vis.add_argument("--vision-min-tokens", type=int, default=None, help="Override vision min image tokens (implies --vision)")
    g_vis.add_argument("--vision-max-tokens", type=int, default=None, help="Override vision max image tokens (implies --vision)")

    g_draft = sp.add_argument_group("Speculative Drafting (shared)")
    g_draft.add_argument("--spec", type=int, default=None, help="Verify window width (MTP: 2..4, DFlash2: 2..8)")

    g_mtp = sp.add_argument_group("MTP Drafter (mutually exclusive with DFlash2 / Loop)")
    g_mtp.add_argument("--mtp", action="store_true", help="Enable MTP drafter (disables DFlash2 / Loop)")
    g_mtp.add_argument("--no-mtp", action="store_true", help="Disable MTP drafter for this run")
    g_mtp.add_argument("--mtp-dir", default=None, help="Explicit path to MTP runtime folder (implies --mtp)")
    g_mtp.add_argument("--mtp-min-p", type=float, default=None, help="MTP draft confidence floor for --spec >= 3 (implies --mtp)")

    g_df2 = sp.add_argument_group("DFlash2 Drafter (mutually exclusive with MTP / Loop)")
    g_df2.add_argument("--dflash2", action="store_true", help="Enable DFlash2 block drafter (auto-finds nearby *.pack)")
    g_df2.add_argument("--no-dflash2", action="store_true", help="Disable DFlash2 for this run")
    g_df2.add_argument("--dflash2-pack", default=None, help="Explicit path to DFlash2 .pack file (implies --dflash2)")
    g_df2.add_argument("--dflash2-tap", choices=["output", "block-input"], default=None, help="DFlash2 tap style (auto: block-input on Qwen4; implies --dflash2)")
    g_df2.add_argument("--dflash2-conf", type=float, default=None, help="DFlash2 draft confidence floor (implies --dflash2)")
    g_df2.add_argument("--dflash2-vocab", default=None, help="DFlash2 draft vocabulary .bin file (implies --dflash2)")

    g_loop = sp.add_argument_group("Qwen4 Loop Adapter (mutually exclusive with MTP / DFlash2)")
    g_loop.add_argument("--loop", action="store_true", help="Enable Qwen4 recurrent-depth Loop adapter (auto-finds *Loop*.safetensors)")
    g_loop.add_argument("--no-loop", action="store_true", help="Disable Loop adapter for this run")
    g_loop.add_argument("--loop-adapter", default=None, help="Explicit path to Qwen4 Loop .safetensors file (implies --loop)")
    g_loop.add_argument("--loop-passes", type=int, default=None, help="Loop passes (2 or 3; implies --loop)")
    g_loop.add_argument("--loop-coda", default=None, help="Loop coda mode (default: universal; implies --loop)")
    g_loop.add_argument("--loop-cd-omega", type=float, default=None, help="Optional LoopCD-Hidden weight (implies --loop)")

    # 5. import
    sp = add_cmd("import", "Import any Strata-supported GGUF into a prepared folder + Strata profile")
    sp.add_argument("gguf", help="Path to model GGUF (shard 1 if multi-shard, or pre-split trunk)")

    g_out = sp.add_argument_group("Output (multi-file prepared folder)")
    g_out.add_argument("--name", required=True, help="Short friendly alias for this model (e.g. my-qwen4-q8)")
    g_out.add_argument("--out-dir", default=None, help="Parent directory for prepared GGUF/pack/profile files (default: beside input)")
    g_out.add_argument("--overwrite", action="store_true", help="Overwrite an existing profile with the same --name")

    g_comp = sp.add_argument_group("Model Components")
    g_comp.add_argument("--ple-gguf", default=None, help="Shard holding per_layer_token_embd.weight (auto-detected if beside shard 1)")
    g_comp.add_argument("--mmproj", default=None, help="Vision mmproj GGUF file")
    g_comp.add_argument("--mtp", default=None, help="MTP draft GGUF (BF16 or Q8_0) or existing mtp-rt folder")
    g_comp.add_argument("--dflash2", default=None, help="DFlash2 .pack file OR HF folder (model.safetensors + config.json) to pack")
    g_comp.add_argument("--dfly2", default=None, help="Hy4-Flash DFly2 drafter GGUF (auto-detected if *.dfly2 sits beside shard 1)")
    g_comp.add_argument("--hy4-expert-code", default="auto", choices=["auto", "s2", "s3", "s4", "s5", "s6", "s8"], help="Hy4-Flash .strata expert codec (default: auto matches source IQ3->S3_K, IQ4->S4_K)")
    g_comp.add_argument("--hy4-trunk-dir", default=None, help="Alternate directory for the large main Hy4 .strata file (symlinked into --out-dir when space is split across drives)")

    g_lora = sp.add_argument_group("LoRA Merge (optional)")
    g_lora.add_argument("--lora", action="append", default=None, help="LoRA GGUF path (or path:scale); repeatable")
    g_lora.add_argument("--lora-scale", type=float, default=1.0, help="Default LoRA multiplier (default: 1.0)")
    g_lora.add_argument("--fallback-dtype", default=None, help="Fallback dtype (e.g. Q8_0) when merging LoRAs onto i-quants")
    g_lora.add_argument("--workers", type=int, default=0, help="Worker threads for LoRA merge (default: auto)")
    g_lora.add_argument("--allow-partial-lora", action="store_true", help="Ignore LoRA targets absent from base GGUF")

    g_isrv = sp.add_argument_group("Server & Context Defaults")
    g_isrv.add_argument("--port", type=int, default=9931, help="Default server port (default: 9931)")
    g_isrv.add_argument("--ctx", type=int, default=131072, help="Max context tokens (default: 131072)")
    g_isrv.add_argument("--kv", default="fp16", choices=["fp16", "int8"], help="KV cache precision (default: fp16)")
    g_isrv.add_argument("--kv-resident", type=int, default=32768, help="GPU-resident KV tokens for >=64K ctx (0=off, default: 32768)")
    g_isrv.add_argument("--prefill", type=int, default=4096, help="Prefill batch size (default: 4096)")
    g_isrv.add_argument("--vram-reserve-mib", type=int, default=512, help="VRAM reserve in MiB (default: 512)")
    g_isrv.add_argument("--allowed-host", action="append", default=None, help="Extra allowed Host header (repeatable, e.g. llama-proxy)")

    g_idraft = sp.add_argument_group("Drafting Defaults (MTP / DFlash2)")
    g_idraft.add_argument("--spec", type=int, default=3, help="MTP verify window width (2=1-tok, 3=2-tok, 4=3-tok; default: 3)")
    g_idraft.add_argument("--mtp-min-p", type=float, default=0.5, help="MTP draft confidence floor for --spec >= 3 (default: 0.5)")
    g_idraft.add_argument("--dflash2-tap", choices=["output", "block-input"], default=None, help="DFlash2 tap style (auto: block-input on Qwen4, output on Flash-Next)")
    g_idraft.add_argument("--dflash2-weights", choices=["q4_0", "q8_0"], default="q4_0", help="DFlash2 matrix quant when packing a HF folder (default: q4_0)")
    g_idraft.add_argument("--dflash2-selector", choices=["q4_0", "bf16"], default="q4_0", help="DFlash2 selector codebook precision when packing a HF folder (default: q4_0)")

    g_ivis = sp.add_argument_group("Vision Defaults")
    g_ivis.add_argument("--vision-min-tokens", type=int, default=2048, help="Vision min image tokens (default: 2048)")
    g_ivis.add_argument("--vision-max-tokens", type=int, default=4096, help="Vision max image tokens (default: 4096)")

    g_samp = sp.add_argument_group("Sampling Defaults")
    g_samp.add_argument("--temperature", type=float, default=1.0, help="Default temperature (default: 1.0)")
    g_samp.add_argument("--top-p", type=float, default=0.95, help="Default top_p (default: 0.95)")
    g_samp.add_argument("--top-k", type=int, default=20, help="Default top_k (default: 20)")
    g_samp.add_argument("--min-p", type=float, default=0.0, help="Default min_p (default: 0.0)")
    g_samp.add_argument("--repetition-penalty", type=float, default=1.0, help="Default repetition_penalty (default: 1.0)")
    sp.set_defaults(func=_cmd_import)

    # 6. apply-lora
    sp = add_cmd("apply-lora", "Merge LoRA(s) onto an existing Strata profile or trunk GGUF and create a new profile")
    sp.add_argument("base", help="Existing profile alias (from `list`) OR path to a trunk .gguf")

    g_aout = sp.add_argument_group("Output (multi-file prepared folder)")
    g_aout.add_argument("--name", required=True, help="Alias for the new LoRA-merged Strata model")
    g_aout.add_argument("--inherit", default=None, help="Profile alias to inherit PLE/MTP/vision/server settings from (when base is a .gguf)")
    g_aout.add_argument("--out-dir", default=None, help="Parent directory for the merged GGUF & pack folder (default: beside base GGUF)")
    g_aout.add_argument("--overwrite", action="store_true", help="Overwrite an existing profile with the same --name")

    g_alora = sp.add_argument_group("LoRA Merge")
    g_alora.add_argument("--lora", action="append", required=True, help="LoRA GGUF path (or path:scale); repeatable")
    g_alora.add_argument("--lora-scale", type=float, default=1.0, help="Default LoRA multiplier (default: 1.0)")
    g_alora.add_argument("--fallback-dtype", default=None, help="Fallback dtype (e.g. Q8_0) for i-quant tensors")
    g_alora.add_argument("--workers", type=int, default=0, help="Worker threads (default: auto)")
    g_alora.add_argument("--allow-partial-lora", action="store_true", help="Ignore LoRA targets absent from base GGUF")
    sp.set_defaults(func=_cmd_apply_lora)

    # 7. merge-lora
    sp = add_cmd("merge-lora", "Standalone: merge one or more GGUF LoRAs into a single output .gguf file")
    sp.add_argument("base_gguf", help="Base model .gguf file")

    g_mout = sp.add_argument_group("Output (single file)")
    g_mout.add_argument("--out", required=True, help="Output merged .gguf file path")

    g_mlora = sp.add_argument_group("LoRA Merge")
    g_mlora.add_argument("--lora", action="append", required=True, help="LoRA GGUF path (or path:scale); repeatable")
    g_mlora.add_argument("--lora-scale", type=float, default=1.0, help="Default LoRA multiplier (default: 1.0)")
    g_mlora.add_argument("--fallback-dtype", default=None, help="Fallback dtype (e.g. Q8_0) for i-quant tensors")
    g_mlora.add_argument("--workers", type=int, default=0, help="Worker threads (default: auto)")
    g_mlora.add_argument("--allow-partial-lora", action="store_true", help="Ignore LoRA targets absent from base GGUF")
    sp.set_defaults(func=_cmd_merge_lora)

    # 8. pack-dflash2
    sp = add_cmd("pack-dflash2", "Convert a DFlash2 Hugging Face folder (model.safetensors + config.json) into a Strata .pack")
    sp.add_argument("source", help="Directory containing model.safetensors + config.json (or path to model.safetensors)")

    g_pout = sp.add_argument_group("Output (single file or directory)")
    g_pout.add_argument("--out", required=True, help="Output .pack file path OR output directory (auto-named)")

    g_pquant = sp.add_argument_group("DFlash2 Quantization (applies only to DFlash2 .pack conversion)")
    g_pquant.add_argument("--weights", choices=["q4_0", "q8_0"], default="q4_0", help="DFlash2 layer matrix precision (default: q4_0; ~144 MB vs ~274 MB)")
    g_pquant.add_argument("--selector", choices=["q4_0", "bf16"], default="q4_0", help="DFlash2 selector codebook precision (default: q4_0; ~68 MB vs ~242 MB)")
    sp.set_defaults(func=_cmd_pack_dflash2)

    # 9. remove
    sp = add_cmd("remove", "Remove a custom Strata profile (keeps model weights unless --delete-files)")
    sp.add_argument("model", help="Profile alias to remove")
    sp.add_argument("--delete-files", action="store_true", help="Also delete the prepared model/pack directory")
    sp.set_defaults(func=_cmd_remove)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    # Allow Strata passthrough flags (like --plan, --output json) on `serve`
    args, extra = parser.parse_known_args(argv)
    if args.cmd == "serve":
        return _cmd_serve(args, extra, parser)
    if extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
