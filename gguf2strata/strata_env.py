"""Auto-discover local Strata installation, Control tools, engines, and GPU quirks."""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class StrataEnv:
    data_root: Path            # e.g. ~/.local/share/strata
    install_dir: Path          # e.g. ~/.local/share/strata/install
    control_dir: Path          # e.g. ~/.local/share/strata/components/control/0.1.75.2
    control_version: str
    strata_bin: Path           # e.g. .../bin/strata
    python_bin: Path           # e.g. .../python/bin/python3.12
    tools_dir: Path            # e.g. .../tools
    default_engine_dir: Optional[Path]    # .../components/engine/<ver>
    q4_lite_engine_dir: Optional[Path]    # .../components/shapes/q4_lite/engine/<ver>
    hy4_engine_dir: Optional[Path]        # .../components/shapes/hy4/engine/<ver>
    backend: str               # "hip" | "cuda" | "metal" | "vulkan" | "cpu"
    is_amd_rx6000: bool

    def vision_exe_for(self, exe_spec: str) -> Optional[Path]:
        """Find the matching strata-vision binary for a given engine spec."""
        search_dirs: list[Path] = []
        if exe_spec == "component:strata-q4-lite" and self.q4_lite_engine_dir:
            search_dirs.append(self.q4_lite_engine_dir)
        if self.default_engine_dir:
            search_dirs.append(self.default_engine_dir)
        if self.q4_lite_engine_dir and self.q4_lite_engine_dir not in search_dirs:
            search_dirs.append(self.q4_lite_engine_dir)

        candidates = [
            f"strata-vision-{self.backend}",
            "strata-vision-hip",
            "strata-vision-cuda",
            "strata-vision-vulkan",
            "strata-vision",
            "strata-vision.exe",
        ]
        for d in search_dirs:
            for name in candidates:
                p = d / name
                if p.is_file():
                    return p
        return None


def default_strata_root() -> Path:
    env_override = os.environ.get("STRATA_HOME") or os.environ.get("STRATA_DATA_DIR")
    if env_override:
        return Path(env_override).expanduser()
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(local) / "Strata"
    if sys.platform == "darwin":
        mac = Path.home() / "Library" / "Application Support" / "Strata"
        if mac.exists():
            return mac
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(xdg) / "strata"


def _newest_dir(parent: Path) -> Optional[Path]:
    if not parent.is_dir():
        return None
    dirs = [p for p in parent.iterdir() if p.is_dir() and not p.name.startswith(".")]
    if not dirs:
        return None
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return dirs[0]


def _resolve_active_dir(parent: Path) -> Optional[Path]:
    active = parent / "active.json"
    if active.is_file():
        try:
            data = json.loads(active.read_text(encoding="utf-8"))
            folder = data.get("folder") or data.get("version")
            if folder and (parent / folder).is_dir():
                return parent / folder
        except Exception:
            pass
    return _newest_dir(parent)


def _infer_backend(*engine_dirs: Optional[Path]) -> tuple[str, bool]:
    names = " ".join(d.name.lower() for d in engine_dirs if d is not None)
    if "hip" in names or "rocm" in names:
        return "hip", ("rx6000" in names or "gfx10" in names)
    if "cuda" in names:
        return "cuda", False
    if "metal" in names or sys.platform == "darwin":
        return "metal", False
    if "vulkan" in names:
        return "vulkan", False
    return "cpu", False


def discover_strata(data_root: Optional[Path] = None) -> StrataEnv:
    root = Path(data_root).expanduser() if data_root else default_strata_root()
    comp = root / "components"
    control_dir = _resolve_active_dir(comp / "control")
    if not control_dir:
        raise RuntimeError(
            f"Could not find an installed Strata Control component under {comp / 'control'}. "
            "Install Strata first or set STRATA_HOME."
        )

    strata_bin = control_dir / "bin" / ("strata.exe" if os.name == "nt" else "strata")
    if not strata_bin.is_file():
        found = shutil.which("strata")
        if found:
            strata_bin = Path(found)
        else:
            raise RuntimeError(f"Strata CLI binary not found at {strata_bin}")

    if os.name == "nt":
        py_candidates = [control_dir / "python" / "python.exe", Path(sys.executable)]
    else:
        py_candidates = [
            control_dir / "python" / "bin" / "python3.12",
            control_dir / "python" / "bin" / "python3",
            Path(sys.executable),
        ]
    python_bin = next((p for p in py_candidates if p.is_file()), Path(sys.executable))

    default_engine_dir = _resolve_active_dir(comp / "engine")
    q4_lite_engine_dir = _resolve_active_dir(comp / "shapes" / "q4_lite" / "engine")
    hy4_engine_dir = _resolve_active_dir(comp / "shapes" / "hy4" / "engine")
    backend, is_rx6000 = _infer_backend(q4_lite_engine_dir, hy4_engine_dir, default_engine_dir)

    install_dir = root / "install"
    install_dir.mkdir(parents=True, exist_ok=True)

    return StrataEnv(
        data_root=root,
        install_dir=install_dir,
        control_dir=control_dir,
        control_version=control_dir.name,
        strata_bin=strata_bin,
        python_bin=python_bin,
        tools_dir=control_dir / "tools",
        default_engine_dir=default_engine_dir,
        q4_lite_engine_dir=q4_lite_engine_dir,
        hy4_engine_dir=hy4_engine_dir,
        backend=backend,
        is_amd_rx6000=is_rx6000,
    )


def ensure_strata_on_syspath(env: StrataEnv) -> None:
    for p in (str(env.control_dir), str(env.tools_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)


def format_env_summary(env: StrataEnv) -> str:
    lines = [
        f"Strata root:      {env.data_root}",
        f"Control version:  {env.control_version} ({env.control_dir})",
        f"Strata CLI:       {env.strata_bin}",
        f"Bundled Python:   {env.python_bin}",
        f"Backend:          {env.backend}" + (" (AMD RX 6000 / RDNA2)" if env.is_amd_rx6000 else ""),
        f"Default engine:   {env.default_engine_dir or 'not installed'}",
        f"Qwen4 engine:     {env.q4_lite_engine_dir or 'not installed'}",
        f"Hy4 engine:       {env.hy4_engine_dir or 'not installed'}",
        f"Profiles dir:     {env.install_dir}",
        f"Host platform:    {platform.system()} {platform.machine()}",
    ]
    return "\n".join(lines)
