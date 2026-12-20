from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

_EXT: Any = None
_THIS_DIR = Path(__file__).resolve().parent


def _ensure_msvc_env() -> None:
    """Load VS2022 x64 MSVC environment into current process if cl.exe isn't on PATH."""
    if os.name != "nt":
        return
    import shutil

    if shutil.which("cl"):
        return
    vcvars = Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat")
    if not vcvars.exists():
        return
    cmd = f'cmd /c ""{vcvars}" >nul && set"'
    out = subprocess.check_output(cmd, shell=True, text=True, errors="ignore")
    for line in out.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            if k:
                os.environ[k] = v


def load_pascal_dp4a_ext(verbose: bool = False) -> Any:
    """JIT-compile (and cache) the sm_61 DP4A CUDA extension into pascal_dp4a/build/."""
    global _EXT
    if _EXT is not None:
        return _EXT

    _ensure_msvc_env()
    os.environ["TORCH_CUDA_ARCH_LIST"] = "6.1"
    build_dir = _THIS_DIR / "build"
    build_dir.mkdir(parents=True, exist_ok=True)

    from torch.utils.cpp_extension import load

    _EXT = load(
        name="pascal_dp4a_ext",
        sources=[str(_THIS_DIR / "dp4a_kernels.cu")],
        build_directory=str(build_dir),
        extra_cflags=["/O2"] if os.name == "nt" else ["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "-arch=sm_61",
            "--use_fast_math",
            "-Xcompiler",
            "/O2" if os.name == "nt" else "-O3",
        ],
        extra_ldflags=["cublas.lib"] if os.name == "nt" else ["-lcublas"],
        verbose=verbose,
    )
    return _EXT


from .fla_ops import (  # noqa: E402,F401
    gp102_gated_delta_rule,
    load_pascal_fla_ext,
    patch_qwen35_fla_with_pascal,
)
