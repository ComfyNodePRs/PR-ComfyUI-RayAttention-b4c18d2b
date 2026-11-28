"""
Automatic `ray-attn` wheel installer for `ComfyUI-RayAttention`.

Executed automatically by ComfyUI Manager on install/update, or manually via:
  - Standard / venv:  python ComfyUI/custom_nodes/ComfyUI-RayAttention/install.py
  - Windows Portable: python_embeded\\python.exe ComfyUI\\custom_nodes\\ComfyUI-RayAttention\\install.py
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import platform
import subprocess
import sys
from typing import Optional, Tuple

RAY_ATTN_VERSION = "1.0.0"
RAY_ATTN_REPO_GIT = f"git+https://github.com/Cyrostar/RayAttention.git@v{RAY_ATTN_VERSION}"
RAY_ATTN_RELEASE_BASE = f"https://github.com/Cyrostar/RayAttention/releases/download/v{RAY_ATTN_VERSION}"

# Published PEP-384 Stable-ABI (`cp310-abi3`) 5-arch (`SM80;89;90;100a;120a`) wheel matrix
PUBLISHED_TORCH_CUDA_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("2.11", "cu128"),
    ("2.13", "cu132"),
    ("2.14", "cu130"),
    ("2.14", "cu132"),
    ("2.15", "cu132"),
)


def detect_platform_tag(sys_platform: Optional[str] = None, machine: Optional[str] = None) -> Optional[str]:
    plat = (sys_platform or sys.platform).lower()
    arch = (machine or platform.machine()).lower()
    if plat == "win32" and arch in ("amd64", "x86_64"):
        return "win_amd64"
    if plat.startswith("linux") and arch in ("x86_64", "amd64"):
        return "linux_x86_64"
    return None


def normalize_torch_cuda(torch_version: str, cuda_version: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    base_ver = torch_version.split("+", 1)[0].strip()
    v_parts = base_ver.split(".")
    if len(v_parts) < 2 or not (v_parts[0].isdigit() and v_parts[1].isdigit()):
        return None, None
    torch_mm = f"{v_parts[0]}.{v_parts[1]}"

    if not cuda_version:
        return torch_mm, None
    c_parts = cuda_version.strip().split(".")
    if len(c_parts) < 2 or not (c_parts[0].isdigit() and c_parts[1].isdigit()):
        return torch_mm, None
    cu_tag = f"cu{c_parts[0]}{c_parts[1]}"
    return torch_mm, cu_tag


def resolve_wheel_url(
    torch_mm: Optional[str],
    cu_tag: Optional[str],
    plat_tag: Optional[str],
) -> Optional[str]:
    if not torch_mm or not cu_tag or not plat_tag:
        return None
    if sys.version_info < (3, 10):
        return None

    matched_cu: Optional[str] = None
    if (torch_mm, cu_tag) in PUBLISHED_TORCH_CUDA_PAIRS:
        matched_cu = cu_tag
    else:
        # Forward-compatible only: a wheel built against CUDA X.Y (`w_cu <= cu_tag`) can run on
        # PyTorch's newer CUDA X.Z runtime within the same major (`cu12*` / `cu13*`), never the reverse.
        cu_major = cu_tag[:4]
        le_candidates = [
            w_cu
            for (w_t, w_cu) in PUBLISHED_TORCH_CUDA_PAIRS
            if w_t == torch_mm and w_cu.startswith(cu_major) and w_cu <= cu_tag
        ]
        if le_candidates:
            matched_cu = max(le_candidates)

    if not matched_cu:
        return None

    wheel_name = f"ray_attn-{RAY_ATTN_VERSION}%2B{matched_cu}torch{torch_mm}-cp310-abi3-{plat_tag}.whl"
    return f"{RAY_ATTN_RELEASE_BASE}/{wheel_name}"


def _subproc_env(extra: Optional[dict] = None) -> dict:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if extra:
        env.update(extra)
    return env


def _core_runtime_deps_present() -> bool:
    try:
        import numpy  # noqa: F401
        import safetensors  # noqa: F401
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


def _already_installed() -> bool:
    try:
        import ray_attn

        ver = getattr(ray_attn, "__version__", "0.0.0").split("+", 1)[0]
        if tuple(int(x) for x in ver.split(".")[:3]) < tuple(int(x) for x in RAY_ATTN_VERSION.split(".")[:3]):
            return False
        c_spec = importlib.util.find_spec("ray_attn._C")
        if c_spec is not None and getattr(c_spec, "origin", None):
            importlib.import_module("ray_attn._C")
            return True
        return bool(ray_attn.is_available())
    except Exception:
        return False


def install_ray_attn(force: bool = False, dry_run: bool = False) -> int:
    if not dry_run and not force and _already_installed():
        import ray_attn

        print(f"[ComfyUI-RayAttention] ray_attn {ray_attn.__version__} is already installed and verified.")
        return 0

    try:
        import torch
    except ImportError:
        print(
            "[ComfyUI-RayAttention] PyTorch is not installed in this Python environment. "
            "Install PyTorch with CUDA support first, then re-run install.py.",
            file=sys.stderr,
        )
        return 1

    torch_mm, cu_tag = normalize_torch_cuda(torch.__version__, getattr(torch.version, "cuda", None))
    plat_tag = detect_platform_tag()
    wheel_url = resolve_wheel_url(torch_mm, cu_tag, plat_tag)

    pip_base = [sys.executable, "-m", "pip", "install"]
    if force:
        pip_base.append("--force-reinstall")
    if _core_runtime_deps_present():
        pip_base.append("--no-deps")

    if wheel_url:
        print(
            f"[ComfyUI-RayAttention] Detected PyTorch {torch.__version__} (CUDA {getattr(torch.version, 'cuda', None)}, "
            f"{plat_tag}) -> installing pre-built cp310-abi3 wheel:\n  {wheel_url}"
        )
        if dry_run:
            return 0
        res = subprocess.run([*pip_base, wheel_url], env=_subproc_env(), check=False)
        if res.returncode == 0:
            return 0
        print(
            f"[ComfyUI-RayAttention] Pre-built wheel install exited with code {res.returncode}; "
            "attempting source build fallback...",
            file=sys.stderr,
        )
    else:
        supported_str = ", ".join(f"torch {t}+{c}" for t, c in PUBLISHED_TORCH_CUDA_PAIRS)
        print(
            f"[ComfyUI-RayAttention] No pre-built wheel matched (PyTorch={torch.__version__}, "
            f"CUDA={getattr(torch.version, 'cuda', None)}, platform={plat_tag}).\n"
            f"  Pre-built cp310-abi3 wheels are available for: {supported_str}.\n"
            "  Attempting local CUDA source build (requires nvcc + C++20 compiler)..."
        )
        if dry_run:
            return 0

    src_cmd = [*pip_base, "--no-build-isolation", RAY_ATTN_REPO_GIT]
    res = subprocess.run(src_cmd, env=_subproc_env(), check=False)
    if res.returncode != 0:
        supported_str = ", ".join(f"torch {t}+{c}" for t, c in PUBLISHED_TORCH_CUDA_PAIRS)
        print(
            "\n[ComfyUI-RayAttention] ERROR: Could not compile ray_attn from source (missing CUDA Toolkit nvcc or C++20 compiler).\n"
            f"  Either upgrade PyTorch to a pre-built wheel target ({supported_str})\n"
            "  or install the matching CUDA Toolkit + C++20 build tools and re-run install.py.",
            file=sys.stderr,
        )
    return res.returncode


def _run_self_test() -> int:
    for t_mm, cu in PUBLISHED_TORCH_CUDA_PAIRS:
        for plat in ("win_amd64", "linux_x86_64"):
            url = resolve_wheel_url(t_mm, cu, plat)
            assert url is not None and f"%2B{cu}torch{t_mm}-cp310-abi3-{plat}.whl" in url, f"Failed URL for {t_mm}/{cu}/{plat}"
    # Forward-compatible CUDA minor (`2.14` + `cu131` -> `cu130` wheel)
    fb = resolve_wheel_url("2.14", "cu131", "win_amd64")
    assert fb is not None and "%2Bcu130torch2.14-" in fb, f"Unexpected fallback URL: {fb}"
    # Newer wheel CUDA minor (`cu132`) must NEVER match older installed PyTorch CUDA (`2.13` + `cu130`)
    bad_fb = resolve_wheel_url("2.13", "cu130", "win_amd64")
    assert bad_fb is None, f"Unsafe upward CUDA match should be None, got: {bad_fb}"
    print("[ComfyUI-RayAttention] Wheel resolver self-test passed (10/10 targets + ABI-safe CUDA minor rules).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Install ray-attn CUDA wheel for ComfyUI-RayAttention.")
    parser.add_argument("--force", action="store_true", help="Force reinstall even if ray_attn is already installed.")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved wheel URL without running pip.")
    parser.add_argument("--self-test", action="store_true", help="Run offline wheel matrix resolver self-test.")
    args = parser.parse_args()

    if args.self_test:
        return _run_self_test()
    return install_ray_attn(force=args.force, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
