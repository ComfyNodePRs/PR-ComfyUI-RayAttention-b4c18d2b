import os
import sys
from pathlib import Path

import folder_paths


def node_path():
    file = Path(__file__)
    node_name = file.parent.parent.name
    resolved = os.path.join(folder_paths.base_path, "custom_nodes", node_name)
    return resolved if resolved else None


def node_prefix():
    return "🔱"


def main_cetegory():
    return "Artha"


def require_ray_attn():
    try:
        import ray_attn

        return ray_attn
    except ImportError as exc:
        install_script = Path(__file__).resolve().parent.parent / "install.py"
        raise RuntimeError(
            "The 'ray_attn' CUDA package is not installed in this ComfyUI Python environment. "
            f"Run `{sys.executable} \"{install_script}\"` and restart ComfyUI."
        ) from exc
