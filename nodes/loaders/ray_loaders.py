import os

import comfy.model_detection
import comfy.model_management as mm
import comfy.model_patcher
import folder_paths
import torch
from comfy_api.latest import io

from ...core.node import main_cetegory, node_prefix, require_ray_attn


def _ensure_unet_gguf_paths() -> None:
    """
    Registers `unet_gguf` with `.gguf` support compatibly alongside `ComfyUI-GGUF`
    (inheriting `diffusion_models`/`unet` search paths and appending `models/unet_gguf` if present).
    """
    base_dirs = []
    for cat in ("diffusion_models", "unet"):
        if cat in folder_paths.folder_names_and_paths:
            cat_paths, _ = folder_paths.folder_names_and_paths[cat]
            for p in cat_paths:
                if p not in base_dirs:
                    base_dirs.append(p)
            break

    dedicated_dir = os.path.join(folder_paths.models_dir, "unet_gguf")
    if "unet_gguf" not in folder_paths.folder_names_and_paths:
        paths = list(base_dirs)
        if os.path.isdir(dedicated_dir) and dedicated_dir not in paths:
            paths.append(dedicated_dir)
        folder_paths.folder_names_and_paths["unet_gguf"] = (paths or [dedicated_dir], {".gguf"})
    else:
        cur_paths, cur_exts = folder_paths.folder_names_and_paths["unet_gguf"]
        if isinstance(cur_exts, set):
            cur_exts.add(".gguf")
        if os.path.isdir(dedicated_dir) and dedicated_dir not in cur_paths:
            cur_paths.append(dedicated_dir)


_ensure_unet_gguf_paths()


class RayQuantizedGGUFLoaderNode(io.ComfyNode):

    QUANT_MODES = ["auto", "mxfp8", "fp8", "bf16"]
    RAY_PRESETS = ["Quality", "Dense", "Fast", "Off"]
    DESCRIPTION = (
        "Streams any `.gguf` DiT checkpoint (`models/diffusion_models/*.gguf` or `models/unet_gguf/*.gguf`) "
        "directly into compressed VRAM (`RayGGUFLinear`: Blackwell SM120a MXFP8 / SM89+ FP8 Tensor-Core GEMMs "
        "+ optional Ray Attention) with zero BF16 load-time expansion."
    )

    @classmethod
    def define_schema(cls) -> io.Schema:
        _ensure_unet_gguf_paths()
        gguf_list = (
            folder_paths.get_filename_list("unet_gguf")
            if "unet_gguf" in folder_paths.folder_names_and_paths
            else []
        )
        options = gguf_list or ["(no .gguf files found)"]
        return io.Schema(
            node_id="ArthaRayQuantizedGGUFLoader",
            display_name=node_prefix() + " Artha Ray Quantized GGUF Loader",
            category=main_cetegory() + "/Loaders",
            description=cls.DESCRIPTION,
            inputs=[
                io.Combo.Input(
                    "gguf_name",
                    options=options,
                    default=options[0],
                ),
                io.Combo.Input(
                    "quant_mode",
                    options=cls.QUANT_MODES,
                    default="auto",
                ),
                io.Combo.Input(
                    "ray_preset",
                    options=cls.RAY_PRESETS,
                    default="Quality",
                ),
                io.Float.Input(
                    "vram_budget_gib",
                    default=0.0,
                    min=0.0,
                    max=128.0,
                    step=0.5,
                ),
            ],
            outputs=[
                io.Model.Output("out_model", display_name="model"),
            ],
        )

    @classmethod
    def execute(
        cls,
        gguf_name: str,
        quant_mode: str = "auto",
        ray_preset: str = "Quality",
        vram_budget_gib: float = 0.0,
    ) -> io.NodeOutput:
        ra = require_ray_attn()
        gguf_path = folder_paths.get_full_path_or_raise("unet_gguf", gguf_name)
        load_dev = mm.get_torch_device()

        # Build a 0-byte meta state_dict from GGUF headers so ComfyUI auto-detects the exact ModelConfig
        meta_sd = {}
        with ra.open_gguf(gguf_path) as rdr:
            for ti in rdr.tensors:
                meta_sd[ti.orig_name] = torch.empty(ti.orig_shape, dtype=torch.bfloat16, device="meta")

        unet_prefix = comfy.model_detection.unet_prefix_from_state_dict(meta_sd)
        if unet_prefix:
            meta_sd = {
                (k[len(unet_prefix) :] if k.startswith(unet_prefix) else k): v for k, v in meta_sd.items()
            }

        model_config = comfy.model_detection.model_config_from_unet(meta_sd, "")
        if model_config is None:
            conv_sd = comfy.model_detection.convert_diffusers_mmdit(dict(meta_sd), "")
            if conv_sd is not None:
                model_config = comfy.model_detection.model_config_from_unet(conv_sd, "")
        if model_config is None:
            raise RuntimeError(f"ComfyUI could not detect model_config from GGUF headers of '{gguf_name}'")

        model_config.set_inference_dtype(torch.bfloat16, None, device=load_dev)
        with ra.init_empty_on_meta():
            comfy_wrapper = model_config.get_model(meta_sd, "")

        eff_budget = float(vram_budget_gib) if vram_budget_gib > 0.0 else None
        install_attn = "auto" if ray_preset != "Off" else False
        ra.load_quantized_dit(
            gguf_path,
            comfy_wrapper.diffusion_model,
            device=load_dev,
            compute_dtype=torch.bfloat16,
            quant_mode=quant_mode,
            install_attention=install_attn,
            preset=ray_preset if ray_preset != "Off" else "Quality",
            vram_budget_gib=eff_budget,
        )
        comfy_wrapper.diffusion_model_warped = True
        patcher = comfy.model_patcher.ModelPatcher(
            comfy_wrapper,
            load_device=load_dev,
            offload_device=load_dev,
        )
        return io.NodeOutput(patcher)


#################################################


class RayLoRAAttachNode(io.ComfyNode):

    MODES = ["Attach / Replace", "Append Stacked", "Detach All"]
    DESCRIPTION = (
        "Attaches zero-merge BF16 LoRA side-branches (`0 B` detach residue, no weight requantization loss) "
        "onto RayGGUFLinear / RayConvRotLinear / RayFP8Linear / nn.Linear diffusion models."
    )

    @classmethod
    def define_schema(cls) -> io.Schema:
        lora_opts = folder_paths.get_filename_list("loras") or ["(no loras found)"]
        return io.Schema(
            node_id="ArthaRayLoRAAttach",
            display_name=node_prefix() + " Artha Ray LoRA Attach",
            category=main_cetegory() + "/Loaders",
            description=cls.DESCRIPTION,
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "lora_name",
                    options=lora_opts,
                    default=lora_opts[0],
                ),
                io.Float.Input(
                    "strength",
                    default=1.0,
                    min=-4.0,
                    max=4.0,
                    step=0.05,
                ),
                io.Combo.Input(
                    "mode",
                    options=cls.MODES,
                    default="Attach / Replace",
                ),
            ],
            outputs=[
                io.Model.Output("out_model", display_name="model"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        lora_name: str,
        strength: float = 1.0,
        mode: str = "Attach / Replace",
    ) -> io.NodeOutput:
        ra = require_ray_attn()
        m = model.clone()
        dit = m.model.diffusion_model
        if mode == "Detach All" or strength == 0.0:
            ra.detach_lora(dit)
            return io.NodeOutput(m)

        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        ra.attach_lora(
            dit,
            lora_path,
            strength=float(strength),
            append=(mode == "Append Stacked"),
        )
        return io.NodeOutput(m)
