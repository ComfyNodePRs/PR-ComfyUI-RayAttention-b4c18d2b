import math
from typing import Optional, Tuple

import comfy.model_management as mm
import torch
from comfy_api.latest import io

from ...core.node import main_cetegory, node_prefix, require_ray_attn


def _infer_patch_grid(latent_shape: Optional[Tuple[int, ...]], seq_vis: int) -> Optional[Tuple[int, int, int]]:
    if seq_vis <= 0:
        return None
    if latent_shape is not None and len(latent_shape) == 5:
        _, _, lt, lh, lw = latent_shape
        for pt in (1, 2, 4):
            for ps in (2, 1, 4):
                gt = max(1, lt // pt)
                gh = max(1, lh // ps)
                gw = max(1, lw // ps)
                if gt * gh * gw == seq_vis:
                    return (gt, gh, gw)
    elif latent_shape is not None and len(latent_shape) == 4:
        _, _, lh, lw = latent_shape
        for ps in (2, 1, 4):
            gh = max(1, lh // ps)
            gw = max(1, lw // ps)
            if gh * gw == seq_vis:
                return (1, gh, gw)
    if latent_shape is None:
        side = int(math.isqrt(seq_vis))
        if side * side == seq_vis:
            return (1, side, side)
    return None


def _extract_scalar_timestep(ts) -> Optional[float]:
    if getattr(ts, "is_nested", False) and hasattr(ts, "unbind"):
        parts = ts.unbind()
        ts = parts[0] if parts else None
    elif isinstance(ts, (list, tuple)) and ts:
        ts = ts[0]
    if isinstance(ts, torch.Tensor) and ts.numel() > 0:
        val = float(ts.detach().flatten()[0].item())
        return val / 1000.0 if val > 1.001 else val
    return None


def _propagate_step_sigma(ra, dit: torch.nn.Module, sigma: float) -> None:
    state = getattr(dit, "_ray_attn_state", None)
    if isinstance(state, dict):
        state["step_sigma"] = sigma
    for setter in (
        ra.set_wan_step_sigma,
        ra.set_hunyuan_step_sigma,
        ra.set_cogvideox_step_sigma,
        ra.set_moss_step_sigma,
        ra.set_minimaxh3_step_sigma,
    ):
        try:
            setter(dit, sigma)
        except Exception:
            pass


#################################################


class RayAttentionOverrideNode(io.ComfyNode):

    PRESETS = ["Quality", "Dense", "Fast", "Off"]
    DESCRIPTION = (
        "Non-destructive ComfyUI attention override routing 2D/3D DiT self-attention through "
        "Ray Attention (2-Tier Barnes-Hut Multipoles + Tensor-Core MMA). Compatible with all "
        "ComfyUI UNet, LoRA, ControlNet, FP8, ConvRot, and GGUF nodes."
    )

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ArthaRayAttentionOverride",
            display_name=node_prefix() + " Artha Ray Attention Override",
            category=main_cetegory() + "/Ray",
            description=cls.DESCRIPTION,
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "preset",
                    options=cls.PRESETS,
                    default="Quality",
                ),
                io.Boolean.Input("qk_fp8", default=False),
                io.Boolean.Input("pv_fp4", default=False),
                io.Boolean.Input("nvfp4", default=False),
            ],
            outputs=[
                io.Model.Output(
                    "out_model",
                    display_name="model",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        preset: str = "Quality",
        qk_fp8: bool = False,
        pv_fp4: bool = False,
        nvfp4: bool = False,
    ) -> io.NodeOutput:
        m = model.clone()
        t_opts = m.model_options.setdefault("transformer_options", {})
        if preset == "Off":
            t_opts.pop("optimized_attention_override", None)
            return io.NodeOutput(m)

        ra = require_ray_attn()
        ray_attention_fn = ra.ray_attention
        ctx = {"latent_shape": None, "sigma": 0.5}

        def _unet_wrapper(apply_model, args):
            inp = args["input"]
            ts = args["timestep"]
            c_dict = args["c"]
            l_shape = tuple(inp.shape)
            if len(l_shape) < 4:
                l_shapes = c_dict.get("latent_shapes") or getattr(m.model, "latent_shapes", None)
                if l_shapes and len(l_shapes) > 0:
                    l_shape = tuple(l_shapes[0])
            ctx["latent_shape"] = l_shape
            sig = _extract_scalar_timestep(ts)
            if sig is not None:
                ctx["sigma"] = sig
            return apply_model(inp, ts, **c_dict)

        def _ray_override(
            orig_func,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            heads: int,
            mask=None,
            attn_precision=None,
            skip_reshape: bool = False,
            skip_output_reshape: bool = False,
            **kwargs,
        ):
            if mask is not None or not q.is_cuda:
                return orig_func(
                    q,
                    k,
                    v,
                    heads,
                    mask=mask,
                    attn_precision=attn_precision,
                    skip_reshape=skip_reshape,
                    skip_output_reshape=skip_output_reshape,
                    **kwargs,
                )

            if skip_reshape:
                bsz, h_q, s_q, d = q.shape
                h_kv = k.shape[1]
                s_k = k.shape[2]
            else:
                bsz, s_q, hd = q.shape
                h_q = int(heads)
                d = hd // h_q
                s_k = k.shape[1]
                h_kv = k.shape[-1] // d if d > 0 and (k.shape[-1] % d == 0) else 0

            if s_q != s_k or s_q < 256 or d not in (64, 96, 128, 256) or h_kv <= 0 or (h_q % h_kv != 0):
                return orig_func(
                    q,
                    k,
                    v,
                    heads,
                    mask=mask,
                    attn_precision=attn_precision,
                    skip_reshape=skip_reshape,
                    skip_output_reshape=skip_output_reshape,
                    **kwargs,
                )

            l_shape = ctx["latent_shape"]
            sink_toks = 0
            grid = _infer_patch_grid(l_shape, s_q)
            if grid is None and l_shape is not None:
                for ps in (2, 1, 4):
                    pt_cands = (1, 2, 4) if len(l_shape) == 5 else (1,)
                    for pt in pt_cands:
                        t_est = max(1, l_shape[2] // pt) if len(l_shape) == 5 else 1
                        vis_est = t_est * max(1, l_shape[-2] // ps) * max(1, l_shape[-1] // ps)
                        if 0 < vis_est < s_q and (s_q - vis_est) <= 2048:
                            sink_toks = -(s_q - vis_est)
                            grid = (t_est, max(1, l_shape[-2] // ps), max(1, l_shape[-1] // ps))
                            break
                    if grid is not None:
                        break

            if grid is None:
                return orig_func(
                    q,
                    k,
                    v,
                    heads,
                    mask=mask,
                    attn_precision=attn_precision,
                    skip_reshape=skip_reshape,
                    skip_output_reshape=skip_output_reshape,
                    **kwargs,
                )

            sigma = float(ctx["sigma"])
            dense = (preset == "Dense") or (sigma >= 0.94) or (s_q <= 4608 and preset == "Quality")
            sem_margin = 1.65 if preset == "Quality" else 1.25

            if skip_reshape:
                out = ray_attention_fn(
                    q,
                    k,
                    v,
                    grid_size=grid,
                    num_sink_tokens=sink_toks,
                    tensor_layout="HND",
                    dense_mode=dense,
                    step_sigma=sigma,
                    sem_margin=sem_margin,
                    qk_fp8=qk_fp8,
                    pv_fp4=pv_fp4,
                    nvfp4=nvfp4,
                )
                return out if skip_output_reshape else out.transpose(1, 2).reshape(bsz, s_q, h_q * d)

            q_nhd = q.view(bsz, s_q, h_q, d)
            h_kv = k.shape[-1] // d
            out_nhd = ray_attention_fn(
                q_nhd,
                k.view(bsz, s_k, h_kv, d),
                v.view(bsz, s_k, h_kv, d),
                grid_size=grid,
                num_sink_tokens=sink_toks,
                tensor_layout="NHD",
                dense_mode=dense,
                step_sigma=sigma,
                sem_margin=sem_margin,
                qk_fp8=qk_fp8,
                pv_fp4=pv_fp4,
                nvfp4=nvfp4,
            )
            return out_nhd.transpose(1, 2) if skip_output_reshape else out_nhd.reshape(bsz, s_q, h_q * d)

        m.set_model_unet_function_wrapper(_unet_wrapper)
        t_opts["optimized_attention_override"] = _ray_override
        return io.NodeOutput(m)


#################################################


class RayAttentionFusedDiTNode(io.ComfyNode):

    PRESETS = ["Quality", "Dense", "Fast", "Uninstall"]
    FAMILIES = [
        "auto",
        "flux",
        "flux2",
        "krea",
        "sd3",
        "zimage",
        "qwen_image",
        "qwen_image21",
        "moss",
        "wan",
        "ltxv",
        "hunyuan_video",
        "cogvideox",
        "minimax_h3",
    ]
    DESCRIPTION = (
        "Full sub-block fused Ray Attention installer (fuses QKNorm + 2D/3D RoPE + Gate + Stage-C FP8 -> to_out "
        "and empirical Jacobian dense_blocks) directly onto model.model.diffusion_model."
    )

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ArthaRayAttentionFusedDiT",
            display_name=node_prefix() + " Artha Ray Attention Fused DiT",
            category=main_cetegory() + "/Ray",
            description=cls.DESCRIPTION,
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input(
                    "preset",
                    options=cls.PRESETS,
                    default="Quality",
                ),
                io.Combo.Input(
                    "family",
                    options=cls.FAMILIES,
                    default="auto",
                ),
                io.Boolean.Input("adaptive_heads", default=True),
            ],
            outputs=[
                io.Model.Output(
                    "out_model",
                    display_name="model",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        preset: str = "Quality",
        family: str = "auto",
        adaptive_heads: bool = True,
    ) -> io.NodeOutput:
        ra = require_ray_attn()
        m = model.clone()
        dit = m.model.diffusion_model
        if preset == "Uninstall":
            ra.uninstall_dit_attention(dit)
            return io.NodeOutput(m)

        eff_fam = None if family == "auto" else family
        ra.install_dit_attention(dit, family=eff_fam, preset=preset, adaptive_heads=adaptive_heads)

        def _sigma_wrapper(apply_model, args):
            inp = args["input"]
            ts = args["timestep"]
            sig = _extract_scalar_timestep(ts)
            if sig is not None:
                _propagate_step_sigma(ra, dit, sig)
            return apply_model(inp, ts, **args["c"])

        m.set_model_unet_function_wrapper(_sigma_wrapper)
        return io.NodeOutput(m)


#################################################


class RayReleaseWorkspaceNode(io.ComfyNode):

    DESCRIPTION = "Frees static Ray Attention C++ CUDA workspace buffers and soft-clears ComfyUI VRAM cache."

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ArthaRayReleaseWorkspace",
            display_name=node_prefix() + " Artha Ray Release Workspace",
            category=main_cetegory() + "/Ray",
            description=cls.DESCRIPTION,
            inputs=[
                io.AnyType.Input("any", display_name="any"),
            ],
            outputs=[
                io.AnyType.Output("out_any", display_name="any"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("NaN")

    @classmethod
    def execute(cls, any) -> io.NodeOutput:
        ra = require_ray_attn()
        ra.release_workspace()
        mm.soft_empty_cache()
        return io.NodeOutput(any)
