"""Safetensors-only loading and Forge-managed, deterministic FLUX.1 VAE inference.

Public tensors are CPU float32. VAE latents are raw (no FLUX shift/scale).
Only predict applies Kandinsky's 0.3611 scaling, then undoes it for decode.
"""
from contextlib import nullcontext
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .model import KandinskySRTransformer

VAE_SCALE = 0.3611
FLUX_CONFIG = dict(in_channels=3, out_channels=3, block_out_channels=[128, 256, 512, 512],
                   layers_per_block=2, latent_channels=16, use_quant_conv=False,
                   use_post_quant_conv=False, scaling_factor=VAE_SCALE, shift_factor=0.1159)


def _safe_path(path):
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != ".safetensors":
        raise ValueError("Select a .safetensors file.")
    return str(path)


def read_transformer(path):
    path = _safe_path(path)
    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = file.metadata() or {}
    if "transformer_config" not in metadata:
        raise ValueError("Use the Kandinsky ImageSR 2.0 single-file repack with transformer_config metadata.")
    config = json.loads(metadata["transformer_config"])
    if not isinstance(config, dict):
        raise ValueError("Invalid transformer configuration.")
    expected = dict(model_dim=2560, time_dim=512, ff_dim=10240, num_visual_blocks=50,
                    in_visual_dim=16, out_visual_dim=16, baked_latent_size=128)
    if any(config.get(key, value) != value for key, value in expected.items()):
        raise ValueError("Unsupported ImageSR architecture; use the original 5B ImageSR 2.0 repack.")
    if tuple(config.get("patch_size", [1, 2, 2])) != (1, 2, 2) or tuple(config.get("axes_dims", [32, 48, 48])) != (32, 48, 48):
        raise ValueError("Unsupported ImageSR patch or attention dimensions.")
    times = config.get("baked_timesteps", [])
    if not isinstance(times, list) or not 1 <= len(times) <= 19 or any(
            not isinstance(t, (float, int)) or not math.isfinite(t) or not 0 < t < 1 for t in times):
        raise ValueError("Invalid ImageSR baked timesteps.")
    if "vae_config" in metadata:
        scale = float(json.loads(metadata["vae_config"]).get("scaling_factor", VAE_SCALE))
        if abs(scale - VAE_SCALE) > 1e-7:
            raise ValueError("Checkpoint VAE scaling differs from FLUX.1.")
    state = load_file(path, device="cpu")
    if any(key.startswith("transformer.") for key in state):
        state = {key.removeprefix("transformer."): value for key, value in state.items()
                 if key.startswith("transformer.")}
    if any(value.dtype not in (torch.float32, torch.bfloat16, torch.float16)
           for value in state.values()):
        raise ValueError("Use the original BF16 repack; quantized checkpoints are not supported.")
    return config, state


def prepare_transformer_storage(state, device, compute_dtype):
    """Match CUDA BF16 autocast's rounding once for the large FP32 modulation layers.

    Never downcast conditioning tables/norms or alter the CPU reference path.
    """
    if device.type == "cuda" and compute_dtype == torch.bfloat16:
        return {key: value.to(torch.bfloat16)
                if "modulation.out_layer." in key and value.dtype == torch.float32 else value
                for key, value in state.items()}
    return state


def prepare_vae_state(state):
    if any(value.dtype not in (torch.float32, torch.bfloat16, torch.float16) for value in state.values()):
        raise ValueError("Use floating-point FLUX.1 VAE weights; quantized VAEs are unsupported.")
    for prefix in ("first_stage_model.", "vae."):
        if any(key.startswith(prefix) for key in state):
            state = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
            break
    if "decoder.up_blocks.0.resnets.0.norm1.weight" in state:
        from modules_forge.packages.huggingface_guess.diffusers_convert import convert_vae_state_dict
        state = convert_vae_state_dict(state)
    probe = state.get("decoder.conv_in.weight")
    if probe is None or probe.ndim != 4 or probe.shape[1] != 16:
        raise ValueError("Select the standard FLUX.1 VAE (ae.safetensors, 16 channels).")
    if "quant_conv.weight" in state or "post_quant_conv.weight" in state:
        raise ValueError("This is not the standard FLUX.1 VAE.")
    return state


def posterior_mode(model, pixels):
    """Forge's base encode samples; bypass it for ImageSR's required posterior mean."""
    moments = model.encoder(pixels)
    if model.quant_conv is not None:
        moments = model.quant_conv(moments)
    return moments.chunk(2, dim=1)[0]


class LoadedModels:
    def __init__(self, patcher, vae, compute_dtype, memory):
        self.patcher, self.vae = patcher, vae
        self.compute_dtype, self.memory = compute_dtype, memory
        self.tile_size = patcher.model.baked_latent_size * 8

    @torch.inference_mode()
    def encode(self, rgb_bhwc):
        if rgb_bhwc.ndim != 4 or rgb_bhwc.shape[-1] != 3:
            raise ValueError("Expected RGB BHWC pixels.")
        return self.vae.encode(rgb_bhwc.cpu().float().clamp(0, 1)).cpu().float()

    @torch.inference_mode()
    def predict(self, latents, t):
        if latents.ndim != 4 or latents.shape[1] != 16:
            raise ValueError("Expected raw BCHW FLUX.1 latents (16 channels).")
        index = self.patcher.model.timestep_index(float(t))
        device = self.patcher.load_device
        self.memory.load_models_gpu([self.patcher], memory_required=768 * 1024**2 * latents.shape[0])
        scaled = latents.to(device=device, dtype=torch.float32) * VAE_SCALE
        indices = torch.full((scaled.shape[0],), index, dtype=torch.long, device=device)
        autocast = (torch.autocast("cuda", dtype=self.compute_dtype)
                    if device.type == "cuda" and self.compute_dtype != torch.float32 else nullcontext())
        with autocast:
            prediction = self.patcher.model(scaled.permute(0, 2, 3, 1).unsqueeze(1), indices, self.compute_dtype)
        prediction = prediction.squeeze(1).permute(0, 3, 1, 2).float()
        return ((scaled - float(t) * prediction) / VAE_SCALE).cpu().float()

    @torch.inference_mode()
    def decode(self, raw_bchw):
        if raw_bchw.ndim != 4 or raw_bchw.shape[1] != 16:
            raise ValueError("Expected raw BCHW FLUX.1 latents (16 channels).")
        return self.vae.decode(raw_bchw.cpu().float()).cpu().float().clamp(0, 1)

    def close(self):
        for patcher in (self.patcher, self.vae.patcher):
            patcher.unpatch_model(device_to=patcher.offload_device)
            self.memory.unload_model(patcher)
        self.memory.soft_empty_cache()


def load_models(transformer_path, vae_path):
    config, state = read_transformer(transformer_path)
    vae_state = prepare_vae_state(load_file(_safe_path(vae_path), device="cpu"))
    # All Forge-dependent imports are lazy; import/test of this module is CPU-safe.
    from backend import memory_management as mm
    from backend.operations import ForgeOperations, using_forge_operations
    from backend.patcher.base import ModelPatcher
    from backend.patcher.vae import VAE
    from backend.nn.vae import IntegratedAutoencoderKL

    device = mm.get_torch_device()
    dtype = torch.bfloat16 if device.type != "cpu" and mm.should_use_bf16(device) else torch.float32
    state = prepare_transformer_storage(state, device, dtype)
    with using_forge_operations(device=torch.device("meta"), dtype=dtype, manual_cast_enabled=True):
        model = KandinskySRTransformer(config, ForgeOperations, device="meta", dtype=dtype)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model.eval().requires_grad_(False)
    model.manual_cast_dtype = dtype
    patcher = ModelPatcher(model, load_device=device, offload_device=mm.unet_offload_device(),
                           current_device=torch.device("cpu"))

    class ModeAutoencoder(IntegratedAutoencoderKL):
        def encode(self, pixels):
            return posterior_mode(self, pixels)

    vae_dtype = mm.vae_dtype()
    with using_forge_operations(device=torch.device("meta"), dtype=vae_dtype, manual_cast_enabled=True):
        autoencoder = ModeAutoencoder(**FLUX_CONFIG)
    autoencoder.load_state_dict(vae_state, strict=True, assign=True)
    autoencoder.eval().requires_grad_(False)
    vae = VAE(model=autoencoder, dtype=vae_dtype)
    # Ensure wrapper I/O uses host memory even when Forge's intermediate device is GPU.
    vae.output_device = torch.device("cpu")
    return LoadedModels(patcher, vae, dtype, mm)
