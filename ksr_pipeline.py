"""Tile-based, one-step Kandinsky ImageSR inference for Forge Neo."""
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from ksr_reference.image_processor import to_srgb
from ksr_reference.tiling import boundary_aware_window, tile_positions


TIMESTEPS = {
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
TILE = 1024


def _load_models(transformer_path, vae_path):
    from ksr_backend.loader import load_models
    return load_models(transformer_path, vae_path)


@torch.inference_mode()
def run(image, factor, creativity, transformer_path, vae_path, progress, cancelled):
    if type(factor) is not int or factor not in TIMESTEPS:
        raise ValueError("Choose 2× or 4× for Kandinsky ImageSR.")
    if type(creativity) is not int or not 0 <= creativity <= 8:
        raise ValueError("Creativity must be an integer from 0 to 8.")
    if not isinstance(image, Image.Image) or min(image.size) < 1:
        raise ValueError("Choose an input image.")

    def check_cancelled():
        if cancelled():
            raise InterruptedError("Kandinsky upscale cancelled.")

    check_cancelled()
    rgb = to_srgb(image)
    width, height = rgb.size
    source_tile = TILE // factor
    stride = source_tile * 3 // 4
    ys = tile_positions(max(source_tile, height), source_tile, stride)
    xs = tile_positions(max(source_tile, width), source_tile, stride)
    count = len(xs) * len(ys)
    done = 0

    def advance():
        nonlocal done
        done += 1
        progress(done, count * 3)
        check_cancelled()

    progress(0, count * 3)
    models = _load_models(transformer_path, vae_path)
    try:
        # Complete each model phase before switching. Keep only its compact
        # latents in RAM, and replace each latent after the single flow step.
        latents = []
        for y in ys:
            for x in xs:
                check_cancelled()
                crop = rgb.crop((x, y, min(x + source_tile, width), min(y + source_tile, height)))
                pixels = torch.from_numpy(np.array(crop)).permute(2, 0, 1)[None].float().div_(255)
                if crop.size != (source_tile, source_tile):
                    pixels = F.pad(pixels, (0, source_tile - crop.width, 0, source_tile - crop.height), mode="replicate")
                pixels = F.interpolate(pixels, size=(TILE, TILE), mode="bicubic", align_corners=False)
                latents.append(models.encode(pixels.clamp_(0, 1).movedim(1, -1)))
                advance()

        for i, latent in enumerate(latents):
            check_cancelled()
            latents[i] = models.predict(latent, TIMESTEPS[factor][creativity])
            advance()
        del latent

        result = _decode_rows(models, latents, xs, ys, width * factor, height * factor,
                              factor, advance, check_cancelled)
    finally:
        models.close()

    if "A" in image.getbands() or "transparency" in image.info:
        alpha = ImageOps.exif_transpose(image).convert("RGBA").getchannel("A")
        result.putalpha(alpha.resize(result.size, Image.Resampling.LANCZOS))
    return result


def _decode_rows(models, latents, xs, ys, width, height, factor, advance, check_cancelled):
    # Once the next tile row starts, preceding scanlines cannot receive more
    # contributions. Flush them to 8-bit PIL and reuse the float buffers.
    band_height = min(TILE, height)
    sums = torch.zeros(3, band_height, width, dtype=torch.float32, device="cpu")
    weights = torch.zeros(band_height, width, dtype=torch.float32, device="cpu")
    output = Image.new("RGB", (width, height))

    @lru_cache(maxsize=16)
    def window(top, bottom, left, right):
        return boundary_aware_window(TILE, TILE, top=top, bottom=bottom, left=left,
                                     right=right, device=torch.device("cpu"))

    index = 0
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            check_cancelled()
            decoded = models.decode(latents[index])[0].movedim(-1, 0)
            latents[index] = None
            index += 1
            x *= factor
            span = min(TILE, width - x)
            w = window(row == 0, row == len(ys) - 1, col == 0, col == len(xs) - 1)[:band_height, :span]
            sums[:, :, x:x + span] += decoded[:, :band_height, :span] * w
            weights[:, x:x + span] += w
            advance()

        top = y * factor
        stop = ys[row + 1] * factor if row + 1 < len(ys) else height
        rows = stop - top
        pixels = sums[:, :rows]
        pixels.div_(weights[:rows].clamp_min_(1e-6)).mul_(255).clamp_(0, 255)
        output.paste(Image.fromarray(pixels.byte().movedim(0, -1).numpy()), (0, top))
        if stop < height:
            # NumPy supports overlapping slices when the last rows shift up.
            for buffer in (sums.numpy(), weights.numpy()):
                buffer[..., :band_height - rows, :] = buffer[..., rows:, :]
                buffer[..., band_height - rows:, :] = 0
    return output
