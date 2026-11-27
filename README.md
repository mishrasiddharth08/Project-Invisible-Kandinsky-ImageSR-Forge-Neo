# Kandinsky ImageSR 2.0 for Forge Neo

Enlarge an existing image by **2× or 4×** in **Extras → Upscale**. The same checkpoint handles both sizes. Creativity ranges from 0 to 8. Start at 4 for the model default or 0 when you want to keep a face close to the source. Fine details are synthesized. Check small lettering and facial features against the original.

**Preview.** Tested on CPU with Forge Neo. GPU image quality, speed and VRAM use still need a live test.

| Input · 192 × 192 | Forge Extras · 4× · creativity 4 |
| --- | --- |
| [![192-pixel source](examples/nasa-astronaut-input-192.png)](examples/nasa-astronaut-input-192.png) | [<img src="examples/nasa-astronaut-kandinsky-4x.png" width="320" alt="768-pixel Kandinsky output">](examples/nasa-astronaut-kandinsky-4x.png) |

The native Extras API returned this 768 × 768 portrait in 145 seconds on eight CPU threads, with the model, VAE and creativity recorded in its response. Hair and fabric look sharper. The suit patch lettering changes. Compared at the original photo's 512 × 512 resolution, Lanczos retained higher pixel fidelity on this example (28.67 dB PSNR) than ImageSR (25.58 dB). The original NASA photograph is available through [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut).

## Install

1. In Forge, open **Extensions → Install from URL** and paste `https://github.com/mishrasiddharth08/Project-Invisible-Kandinsky-ImageSR-Forge-Neo.git`. Install and restart Forge when your queue is idle.
2. Put the single-file [ImageSR transformer](https://huggingface.co/hmdlsk/Kandinsky-ImageSR-2.0-ComfyUI/blob/fe751487978da1aa668da4e1e9a738174826e5cf/kandinsky_imagesr_2.0.safetensors) in `models/KandinskySR/`. On Windows, you can run the following command in the installed extension folder. It downloads 10.25 GB, supports resuming and verifies the published SHA-256.

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\download-model.ps1
   ```

3. Use a standard FLUX.1 VAE from `models/VAE/`. The [FLUX.1-schnell autoencoder](https://huggingface.co/black-forest-labs/FLUX.1-schnell/blob/main/ae.safetensors) works with this model architecture. Forge's existing Python environment supplies the dependencies.
4. In **Settings → Super resolution**, check the transformer and VAE. Refresh the selectors if you added files while Forge was open. Choose the files if a selector is blank, then click **Apply settings**.

## Upscale

Open **Extras**, add an image and enable **Upscale**. Choose **Kandinsky ImageSR 2.0** as the first upscaler. Select **Scale by** and set **2** or **4**, leave the maximum side length at **0**, then click **Generate**. A size limit that changes the scale to a fractional value will be rejected. Use the regular Extras batch and save controls for multiple images.

Both scale factors use one learned flow step with a scale-specific, calibrated timestep. Grayscale inputs are processed as RGB. For RGBA input, the model enhances the color channels and the extension resizes the existing transparency mask. The released backend accepts the full single-file transformer and a separate FLUX.1 autoencoder.

## Memory and integration

The extension encodes 1024-pixel output tiles, runs the transformer over the encoded tiles, and then decodes them. Grouping tiles by phase lets Forge manage the transformer and VAE without switching between them for every tile. Each prediction replaces its input latent in CPU memory. The float blending buffers hold at most 1024 output rows. An 8192 × 8192 output therefore needs **128 MiB** for those two buffers, compared with **1024 MiB** for a full-frame float blend. These figures exclude the output image, model weights, latents and temporary arrays.

Forge owns the queue, gallery and saving. Registration uses a small compatibility hook because this Forge revision rebuilds its upscaler list internally. The extension releases its loaded models after each job. Startup does not fetch weights. Disable or uninstall it from Extensions and restart to remove the integration. Model files are stored separately.

On CUDA hardware running BF16 inference, the backend stores the 102 modulation weights and biases in the precision used by autocast. For the pinned checkpoint, that reduces their combined storage by **1.11 GiB**. This is a weight-size calculation. Peak VRAM also depends on activations, attention and Forge's offloading decisions.

## API

With Forge's API enabled, select the same name in the native Extras request, for example:

```json
{
  "image": "<base64 PNG>",
  "upscaler_1": "Kandinsky ImageSR 2.0",
  "resize_mode": 0,
  "upscaling_resize": 2
}
```

Send this to `POST /sdapi/v1/extra-single-image`. Settings use the native `/sdapi/v1/options` fields `ksr_transformer`, `ksr_vae` and `ksr_creativity`. A cancelled image is discarded. A single-image request that returns no image can produce a server error in this Forge revision. Batch requests return the images that completed.

## Verification

The tested Forge Neo checkout was `6d5aa3bc0c9316a0764a4b61ea76835fb4d82fb1` with Python 3.13 and PyTorch 2.13. The isolated host started on CPU, listed ImageSR in its native Extras upscaler choices and returned its settings through the HTTP API. Using the complete checkpoint and a FLUX.1 VAE, the pipeline enlarged a 512 × 512 test image to 1024 × 1024 in 119 seconds on eight CPU threads. Its encode, transformer and decode stages returned finite values, and both model handles were released.

The 30 CPU tests cover incompatible checkpoints, deterministic VAE encoding, tile seams, odd sizes, transparency, cancellation and cache invalidation. To run the suite from this folder, use Forge's Python with `-m unittest discover -s tests`. When running outside the standard Forge extension directory, set `KSR_FORGE_ROOT` to the Forge checkout to include the host-source test.

A CPU comparison fed the same decoded tiles into both blending implementations to construct a 4096 × 4096 image. The rolling blend and upstream-style full-frame blend produced identical RGB bytes. On this Windows host, the additional peak working set during assembly was approximately **198 MiB** and **967 MiB**, respectively. This measures CPU output assembly only. On Windows, run `python tools/benchmark_blend.py rolling` and `python tools/benchmark_blend.py full` with Forge's Python to reproduce the comparison in separate processes.

## Sources

- The [official Kandinsky ImageSR repository](https://github.com/kandinskylab/kandinsky-image-sr/tree/6c2405796cf7576b0cffff27acd103d667b91ca8) supplies the model contract, calibrated timesteps, color handling and overlap window. The unmodified reference helpers and their MIT license are under `ksr_reference/`. The [official model card](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) explains the baked conditioning and resolution contract.
- The transformer adapts [the-aSak's native implementation](https://github.com/the-aSak/ComfyUI-KSR-Unofficial/tree/ff5e2ee1eef01c58722f0e978f24f3bd0754cce0) to Forge operations, attention and model handling. Attribution and third-party licenses are under `ksr_backend/`.
- A [community comparison on a 16 GB card](https://www.reddit.com/r/StableDiffusion/comments/1y6ic85/kandinsky_imagesr_20_vs_seedvr2_vs_steppe_on_a_16/) illustrates how creativity affects faces. Its timings were measured with ComfyUI.
