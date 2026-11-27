Native transformer adapted from https://github.com/the-aSak/ComfyUI-KSR-Unofficial
(`native/model.py`, MIT, copyright 2026 the-aSak).
Source revision: `ff5e2ee1eef01c58722f0e978f24f3bd0754cce0`.
Algorithm and baked checkpoint architecture from
https://github.com/kandinskylab/kandinsky-image-sr (MIT, copyright 2026 kandinskylab).
Reference revision: `6c2405796cf7576b0cffff27acd103d667b91ca8`.
The upstream native model mirrors Hugging Face Diffusers Kandinsky 5 building blocks
(Apache-2.0); the accompanying license is retained.

Changes: Forge attention, operations and managed model patchers; safetensors-only loading;
deterministic Forge VAE posterior means; explicit raw-latent normalization boundary.
No model weights are distributed. FLUX.1-schnell VAE weights are Apache-2.0.
