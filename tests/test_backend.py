"""CPU numerical/API checks, never import Forge or load production weights."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ksr_backend.loader import (LoadedModels, VAE_SCALE, posterior_mode, prepare_vae_state,
                                read_transformer, prepare_transformer_storage)
from ksr_backend.model import KandinskySRTransformer, SelfAttention


class BackendTests(unittest.TestCase):
    def test_posterior_mean_never_samples(self):
        mean = torch.randn(1, 16, 2, 2)
        model = SimpleNamespace(encoder=lambda pixels: torch.cat((mean, torch.ones_like(mean) * 100), 1),
                                quant_conv=None)
        rng = torch.random.get_rng_state().clone()
        self.assertTrue(torch.equal(posterior_mode(model, None), mean))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))

    def test_predict_corrects_scaled_latent_without_shift(self):
        class Flow:
            baked_latent_size = 128
            def timestep_index(self, t):
                if t != .244:
                    raise ValueError("unbaked")
                return 0
            def __call__(self, x, index, dtype):
                self.seen = x.clone()
                return torch.ones_like(x) * 2
        flow = Flow()
        patcher = SimpleNamespace(model=flow, load_device=torch.device("cpu"))
        backend = LoadedModels(patcher, None, torch.float32, SimpleNamespace(load_models_gpu=Mock()))
        raw = torch.ones(1, 16, 2, 2) * 3
        out = backend.predict(raw, .244)
        torch.testing.assert_close(flow.seen, raw.permute(0, 2, 3, 1).unsqueeze(1) * VAE_SCALE)
        torch.testing.assert_close(out, raw - .244 * 2 / VAE_SCALE)
        self.assertEqual(out.device.type, "cpu")
        self.assertEqual(out.dtype, torch.float32)
        with self.assertRaises(ValueError):
            backend.predict(raw, .25)

    def test_encode_decode_layout_and_raw_latents(self):
        vae = SimpleNamespace(encode=Mock(return_value=torch.ones(1, 16, 2, 2)),
                              decode=Mock(return_value=torch.tensor([[[[-1., .5, 2.]]]])))
        backend = LoadedModels(SimpleNamespace(model=SimpleNamespace(baked_latent_size=128)), vae,
                               torch.float32, None)
        torch.testing.assert_close(backend.encode(torch.zeros(1, 16, 16, 3)), torch.ones(1, 16, 2, 2))
        raw = torch.ones(1, 16, 2, 2)
        out = backend.decode(raw)
        torch.testing.assert_close(vae.decode.call_args.args[0], raw)
        torch.testing.assert_close(out, torch.tensor([[[[0., .5, 1.]]]]))

    def test_vae_validation_and_prefix(self):
        state = {"vae.decoder.conv_in.weight": torch.zeros(512, 16, 3, 3)}
        self.assertIn("decoder.conv_in.weight", prepare_vae_state(state))
        for channels in (4, 64, 128):
            with self.assertRaisesRegex(ValueError, "FLUX.1"):
                prepare_vae_state({"decoder.conv_in.weight": torch.zeros(1, channels, 1, 1)})

    def test_single_file_metadata_and_tensor_roundtrip(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            config = dict(baked_timesteps=[.15, .244], baked_latent_size=128)
            tensor = torch.randn(2, 2)
            save_file({"weight": tensor}, str(path), metadata={"transformer_config": json.dumps(config)})
            loaded_config, state = read_transformer(path)
            self.assertEqual(loaded_config, config)
            torch.testing.assert_close(state["weight"], tensor)
            save_file({"weight": tensor}, str(path))
            with self.assertRaisesRegex(ValueError, "metadata"):
                read_transformer(path)

    def test_reject_oversized_architecture_before_constructing(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            for config in (dict(num_visual_blocks=100000, baked_timesteps=[.15]),
                           dict(baked_timesteps=[.15] * 100000)):
                save_file({"weight": torch.zeros(1)}, str(path),
                          metadata={"transformer_config": json.dumps(config)})
                with self.assertRaises(ValueError):
                    read_transformer(path)

    def test_reject_nonfloating_weights(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            save_file({"weight": torch.zeros(1, dtype=torch.int8)}, str(path),
                      metadata={"transformer_config": json.dumps(dict(baked_timesteps=[.15]))})
            with self.assertRaisesRegex(ValueError, "quantized"):
                read_transformer(path)

    def test_genuine_pinned_release_header(self):
        # Actual hmdlsk single-file header, original 5B/20-head transformer.
        config = dict(_class_name="KandinskyImageSRBakedTransformer3DModel", _diffusers_version="0.41.0",
            attention_type="regular", axes_dims=[32, 48, 48], baked_latent_size=128,
            baked_timesteps=[.07, .086, .1, .118, .134, .15, .17, .18, .1885, .207, .21,
                             .2255, .244, .27, .278, .3, .312, .346, .38],
            ff_dim=10240, in_visual_dim=16, model_dim=2560, num_visual_blocks=50,
            out_visual_dim=16, patch_size=[1, 2, 2], time_dim=512, visual_cond=False)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            save_file({"weight": torch.zeros(1)}, str(path),
                      metadata={"transformer_config": json.dumps(config)})
            loaded, _ = read_transformer(path)
            self.assertEqual(loaded, config)
        # Production architecture builds on meta only; no full weights/CPU allocation.
        model = KandinskySRTransformer(config, torch.nn, device="meta", dtype=torch.bfloat16)
        self.assertEqual(model.visual_transformer_blocks[0].self_attention.num_heads, 20)
        self.assertEqual(model.visual_transformer_blocks[0].self_attention.query_norm.weight.shape, (128,))

    def test_modulation_storage_preserves_autocast_math(self):
        layer = torch.nn.Linear(8, 16)
        x = torch.randn(4, 8)
        state = {"visual_modulation.out_layer.weight": layer.weight.detach(),
                 "visual_modulation.out_layer.bias": layer.bias.detach(),
                 "time_embed_table": torch.randn(2, 8), "xattn_bias_table": torch.randn(2, 16)}
        optimized = prepare_transformer_storage(state, torch.device("cuda"), torch.bfloat16)
        self.assertEqual(optimized["visual_modulation.out_layer.weight"].dtype, torch.bfloat16)
        for key in ("time_embed_table", "xattn_bias_table"):
            self.assertIs(optimized[key], state[key])
        self.assertIs(prepare_transformer_storage(state, torch.device("cpu"), torch.bfloat16), state)
        self.assertIs(prepare_transformer_storage(state, torch.device("cuda"), torch.float32), state)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            before = layer(x)
            after = torch.nn.functional.linear(x, optimized["visual_modulation.out_layer.weight"],
                                                optimized["visual_modulation.out_layer.bias"])
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_tiny_native_transformer_forward(self):
        config = dict(in_visual_dim=16, out_visual_dim=16, model_dim=12, time_dim=4,
                      ff_dim=24, num_visual_blocks=1, patch_size=[1, 2, 2], axes_dims=[2, 2, 2],
                      baked_latent_size=4, baked_timesteps=[.15, .244])
        model = KandinskySRTransformer(config, torch.nn, device="cpu", dtype=torch.float32)
        with torch.no_grad():
            for buffer in model.buffers():
                buffer.zero_()
            output = model(torch.randn(1, 1, 4, 4, 16), torch.tensor([1]), torch.float32)
        self.assertEqual(output.shape, (1, 1, 4, 4, 16))
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(model.timestep_index(.244), 1)
        with self.assertRaises(ValueError):
            model.timestep_index(.2)

    def test_tiny_transformer_bf16_storage_autocast_parity(self):
        config = dict(model_dim=12, time_dim=4, ff_dim=24, num_visual_blocks=1,
                      patch_size=[1, 2, 2], axes_dims=[2, 2, 2], baked_latent_size=4,
                      baked_timesteps=[.15, .244])
        original = KandinskySRTransformer(config, torch.nn, device="cpu", dtype=torch.float32)
        with torch.no_grad():
            for buffer in original.buffers():
                buffer.normal_()
        converted = KandinskySRTransformer(config, torch.nn, device="cpu", dtype=torch.float32)
        converted.load_state_dict(prepare_transformer_storage(original.state_dict(), torch.device("cuda"),
                                                              torch.bfloat16), assign=True)
        pixels = torch.randn(1, 1, 4, 4, 16)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            before = original(pixels, torch.tensor([1]), torch.bfloat16)
            after = converted(pixels, torch.tensor([1]), torch.bfloat16)
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_close_only_owned_models(self):
        patchers = [SimpleNamespace(unpatch_model=Mock(), offload_device=torch.device("cpu"),
                                    model=SimpleNamespace(baked_latent_size=128)) for _ in range(2)]
        memory = SimpleNamespace(unload_model=Mock(), soft_empty_cache=Mock())
        backend = LoadedModels(patchers[0], SimpleNamespace(patcher=patchers[1]), torch.float32, memory)
        backend.close()
        self.assertEqual(memory.unload_model.call_count, 2)
        for patcher in patchers:
            patcher.unpatch_model.assert_called_once_with(device_to=torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
