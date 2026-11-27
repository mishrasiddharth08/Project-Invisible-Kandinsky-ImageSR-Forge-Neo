import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

import ksr_pipeline as pipeline
from ksr_reference.image_processor import image_to_tensor, tensor_to_pil
from ksr_reference.tiling import boundary_aware_window, pad_to_min_tile, tile_positions


class FakeModels:
    def encode(self, pixels):
        return pixels.movedim(-1, 1)

    def predict(self, latent, timestep):
        # Make tile edges depend on context so the overlap weights matter.
        return latent * (1 - timestep) + latent.mean(dim=(2, 3), keepdim=True) * timestep

    def decode(self, latent):
        return latent.movedim(1, -1)

    def close(self):
        self.closed = True


def reference(image, factor, tile, t):
    # Full-frame accumulation, as in the official pipeline.
    source = tile // factor
    padded, h, w = pad_to_min_tile(image_to_tensor(image), source)
    ys, xs = (tile_positions(n, source, source * 3 // 4) for n in padded.shape[-2:])
    height, width = (n * factor for n in padded.shape[-2:])
    acc = torch.zeros(1, 3, height, width)
    weights = torch.zeros(1, 1, height, width)
    for y in ys:
        for x in xs:
            value = F.interpolate(padded[:, :, y:y+source, x:x+source], size=(tile, tile),
                                  mode="bicubic", align_corners=False).clamp(0, 1)
            prediction = FakeModels().predict(value, t)
            win = boundary_aware_window(tile, tile, top=y == ys[0], bottom=y == ys[-1],
                                        left=x == xs[0], right=x == xs[-1], device="cpu")
            region = (..., slice(y*factor, y*factor+tile), slice(x*factor, x*factor+tile))
            acc[region] += prediction * win
            weights[region] += win
    return tensor_to_pil((acc / weights.clamp_min(1e-6))[:, :, :h*factor, :w*factor])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.models = FakeModels()
        self.loader = self.enterContext(patch.object(pipeline, "_load_models", return_value=self.models))
        self.enterContext(patch.object(pipeline, "TILE", 32))

    def run_sr(self, image, factor=2, creativity=4, progress=lambda *_: None, cancelled=lambda: False):
        return pipeline.run(image, factor, creativity, "model", "vae", progress, cancelled)

    def test_rolling_blend_matches_full_frame(self):
        rng = np.random.default_rng(4881)
        for h, w in ((1, 1), (3, 111), (45, 7), (19, 17), (51, 63), (48, 48)):
            image = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
            for factor in (2, 4):
                with self.subTest(h=h, w=w, factor=factor):
                    steps = []
                    output = self.run_sr(image, factor, progress=lambda a,b: steps.append((a,b)))
                    baseline = reference(image, factor, 32, pipeline.TIMESTEPS[factor][4])
                    np.testing.assert_array_equal(np.array(output), np.array(baseline))
                    self.assertEqual(steps, [(i, steps[-1][1]) for i in range(steps[-1][1]+1)])
                    self.assertTrue(self.models.closed)

    def test_orientation_and_transparency(self):
        image = Image.new("RGBA", (3, 5), (50, 120, 30, 90))
        image.getexif()[274] = 6
        output = self.run_sr(image)
        self.assertEqual(output.size, (10, 6))
        self.assertEqual(output.getchannel("A").getextrema(), (90, 90))

    def test_rejects_invalid_options_before_load(self):
        for factor, creativity in ((1, 4), (3, 0), (2, 9), (2, -1), (4, 0.5), (2, True)):
            with self.assertRaises(ValueError):
                self.run_sr(Image.new("RGB", (8,8)), factor, creativity)
        self.loader.assert_not_called()

    def test_cancellation_and_failure_release_models(self):
        image = Image.new("RGB", (8, 8))
        for stop in (1, 2, 3):
            steps = []
            with self.assertRaises(InterruptedError):
                self.run_sr(image, progress=lambda a,b: steps.append(a),
                            cancelled=lambda: stop in steps)
            self.assertTrue(self.models.closed)
        with patch.object(self.models, "predict", side_effect=RuntimeError("OOM")):
            with self.assertRaisesRegex(RuntimeError, "OOM"):
                self.run_sr(image)
        self.assertTrue(self.models.closed)
        self.assertEqual(self.run_sr(image).size, (16, 16))
