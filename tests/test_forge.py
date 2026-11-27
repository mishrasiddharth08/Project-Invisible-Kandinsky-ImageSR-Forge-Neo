"""CPU contract tests; no Forge, torch or model weights required."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory


class ForgeIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.shared = types.SimpleNamespace(models_path=self.tmp.name, sd_upscalers=[],
            opts=types.SimpleNamespace(ksr_transformer="sr.safetensors", ksr_vae="flux.safetensors", ksr_creativity=4),
            state=types.SimpleNamespace(interrupted=False, skipped=False, stopping_generation=False))
        self.shared.opts.data_labels = {}
        def add_option(key, info):
            self.shared.opts.data_labels[key] = info
            if not hasattr(self.shared.opts, key):
                setattr(self.shared.opts, key, info.default)
        self.shared.opts.add_option = add_option
        self.shared.opts.onchange = lambda key, fn, call=False: None
        for folder, filename in (("KandinskySR", "sr.safetensors"), ("VAE", "flux.safetensors")):
            path = Path(self.tmp.name) / folder / filename
            path.parent.mkdir()
            path.touch()
        self.native = types.SimpleNamespace(upscale_cache={("old", "Kandinsky ImageSR 2.0"): object(), "cc": "color correction"})
        def reload_native():
            self.shared.sd_upscalers = [types.SimpleNamespace(name="Lanczos")]
        self.native.load_upscalers = reload_native
        self.loader = types.SimpleNamespace(load_upscalers=reload_native)
        class BaseUpscaler:
            def __init__(self, create_dirs):
                pass
        class ScalerData:
            def __init__(self, name, path, scaler, scale):
                self.name, self.data_path, self.scaler, self.scale = name, path, scaler, scale
        callbacks = types.SimpleNamespace(**{name: lambda fn: None for name in
            ("on_ui_settings", "on_before_ui", "on_script_unloaded")})
        modules = types.ModuleType("modules")
        modules.shared = self.shared
        modules.modelloader = self.loader
        modules.script_callbacks = callbacks
        modules.scripts = types.SimpleNamespace(postprocessing_scripts_data=[
            types.SimpleNamespace(path="scripts/postprocessing_upscale.py", module=self.native)])
        modules.scripts_postprocessing = types.SimpleNamespace(ScriptPostprocessing=object)
        def option(default, label, component, component_args, **kwargs):
            return types.SimpleNamespace(default=default, component_args=component_args, **kwargs)
        mocks = {"modules": modules, "modules.upscaler": types.SimpleNamespace(Upscaler=BaseUpscaler, UpscalerData=ScalerData),
                 "modules.options": types.SimpleNamespace(OptionInfo=option),
                 "gradio": types.SimpleNamespace(Dropdown=object, Slider=object)}
        self.patch = patch.dict(sys.modules, mocks)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        spec = importlib.util.spec_from_file_location("ksr_forge_test", Path(__file__).parents[1] / "scripts" / "kandinsky_sr.py")
        self.integration = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.integration)

    def test_registration_refresh_idempotence_and_unload(self):
        m = self.integration
        original = self.loader.load_upscalers
        m.install()
        m.install()
        self.native.load_upscalers()
        self.assertEqual([x.name for x in self.shared.sd_upscalers], ["Lanczos", m.NAME])
        m.unload()
        self.assertIs(self.loader.load_upscalers, original)
        self.assertIs(self.native.load_upscalers, original)
        self.assertEqual([x.name for x in self.shared.sd_upscalers], ["Lanczos"])
        self.assertEqual(self.native.upscale_cache, {"cc": "color correction"})

    def test_inference_contract_progress_and_exact_scale(self):
        calls = []
        def run(image, factor, creativity, transformer, vae, progress, cancelled):
            calls.append((factor, creativity, transformer, vae, cancelled()))
            progress(3, 7)
            return "result"
        with patch.dict(sys.modules, {"ksr_pipeline": types.SimpleNamespace(run=run)}):
            scaler = self.integration.UpscalerKandinskySR()
            self.assertEqual(scaler.upscale("image", 4), "result")
            self.assertEqual(calls[0][:2], (4, 4))
            self.assertIs(type(calls[0][1]), int)
            self.assertEqual(self.shared.state.sampling_step, 3)
            self.assertEqual(self.shared.state.sampling_steps, 7)
            with self.assertRaises(ValueError):
                scaler.upscale("image", 3)

    def test_cancel_discards_returned_image(self):
        def run(*args):
            self.shared.state.skipped = True
            return "partial"
        with patch.dict(sys.modules, {"ksr_pipeline": types.SimpleNamespace(run=run)}):
            with self.assertRaises(InterruptedError):
                self.integration.UpscalerKandinskySR().upscale("image", 2)

    def test_unsafe_and_missing_paths_rejected(self):
        for value in ("", "../VAE/flux.safetensors", "missing.safetensors"):
            with self.assertRaises(ValueError):
                self.integration.resolve_model("KandinskySR", value)

    def test_metadata_and_cache_clear(self):
        pp = types.SimpleNamespace(info={"Postprocess upscaler": self.integration.NAME})
        self.integration.ScriptPostprocessingSRMetadata().process(pp)
        self.assertEqual(pp.info["SR creativity"], 4)
        self.integration.clear_cache()
        self.assertEqual(self.native.upscale_cache, {"cc": "color correction"})

    def test_reject_fractional_creativity(self):
        self.shared.opts.ksr_creativity = 0.5
        with self.assertRaisesRegex(ValueError, "integer"):
            self.integration.UpscalerKandinskySR().upscale("image", 2)

    def test_options_exist_before_before_ui_or_settings_callback(self):
        self.assertEqual(set(self.shared.opts.data_labels), set(self.integration.KEYS))
        info = self.shared.opts.data_labels["ksr_creativity"]
        self.assertIs(type(info.default), int)
        self.assertEqual(info.default, 4)
        self.assertEqual(info.component_args["step"], 1)

    def test_unload_chained_wrapper_remains_callable_without_registration(self):
        m = self.integration
        m.install()
        captured = self.loader.load_upscalers
        def third_party():
            return captured()
        self.loader.load_upscalers = third_party
        m.unload()
        self.loader.load_upscalers()
        self.assertEqual([x.name for x in self.shared.sd_upscalers], ["Lanczos"])
        m.install()
        self.loader.load_upscalers()
        self.assertEqual([x.name for x in self.shared.sd_upscalers], ["Lanczos", m.NAME])

    def test_auto_selection_requires_unique_flux_header_and_canonical_transformer(self):
        root = Path(self.tmp.name)
        canonical = "kandinsky_imagesr_2.0.safetensors"
        (root / "KandinskySR" / canonical).touch()
        self.assertEqual(self.integration.default_model("KandinskySR"), canonical)
        vae = root / "VAE" / "FLUX.1-VAE-BF16--For-FLUX.1-Dev+SRPO+Krea-Dev+Z-Image.safetensors"
        header = json.dumps({"decoder.conv_in.weight": {"shape": [512, 16, 3, 3]},
                             "encoder.conv_in.weight": {"shape": [128, 3, 3, 3]}}).encode()
        vae.write_bytes(len(header).to_bytes(8, "little") + header)
        self.assertEqual(self.integration.default_model("VAE"), vae.name)
        (root / "VAE" / "ae.safetensors").write_bytes(vae.read_bytes())
        self.assertEqual(self.integration.default_model("VAE"), "")

    def test_cache_guard_invalidates_when_same_filename_changes(self):
        class Native:
            def process(inner, pp):
                pass
            def _upscale(inner, image, info, upscaler):
                return self.native.upscale_cache.setdefault(("result", upscaler.name), image)
        self.native.ScriptPostprocessingUpscale = Native
        m = self.integration
        m.install()
        scaler = types.SimpleNamespace(name=m.NAME)
        obj = Native()
        self.assertEqual(obj._upscale("first", {}, scaler), "first")
        self.assertEqual(obj._upscale("cached", {}, scaler), "first")
        (Path(self.tmp.name) / "KandinskySR" / "sr.safetensors").write_bytes(b"replaced")
        self.assertEqual(obj._upscale("new", {}, scaler), "new")

    def test_cache_guard_preserves_cc_and_other_upscalers_and_tracks_image_geometry(self):
        class Native:
            def process(inner, pp):
                pass
            def _upscale(inner, image, info, upscaler):
                return self.native.upscale_cache.setdefault(("pixels", upscaler.name), image)
        self.native.ScriptPostprocessingUpscale = Native
        self.native.upscale_cache[("other", "Lanczos")] = "keep"
        self.integration.install()
        scaler = types.SimpleNamespace(name=self.integration.NAME)
        first = types.SimpleNamespace(size=(2, 6), mode="RGB", info={})
        second = types.SimpleNamespace(size=(3, 4), mode="RGB", info={})
        native = Native()
        self.assertIs(native._upscale(first, {}, scaler), first)
        self.assertIs(native._upscale(second, {}, scaler), second)
        third = types.SimpleNamespace(size=(3, 4), mode="RGB", info={"icc_profile": b"profile"})
        self.assertIs(native._upscale(third, {}, scaler), third)
        self.assertEqual(self.native.upscale_cache["cc"], "color correction")
        self.assertEqual(self.native.upscale_cache[("other", "Lanczos")], "keep")

    def test_native_progress_first_last_and_restoration(self):
        state = self.shared.state
        seen = []
        class Native:
            def process(inner, pp):
                return inner._upscale("image", {}, types.SimpleNamespace(name=self.integration.NAME))
            def _upscale(inner, image, info, upscaler):
                seen.append((state.job_no, state.sampling_step, state.sampling_steps))
                state.sampling_step, state.sampling_steps = 2, 4
                seen.append(0.01 + state.job_no / state.job_count + 0.5 / state.job_count)
                return image
        self.integration._install_cache_guard(Native)
        for job_no in (1, 3):
            state.job_no, state.job_count = job_no, 3
            state.sampling_step, state.sampling_steps = 7, 9
            Native().process(None)
            self.assertEqual(seen[-2], (job_no - 1, 0, 1))
            self.assertLess(seen[-1], 1)
            self.assertEqual((state.job_no, state.sampling_step, state.sampling_steps), (job_no, 7, 9))

    def test_native_progress_restored_on_cancel_error_and_unrelated_scalers(self):
        state = self.shared.state
        for exception in (InterruptedError, ValueError):
            class Native:
                def process(inner, pp):
                    return inner._upscale("image", {}, types.SimpleNamespace(name=self.integration.NAME))
                def _upscale(inner, *args):
                    state.sampling_step, state.sampling_steps = 1, 3
                    raise exception("test")
            self.integration._install_cache_guard(Native)
            state.skipped = state.interrupted = False
            state.job_no, state.job_count, state.sampling_step, state.sampling_steps = 1, 1, 7, 9
            if exception is InterruptedError:
                Native().process(None)
                self.assertTrue(state.skipped)
            else:
                with self.assertRaises(ValueError):
                    Native().process(None)
            self.assertEqual((state.job_no, state.sampling_step, state.sampling_steps), (1, 7, 9))
        state.skipped = False
        class Ordinary:
            def process(inner, pp):
                pass
            def _upscale(inner, *args):
                self.assertEqual((state.job_no, state.sampling_step, state.sampling_steps), (1, 7, 9))
        self.integration._install_cache_guard(Ordinary)
        Ordinary()._upscale("image", {}, types.SimpleNamespace(name="Lanczos"))

    def test_actual_installed_forge_extras_source_cpu_smoke(self):
        """Run installed native scripts, mocking host services and inference only."""
        host = Path(os.environ.get("KSR_FORGE_ROOT", Path(__file__).resolve().parents[3]))
        if not (host / "scripts/postprocessing_upscale.py").is_file():
            self.skipTest("Set KSR_FORGE_ROOT to run native-source CPU smoke")
        from PIL import Image
        import numpy as np
        def load(name, path):
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            self.addCleanup(sys.modules.pop, name, None)
            spec.loader.exec_module(module)
            return module
        modules = sys.modules["modules"]
        modules.errors = types.SimpleNamespace(display=lambda *args: None)
        runner_module = load("ksr_native_runner", host / "modules/scripts_postprocessing.py")
        modules.scripts_postprocessing = runner_module
        additions = {
            "modules.modelloader": self.loader,
            "modules.processing": types.SimpleNamespace(apply_color_correction=lambda a, b: b, setup_color_correction=lambda x: x),
            "modules.ui": types.SimpleNamespace(switch_values_symbol="swap"),
            "modules.ui_common": types.SimpleNamespace(create_refresh_button=lambda *args: None),
            "modules.ui_components": types.SimpleNamespace(FormRow=object, InputAccordion=object, ToolButton=object),
        }
        with patch.dict(sys.modules, additions):
            native = load("ksr_native_upscale", host / "scripts/postprocessing_upscale.py")
        modules.scripts.postprocessing_scripts_data[0].module = native
        self.shared.opts.upscaling_max_images_in_cache = 2
        self.shared.opts.postprocessing_operation_order = []
        self.shared.opts.postprocessing_disable_in_extras = []
        self.integration.install()
        script = native.ScriptPostprocessingUpscale()
        script.args_from, script.args_to = 0, 3
        script.controls = dict.fromkeys(("upscale_mode", "upscale_by", "upscaler_1_name"))
        runner = runner_module.ScriptPostprocessingRunner()
        runner.scripts, runner.ui_created = [script], True
        args = runner.create_args_for_run({"Upscale": {"upscale_mode": 0, "upscale_by": 2,
            "upscaler_1_name": self.integration.NAME}})
        pp = runner_module.PostprocessedImage(Image.new("RGB", (17, 19)))
        def run(image, factor, creativity, *args):
            self.assertIs(type(creativity), int)
            return image.resize((image.width * factor, image.height * factor))
        with patch.dict(sys.modules, {"ksr_pipeline": types.SimpleNamespace(run=run)}):
            runner.run(pp, args)
        self.assertEqual(pp.image.size, (34, 38))
        self.assertEqual(pp.info["Postprocess upscaler"], self.integration.NAME)

        # Exercise the real outer native batch loop, including state.end().
        state = self.shared.state
        state.begin = lambda **kwargs: (setattr(state, "interrupted", False), setattr(state, "skipped", False))
        state.end = lambda: setattr(state, "ended", True)
        state.nextjob = lambda: None
        state.assign_current_image = lambda image: None
        modules.devices = types.SimpleNamespace(torch_gc=lambda: None)
        modules.images = types.SimpleNamespace(fix_image=lambda image: image, read_info_from_image=lambda image: (None, {}))
        modules.infotext_utils = types.SimpleNamespace(quote=str)
        modules.ui_common = types.SimpleNamespace(plaintext_to_html=lambda text: text)
        modules.scripts.scripts_postproc = runner
        opts = self.shared.opts
        opts.outdir_samples, opts.outdir_extras_samples = "", ""
        opts.use_original_name_batch, opts.enable_pnginfo = False, False
        with patch.dict(sys.modules, {"av": types.SimpleNamespace(), "modules.shared": self.shared}):
            outer = load("ksr_native_postprocessing", host / "modules/postprocessing.py")
        first, second = Image.new("RGB", (20, 21)), Image.new("RGB", (22, 23))
        for stop in (False, True):
            native.upscale_cache.clear()
            calls = []
            def cancelled_run(image, factor, creativity, *callbacks):
                calls.append(image)
                if len(calls) == 1:
                    state.interrupted = stop
                    state.skipped = not stop
                    raise InterruptedError("test cancellation")
                return image.resize((image.width * factor, image.height * factor))
            with patch.dict(sys.modules, {"ksr_pipeline": types.SimpleNamespace(run=cancelled_run)}):
                outputs, _, _ = outer.run_postprocessing(1, None, [first, second], "", "", True, "", *args, save_output=False)
            self.assertTrue(state.ended)
            if stop:
                self.assertEqual(outputs, [])
                self.assertEqual(len(calls), 1)
            else:
                self.assertEqual([image.size for image in outputs], [(44, 46)])
                self.assertEqual(len(calls), 2)
            self.assertFalse(any(key[0] == hash(np.array(first.getdata()).tobytes())
                                 for key in native.upscale_cache if isinstance(key, tuple)))

        # A later ordinary job succeeds after Stop, using native state.begin().
        with patch.dict(sys.modules, {"ksr_pipeline": types.SimpleNamespace(run=run)}):
            outputs, _, _ = outer.run_postprocessing(0, first, None, "", "", True, "", *args, save_output=False)
        self.assertEqual([image.size for image in outputs], [(40, 42)])

        # The second selected upscaler must not run after SR cancellation.
        native.upscale_cache.clear()
        state.interrupted = state.skipped = False
        def must_not_run(*args):
            self.fail("second upscaler ran after cancellation")
        self.shared.sd_upscalers.append(types.SimpleNamespace(name="second", data_path="second",
            scaler=types.SimpleNamespace(upscale=must_not_run)))
        def cancel(*args):
            state.skipped = True
            raise InterruptedError("skip")
        pp = runner_module.PostprocessedImage(first)
        with patch.dict(sys.modules, {"ksr_pipeline": types.SimpleNamespace(run=cancel)}):
            script.process(pp, upscale_mode=0, upscale_by=2, upscaler_1_name=self.integration.NAME,
                           upscaler_2_name="second", upscaler_2_visibility=0.5)
        self.assertTrue(state.skipped)

        # Cancelling SR as the second scaler exits before mismatched-size blending.
        state.interrupted = state.skipped = False
        native.upscale_cache.clear()
        self.shared.sd_upscalers.append(types.SimpleNamespace(name="ordinary", data_path="ordinary",
            scaler=types.SimpleNamespace(upscale=lambda image, scale, path:
                image.resize((image.width * int(scale), image.height * int(scale))))))
        pp = runner_module.PostprocessedImage(first)
        with patch.dict(sys.modules, {"ksr_pipeline": types.SimpleNamespace(run=cancel)}):
            script.process(pp, upscale_mode=0, upscale_by=2, upscaler_1_name="ordinary",
                           upscaler_2_name=self.integration.NAME, upscaler_2_visibility=0.5)
        self.assertTrue(state.skipped)
        self.assertIs(pp.image, first)


if __name__ == "__main__":
    unittest.main()
