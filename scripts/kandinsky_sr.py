"""Native Forge upscaler integration; inference stays lazy."""
from pathlib import Path
import json
import sys

from modules import modelloader, script_callbacks, scripts, scripts_postprocessing, shared
from modules.upscaler import Upscaler, UpscalerData

ROOT = Path(__file__).resolve().parents[1]
NAME = "Kandinsky ImageSR 2.0"
KEYS = ("ksr_transformer", "ksr_vae", "ksr_creativity")


def flux_vae(path):
    """Inspect tensor shapes only; do not load weights or torch."""
    try:
        with Path(path).open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size < 16 * 1024 * 1024:
                return False
            header = json.loads(stream.read(size))
        for prefix in ("", "vae.", "first_stage_model."):
            probe = header.get(prefix + "decoder.conv_in.weight", {}).get("shape")
            encoder = header.get(prefix + "encoder.conv_in.weight", {}).get("shape")
            if probe == [512, 16, 3, 3] and encoder == [128, 3, 3, 3]:
                return not any(prefix + key in header for key in ("quant_conv.weight", "post_quant_conv.weight"))
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return False


def default_model(folder):
    files = model_files(folder)
    if folder == "KandinskySR":
        matches = [name for name in files if Path(name).name == "kandinsky_imagesr_2.0.safetensors"]
    else:
        canonical = {"ae.safetensors", "flux.1-vae-bf16--for-flux.1-dev+srpo+krea-dev+z-image.safetensors"}
        matches = [name for name in files if Path(name).name.lower() in canonical
                   and flux_vae(Path(shared.models_path) / folder / name)]
    return matches[0] if len(matches) == 1 else ""


def asset_signature():
    signature = [getattr(shared.opts, "ksr_creativity", 4)]
    for key, folder in zip(KEYS, ("KandinskySR", "VAE")):
        name = getattr(shared.opts, key, "")
        path = Path(resolve_model(folder, name))
        try:
            stat = path.stat()
            signature.extend((str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        except OSError:
            signature.append(str(path))
    return tuple(signature)


def model_files(folder):
    root = Path(shared.models_path) / folder
    if not root.is_dir():
        return []
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")
                  if p.is_file() and p.suffix.lower() == ".safetensors")


def resolve_model(folder, value):
    root = (Path(shared.models_path) / folder).resolve()
    relative = Path(str(value or ""))
    error = f"Select a valid {folder} safetensors file in Settings > Super resolution"
    if relative.anchor or ".." in relative.parts or relative.suffix.lower() != ".safetensors":
        raise ValueError(error)
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(error)
    return str(path)


def native_modules():
    for data in scripts.postprocessing_scripts_data:
        module = data.module
        if Path(data.path).name == "postprocessing_upscale.py":
            yield module


def clear_cache():
    for module in native_modules():
        for key in list(module.upscale_cache):
            if isinstance(key, tuple) and len(key) > 1 and key[1] == NAME:
                del module.upscale_cache[key]


class UpscalerKandinskySR(Upscaler):
    name = NAME

    def __init__(self):
        super().__init__(False)
        self.scalers = [UpscalerData(NAME, "kandinsky-sr", self, 2)]

    def load_model(self, path):
        # Pipeline controls its own lazy load and release lifecycle.
        return None

    def do_upscale(self, img, selected_model):
        raise RuntimeError("Use upscale() with a 2x or 4x scale")

    def upscale(self, img, scale, selected_model=None):
        if scale not in (2, 4):
            raise ValueError("Kandinsky ImageSR supports exactly 2x or 4x; select Scale by 2 or 4")
        creativity = getattr(shared.opts, "ksr_creativity", 4)
        if isinstance(creativity, bool) or not isinstance(creativity, (int, float)) or not 0 <= creativity <= 8 or int(creativity) != creativity:
            raise ValueError("Creativity must be an integer between 0 and 8")
        creativity = int(creativity)
        transformer = resolve_model("KandinskySR", getattr(shared.opts, "ksr_transformer", ""))
        vae = resolve_model("VAE", getattr(shared.opts, "ksr_vae", ""))
        state = shared.state

        def cancelled():
            return bool(state.interrupted or state.skipped or getattr(state, "stopping_generation", False))

        def progress(done, total):
            state.sampling_steps = max(1, int(total))
            state.sampling_step = min(max(0, int(done)), state.sampling_steps)
            state.textinfo = f"Super resolution {done}/{total}"

        if cancelled():
            raise InterruptedError("Super resolution cancelled")
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from ksr_pipeline import run
        result = run(img, int(scale), creativity, transformer, vae, progress, cancelled)
        if cancelled():
            raise InterruptedError("Super resolution cancelled")
        return result


def register_upscaler():
    shared.sd_upscalers[:] = [item for item in shared.sd_upscalers if item.name != NAME]
    shared.sd_upscalers.extend(UpscalerKandinskySR().scalers)


_patches = []


class _ExtrasCancelled(Exception):
    """Internal escape from native upscale/blend; never escapes process()."""


def install():
    if not _patches:
        original = modelloader.load_upscalers
        token = {"active": True}
        def wrapped():
            result = original()
            if token["active"]:
                register_upscaler()
            return result
        modelloader.load_upscalers = wrapped
        _patches.append((modelloader, "load_upscalers", original, wrapped, token))
    original, wrapped = _patches[0][2:4]
    for module in native_modules():
        if module.load_upscalers is original:
            module.load_upscalers = wrapped
            _patches.append((module, "load_upscalers", original, wrapped, _patches[0][4]))
        cls = getattr(module, "ScriptPostprocessingUpscale", None)
        if cls is not None and not any(p[0] is cls for p in _patches):
            _install_cache_guard(cls)
    register_upscaler()


def _install_cache_guard(cls):
    original = cls._upscale
    original_process = cls.process
    token = {"active": True, "signature": None}
    def guarded(self, image, info, upscaler, *args, **kwargs):
        state = shared.state
        cancelled = bool(state.skipped or state.interrupted or getattr(state, "stopping_generation", False))
        if token["active"] and cancelled and upscaler.name == NAME:
            raise _ExtrasCancelled()
        if token["active"] and upscaler.name == NAME:
            image_info = getattr(image, "info", {})
            signature = (asset_signature(), getattr(image, "size", None), getattr(image, "mode", None),
                         repr(image_info.get("exif")), repr(image_info.get("icc_profile")))
            if signature != token["signature"]:
                clear_cache()
                token["signature"] = signature
        owns_progress = token["active"] and upscaler.name == NAME
        saved = {key: getattr(state, key) for key in ("job_no", "sampling_step", "sampling_steps")
                 if owns_progress and hasattr(state, key)}
        try:
            if owns_progress:
                job_no, job_count = getattr(state, "job_no", 0), getattr(state, "job_count", 0)
                if 0 < job_no <= job_count:
                    state.job_no = job_no - 1
                state.sampling_step, state.sampling_steps = 0, 1
            return original(self, image, info, upscaler, *args, **kwargs)
        except InterruptedError:
            if not token["active"] or upscaler.name != NAME:
                raise
            # Escape before native blending, without writing a partial cache result.
            raise _ExtrasCancelled() from None
        finally:
            for key, value in saved.items():
                setattr(state, key, value)
    def process(self, pp, *args, **kwargs):
        try:
            return original_process(self, pp, *args, **kwargs)
        except _ExtrasCancelled:
            if not token["active"]:
                raise
            # The outer native runner drops this image and continues the batch.
            shared.state.skipped = True
    cls._upscale = guarded
    _patches.append((cls, "_upscale", original, guarded, token))
    cls.process = process
    _patches.append((cls, "process", original_process, process, token))


def unload():
    for owner, name, original, wrapped, token in reversed(_patches):
        token["active"] = False
        if getattr(owner, name) is wrapped:
            setattr(owner, name, original)
    _patches.clear()
    shared.sd_upscalers[:] = [item for item in shared.sd_upscalers if item.name != NAME]
    clear_cache()


def settings():
    import gradio as gr
    from modules.options import OptionInfo
    section = ("ksr", "Super resolution")
    for key, folder, label in ((KEYS[0], "KandinskySR", "Transformer"), (KEYS[1], "VAE", "FLUX.1 VAE")):
        shared.opts.add_option(key, OptionInfo(default_model(folder), label, gr.Dropdown,
            lambda folder=folder: {"choices": ["", *model_files(folder)]}, section=section,
            refresh=lambda: None))
    shared.opts.add_option(KEYS[2], OptionInfo(4, "Creativity", gr.Slider,
        {"minimum": 0, "maximum": 8, "step": 1}, section=section))
    for key in KEYS:
        shared.opts.onchange(key, clear_cache, call=False)


class ScriptPostprocessingSRMetadata(scripts_postprocessing.ScriptPostprocessing):
    name = "Super resolution metadata"
    order = 1001

    def ui(self):
        return {}

    def process(self, pp, **kwargs):
        if NAME not in (pp.info.get("Postprocess upscaler"), pp.info.get("Postprocess upscaler 2")):
            return
        pp.info["SR transformer"] = getattr(shared.opts, KEYS[0], "")
        pp.info["SR VAE"] = getattr(shared.opts, KEYS[1], "")
        pp.info["SR creativity"] = getattr(shared.opts, KEYS[2], 4)


# API-only imports its OptionsModel before before_ui/UI settings callbacks.
# Register now as well so these fields appear in the native options schema.
settings()
script_callbacks.on_ui_settings(settings)
script_callbacks.on_before_ui(install)
script_callbacks.on_script_unloaded(unload)
