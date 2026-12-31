#!/usr/bin/env python3
"""Image LSP prototype: frozen Stable Diffusion + white-box latent edits.

Examples (Windows PowerShell):
  python lsp_image.py --prompt "a puppy in a garden" --image puppy.jpg `
    --mask-box 0.25,0.2,0.75,0.8 --steer-words "puppy,garden" --steer-scale 2.0 `
    --renoise-step 2 --renoise-strength 0.35 --iterations 3 --diff-heatmap `
    --out-dir outputs/image
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

import lsp_ops as ops

DEFAULT_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LSP image prototype: selective latent re-noising + attention steering with frozen weights."
    )
    parser.add_argument("--prompt", default="a golden retriever puppy sitting in a sunny garden, photorealistic")
    parser.add_argument("--negative-prompt", default="blurry, low quality, deformed")
    parser.add_argument("--image", default=None, help="Optional init image (e.g. a puppy photo) for img2img")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Diffusers model id or local folder")
    parser.add_argument("--mask-box", default=None, help="Normalized x0,y0,x1,y1 for local latent edits")
    parser.add_argument("--feather", type=float, default=0.08, help="Soft mask edge width (normalized)")
    parser.add_argument("--steer-tokens", default=None, help="CLIP token indices, e.g. '2,3' or '2-5'")
    parser.add_argument("--steer-words", default=None, help="Comma-separated prompt words mapped to token positions")
    parser.add_argument("--steer-scale", type=float, default=1.0, help="Attention logit multiplier (1.0 = off)")
    parser.add_argument("--steer-start-step", type=int, default=0)
    parser.add_argument("--steer-end-step", type=int, default=None)
    parser.add_argument("--renoise-step", type=int, default=2, help="Denoising step index for local re-noising")
    parser.add_argument("--renoise-strength", type=float, default=0.35, help="Alpha in [0,1] for local re-noising")
    parser.add_argument("--iterations", type=int, default=2, help="Refinement iterations; each saves PNG/JSON/.npy")
    parser.add_argument("--num-inference-steps", type=int, default=25)
    parser.add_argument("--strength", type=float, default=0.65, help="Initial img2img strength when --image is used")
    parser.add_argument("--refine-strength", type=float, default=0.35, help="img2img strength for iterations > 0")
    parser.add_argument("--guidance-scale", type=float, default=7.5, help="Use 0.0 for SDXL-Turbo")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="outputs/image")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    parser.add_argument("--cpu-offload", action="store_true", help="Enable model CPU offload on CUDA")
    parser.add_argument("--attention-slicing", action="store_true")
    parser.add_argument("--vae-tiling", action="store_true")
    parser.add_argument("--diff-heatmap", action="store_true", help="Save latent diff heatmap vs iteration 0")
    parser.add_argument("--llm-endpoint", default=None, help="OpenAI-compatible chat completions endpoint")
    parser.add_argument("--llm-model", default=None, help="Model name for the optional LLM op proposer")
    parser.add_argument("--llm-api-key-env", default="OPENAI_API_KEY", help="Env var holding the API key")
    parser.add_argument("--llm-timeout", type=float, default=45.0)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations debe ser >= 1")
    if args.num_inference_steps < 1:
        parser.error("--num-inference-steps debe ser >= 1")
    if args.height % 8 or args.width % 8:
        parser.error("--height y --width deben ser múltiplos de 8")
    if not (0.0 < args.strength <= 1.0) or not (0.0 < args.refine_strength <= 1.0):
        parser.error("--strength y --refine-strength deben estar en (0, 1]")
    return args


def resolve_runtime(torch, args: argparse.Namespace):
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Pediste --device cuda pero torch.cuda.is_available() es False.")
    if args.dtype == "auto":
        dtype = torch.float16 if device.type == "cuda" else torch.float32
    else:
        dtype = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }[args.dtype]
    return device, dtype


def is_xl_model(model: str) -> bool:
    lower = model.lower()
    return any(tag in lower for tag in ("xl", "sdxl", "turbo"))


def load_pipeline(args: argparse.Namespace, *, img2img: bool, device, dtype):
    try:
        import torch
        from diffusers import (
            StableDiffusionImg2ImgPipeline,
            StableDiffusionPipeline,
            StableDiffusionXLImg2ImgPipeline,
            StableDiffusionXLPipeline,
        )
    except Exception as exc:  # pragma: no cover - depends on user env
        raise SystemExit(
            "Faltan dependencias (torch/diffusers). Instalá con README/requirements.txt: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    xl = is_xl_model(args.model)
    if xl:
        cls = StableDiffusionXLImg2ImgPipeline if img2img else StableDiffusionXLPipeline
    else:
        cls = StableDiffusionImg2ImgPipeline if img2img else StableDiffusionPipeline
    print(f"[lsp_image] cargando {cls.__name__} desde {args.model} ({device}, {dtype})...", flush=True)
    try:
        pipe = cls.from_pretrained(args.model, torch_dtype=dtype)
    except Exception as exc:  # helpful fallback for the removed runwayml id
        if "runwayml/stable-diffusion-v1-5" in args.model:
            fallback = DEFAULT_MODEL
            print(f"[lsp_image] falló {args.model}; probando mirror {fallback}...", flush=True)
            pipe = cls.from_pretrained(fallback, torch_dtype=dtype)
        else:
            raise SystemExit(f"No se pudo cargar el modelo {args.model}: {type(exc).__name__}: {exc}") from exc

    pipe.set_progress_bar_config(disable=False)
    configure_memory(pipe, args, device)
    return pipe


def configure_memory(pipe, args: argparse.Namespace, device) -> None:
    if args.cpu_offload and device.type == "cuda":
        try:
            pipe.enable_model_cpu_offload()
            print("[lsp_image] enable_model_cpu_offload activo", flush=True)
        except Exception as exc:
            print(f"[lsp_image] no se pudo activar cpu offload: {exc}", flush=True)
    else:
        pipe.to(device)
    if args.attention_slicing:
        try:
            pipe.enable_attention_slicing()
        except Exception as exc:
            print(f"[lsp_image] attention slicing no disponible: {exc}", flush=True)
    if args.vae_tiling:
        try:
            pipe.enable_vae_tiling()
        except Exception:
            try:
                pipe.vae.enable_tiling()
            except Exception as exc:
                print(f"[lsp_image] vae tiling no disponible: {exc}", flush=True)


def convert_to_img2img(pipe, args: argparse.Namespace, device):
    from diffusers import StableDiffusionImg2ImgPipeline, StableDiffusionXLImg2ImgPipeline

    cls = StableDiffusionXLImg2ImgPipeline if is_xl_model(args.model) else StableDiffusionImg2ImgPipeline
    print(f"[lsp_image] convirtiendo pipeline a {cls.__name__} con from_pipe()...", flush=True)
    new_pipe = cls.from_pipe(pipe)
    new_pipe.scheduler = pipe.scheduler
    try:
        configure_memory(new_pipe, args, device)
    except Exception as exc:
        print(f"[lsp_image] aviso configurando memoria tras from_pipe: {exc}", flush=True)
    return new_pipe


def resolve_steer_tokens(pipe, prompt: str, args: argparse.Namespace) -> tuple[list[int] | None, list[str]]:
    warnings: list[str] = []
    token_ids = ops.parse_steer_tokens(args.steer_tokens)
    collected: set[int] = set(token_ids or [])
    if args.steer_words:
        tokenizer = pipe.tokenizer
        max_len = int(getattr(tokenizer, "model_max_length", 77))
        encoded = tokenizer(
            prompt,
            padding="max_length",
            max_length=max_len,
            truncation=True,
            add_special_tokens=True,
            return_tensors=None,
        )
        full_ids = list(encoded["input_ids"])
        found_any = False
        for raw_word in args.steer_words.split(","):
            word = raw_word.strip()
            if not word:
                continue
            word_ids = tokenizer.encode(word, add_special_tokens=False)
            if not word_ids:
                warnings.append(f"La palabra {word!r} no produjo tokens")
                continue
            matches = 0
            span = len(word_ids)
            for pos in range(0, len(full_ids) - span + 1):
                if full_ids[pos : pos + span] == word_ids:
                    collected.update(range(pos, pos + span))
                    matches += 1
            if matches:
                found_any = True
            else:
                warnings.append(f"La palabra {word!r} no apareció como token contiguo en el prompt")
        if not found_any and token_ids is None:
            warnings.append("No se resolvió ningún token de --steer-words; la atención queda sin boost efectivo.")
            return [99999], warnings
    if token_ids is None and not args.steer_words:
        # scale != 1 without explicit tokens steers all text keys.
        return None, warnings
    return (sorted(collected) if collected else [99999]), warnings


def chat_completions_url(endpoint: str) -> str:
    endpoint = endpoint.strip().rstrip("/")
    if endpoint.endswith("/chat/completions"):
        return endpoint
    if endpoint.endswith("/v1"):
        return endpoint + "/chat/completions"
    return endpoint + "/chat/completions"


def summarize_stats(stats: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "shape",
        "mean",
        "std",
        "min",
        "max",
        "l2_norm",
        "rms",
        "per_channel_norms",
        "finite_fraction",
    )
    return {k: stats.get(k) for k in keys if k in stats}


def propose_llm_config(
    args: argparse.Namespace,
    iteration: int,
    base_cfg: dict[str, Any],
    prev_stats: dict[str, Any] | None,
) -> tuple[dict[str, Any], str | None]:
    """Ask an OpenAI-compatible endpoint for a strictly validated next op config.

    Returns (config, error).  On any failure the deterministic preset is used so
    a flaky endpoint never breaks a local generation run.
    """
    endpoint = args.llm_endpoint
    model = args.llm_model or os.environ.get("OPENAI_MODEL")
    if not endpoint and model:
        endpoint = OPENAI_CHAT_URL
    if not endpoint:
        return ops.preset_op_config(iteration, base_cfg), "llm-endpoint vacío; se usa preset"
    if not model:
        return ops.preset_op_config(iteration, base_cfg), "falta --llm-model (o OPENAI_MODEL); se usa preset"
    api_key = os.environ.get(args.llm_api_key_env, "")
    if not api_key:
        return (
            ops.preset_op_config(iteration, base_cfg),
            f"falta {args.llm_api_key_env} en el entorno; se usa preset",
        )

    system = (
        "You are proposing ONE small latent-space edit for an image diffusion refinement step. "
        "Answer with a single JSON object only, no markdown. Allowed keys: "
        "op (one of selective_renoise, blend, transport, drift_damp, noop), "
        "mask_box ([x0,y0,x1,y1] normalized 0..1), alpha (0..1), renoise_step (int >=0), "
        "steer_scale (0.05..20), steer_start_step (int >=0), steer_end_step (int or null), "
        "drift_damping (0..1), transport_strength (0..1), blend_weight (0..1), note (<=600 chars). "
        "Unknown keys are forbidden. Prefer modest values that preserve the subject outside mask_box."
    )
    payload = {
        "iteration": iteration,
        "current_config": base_cfg,
        "previous_latent_stats": summarize_stats(prev_stats) if prev_stats else None,
        "goal": "propose the next latent op config to refine the masked region without wrecking the rest",
    }
    body = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    }
    request = urllib.request.Request(
        chat_completions_url(endpoint),
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=args.llm_timeout) as response:
            response_data = json.loads(response.read().decode("utf-8"))
        content = response_data["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
        proposal = ops.load_op_config_from_text(content)
        merged = dict(base_cfg)
        merged.update(proposal)
        validated = ops.validate_latent_op_config(merged, require_op=True)
        return validated, None
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, json.JSONDecodeError) as exc:
        return ops.preset_op_config(iteration, base_cfg), f"falló el LLM ({type(exc).__name__}: {exc}); se usa preset"


def colorize_heatmap(grid: np.ndarray) -> np.ndarray:
    """Map a [0,1] float array to an RGB uint8 heatmap (no OpenCV needed)."""
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [0, 0, 4],
            [60, 15, 110],
            [180, 45, 80],
            [245, 140, 20],
            [250, 250, 205],
        ],
        dtype=np.float32,
    )
    out = np.zeros(grid.shape + (3,), dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(grid, stops, colors[:, c])
    return np.clip(out, 0, 255).astype(np.uint8)


def save_diff_heatmap(current: np.ndarray, baseline: np.ndarray, path: Path, size: tuple[int, int]) -> None:
    cur = np.asarray(current, dtype=np.float32)
    base = np.asarray(baseline, dtype=np.float32)
    if cur.shape != base.shape:
        return
    diff = np.abs(cur - base)
    while diff.ndim > 2:
        diff = diff.mean(axis=0)
    lo, hi = float(diff.min()), float(diff.max())
    grid = (diff - lo) / (hi - lo + 1e-8)
    grid_img = Image.fromarray((grid * 255).astype(np.uint8), mode="L").resize(size, Image.Resampling.BILINEAR)
    rgb = colorize_heatmap(np.asarray(grid_img, dtype=np.float32) / 255.0)
    Image.fromarray(rgb, mode="RGB").save(path)


def tensor_to_numpy(x) -> np.ndarray:
    return x.detach().to(device="cpu", dtype=ops.torch.float32).numpy()


def prepare_init_image(path: Path, width: int, height: int) -> Image.Image:
    """Resize-cover and center-crop an input photo to the requested pixel size."""
    image = Image.open(path).convert("RGB")
    scale = max(width / float(image.width), height / float(image.height))
    new_w = max(width, int(round(image.width * scale)))
    new_h = max(height, int(round(image.height * scale)))
    image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - width) // 2
    top = (new_h - height) // 2
    return image.crop((left, top, left + width, top + height))


def main() -> int:
    args = parse_args()
    try:
        import torch
        from PIL import Image as PILImage  # noqa: F401
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "Faltan dependencias (torch/diffusers/Pillow). Instalá con README/requirements.txt: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    device, dtype = resolve_runtime(torch, args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mask_box = ops.parse_mask_box(args.mask_box) if args.mask_box else None
    base_cfg: dict[str, Any] = {
        "op": "selective_renoise",
        "mask_box": list(mask_box) if mask_box is not None else None,
        "alpha": args.renoise_strength,
        "renoise_step": args.renoise_step,
        "steer_scale": args.steer_scale,
        "steer_start_step": args.steer_start_step,
        "steer_end_step": args.steer_end_step,
        "drift_damping": 0.0,
        "transport_strength": 1.0,
        "blend_weight": 1.0,
    }
    base_cfg = ops.validate_latent_op_config(base_cfg, require_op=True)

    source_image = None
    if args.image:
        image_path = Path(args.image).expanduser()
        if not image_path.exists():
            raise SystemExit(f"No existe la imagen: {image_path}")
        source_image = prepare_init_image(image_path, args.width, args.height)

    initial_img2img = bool(args.image)
    pipe = load_pipeline(args, img2img=initial_img2img, device=device, dtype=dtype)
    xl = is_xl_model(args.model)

    token_ids, steer_warnings = resolve_steer_tokens(pipe, args.prompt, args)
    for warning in steer_warnings:
        print(f"[lsp_image] aviso: {warning}", flush=True)
    state = ops.AttentionSteeringState(
        tokens=token_ids,
        scale=args.steer_scale,
        start_step=args.steer_start_step,
        end_step=args.steer_end_step,
    )
    need_processors = state.enabled or bool(args.llm_endpoint) or bool(args.llm_model)
    steered_layers = 0
    if need_processors:
        steered_layers = ops.install_steering_processors(pipe.unet, state, ops.SteeringAttnProcessor)
        print(f"[lsp_image] atención steerada en {steered_layers} capas cross-attn", flush=True)

    latent_h = args.height // int(getattr(pipe, "vae_scale_factor", 8))
    latent_w = args.width // int(getattr(pipe, "vae_scale_factor", 8))
    latent_channels = int(getattr(pipe.unet.config, "in_channels", 4))
    if latent_channels not in (4, 8, 16):
        latent_channels = 4
    anchor_steps: dict[int, Any] = {}
    baseline_latents: np.ndarray | None = None
    previous_image: Image.Image | None = None
    previous_stats: dict[str, Any] | None = None
    iteration_reports: list[dict[str, Any]] = []
    current_cfg = dict(base_cfg)
    pipe_is_img2img = initial_img2img

    for iteration in range(args.iterations):
        started = time.time()
        llm_error: str | None = None
        cfg_source = "cli"
        if iteration == 0:
            cfg_source = "cli"
        else:
            if args.llm_endpoint or args.llm_model:
                current_cfg, llm_error = propose_llm_config(args, iteration, current_cfg, previous_stats)
                cfg_source = "llm" if llm_error is None else "preset_fallback"
                if llm_error:
                    print(f"[lsp_image] LLM: {llm_error}", flush=True)
            else:
                current_cfg = ops.preset_op_config(iteration, base_cfg)
                cfg_source = "deterministic_preset"

        cfg = ops.validate_latent_op_config(current_cfg, require_op=True)
        state.update(
            scale=cfg.get("steer_scale", args.steer_scale),
            start_step=cfg.get("steer_start_step", args.steer_start_step),
            end_step=cfg.get("steer_end_step"),
        )
        state.set_step(0)

        use_img2img = pipe_is_img2img or (iteration > 0)
        if use_img2img and not pipe_is_img2img:
            pipe = convert_to_img2img(pipe, args, device)
            pipe_is_img2img = True

        if iteration == 0:
            init_image = source_image
            strength = args.strength if source_image is not None else 1.0
        else:
            init_image = previous_image if previous_image is not None else source_image
            strength = args.refine_strength

        if use_img2img:
            strength = max(float(strength), 1.0 / float(args.num_inference_steps) + 1e-4)
            strength = min(strength, 1.0)
            n_effective = max(1, int(args.num_inference_steps * strength))
        else:
            n_effective = args.num_inference_steps

        cfg_renoise_step = int(cfg.get("renoise_step", args.renoise_step))
        renoise_step_eff = min(cfg_renoise_step, max(0, n_effective - 1))
        alpha = float(cfg.get("alpha", args.renoise_strength))
        op = cfg.get("op", "selective_renoise")
        drift = float(cfg.get("drift_damping", 0.0))
        transport_strength = float(cfg.get("transport_strength", 1.0))
        blend_weight = float(cfg.get("blend_weight", 1.0))
        mask_box_cfg = cfg.get("mask_box", mask_box)

        cache: dict[str, Any] = {
            "mask": None,
            "mask_shape": None,
            "noise": None,
            "noise_shape": None,
            "last_latents": None,
        }
        flags = {"renoise_applied": False, "drift_applied": False, "transport_applied": False, "blend_applied": False}
        step_records: list[dict[str, Any]] = []

        def get_mask(latents):
            shape = (1, 1, int(latents.shape[-2]), int(latents.shape[-1]))
            if cache["mask_shape"] != shape:
                if mask_box_cfg is None:
                    mask = None
                else:
                    mask = ops.box_mask(
                        shape,
                        mask_box_cfg,
                        feather=args.feather,
                        device=latents.device,
                        dtype=torch.float32,
                    ).to(device=latents.device, dtype=latents.dtype)
                cache["mask"] = mask
                cache["mask_shape"] = shape
            return cache["mask"]

        def get_noise(latents):
            shape = tuple(int(s) for s in latents.shape)
            if cache["noise_shape"] != shape:
                gen = torch.Generator(device="cpu").manual_seed(int(args.seed) * 1009 + iteration * 101 + 7)
                cache["noise"] = torch.randn(shape, generator=gen, dtype=torch.float32).to(
                    device=latents.device, dtype=latents.dtype
                )
                cache["noise_shape"] = shape
            return cache["noise"]

        def callback(_pipe, step, timestep, callback_kwargs):
            latents = callback_kwargs["latents"]
            mask = get_mask(latents)

            anchor_cpu = anchor_steps.get(int(step)) if iteration > 0 else None
            if anchor_cpu is not None and op != "noop":
                anchor = anchor_cpu.to(device=latents.device, dtype=latents.dtype)
                if op == "drift_damp":
                    latents = ops.drift_damp(anchor, latents, mask, damping=drift)
                    flags["drift_applied"] = True
                elif op == "transport":
                    latents = ops.latent_transport(anchor, latents, mask, strength=transport_strength)
                    flags["transport_applied"] = True
                elif op == "blend":
                    latents = ops.blend_latents(anchor, latents, weight=blend_weight, mask=mask)
                    flags["blend_applied"] = True
                elif op == "selective_renoise" and drift > 0.0:
                    latents = ops.drift_damp(anchor, latents, mask, damping=drift)
                    flags["drift_applied"] = True

            if op == "selective_renoise" and alpha > 0.0 and int(step) == renoise_step_eff:
                latents = ops.selective_renoise(latents, get_noise(latents), mask, alpha=alpha)
                flags["renoise_applied"] = True

            if iteration == 0:
                anchor_steps[int(step)] = latents.detach().to(device="cpu", dtype=torch.float32).clone()

            cache["last_latents"] = latents.detach().to(device="cpu", dtype=torch.float32).clone()
            step_records.append(
                {
                    "step": int(step),
                    "timestep": float(timestep.item()) if hasattr(timestep, "item") else float(timestep),
                    "renoise_applied": bool(op == "selective_renoise" and alpha > 0.0 and int(step) == renoise_step_eff),
                    "stats": ops.latent_stats(
                        latents, include_histogram=False, include_per_frame=False
                    ),
                }
            )
            state.set_step(int(step) + 1)
            return {"latents": latents}

        generator = torch.Generator(device="cpu").manual_seed(int(args.seed) + iteration * 997)
        call_kwargs: dict[str, Any] = {
            "prompt": args.prompt,
            "negative_prompt": args.negative_prompt or None,
            "num_inference_steps": args.num_inference_steps,
            "guidance_scale": args.guidance_scale,
            "generator": generator,
            "callback_on_step_end": callback,
            "callback_on_step_end_tensor_inputs": ["latents"],
        }
        if use_img2img:
            call_kwargs["image"] = init_image if init_image is not None else previous_image
            call_kwargs["strength"] = strength
        else:
            call_kwargs["height"] = args.height
            call_kwargs["width"] = args.width
        print(
            f"[lsp_image] iteración {iteration + 1}/{args.iterations}: {cfg_source} op={op} "
            f"alpha={alpha:.3f} renoise_step={renoise_step_eff} steer_scale={state.scale:.3f}",
            flush=True,
        )
        with torch.inference_mode():
            result = pipe(**call_kwargs)
        image = result.images[0]
        image_path = out_dir / f"iter_{iteration:02d}.png"
        image.save(image_path)

        last_latents = cache["last_latents"]
        latents_np = tensor_to_numpy(last_latents) if last_latents is not None else None
        latent_stats_full = None
        if latents_np is not None:
            latent_path = out_dir / f"iter_{iteration:02d}_latents.npy"
            np.save(latent_path, latents_np.astype(np.float32, copy=False))
            latent_stats_full = ops.latent_stats(latents_np, include_histogram=True, include_per_frame=False)

        if iteration == 0 and latents_np is not None:
            baseline_latents = latents_np.copy()

        heatmap_path = None
        if args.diff_heatmap and iteration > 0 and latents_np is not None and baseline_latents is not None:
            heatmap_path = out_dir / f"iter_{iteration:02d}_diff_heatmap.png"
            save_diff_heatmap(latents_np, baseline_latents, heatmap_path, (args.width, args.height))

        elapsed = time.time() - started
        report = {
            "iteration": iteration,
            "source": cfg_source,
            "llm_error": llm_error,
            "config": cfg,
            "prompt": args.prompt,
            "negative_prompt": args.negative_prompt,
            "model": args.model,
            "pipeline": type(pipe).__name__,
            "device": str(device),
            "dtype": str(dtype),
            "seed": args.seed + iteration * 997,
            "height": args.height,
            "width": args.width,
            "guidance_scale": args.guidance_scale,
            "num_inference_steps": args.num_inference_steps,
            "effective_strength": strength if use_img2img else 1.0,
            "effective_denoising_steps": len(step_records),
            "renoise_step_requested": cfg_renoise_step,
            "renoise_step_effective": renoise_step_eff,
            "alpha": alpha,
            "renoise_applied": flags["renoise_applied"],
            "drift_applied": flags["drift_applied"],
            "transport_applied": flags["transport_applied"],
            "blend_applied": flags["blend_applied"],
            "mask_box": list(mask_box_cfg) if mask_box_cfg is not None else None,
            "feather": args.feather,
            "attention_steering": {
                **state.summary(),
                "steered_layers": steered_layers,
            },
            "output_image": str(image_path),
            "latent_snapshot": str(out_dir / f"iter_{iteration:02d}_latents.npy") if latents_np is not None else None,
            "diff_heatmap": str(heatmap_path) if heatmap_path else None,
            "final_latent_stats": latent_stats_full,
            "step_stats": step_records,
            "elapsed_seconds": round(elapsed, 3),
        }
        report_path = out_dir / f"iter_{iteration:02d}_report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        iteration_reports.append({"report": str(report_path), "image": str(image_path)})
        previous_image = image
        if latent_stats_full:
            previous_stats = latent_stats_full
        print(
            f"[lsp_image] listo {image_path} ({elapsed:.1f}s; "
            f"renoise={'sí' if flags['renoise_applied'] else 'no'})",
            flush=True,
        )

    run_report = {
        "prompt": args.prompt,
        "model": args.model,
        "image": str(Path(args.image).expanduser()) if args.image else None,
        "iterations": args.iterations,
        "mask_box": list(mask_box) if mask_box else None,
        "steer_tokens": token_ids,
        "steer_warnings": steer_warnings,
        "steered_layers": steered_layers,
        "outputs": iteration_reports,
    }
    (out_dir / "run_report.json").write_text(
        json.dumps(run_report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"[lsp_image] terminado. Reporte: {out_dir / 'run_report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
