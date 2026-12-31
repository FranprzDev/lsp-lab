#!/usr/bin/env python3
"""Lightweight video LSP prototype for an 8 GB GPU.

Defaults to Wan 2.1 T2V 1.3B (Diffusers) with bf16/fp16 + model CPU offload,
a real `callback_on_step_end` latent hook, temporal masked re-noising and
per-step latent stats.  Passing --image switches to Wan 2.1 VACE 1.3B for
first-frame-conditioned video (also 1.3B; the 14B Wan I2V is not used).

Examples (Windows PowerShell):
  python lsp_video.py --prompt "a puppy runs in a sunny garden" `
    --num-frames 33 --steps 15 --height 320 --width 480 `
    --frame-mask 0,16 --renoise-step 7 --renoise-strength 0.30 `
    --steer-scale 1.5 --seed 42 --out-dir outputs/video
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

import lsp_ops as ops


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LSP video prototype: Wan 1.3B latent hooks, temporal re-noising and stats (8 GB friendly)."
    )
    parser.add_argument("--prompt", default="A golden retriever puppy runs through a sunny garden, cinematic")
    parser.add_argument(
        "--negative-prompt",
        default="static, blurry, low quality, distorted, watermark, text, deformed",
    )
    parser.add_argument("--image", default=None, help="Optional first-frame image (uses Wan VACE 1.3B)")
    parser.add_argument("--model", default=None, help="Optional Diffusers model id override")
    parser.add_argument("--pipeline", choices=["auto", "wan", "vace"], default="auto")
    parser.add_argument("--num-frames", type=int, default=33, help="Adjusted to 4k+1 (Wan temporal VAE)")
    parser.add_argument("--steps", type=int, default=15, help="num_inference_steps")
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--frame-mask", default=None, help="Output frame range start,end (0-indexed)")
    parser.add_argument("--mask-box", default=None, help="Optional normalized spatial x0,y0,x1,y1")
    parser.add_argument("--feather", type=float, default=0.0)
    parser.add_argument("--renoise-step", type=int, default=-1, help="-1 = steps // 2")
    parser.add_argument("--renoise-strength", type=float, default=0.35)
    parser.add_argument("--steer-scale", type=float, default=1.0, help="Text cross-attention logit multiplier")
    parser.add_argument("--steer-tokens", default=None, help="Text token indices; default all text keys")
    parser.add_argument("--steer-start-step", type=int, default=0)
    parser.add_argument("--steer-end-step", type=int, default=None)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--out-dir", default="outputs/video")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--no-cpu-offload", action="store_true", help="Keep the whole pipeline on the GPU")
    parser.add_argument("--no-vae-tiling", action="store_true")
    parser.add_argument("--no-attention-slicing", action="store_true")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps debe ser >= 1")
    if args.height % 16 or args.width % 16:
        parser.error("--height y --width deben ser múltiplos de 16 para Wan")
    if args.num_frames < 5:
        parser.error("--num-frames debe ser >= 5")
    if not (0.0 <= args.renoise_strength <= 1.0):
        parser.error("--renoise-strength debe estar en [0, 1]")
    if args.pipeline == "wan" and args.image:
        parser.error("Wan T2V no acepta --image; usá --pipeline vace (o auto)")
    return args


def normalize_num_frames(num_frames: int, temporal_scale: int = 4) -> int:
    """Wan expects num_frames = temporal_scale * k + 1."""
    adjusted = ((num_frames - 1) // temporal_scale) * temporal_scale + 1
    if adjusted < 5:
        adjusted = 5
    return adjusted


def prepare_first_frame(path: Path, width: int, height: int) -> Image.Image:
    image = Image.open(path).convert("RGB")
    scale = max(width / float(image.width), height / float(image.height))
    new_w = max(width, int(round(image.width * scale)))
    new_h = max(height, int(round(image.height * scale)))
    image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - width) // 2
    top = (new_h - height) // 2
    return image.crop((left, top, left + width, top + height))


def resolve_runtime(torch, args: argparse.Namespace):
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Pediste --device cuda pero torch.cuda.is_available() es False.")
    if args.dtype == "auto":
        if device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
    else:
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    return device, dtype


def load_video_pipeline(args: argparse.Namespace, device, dtype):
    try:
        import torch  # noqa: F401
        from diffusers import AutoencoderKLWan, WanPipeline, WanVACEPipeline
        from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
    except Exception as exc:  # pragma: no cover
        raise SystemExit(
            "Faltan dependencias (torch/diffusers). Instalá con README/requirements.txt: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    use_vace = args.pipeline == "vace" or (args.pipeline == "auto" and args.image is not None)
    if args.pipeline == "auto" and args.model and "vace" in args.model.lower():
        use_vace = True
    if args.model:
        model_id = args.model
    else:
        model_id = (
            "Wan-AI/Wan2.1-VACE-1.3B-diffusers"
            if use_vace
            else "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
        )
    if use_vace and not args.image:
        raise SystemExit("El pipeline VACE requiere --image (primer frame).")
    cls = WanVACEPipeline if use_vace else WanPipeline
    print(f"[lsp_video] cargando {cls.__name__} desde {model_id} ({device}, {dtype})...", flush=True)
    try:
        vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
        pipe = cls.from_pretrained(model_id, vae=vae, torch_dtype=dtype)
    except Exception as exc:
        raise SystemExit(
            f"No se pudo cargar {model_id}: {type(exc).__name__}: {exc}\n"
            "Verificá el id del modelo, tu conexión y VRAM/RAM libre."
        ) from exc

    try:
        flow_shift = 3.0 if use_vace else 5.0
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=flow_shift)
    except Exception as exc:
        print(f"[lsp_video] aviso: no se pudo configurar UniPC flow_shift: {exc}", flush=True)

    pipe.set_progress_bar_config(disable=False)
    if device.type == "cuda" and not args.no_cpu_offload:
        try:
            pipe.enable_model_cpu_offload()
            print("[lsp_video] enable_model_cpu_offload activo (recomendado para 8 GB)", flush=True)
        except Exception as exc:
            print(f"[lsp_video] no se pudo activar cpu offload: {exc}", flush=True)
            pipe.to(device)
    else:
        pipe.to(device)

    if not args.no_vae_tiling:
        try:
            pipe.vae.enable_tiling()
            print("[lsp_video] VAE tiling activo", flush=True)
        except Exception as exc:
            print(f"[lsp_video] VAE tiling no disponible: {exc}", flush=True)
    if not args.no_attention_slicing:
        try:
            pipe.enable_attention_slicing()
        except Exception as exc:
            print(f"[lsp_video] attention slicing no disponible: {exc}", flush=True)
    return pipe, use_vace, model_id


def _frames_to_numpy(frames: list[Any]) -> list[np.ndarray]:
    result = []
    for frame in frames:
        if isinstance(frame, Image.Image):
            arr = np.asarray(frame.convert("RGB"))
        elif isinstance(frame, np.ndarray):
            arr = frame
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 1) * 255.0 if arr.max() <= 1.0 else np.clip(arr, 0, 255)
                arr = arr.astype(np.uint8)
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
        else:
            arr = np.asarray(frame)
        result.append(np.ascontiguousarray(arr))
    return result


def save_video(frames: list[Any], path: Path, fps: int) -> str:
    """Export MP4 with diffusers' exporter, imageio-ffmpeg, or OpenCV fallback."""
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    try:
        from diffusers.utils import export_to_video

        export_to_video(frames, str(path), fps=fps)
        if path.exists() and path.stat().st_size > 0:
            return "diffusers.export_to_video"
    except Exception as exc:
        errors.append(f"diffusers: {type(exc).__name__}: {exc}")
    try:
        import imageio.v2 as imageio

        np_frames = _frames_to_numpy(frames)
        imageio.mimsave(str(path), np_frames, fps=fps, codec="libx264", macro_block_size=1, quality=8)
        if path.exists() and path.stat().st_size > 0:
            return "imageio-ffmpeg"
    except Exception as exc:
        errors.append(f"imageio: {type(exc).__name__}: {exc}")
    try:
        import cv2

        np_frames = _frames_to_numpy(frames)
        height, width = np_frames[0].shape[:2]
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
        if not writer.isOpened():
            raise RuntimeError("cv2.VideoWriter no pudo abrir el archivo")
        for frame in np_frames:
            writer.write(frame[:, :, ::-1])
        writer.release()
        if path.exists() and path.stat().st_size > 0:
            return "opencv-mp4v"
    except Exception as exc:
        errors.append(f"opencv: {type(exc).__name__}: {exc}")
    raise RuntimeError("No se pudo exportar MP4. Detalles: " + " | ".join(errors))


def main() -> int:
    args = parse_args()
    try:
        import torch
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f"Falta torch: {type(exc).__name__}: {exc}") from exc

    device, dtype = resolve_runtime(torch, args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    requested_frames = args.num_frames
    args.num_frames = normalize_num_frames(args.num_frames, 4)
    if args.num_frames != requested_frames:
        print(
            f"[lsp_video] --num-frames {requested_frames} ajustado a {args.num_frames} (4k+1)",
            flush=True,
        )
    if args.frame_mask:
        parts = [p.strip() for p in args.frame_mask.split(",")]
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            raise SystemExit("--frame-mask debe ser start,end (enteros >=0)")
        frame_range: tuple[int, int] | None = (int(parts[0]), int(parts[1]))
        if frame_range[1] < frame_range[0] or frame_range[1] >= args.num_frames:
            raise SystemExit("--frame-mask fuera de rango para --num-frames")
    else:
        frame_range = None
    mask_box = ops.parse_mask_box(args.mask_box) if args.mask_box else None
    steer_tokens = ops.parse_steer_tokens(args.steer_tokens)

    pipe, use_vace, model_id = load_video_pipeline(args, device, dtype)
    temporal_scale = int(getattr(pipe, "vae_scale_factor_temporal", 4) or 4)
    spatial_scale = int(getattr(pipe, "vae_scale_factor_spatial", 8) or 8)

    state = ops.AttentionSteeringState(
        tokens=steer_tokens,
        scale=args.steer_scale,
        start_step=args.steer_start_step,
        end_step=args.steer_end_step,
    )
    steered_layers = 0
    if state.enabled:
        steered_layers = ops.install_steering_processors(
            pipe.transformer, state, ops.WanSteeringAttnProcessor
        )
        print(f"[lsp_video] atención steerada en {steered_layers} capas cross-attn", flush=True)
        if steered_layers == 0:
            print("[lsp_video] aviso: no se encontraron procesadores attn2 para steerar", flush=True)
    state.set_step(0)

    renoise_step = args.renoise_step if args.renoise_step >= 0 else args.steps // 2
    renoise_step = max(0, min(args.steps - 1, int(renoise_step)))
    alpha = float(args.renoise_strength)

    cache: dict[str, Any] = {
        "mask": None,
        "mask_shape": None,
        "noise": None,
        "noise_shape": None,
        "final_stats": None,
        "latent_frame_range": None,
    }
    step_records: list[dict[str, Any]] = []
    flags = {"renoise_applied": False}

    def get_mask(latents):
        shape = tuple(int(s) for s in latents.shape)
        if cache["mask_shape"] != shape:
            if frame_range is None and mask_box is None:
                mask = torch.ones(shape, dtype=torch.float32, device=latents.device)
            else:
                mask = ops.video_frame_mask(
                    shape,
                    frame_range,
                    total_frames=args.num_frames,
                    temporal_scale=temporal_scale,
                    spatial_box=mask_box,
                    feather=args.feather,
                    device=latents.device,
                    dtype=torch.float32,
                )
                mask = mask.to(device=latents.device, dtype=latents.dtype)
            cache["mask"] = mask
            cache["mask_shape"] = shape
            t_lat = int(shape[2]) if len(shape) == 5 else None
            if frame_range is None:
                cache["latent_frame_range"] = [0, (t_lat - 1) if t_lat else None]
            else:
                cache["latent_frame_range"] = [
                    min((t_lat - 1) if t_lat else 0, frame_range[0] // temporal_scale),
                    min((t_lat - 1) if t_lat else 0, frame_range[1] // temporal_scale),
                ]
        return cache["mask"]

    def get_noise(latents):
        shape = tuple(int(s) for s in latents.shape)
        if cache["noise_shape"] != shape:
            gen = torch.Generator(device="cpu").manual_seed(int(args.seed) + 7007)
            cache["noise"] = torch.randn(shape, generator=gen, dtype=torch.float32).to(
                device=latents.device, dtype=latents.dtype
            )
            cache["noise_shape"] = shape
        return cache["noise"]

    def callback(_pipe, step, timestep, callback_kwargs):
        latents = callback_kwargs["latents"]
        mask = get_mask(latents)
        step_i = int(step)
        applied_here = False
        if step_i == renoise_step and alpha > 0.0:
            latents = ops.selective_renoise(latents, get_noise(latents), mask, alpha=alpha)
            flags["renoise_applied"] = True
            applied_here = True
        step_records.append(
            {
                "step": step_i,
                "timestep": float(timestep.item()) if hasattr(timestep, "item") else float(timestep),
                "renoise_applied": applied_here,
                "stats": ops.latent_stats(latents, include_histogram=False, include_per_frame=False),
            }
        )
        if step_i >= args.steps - 1:
            cache["final_stats"] = ops.latent_stats(latents, include_histogram=True, include_per_frame=True)
        state.set_step(step_i + 1)
        return {"latents": latents}

    generator = torch.Generator(device="cpu").manual_seed(int(args.seed))
    call_kwargs: dict[str, Any] = {
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "height": args.height,
        "width": args.width,
        "num_frames": args.num_frames,
        "num_inference_steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "generator": generator,
        "callback_on_step_end": callback,
        "callback_on_step_end_tensor_inputs": ["latents"],
    }
    if use_vace:
        image_path = Path(args.image).expanduser()
        if not image_path.exists():
            raise SystemExit(f"No existe la imagen: {image_path}")
        first = prepare_first_frame(image_path, args.width, args.height)
        gray = Image.new("RGB", (args.width, args.height), (128, 128, 128))
        black = Image.new("L", (args.width, args.height), 0)
        white = Image.new("L", (args.width, args.height), 255)
        call_kwargs["video"] = [first] + [gray] * (args.num_frames - 1)
        call_kwargs["mask"] = [black] + [white] * (args.num_frames - 1)
        mode_text = "VACE first-frame"
    else:
        mode_text = "Wan T2V"

    print(
        f"[lsp_video] {mode_text}: {args.width}x{args.height}, {args.num_frames} frames, {args.steps} steps; "
        f"frame_mask={frame_range}, renoise_step={renoise_step}, alpha={alpha:.3f}, steer={state.scale:.3f}",
        flush=True,
    )
    started = time.time()
    with torch.inference_mode():
        result = pipe(**call_kwargs)
    elapsed = time.time() - started
    frames = result.frames[0]
    if isinstance(frames, np.ndarray) and frames.ndim == 4:
        frames_list = [frames[i] for i in range(frames.shape[0])]
    else:
        frames_list = list(frames)

    mp4_path = out_dir / "lsp_video.mp4"
    exporter = save_video(frames_list, mp4_path, args.fps)
    # Also save a quick look at the last frame.
    last_np = _frames_to_numpy([frames_list[-1]])[0]
    Image.fromarray(last_np).save(out_dir / "last_frame.png")

    report = {
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "model": model_id,
        "pipeline": type(pipe).__name__,
        "mode": "vace_image_to_video" if use_vace else "wan_text_to_video",
        "image": str(Path(args.image).expanduser()) if args.image else None,
        "device": str(device),
        "dtype": str(dtype),
        "seed": args.seed,
        "height": args.height,
        "width": args.width,
        "num_frames": args.num_frames,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "fps": args.fps,
        "vae_temporal_scale": temporal_scale,
        "vae_spatial_scale": spatial_scale,
        "frame_mask_output_frames": list(frame_range) if frame_range is not None else None,
        "latent_frame_range": cache["latent_frame_range"],
        "spatial_mask_box": list(mask_box) if mask_box is not None else None,
        "renoise_step": renoise_step,
        "renoise_strength": alpha,
        "renoise_applied": flags["renoise_applied"],
        "attention_steering": {**state.summary(), "steered_layers": steered_layers},
        "output_mp4": str(mp4_path),
        "video_exporter": exporter,
        "last_frame": str(out_dir / "last_frame.png"),
        "final_latent_stats": cache["final_stats"],
        "step_stats": step_records,
        "elapsed_seconds": round(elapsed, 3),
    }
    report_path = out_dir / "latent_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[lsp_video] listo: {mp4_path} ({elapsed:.1f}s) | reporte: {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
