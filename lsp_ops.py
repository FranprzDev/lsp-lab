"""Core white-box latent-space operators for the LSP lab prototype.

This module intentionally works with either NumPy arrays (CPU tests, no torch
required) or PyTorch tensors (Diffusers pipelines).  It is a small, inspectable
implementation of the *mechanics* behind Latent Space Programming demos:
inspect latents, build spatial/temporal masks, selectively re-noise, transport /
blend / damp drift, and reweight cross-attention logits during chosen denoising
steps.

It is not the official CMU LSP implementation (paper and code were not public
when this prototype was written).
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

try:  # torch is optional: the unit tests run on NumPy without it.
    import torch  # type: ignore

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - exercised in the no-torch sandbox
    torch = None  # type: ignore
    TORCH_AVAILABLE = False


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _is_torch(x: Any) -> bool:
    return bool(TORCH_AVAILABLE and isinstance(x, torch.Tensor))


def _to_numpy(x: Any) -> np.ndarray:
    if _is_torch(x):
        return x.detach().cpu().float().numpy()
    return np.asarray(x)


def _finite_float(x: Any, digits: int = 6) -> float | None:
    v = float(x)
    if not math.isfinite(v):
        return None
    return round(v, digits)


def _round_list(values: Iterable[Any], digits: int = 6) -> list[float | None]:
    return [_finite_float(v, digits) for v in values]


def _check_number(name: str, value: Any, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} debe ser numérico, recibido {type(value).__name__}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} debe ser finito")
    if lo is not None and value < lo:
        raise ValueError(f"{name} debe ser >= {lo} (recibido {value})")
    if hi is not None and value > hi:
        raise ValueError(f"{name} debe ser <= {hi} (recibido {value})")
    return value


def _check_int(name: str, value: Any, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} debe ser entero, recibido {type(value).__name__}")
    if lo is not None and value < lo:
        raise ValueError(f"{name} debe ser >= {lo} (recibido {value})")
    if hi is not None and value > hi:
        raise ValueError(f"{name} debe ser <= {hi} (recibido {value})")
    return int(value)


def _align(x: Any, like: Any) -> Any:
    """Move/cast a noise or mask operand to the backend/device/dtype of `like`."""
    if _is_torch(like):
        t = x if _is_torch(x) else torch.as_tensor(x)
        return t.to(device=like.device, dtype=like.dtype)
    return np.asarray(x, dtype=np.asarray(like).dtype)


def _broadcast_like(x: Any, like: Any) -> Any:
    x = _align(x, like)
    if _is_torch(like):
        return x.expand_as(like)
    return np.broadcast_to(x, like.shape)


def _zeros(shape: Sequence[int], like: Any) -> Any:
    if _is_torch(like):
        return torch.zeros(tuple(shape), dtype=like.dtype, device=like.device)
    return np.zeros(tuple(shape), dtype=np.asarray(like).dtype)


def _ones(shape: Sequence[int], like: Any) -> Any:
    if _is_torch(like):
        return torch.ones(tuple(shape), dtype=like.dtype, device=like.device)
    return np.ones(tuple(shape), dtype=np.asarray(like).dtype)


def _where(mask_bool: Any, a: Any, b: Any) -> Any:
    if _is_torch(a):
        return torch.where(mask_bool, a, b)
    return np.where(mask_bool, a, b)


def _positive(mask: Any) -> Any:
    if _is_torch(mask):
        return mask > 0
    return mask > 0


def _clamp(x: Any, lo: float, hi: float) -> Any:
    if _is_torch(x):
        return x.clamp(lo, hi)
    return np.clip(x, lo, hi)


def _dtype_for_numpy(dtype: Any) -> np.dtype:
    return np.dtype(np.float32 if dtype is None else dtype)


def _torch_dtype(dtype: Any):
    if isinstance(dtype, torch.dtype):
        return dtype
    return torch.from_numpy(np.empty(0, dtype=_dtype_for_numpy(dtype))).dtype


def _mask_backend(device: Any) -> bool:
    """True when mask builders should return torch tensors."""
    return bool(TORCH_AVAILABLE and device is not None)


def _finish_mask(mask_2d: np.ndarray, shape: Sequence[int], device: Any, dtype: Any) -> Any:
    shape = tuple(int(s) for s in shape)
    if mask_2d.ndim < len(shape):
        mask_2d = mask_2d.reshape((1,) * (len(shape) - mask_2d.ndim) + mask_2d.shape)
    if _mask_backend(device):
        t = torch.as_tensor(mask_2d, dtype=_torch_dtype(dtype), device=torch.device(device))
        return t.expand(shape).clone()
    arr = np.broadcast_to(mask_2d.astype(_dtype_for_numpy(dtype), copy=False), shape)
    return np.array(arr, copy=True)


# ---------------------------------------------------------------------------
# Latent inspection
# ---------------------------------------------------------------------------


def latent_stats(
    latents: Any,
    *,
    include_histogram: bool = True,
    include_per_frame: bool = True,
    histogram_bins: int = 32,
    digits: int = 6,
) -> dict[str, Any]:
    """Return JSON-serializable summary statistics for a latent tensor.

    Supports image latents shaped (B, C, H, W) and video latents shaped
    (B, C, T, H, W).  Per-channel norms use channel dim 1 when ndim >= 3;
    per-frame norms are produced for 5D video tensors (temporal dim 2).
    """
    arr = _to_numpy(latents)
    if arr.size == 0:
        raise ValueError("latents está vacío")
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"latents debe ser numérico, dtype={arr.dtype}")

    finite = np.isfinite(arr)
    finite_fraction = float(finite.mean())
    clean = np.where(finite, arr.astype(np.float64), 0.0)
    abs_clean = np.abs(clean)
    energy = clean * clean

    ndim = arr.ndim
    stats: dict[str, Any] = {
        "shape": [int(s) for s in arr.shape],
        "dtype": str(latents.dtype) if _is_torch(latents) else str(arr.dtype),
        "backend": "torch" if _is_torch(latents) else "numpy",
        "numel": int(arr.size),
        "finite_fraction": _finite_float(finite_fraction, 6),
        "mean": _finite_float(clean.mean(), digits),
        "std": _finite_float(clean.std(), digits),
        "min": _finite_float(clean.min(), digits),
        "max": _finite_float(clean.max(), digits),
        "abs_mean": _finite_float(abs_clean.mean(), digits),
        "abs_max": _finite_float(abs_clean.max(), digits),
        "rms": _finite_float(np.sqrt(np.mean(energy)), digits),
        "l2_norm": _finite_float(np.sqrt(np.sum(energy)), digits),
        "energy_mean": _finite_float(energy.mean(), digits),
    }

    if ndim >= 3:
        channel_axis = 1
        reduce_axes = tuple(ax for ax in range(ndim) if ax != channel_axis)
        channel_norms = np.sqrt(np.sum(energy, axis=reduce_axes))
        stats["channel_axis"] = channel_axis
        stats["per_channel_norms"] = _round_list(channel_norms, digits)
    else:
        stats["per_channel_norms"] = []

    if include_per_frame and ndim == 5:
        frame_norms = np.sqrt(np.sum(energy, axis=(0, 1, 3, 4)))
        stats["temporal_axis"] = 2
        stats["per_frame_norms"] = _round_list(frame_norms, digits)
    elif include_per_frame:
        stats["per_frame_norms"] = []

    if include_histogram:
        bins = max(1, int(histogram_bins))
        emax = float(energy.max())
        if emax <= 0 or not math.isfinite(emax):
            emax = 1.0
        counts, edges = np.histogram(energy, bins=bins, range=(0.0, emax))
        total = int(counts.sum())
        stats["energy_histogram"] = {
            "bins": bins,
            "counts": [int(c) for c in counts],
            "probabilities": _round_list(counts / max(total, 1), 8),
            "edges": _round_list(edges, 8),
        }
    return stats


# ---------------------------------------------------------------------------
# Mask builders
# ---------------------------------------------------------------------------


def _validate_box(box: Sequence[float]) -> tuple[float, float, float, float]:
    if not isinstance(box, (list, tuple, np.ndarray)) or len(box) != 4:
        raise ValueError("mask_box debe tener 4 valores: x0,y0,x1,y1")
    x0, y0, x1, y1 = (float(v) for v in box)
    for name, v in (("x0", x0), ("y0", y0), ("x1", x1), ("y1", y1)):
        if not math.isfinite(v) or v < 0.0 or v > 1.0:
            raise ValueError(f"{name} debe estar normalizado en [0, 1]")
    if x1 <= x0:
        raise ValueError("x1 debe ser mayor que x0")
    if y1 <= y0:
        raise ValueError("y1 debe ser mayor que y0")
    return x0, y0, x1, y1


def _axis_weight(coords: np.ndarray, lo: float, hi: float, feather: float) -> np.ndarray:
    if feather <= 0.0:
        return ((coords >= lo) & (coords <= hi)).astype(np.float64)
    half = feather / 2.0
    signed_inside = np.minimum(coords - lo, hi - coords)
    t = np.clip((signed_inside + half) / feather, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def box_mask(
    shape: Sequence[int],
    box: Sequence[float],
    *,
    feather: float = 0.0,
    device: Any = None,
    dtype: Any = np.float32,
) -> Any:
    """Build a spatial box mask from normalized coordinates.

    The last two dimensions of `shape` are interpreted as (H, W); leading
    dimensions (batch, channels, and optional time) are broadcast.  `feather`
    is a normalized soft edge width in [0, 1); 0 is a hard mask.
    """
    shape = tuple(int(s) for s in shape)
    if len(shape) < 2:
        raise ValueError("shape debe tener al menos 2 dimensiones (H, W)")
    x0, y0, x1, y1 = _validate_box(box)
    feather = _check_number("feather", feather, 0.0, 0.5)
    height, width = shape[-2], shape[-1]
    if height <= 0 or width <= 0:
        raise ValueError("H y W deben ser positivos")
    xs = (np.arange(width, dtype=np.float64) + 0.5) / float(width)
    ys = (np.arange(height, dtype=np.float64) + 0.5) / float(height)
    wx = _axis_weight(xs, x0, x1, feather)
    wy = _axis_weight(ys, y0, y1, feather)
    mask_2d = np.outer(wy, wx)
    return _finish_mask(mask_2d, shape, device, dtype)


def temporal_mask(
    shape: Sequence[int],
    frame_range: Sequence[int],
    *,
    feather_frames: float = 0.0,
    device: Any = None,
    dtype: Any = np.float32,
) -> Any:
    """Build a temporal mask for 1D (T,) or video latents (B, C, T, H, W)."""
    shape = tuple(int(s) for s in shape)
    if len(shape) == 1:
        num_frames = shape[0]
        out_shape = shape
    elif len(shape) == 5:
        num_frames = shape[2]
        out_shape = shape
    else:
        raise ValueError("temporal_mask espera shape 1D (T,) o 5D (B,C,T,H,W)")
    if not isinstance(frame_range, (list, tuple, np.ndarray)) or len(frame_range) != 2:
        raise ValueError("frame_range debe ser start,end")
    start = _check_int("start", int(frame_range[0]), 0, num_frames - 1)
    end = _check_int("end", int(frame_range[1]), 0, num_frames - 1)
    if end < start:
        raise ValueError("end debe ser >= start")
    feather_frames = _check_number("feather_frames", feather_frames, 0.0, max(num_frames, 1))
    centers = np.arange(num_frames, dtype=np.float64)
    weights = _axis_weight(centers, float(start), float(end), feather_frames)
    if len(shape) == 5:
        weights = weights.reshape((1, 1, num_frames, 1, 1))
    return _finish_mask(weights, out_shape, device, dtype)


def video_frame_mask(
    shape: Sequence[int],
    frame_range: Sequence[int] | None,
    *,
    total_frames: int,
    temporal_scale: int = 4,
    spatial_box: Sequence[float] | None = None,
    feather: float = 0.0,
    temporal_feather_frames: float = 0.0,
    device: Any = None,
    dtype: Any = np.float32,
) -> Any:
    """Mask a range of output video frames, mapped onto latent temporal frames.

    Wan-style video VAEs compress 4 output frames into one latent frame.  A
    requested output range [start, end] is mapped to latent indices
    [start // scale, end // scale], clipped to the latent length.  If
    `spatial_box` is given, both temporal and spatial masks are multiplied.
    """
    shape = tuple(int(s) for s in shape)
    if len(shape) != 5:
        raise ValueError("video_frame_mask espera un shape 5D (B,C,T,H,W)")
    total_frames = _check_int("total_frames", int(total_frames), 2)
    temporal_scale = _check_int("temporal_scale", int(temporal_scale), 1, 64)
    t_lat = shape[2]
    if frame_range is None:
        t0, t1 = 0, t_lat - 1
    else:
        if not isinstance(frame_range, (list, tuple, np.ndarray)) or len(frame_range) != 2:
            raise ValueError("frame_range debe ser start,end")
        start = _check_int("frame start", int(frame_range[0]), 0, total_frames - 1)
        end = _check_int("frame end", int(frame_range[1]), 0, total_frames - 1)
        if end < start:
            raise ValueError("frame end debe ser >= frame start")
        t0 = min(t_lat - 1, start // temporal_scale)
        t1 = min(t_lat - 1, end // temporal_scale)
        if t1 < t0:
            t1 = t0
    tmask = temporal_mask(
        shape,
        (t0, t1),
        feather_frames=temporal_feather_frames,
        device=device,
        dtype=dtype,
    )
    if spatial_box is None:
        return tmask
    smask = box_mask(shape, spatial_box, feather=feather, device=device, dtype=dtype)
    return tmask * smask


# ---------------------------------------------------------------------------
# Latent operations
# ---------------------------------------------------------------------------


def selective_renoise(
    latents: Any,
    noise: Any,
    mask: Any | None,
    alpha: float = 1.0,
) -> Any:
    """Interpolate selected latent positions toward `noise`.

    out = latents + mask * alpha * (noise - latents), with mask clipped to
    [0, 1] and alpha validated in [0, 1].  Positions where mask == 0 are
    copied from `latents` exactly (even if noise is non-finite there).
    """
    alpha = _check_number("alpha", alpha, 0.0, 1.0)
    if mask is None:
        mask = _ones(tuple(latents.shape), latents)
    m = _clamp(_broadcast_like(mask, latents), 0.0, 1.0)
    if alpha == 0.0:
        return latents.clone() if _is_torch(latents) else np.array(latents, copy=True)
    n = _broadcast_like(noise, latents)
    blended = latents + m * alpha * (n - latents)
    return _where(_positive(m), blended, latents)


def blend_latents(source: Any, target: Any, weight: float = 1.0, mask: Any | None = None) -> Any:
    """Linear latent blend: source + weight * mask * (target - source).

    weight == 1 replaces the masked region with target; weight == 0 keeps
    source.  Unmasked positions are preserved exactly.
    """
    weight = _check_number("weight", weight, 0.0, 1.0)
    tgt = _broadcast_like(target, source)
    if mask is None:
        mask = _ones(tuple(source.shape), source)
    m = _clamp(_broadcast_like(mask, source), 0.0, 1.0)
    if weight == 0.0:
        return source.clone() if _is_torch(source) else np.array(source, copy=True)
    blended = source + m * weight * (tgt - source)
    return _where(_positive(m), blended, source)


def latent_transport(
    source: Any,
    target: Any,
    mask: Any | None = None,
    *,
    strength: float = 1.0,
    clamp_delta: float | None = None,
) -> Any:
    """Transport a latent toward a target by a residual step.

    out = source + mask * strength * (target - source).  An optional
    `clamp_delta` limits each coordinate's residual before transport, which
    keeps a large feature jump from destabilising a thin region.
    """
    strength = _check_number("strength", strength, 0.0, 1.0)
    if clamp_delta is not None:
        clamp_delta = _check_number("clamp_delta", clamp_delta, 0.0)
    tgt = _broadcast_like(target, source)
    if mask is None:
        mask = _ones(tuple(source.shape), source)
    m = _clamp(_broadcast_like(mask, source), 0.0, 1.0)
    delta = tgt - source
    if clamp_delta is not None:
        delta = _clamp(delta, -clamp_delta, clamp_delta)
    if strength == 0.0:
        return source.clone() if _is_torch(source) else np.array(source, copy=True)
    out = source + m * strength * delta
    return _where(_positive(m), out, source)


def drift_damp(
    anchor: Any,
    current: Any,
    mask: Any | None = None,
    *,
    damping: float = 0.25,
    max_delta: float | None = None,
) -> Any:
    """Pull `current` back toward an earlier `anchor` in masked positions.

    out = current - mask * damping * (current - anchor).  With damping=1 the
    masked positions snap fully to the anchor and unmasked positions stay
    untouched.  `max_delta` optionally clips the residual per coordinate.
    """
    damping = _check_number("damping", damping, 0.0, 1.0)
    if max_delta is not None:
        max_delta = _check_number("max_delta", max_delta, 0.0)
    cur = current
    anc = _broadcast_like(anchor, cur)
    if mask is None:
        mask = _ones(tuple(cur.shape), cur)
    m = _clamp(_broadcast_like(mask, cur), 0.0, 1.0)
    if damping == 0.0:
        return cur.clone() if _is_torch(cur) else np.array(cur, copy=True)
    delta = cur - anc
    if max_delta is not None:
        delta = _clamp(delta, -max_delta, max_delta)
    out = cur - m * damping * delta
    return _where(_positive(m), out, cur)


# Backwards-friendly aliases.
transport_latents = latent_transport
damp_latent_drift = drift_damp


# ---------------------------------------------------------------------------
# Parsing / validation helpers
# ---------------------------------------------------------------------------


def parse_mask_box(value: Any) -> tuple[float, float, float, float]:
    """Parse 'x0,y0,x1,y1' (normalized) or a 4-item sequence."""
    if isinstance(value, str):
        parts = [p.strip() for p in value.split(",")]
        if len(parts) != 4:
            raise ValueError("mask-box debe ser x0,y0,x1,y1")
        try:
            box = tuple(float(p) for p in parts)
        except ValueError as exc:
            raise ValueError("mask-box contiene valores no numéricos") from exc
    else:
        box = tuple(value)  # type: ignore[arg-type]
    return _validate_box(box)


def parse_steer_tokens(value: Any) -> list[int] | None:
    """Parse token indices such as '2,3' or '2-5,9' into sorted unique ints."""
    if value is None:
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        result = [_check_int("token index", int(v), 0, 100000) for v in value]
        return sorted(set(result))
    if not isinstance(value, str):
        raise ValueError("steer-tokens debe ser texto o una lista de enteros")
    text = value.strip()
    if not text:
        return None
    result: set[int] = set()
    for piece in text.split(","):
        piece = piece.strip()
        if not piece:
            continue
        if "-" in piece:
            bounds = piece.split("-", 1)
            if not bounds[0].strip().isdigit() or not bounds[1].strip().isdigit():
                raise ValueError(f"rango de tokens inválido: {piece!r}")
            a, b = int(bounds[0]), int(bounds[1])
            if b < a or b - a > 4096:
                raise ValueError(f"rango de tokens inválido: {piece!r}")
            result.update(range(a, b + 1))
        else:
            if not piece.isdigit():
                raise ValueError(f"token inválido: {piece!r}")
            result.add(int(piece))
    if not result:
        return None
    return sorted(result)


# Strict allow-list for LLM-proposed latent-op configs.  No eval/exec, ever.
ALLOWED_OPS = ("selective_renoise", "blend", "transport", "drift_damp", "noop")
OP_CONFIG_KEYS = {
    "op",
    "mask_box",
    "alpha",
    "renoise_step",
    "steer_scale",
    "steer_start_step",
    "steer_end_step",
    "drift_damping",
    "transport_strength",
    "blend_weight",
    "note",
}


def validate_latent_op_config(config: Mapping[str, Any], *, require_op: bool = False) -> dict[str, Any]:
    """Validate an op-config mapping against a strict allow-list and ranges."""
    if not isinstance(config, Mapping):
        raise ValueError("La config de operación debe ser un objeto JSON")
    unknown = sorted(set(config.keys()) - OP_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"Claves no permitidas en la config: {unknown}")

    out: dict[str, Any] = {}
    if "op" in config:
        op = config["op"]
        if not isinstance(op, str) or op not in ALLOWED_OPS:
            raise ValueError(f"op no permitida: {op!r}. Permitidas: {ALLOWED_OPS}")
        out["op"] = op
    elif require_op:
        raise ValueError("Falta la clave 'op'")

    if "mask_box" in config and config["mask_box"] is not None:
        out["mask_box"] = list(_validate_box(config["mask_box"]))
    elif "mask_box" in config:
        out["mask_box"] = None

    for key in ("alpha", "drift_damping", "transport_strength", "blend_weight"):
        if key in config:
            out[key] = _check_number(key, config[key], 0.0, 1.0)

    if "renoise_step" in config:
        out["renoise_step"] = _check_int("renoise_step", config["renoise_step"], 0, 10000)

    if "steer_scale" in config:
        out["steer_scale"] = _check_number("steer_scale", config["steer_scale"], 0.05, 20.0)

    start_step = 0
    if "steer_start_step" in config:
        start_step = _check_int("steer_start_step", config["steer_start_step"], 0, 10000)
        out["steer_start_step"] = start_step
        if "steer_end_step" not in config:
            pass
    if "steer_end_step" in config:
        if config["steer_end_step"] is None:
            out["steer_end_step"] = None
        else:
            end_step = _check_int("steer_end_step", config["steer_end_step"], 0, 10000)
            if end_step < start_step:
                raise ValueError("steer_end_step debe ser >= steer_start_step")
            out["steer_end_step"] = end_step

    if "note" in config:
        note = config["note"]
        if not isinstance(note, str):
            raise ValueError("note debe ser texto")
        if len(note) > 600:
            raise ValueError("note es demasiado largo (máx. 600 caracteres)")
        out["note"] = note

    return out


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract and parse the first JSON object from an LLM text response."""
    if not isinstance(text, str):
        raise ValueError("La respuesta debe ser texto")
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("La respuesta no contiene un objeto JSON")
    candidate = cleaned[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON inválido: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("El JSON debe ser un objeto")
    return parsed


def load_op_config_from_text(text: str) -> dict[str, Any]:
    """Parse an LLM text response, then strictly validate its JSON config."""
    return validate_latent_op_config(extract_json_object(text), require_op=True)


def preset_op_config(iteration: int, base: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministic op schedule used when no LLM endpoint is configured.

    Each refinement iteration uses less re-noising and weaker attention
    steering, and introduces a small drift-damping pull toward step-matched
    anchors captured in iteration 0.
    """
    iteration = _check_int("iteration", int(iteration), 0, 1000)
    alpha0 = float(base.get("alpha", base.get("renoise_strength", 0.35)))
    steer0 = float(base.get("steer_scale", 1.0))
    mask_box = base.get("mask_box")
    cfg: dict[str, Any] = {
        "op": "selective_renoise",
        "alpha": round(max(0.02, alpha0 * (0.75**iteration)), 4),
        "renoise_step": int(base.get("renoise_step", 2)),
        "steer_scale": round(1.0 + (steer0 - 1.0) * (0.7**iteration), 4),
        "steer_start_step": int(base.get("steer_start_step", 0)),
        "steer_end_step": base.get("steer_end_step"),
        "drift_damping": round(min(0.5, 0.12 * iteration), 4),
        "transport_strength": 1.0,
        "blend_weight": 1.0,
    }
    if mask_box is not None:
        cfg["mask_box"] = list(parse_mask_box(mask_box))
    return validate_latent_op_config(cfg, require_op=True)


# ---------------------------------------------------------------------------
# Attention steering state (backend-agnostic) + Diffusers/Wan processors (torch)
# ---------------------------------------------------------------------------


class AttentionSteeringState:
    """Shared state for cross-attention reweighting during denoising.

    `tokens` are key positions (CLIP token indices for SD, text-token indices
    for Wan).  None means all keys of the text context.  Adding log(scale) to
    selected attention logits multiplies their pre-softmax weights by `scale`;
    after softmax the probabilities are renormalised, so the effective boost
    is relative to the other tokens.  scale < 1 suppresses selected tokens.
    """

    MIN_SCALE = 0.05
    MAX_SCALE = 20.0

    def __init__(
        self,
        tokens: Sequence[int] | None = None,
        *,
        scale: float = 1.0,
        start_step: int = 0,
        end_step: int | None = None,
    ) -> None:
        self.tokens: list[int] | None = None
        self.scale = 1.0
        self.start_step = 0
        self.end_step: int | None = None
        self.current_step = 0
        self.update(scale=scale, start_step=start_step, end_step=end_step)
        if tokens is not None:
            self.tokens = _normalize_tokens(tokens)

    def update(
        self,
        *,
        scale: float | None = None,
        start_step: int | None = None,
        end_step: int | None | str = "__keep__",
        tokens: Sequence[int] | None | str = "__keep__",
    ) -> None:
        if scale is not None:
            self.scale = _check_number("steer_scale", scale, self.MIN_SCALE, self.MAX_SCALE)
        new_start = self.start_step if start_step is None else _check_int("steer_start_step", start_step, 0, 100000)
        if end_step == "__keep__":
            new_end: int | None = self.end_step
        elif end_step is None:
            new_end = None
        else:
            new_end = _check_int("steer_end_step", end_step, 0, 100000)
        if new_end is not None and new_end < new_start:
            raise ValueError("steer_end_step debe ser >= steer_start_step")
        self.start_step = new_start
        self.end_step = new_end
        if tokens != "__keep__":
            self.tokens = None if tokens is None else _normalize_tokens(tokens)

    @property
    def enabled(self) -> bool:
        return abs(self.scale - 1.0) > 1e-9

    def set_step(self, step: int) -> None:
        self.current_step = _check_int("step", int(step), 0, 1000000000)

    def is_active(self, step: int | None = None) -> bool:
        step = self.current_step if step is None else int(step)
        if step < self.start_step:
            return False
        if self.end_step is not None and step > self.end_step:
            return False
        return self.enabled

    def indices_for(self, key_length: int) -> list[int]:
        if key_length <= 0:
            return []
        if self.tokens is None:
            return list(range(key_length))
        return [idx for idx in self.tokens if 0 <= idx < key_length]

    def apply_to_logits(self, logits: Any, *, step: int | None = None) -> Any:
        """Add log(scale) to selected key positions on the last axis.

        Works with NumPy arrays and torch tensors; does not mutate the input.
        """
        active = self.is_active(step)
        if not active:
            return logits
        key_length = int(logits.shape[-1])
        indices = self.indices_for(key_length)
        if not indices:
            return logits
        bias_value = math.log(self.scale)
        if _is_torch(logits):
            bias = torch.zeros(key_length, dtype=logits.dtype, device=logits.device)
            idx_t = torch.tensor(indices, dtype=torch.long, device=logits.device)
            bias = bias.index_fill(0, idx_t, float(bias_value))
            return logits + bias
        bias = np.zeros(key_length, dtype=np.asarray(logits).dtype)
        bias[indices] = bias_value
        return logits + bias

    def summary(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens if self.tokens is not None else "all_text_keys",
            "scale": self.scale,
            "start_step": self.start_step,
            "end_step": self.end_step,
            "enabled": self.enabled,
        }


def _normalize_tokens(tokens: Sequence[int] | str) -> list[int]:
    parsed = parse_steer_tokens(tokens)
    if parsed is None:
        raise ValueError("tokens no puede ser una lista vacía")
    return parsed


if TORCH_AVAILABLE:  # pragma: no cover - torch classes are exercised on GPU runs

    class SteeringAttnProcessor:
        """Diffusers Attention processor with additive key-logit steering.

        Replicates the standard AttnProcessor2_0 mathematics (group norm,
        q/k norms, residuals, output rescaling) but materialises attention
        logits so `AttentionSteeringState` can bias selected token keys.
        Intended for SD1.5 / SDXL cross-attention layers (`attn2`).
        """

        def __init__(self, state: AttentionSteeringState) -> None:
            self.state = state

        def __call__(
            self,
            attn,
            hidden_states,
            encoder_hidden_states=None,
            attention_mask=None,
            temb=None,
            *args,
            **kwargs,
        ):
            is_cross = encoder_hidden_states is not None
            residual = hidden_states
            if attn.spatial_norm is not None:
                hidden_states = attn.spatial_norm(hidden_states, temb)
            input_ndim = hidden_states.ndim
            if input_ndim == 4:
                batch_size, channel, height, width = hidden_states.shape
                hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

            batch_size, key_length, _ = (
                hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
            )

            prepared_mask = None
            if attention_mask is not None:
                prepared_mask = attn.prepare_attention_mask(attention_mask, key_length, batch_size)
                prepared_mask = prepared_mask.view(batch_size, attn.heads, -1, prepared_mask.shape[-1])

            if attn.group_norm is not None:
                hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

            query = attn.to_q(hidden_states)
            if encoder_hidden_states is None:
                encoder_hidden_states = hidden_states
            elif getattr(attn, "norm_cross", False):
                encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)
            key = attn.to_k(encoder_hidden_states)
            value = attn.to_v(encoder_hidden_states)

            inner_dim = key.shape[-1]
            head_dim = inner_dim // attn.heads
            query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
            if attn.norm_q is not None:
                query = attn.norm_q(query)
            if attn.norm_k is not None:
                key = attn.norm_k(key)

            out_dtype = query.dtype
            q_work = query.float() if attn.upcast_attention else query
            k_work = key.float() if attn.upcast_attention else key
            logits = torch.matmul(q_work, k_work.transpose(-1, -2)) * float(attn.scale)
            if is_cross and self.state.is_active():
                logits = self.state.apply_to_logits(logits)
            if prepared_mask is not None:
                mask_cast = prepared_mask.to(device=logits.device, dtype=logits.dtype)
                logits = logits + mask_cast
            if attn.upcast_softmax:
                logits = logits.float()
            probs = torch.softmax(logits, dim=-1).to(dtype=out_dtype)
            probs = torch.nn.functional.dropout(probs, p=float(attn.dropout), training=attn.training)
            hidden_states = torch.matmul(probs, value)

            hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
            hidden_states = hidden_states.to(query.dtype)
            hidden_states = attn.to_out[0](hidden_states)
            hidden_states = attn.to_out[1](hidden_states)
            if input_ndim == 4:
                hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
            if attn.residual_connection:
                hidden_states = hidden_states + residual
            return hidden_states / attn.rescale_output_factor

    def _apply_rotary_wan(x, freqs_cos, freqs_sin):
        x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
        cos = freqs_cos[..., 0::2]
        sin = freqs_sin[..., 1::2]
        out = torch.empty_like(x)
        out[..., 0::2] = x1 * cos - x2 * sin
        out[..., 1::2] = x1 * sin + x2 * cos
        return out.type_as(x)

    class WanSteeringAttnProcessor:
        """Wan transformer attention processor with cross-attn token steering.

        Self-attention delegates to the original Wan processor (usually SDPA).
        Cross-attention mirrors WanAttnProcessor's projection/norm/RoPE logic
        and biases text-key logits when the shared steering state is active.
        """

        _attention_backend = None
        _parallel_config = None

        def __init__(self, state: AttentionSteeringState, base_processor=None) -> None:
            self.state = state
            self.base_processor = base_processor

        def __call__(
            self,
            attn,
            hidden_states,
            encoder_hidden_states=None,
            attention_mask=None,
            rotary_emb=None,
        ):
            if encoder_hidden_states is None and self.base_processor is not None:
                return self.base_processor(
                    attn,
                    hidden_states,
                    encoder_hidden_states=None,
                    attention_mask=attention_mask,
                    rotary_emb=rotary_emb,
                )

            encoder_hidden_states_img = None
            if attn.add_k_proj is not None and encoder_hidden_states is not None:
                image_context_length = max(0, encoder_hidden_states.shape[1] - 512)
                encoder_hidden_states_img = encoder_hidden_states[:, :image_context_length]
                encoder_hidden_states = encoder_hidden_states[:, image_context_length:]

            if getattr(attn, "fused_projections", False):
                if encoder_hidden_states is None:
                    query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
                else:
                    query = attn.to_q(hidden_states)
                    key, value = attn.to_kv(encoder_hidden_states).chunk(2, dim=-1)
            else:
                if encoder_hidden_states is None:
                    encoder_hidden_states = hidden_states
                query = attn.to_q(hidden_states)
                key = attn.to_k(encoder_hidden_states)
                value = attn.to_v(encoder_hidden_states)

            query = attn.norm_q(query).unflatten(2, (attn.heads, -1))
            key = attn.norm_k(key).unflatten(2, (attn.heads, -1))
            value = value.unflatten(2, (attn.heads, -1))
            if rotary_emb is not None:
                freqs_cos, freqs_sin = rotary_emb
                query = _apply_rotary_wan(query, freqs_cos, freqs_sin)
                key = _apply_rotary_wan(key, freqs_cos, freqs_sin)

            hidden_states_img = None
            if encoder_hidden_states_img is not None:
                if getattr(attn, "fused_projections", False):
                    key_img, value_img = attn.to_added_kv(encoder_hidden_states_img).chunk(2, dim=-1)
                else:
                    key_img = attn.add_k_proj(encoder_hidden_states_img)
                    value_img = attn.add_v_proj(encoder_hidden_states_img)
                key_img = attn.norm_added_k(key_img).unflatten(2, (attn.heads, -1))
                value_img = value_img.unflatten(2, (attn.heads, -1))
                hidden_states_img = torch.nn.functional.scaled_dot_product_attention(
                    query.transpose(1, 2),
                    key_img.transpose(1, 2),
                    value_img.transpose(1, 2),
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=False,
                )
                hidden_states_img = hidden_states_img.transpose(1, 2).flatten(2, 3).type_as(query)

            dtype = query.dtype
            head_dim = query.shape[-1]
            # Wan stores q/k/v as (B, seq, heads, dim); move heads to dim 1 for matmul.
            q_bh = query.transpose(1, 2)
            k_bh = key.transpose(1, 2)
            v_bh = value.transpose(1, 2)
            logits = torch.matmul(q_bh.float(), k_bh.float().transpose(-1, -2)) * (head_dim**-0.5)
            if self.state.is_active():
                logits = self.state.apply_to_logits(logits)
            if attention_mask is not None:
                logits = logits + attention_mask.to(device=logits.device, dtype=logits.dtype)
            probs = torch.softmax(logits, dim=-1).to(dtype=dtype)
            out_bh = torch.matmul(probs, v_bh)  # (B, heads, Q, dim)
            hidden_states = out_bh.transpose(1, 2).flatten(2, 3).type_as(query)
            if hidden_states_img is not None:
                hidden_states = hidden_states + hidden_states_img

            hidden_states = attn.to_out[0](hidden_states)
            hidden_states = attn.to_out[1](hidden_states)
            return hidden_states

    def install_steering_processors(module, state: AttentionSteeringState, processor_cls=None) -> int:
        """Replace cross-attention processors (`attn2.*`) on a Diffusers module.

        Returns the number of replaced processors.  Everything else (self
        attention, FFNs) is left untouched.
        """
        processor_cls = processor_cls or SteeringAttnProcessor
        processors = dict(module.attn_processors)
        replaced = 0
        new_processors = {}
        for name, proc in processors.items():
            lowered = name.lower()
            if "attn2" in lowered or "cross" in lowered:
                if processor_cls is WanSteeringAttnProcessor:
                    new_processors[name] = processor_cls(state, base_processor=proc)
                else:
                    new_processors[name] = processor_cls(state)
                replaced += 1
            else:
                new_processors[name] = proc
        if replaced:
            module.set_attn_processor(new_processors)
        return replaced
