#!/usr/bin/env python3
"""CPU unit tests for lsp_ops.py.

Run with:  python test_lsp_ops.py

The suite uses NumPy so it works without PyTorch installed.  If torch is
available, it additionally runs the same core checks on torch tensors.
"""
from __future__ import annotations

import json
import math
import unittest

import numpy as np

import lsp_ops as ops


class TestLatentStats(unittest.TestCase):
    def test_image_shaped_stats_are_exact_and_json_safe(self):
        rng = np.random.default_rng(7)
        arr = rng.normal(size=(2, 4, 8, 8)).astype(np.float32)
        stats = ops.latent_stats(arr, histogram_bins=16)
        self.assertEqual(stats["shape"], [2, 4, 8, 8])
        self.assertEqual(stats["backend"], "numpy")
        self.assertEqual(stats["numel"], arr.size)
        self.assertAlmostEqual(stats["mean"], float(arr.mean()), places=5)
        self.assertAlmostEqual(stats["std"], float(arr.std()), places=5)
        self.assertEqual(len(stats["per_channel_norms"]), 4)
        expected_channel = np.sqrt(np.sum(arr.astype(np.float64) ** 2, axis=(0, 2, 3)))
        np.testing.assert_allclose(stats["per_channel_norms"], expected_channel, rtol=1e-5, atol=1e-5)
        self.assertEqual(len(stats["energy_histogram"]["counts"]), 16)
        self.assertEqual(sum(stats["energy_histogram"]["counts"]), arr.size)
        self.assertAlmostEqual(sum(stats["energy_histogram"]["probabilities"]), 1.0, places=6)
        json.dumps(stats, allow_nan=False)

    def test_video_shaped_stats_have_per_frame_norms(self):
        arr = np.zeros((1, 2, 5, 3, 3), dtype=np.float32)
        for t in range(5):
            arr[:, :, t] = t + 1
        stats = ops.latent_stats(arr, histogram_bins=8)
        self.assertEqual(stats["shape"], [1, 2, 5, 3, 3])
        self.assertEqual(len(stats["per_frame_norms"]), 5)
        # each frame has 2*3*3=18 values equal to (t+1)
        expected = [math.sqrt(18) * (t + 1) for t in range(5)]
        np.testing.assert_allclose(stats["per_frame_norms"], expected, rtol=1e-5)
        self.assertEqual(len(stats["per_channel_norms"]), 2)

    def test_nonfinite_fraction(self):
        arr = np.array([1.0, np.nan, np.inf, -1.0], dtype=np.float32).reshape(2, 2)
        stats = ops.latent_stats(arr)
        self.assertAlmostEqual(stats["finite_fraction"], 0.5)
        json.dumps(stats, allow_nan=False)


class TestMasks(unittest.TestCase):
    def test_box_mask_hard(self):
        mask = ops.box_mask((1, 4, 10, 10), (0.2, 0.2, 0.8, 0.8))
        self.assertEqual(mask.shape, (1, 4, 10, 10))
        self.assertEqual(mask.dtype, np.float32)
        self.assertEqual(float(mask[0, 0, 0, 0]), 0.0)
        self.assertEqual(float(mask[0, 0, 5, 5]), 1.0)
        self.assertEqual(float(mask[0, 1, 5, 5]), 1.0)
        self.assertEqual(np.unique(mask).tolist(), [0.0, 1.0])

    def test_box_mask_feather_is_soft(self):
        mask = ops.box_mask((10, 10), (0.2, 0.2, 0.8, 0.8), feather=0.2)
        self.assertAlmostEqual(float(mask[5, 5]), 1.0, places=5)
        self.assertEqual(float(mask[0, 0]), 0.0)
        self.assertGreater(float(mask[5, 1]), 0.0)
        self.assertLess(float(mask[5, 1]), 1.0)
        self.assertTrue(np.all(mask >= 0.0) and np.all(mask <= 1.0))

    def test_box_mask_rejects_bad_values(self):
        for box in [(0.8, 0.2, 0.2, 0.8), (0.2, 0.2, 1.2, 0.8), (0.1, 0.2, 0.3)]:
            with self.assertRaises(ValueError):
                ops.box_mask((8, 8), box)
        with self.assertRaises(ValueError):
            ops.box_mask((8, 8), (0.2, 0.2, 0.8, 0.8), feather=-0.1)
        with self.assertRaises(ValueError):
            ops.box_mask((8,), (0.2, 0.2, 0.8, 0.8))

    def test_temporal_mask_5d(self):
        mask = ops.temporal_mask((1, 2, 5, 4, 4), (1, 3))
        self.assertEqual(mask.shape, (1, 2, 5, 4, 4))
        frame_values = mask[0, 0, :, 0, 0].tolist()
        self.assertEqual(frame_values, [0.0, 1.0, 1.0, 1.0, 0.0])
        self.assertEqual(float(mask[0, 1, 2, 3, 3]), 1.0)

    def test_temporal_mask_1d_and_bad_range(self):
        mask = ops.temporal_mask((6,), (2, 4))
        self.assertEqual(mask.shape, (6,))
        self.assertEqual(mask.tolist(), [0.0, 0.0, 1.0, 1.0, 1.0, 0.0])
        with self.assertRaises(ValueError):
            ops.temporal_mask((5,), (4, 2))
        with self.assertRaises(ValueError):
            ops.temporal_mask((2, 3, 4), (0, 1))

    def test_video_frame_mask_maps_output_frames_to_latent_frames(self):
        shape = (1, 16, 5, 2, 2)
        mask = ops.video_frame_mask(shape, (4, 11), total_frames=17, temporal_scale=4)
        frame_values = mask[0, 0, :, 0, 0].tolist()
        # 4//4=1, 11//4=2 -> latent frames 1 and 2
        self.assertEqual(frame_values, [0.0, 1.0, 1.0, 0.0, 0.0])
        combined = ops.video_frame_mask(
            shape, (0, 3), total_frames=17, temporal_scale=4, spatial_box=(0.0, 0.0, 0.5, 0.5)
        )
        self.assertEqual(float(combined[0, 0, 0, 0, 0]), 1.0)
        self.assertEqual(float(combined[0, 0, 0, 1, 1]), 0.0)


class TestLatentOps(unittest.TestCase):
    def test_selective_renoise_preserves_unmasked_exactly(self):
        lat = np.zeros((1, 2, 4, 4), dtype=np.float32)
        noise = np.full((1, 2, 4, 4), 100.0, dtype=np.float32)
        noise[0, 0, 0, 0] = np.nan
        mask = np.zeros((1, 1, 4, 4), dtype=np.float32)
        mask[0, 0, 2, 2] = 1.0
        out = ops.selective_renoise(lat, noise, mask, alpha=0.5)
        self.assertEqual(float(out[0, 0, 2, 2]), 50.0)
        self.assertEqual(float(out[0, 1, 2, 2]), 50.0)
        self.assertEqual(float(out[0, 0, 0, 0]), 0.0)  # NaN noise never leaks
        self.assertTrue(np.array_equal(out[:, :, :2, :], lat[:, :, :2, :]))
        self.assertTrue(np.array_equal(out[:, :, 3, :], lat[:, :, 3, :]))

    def test_selective_renoise_alpha_zero_and_validation(self):
        lat = np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4)
        noise = np.ones_like(lat) * 99
        mask = np.ones_like(lat)
        out = ops.selective_renoise(lat, noise, mask, alpha=0.0)
        self.assertTrue(np.array_equal(out, lat))
        self.assertIsNot(out, lat)
        with self.assertRaises(ValueError):
            ops.selective_renoise(lat, noise, mask, alpha=1.5)
        with self.assertRaises(ValueError):
            ops.selective_renoise(lat, noise, mask, alpha=True)

    def test_blend_transport_and_drift_damp(self):
        source = np.zeros((1, 2, 2, 2), dtype=np.float32)
        target = np.ones_like(source)
        mask = np.zeros_like(source)
        mask[..., 0, 0] = 1.0

        blended = ops.blend_latents(source, target, weight=0.25, mask=mask)
        self.assertEqual(float(blended[0, 0, 0, 0]), 0.25)
        self.assertEqual(float(blended[0, 0, 1, 1]), 0.0)

        transported = ops.latent_transport(source, target, mask=mask, strength=0.5, clamp_delta=0.2)
        self.assertAlmostEqual(float(transported[0, 0, 0, 0]), 0.1, places=6)
        self.assertEqual(float(transported[0, 0, 1, 1]), 0.0)

        anchor = np.zeros_like(source)
        current = np.ones_like(source)
        damped = ops.drift_damp(anchor, current, mask=mask, damping=0.25)
        self.assertAlmostEqual(float(damped[0, 0, 0, 0]), 0.75, places=6)
        self.assertEqual(float(damped[0, 0, 1, 1]), 1.0)  # unmasked untouched
        clipped = ops.drift_damp(anchor, current, mask=mask, damping=0.25, max_delta=0.5)
        self.assertAlmostEqual(float(clipped[0, 0, 0, 0]), 0.875, places=6)

    def test_ops_reject_bad_schedule_values(self):
        arr = np.zeros((2, 2), dtype=np.float32)
        with self.assertRaises(ValueError):
            ops.blend_latents(arr, arr, weight=2.0)
        with self.assertRaises(ValueError):
            ops.latent_transport(arr, arr, strength=-0.1)
        with self.assertRaises(ValueError):
            ops.drift_damp(arr, arr, damping=1.1)


class TestAttentionSteering(unittest.TestCase):
    def test_logit_bias_only_in_active_window_and_selected_tokens(self):
        state = ops.AttentionSteeringState([1, 3], scale=2.0, start_step=1, end_step=2)
        logits = np.zeros((1, 2, 2, 5), dtype=np.float32)

        state.set_step(0)
        self.assertFalse(state.is_active())
        np.testing.assert_array_equal(state.apply_to_logits(logits), logits)

        state.set_step(1)
        self.assertTrue(state.is_active())
        steered = state.apply_to_logits(logits)
        bias = math.log(2.0)
        self.assertAlmostEqual(float(steered[0, 0, 0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(steered[0, 0, 0, 1]), bias, places=6)
        self.assertAlmostEqual(float(steered[0, 1, 1, 3]), bias, places=6)
        self.assertEqual(float(steered[0, 0, 0, 4]), 0.0)
        # input untouched
        self.assertEqual(float(logits[0, 0, 0, 1]), 0.0)

        state.set_step(3)
        self.assertFalse(state.is_active())
        np.testing.assert_array_equal(state.apply_to_logits(logits), logits)

    def test_token_filtering_and_all_tokens_mode(self):
        state = ops.AttentionSteeringState([1, 99], scale=3.0)
        state.set_step(0)
        steered = state.apply_to_logits(np.zeros((1, 1, 1, 4), dtype=np.float32))
        self.assertAlmostEqual(float(steered[0, 0, 0, 1]), math.log(3.0), places=6)
        self.assertEqual(float(steered[0, 0, 0, 2]), 0.0)  # out-of-range token ignored

        all_state = ops.AttentionSteeringState(None, scale=0.5)
        steered_all = all_state.apply_to_logits(np.zeros((2, 2), dtype=np.float32), step=0)
        self.assertTrue(np.allclose(steered_all, math.log(0.5)))

    def test_suppression_scale_and_validation(self):
        state = ops.AttentionSteeringState([0], scale=0.5)
        self.assertTrue(state.enabled)
        steered = state.apply_to_logits(np.zeros(3, dtype=np.float32), step=0)
        self.assertAlmostEqual(float(steered[0]), math.log(0.5), places=6)

        with self.assertRaises(ValueError):
            ops.AttentionSteeringState([0], scale=0.0)
        with self.assertRaises(ValueError):
            ops.AttentionSteeringState([0], scale=1.0, start_step=3, end_step=2)
        with self.assertRaises(ValueError):
            ops.AttentionSteeringState([-1], scale=2.0)
        with self.assertRaises(ValueError):
            ops.AttentionSteeringState("abc", scale=2.0)

        state.update(scale=1.5, start_step=0, end_step=None, tokens=[2])
        self.assertEqual(state.tokens, [2])
        self.assertEqual(state.summary()["scale"], 1.5)
        self.assertEqual(state.summary()["end_step"], None)


class TestParsingAndConfig(unittest.TestCase):
    def test_parse_mask_box_and_tokens(self):
        self.assertEqual(ops.parse_mask_box("0.1,0.2,0.9,0.8"), (0.1, 0.2, 0.9, 0.8))
        self.assertEqual(ops.parse_steer_tokens("5, 2-4, 4, 9"), [2, 3, 4, 5, 9])
        self.assertEqual(ops.parse_steer_tokens([3, 1, 3]), [1, 3])
        self.assertIsNone(ops.parse_steer_tokens(None))
        self.assertIsNone(ops.parse_steer_tokens(""))
        with self.assertRaises(ValueError):
            ops.parse_steer_tokens("a,b")
        with self.assertRaises(ValueError):
            ops.parse_steer_tokens("5-2")
        with self.assertRaises(ValueError):
            ops.parse_mask_box("0.1,0.2,0.3")

    def test_validate_op_config_accepts_known_fields(self):
        config = {
            "op": "selective_renoise",
            "mask_box": [0.25, 0.2, 0.75, 0.8],
            "alpha": 0.3,
            "renoise_step": 2,
            "steer_scale": 2.0,
            "steer_start_step": 0,
            "steer_end_step": 4,
            "drift_damping": 0.1,
            "transport_strength": 1.0,
            "blend_weight": 1.0,
            "note": "test",
        }
        out = ops.validate_latent_op_config(config, require_op=True)
        self.assertEqual(out["op"], "selective_renoise")
        self.assertEqual(out["mask_box"], [0.25, 0.2, 0.75, 0.8])
        self.assertEqual(out["renoise_step"], 2)

    def test_validate_op_config_rejects_bad_or_unknown(self):
        bad = [
            {"op": "__import__('os').system('echo hola')"},
            {"op": "selective_renoise", "eval": "1+1"},
            {"op": "selective_renoise", "alpha": 1.2},
            {"op": "selective_renoise", "alpha": True},
            {"op": "selective_renoise", "renoise_step": -1},
            {"op": "selective_renoise", "renoise_step": 1.5},
            {"op": "selective_renoise", "steer_scale": 0.0},
            {"op": "selective_renoise", "steer_start_step": 5, "steer_end_step": 2},
            {"op": "selective_renoise", "mask_box": [0.2, 0.2, 0.9]},
            {"op": "selective_renoise", "note": "x" * 601},
            {"alpha": 0.2},  # missing op when required
        ]
        for cfg in bad:
            with self.subTest(cfg=str(cfg)[:80]):
                with self.assertRaises(ValueError):
                    ops.validate_latent_op_config(cfg, require_op=True)

    def test_llm_json_extraction_and_fencing(self):
        text = 'Claro:\n```json\n{"op":"drift_damp","drift_damping":0.2,"note":"ok"}\n```\n'
        cfg = ops.load_op_config_from_text(text)
        self.assertEqual(cfg["op"], "drift_damp")
        self.assertEqual(cfg["drift_damping"], 0.2)
        with self.assertRaises(ValueError):
            ops.load_op_config_from_text('{"op":"noop","unknown":1}')
        with self.assertRaises(ValueError):
            ops.load_op_config_from_text("no hay json")

    def test_deterministic_preset_decays_and_validates(self):
        base = {
            "mask_box": [0.25, 0.25, 0.75, 0.75],
            "alpha": 0.4,
            "renoise_step": 2,
            "steer_scale": 2.0,
            "steer_start_step": 0,
            "steer_end_step": None,
        }
        c0 = ops.preset_op_config(0, base)
        c1 = ops.preset_op_config(1, base)
        c3 = ops.preset_op_config(3, base)
        self.assertAlmostEqual(c0["alpha"], 0.4)
        self.assertLess(c1["alpha"], c0["alpha"])
        self.assertLess(c3["alpha"], c1["alpha"])
        self.assertLess(c1["steer_scale"], c0["steer_scale"])
        self.assertGreaterEqual(c1["steer_scale"], 1.0)
        self.assertGreater(c1["drift_damping"], c0["drift_damping"])
        ops.validate_latent_op_config(c0, require_op=True)
        ops.validate_latent_op_config(c3, require_op=True)


class TestTorchBranch(unittest.TestCase):
    @unittest.skipUnless(ops.TORCH_AVAILABLE, "torch no está instalado")
    def test_selective_renoise_and_steering_on_torch_tensors(self):
        torch = ops.torch
        lat = torch.zeros(1, 2, 4, 4)
        noise = torch.full_like(lat, 10.0)
        mask = torch.zeros(1, 1, 4, 4)
        mask[0, 0, 1, 1] = 1.0
        out = ops.selective_renoise(lat, noise, mask, alpha=0.5)
        self.assertEqual(float(out[0, 0, 1, 1]), 5.0)
        self.assertEqual(float(out[0, 0, 0, 0]), 0.0)
        self.assertEqual(out.dtype, lat.dtype)

        box = ops.box_mask((1, 1, 8, 8), (0.25, 0.25, 0.75, 0.75), device=torch.device("cpu"))
        self.assertIsInstance(box, torch.Tensor)
        self.assertEqual(tuple(box.shape), (1, 1, 8, 8))
        self.assertEqual(float(box[0, 0, 4, 4]), 1.0)

        state = ops.AttentionSteeringState([1], scale=2.0)
        logits = torch.zeros(1, 1, 2, 3)
        steered = state.apply_to_logits(logits, step=0)
        self.assertAlmostEqual(float(steered[0, 0, 0, 1]), math.log(2.0), places=6)
        self.assertEqual(float(logits[0, 0, 0, 1]), 0.0)
        stats = ops.latent_stats(out)
        self.assertEqual(stats["backend"], "torch")


class TestDiffusersProcessors(unittest.TestCase):
    @unittest.skipUnless(ops.TORCH_AVAILABLE, "torch no está instalado")
    def test_sd_steering_processor_matches_base_when_scale_is_one(self):
        try:
            from diffusers.models.attention_processor import Attention
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"diffusers no está instalado: {exc}")
        torch = ops.torch
        torch.manual_seed(0)
        attn = Attention(query_dim=16, cross_attention_dim=12, heads=2, dim_head=8)
        hidden = torch.randn(2, 5, 16)
        encoder = torch.randn(2, 6, 12)
        with torch.no_grad():
            base = attn(hidden, encoder_hidden_states=encoder)

        state = ops.AttentionSteeringState([1, 3], scale=1.0)
        attn.set_processor(ops.SteeringAttnProcessor(state))
        with torch.no_grad():
            same = attn(hidden, encoder_hidden_states=encoder)
        self.assertTrue(torch.allclose(base, same, atol=1e-5, rtol=1e-4))

        state.update(scale=4.0)
        state.set_step(0)
        with torch.no_grad():
            steered = attn(hidden, encoder_hidden_states=encoder)
        self.assertFalse(torch.allclose(base, steered, atol=1e-4))
        self.assertTrue(torch.isfinite(steered).all())

    @unittest.skipUnless(ops.TORCH_AVAILABLE, "torch no está instalado")
    def test_wan_steering_processor_matches_base_and_steers(self):
        try:
            from diffusers.models.transformers.transformer_wan import WanAttention, WanAttnProcessor
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"WanAttention no está disponible: {exc}")
        torch = ops.torch
        torch.manual_seed(1)
        attn = WanAttention(
            dim=16,
            heads=2,
            dim_head=8,
            cross_attention_dim_head=8,
            is_cross_attention=True,
            processor=WanAttnProcessor(),
        )
        hidden = torch.randn(2, 5, 16)
        encoder = torch.randn(2, 7, 16)
        with torch.no_grad():
            base = attn(hidden, encoder_hidden_states=encoder)

        state = ops.AttentionSteeringState([1, 3], scale=1.0)
        attn.set_processor(ops.WanSteeringAttnProcessor(state, base_processor=WanAttnProcessor()))
        with torch.no_grad():
            same = attn(hidden, encoder_hidden_states=encoder)
        self.assertTrue(torch.allclose(base, same, atol=1e-5, rtol=1e-4))

        state.update(scale=4.0)
        state.set_step(0)
        with torch.no_grad():
            steered = attn(hidden, encoder_hidden_states=encoder)
        self.assertFalse(torch.allclose(base, steered, atol=1e-4))
        self.assertTrue(torch.isfinite(steered).all())


if __name__ == "__main__":
    print(f"torch available: {ops.TORCH_AVAILABLE}")
    unittest.main(verbosity=2)
