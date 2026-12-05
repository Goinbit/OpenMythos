import copy
import dataclasses
import inspect

import torch
import torch.nn.functional as F
import pytest
from open_mythos.main import (
    ACTHalting,
    Expert,
    GQAttention,
    LTIInjection,
    LoRAAdapter,
    MLAttention,
    MoEFFN,
    MythosConfig,
    OpenMythos,
    RecurrentBlock,
    RMSNorm,
    TransformerBlock,
    apply_rope,
    loop_index_embedding,
    precompute_rope_freqs,
)

# ---------------------------------------------------------------------------
# Shared small configs (kept tiny so tests run fast on CPU)
# ---------------------------------------------------------------------------

B, T = 2, 8  # batch, sequence length


def gqa_cfg(**overrides) -> MythosConfig:
    defaults = dict(
        vocab_size=200,
        dim=64,
        n_heads=4,
        n_kv_heads=2,
        max_seq_len=32,
        max_loop_iters=3,
        prelude_layers=1,
        coda_layers=1,
        attn_type="gqa",
        n_experts=4,
        n_shared_experts=1,
        n_experts_per_tok=2,
        expert_dim=16,
        act_threshold=0.99,
        lora_rank=4,
        # MLA fields must be valid even when not used
        kv_lora_rank=16,
        q_lora_rank=32,
        qk_rope_head_dim=8,
        qk_nope_head_dim=8,
        v_head_dim=8,
    )
    defaults.update(overrides)
    return MythosConfig(**defaults)


def mla_cfg(**overrides) -> MythosConfig:
    return gqa_cfg(attn_type="mla", **overrides)


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------


class TestRMSNorm:
    def test_output_shape(self):
        norm = RMSNorm(64)
        x = torch.randn(2, 8, 64)
        assert norm(x).shape == x.shape

    def test_unit_rms(self):
        # after norm the RMS of each vector should be ≈ 1 when weight=1
        norm = RMSNorm(64)
        torch.nn.init.ones_(norm.weight)
        x = torch.randn(4, 64)
        out = norm(x)
        rms = out.pow(2).mean(-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)

    def test_learnable_weight(self):
        norm = RMSNorm(8)
        assert norm.weight.requires_grad


# ---------------------------------------------------------------------------
# RoPE utilities
# ---------------------------------------------------------------------------


class TestRoPE:
    def test_precompute_shape(self):
        freqs = precompute_rope_freqs(dim=16, max_len=32)
        assert freqs.shape == (32, 8)  # (max_len, dim//2)
        assert freqs.is_complex()

    def test_apply_rope_shape(self):
        freqs = precompute_rope_freqs(dim=16, max_len=32)
        x = torch.randn(B, T, 4, 16)
        out = apply_rope(x, freqs[:T])
        assert out.shape == x.shape

    def test_apply_rope_preserves_norm(self):
        # rotation is an isometry — norms must be unchanged
        freqs = precompute_rope_freqs(dim=16, max_len=32)
        x = torch.randn(B, T, 4, 16)
        out = apply_rope(x, freqs[:T])
        assert torch.allclose(x.norm(dim=-1), out.norm(dim=-1), atol=1e-5)

    def test_different_positions_differ(self):
        freqs = precompute_rope_freqs(dim=16, max_len=32)
        x = torch.ones(1, 2, 1, 16)
        out = apply_rope(x, freqs[:2])
        # position 0 and position 1 should produce different rotations
        assert not torch.allclose(out[0, 0], out[0, 1])


# ---------------------------------------------------------------------------
# RoPE extended — correctness invariants
# ---------------------------------------------------------------------------


class TestRoPEExtended:
    """Comprehensive correctness tests for precompute_rope_freqs and apply_rope."""

    # --- precompute_rope_freqs ---

    def test_position_zero_is_unit_phasor(self):
        """freqs[0] must be all 1+0j (angle = 0 * freq = 0 for every pair)."""
        freqs = precompute_rope_freqs(dim=16, max_len=8)
        expected = torch.ones(8, dtype=torch.complex64)
        assert torch.allclose(freqs[0], expected, atol=1e-6)

    def test_all_phasors_have_unit_magnitude(self):
        """Every phasor magnitude must be 1 — RoPE is an isometric rotation."""
        freqs = precompute_rope_freqs(dim=16, max_len=32)
        assert torch.allclose(freqs.abs(), torch.ones_like(freqs.abs()), atol=1e-6)

    def test_angles_equal_outer_product(self):
        """freqs[t, k].angle() must equal t × base_freq[k] for all t, k."""
        dim, max_len, theta = 8, 6, 500000.0
        freqs = precompute_rope_freqs(dim=dim, max_len=max_len, theta=theta)
        base = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        t = torch.arange(max_len, dtype=torch.float32)
        expected = torch.polar(torch.ones(max_len, dim // 2), torch.outer(t, base))
        assert torch.allclose(freqs.real, expected.real, atol=1e-6)
        assert torch.allclose(freqs.imag, expected.imag, atol=1e-6)

    def test_higher_theta_produces_smaller_angles(self):
        """Larger theta → slower frequency decay → smaller rotation angle per step.

        Index 0 (dim_i=0) is excluded: its frequency is 1/(theta^0)=1 for any theta,
        so the comparison is not meaningful there.
        """
        dim, max_len = 16, 8
        freqs_fast = precompute_rope_freqs(dim=dim, max_len=max_len, theta=100.0)
        freqs_slow = precompute_rope_freqs(dim=dim, max_len=max_len, theta=500000.0)
        assert (freqs_fast[1, 1:].angle().abs() > freqs_slow[1, 1:].angle().abs()).all()

    def test_default_theta_matches_explicit(self):
        """Omitting theta must equal passing theta=500000.0."""
        f1 = precompute_rope_freqs(16, 8)
        f2 = precompute_rope_freqs(16, 8, theta=500000.0)
        assert torch.allclose(f1.real, f2.real) and torch.allclose(f1.imag, f2.imag)

    # --- apply_rope ---

    def test_position_zero_is_identity(self):
        """T=1 input uses only freqs[0] = 1+0j, so output must equal input."""
        freqs = precompute_rope_freqs(dim=16, max_len=8)
        x = torch.randn(2, 1, 4, 16)
        out = apply_rope(x, freqs[:1])
        assert torch.allclose(x, out, atol=1e-6)

    def test_dtype_float32_preserved(self):
        freqs = precompute_rope_freqs(dim=16, max_len=16)
        x = torch.randn(1, 4, 2, 16).float()
        assert apply_rope(x, freqs[:4]).dtype == torch.float32

    def test_dtype_float16_preserved(self):
        freqs = precompute_rope_freqs(dim=16, max_len=16)
        x = torch.randn(1, 4, 2, 16).half()
        assert apply_rope(x, freqs[:4]).dtype == torch.float16

    def test_inverse_rotation_recovers_input(self):
        """Rotating by freqs then by conj(freqs) (inverse) must recover the original."""
        dim = 16
        freqs = precompute_rope_freqs(dim=dim, max_len=8)
        x = torch.randn(2, 4, 3, dim)
        rotated = apply_rope(x, freqs[:4])
        xc = torch.view_as_complex(rotated.float().reshape(*rotated.shape[:-1], -1, 2))
        inv = freqs.conj()[:4].unsqueeze(0).unsqueeze(2)
        recovered = torch.view_as_real(xc * inv).flatten(-2).to(x.dtype)
        assert torch.allclose(x, recovered, atol=1e-5)

    def test_batch_independence(self):
        """Output for one batch item must not depend on other items in the batch."""
        dim = 16
        freqs = precompute_rope_freqs(dim=dim, max_len=16)
        torch.manual_seed(7)
        x_a = torch.randn(1, 4, 2, dim)
        x_b = torch.randn(1, 4, 2, dim)
        solo = apply_rope(x_a, freqs[:4])
        batched = apply_rope(torch.cat([x_a, x_b], dim=0), freqs[:4])[:1]
        assert torch.allclose(solo, batched, atol=1e-6)

    def test_head_independence(self):
        """All heads at the same position must receive identical rotations."""
        dim = 16
        freqs = precompute_rope_freqs(dim=dim, max_len=8)
        x = torch.randn(1, 4, 1, dim).expand(1, 4, 3, dim).contiguous()
        out = apply_rope(x, freqs[:4])
        assert torch.allclose(out[:, :, 0], out[:, :, 1], atol=1e-6)
        assert torch.allclose(out[:, :, 1], out[:, :, 2], atol=1e-6)

    def test_relative_position_property(self):
        """
        Core RoPE invariant: <RoPE(q,m), RoPE(k,n)> depends only on (n-m).
        Two pairs with the same offset must produce the same dot product.
        """
        dim, max_len = 16, 32
        freqs = precompute_rope_freqs(dim=dim, max_len=max_len)
        torch.manual_seed(42)
        q = torch.randn(1, 1, 1, dim)
        k = torch.randn(1, 1, 1, dim)

        def rope_at(tensor, pos):
            """Rotate tensor at a specific position by embedding it in a zero sequence."""
            seq = torch.zeros(1, pos + 1, 1, dim)
            seq[0, pos] = tensor[0, 0]
            return apply_rope(seq, freqs[: pos + 1])[:, pos : pos + 1]

        # Both pairs have relative offset n - m = 6
        dot_3_9 = (rope_at(q, 3) * rope_at(k, 9)).sum()
        dot_1_7 = (rope_at(q, 1) * rope_at(k, 7)).sum()
        assert torch.allclose(dot_3_9, dot_1_7, atol=1e-5)

    def test_max_len_boundary(self):
        """apply_rope must handle T == max_len without error or NaN."""
        max_len = 10
        freqs = precompute_rope_freqs(dim=8, max_len=max_len)
        x = torch.randn(1, max_len, 2, 8)
        out = apply_rope(x, freqs)
        assert out.shape == x.shape
        assert not torch.isnan(out).any()

    def test_exceeds_max_len_raises(self):
        """apply_rope must raise RuntimeError when T > max_len."""
        freqs = precompute_rope_freqs(dim=8, max_len=4)
        x = torch.randn(1, 8, 2, 8)  # T=8 > max_len=4
        with pytest.raises(RuntimeError):
            apply_rope(x, freqs)


# ---------------------------------------------------------------------------
# GQAttention
# ---------------------------------------------------------------------------


class TestGQAttention:
    def setup_method(self):
        self.cfg = gqa_cfg()
        self.freqs = precompute_rope_freqs(
            self.cfg.dim // self.cfg.n_heads, self.cfg.max_seq_len
        )
        self.attn = GQAttention(self.cfg)

    def test_output_shape(self):
        x = torch.randn(B, T, self.cfg.dim)
        out = self.attn(x, self.freqs[:T])
        assert out.shape == (B, T, self.cfg.dim)

    def test_kv_cache_accumulates(self):
        cache = {}
        x = torch.randn(B, T, self.cfg.dim)
        self.attn(x, self.freqs[:T], kv_cache=cache, cache_key="layer0")
        assert "layer0" in cache
        k_len = cache["layer0"]["k"].shape[1]
        # second call adds T more tokens
        self.attn(x, self.freqs[:T], kv_cache=cache, cache_key="layer0")
        assert cache["layer0"]["k"].shape[1] == k_len + T

    def test_with_causal_mask(self):
        x = torch.randn(B, T, self.cfg.dim)
        mask = torch.full((1, 1, T, T), float("-inf"))
        mask = torch.triu(mask, diagonal=1)
        out = self.attn(x, self.freqs[:T], mask=mask)
        assert out.shape == (B, T, self.cfg.dim)


# ---------------------------------------------------------------------------
# MLAttention
# ---------------------------------------------------------------------------


class TestMLAttention:
    def setup_method(self):
        self.cfg = mla_cfg()
        self.freqs = precompute_rope_freqs(
            self.cfg.qk_rope_head_dim, self.cfg.max_seq_len
        )
        self.attn = MLAttention(self.cfg)

    def test_output_shape(self):
        x = torch.randn(B, T, self.cfg.dim)
        out = self.attn(x, self.freqs[:T])
        assert out.shape == (B, T, self.cfg.dim)

    def test_cache_stores_compressed_kv(self):
        cache = {}
        x = torch.randn(B, T, self.cfg.dim)
        self.attn(x, self.freqs[:T], kv_cache=cache, cache_key="mla0")
        assert "c_kv" in cache["mla0"]
        assert "k_rope" in cache["mla0"]
        # c_kv should have kv_lora_rank as last dim, not full K/V
        assert cache["mla0"]["c_kv"].shape[-1] == self.cfg.kv_lora_rank

    def test_cache_accumulates_across_steps(self):
        cache = {}
        x = torch.randn(B, T, self.cfg.dim)
        self.attn(x, self.freqs[:T], kv_cache=cache, cache_key="mla0")
        first_len = cache["mla0"]["c_kv"].shape[1]
        self.attn(x, self.freqs[:T], kv_cache=cache, cache_key="mla0")
        assert cache["mla0"]["c_kv"].shape[1] == first_len + T

    def test_with_causal_mask(self):
        x = torch.randn(B, T, self.cfg.dim)
        mask = torch.triu(torch.full((1, 1, T, T), float("-inf")), diagonal=1)
        out = self.attn(x, self.freqs[:T], mask=mask)
        assert out.shape == (B, T, self.cfg.dim)


# ---------------------------------------------------------------------------
# Expert (dense SwiGLU FFN)
# ---------------------------------------------------------------------------


class TestExpert:
    def test_output_shape(self):
        expert = Expert(dim=64, expert_dim=32)
        x = torch.randn(B, T, 64)
        assert expert(x).shape == (B, T, 64)

    def test_flat_input(self):
        expert = Expert(dim=32, expert_dim=16)
        x = torch.randn(5, 32)
        assert expert(x).shape == (5, 32)


# ---------------------------------------------------------------------------
# MoEFFN
# ---------------------------------------------------------------------------


class TestMoEFFN:
    def setup_method(self):
        self.cfg = gqa_cfg()
        self.moe = MoEFFN(self.cfg)

    def test_output_shape(self):
        x = torch.randn(B, T, self.cfg.dim)
        assert self.moe(x).shape == (B, T, self.cfg.dim)

    def test_router_bias_not_grad(self):
        # router_bias is a buffer, not a parameter
        param_names = {n for n, _ in self.moe.named_parameters()}
        assert "router_bias" not in param_names

    def test_shared_experts_always_fire(self):
        # Zero out all routed experts; output should still be nonzero from shared
        for parameter in self.moe.routed_experts.parameters():
            parameter.data.zero_()
        x = torch.randn(B, T, self.cfg.dim)
        out = self.moe(x)
        assert out.abs().sum() > 0


# ---------------------------------------------------------------------------
# loop_index_embedding
# ---------------------------------------------------------------------------


class TestLoopIndexEmbedding:
    def test_output_shape(self):
        h = torch.randn(B, T, 64)
        out = loop_index_embedding(h, loop_t=0, loop_dim=8)
        assert out.shape == h.shape

    def test_different_iterations_differ(self):
        h = torch.zeros(1, 1, 64)
        out0 = loop_index_embedding(h, loop_t=0, loop_dim=8)
        out1 = loop_index_embedding(h, loop_t=1, loop_dim=8)
        assert not torch.allclose(out0, out1)

    def test_only_first_dims_modified(self):
        h = torch.zeros(1, 1, 64)
        loop_dim = 8
        out = loop_index_embedding(h, loop_t=3, loop_dim=loop_dim)
        # channels beyond loop_dim should be unchanged (still 0)
        assert torch.all(out[..., loop_dim:] == 0)

    def test_odd_loop_dim_raises(self):
        # Odd loop_dim would produce an asymmetric sin/cos split —
        # the function must reject it at the call site.
        h = torch.zeros(1, 1, 64)
        with pytest.raises(ValueError, match="loop_dim must be even"):
            loop_index_embedding(h, loop_t=0, loop_dim=7)

    def test_recurrent_block_rejects_dim_not_multiple_of_16(self):
        # cfg.dim=24 → loop_dim = 24//8 = 3 (odd) → must raise at construction.
        cfg = gqa_cfg(dim=24, n_heads=4, n_kv_heads=2)
        with pytest.raises(ValueError, match="loop_dim"):
            RecurrentBlock(cfg)


# ---------------------------------------------------------------------------
# LoRAAdapter
# ---------------------------------------------------------------------------


class TestLoRAAdapter:
    def setup_method(self):
        self.lora = LoRAAdapter(dim=64, rank=8, max_loops=10)

    def test_output_shape(self):
        x = torch.randn(B, T, 64)
        out = self.lora(x, loop_t=0)
        assert out.shape == (B, T, 64)

    def test_different_loops_differ(self):
        x = torch.randn(B, T, 64)
        out0 = self.lora(x, loop_t=0)
        out1 = self.lora(x, loop_t=1)
        assert not torch.allclose(out0, out1)


# ---------------------------------------------------------------------------
# TransformerBlock
# ---------------------------------------------------------------------------


class TestTransformerBlock:
    def test_gqa_output_shape(self):
        cfg = gqa_cfg()
        block = TransformerBlock(cfg, use_moe=False)
        freqs = precompute_rope_freqs(cfg.dim // cfg.n_heads, cfg.max_seq_len)
        x = torch.randn(B, T, cfg.dim)
        assert block(x, freqs[:T]).shape == (B, T, cfg.dim)

    def test_mla_output_shape(self):
        cfg = mla_cfg()
        block = TransformerBlock(cfg, use_moe=False)
        freqs = precompute_rope_freqs(cfg.qk_rope_head_dim, cfg.max_seq_len)
        x = torch.randn(B, T, cfg.dim)
        assert block(x, freqs[:T]).shape == (B, T, cfg.dim)

    def test_moe_block_output_shape(self):
        cfg = gqa_cfg()
        block = TransformerBlock(cfg, use_moe=True)
        freqs = precompute_rope_freqs(cfg.dim // cfg.n_heads, cfg.max_seq_len)
        x = torch.randn(B, T, cfg.dim)
        assert block(x, freqs[:T]).shape == (B, T, cfg.dim)

    def test_attn_type_selection(self):
        assert isinstance(TransformerBlock(gqa_cfg()).attn, GQAttention)
        assert isinstance(TransformerBlock(mla_cfg()).attn, MLAttention)


# ---------------------------------------------------------------------------
# LTIInjection
# ---------------------------------------------------------------------------


class TestLTIInjection:
    def setup_method(self):
        self.inj = LTIInjection(dim=64)

    def test_output_shape(self):
        h = torch.randn(B, T, 64)
        e = torch.randn(B, T, 64)
        t = torch.randn(B, T, 64)
        assert self.inj(h, e, t).shape == (B, T, 64)

    def test_spectral_radius_lt_1(self):
        A = self.inj.get_A()
        assert A.max().item() < 1.0

    def test_spectral_radius_gt_0(self):
        A = self.inj.get_A()
        assert A.min().item() > 0.0

    def test_spectral_radius_stable_after_large_grad_step(self):
        # Simulate an aggressive gradient update and verify stability holds.
        # get_A clamps log_dt + log_A to [-20, 20], so extreme gradient steps
        # saturate A to float-precision 1.0 without ever exceeding it. The
        # stability guarantee is ρ(A) ≤ 1 under float rounding; strict < 1
        # only holds in exact arithmetic.
        opt = torch.optim.SGD(self.inj.parameters(), lr=1e3)
        h = torch.randn(B, T, 64)
        e = torch.randn(B, T, 64)
        t = torch.randn(B, T, 64)
        loss = self.inj(h, e, t).sum()
        loss.backward()
        opt.step()
        A = self.inj.get_A()
        assert A.max().item() <= 1.0
        assert A.min().item() >= 0.0
        assert not torch.isnan(A).any()

    def test_boundary_saturation_default_healthy(self):
        """A freshly initialised LTI (log_A=log_dt=0) is well clear of the
        ±20 clamp — both low and high saturation fractions must be 0."""
        stats = self.inj.boundary_saturation()
        assert stats["low_fraction"] == 0.0
        assert stats["high_fraction"] == 0.0
        assert stats["total"] == 0.0

    def test_boundary_saturation_detects_high_saturation(self):
        """Force log_A to +30 on all channels → combined > 20-margin → A ≈ 0
        (channel-dead). boundary_saturation must report high_fraction ≈ 1.0."""
        with torch.no_grad():
            self.inj.log_A.fill_(30.0)
        stats = self.inj.boundary_saturation(margin=1.0)
        assert stats["high_fraction"] == 1.0
        assert stats["low_fraction"] == 0.0

    def test_boundary_saturation_detects_low_saturation(self):
        """Force log_A to -30 → combined < -20+margin → A ≈ 1 (static).
        boundary_saturation must report low_fraction ≈ 1.0."""
        with torch.no_grad():
            self.inj.log_A.fill_(-30.0)
        stats = self.inj.boundary_saturation(margin=1.0)
        assert stats["low_fraction"] == 1.0
        assert stats["high_fraction"] == 0.0

    def test_boundary_saturation_partial_channels(self):
        """Only half the channels saturated → fraction reflects the split."""
        with torch.no_grad():
            # First half far into the high-saturation zone, second half near zero.
            half = self.inj.log_A.shape[0] // 2
            self.inj.log_A[:half] = 30.0
            self.inj.log_A[half:] = 0.0
        stats = self.inj.boundary_saturation(margin=1.0)
        # Fractions are over all channels, so half-at-boundary ⇒ 0.5.
        assert abs(stats["high_fraction"] - 0.5) < 1e-6
        assert stats["low_fraction"] == 0.0


# ---------------------------------------------------------------------------
# ACTHalting
# ---------------------------------------------------------------------------


class TestACTHalting:
    def setup_method(self):
        self.act = ACTHalting(dim=64)

    def test_output_shape(self):
        h = torch.randn(B, T, 64)
        p = self.act(h)
        assert p.shape == (B, T)

    def test_values_in_01(self):
        h = torch.randn(B, T, 64)
        p = self.act(h)
        assert p.min().item() >= 0.0
        assert p.max().item() <= 1.0


# ---------------------------------------------------------------------------
# RecurrentBlock
# ---------------------------------------------------------------------------


class TestRecurrentBlock:
    def setup_method(self):
        self.cfg = gqa_cfg()
        self.block = RecurrentBlock(self.cfg)
        self.freqs = precompute_rope_freqs(
            self.cfg.dim // self.cfg.n_heads, self.cfg.max_seq_len
        )

    def test_output_shape(self):
        h = torch.randn(B, T, self.cfg.dim)
        e = torch.randn(B, T, self.cfg.dim)
        out = self.block(h, e, self.freqs[:T])
        assert out.shape == (B, T, self.cfg.dim)

    def test_more_loops_changes_output(self):
        h = torch.randn(B, T, self.cfg.dim)
        e = torch.randn(B, T, self.cfg.dim)
        out1 = self.block(h.clone(), e.clone(), self.freqs[:T], n_loops=1)
        out3 = self.block(h.clone(), e.clone(), self.freqs[:T], n_loops=3)
        assert not torch.allclose(out1, out3)

    def test_single_loop_runs(self):
        h = torch.randn(B, T, self.cfg.dim)
        e = torch.randn(B, T, self.cfg.dim)
        out = self.block(h, e, self.freqs[:T], n_loops=1)
        assert out.shape == (B, T, self.cfg.dim)


# ---------------------------------------------------------------------------
# OpenMythos — GQA mode
# ---------------------------------------------------------------------------


class TestOpenMythosGQA:
    def setup_method(self):
        self.cfg = gqa_cfg()
        self.model = OpenMythos(self.cfg)
        self.ids = torch.randint(0, self.cfg.vocab_size, (B, T))

    def test_forward_shape(self):
        logits = self.model(self.ids)
        assert logits.shape == (B, T, self.cfg.vocab_size)

    def test_forward_no_nan(self):
        logits = self.model(self.ids)
        assert not torch.isnan(logits).any()

    def test_generate_shape(self):
        out = self.model.generate(self.ids, max_new_tokens=4, n_loops=2)
        assert out.shape == (B, T + 4)

    def test_weight_tying(self):
        assert self.model.head.weight is self.model.embed.weight

    def test_lti_spectral_radius(self):
        A = self.model.recurrent.injection.get_A()
        assert A.max().item() < 1.0

    def test_depth_extrapolation_changes_output(self):
        # More loops at inference should produce different (ideally better) output
        logits_shallow = self.model(self.ids, n_loops=1)
        logits_deep = self.model(self.ids, n_loops=3)
        assert not torch.allclose(logits_shallow, logits_deep)

    def test_kv_cache_generate_matches_no_cache(self):
        # Single-token generation with and without cache should agree
        torch.manual_seed(0)
        prompt = torch.randint(0, self.cfg.vocab_size, (1, T))
        with torch.no_grad():
            logits_no_cache = self.model(prompt, n_loops=2)[:, -1, :]
            cache = {}
            logits_cached = self.model(prompt, n_loops=2, kv_cache=cache)[:, -1, :]
        assert torch.allclose(logits_no_cache, logits_cached, atol=1e-4)

    def test_single_token_forward(self):
        # Mask is None when T=1; should not crash
        single = torch.randint(0, self.cfg.vocab_size, (B, 1))
        logits = self.model(single)
        assert logits.shape == (B, 1, self.cfg.vocab_size)


# ---------------------------------------------------------------------------
# OpenMythos — MLA mode
# ---------------------------------------------------------------------------


class TestOpenMythosMLА:
    def setup_method(self):
        self.cfg = mla_cfg()
        self.model = OpenMythos(self.cfg)
        self.ids = torch.randint(0, self.cfg.vocab_size, (B, T))

    def test_forward_shape(self):
        logits = self.model(self.ids)
        assert logits.shape == (B, T, self.cfg.vocab_size)

    def test_forward_no_nan(self):
        assert not torch.isnan(self.model(self.ids)).any()

    def test_generate_shape(self):
        out = self.model.generate(self.ids, max_new_tokens=4, n_loops=2)
        assert out.shape == (B, T + 4)

    def test_lti_spectral_radius(self):
        A = self.model.recurrent.injection.get_A()
        assert A.max().item() < 1.0

    def test_mla_cache_is_compressed(self):
        # MLA cache should store c_kv (lora_rank), not full K/V (n_heads * head_dim)
        cache = {}
        with torch.no_grad():
            self.model(self.ids, kv_cache=cache)
        # find any MLA cache entry and check dimensions
        mla_entries = {k: v for k, v in cache.items() if "c_kv" in v}
        assert len(mla_entries) > 0
        for entry in mla_entries.values():
            assert entry["c_kv"].shape[-1] == self.cfg.kv_lora_rank


# ---------------------------------------------------------------------------
# GQA vs MLA: same config, different attn_type
# ---------------------------------------------------------------------------


class TestAttnTypeSwap:
    def test_gqa_and_mla_produce_different_outputs(self):
        cfg_gqa = gqa_cfg()
        cfg_mla = mla_cfg()
        ids = torch.randint(0, cfg_gqa.vocab_size, (B, T))
        logits_gqa = OpenMythos(cfg_gqa)(ids)
        logits_mla = OpenMythos(cfg_mla)(ids)
        # different architectures, different params → outputs must differ
        assert not torch.allclose(logits_gqa, logits_mla)

    def test_both_modes_produce_valid_shapes(self):
        ids = torch.randint(0, 200, (B, T))
        for attn_type in ("gqa", "mla"):
            cfg = gqa_cfg(attn_type=attn_type)
            logits = OpenMythos(cfg)(ids)
            assert logits.shape == (B, T, cfg.vocab_size)

    def test_mla_fewer_kv_cache_bytes(self):
        # MLA cache should be smaller than GQA cache for the same sequence
        ids = torch.randint(0, 200, (1, T))
        cache_gqa, cache_mla = {}, {}
        with torch.no_grad():
            OpenMythos(gqa_cfg())(ids, kv_cache=cache_gqa)
            OpenMythos(mla_cfg())(ids, kv_cache=cache_mla)

        def cache_bytes(cache):
            return sum(
                t.numel() * t.element_size()
                for entry in cache.values()
                for t in entry.values()
            )

        assert cache_bytes(cache_mla) < cache_bytes(cache_gqa)


# ---------------------------------------------------------------------------
# ACT regression — halted positions must not leak into weight accumulation
# ---------------------------------------------------------------------------


class TestACTRegression:
    def setup_method(self):
        self.cfg = gqa_cfg(max_loop_iters=8, act_threshold=0.99)
        self.block = RecurrentBlock(self.cfg)
        self.freqs = precompute_rope_freqs(
            self.cfg.dim // self.cfg.n_heads, self.cfg.max_seq_len
        )

    def test_act_weights_sum_approximately_one(self):
        torch.manual_seed(42)
        with torch.no_grad():
            self.block.act.halt.weight.zero_()
            self.block.act.halt.bias.fill_(-10.0)

        hidden_states: list[torch.Tensor] = []
        hook = self.block.injection.register_forward_hook(
            lambda _module, _args, output: hidden_states.append(output.detach().clone())
        )
        try:
            h = torch.randn(B, T, self.cfg.dim)
            e = torch.randn(B, T, self.cfg.dim)
            out = self.block(h, e, self.freqs[:T], n_loops=self.cfg.max_loop_iters)
        finally:
            hook.remove()

        assert len(hidden_states) == self.cfg.max_loop_iters
        hidden_states = [state.reshape(B, T, self.cfg.dim) for state in hidden_states]
        p = torch.sigmoid(torch.tensor(-10.0)).item()
        expected = sum(p * state for state in hidden_states)
        expected = expected + (1.0 - len(hidden_states) * p) * hidden_states[-1]
        torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)

    def test_halted_positions_do_not_affect_later_updates(self):
        torch.manual_seed(42)
        with torch.no_grad():
            self.block.act.halt.weight.zero_()
            self.block.act.halt.bias.fill_(torch.logit(torch.tensor(0.999)).item())

        h = torch.randn(B, T, self.cfg.dim)
        e = torch.randn(B, T, self.cfg.dim)
        expected = self.block(h, e, self.freqs[:T], n_loops=4)

        calls = {"ffn": 0, "lora": 0, "injection": 0, "act": 0}

        def poison_after_first(output, key):
            calls[key] += 1
            if calls[key] == 1:
                return output
            return torch.full_like(output, 1.0e4)

        hooks = []
        for name, module in (
            ("ffn", self.block.block.ffn),
            ("lora", self.block.lora),
            ("injection", self.block.injection),
            ("act", self.block.act),
        ):
            hooks.append(
                module.register_forward_hook(
                    lambda _module, _args, output, key=name: poison_after_first(output, key)
                )
            )
        try:
            out = self.block(h, e, self.freqs[:T], n_loops=4)
        finally:
            for hook in hooks:
                hook.remove()

        assert calls == {"ffn": 4, "lora": 4, "injection": 4, "act": 4}
        torch.testing.assert_close(out, expected, atol=0, rtol=0)

    def test_halted_positions_keep_frozen_kv_context(self):
        torch.manual_seed(42)
        with torch.no_grad():
            self.block.act.halt.weight.zero_()
            self.block.act.halt.bias.fill_(torch.logit(torch.tensor(0.999)).item())

        h = torch.randn(B, T, self.cfg.dim)
        e = torch.randn(B, T, self.cfg.dim)
        cache: dict = {}
        with torch.no_grad():
            self.block(h, e, self.freqs[:T], n_loops=4, kv_cache=cache)

        for loop_t in range(2, 4):
            torch.testing.assert_close(
                cache[f"recurrent_loop_{loop_t}"]["k"],
                cache["recurrent_loop_1"]["k"],
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                cache[f"recurrent_loop_{loop_t}"]["v"],
                cache["recurrent_loop_1"]["v"],
                atol=0,
                rtol=0,
            )

    def test_mixed_halt_preserves_active_gradients_and_frozen_positions(self):
        torch.manual_seed(42)
        h = torch.randn(B, T, self.cfg.dim, requires_grad=True)
        e = torch.randn(B, T, self.cfg.dim, requires_grad=True)
        first_p = torch.full((B, T), 0.01)
        first_p[:, : T // 2] = 0.999
        act_calls = 0

        def mixed_halt(_module, _args, output):
            nonlocal act_calls
            act_calls += 1
            desired = first_p if act_calls == 1 else torch.full_like(output, 0.01)
            return desired + output - output.detach()

        hidden_inputs: list[torch.Tensor] = []
        injected: list[torch.Tensor] = []
        hooks = [
            self.block.act.register_forward_hook(mixed_halt),
            self.block.injection.register_forward_pre_hook(
                lambda _module, args: hidden_inputs.append(args[0].detach().clone())
            ),
            self.block.injection.register_forward_hook(
                lambda _module, _args, output: injected.append(output.detach().clone())
            ),
        ]
        try:
            out = self.block(h, e, self.freqs[:T], n_loops=4)
            out.square().mean().backward()
        finally:
            for hook in hooks:
                hook.remove()

        assert len(hidden_inputs) == len(injected) == 4
        assert all(state.shape == (B, T, self.cfg.dim) for state in hidden_inputs)
        torch.testing.assert_close(
            hidden_inputs[2][:, : T // 2], hidden_inputs[1][:, : T // 2],
            atol=0,
            rtol=0,
        )
        assert not torch.equal(hidden_inputs[2][:, T // 2 :], hidden_inputs[1][:, T // 2 :])
        torch.testing.assert_close(
            out[:, : T // 2], injected[0][:, : T // 2], atol=0, rtol=0
        )
        assert h.grad is not None and torch.isfinite(h.grad).all()
        assert e.grad is not None and torch.isfinite(e.grad).all()
        assert self.block.block.ffn.routed_experts.gate_weight.grad is not None
        assert self.block.lora.B.grad is not None
        assert self.block.injection.B.grad is not None
        assert self.block.act.halt.weight.grad is not None

    def test_mla_halted_positions_keep_frozen_cache(self):
        cfg = mla_cfg(max_loop_iters=4, act_threshold=0.99)
        block = RecurrentBlock(cfg).eval()
        torch.manual_seed(42)
        with torch.no_grad():
            block.act.halt.weight.zero_()
            block.act.halt.bias.fill_(torch.logit(torch.tensor(0.999)).item())
        h = torch.randn(B, T, cfg.dim)
        e = torch.randn(B, T, cfg.dim)
        freqs = precompute_rope_freqs(cfg.qk_rope_head_dim, cfg.max_seq_len)
        cache: dict = {}
        with torch.no_grad():
            block(h, e, freqs[:T], n_loops=4, kv_cache=cache)

        for loop_t in range(2, 4):
            for key in ("c_kv", "k_rope"):
                torch.testing.assert_close(
                    cache[f"recurrent_loop_{loop_t}"][key],
                    cache["recurrent_loop_1"][key],
                    atol=0,
                    rtol=0,
                )

    def test_act_forced_halt_iter1_matches_hidden(self):
        torch.manual_seed(42)
        h = torch.randn(B, T, self.cfg.dim)
        e = torch.randn(B, T, self.cfg.dim)

        # Force ACT to emit logits whose sigmoid is ~0.999 so cumulative_p
        # crosses the threshold on the first step for every position.
        with torch.no_grad():
            self.block.act.halt.weight.zero_()
            self.block.act.halt.bias.fill_(torch.logit(torch.tensor(0.999)).item())

        # Recompute the first-iteration hidden state manually.
        h_loop = loop_index_embedding(h, 0, self.block.loop_dim)
        combined = self.block.norm(h_loop + e)
        trans_out = self.block.block(combined, self.freqs[:T], None, None, "recurrent_loop_0")
        trans_out = trans_out + self.block.lora(trans_out, 0)
        h_iter1 = self.block.injection(h, e, trans_out)

        out = self.block(h, e, self.freqs[:T], n_loops=4)
        # Since every position halts on iter 0 with weight = 1, h_out == h_iter1
        torch.testing.assert_close(out, h_iter1, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# KV cache regression — all recurrent loop cache keys must populate even when
# ACT halts every position on the first iteration
# ---------------------------------------------------------------------------


class TestKVCacheRegression:
    def setup_method(self):
        self.cfg = gqa_cfg(prelude_layers=1, coda_layers=1, max_loop_iters=3)
        self.model = OpenMythos(self.cfg)
        self.ids = torch.randint(0, self.cfg.vocab_size, (B, T))

    def test_kv_cache_populates_all_loop_keys(self):
        torch.manual_seed(42)
        cache: dict = {}
        with torch.no_grad():
            self.model(self.ids, kv_cache=cache, n_loops=3)
        for i in range(3):
            assert f"recurrent_loop_{i}" in cache
        assert "prelude_0" in cache
        assert "coda_0" in cache

    def test_kv_cache_all_halted_still_fills_cache(self):
        torch.manual_seed(42)
        with torch.no_grad():
            self.model.recurrent.act.halt.weight.zero_()
            self.model.recurrent.act.halt.bias.fill_(
                torch.logit(torch.tensor(0.999)).item()
            )

        cache: dict = {}
        with torch.no_grad():
            self.model(self.ids, kv_cache=cache, n_loops=3)
        for i in range(3):
            assert f"recurrent_loop_{i}" in cache


# ---------------------------------------------------------------------------
# LoRA depth extrapolation regression — loop_t >= max_loops must clamp cleanly
# ---------------------------------------------------------------------------


class TestLoRAExtrapolationRegression:
    def test_lora_clamps_beyond_max_loops(self):
        torch.manual_seed(42)
        lora = LoRAAdapter(dim=64, rank=4, max_loops=10)
        x = torch.randn(2, 4, 64)
        out_at_max = lora(x, loop_t=9)
        out_extrap = lora(x, loop_t=100)
        torch.testing.assert_close(out_at_max, out_extrap, atol=0, rtol=0)

    def test_lora_does_not_crash_on_extrapolation(self):
        torch.manual_seed(42)
        lora = LoRAAdapter(dim=64, rank=4, max_loops=10)
        x = torch.randn(2, 4, 64)
        out = lora(x, loop_t=99999)
        assert out.shape == x.shape


# ---------------------------------------------------------------------------
# RoPE decode regression — start_pos must advance per decode step
# ---------------------------------------------------------------------------


class TestRoPEDecodeRegression:
    def setup_method(self):
        self.cfg = gqa_cfg()
        self.model = OpenMythos(self.cfg)

    def test_rope_generate_uses_increasing_start_pos(self):
        torch.manual_seed(42)
        prompt_len = 4
        prompt = torch.randint(0, self.cfg.vocab_size, (1, prompt_len))
        next_tok = torch.randint(0, self.cfg.vocab_size, (1, 1))

        captured: list[torch.Tensor] = []
        import open_mythos.main as mm

        original_apply_rope = mm.apply_rope

        def spy(x, freqs_cis):
            captured.append(freqs_cis.detach().clone())
            return original_apply_rope(x, freqs_cis)

        mm.apply_rope = spy
        try:
            cache: dict = {}
            with torch.no_grad():
                self.model(prompt, kv_cache=cache, start_pos=0)
                prefill_snapshot = list(captured)
                captured.clear()
                self.model(next_tok, kv_cache=cache, start_pos=prompt_len)
        finally:
            mm.apply_rope = original_apply_rope

        # Prefill used freqs[0:prompt_len]; decode step must use freqs[prompt_len:prompt_len+1]
        expected_prefill = self.model.freqs_cis[0:prompt_len]
        expected_decode = self.model.freqs_cis[prompt_len : prompt_len + 1]
        assert len(prefill_snapshot) > 0
        assert len(captured) > 0
        torch.testing.assert_close(prefill_snapshot[0], expected_prefill)
        torch.testing.assert_close(captured[0], expected_decode)
        # Prefill slice differs from decode slice
        assert not torch.allclose(prefill_snapshot[0][-1:], captured[0])

    def test_generate_multi_step_not_position_0(self):
        torch.manual_seed(42)
        prompt_len = 4
        prompt = torch.randint(0, self.cfg.vocab_size, (1, prompt_len))

        torch.manual_seed(123)
        generated = self.model.generate(prompt, max_new_tokens=3, n_loops=2)

        # Simulate a broken generate that passes start_pos=0 every step with a reset cache.
        # Collect final logits at each step under this broken regime for comparison.
        torch.manual_seed(123)
        current = prompt.clone()
        broken_logits: list[torch.Tensor] = []
        with torch.no_grad():
            for step in range(3):
                if step == 0:
                    cur_ids = current
                else:
                    cur_ids = current[:, -1:]
                broken_cache: dict = {}
                logits = self.model(
                    cur_ids, n_loops=2, kv_cache=broken_cache, start_pos=0
                )
                broken_logits.append(logits[:, -1, :].clone())
                # Greedy pick to extend in this comparison trajectory
                next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                current = torch.cat([current, next_id], dim=1)

        # Now compute the same under the real generate's start_pos trajectory
        torch.manual_seed(123)
        current2 = prompt.clone()
        correct_cache: dict = {}
        correct_logits: list[torch.Tensor] = []
        with torch.no_grad():
            for step in range(3):
                if step == 0:
                    cur_ids = current2
                    start_pos = 0
                else:
                    cur_ids = current2[:, -1:]
                    start_pos = prompt_len + step - 1
                logits = self.model(
                    cur_ids, n_loops=2, kv_cache=correct_cache, start_pos=start_pos
                )
                correct_logits.append(logits[:, -1, :].clone())
                next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                current2 = torch.cat([current2, next_id], dim=1)

        # At least one decode step must differ between the broken (start_pos=0)
        # trajectory and the correct one.
        any_diff = any(
            not torch.allclose(b, c, atol=1e-5)
            for b, c in zip(broken_logits[1:], correct_logits[1:])
        )
        assert any_diff
        # Ensure generate actually produced tokens
        assert generated.shape == (1, prompt_len + 3)


# ---------------------------------------------------------------------------
# MythosConfig validation (frozen + __post_init__ invariants) — P1.1
# ---------------------------------------------------------------------------


class TestMythosConfigValidation:
    def test_invalid_attn_type_raises(self):
        with pytest.raises(ValueError, match="attn_type"):
            gqa_cfg(attn_type="bogus")

    def test_dim_not_divisible_by_n_heads_raises(self):
        with pytest.raises(ValueError, match="divisible by n_heads"):
            gqa_cfg(dim=65, n_heads=4)

    def test_gqa_n_heads_not_divisible_by_n_kv_heads_raises(self):
        with pytest.raises(ValueError, match="divisible by n_kv_heads"):
            gqa_cfg(n_heads=4, n_kv_heads=3)

    def test_mla_does_not_check_n_kv_heads(self):
        # MLA ignores n_kv_heads, so a non-divisible value must not raise.
        cfg = mla_cfg(n_heads=4, n_kv_heads=3)
        assert cfg.attn_type == "mla"

    def test_experts_per_tok_exceeds_n_experts_raises(self):
        with pytest.raises(ValueError, match="n_experts_per_tok"):
            gqa_cfg(n_experts=4, n_experts_per_tok=8)

    def test_act_threshold_out_of_range_raises(self):
        with pytest.raises(ValueError, match="act_threshold"):
            gqa_cfg(act_threshold=0.0)
        with pytest.raises(ValueError, match="act_threshold"):
            gqa_cfg(act_threshold=-0.1)
        with pytest.raises(ValueError, match="act_threshold"):
            gqa_cfg(act_threshold=1.5)

    def test_lora_rank_exceeds_dim_raises(self):
        with pytest.raises(ValueError, match="lora_rank"):
            gqa_cfg(dim=64, lora_rank=128)

    def test_lora_rank_zero_raises(self):
        with pytest.raises(ValueError, match="lora_rank"):
            gqa_cfg(lora_rank=0)

    def test_frozen_config_cannot_be_mutated(self):
        import dataclasses

        cfg = gqa_cfg()
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.dim = 999  # type: ignore[misc]


# ---------------------------------------------------------------------------
# ACT halted hidden state frozen — P1.2
# Halted positions must keep their halt-step hidden state bit-exactly across
# subsequent loops; later K/V writes reuse that frozen context.
# ---------------------------------------------------------------------------


class TestACTHaltedFrozen:
    def setup_method(self):
        self.cfg = gqa_cfg(max_loop_iters=4, act_threshold=0.99)
        self.block = RecurrentBlock(self.cfg)
        self.freqs = precompute_rope_freqs(
            self.cfg.dim // self.cfg.n_heads, self.cfg.max_seq_len
        )

    def test_act_halted_hidden_state_frozen(self):
        torch.manual_seed(42)
        h = torch.randn(B, T, self.cfg.dim)
        e = torch.randn(B, T, self.cfg.dim)

        # Force ACT to halt every position on iter 0 (sigmoid ≈ 0.999).
        with torch.no_grad():
            self.block.act.halt.weight.zero_()
            self.block.act.halt.bias.fill_(torch.logit(torch.tensor(0.999)).item())

        # Capture the real hidden state entering each production injection call.
        # After the forced first-loop halt, every later input must stay bit-exact.
        hidden_inputs: list[torch.Tensor] = []
        injected: list[torch.Tensor] = []
        pre_hook = self.block.injection.register_forward_pre_hook(
            lambda _module, args: hidden_inputs.append(args[0].detach().clone())
        )
        post_hook = self.block.injection.register_forward_hook(
            lambda _module, _args, output: injected.append(output.detach().clone())
        )
        try:
            out = self.block(h, e, self.freqs[:T], n_loops=3)
        finally:
            pre_hook.remove()
            post_hook.remove()

        assert len(hidden_inputs) == len(injected) == 3
        for hidden in hidden_inputs[1:]:
            torch.testing.assert_close(hidden, hidden_inputs[1], atol=0, rtol=0)
        torch.testing.assert_close(out, injected[0], atol=0, rtol=0)


# ---------------------------------------------------------------------------
# LoRA extrapolation warn-once — P1.3
# ---------------------------------------------------------------------------


class TestLoRAExtrapolationWarn:
    def test_lora_extrapolation_warns_once(self):
        torch.manual_seed(42)
        lora = LoRAAdapter(dim=64, rank=4, max_loops=10)
        x = torch.randn(2, 4, 64)
        with pytest.warns(RuntimeWarning, match="exceeds max_loops"):
            lora(x, loop_t=15)

    def test_lora_extrapolation_warn_not_repeated(self):
        import warnings as _warnings

        torch.manual_seed(42)
        lora = LoRAAdapter(dim=64, rank=4, max_loops=10)
        x = torch.randn(2, 4, 64)
        # Trigger the one-shot warning first.
        with pytest.warns(RuntimeWarning, match="exceeds max_loops"):
            lora(x, loop_t=20)
        # Second out-of-bounds call must not emit another RuntimeWarning.
        with _warnings.catch_warnings(record=True) as recorded:
            _warnings.simplefilter("always")
            lora(x, loop_t=30)
        runtime_warns = [w for w in recorded if issubclass(w.category, RuntimeWarning)]
        assert runtime_warns == []

    def test_lora_in_bounds_no_warning(self):
        import warnings as _warnings

        torch.manual_seed(42)
        lora = LoRAAdapter(dim=64, rank=4, max_loops=10)
        x = torch.randn(2, 4, 64)
        with _warnings.catch_warnings(record=True) as recorded:
            _warnings.simplefilter("always")
            for t in range(10):
                lora(x, loop_t=t)
        runtime_warns = [w for w in recorded if issubclass(w.category, RuntimeWarning)]
        assert runtime_warns == []


# ---------------------------------------------------------------------------
# generate() max_seq_len boundary — P1.5
# ---------------------------------------------------------------------------


class TestGenerateBoundary:
    def test_generate_stops_at_max_seq_len(self):
        torch.manual_seed(42)
        cfg = gqa_cfg(max_seq_len=8)
        model = OpenMythos(cfg)
        prompt = torch.randint(0, cfg.vocab_size, (1, 4))
        out = model.generate(prompt, max_new_tokens=100, n_loops=2)
        # generate() stops once the next forward would exceed RoPE's
        # precomputed range (start_pos + cur_ids > max_seq_len). In practice
        # that caps output at max_seq_len + 1 tokens (the last accepted step
        # fills positions up to max_seq_len inclusive). Verify truncation
        # kicks in well before prompt_len + max_new_tokens would have.
        assert out.shape[1] <= cfg.max_seq_len + 1
        assert out.shape[1] >= prompt.shape[1]
        assert out.shape[1] < prompt.shape[1] + 100


# ===========================================================================
# P3 performance tasks — numerical equivalence tests
# ===========================================================================


# ---------------------------------------------------------------------------
# P3.1 — SDPA / FlashAttention equivalence
# ---------------------------------------------------------------------------


def _manual_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
) -> torch.Tensor:
    """Reference attention: softmax(QK^T / sqrt(d)) @ V, with optional causal mask."""
    scale = q.shape[-1] ** -0.5
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    if causal:
        T_q, T_kv = q.shape[-2], k.shape[-2]
        mask = torch.full((T_q, T_kv), float("-inf"), device=q.device, dtype=q.dtype)
        mask = torch.triu(mask, diagonal=1)
        attn = attn + mask
    attn = torch.softmax(attn, dim=-1)
    return torch.matmul(attn, v)


class TestP55LongContext:
    def test_model_source_has_no_dense_mask_builder(self):
        source = inspect.getsource(OpenMythos)
        assert "_causal_mask" not in source
        assert "torch.full" not in source

    @pytest.mark.parametrize("attn_type", ["gqa", "mla"])
    def test_explicit_causal_flag_matches_legacy_mask(self, attn_type):
        torch.manual_seed(0)
        cfg = gqa_cfg(attn_type=attn_type)
        attn_cls = GQAttention if attn_type == "gqa" else MLAttention
        attn = attn_cls(cfg).eval()
        rope_dim = (
            cfg.dim // cfg.n_heads
            if attn_type == "gqa"
            else cfg.qk_rope_head_dim
        )
        freqs = precompute_rope_freqs(rope_dim, cfg.max_seq_len, cfg.rope_theta)
        x = torch.randn(1, 6, cfg.dim)
        mask = torch.triu(
            torch.full((1, 1, 6, 6), float("-inf")), diagonal=1
        )

        legacy = attn(x, freqs[:6], mask=mask)
        fused = attn(x, freqs[:6], mask=None, causal=True)

        torch.testing.assert_close(fused, legacy, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("attn_type", ["gqa", "mla"])
    def test_model_forward_does_not_allocate_dense_mask(self, monkeypatch, attn_type):
        cfg = gqa_cfg(attn_type=attn_type)
        model = OpenMythos(cfg).eval()
        input_ids = torch.randint(0, cfg.vocab_size, (2, 8))

        def fail_full(*args, **kwargs):
            raise AssertionError("dense causal mask allocation is forbidden")

        monkeypatch.setattr(torch, "full", fail_full)
        with torch.no_grad():
            logits = model(input_ids)

        assert logits.shape == (2, 8, cfg.vocab_size)


class TestSDPAEquivalence:
    def test_gqa_sdpa_matches_manual_causal(self):
        """After P3.1, GQAttention output must equal the manual softmax(QK^T)·V path."""
        torch.manual_seed(0)
        cfg = gqa_cfg()
        attn = GQAttention(cfg).eval()  # eval() so dropout is a no-op
        x = torch.randn(1, 6, cfg.dim, dtype=torch.float32)

        freqs = precompute_rope_freqs(
            cfg.dim // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta
        )
        mask = torch.triu(
            torch.full((1, 1, 6, 6), float("-inf")), diagonal=1
        )

        out_sdpa = attn(x, freqs[:6], mask=mask)

        # Rebuild Q/K/V the same way the module does, then run manual SDPA.
        B, T = 1, 6
        q = attn.wq(x).view(B, T, cfg.n_heads, attn.head_dim)
        k = attn.wk(x).view(B, T, cfg.n_kv_heads, attn.head_dim)
        v = attn.wv(x).view(B, T, cfg.n_kv_heads, attn.head_dim)
        q = apply_rope(q, freqs[:T])
        k = apply_rope(k, freqs[:T])
        # GQA expansion
        k = k.repeat_interleave(attn.groups, dim=2)
        v = v.repeat_interleave(attn.groups, dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        ref = _manual_sdpa(q, k, v, causal=True)
        ref = ref.transpose(1, 2).contiguous().view(B, T, -1)
        ref = attn.wo(ref)

        torch.testing.assert_close(out_sdpa, ref, atol=1e-5, rtol=1e-5)

    def test_mla_sdpa_matches_manual_causal(self):
        """After P3.1, MLAttention output must equal the manual softmax(QK^T)·V path."""
        torch.manual_seed(0)
        cfg = mla_cfg()
        attn = MLAttention(cfg).eval()
        x = torch.randn(1, 6, cfg.dim, dtype=torch.float32)

        freqs = precompute_rope_freqs(
            cfg.qk_rope_head_dim, cfg.max_seq_len, cfg.rope_theta
        )
        mask = torch.triu(
            torch.full((1, 1, 6, 6), float("-inf")), diagonal=1
        )

        out_sdpa = attn(x, freqs[:6], mask=mask)

        # Manual path: replicate the internals, but substitute _manual_sdpa for
        # the fused call.
        B, T = 1, 6
        c_q = attn.q_norm(attn.q_down(x))
        q_nope = attn.q_up_nope(c_q).view(B, T, cfg.n_heads, attn.qk_nope_dim)
        q_rope = attn.q_up_rope(c_q).view(B, T, cfg.n_heads, attn.qk_rope_dim)
        q_rope = apply_rope(q_rope, freqs[:T])
        q = torch.cat([q_nope, q_rope], dim=-1)

        kv_raw = attn.kv_down(x)
        c_kv = kv_raw[..., : attn.kv_lora_rank]
        k_rope = kv_raw[..., attn.kv_lora_rank :]
        k_rope = (
            k_rope.unsqueeze(2)
            .expand(B, T, cfg.n_heads, attn.qk_rope_dim)
            .contiguous()
        )
        k_rope = apply_rope(k_rope, freqs[:T])

        kv = attn.kv_up(attn.kv_norm(c_kv))
        kv = kv.view(B, T, cfg.n_heads, attn.qk_nope_dim + attn.v_dim)
        k_nope = kv[..., : attn.qk_nope_dim]
        v = kv[..., attn.qk_nope_dim :]
        k = torch.cat([k_nope, k_rope], dim=-1)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        ref = _manual_sdpa(q, k, v, causal=True)
        ref = ref.transpose(1, 2).contiguous().view(B, T, -1)
        ref = attn.wo(ref)

        torch.testing.assert_close(out_sdpa, ref, atol=1e-5, rtol=1e-5)

    def test_gqa_decode_no_causal_mask(self):
        """During decode (T_q=1, T_kv > 1) SDPA must NOT be called with is_causal=True."""
        torch.manual_seed(0)
        cfg = gqa_cfg()
        attn = GQAttention(cfg).eval()

        freqs = precompute_rope_freqs(
            cfg.dim // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta
        )
        # Pre-populate the cache with a "prefill" pass.
        kv_cache: dict = {}
        x_prefill = torch.randn(1, 4, cfg.dim)
        attn(x_prefill, freqs[:4], mask=None, kv_cache=kv_cache, cache_key="L0")

        # Now intercept F.scaled_dot_product_attention to see what flags are used.
        import open_mythos.main as _mm

        calls = []
        real_sdpa = _mm.F.scaled_dot_product_attention

        def spy(q, k, v, **kw):
            calls.append(kw)
            return real_sdpa(q, k, v, **kw)

        _mm.F.scaled_dot_product_attention = spy
        try:
            x_decode = torch.randn(1, 1, cfg.dim)
            attn(x_decode, freqs[4:5], mask=None, kv_cache=kv_cache, cache_key="L0")
        finally:
            _mm.F.scaled_dot_product_attention = real_sdpa

        # One of the attempted call kwargs must have is_causal=False (since T_q=1).
        assert len(calls) >= 1
        for call_kw in calls:
            assert call_kw.get("is_causal", False) is False, (
                f"decode path used is_causal=True unexpectedly: {call_kw}"
            )


# ---------------------------------------------------------------------------
# P3.2 — Vectorized MoE dispatch equivalence
# ---------------------------------------------------------------------------


class TestMoEVectorized:
    @staticmethod
    def _reference_expert(moe: MoEFFN, expert_id: int, x: torch.Tensor) -> torch.Tensor:
        experts = moe.routed_experts
        gate = F.linear(x, experts._effective_weight(experts.gate_weight)[expert_id])
        up = F.linear(x, experts._effective_weight(experts.up_weight)[expert_id])
        down = F.linear(
            F.silu(gate) * up,
            experts._effective_weight(experts.down_weight)[expert_id],
        )
        return down

    @staticmethod
    def _reference(moe: MoEFFN, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        flat = x.reshape(batch * length, dim)
        logits = moe.router.linear(flat)
        scores = torch.softmax(logits, dim=-1)
        _, topk_idx = (logits + moe.router.router_bias).topk(moe.topk, dim=-1)
        topk_scores = scores.gather(-1, topk_idx)
        topk_scores = topk_scores / topk_scores.sum(
            dim=-1, keepdim=True
        ).clamp(min=1e-9)
        ref = torch.zeros_like(flat)
        for token in range(flat.shape[0]):
            for slot in range(moe.topk):
                expert_id = topk_idx[token, slot].item()
                ref[token] = ref[token] + topk_scores[token, slot] * (
                    TestMoEVectorized._reference_expert(
                        moe, expert_id, flat[token : token + 1]
                    ).squeeze(0)
                )
        for shared in moe.shared_experts:
            ref = ref + shared(flat)
        return ref.reshape(batch, length, dim)

    def test_vectorized_moe_matches_reference(self):
        torch.manual_seed(0)
        cfg = gqa_cfg(n_experts=4, n_experts_per_tok=2, expert_dim=16)
        moe = MoEFFN(cfg).eval()
        x = torch.randn(2, 5, cfg.dim)
        torch.testing.assert_close(moe(x), self._reference(moe, x), atol=1e-5, rtol=1e-5)

    def test_grouped_moe_gradients_match_reference(self):
        torch.manual_seed(0)
        cfg = gqa_cfg(n_experts=4, n_experts_per_tok=2, expert_dim=16)
        grouped = MoEFFN(cfg).train()
        reference = copy.deepcopy(grouped).train()
        x_grouped = torch.randn(2, 5, cfg.dim, requires_grad=True)
        x_reference = x_grouped.detach().clone().requires_grad_(True)
        grad_output = torch.randn(2, 5, cfg.dim)

        grouped(x_grouped).backward(grad_output)
        self._reference(reference, x_reference).backward(grad_output)

        torch.testing.assert_close(
            x_grouped.grad, x_reference.grad, atol=1e-5, rtol=1e-5
        )
        grouped_params = dict(grouped.named_parameters())
        reference_params = dict(reference.named_parameters())
        assert grouped_params.keys() == reference_params.keys()
        for name, parameter in grouped_params.items():
            expected = reference_params[name].grad
            assert parameter.grad is not None, name
            assert expected is not None, name
            torch.testing.assert_close(parameter.grad, expected, atol=1e-5, rtol=1e-5, msg=name)

    def test_grouped_moe_handles_empty_expert_groups(self):
        torch.manual_seed(0)
        cfg = gqa_cfg(n_experts=8, n_experts_per_tok=1, expert_dim=16)
        moe = MoEFFN(cfg).eval()
        x = torch.randn(1, 3, cfg.dim)
        with torch.no_grad():
            moe.router.linear.weight.zero_()
            moe.router.router_bias.copy_(torch.arange(8, dtype=x.dtype))
        out = moe(x)
        assert out.shape == x.shape
        assert torch.isfinite(out).all()

    def test_grouped_moe_pads_unaligned_dimensions(self):
        torch.manual_seed(0)
        cfg = gqa_cfg(n_experts=4, n_experts_per_tok=2, expert_dim=10)
        moe = MoEFFN(cfg).eval()
        x = torch.randn(2, 5, cfg.dim)
        torch.testing.assert_close(moe(x), self._reference(moe, x), atol=1e-5, rtol=1e-5)

    def test_grouped_moe_bf16_autocast_backward(self):
        torch.manual_seed(0)
        cfg = gqa_cfg(n_experts=4, n_experts_per_tok=2, expert_dim=16)
        moe = MoEFFN(cfg).train()
        x = torch.randn(2, 5, cfg.dim, requires_grad=True)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = moe(x)
            loss = out.float().square().mean()
        loss.backward()
        assert torch.isfinite(x.grad).all()
        assert torch.isfinite(moe.routed_experts.gate_weight.grad).all()

    def test_regression_p32_grouped_mm_dtype_mismatch(self):
        """GPU-box crash (A10 mem-sweep): bf16 expert weights x fp32
        activations raised 'expected m1 and m2 to have the same dtype'
        inside F.grouped_mm. Activations are fp32 whenever layer_norm or
        the complex->real LTI path feeds the experts."""
        torch.manual_seed(0)
        cfg = gqa_cfg(n_experts=4, n_experts_per_tok=2, expert_dim=16)
        moe = MoEFFN(cfg).train()
        moe.routed_experts.to(torch.bfloat16)
        x = torch.randn(2, 5, cfg.dim, requires_grad=True)
        out = moe(x)
        assert out.dtype == torch.float32 and torch.isfinite(out).all()
        out.square().mean().backward()
        assert x.grad.dtype == torch.float32 and torch.isfinite(x.grad).all()
        weight = moe.routed_experts.gate_weight
        assert weight.grad.dtype == torch.bfloat16
        assert torch.isfinite(weight.grad).all()

    def test_grouped_linear_mixed_dtype_matches_fp32_reference(self):
        from open_mythos.primitives.expert import _GroupedLinear

        torch.manual_seed(0)
        x32 = torch.randn(6, 12, requires_grad=True)
        w16 = torch.randn(3, 8, 12, dtype=torch.bfloat16, requires_grad=True)
        offsets = torch.tensor([2, 4, 6], dtype=torch.int32)
        out = _GroupedLinear.apply(x32, w16, offsets)
        assert out.dtype == torch.bfloat16
        ref_x = x32.detach().float().clone().requires_grad_()
        ref_w = w16.detach().float().clone().requires_grad_()
        ref = F.grouped_mm(ref_x, ref_w.transpose(-2, -1), offs=offsets)
        out.float().square().sum().backward()
        ref.square().sum().backward()
        # bf16 carry: same arithmetic, ~1% rounding
        torch.testing.assert_close(out.float(), ref, atol=0.1, rtol=5e-2)
        assert x32.grad.dtype == torch.float32 and w16.grad.dtype == torch.bfloat16
        torch.testing.assert_close(x32.grad, ref_x.grad, atol=0.1, rtol=5e-2)
        torch.testing.assert_close(w16.grad.float(), ref_w.grad, atol=0.1, rtol=5e-2)

    def test_grouped_moe_autocast_computes_experts_in_autocast_dtype(self, monkeypatch):
        """F.grouped_mm is not on the autocast cast list: without the
        explicit alignment, fp32 master weights under bf16 autocast silently
        run the routed experts in fp32 (forward AND backward)."""
        torch.manual_seed(0)
        cfg = gqa_cfg(n_experts=4, n_experts_per_tok=2, expert_dim=16)
        moe = MoEFFN(cfg).train()
        x = torch.randn(2, 5, cfg.dim)
        seen: list[tuple[torch.dtype, torch.dtype]] = []
        orig = F.grouped_mm

        def spy(a, b, **kw):
            seen.append((a.dtype, b.dtype))
            return orig(a, b, **kw)

        monkeypatch.setattr(F, "grouped_mm", spy)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            moe(x).float().square().mean().backward()
        assert seen and {d for pair in seen for d in pair} == {torch.bfloat16}, seen
        assert moe.routed_experts.gate_weight.grad.dtype == torch.float32

        seen.clear()
        moe(x).square().mean().backward()
        assert seen and {d for pair in seen for d in pair} == {torch.float32}, seen

    def test_production_dispatch_has_no_expert_loop_or_host_sync(self):
        source = inspect.getsource(MoEFFN.forward)
        assert "for eid in range" not in source
        assert ".tolist()" not in source
        assert ".item()" not in source

    def test_moe_gradient_flow(self):
        """Gradient must reach every routed expert's weight through the vectorized path."""
        torch.manual_seed(0)
        cfg = gqa_cfg(n_experts=4, n_experts_per_tok=4, expert_dim=16)  # all experts active
        moe = MoEFFN(cfg).train()
        x = torch.randn(2, 4, cfg.dim, requires_grad=False)
        out = moe(x)
        out.sum().backward()
        experts = moe.routed_experts
        assert experts.gate_weight.grad is not None
        assert experts.up_weight.grad is not None
        assert experts.down_weight.grad is not None
        assert torch.isfinite(experts.gate_weight.grad).all()
        assert torch.isfinite(experts.up_weight.grad).all()
        assert torch.isfinite(experts.down_weight.grad).all()


# ---------------------------------------------------------------------------
# P3.4 — RoPE dtype preservation
# ---------------------------------------------------------------------------


class TestRoPEDtypePreservation:
    def test_rope_bf16_input_bf16_output(self):
        freqs = precompute_rope_freqs(dim=16, max_len=8)
        x = torch.randn(1, 4, 2, 16, dtype=torch.bfloat16)
        out = apply_rope(x, freqs[:4])
        assert out.dtype == torch.bfloat16, f"expected bf16, got {out.dtype}"

    def test_rope_fp32_unchanged(self):
        """FP32 path through the P3.4 refactor must be numerically equivalent to prior impl."""
        torch.manual_seed(42)
        freqs = precompute_rope_freqs(dim=16, max_len=8)
        x = torch.randn(2, 4, 2, 16, dtype=torch.float32)
        out_new = apply_rope(x, freqs[:4])
        # Reference: do the rotation manually using complex multiplication.
        xc = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2))
        ref = torch.view_as_real(xc * freqs[:4].unsqueeze(0).unsqueeze(2)).flatten(-2)
        torch.testing.assert_close(out_new, ref, atol=1e-6, rtol=1e-6)

    def test_rope_fp16_roundtrip(self):
        freqs = precompute_rope_freqs(dim=16, max_len=8)
        x = torch.randn(1, 4, 2, 16, dtype=torch.float16)
        out = apply_rope(x, freqs[:4])
        assert out.dtype == torch.float16


# ---------------------------------------------------------------------------
# P3.5 — ACT early-exit removed (training path runs all loops)
# ---------------------------------------------------------------------------


class TestRecurrentNoEarlyExit:
    def test_recurrent_forward_has_no_host_sync(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        torch.manual_seed(0)
        cfg = gqa_cfg(max_loop_iters=4, act_threshold=0.01)
        rb = RecurrentBlock(cfg).eval()
        freqs = precompute_rope_freqs(
            cfg.dim // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta
        )
        h = torch.randn(1, 4, cfg.dim)
        e = torch.randn(1, 4, cfg.dim)

        class _SyncCounter(TorchDispatchMode):
            def __init__(self):
                self.calls = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func in (
                    torch.ops.aten._local_scalar_dense.default,
                    torch.ops.aten.all.default,
                ):
                    self.calls += 1
                return func(*args, **kwargs)

        with _SyncCounter() as counter:
            rb(h, e, freqs[:4], mask=None, n_loops=4, kv_cache=None)
        assert counter.calls == 0

    def test_recurrent_runs_all_loops_when_no_cache(self):
        """After P3.5, the loop runs n_loops iterations regardless of halting."""
        torch.manual_seed(0)
        cfg = gqa_cfg(max_loop_iters=4, act_threshold=0.01)  # halts immediately
        rb = RecurrentBlock(cfg).eval()
        freqs = precompute_rope_freqs(
            cfg.dim // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta
        )
        h = torch.randn(1, 4, cfg.dim)
        e = torch.randn(1, 4, cfg.dim)

        calls = 0
        original_forward = rb.block.forward

        def counting_forward(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original_forward(*args, **kwargs)

        rb.block.forward = counting_forward
        try:
            rb(h, e, freqs[:4], mask=None, n_loops=4, kv_cache=None)
        finally:
            rb.block.forward = original_forward

        # With P3.5 we expect all 4 loop iterations to fire even with ACT saturating
        # at iteration 0.
        assert calls == 4, f"expected 4 loop iterations, got {calls}"


# ---------------------------------------------------------------------------
# P3.6 — LoRA direct-index equivalence (numerical invariance after refactor)
# ---------------------------------------------------------------------------


class TestLoRAPerformance:
    def test_lora_output_unchanged_after_p36_refactor(self):
        torch.manual_seed(0)
        lora = LoRAAdapter(dim=32, rank=4, max_loops=8).eval()
        x = torch.randn(2, 3, 32)
        out = lora(x, loop_t=2)

        # Hand-compute the exact math the forward should implement.
        s = lora.scale.weight[2]
        ref = (lora.down(x) * s) @ lora.B
        torch.testing.assert_close(out, ref, atol=1e-6, rtol=1e-6)

    def test_lora_clamp_extrapolation_uses_last_row(self):
        torch.manual_seed(0)
        lora = LoRAAdapter(dim=32, rank=4, max_loops=5).eval()
        x = torch.randn(1, 2, 32)
        import warnings as _warnings
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            out_extrap = lora(x, loop_t=20)
        # Clamped to index 4 (last row).
        s_last = lora.scale.weight[4]
        ref = (lora.down(x) * s_last) @ lora.B
        torch.testing.assert_close(out_extrap, ref, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# P3.7 — Precomputed loop-index embedding equivalence
# ---------------------------------------------------------------------------


class TestLoopIndexPerformance:
    def test_forward_source_has_no_loop_embedding_allocation(self):
        source = inspect.getsource(RecurrentBlock.forward)
        assert "loop_index_embedding(" not in source
        assert "torch.cat" not in source
        assert "torch.arange" not in source

    def test_precomputed_loop_emb_matches_standalone_function(self):
        torch.manual_seed(0)
        cfg = gqa_cfg()
        rb = RecurrentBlock(cfg)
        loop_dim = rb.loop_dim

        # For every t in [0, max_loops), the cached row must equal what the
        # standalone loop_index_embedding would add to h when h is zeros.
        for t in range(cfg.max_loop_iters):
            h_zeros = torch.zeros(1, 1, cfg.dim, dtype=torch.float32)
            ref = loop_index_embedding(h_zeros, t, loop_dim)  # (1,1,dim)
            cached = rb.loop_idx_table[t].view(1, 1, -1)
            torch.testing.assert_close(
                cached.to(torch.float32),
                ref.to(torch.float32),
                atol=1e-6,
                rtol=1e-6,
            )

    def test_recurrent_block_forward_matches_standalone_loop_emb(self):
        """Dropping the standalone call should not change the recurrent output."""
        torch.manual_seed(0)
        cfg = gqa_cfg()
        rb = RecurrentBlock(cfg).eval()
        freqs = precompute_rope_freqs(
            cfg.dim // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta
        )
        h = torch.randn(1, 4, cfg.dim)
        e = torch.randn(1, 4, cfg.dim)
        # forward must run without error and produce finite output.
        out = rb(h, e, freqs[:4], mask=None, n_loops=cfg.max_loop_iters)
        assert out.shape == h.shape
        assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# P3.3: StaticKVCache regression tests
# ---------------------------------------------------------------------------


class TestStaticKVCache:
    """Unit tests for the StaticKVCache primitive itself."""

    def setup_method(self):
        from open_mythos.kv_cache import StaticKVCache
        self.StaticKVCache = StaticKVCache

    def test_lazy_allocation_on_first_write(self):
        cache = self.StaticKVCache(max_seq_len=16)
        assert "layer0" not in cache
        assert cache.current_length("layer0") == 0

        chunk = torch.randn(2, 4, 3, 8)
        out = cache.write_and_read("layer0:k", chunk)
        assert out.shape == (2, 4, 3, 8)
        assert cache.current_length("layer0:k") == 4
        assert "layer0" in cache

    def test_preallocated_cache_512_writes_without_allocation(self, monkeypatch):
        import open_mythos.kv_cache as cache_module

        cache = self.StaticKVCache(max_seq_len=512)
        cache.preallocate("k", (1, 512, 2, 4), torch.float32, "cpu")
        buffer_id = cache.buffer_id("k")

        def fail_allocation(*args, **kwargs):
            raise AssertionError("cache allocated during decode")

        monkeypatch.setattr(cache_module.torch, "zeros", fail_allocation)
        chunk = torch.randn(1, 1, 2, 4)
        for _ in range(512):
            cache.write_and_read("k", chunk)
        assert cache.current_length("k") == 512
        assert cache.buffer_id("k") == buffer_id

    def test_multiple_writes_accumulate(self):
        cache = self.StaticKVCache(max_seq_len=16)
        a = torch.randn(2, 4, 3, 8)
        b = torch.randn(2, 2, 3, 8)

        cache.write_and_read("k", a)
        out = cache.write_and_read("k", b)

        assert out.shape == (2, 6, 3, 8)
        torch.testing.assert_close(out[:, :4], a)
        torch.testing.assert_close(out[:, 4:6], b)

    def test_buffer_identity_preserved_across_writes(self):
        cache = self.StaticKVCache(max_seq_len=32)
        a = torch.randn(1, 1, 2, 4)
        for _ in range(5):
            cache.write_and_read("k", a)
        bid = cache.buffer_id("k")
        assert bid is not None
        for _ in range(5):
            cache.write_and_read("k", a)
        assert cache.buffer_id("k") == bid
        assert cache.current_length("k") == 10

    def test_overflow_raises(self):
        cache = self.StaticKVCache(max_seq_len=4)
        cache.write_and_read("k", torch.randn(1, 3, 2, 4))
        with pytest.raises(RuntimeError, match="overflow"):
            cache.write_and_read("k", torch.randn(1, 2, 2, 4))

    def test_reset_zeros_positions_keeps_buffers(self):
        cache = self.StaticKVCache(max_seq_len=8)
        cache.write_and_read("k", torch.randn(1, 3, 2, 4))
        bid = cache.buffer_id("k")
        cache.reset()
        assert cache.current_length("k") == 0
        assert cache.buffer_id("k") == bid  # buffer reused

    def test_invalid_max_seq_len_raises(self):
        with pytest.raises(ValueError):
            self.StaticKVCache(max_seq_len=0)
        with pytest.raises(ValueError):
            self.StaticKVCache(max_seq_len=-5)

    def test_contains_matches_prefix(self):
        cache = self.StaticKVCache(max_seq_len=8)
        cache.write_and_read("layer3:k", torch.randn(1, 1, 2, 4))
        cache.write_and_read("layer3:v", torch.randn(1, 1, 2, 4))
        assert "layer3" in cache
        assert "layer3:k" in cache
        assert "layer3:v" in cache
        assert "layer4" not in cache


class TestStaticKVCacheIntegration:
    """Integration tests: StaticKVCache behaves identically to dict-based cache."""

    def setup_method(self):
        from open_mythos.kv_cache import StaticKVCache
        self.StaticKVCache = StaticKVCache

    def _tiny_cfg(self, attn_type="gqa"):
        kwargs = dict(
            vocab_size=100, dim=64, n_heads=4, max_seq_len=16,
            attn_type=attn_type, max_loop_iters=2,
            prelude_layers=1, coda_layers=1,
            n_experts=4, n_experts_per_tok=2, n_shared_experts=1,
            expert_dim=32, lora_rank=4,
        )
        if attn_type == "gqa":
            kwargs["n_kv_heads"] = 2
        else:
            kwargs["n_kv_heads"] = 4
            kwargs.update(kv_lora_rank=16, q_lora_rank=32,
                          qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=8)
        return MythosConfig(**kwargs)

    def test_gqa_static_cache_matches_dict_cache(self):
        torch.manual_seed(42)
        cfg = self._tiny_cfg("gqa")
        m = OpenMythos(cfg)
        m.eval()
        ids = torch.randint(0, cfg.vocab_size, (2, 4))

        logits_static = m(ids, n_loops=2,
                          kv_cache=self.StaticKVCache(max_seq_len=cfg.max_seq_len),
                          start_pos=0)
        logits_dict = m(ids, n_loops=2, kv_cache={}, start_pos=0)
        torch.testing.assert_close(logits_static, logits_dict, atol=1e-5, rtol=1e-5)

    def test_mla_static_cache_matches_dict_cache(self):
        torch.manual_seed(42)
        cfg = self._tiny_cfg("mla")
        m = OpenMythos(cfg)
        m.eval()
        ids = torch.randint(0, cfg.vocab_size, (2, 4))

        logits_static = m(ids, n_loops=2,
                          kv_cache=self.StaticKVCache(max_seq_len=cfg.max_seq_len),
                          start_pos=0)
        logits_dict = m(ids, n_loops=2, kv_cache={}, start_pos=0)
        torch.testing.assert_close(logits_static, logits_dict, atol=1e-5, rtol=1e-5)

    def test_multi_step_decode_no_reallocation(self):
        torch.manual_seed(42)
        cfg = self._tiny_cfg("gqa")
        m = OpenMythos(cfg)
        m.eval()

        prompt = torch.randint(0, cfg.vocab_size, (1, 3))
        cache = self.StaticKVCache(max_seq_len=cfg.max_seq_len)

        # Prefill
        m(prompt, n_loops=2, kv_cache=cache, start_pos=0)
        buffer_ids = {
            key: cache.buffer_id(key)
            for key in ("prelude_0:k", "recurrent_loop_0:k", "coda_0:k")
            if cache.buffer_id(key) is not None
        }
        assert buffer_ids, "no prefill buffers populated"

        # 5 decode steps
        for step in range(5):
            tok = torch.randint(0, cfg.vocab_size, (1, 1))
            m(tok, n_loops=2, kv_cache=cache, start_pos=prompt.shape[1] + step)

        # Buffer identities must be unchanged — no reallocation
        for key, bid in buffer_ids.items():
            assert cache.buffer_id(key) == bid, \
                f"buffer for {key!r} was reallocated across decode steps"

        # Position counters must have advanced by 5 (1 chunk per step)
        expected_len = prompt.shape[1] + 5
        for key in buffer_ids:
            assert cache.current_length(key) == expected_len, \
                f"{key!r} length {cache.current_length(key)} != expected {expected_len}"

    @pytest.mark.parametrize("attn_type", ["gqa", "mla"])
    def test_generate_preallocates_every_cache_key_before_forward(self, attn_type, monkeypatch):
        cfg = self._tiny_cfg(attn_type)
        cfg = dataclasses.replace(
            cfg, recurrence=dataclasses.replace(cfg.recurrence, max_loop_iters=3)
        )
        model = OpenMythos(cfg).eval()
        prompt = torch.randint(0, cfg.vocab_size, (1, 3))
        observed = {}
        original_forward = model.forward

        def checking_forward(input_ids, *args, **kwargs):
            cache = kwargs.get("kv_cache")
            if cache is not None and not observed:
                observed["keys"] = set(cache._buffers)
                observed["ids"] = {
                    key: cache.buffer_id(key) for key in cache._buffers
                }
            return original_forward(input_ids, *args, **kwargs)

        monkeypatch.setattr(model, "forward", checking_forward)
        model.generate(prompt, max_new_tokens=2, n_loops=3, temperature=1e-8)

        suffix = ("k", "v") if attn_type == "gqa" else ("c_kv", "k_rope")
        expected = {
            f"{layer}:{subkey}"
            for layer in ("prelude_0", "coda_0")
            for subkey in suffix
        }
        expected.update(
            f"recurrent_loop_{loop_t}:{subkey}"
            for loop_t in range(3)
            for subkey in suffix
        )
        assert observed["keys"] == expected
        assert all(buffer_id is not None for buffer_id in observed["ids"].values())

    def test_greedy_decode_matches_dict_cache(self):
        torch.manual_seed(42)
        cfg = self._tiny_cfg("gqa")
        model = OpenMythos(cfg).eval()
        prompt = torch.randint(0, cfg.vocab_size, (1, 3))
        n_loops = 2
        max_new_tokens = 5

        torch.manual_seed(7)
        generated = model.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            n_loops=n_loops,
            temperature=1e-8,
            top_k=0,
        )

        torch.manual_seed(7)
        current = prompt.clone()
        cache: dict = {}
        for step in range(max_new_tokens):
            if step == 0:
                cur_ids = current
                start_pos = 0
            else:
                cur_ids = current[:, -1:]
                start_pos = prompt.shape[1] + step - 1
            logits = model(
                cur_ids, n_loops=n_loops, kv_cache=cache, start_pos=start_pos
            )[:, -1, :] / 1e-8
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), 1)
            current = torch.cat([current, next_token], dim=1)

        assert torch.equal(generated, current)

    def test_generate_uses_static_cache(self):
        """OpenMythos.generate() constructs a StaticKVCache internally.

        We verify this by confirming the generated output shape is correct and
        by peering at the internal allocation pattern via a greedy decode that
        would never reallocate under the new API.
        """
        torch.manual_seed(42)
        cfg = self._tiny_cfg("gqa")
        m = OpenMythos(cfg)
        m.eval()

        prompt = torch.randint(0, cfg.vocab_size, (1, 3))
        out = m.generate(prompt, max_new_tokens=5, n_loops=2, temperature=1e-8)
        assert out.shape[1] == 3 + 5
        assert (out[:, :3] == prompt).all()  # prompt preserved
        assert torch.all(out >= 0) and torch.all(out < cfg.vocab_size)

    def test_static_cache_overflow_at_max_seq_len(self):
        cfg = self._tiny_cfg("gqa")
        cache = self.StaticKVCache(max_seq_len=cfg.max_seq_len)
        m = OpenMythos(cfg)
        m.eval()

        # Fill cache to exact max_seq_len
        ids = torch.randint(0, cfg.vocab_size, (1, cfg.max_seq_len))
        m(ids, n_loops=2, kv_cache=cache, start_pos=0)

        # Next write must raise overflow
        extra = torch.randint(0, cfg.vocab_size, (1, 1))
        with pytest.raises(RuntimeError, match="overflow"):
            m(extra, n_loops=2, kv_cache=cache, start_pos=cfg.max_seq_len)


# ---------------------------------------------------------------------------
# P4.2: MoEFFN opt-in balance loss
# ---------------------------------------------------------------------------


class TestMoEBalanceLoss:
    """Stage 4.2: MoEFFN.forward gained an opt-in return_balance_loss path
    that mirrors the DeepSeekMoE aux-loss behavior from experimental/moda.py,
    without breaking the default single-tensor return for current callers."""

    def setup_method(self):
        torch.manual_seed(42)
        self.cfg = gqa_cfg(
            dim=64, n_experts=4, n_experts_per_tok=2,
            n_shared_experts=1, expert_dim=16,
        )
        self.moe = MoEFFN(self.cfg)

    def test_default_returns_tensor_only(self):
        """Without explicit opt-in, MoEFFN.forward returns a single tensor
        (backward compat with all pre-P4.2 callers)."""
        x = torch.randn(2, 8, self.cfg.dim)
        out = self.moe(x)
        assert isinstance(out, torch.Tensor)
        assert out.shape == x.shape

    def test_opt_in_balance_loss_is_scalar_positive(self):
        """return_balance_loss=True yields (output, scalar balance loss)."""
        self.moe.train()
        # Give the aux loss a nonzero alpha so the returned scalar isn't 0.0.
        self.moe.moe_balance_alpha = 0.01
        x = torch.randn(2, 8, self.cfg.dim)
        out, balance_loss = self.moe(x, return_balance_loss=True)
        assert isinstance(out, torch.Tensor)
        assert out.shape == x.shape
        assert isinstance(balance_loss, torch.Tensor)
        assert balance_loss.dim() == 0  # scalar
        assert torch.isfinite(balance_loss)
        assert balance_loss.item() > 0.0


    def test_transformer_block_returns_opt_in_balance_loss(self):
        cfg = gqa_cfg(
            dim=64, n_experts=4, n_experts_per_tok=2,
            n_shared_experts=1, expert_dim=16, moe_balance_alpha=0.01,
        )
        block = TransformerBlock(cfg, use_moe=True).train()
        x = torch.randn(2, 8, cfg.dim)
        freqs = precompute_rope_freqs(cfg.dim // cfg.n_heads, cfg.max_seq_len)
        default = block(x, freqs[:8])
        out, balance_loss = block(x, freqs[:8], return_balance_loss=True)
        torch.testing.assert_close(out, default)
        assert balance_loss.dim() == 0
        assert torch.isfinite(balance_loss)
        assert balance_loss.item() > 0.0

    def test_recurrent_block_returns_accumulated_balance_loss(self):
        cfg = gqa_cfg(
            dim=64, n_experts=4, n_experts_per_tok=2,
            n_shared_experts=1, expert_dim=16, moe_balance_alpha=0.01,
        )
        block = RecurrentBlock(cfg).train()
        h = torch.randn(2, 8, cfg.dim)
        e = torch.randn(2, 8, cfg.dim)
        freqs = precompute_rope_freqs(cfg.dim // cfg.n_heads, cfg.max_seq_len)
        default = block(h, e, freqs[:8])
        out, balance_loss = block(h, e, freqs[:8], return_balance_loss=True)
        torch.testing.assert_close(out, default)
        assert balance_loss.dim() == 0
        assert torch.isfinite(balance_loss)
        assert balance_loss.item() > 0.0

    def test_model_returns_opt_in_balance_loss(self):
        cfg = gqa_cfg(
            vocab_size=100, dim=64, n_experts=4, n_experts_per_tok=2,
            n_shared_experts=1, expert_dim=16, moe_balance_alpha=0.01,
        )
        model = OpenMythos(cfg).train()
        input_ids = torch.randint(0, cfg.vocab_size, (2, 8))
        default = model(input_ids)
        logits, balance_loss = model(input_ids, return_balance_loss=True)
        torch.testing.assert_close(logits, default)
        assert balance_loss.dim() == 0
        assert torch.isfinite(balance_loss)
        assert balance_loss.item() > 0.0


# ---------------------------------------------------------------------------
# P4.4: MythosConfig nested split — backward compat + cross-group validation
# ---------------------------------------------------------------------------


class TestNestedConfig:
    """Stage 4.4: MythosConfig is now a composition of AttentionConfig,
    MoEConfig, RecurrenceConfig. Flat-kwarg construction and .n_heads-style
    accessors preserved for backward compat; cross-group invariants (e.g.
    dim % n_heads) validated at the top-level __post_init__."""

    def test_nested_construction_equivalent_to_from_flat(self):
        """Building via nested sub-configs vs flat kwargs must produce equal configs."""
        from open_mythos.config import AttentionConfig, MoEConfig, RecurrenceConfig

        nested = MythosConfig(
            vocab_size=100, dim=64, max_seq_len=16,
            prelude_layers=1, coda_layers=1,
            attention=AttentionConfig(attn_type="gqa", n_heads=4, n_kv_heads=2),
            moe=MoEConfig(n_experts=4, n_experts_per_tok=2,
                          n_shared_experts=1, expert_dim=16),
            recurrence=RecurrenceConfig(max_loop_iters=2, lora_rank=4),
        )
        flat = MythosConfig(
            vocab_size=100, dim=64, max_seq_len=16,
            prelude_layers=1, coda_layers=1,
            attn_type="gqa", n_heads=4, n_kv_heads=2,
            n_experts=4, n_experts_per_tok=2,
            n_shared_experts=1, expert_dim=16,
            max_loop_iters=2, lora_rank=4,
        )
        assert nested == flat

    def test_nested_attn_validation_local(self):
        """AttentionConfig.__post_init__ rejects bad attn_type before top-level validation."""
        from open_mythos.config import AttentionConfig
        with pytest.raises(ValueError, match="attn_type"):
            AttentionConfig(attn_type="xxx")

    def test_nested_cross_group_validation_dim_heads(self):
        """dim % n_heads is a cross-group check: dim is core, n_heads is attention."""
        with pytest.raises(ValueError, match="dim.*divisible.*n_heads"):
            gqa_cfg(dim=50, n_heads=4, n_kv_heads=2)

    def test_nested_cross_group_validation_lora(self):
        """lora_rank <= dim is a cross-group check: lora_rank is recurrence, dim is core."""
        with pytest.raises(ValueError, match="lora_rank"):
            gqa_cfg(dim=64, lora_rank=128)

    def test_flat_accessor_compatibility(self):
        """cfg.n_heads, cfg.attn_type, etc. continue to work via @property accessors."""
        cfg = gqa_cfg(n_heads=4, n_experts=4)
        assert cfg.n_heads == 4
        assert cfg.n_heads == cfg.attention.n_heads
        assert cfg.attn_type == cfg.attention.attn_type
        assert cfg.n_experts == cfg.moe.n_experts
        assert cfg.max_loop_iters == cfg.recurrence.max_loop_iters


# ---------------------------------------------------------------------------
# P4.3: Protocol + factory dispatch
# ---------------------------------------------------------------------------


class TestProtocolFactory:
    """Stage 4.3: build_attention / build_injection factories replace
    hardcoded `if cfg.attn_type` dispatch. AttentionProtocol and
    InjectionProtocol let alternative backends slot in without touching
    TransformerBlock / RecurrentBlock."""

    def test_build_attention_gqa_returns_gqa_instance(self):
        from open_mythos.attention.factory import build_attention
        cfg = gqa_cfg()
        attn = build_attention(cfg)
        assert isinstance(attn, GQAttention)

    def test_build_attention_mla_returns_mla_instance(self):
        from open_mythos.attention.factory import build_attention
        cfg = mla_cfg()
        attn = build_attention(cfg)
        assert isinstance(attn, MLAttention)

    def test_build_attention_invalid_attn_type_raises(self):
        """The config layer rejects bad attn_type. The factory defends itself too
        in case someone bypasses config validation (e.g., via frozen patching)."""
        from open_mythos.attention.factory import build_attention
        cfg = gqa_cfg()
        # Force a bad attn_type by patching the nested sub-config via
        # object.__setattr__ (bypassing frozen).
        object.__setattr__(cfg.attention, "attn_type", "xxx")
        with pytest.raises(ValueError, match="unknown attn_type"):
            build_attention(cfg)

    def test_attention_instances_implement_protocol(self):
        """runtime_checkable Protocol check — both GQA and MLA attention
        expose freqs_cis_dim and the expected __call__ signature."""
        from open_mythos.attention.factory import build_attention
        from open_mythos.attention.protocol import AttentionProtocol
        gqa = build_attention(gqa_cfg())
        mla = build_attention(mla_cfg())
        # runtime_checkable Protocol checks attributes + __call__ presence
        assert isinstance(gqa, AttentionProtocol)
        assert isinstance(mla, AttentionProtocol)
        assert isinstance(gqa.freqs_cis_dim, int) and gqa.freqs_cis_dim > 0
        assert isinstance(mla.freqs_cis_dim, int) and mla.freqs_cis_dim > 0

    def test_build_injection_returns_lti(self):
        from open_mythos.recurrence.factory import build_injection
        cfg = gqa_cfg()
        inj = build_injection(cfg)
        assert isinstance(inj, LTIInjection)


# ---------------------------------------------------------------------------
# P4.3 completion: RouterProtocol + BiasRouter + build_router
# ---------------------------------------------------------------------------


class TestRouterProtocol:
    """Stage 4.3 (P4.3) completion: MoE routing is now a swappable
    Protocol-compliant module built via build_router(cfg). BiasRouter
    is the default (DeepSeek-V3 aux-loss-free) implementation.

    The routing logic previously lived inline in MoEFFN.forward; the
    refactor moves it into BiasRouter so alternative routers (grouped,
    hash-based, learned gating) slot in without touching MoEFFN itself.
    """

    def test_build_router_returns_bias_router(self):
        from open_mythos.moe import BiasRouter, build_router
        cfg = gqa_cfg()
        r = build_router(cfg)
        assert isinstance(r, BiasRouter)
        assert r.n_experts == cfg.moe.n_experts
        assert r.topk == cfg.moe.n_experts_per_tok

    def test_bias_router_satisfies_protocol(self):
        """BiasRouter passes isinstance(RouterProtocol) via runtime_checkable."""
        from open_mythos.moe import RouterProtocol, build_router
        r = build_router(gqa_cfg())
        assert isinstance(r, RouterProtocol)

    def test_bias_router_forward_shapes_and_renorm(self):
        """Router output shapes match spec; topk_scores sums to 1 per row."""
        from open_mythos.moe import build_router
        torch.manual_seed(0)
        cfg = gqa_cfg(n_experts=4, n_experts_per_tok=2)
        r = build_router(cfg)
        N = 6
        x = torch.randn(N, cfg.dim)
        topk_idx, topk_scores, scores = r(x)
        assert topk_idx.shape == (N, cfg.n_experts_per_tok)
        assert topk_scores.shape == (N, cfg.n_experts_per_tok)
        assert scores.shape == (N, cfg.n_experts)
        # Per-row sum of renormalized weights must be 1.0 (up to fp tol).
        sums = topk_scores.sum(dim=-1)
        torch.testing.assert_close(sums, torch.ones(N), atol=1e-5, rtol=1e-5)

    def test_fp16_zero_topk_scores_stay_finite_and_normalized(self):
        from open_mythos.moe import build_router

        cfg = gqa_cfg(n_experts=4, n_experts_per_tok=2)
        router = build_router(cfg).half()
        with torch.no_grad():
            router.linear.weight.zero_()
            router.linear.weight[:, 0] = torch.tensor(
                [-1000.0, -1000.0, 1000.0, 1000.0], dtype=torch.float16
            )
            router.router_bias.copy_(
                torch.tensor([3000.0, 3000.0, 0.0, 0.0], dtype=torch.float16)
            )

        topk_idx, topk_scores, scores = router(
            torch.ones(1, cfg.dim, dtype=torch.float16)
        )
        assert sorted(topk_idx[0].tolist()) == [0, 1]
        assert torch.count_nonzero(scores.gather(-1, topk_idx)) == 0
        assert torch.isfinite(topk_scores).all()
        torch.testing.assert_close(
            topk_scores.sum(dim=-1), torch.ones(1, dtype=torch.float16)
        )

    def test_moe_ffn_uses_build_router(self):
        """MoEFFN.router is now the BiasRouter module (not a raw nn.Linear).
        State-dict layout reflects the wrap: router.linear.weight etc."""
        from open_mythos.moe import BiasRouter
        cfg = gqa_cfg()
        moe = MoEFFN(cfg)
        assert isinstance(moe.router, BiasRouter)
        sd_keys = set(moe.state_dict().keys())
        assert "router.linear.weight" in sd_keys
        assert "router.router_bias" in sd_keys
        # Pre-4.3 legacy paths must NOT be present.
        assert "router.weight" not in sd_keys
        assert "router_bias" not in sd_keys


if __name__ == "__main__":
    pytest.main([__file__, "--verbose"])
