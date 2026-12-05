"""Tests for the whole-model prefill twin (benchmarks/model_twin.py).

The twin is the Stage 3 "baseline" harness: it assembles the pre-optimization
compute paths onto a live model so the whole-model exit gate (>=1.8x forward,
<=60% peak memory) becomes measurable. CPU here covers equivalence, patch
hygiene and payload shape; the GPU run that judges the gate lives in the DSW
runbook. No ratio threshold is asserted -- CPU readings are advisory
(decision 20), the gate is a GPU statement.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from benchmarks import gate_bench, model_twin
from open_mythos.main import MoEFFN, MythosConfig, RecurrentBlock


def gqa_cfg(**overrides) -> MythosConfig:
    """Tiny GQA config (flat-kwargs constructor, same style as gate_bench)."""
    base = dict(
        vocab_size=200, dim=64, n_heads=4, n_kv_heads=2, max_seq_len=32,
        max_loop_iters=3, prelude_layers=1, coda_layers=1, attn_type="gqa",
        n_experts=4, n_shared_experts=1, n_experts_per_tok=2, expert_dim=16,
        act_threshold=0.99, lora_rank=4, dropout=0.0,
    )
    base.update(overrides)
    return MythosConfig(**base)


def mla_cfg(**overrides) -> MythosConfig:
    return gqa_cfg(attn_type="mla", **overrides)


class TestPreOptimizationScope:
    def test_scope_restores_everything(self):
        cfg = gqa_cfg()
        model = gate_bench.OpenMythos(cfg)
        orig_sdpa = F.scaled_dot_product_attention
        orig_moe_forward = MoEFFN.forward
        blocks = [m for m in model.modules() if isinstance(m, RecurrentBlock)]
        assert blocks
        tables = {id(b): b.loop_idx_table for b in blocks}

        with model_twin.pre_optimization(model):
            assert F.scaled_dot_product_attention is model_twin._manual_sdpa
            assert MoEFFN.forward is not orig_moe_forward
            assert all(
                isinstance(b.loop_idx_table, model_twin._DynamicLoopRows)
                for b in blocks
            )

        assert F.scaled_dot_product_attention is orig_sdpa
        assert MoEFFN.forward is orig_moe_forward
        for b in blocks:
            assert isinstance(b.loop_idx_table, torch.Tensor)
            torch.testing.assert_close(b.loop_idx_table, tables[id(b)])

    def test_dynamic_rows_match_recurrent_block_table(self):
        cfg = gqa_cfg()
        model = gate_bench.OpenMythos(cfg)
        block = next(m for m in model.modules() if isinstance(m, RecurrentBlock))
        proxy = model_twin._DynamicLoopRows(block.loop_idx_table, block.loop_dim)
        assert proxy.shape == block.loop_idx_table.shape
        for t in range(cfg.max_loop_iters):
            torch.testing.assert_close(
                proxy[t], block.loop_idx_table[t], rtol=0, atol=1e-7
            )

    def test_manual_sdpa_rejects_dropout(self):
        q = torch.randn(1, 2, 4, 8)
        with pytest.raises(RuntimeError, match="dropout"):
            model_twin._manual_sdpa(q, q, q, dropout_p=0.1)


class TestTwinEquivalence:
    def _run(self, cfg):
        return model_twin.bench_model_twin(
            cfg, 8, warmup=0, repeat=1, device=torch.device("cpu")
        )

    def test_prefill_twin_equivalence_gqa(self):
        out = self._run(gqa_cfg())
        assert out["max_diff"] < gate_bench.EQUIV_TOL
        for key in ("prefill_fwd", "fwd_bwd"):
            assert out[key]["base_ms"] > 0 and out[key]["fast_ms"] > 0
            assert out[key]["ratio"] is not None and out[key]["ratio"] > 0
        assert out["peak_mem_fwd_bwd"]["base_bytes"] is None  # cpu: no claim

    def test_prefill_twin_equivalence_mla(self):
        # 3B is MLA: the twin must cover the config the gate is written against.
        out = self._run(mla_cfg())
        assert out["max_diff"] < gate_bench.EQUIV_TOL

    def test_seq_len_bounds(self):
        cfg = gqa_cfg()
        with pytest.raises(ValueError, match="seq_len"):
            model_twin.bench_model_twin(cfg, 0, warmup=0, repeat=1)
        with pytest.raises(ValueError, match="seq_len"):
            model_twin.bench_model_twin(cfg, cfg.max_seq_len + 1, warmup=0, repeat=1)
