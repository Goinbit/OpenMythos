"""Tests for the DSW-GPU evidence harness (benchmarks/gpu_evidence.py).

The harness collects the GPU-gated evidence that CPU advisory benchmarks
cannot answer (P0.2 scaler CUDA mechanics, P5.3 activation-checkpointing
peak-memory ratio, P5.5 32K feasibility). CUDA-only measurement paths are
exercised on the GPU box via the runbook; CI here covers the pure logic,
the grad-checkpoint plumbing, and the coordinate discipline (decision 20).
"""

from __future__ import annotations

import pytest
import torch

from benchmarks import gate_bench, gpu_evidence


class TestCoords:
    def test_coords_shape_cpu_only(self):
        c = gpu_evidence.coords()
        assert {"torch", "python", "platform", "cpu", "cuda", "gpu_name"} <= set(c)
        if not torch.cuda.is_available():
            assert c["cuda"] is None and c["gpu_name"] is None


class TestLadder:
    def test_build_ladder_orders_seq_then_ckpt(self):
        rows = gpu_evidence.build_ladder([256, 512], ckpt_flags=(False, True))
        assert [(r["seq"], r["ckpt"]) for r in rows] == [
            (256, False), (256, True), (512, False), (512, True),
        ]

    def test_summarize_ratio_and_frontier(self):
        rows = [
            {"seq": 256, "ckpt": False, "peak_bytes": 1000},
            {"seq": 256, "ckpt": True, "peak_bytes": 400},
            {"seq": 512, "ckpt": False, "peak_bytes": "OOM"},
            {"seq": 512, "ckpt": True, "peak_bytes": 800},
            {"seq": 1024, "ckpt": False, "peak_bytes": "OOM"},
            {"seq": 1024, "ckpt": True, "peak_bytes": "OOM"},
        ]
        s = gpu_evidence.summarize_rows(rows)
        assert s["p53_ratio_by_seq"] == {256: 0.4}
        assert s["p53_ref_seq"] == 256  # largest seq where both variants fit
        assert s["p53_ratio_at_ref"] == 0.4
        assert s["p53_pass"] is True  # ratio <= 0.5
        assert s["p55_frontier_ckpt_on"] == 512

    def test_summarize_p53_fail_when_reduction_too_small(self):
        rows = [
            {"seq": 256, "ckpt": False, "peak_bytes": 1000},
            {"seq": 256, "ckpt": True, "peak_bytes": 700},
        ]
        s = gpu_evidence.summarize_rows(rows)
        assert s["p53_pass"] is False


class TestGradCheckpointPlumbing:
    def test_wrap_grad_checkpoint_replaces_and_restores_flag(self):
        from training import trainer as trainer_mod

        cfg = gate_bench.make_cfg(seq_len=8, n_experts=2)
        model = gate_bench.OpenMythos(cfg)
        before = trainer_mod.USE_GRAD_CHECKPOINT
        n = gpu_evidence.wrap_grad_checkpoint(model)
        assert n >= 1  # RecurrentBlock forwards replaced
        assert trainer_mod.USE_GRAD_CHECKPOINT is before  # flag restored

    def test_grad_equiv_ckpt_on_vs_off(self):
        cfg = gate_bench.make_cfg(seq_len=8, n_experts=2)
        diff = gpu_evidence.grad_equiv_diff(cfg, seq_len=8, seed=0)
        assert diff < 1e-5  # recomputation must not change gradients


class TestScalerGuard:
    def test_scaler_smoke_requires_cuda(self):
        if torch.cuda.is_available():
            pytest.skip("CUDA present: mechanics run on the GPU box")
        with pytest.raises(RuntimeError, match="CUDA"):
            gpu_evidence.scaler_smoke(torch.device("cpu"))


class TestGateBenchDeviceThreading:
    def test_bench_attention_accepts_cpu_device(self):
        cfg = gate_bench.make_cfg(seq_len=32, n_experts=2)
        case = gate_bench.bench_attention(
            cfg, warmup=0, repeat=1, device=torch.device("cpu")
        )
        assert case.fast_ms > 0 and case.max_diff < 1e-4

    def test_bench_attention_amp_path(self):
        cfg = gate_bench.make_cfg(seq_len=32, n_experts=2)
        case = gate_bench.bench_attention(
            cfg, warmup=0, repeat=1, device=torch.device("cpu"),
            batch=2, amp_dtype=torch.bfloat16,
        )
        assert case.fast_ms > 0 and case.max_diff < 1e-3

    def test_meta_includes_device_coordinate(self):
        meta = gpu_evidence.payload_meta(device=torch.device("cpu"), preset="mythos_3b")
        assert meta["device"] == "cpu"
        assert meta["preset"] == "mythos_3b"


class TestProductionScalerContract:
    """Pins the ``_make_grad_scaler(device_type, *, enabled)`` call shape.

    The GPU-box crash (bare positional call -> missing keyword-only
    ``enabled``) is exactly what this guards: the CPU guard path never
    reached the factory. Regression name: contract, not behaviour.
    """

    def test_wrapper_passes_device_type_and_enabled(self, monkeypatch):
        captured = {}

        def fake_factory(device_type, *, enabled):
            captured["device_type"] = device_type
            captured["enabled"] = enabled
            return object()

        monkeypatch.setattr(gpu_evidence, "_make_grad_scaler", fake_factory)
        gpu_evidence._production_scaler(torch.device("cuda"), fp16_enabled=True)
        assert captured == {"device_type": "cuda", "enabled": True}

    def test_real_factory_accepts_wrapper_call_shape(self):
        scaler = gpu_evidence._production_scaler(
            torch.device("cpu"), fp16_enabled=False
        )
        assert not scaler.is_enabled()  # cpu -> disabled scaler, no crash


class TestCastRealFloats:
    def test_casts_floats_preserves_complex(self):
        import torch.nn as nn

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.real = nn.Parameter(torch.ones(4, 4))
                self.cplx = nn.Parameter(torch.ones(4, 4, dtype=torch.complex64))

        m = M()
        gpu_evidence.cast_real_floats(m, torch.float16)
        assert m.real.dtype == torch.float16
        assert m.cplx.dtype == torch.complex64  # imaginary part survives
        assert m.cplx.imag.abs().sum() == 0  # untouched values intact


class TestHalfCastModelWithoutPatch:
    """The A10 mem-sweep crash must stay fixed in production, not in a harness
    patch. The former ``dtype_bridge`` monkeypatch on ``F.grouped_mm`` was
    removed with the ``_GroupedLinear`` fix; this pins the unpatched path.

    Source of the fp32 activations on CUDA: autocast's fp32 cast policy covers
    ``pow``/``rsqrt``, so the hand-written RMSNorm's rms term runs in fp32 and
    promotes its output (bf16 x fp32 -> fp32). CPU autocast does not apply
    that policy (verified: pow/rsqrt stay bf16), which is why tiny CPU tests
    never reproduced the crash -- the shim below emulates the CUDA condition.
    """

    def test_bf16_cast_model_autocast_fwd_bwd_runs_unpatched(self, monkeypatch):
        from open_mythos.primitives.norm import RMSNorm

        def cuda_policy_forward(self, x):
            rms = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
            return x * rms * self.weight  # bf16 x fp32 promotes to fp32

        monkeypatch.setattr(RMSNorm, "forward", cuda_policy_forward)

        seq_len = 8
        cfg = gate_bench.make_cfg(seq_len=seq_len, n_experts=2)
        model = gate_bench.OpenMythos(cfg)
        gpu_evidence.cast_real_floats(model, torch.bfloat16)
        ids = torch.randint(0, cfg.vocab_size, (1, seq_len))
        model.train()
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            logits = model(ids)
        loss = torch.nn.functional.cross_entropy(
            logits.float()[:, :-1].reshape(-1, cfg.vocab_size),
            ids[:, 1:].reshape(-1),
        )
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        # every grad carries its parameter's dtype (autograd rejects mismatches)
        assert all(p.grad.dtype == p.dtype for p in model.parameters() if p.grad is not None)

    def test_grouped_mm_is_not_monkeypatched(self):
        import inspect

        assert not hasattr(gpu_evidence, "dtype_bridge")
        assert "F.grouped_mm =" not in inspect.getsource(gpu_evidence)


class TestSweepContinuesPastOOM:
    def test_ckpt_rescue_case_is_observable(self, monkeypatch):
        """OOM on ckpt=False must not hide the ckpt=True rescue rung."""
        calls = []

        def fake_run(spec, cfg, device, dtype, batch, rows):
            calls.append((spec["seq"], spec["ckpt"]))
            if not spec["ckpt"]:
                raise torch.cuda.OutOfMemoryError("simulated")
            rows.append({"seq": spec["seq"], "ckpt": spec["ckpt"], "peak_bytes": 100})

        monkeypatch.setattr(gpu_evidence, "_require_cuda", lambda d: None)
        monkeypatch.setattr(gpu_evidence, "_run_one_sweep", fake_run)
        out = gpu_evidence.run_mem_sweep(
            gate_bench.make_cfg(seq_len=8, n_experts=2),
            torch.device("cpu"), [256, 512],
        )
        assert (512, True) in calls  # rescue rung attempted
        assert out["summary"]["p55_frontier_ckpt_on"] == 512

    def test_stops_after_two_double_oom_levels(self, monkeypatch):
        def fake_run(spec, cfg, device, dtype, batch, rows):
            raise torch.cuda.OutOfMemoryError("simulated")

        monkeypatch.setattr(gpu_evidence, "_require_cuda", lambda d: None)
        monkeypatch.setattr(gpu_evidence, "_run_one_sweep", fake_run)
        out = gpu_evidence.run_mem_sweep(
            gate_bench.make_cfg(seq_len=8, n_experts=2),
            torch.device("cpu"), [256, 512, 1024, 2048],
        )
        # 2 double-OOM levels (256,512) then stop: 4 rungs x 2 = 8 rows, no 1024
        assert len(out["rows"]) == 4
        assert all(r["seq"] <= 512 for r in out["rows"])


class TestScriptInvocation:
    """README/runbook-style invocation must work: `python benchmarks/*.py`.

    CI uses ``python -m benchmarks.gate_bench`` (cwd on sys.path); the
    runbook style passes the file path, which only puts ``benchmarks/`` on
    sys.path — the bare ``from open_mythos`` import then failed on the DSW
    box. The scripts now self-locate; this test executes the file-path
    invocation so the contract cannot rot.
    """

    def test_bench_scripts_run_as_file_paths(self):
        import subprocess
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parent.parent
        for script in (
            "benchmarks/gate_bench.py",
            "benchmarks/recurrent_bench.py",
            "benchmarks/model_twin.py",
        ):
            proc = subprocess.run(
                [sys.executable, script, "--help"],
                cwd=root, capture_output=True, text=True, timeout=180,
            )
            assert proc.returncode == 0, f"{script}: {proc.stderr[-500:]}"
