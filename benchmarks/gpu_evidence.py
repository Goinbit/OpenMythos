"""GPU evidence harness for DSW-GPU (24G) runs.

Collects the GPU-gated evidence that CPU advisory benchmarks cannot answer:

  env        -- coordinate block (decision 20: the numbers must be printed
                by the process that produced them)
  scaler     -- P0.2 fp16 GradScaler CUDA mechanics: scale -> backward ->
                unscale -> clip -> step -> update, plus overflow recovery
  mem-sweep  -- P5.3 activation-checkpointing peak-memory ratio and P5.5
                seq-ladder feasibility frontier on 3B + loops=16 (the
                configs the acceptance criteria name)

Measurement paths require CUDA and raise without it; the pure logic and the
grad-checkpoint plumbing are tested on CPU (tests/test_gpu_evidence.py).
Payloads carry the full coordinate block so results stay attributable
across runner changes (decisions 14/19/20).

Usage:
    python benchmarks/gpu_evidence.py env
    python benchmarks/gpu_evidence.py scaler
    python benchmarks/gpu_evidence.py mem-sweep --json out.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from open_mythos import OpenMythos  # noqa: E402
from open_mythos.config import MythosConfig  # noqa: E402
from open_mythos.variants import mythos_3b  # noqa: E402
from training.trainer import _make_grad_scaler, apply_grad_checkpoint_if_enabled  # noqa: E402

OOM = "OOM"
DEFAULT_LADDER = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
EQUIV_SEQ = 512  # grad-equivalence check runs at a modest seq (memory-bound)


def coords() -> dict[str, Any]:
    """Decision 20: every payload restates the environment it ran on."""
    vram = None
    gpu_name = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        vram = round(props.total_memory / 1024**3, 2)
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda if torch.cuda.is_available() else None,
        "gpu_name": gpu_name,
        "vram_gb": vram,
        "python": platform.python_version(),
        "platform": f"{platform.system()}-{platform.machine()}",
        "cpu": f"{platform.machine()}/{torch.backends.cpu.get_cpu_capability()}",
    }


def payload_meta(device: torch.device, preset: str, **extra: Any) -> dict[str, Any]:
    meta = coords()
    meta["device"] = str(device)
    meta["preset"] = preset
    meta.update(extra)
    return meta


def build_ladder(seq_lens: list[int], ckpt_flags: tuple[bool, ...]) -> list[dict[str, Any]]:
    """Run specs ordered seq-major, then ckpt-off/ckpt-on per seq."""
    return [
        {"seq": seq, "ckpt": ckpt}
        for seq in seq_lens
        for ckpt in ckpt_flags
    ]


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """P5.3 ratio (ckpt peak / full peak) + P5.5 frontier from sweep rows.

    P5.3 gate: peak-memory reduction >= 50% <=> ratio <= 0.5, judged at the
    largest seq where BOTH variants produced numbers (comparable pair).
    """
    peak: dict[tuple[int, bool], Any] = {(r["seq"], r["ckpt"]): r["peak_bytes"] for r in rows}
    ratio_by_seq: dict[int, float] = {}
    for seq, _ in sorted({(r["seq"], r["ckpt"]) for r in rows}):
        full = peak.get((seq, False))
        ckpt = peak.get((seq, True))
        if isinstance(full, int) and isinstance(ckpt, int) and full > 0:
            ratio_by_seq[seq] = ckpt / full
    ref_seq = max(ratio_by_seq) if ratio_by_seq else None
    ratio_at_ref = ratio_by_seq.get(ref_seq) if ref_seq is not None else None
    frontier = max(
        (r["seq"] for r in rows if r["ckpt"] and isinstance(r["peak_bytes"], int)),
        default=None,
    )
    return {
        "p53_ratio_by_seq": ratio_by_seq,
        "p53_ref_seq": ref_seq,
        "p53_ratio_at_ref": ratio_at_ref,
        "p53_pass": bool(ratio_at_ref is not None and ratio_at_ref <= 0.5),
        "p55_frontier_ckpt_on": frontier,
    }


def wrap_grad_checkpoint(model: torch.nn.Module) -> int:
    """Enable activation checkpointing regardless of training.constants.

    ``trainer`` imported ``USE_GRAD_CHECKPOINT`` by value, so the toggle must
    patch the trainer's module global; the original flag is restored after.
    """
    from training import trainer as trainer_mod

    before = trainer_mod.USE_GRAD_CHECKPOINT
    trainer_mod.USE_GRAD_CHECKPOINT = True
    try:
        return apply_grad_checkpoint_if_enabled(model)
    finally:
        trainer_mod.USE_GRAD_CHECKPOINT = before


def _require_cuda(device: torch.device) -> None:
    if device.type != "cuda":
        raise RuntimeError("CUDA required for measurement paths (run on the GPU box)")


def _model_factory(cfg: MythosConfig) -> torch.nn.Module:
    torch.manual_seed(0)
    return OpenMythos(cfg).train()


def _fwd_bwd(model: torch.nn.Module, ids: torch.Tensor, vocab: int) -> None:
    logits = model(ids)
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, vocab), ids[:, 1:].reshape(-1)
    )
    loss.backward()
    model.zero_grad(set_to_none=True)


def measure_peak_bytes(
    model: torch.nn.Module,
    ids: torch.Tensor,
    device: torch.device,
    *,
    vocab: int,
    amp_dtype: torch.dtype | None = None,
) -> int:
    """Peak memory of one forward+backward on CUDA (optimizer-free: P5.3/P5.5
    gates are activation-dominated; full AdamW states are a separate, bigger
    problem the runbook documents).

    Production-faithful shape: master weights untouched, compute under
    ``autocast(amp_dtype)`` when given (matches run_3b's amp context).
    """
    _require_cuda(device)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None and amp_dtype != torch.float32
        else _null_ctx()
    )
    with ctx:
        _fwd_bwd(model, ids, vocab)
    torch.cuda.synchronize(device)
    return int(torch.cuda.max_memory_allocated(device))


def _null_ctx():
    from contextlib import nullcontext

    return nullcontext()


def run_mem_sweep(
    cfg: MythosConfig,
    device: torch.device,
    seq_lens: list[int],
    batch: int = 1,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """3B + loops=16 F+B peak-memory ladder, ckpt off/on per seq.

    Weight-dtype semantics: fp32 keeps master weights (12G weights + 12G
    grads exceed a 24G card at any seq -- recorded as an honest OOM);
    bf16/fp16 cast weights to the compute dtype (the FSDP MixedPrecision
    shape), with the dtype bridge covering F.grouped_mm.
    """
    _require_cuda(device)
    rows: list[dict[str, Any]] = []
    dead_levels = 0
    for seq in seq_lens:
        level_all_oom = True
        for ckpt in (False, True):
            spec = {"seq": seq, "ckpt": ckpt}
            try:
                torch.cuda.empty_cache()
                with dtype_bridge():
                    _run_one_sweep(spec, cfg, device, dtype, batch, rows)
                level_all_oom = False
            except torch.cuda.OutOfMemoryError:
                rows.append({"seq": seq, "ckpt": ckpt, "peak_bytes": OOM})
                torch.cuda.empty_cache()
            finally:
                torch.cuda.empty_cache()
        # OOM must NOT stop the ladder: the ckpt=True rung of a seq whose
        # ckpt=False rung OOMed is exactly the rescue case P5.3 is about.
        # Stop only after two consecutive seq levels where BOTH variants OOM.
        if level_all_oom:
            dead_levels += 1
            if dead_levels >= 2:
                break
        else:
            dead_levels = 0
    return {"rows": rows, "summary": summarize_rows(rows)}


def _run_one_sweep(spec, cfg, device, dtype, batch, rows) -> None:
    model = _model_factory(cfg).to(device)
    if dtype != torch.float32:
        # Weight+grad memory scales with weight dtype; fp32 master
        # (12GB weights + 12GB grads) exceeds a 24G card before any
        # activation. Half weights = the FSDP MixedPrecision shape.
        cast_real_floats(model, dtype)
    if spec["ckpt"]:
        wrap_grad_checkpoint(model)
    ids = torch.randint(0, cfg.vocab_size, (batch, spec["seq"]), device=device)
    if not rows:
        n_params = sum(v.numel() for v in model.parameters())
        print(
            f"[gpu-evidence] model: {n_params/1e9:.2f}G params, "
            f"allocated after load: "
            f"{torch.cuda.memory_allocated(device)/1024**3:.2f} GiB",
            flush=True,
        )
    peak = measure_peak_bytes(model, ids, device, vocab=cfg.vocab_size, amp_dtype=dtype)
    rows.append({"seq": spec["seq"], "ckpt": spec["ckpt"], "peak_bytes": peak})
    del model, ids
    torch.cuda.empty_cache()


def grad_equiv_diff(cfg: MythosConfig, *, seq_len: int, seed: int) -> float:
    """Max |grad(ckpt off) - grad(ckpt on)| over model parameters.

    P5.3 acceptance: recomputation must not change gradients. Runs on CPU
    or CUDA (cheap at modest seq); here it guards the plumbing.
    """
    diffs = []
    for ckpt in (False, True):
        torch.manual_seed(seed)
        model = _model_factory(cfg)
        if ckpt:
            assert wrap_grad_checkpoint(model) >= 1
        torch.manual_seed(seed + 1)
        ids = torch.randint(0, cfg.vocab_size, (1, seq_len))
        _fwd_bwd(model, ids, cfg.vocab_size)
        grads = {
            n: p.grad.clone()
            for n, p in model.named_parameters()
            if p.grad is not None
        }
        diffs.append(grads)
    off, on = diffs
    return max(
        (float((off[n] - on[n]).abs().max()) for n in off if n in on),
        default=0.0,
    )


def _production_scaler(device: torch.device, *, fp16_enabled: bool) -> Any:
    """Same call shape as ``run_3b``: ``_make_grad_scaler(device_type, enabled=...)``.

    The factory takes a device *string* and a keyword-only ``enabled``; this
    wrapper is the single place that contract is satisfied (a bare positional
    call crashed on the GPU box: tests only exercised the CPU guard path).
    """
    return _make_grad_scaler(device.type, enabled=fp16_enabled)


def _grouped_mm_consistent(mat_a, mat_b, orig, **kw):
    """Route mat_a to mat_b's dtype; F.grouped_mm demands equal dtypes.

    F.grouped_mm is NOT on the autocast cast list, so with half-cast weights
    it receives fp32 activations (layer_norm and complex->real paths emit
    fp32) and raises. This is a production dtype-hygiene gap at GPU scale
    (P3.2's bf16-autocast claim passed small-config tests only). The harness
    normalizes so memory measurement proceeds; the upstream fix belongs in
    ``_GroupedLinear.forward``.
    """
    if mat_b.is_floating_point() and mat_a.dtype != mat_b.dtype:
        mat_a = mat_a.to(mat_b.dtype)
    return orig(mat_a, mat_b, **kw)


def dtype_bridge():
    """Context manager: patch F.grouped_mm with the consistent wrapper."""
    import contextlib
    import torch.nn.functional as F

    @contextlib.contextmanager
    def _ctx():
        orig = F.grouped_mm
        F.grouped_mm = lambda a, b, **kw: _grouped_mm_consistent(a, b, orig, **kw)
        try:
            yield
        finally:
            F.grouped_mm = orig

    return _ctx()


def cast_real_floats(model: torch.nn.Module, dtype: torch.dtype) -> None:
    """Cast real-floating params/buffers to ``dtype`` in place; complex stays.

    Blanket ``.to(dtype=...)`` discards the imaginary part of the complex
    primitives (Casting-complex UserWarning seen on the A10 box). Gradients
    follow weight dtype, so this also halves the grad memory — matching the
    FSDP MixedPrecision shape that production training actually runs.
    """
    for module in model.modules():
        for _, param in module.named_parameters(recurse=False):
            if param.is_floating_point():
                param.data = param.data.to(dtype=dtype)
        for name, buf in module.named_buffers(recurse=False):
            if buf.is_floating_point():
                module._buffers[name] = buf.to(dtype=dtype)


def scaler_smoke(device: torch.device) -> dict[str, Any]:
    """P0.2 fp16 GradScaler CUDA mechanics, run_3b-faithful.

    Production shape: master weights untouched (complex primitives intact),
    compute under ``autocast(fp16)``, scaler enabled exactly as run_3b does
    (enabled only for fp16; bf16 keeps scaler disabled).
    """
    _require_cuda(device)
    cfg = _tiny_cfg()
    model = _model_factory(cfg).to(device)  # master dtype; complex preserved
    scaler = _production_scaler(device, fp16_enabled=True)
    if not scaler.is_enabled():
        raise RuntimeError("GradScaler did not enable on CUDA fp16")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ids = torch.randint(0, cfg.vocab_size, (1, 64), device=device)

    def step() -> float:
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16):
            logits = model(ids)
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1)
            )
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        return float(loss.detach())

    scale_before = float(scaler.get_scale())
    clean_loss = step()
    # Overflow injection: huge loss -> non-finite grads -> step skipped, scale halves
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type=device.type, dtype=torch.float16):
        logits = model(ids)
        overflow_loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1)
        ) * 1e12
    overflow_loss.backward()
    scaler.unscale_(opt)
    grads_finite = all(
        p.grad is None or bool(torch.isfinite(p.grad).all())
        for p in model.parameters()
    )
    scaler.step(opt)  # must skip (non-finite grads)
    scaler.update()
    scale_after_overflow = float(scaler.get_scale())
    if grads_finite:
        raise RuntimeError("overflow injection did not produce non-finite grads")
    if not scale_after_overflow < scale_before:
        raise RuntimeError("scaler scale did not halve after overflow step")
    return {
        "scale_before": scale_before,
        "clean_loss": clean_loss,
        "scale_after_overflow": scale_after_overflow,
        "overflow_step_skipped": True,
    }


def _tiny_cfg() -> MythosConfig:
    from benchmarks.gate_bench import make_cfg

    return make_cfg(seq_len=64, n_experts=2)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env")
    sub.add_parser("scaler")
    sweep = sub.add_parser("mem-sweep")
    sweep.add_argument("--ladder", type=str, default=",".join(map(str, DEFAULT_LADDER)))
    sweep.add_argument("--batch", type=int, default=1)
    sweep.add_argument("--dtype", type=str, default="float32",
                       choices=["float32", "float16", "bfloat16"],
                       help="autocast compute dtype (master weights untouched)")
    sweep.add_argument("--json", type=str, default="")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.cmd == "env":
        print(json.dumps(coords(), indent=2))
        return 0

    if args.cmd == "scaler":
        result = scaler_smoke(device)
        print(f"[gpu-evidence] scaler ok: {json.dumps(result)}")
        return 0

    cfg = mythos_3b()
    seq_lens = [int(s) for s in args.ladder.split(",") if s]
    dtype = {"float32": torch.float32, "float16": torch.float16,
             "bfloat16": torch.bfloat16}[args.dtype]
    out = run_mem_sweep(cfg, device, seq_lens, batch=args.batch, dtype=dtype)
    out["meta"] = payload_meta(
        device, "mythos_3b", batch=args.batch, dtype=args.dtype,
        max_loop_iters=cfg.recurrence.max_loop_iters,
    )
    for row in out["rows"]:
        print(f"[gpu-evidence] seq={row['seq']} ckpt={row['ckpt']} "
              f"peak={row['peak_bytes']}")
    if out["rows"] and out["rows"][0]["peak_bytes"] == OOM:
        print("[gpu-evidence] NOTE: first rung OOMed at this dtype — "
              "weight+grad memory alone exceeds VRAM; try --dtype bfloat16")
    print(f"[gpu-evidence] summary: {json.dumps(out['summary'])}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"[gpu-evidence] json written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
