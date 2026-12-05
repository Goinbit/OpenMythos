"""Whole-model prefill twin: pre-optimization baseline vs shipped model.

Stage 3's exit gate (3B single-card forward >= 1.8x baseline, peak memory
<= 60% of baseline) could never be judged: the "baseline" did not exist as
runnable code, so the gate has stayed "baseline missing" ever since the
component ratios were measured. This module assembles the baseline from the
executable twins kept in ``gate_bench`` (pre-P3.1 attention math, pre-P3.2
per-token expert loop) plus pre-P3.7 dynamic loop-index rows, swaps them onto
the live model, and measures base/fast on identical weights and inputs.

Discipline (decisions 18/19/20): equivalence on logits is proven in fp32
*before* any timing; timing may then run under ``--amp`` (production compute
is bf16/fp16 and CUDA fused kernels only engage there); the payload records
device/cpu/torch coordinates. CPU numbers are advisory -- the gate itself is
a GPU statement, and per decision 20 a single reading is not a verdict.

Out of scope, on purpose:
* P3.5 per-loop ``.all()`` early-exit -- GPU-sync-bound and gated by its own
  sync-count acceptance; emulating it inside the block forward would mean
  copying that forward wholesale.
* P3.3 dict KV cache -- decode-only; prefill/forward-backward never touches
  the cache, so neither does this twin.

Run:
    python benchmarks/model_twin.py --seq-len 256 --json /tmp/model_twin.json
    python benchmarks/model_twin.py --device cuda --preset mythos_3b --amp bfloat16
"""

from __future__ import annotations

import argparse
import contextlib
import json
import platform
import sys
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.gate_bench import (  # noqa: E402
    _loop_moe,
    make_cfg,
    require_equivalent,
    timed_ms,
)
from open_mythos.main import MoEFFN, MythosConfig, OpenMythos, RecurrentBlock  # noqa: E402


def _manual_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """Pre-P3.1 compute path: explicit QK^T scale, materialized causal mask,
    softmax, @V -- what the attention modules did by hand before SDPA."""
    if dropout_p:
        raise RuntimeError("model_twin: dropout_p != 0 unsupported in the twin")
    if enable_gqa:
        groups = q.shape[-3] // k.shape[-3]
        k = k.repeat_interleave(groups, dim=-3)
        v = v.repeat_interleave(groups, dim=-3)
    scores = q @ k.transpose(-2, -1)
    scores = scores * (scale if scale is not None else q.shape[-1] ** -0.5)
    t_q, t_k = q.shape[-2], k.shape[-2]
    if is_causal:
        mask = torch.full(
            (t_q, t_k), float("-inf"), device=scores.device, dtype=scores.dtype
        )
        scores = scores + torch.triu(mask, diagonal=1 + (t_k - t_q))
    elif attn_mask is not None:
        scores = scores + attn_mask.to(dtype=scores.dtype)
    return torch.softmax(scores, dim=-1) @ v


class _DynamicLoopRows:
    """Pre-P3.7 behavior: loop-index rows recomputed on every access.

    Same math as the ``RecurrentBlock`` table (which mirrors
    ``loop_index_embedding``); the P3.7 optimization is that the table is
    precomputed once, so this proxy pays the freqs/sin/cos allocation per
    iteration -- exactly what the old path paid.
    """

    def __init__(
        self, table: torch.Tensor, loop_dim: int, theta: float = 10000.0
    ) -> None:
        self._table = table
        self._loop_dim = loop_dim
        self._theta = theta

    @property
    def shape(self) -> torch.Size:
        return self._table.shape

    def __getitem__(self, t_idx: int) -> torch.Tensor:
        freqs = 1.0 / (
            self._theta
            ** (
                torch.arange(
                    0, self._loop_dim, 2, device=self._table.device,
                    dtype=torch.float32,
                )
                / self._loop_dim
            )
        )
        angles = t_idx * freqs
        emb = torch.cat([angles.sin(), angles.cos()], dim=-1)[: self._loop_dim]
        row = torch.zeros(
            self._table.shape[1], device=self._table.device, dtype=torch.float32
        )
        row[: self._loop_dim] = emb
        return row


@contextlib.contextmanager
def pre_optimization(model: OpenMythos):
    """Scope in the pre-Stage-3 compute paths (P3.1/P3.2/P3.7 twins).

    Global patches are restored on exit; each RecurrentBlock's loop-index
    table is swapped for a dynamic-row proxy and re-registered on exit.
    """
    orig_sdpa = F.scaled_dot_product_attention
    orig_moe_forward = MoEFFN.forward

    def _loop_moe_forward(
        self: MoEFFN, x: torch.Tensor, return_balance_loss: bool = False
    ) -> torch.Tensor:
        if return_balance_loss:
            raise RuntimeError(
                "model_twin: balance-loss path not in the pre-P3.2 twin"
            )
        return _loop_moe(self, x)

    F.scaled_dot_product_attention = _manual_sdpa
    MoEFFN.forward = _loop_moe_forward

    swapped = []
    for module in model.modules():
        if isinstance(module, RecurrentBlock):
            table = module.loop_idx_table
            del module.loop_idx_table
            module.loop_idx_table = _DynamicLoopRows(table, module.loop_dim)
            swapped.append((module, table))
    try:
        yield
    finally:
        F.scaled_dot_product_attention = orig_sdpa
        MoEFFN.forward = orig_moe_forward
        for module, table in swapped:
            del module.loop_idx_table
            module.register_buffer("loop_idx_table", table)


def _peak_bytes(device: torch.device, fn: Callable[[], None]) -> Optional[int]:
    if device.type != "cuda":
        return None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    fn()
    torch.cuda.synchronize(device)
    return int(torch.cuda.max_memory_allocated(device))


def bench_model_twin(
    cfg: MythosConfig,
    seq_len: int,
    *,
    warmup: int,
    repeat: int,
    device: Optional[torch.device] = None,
    batch: int = 1,
    amp_dtype: Optional[torch.dtype] = None,
) -> dict[str, object]:
    """Base/fast prefill timings + peak memory on identical weights.

    Equivalence is proven in fp32 before timing; timing runs under
    ``autocast(amp_dtype)`` when given (the production compute regime).
    """
    if not 1 <= seq_len <= cfg.max_seq_len:
        raise ValueError(f"seq_len must be in [1, {cfg.max_seq_len}], got {seq_len}")
    torch.manual_seed(0)
    dev = device or torch.device("cpu")
    model = OpenMythos(cfg).eval().to(dev)
    ids = torch.randint(0, cfg.vocab_size, (batch, seq_len), device=dev)

    # 1. equivalence first (decision 18): fp32, no timing yet.
    with torch.no_grad():
        fast_logits = model(ids)
        with pre_optimization(model):
            base_logits = model(ids)
    max_diff = require_equivalent(base_logits, fast_logits, case="prefill_twin")

    use_amp = amp_dtype is not None and amp_dtype != torch.float32

    @contextlib.contextmanager
    def _maybe_amp():
        if use_amp:
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
                yield
        else:
            yield

    def fwd() -> None:
        with torch.no_grad(), _maybe_amp():
            model(ids)

    def fwd_bwd() -> None:
        model.zero_grad(set_to_none=True)
        with _maybe_amp():
            logits = model(ids)
            loss = torch.nn.functional.cross_entropy(
                logits.float()[:, :-1].reshape(-1, cfg.vocab_size),
                ids[:, 1:].reshape(-1),
            )
        loss.backward()
        model.zero_grad(set_to_none=True)

    with pre_optimization(model):
        fwd_base_ms = timed_ms(fwd, warmup=warmup, repeat=repeat)
        fwd_bwd_base_ms = timed_ms(fwd_bwd, warmup=warmup, repeat=repeat)
        peak_base = _peak_bytes(dev, fwd_bwd)
    fwd_fast_ms = timed_ms(fwd, warmup=warmup, repeat=repeat)
    fwd_bwd_fast_ms = timed_ms(fwd_bwd, warmup=warmup, repeat=repeat)
    peak_fast = _peak_bytes(dev, fwd_bwd)

    def pair(base_ms: float, fast_ms: float) -> dict[str, float]:
        return {
            "base_ms": round(base_ms, 3),
            "fast_ms": round(fast_ms, 3),
            "ratio": round(base_ms / fast_ms, 3) if fast_ms > 0 else None,
        }

    def mem_pair(base: Optional[int], fast: Optional[int]) -> dict[str, object]:
        ratio = (
            round(base / fast, 4)
            if base is not None and fast not in (None, 0)
            else None
        )
        return {"base_bytes": base, "fast_bytes": fast, "ratio": ratio}

    return {
        "max_diff": max_diff,
        "seq_len": seq_len,
        "batch": batch,
        "prefill_fwd": pair(fwd_base_ms, fwd_fast_ms),
        "fwd_bwd": pair(fwd_bwd_base_ms, fwd_bwd_fast_ms),
        "peak_mem_fwd_bwd": mem_pair(peak_base, peak_fast),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--n-experts", type=int, default=64)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--preset", type=str, default="",
                        help="variants.py preset name, e.g. mythos_3b "
                             "(overrides --n-experts)")
    parser.add_argument("--amp", type=str, default="none",
                        choices=["none", "float16", "bfloat16"])
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--json", type=str, default="")
    args = parser.parse_args(argv)

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    amp_dtype = {"none": None, "float16": torch.float16, "bfloat16": torch.bfloat16}[
        args.amp
    ]
    if args.preset:
        from open_mythos import variants

        cfg = getattr(variants, args.preset)()
    else:
        cfg = make_cfg(seq_len=args.seq_len, n_experts=args.n_experts)

    out = bench_model_twin(
        cfg, args.seq_len,
        warmup=args.warmup, repeat=args.repeat,
        device=device, batch=args.batch, amp_dtype=amp_dtype,
    )
    for name in ("prefill_fwd", "fwd_bwd"):
        item = out[name]
        print(
            f"[model-twin] case={name} base_ms={item['base_ms']}"
            f" fast_ms={item['fast_ms']} ratio={item['ratio']}"
            f" max_diff={out['max_diff']:.2e}",
            flush=True,
        )
    mem = out["peak_mem_fwd_bwd"]
    if mem["base_bytes"] is None:
        print("[model-twin] case=peak_mem_fwd_bwd n/a on cpu", flush=True)
    else:
        print(
            f"[model-twin] case=peak_mem_fwd_bwd base_bytes={mem['base_bytes']}"
            f" fast_bytes={mem['fast_bytes']} ratio={mem['ratio']}",
            flush=True,
        )

    if args.json:
        meta: dict[str, object] = {
            "torch": torch.__version__,
            "threads": args.threads,
            "cpu": f"{platform.machine()}/{torch.backends.cpu.get_cpu_capability()}",
            "device": str(device),
            "preset": args.preset or "make_cfg",
            "seq_len": args.seq_len,
            "n_experts": args.n_experts,
            "batch": args.batch,
            "amp": args.amp,
            "warmup": args.warmup,
            "repeat": args.repeat,
        }
        with open(args.json, "w") as handle:
            json.dump({"meta": meta, **out}, handle, indent=2)
        print(f"[model-twin] json written to {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
