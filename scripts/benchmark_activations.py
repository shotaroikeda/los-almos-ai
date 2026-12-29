"""Controlled Apple M4 MPS bf16 Activation & FLOPs Trade-Off Benchmark.

Part 1: Synchronized hardware throughput microbenchmark (medium & fast presets)
        - Pure bf16 inference at B=64 and B=128
        - Mixed-precision bf16-autocast training step at B=128 (AdamW fp32 master weights)
Part 2: Seed-matched (seed=42) end-to-end AlphaZero self-play + 3-way WDL ablation
        - 65s per variant on MPS bf16, preset=fast, games_per_iter=32, sims=56
        - Compares both equal-epoch (quality per FLOP) and equal-wall-clock (quality per sec).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from los_alamos.alphazero.encoding import IN_CHANNELS
from los_alamos.alphazero.network import LosAlamosTransformerNet, MODEL_PRESETS, select_device
from los_alamos.alphazero.trainer import AlphaZeroTrainer, TrainConfig
from los_alamos.engine import HEIGHT, NUM_ACTIONS, WIDTH

VARIANTS: list[tuple[str, str, int | None]] = [
    ("swiglu", "swiglu", None),
    ("swiglu_2d", "swiglu", 2),  # FLOP-matched ffn_dim = 2 * d_model
    ("silu", "silu", None),
    ("gelu", "gelu", None),
    ("relu2", "relu2", None),
    ("relu", "relu", None),
]


def _resolve_ffn_override(preset: str, mult: int | None) -> int | None:
    if mult is None:
        return None
    return MODEL_PRESETS[preset]["d_model"] * mult


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _bench_inference(
    model: LosAlamosTransformerNet,
    device: torch.device,
    batch_size: int,
    warmup: int = 10,
    iters: int = 60,
) -> dict[str, float]:
    model_bf16 = LosAlamosTransformerNet.from_config(model.config())
    model_bf16.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
    model_bf16.to(device, dtype=torch.bfloat16)
    model_bf16.eval()

    x = torch.randn(batch_size, IN_CHANNELS, HEIGHT, WIDTH, device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        for _ in range(warmup):
            model_bf16(x)
        _sync(device)
        t0 = time.perf_counter()
        has_nan = False
        for _ in range(iters):
            logits, val = model_bf16(x)
            if not (torch.isfinite(logits).all() and torch.isfinite(val).all()):
                has_nan = True
        _sync(device)
        elapsed = time.perf_counter() - t0

    ms_per_batch = (elapsed / iters) * 1000.0
    pos_per_sec = (batch_size * iters) / elapsed
    gflops_per_sec = (model.forward_flops_per_pos() * pos_per_sec) / 1e9
    return {
        "ms_per_batch": round(ms_per_batch, 3),
        "pos_per_sec": round(pos_per_sec, 1),
        "gflops_per_sec": round(gflops_per_sec, 1),
        "has_nan": has_nan,
    }


def _bench_train_step(
    model: LosAlamosTransformerNet,
    device: torch.device,
    batch_size: int = 128,
    warmup: int = 10,
    iters: int = 60,
) -> dict[str, float]:
    model_trn = LosAlamosTransformerNet.from_config(model.config()).to(device)
    model_trn.train()
    opt = torch.optim.AdamW(model_trn.parameters(), lr=1e-3, betas=(0.9, 0.98), weight_decay=1e-4)

    x = torch.randint(0, 2, (batch_size, IN_CHANNELS, HEIGHT, WIDTH), device=device).float()
    legal_mask = torch.zeros(batch_size, NUM_ACTIONS, device=device, dtype=torch.bool)
    legal_mask[:, :20] = True
    pi_t = torch.zeros(batch_size, NUM_ACTIONS, device=device, dtype=torch.float32)
    pi_t[:, :20] = 1.0 / 20.0
    wdl_targets = torch.randint(0, 3, (batch_size,), device=device, dtype=torch.long)

    def _one_step() -> bool:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type in ("mps", "cuda")):
            logits, _, wdl_logits = model_trn(x, return_wdl=True)
        masked_logits = logits.float().masked_fill(~legal_mask, -1e9)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        p_loss = -(pi_t * log_probs).sum(dim=-1).mean()
        v_loss = F.cross_entropy(wdl_logits.float(), wdl_targets)
        loss = p_loss + v_loss
        if not torch.isfinite(loss):
            return True
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_trn.parameters(), 1.0)
        opt.step()
        return False

    for _ in range(warmup):
        _one_step()
    _sync(device)
    t0 = time.perf_counter()
    has_nan = False
    for _ in range(iters):
        if _one_step():
            has_nan = True
    _sync(device)
    elapsed = time.perf_counter() - t0

    ms_per_step = (elapsed / iters) * 1000.0
    steps_per_sec = iters / elapsed
    pos_per_sec = (batch_size * iters) / elapsed
    return {
        "ms_per_step": round(ms_per_step, 3),
        "steps_per_sec": round(steps_per_sec, 2),
        "pos_per_sec": round(pos_per_sec, 1),
        "has_nan": has_nan,
    }


def run_microbenchmarks(device: torch.device) -> dict[str, Any]:
    print("=== PART 1: Synchronized MPS bf16 Hardware Microbenchmark ===", flush=True)
    out: dict[str, Any] = {}
    for preset in ("medium", "fast"):
        print(f"\n--- Preset: {preset} ({MODEL_PRESETS[preset]}) ---", flush=True)
        print(
            f"{'Variant':<10} {'ffn':>4} {'Params':>9} {'MFLOP/p':>8} "
            f"{'Inf64 ms':>9} {'Inf64 p/s':>10} {'Inf128 ms':>10} {'Inf128 p/s':>11} {'GF/s(128)':>10} "
            f"{'Trn128 ms':>10} {'Trn128 p/s':>11} {'NaN':>4}",
            flush=True,
        )
        preset_res: dict[str, Any] = {}
        for name, act, ffn_mult in VARIANTS:
            ffn_ov = _resolve_ffn_override(preset, ffn_mult)
            model = LosAlamosTransformerNet.from_preset(preset, activation=act, ffn_dim_override=ffn_ov)
            inf64 = _bench_inference(model, device, 64)
            inf128 = _bench_inference(model, device, 128)
            trn128 = _bench_train_step(model, device, 128)
            nan_flag = bool(inf64["has_nan"] or inf128["has_nan"] or trn128["has_nan"])
            preset_res[name] = {
                "activation": act,
                "ffn_dim": model.ffn_dim,
                "params": model.num_parameters(),
                "flops_per_pos": model.forward_flops_per_pos(),
                "inf_b64": inf64,
                "inf_b128": inf128,
                "trn_b128": trn128,
                "has_nan": nan_flag,
            }
            print(
                f"{name:<10} {model.ffn_dim:>4} {model.num_parameters():>9,} {model.forward_flops_per_pos()/1e6:>8.2f} "
                f"{inf64['ms_per_batch']:>9.2f} {inf64['pos_per_sec']:>10.0f} "
                f"{inf128['ms_per_batch']:>10.2f} {inf128['pos_per_sec']:>11.0f} {inf128['gflops_per_sec']:>10.1f} "
                f"{trn128['ms_per_step']:>10.2f} {trn128['pos_per_sec']:>11.0f} {'YES' if nan_flag else 'no':>4}",
                flush=True,
            )
        out[preset] = preset_res
    return out


def _is_finite_entry(m: dict[str, Any]) -> bool:
    for k in ("policy_loss", "value_loss", "value_mse", "fresh_policy_loss", "fresh_value_loss"):
        val = m.get(k)
        if val is None or not math.isfinite(float(val)):
            return False
    return True


def _avg_entries(entries: list[dict[str, Any]], key: str) -> float:
    vals = [float(e[key]) for e in entries if e.get(key) is not None and math.isfinite(float(e[key]))]
    return float(np.mean(vals)) if vals else float("nan")


def run_ablation(device: torch.device, max_seconds: float = 65.0) -> dict[str, Any]:
    print(f"\n=== PART 2: Seed-Matched (seed=42) End-to-End WDL Ablation ({max_seconds:.0f}s each, preset=fast) ===", flush=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="los_alamos_act_ablation_"))
    results: dict[str, Any] = {}
    try:
        for name, act, ffn_mult in VARIANTS:
            cdir = tmp_root / name
            ffn_ov = _resolve_ffn_override("fast", ffn_mult)
            cfg = TrainConfig(
                iterations=100,
                max_seconds=max_seconds,
                games_per_iter=32,
                concurrent_games=32,
                simulations=56,
                fast_simulations=18,
                full_search_prob=0.5,
                use_playout_cap=True,
                c_puct=1.5,
                mcts_batch_size=8,
                train_batch_size=128,
                train_steps=48,
                lr=1e-3,
                buffer_capacity=25_000,
                preset="fast",
                activation=act,
                ffn_dim_override=ffn_ov,
                seed=42,
                use_bf16=True,
                device=str(device),
                checkpoint_dir=cdir,
                flag_path=tmp_root / f"flagged_{name}.jsonl",
            )
            print(f"\n>>> Running variant '{name}' (act={act}, ffn_override={ffn_ov}) ...", flush=True)
            t0 = time.perf_counter()
            trainer = AlphaZeroTrainer(cfg)
            diverged = False
            history: list[dict[str, Any]] = []

            def _progress(payload: dict[str, Any]) -> None:
                nonlocal diverged
                if payload.get("phase") == "iteration_done":
                    ro = payload["rollouts"]
                    finite = _is_finite_entry(payload)
                    if not finite:
                        diverged = True
                    print(
                        f"  [{name:<9} ep {payload['iteration']:02d} | {payload['total_elapsed_sec']:>5.1f}s] "
                        f"p={payload['policy_loss']:.4f} (fp={payload['fresh_policy_loss']:.4f}) "
                        f"top1={payload['policy_top1_acc']*100:.1f}% (f={payload['fresh_top1_acc']*100:.1f}%) "
                        f"wdl={payload['value_loss']:.4f} (fw={payload['fresh_value_loss']:.4f}) "
                        f"mse={payload['value_mse']:.4f} acc={payload['value_wdl_acc']*100:.1f}% | "
                        f"{ro['games_per_sec']:.2f}g/s {ro['nn_pos_per_sec']:.0f}pos/s B={ro['avg_gpu_batch_size']} "
                        f"{'NAN/INF!' if not finite else ''}",
                        flush=True,
                    )

            trainer.on_progress = _progress
            history = trainer.run()
            wall_sec = round(time.perf_counter() - t0, 2)
            results[name] = {
                "activation": act,
                "ffn_dim": trainer.model.ffn_dim,
                "params": trainer.model.num_parameters(),
                "flops_per_pos": trainer.model.forward_flops_per_pos(),
                "wall_sec": wall_sec,
                "epochs": len(history),
                "total_games": sum(int(e["games"]) for e in history),
                "diverged": diverged,
                "history": history,
            }
            shutil.rmtree(cdir, ignore_errors=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    # Print Equal-Sample / Equal-Step Table
    healthy = [n for n, r in results.items() if not r["diverged"] and r["epochs"] > 0]
    common_ep = min((results[n]["epochs"] for n in healthy), default=0)
    print(f"\n=== EQUAL-EPOCH TABLE (Epoch {common_ep}: Quality per Step / per FLOP) ===", flush=True)
    print(
        f"{'Variant':<10} {'MFLOP/p':>8} {'p_loss':>8} {'fresh_p':>8} {'top1%':>7} {'f_top1%':>8} "
        f"{'v_wdl':>8} {'f_wdl':>8} {'v_mse':>8} {'wdl_acc%':>9}",
        flush=True,
    )
    if common_ep > 0:
        for name, _, _ in VARIANTS:
            r = results[name]
            if r["diverged"] or r["epochs"] < common_ep:
                print(f"{name:<10} DIVERGED/INCOMPLETE (epochs={r['epochs']})", flush=True)
                continue
            e = r["history"][common_ep - 1]
            print(
                f"{name:<10} {r['flops_per_pos']/1e6:>8.2f} {e['policy_loss']:>8.4f} {e['fresh_policy_loss']:>8.4f} "
                f"{e['policy_top1_acc']*100:>6.1f}% {e['fresh_top1_acc']*100:>7.1f}% "
                f"{e['value_loss']:>8.4f} {e['fresh_value_loss']:>8.4f} {e['value_mse']:>8.4f} {e['value_wdl_acc']*100:>8.1f}%",
                flush=True,
            )

    # Print Equal-Wall-Clock Table (final 3 epochs averaged)
    print(f"\n=== EQUAL-WALL-CLOCK TABLE (~{max_seconds:.0f}s, Final 3 Epochs Averaged) ===", flush=True)
    print(
        f"{'Variant':<10} {'Ep':>3} {'Games':>6} {'g/s':>6} {'pos/s':>7} {'p_loss':>8} {'fresh_p':>8} "
        f"{'top1%':>7} {'v_wdl':>8} {'v_mse':>8} {'wdl_acc%':>9}",
        flush=True,
    )
    for name, _, _ in VARIANTS:
        r = results[name]
        if r["diverged"] or r["epochs"] == 0:
            print(f"{name:<10} DIVERGED/INCOMPLETE (epochs={r['epochs']})", flush=True)
            continue
        tail = r["history"][-min(3, len(r["history"])):]
        avg_gs = float(np.mean([e["rollouts"]["games_per_sec"] for e in r["history"]]))
        avg_ps = float(np.mean([e["rollouts"]["nn_pos_per_sec"] for e in r["history"]]))
        print(
            f"{name:<10} {r['epochs']:>3} {r['total_games']:>6} {avg_gs:>6.2f} {avg_ps:>7.0f} "
            f"{_avg_entries(tail, 'policy_loss'):>8.4f} {_avg_entries(tail, 'fresh_policy_loss'):>8.4f} "
            f"{_avg_entries(tail, 'policy_top1_acc')*100:>6.1f}% "
            f"{_avg_entries(tail, 'value_loss'):>8.4f} {_avg_entries(tail, 'value_mse'):>8.4f} "
            f"{_avg_entries(tail, 'value_wdl_acc')*100:>8.1f}%",
            flush=True,
        )

    return {"common_epoch": common_ep, "max_seconds": max_seconds, "variants": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FFN activations on Apple M4 MPS")
    parser.add_argument("--ablation-only", action="store_true", help="Skip pure-kernel microbenchmarks")
    parser.add_argument("--max-seconds", type=float, default=65.0, help="Wall-clock budget per variant")
    parser.add_argument("--out", default="checkpoints/activation_benchmark.json", help="Output JSON path")
    args = parser.parse_args()

    device = select_device("mps")
    print(f"Running activation benchmark on device={device} (ablation_only={args.ablation_only})", flush=True)
    micro = {} if args.ablation_only else run_microbenchmarks(device)
    ablation = run_ablation(device, max_seconds=args.max_seconds)

    payload = {
        "device": str(device),
        "init": "xavier",
        "microbenchmarks": micro,
        "ablation": ablation,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
