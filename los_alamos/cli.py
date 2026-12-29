"""CLI entrypoint: serve, train, arena."""

from __future__ import annotations

import argparse
from pathlib import Path

from los_alamos.alphazero import (
    AlphaZeroTrainer,
    DEFAULT_ACTIVATION,
    DEFAULT_CHECKPOINT_DIR,
    EvalCache,
    NeuralEvaluator,
    SUPPORTED_ACTIVATIONS,
    TrainConfig,
    UniformEvaluator,
    load_checkpoint,
    run_arena,
    select_device,
)


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from los_alamos.server.app import create_app

    app = create_app(checkpoint_dir=Path(args.checkpoint_dir))
    print(f"Serving Los Alamos AlphaZero UI at http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = TrainConfig(
        iterations=args.iterations,
        max_seconds=args.max_seconds,
        games_per_iter=args.games_per_iter,
        concurrent_games=args.concurrent_games,
        simulations=args.sims,
        fast_simulations=max(8, args.sims // 3),
        full_search_prob=args.full_search_prob,
        use_playout_cap=not args.no_playout_cap,
        c_puct=args.c_puct,
        gamma=args.gamma,
        fpu_reduction=args.fpu_open,
        fpu_reduction_end=args.fpu_end,
        mcts_batch_size=args.mcts_batch_size,
        train_batch_size=args.batch_size,
        train_steps=args.train_steps,
        lr=args.lr,
        min_lr=args.min_lr,
        buffer_capacity=args.buffer_capacity,
        policy_surprise_weight=args.policy_surprise_weight,
        preset=args.preset,
        activation=args.activation,
        seed=args.seed,
        fresh=args.fresh,
        use_bf16=not args.no_bf16,
        device=args.device,
        checkpoint_dir=Path(args.checkpoint_dir),
    )

    def _log(payload: dict[str, object]) -> None:
        phase = payload.get("phase")
        if phase != "iteration_done":
            return
        if args.compact_log:
            ro = payload["rollouts"]
            v_mse = payload.get("value_mse", 0.0)
            wdl_acc = payload.get("value_wdl_acc", 0.0)
            lr_val = float(payload.get("lr", cfg.lr))
            print(
                f"[iter {payload['iteration']:03d} | {payload['total_elapsed_sec']}s | {payload.get('activation', 'swiglu')} | lr={lr_val:.2e} | {ro['precision']}] "
                f"W/B/S={payload['white_wins']}/{payload['black_wins']}/{payload['draws']} "
                f"plies={payload['avg_plies']} buf={payload['buffer_size']} | "
                f"{ro['games_per_sec']:.2f}g/s {ro['nn_pos_per_sec']:.0f}pos/s B={ro['avg_gpu_batch_size']} | "
                f"p_loss={payload['policy_loss']:.4f} (fresh={payload['fresh_policy_loss']:.4f}) "
                f"kl={payload['policy_kl']:.4f} top1={payload['policy_top1_acc']*100:.1f}% "
                f"v_loss={payload['value_loss']:.4f} mse={v_mse:.4f} acc={wdl_acc*100:.1f}%",
                flush=True,
            )
            return

        oc = payload["outcomes"]
        ex = payload["exploration"]
        ro = payload["rollouts"]
        mflops = float(payload.get("flops_per_pos", 0)) / 1e6
        v_mse = float(payload.get("value_mse", 0.0))
        fresh_v_mse = float(payload.get("fresh_value_mse", 0.0))
        wdl_acc = float(payload.get("value_wdl_acc", 0.0)) * 100.0
        fresh_wdl_acc = float(payload.get("fresh_value_wdl_acc", 0.0)) * 100.0
        avg_surp = float(payload.get("avg_policy_surprise", payload.get("fresh_policy_kl", 0.0)))
        buf_surp = float(payload.get("buffer_avg_policy_surprise", 0.0))
        smp_surp = float(payload.get("sampled_policy_surprise", 0.0))
        surp_w = float(payload.get("policy_surprise_weight", cfg.policy_surprise_weight))
        print(
            f"\n=== Epoch {payload['iteration']:03d} ({payload['elapsed_sec']}s: "
            f"sp={payload['self_play_sec']}s, trn={payload['train_sec']}s | "
            f"total={payload['total_elapsed_sec']}s | buf={payload['buffer_size']} | "
            f"lr={float(payload.get('lr', cfg.lr)):.2e} | "
            f"{payload.get('activation', 'swiglu')} {mflops:.1f}MFLOPs/pos | {ro['precision']}) ===\n"
            f"  [1] Loss     : policy={payload['policy_loss']:.4f} (fresh={payload['fresh_policy_loss']:.4f}) | "
            f"kl={payload['policy_kl']:.4f} (fresh={payload['fresh_policy_kl']:.4f}) | "
            f"surprise={avg_surp:.4f} (buf={buf_surp:.4f}, batch={smp_surp:.4f}, w={surp_w:.2f}) | "
            f"top1={payload['policy_top1_acc']*100:.1f}% (fresh={payload['fresh_top1_acc']*100:.1f}%) | "
            f"v_loss={payload['value_loss']:.4f} (fresh={payload['fresh_value_loss']:.4f}) | "
            f"v_mse={v_mse:.4f} (fresh={fresh_v_mse:.4f}) | "
            f"wdl_acc={wdl_acc:.1f}% (fresh={fresh_wdl_acc:.1f}%)\n"
            f"  [2] Outcomes : games={payload['games']} | "
            f"White W={oc['white_wins']} Black W={oc['black_wins']} Stalemate={oc['stalemates']} "
            f"(KvsK={oc['king_vs_king']}, Rep={oc['repetition']}, Limit={oc['move_limit']}, Flag0={oc['flagged_zero_moves']}) | "
            f"plies={payload['avg_plies']} [{payload['min_plies']}..{payload['max_plies']}] | "
            f"caps={payload['captures']} promos={payload['promotions']}\n"
            f"  [3] Explore  : plies={ex['total_plies']} | "
            f"model_top1={ex['played_matched_model_top1']} ({ex['model_top1_rate']*100:.1f}%) vs "
            f"off_model={ex['played_explored_off_model']} ({ex['explored_off_model_rate']*100:.1f}%) | "
            f"greedy={ex['greedy_plies']} temp={ex['temp_plies']} (rand_dev={ex['random_temp_deviations']}, {ex['random_temp_deviation_rate']*100:.1f}%) | "
            f"noisy={ex['full_noisy_plies']} (flips={ex['dirichlet_prior_flips']}, {ex['dirichlet_flip_rate']*100:.1f}%) "
            f"pure={ex['fast_pure_model_plies']} | "
            f"puct_U>Q={ex['puct_explore_override_rate']*100:.1f}%\n"
            f"  [4] Rollouts : {ro['games_per_sec']:.2f} games/s | "
            f"{ro['nn_pos_per_sec']:.0f} nn_pos/s | avg_gpu_batch={ro['avg_gpu_batch_size']} ({ro['gpu_batches']} batches) | "
            f"sims={ro['total_simulations']} ({ro['sims_per_sec']:.0f}/s) | "
            f"depth avg={ro['avg_depth']} max={ro['max_depth']} | "
            f"term={ro['terminal_leaf_hits']} ({ro['terminal_leaf_rate']*100:.1f}%) | "
            f"cache_hit={ro['cache_hit_rate']*100:.1f}% | "
            f"reuse={ro['tree_reuse_rate']*100:.1f}% (avg_N={ro['avg_inherited_visits']}) | "
            f"H(π)={ro['avg_mcts_entropy']:.2f} vs H(P)={ro['avg_model_entropy']:.2f}",
            flush=True,
        )

    trainer = AlphaZeroTrainer(cfg, on_progress=_log)
    print(
        f"Training LosAlamosTransformerNet (preset={cfg.preset}, activation={trainer.model.activation}, "
        f"stem={trainer.model.stem_type}, qk_norm={trainer.model.qk_norm}, "
        f"draw_input={trainer.model.draw_input}, sandwich_norm={trainer.model.sandwich_norm}, "
        f"flip_aug={cfg.augment_flip}, value_head={trainer.model.value_head}, layers={trainer.model.num_layers}, "
        f"d_model={trainer.model.d_model}, heads={trainer.model.num_heads}, "
        f"params={trainer.model.num_parameters():,}, "
        f"flops={trainer.model.forward_flops_per_pos()/1e6:.2f}M/pos, device={trainer.device}, "
        f"precision={trainer.precision_label}, concurrent_games={cfg.concurrent_games}, "
        f"leaves_per_game={cfg.mcts_batch_size}, surprise_w={cfg.policy_surprise_weight}, "
        f"max_seconds={cfg.max_seconds})",
        flush=True,
    )
    trainer.run()
    return 0


def _load_eval(spec: str, device_str: str):
    if spec == "uniform-mcts":
        return UniformEvaluator(use_material_value=True)
    device = select_device(device_str)
    model, _ = load_checkpoint(Path(spec), device=device)
    return NeuralEvaluator(model, device, cache=EvalCache(max_size=20_000))


def _cmd_arena(args: argparse.Namespace) -> int:
    cand = _load_eval(args.candidate, args.device)
    base = _load_eval(args.baseline, args.device)
    res = run_arena(
        cand,
        base,
        num_games=args.games,
        simulations=args.sims,
        c_puct=args.c_puct,
    )
    print(
        f"Match ({args.candidate} vs {args.baseline}): "
        f"W={res.candidate_wins} L={res.baseline_wins} D={res.draws} "
        f"score={res.score:.3f} avg_plies={res.avg_plies:.1f}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="los-alamos", description="Los Alamos Chess AlphaZero CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start the local FastAPI play & training Web UI")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--checkpoint-dir", default=str(DEFAULT_CHECKPOINT_DIR))
    p_serve.set_defaults(func=_cmd_serve)

    p_train = sub.add_parser("train", help="Run pipelined single-network AlphaZero self-play training")
    p_train.add_argument("--iterations", type=int, default=10)
    p_train.add_argument("--max-seconds", type=float, default=None, help="Run until elapsed seconds >= limit")
    p_train.add_argument("--games-per-iter", type=int, default=32)
    p_train.add_argument("--concurrent-games", type=int, default=32, help="Games stepped concurrently across 2 cohorts")
    p_train.add_argument("--sims", type=int, default=56)
    p_train.add_argument("--full-search-prob", type=float, default=0.5)
    p_train.add_argument("--no-playout-cap", action="store_true")
    p_train.add_argument("--c-puct", type=float, default=1.5)
    p_train.add_argument("--gamma", type=float, default=0.99, help="Bellman discount for MCTS backups and soft WDL value targets")
    p_train.add_argument("--fpu-open", type=float, default=0.20, help="Tree FPU reduction at 24 pieces")
    p_train.add_argument("--fpu-end", type=float, default=0.50, help="Tree FPU reduction at 2 pieces")
    p_train.add_argument("--mcts-batch-size", type=int, default=8, help="Leaves traversed per game per GPU batch")
    p_train.add_argument("--batch-size", type=int, default=128)
    p_train.add_argument("--train-steps", type=int, default=48)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--min-lr", type=float, default=None, help="Optional cosine annealing floor LR")
    p_train.add_argument("--fresh", action="store_true", help="Clear existing checkpoints/buffer/metrics before starting")
    p_train.add_argument("--buffer-capacity", type=int, default=25_000)
    p_train.add_argument(
        "--policy-surprise-weight",
        type=float,
        default=0.5,
        help="KataGo-style policy-surprise replay blend alpha in [0, 1] (0=uniform, 0.5=50%% uniform + 50%% KL surprise)",
    )
    p_train.add_argument("--preset", choices=["tiny", "fast", "standard", "medium", "large"], default="medium")
    p_train.add_argument("--activation", choices=list(SUPPORTED_ACTIVATIONS), default=DEFAULT_ACTIVATION)
    p_train.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducible runs")
    p_train.add_argument("--no-bf16", action="store_true", help="Disable bf16 mixed precision on MPS/CUDA")
    p_train.add_argument("--compact-log", action="store_true", help="Print single-line epoch summaries")
    p_train.add_argument("--device", default="auto")
    p_train.add_argument("--checkpoint-dir", default=str(DEFAULT_CHECKPOINT_DIR))
    p_train.set_defaults(func=_cmd_train)

    p_arena = sub.add_parser("arena", help="Optional standalone match between two checkpoints")
    p_arena.add_argument("candidate")
    p_arena.add_argument("baseline")
    p_arena.add_argument("--games", type=int, default=20)
    p_arena.add_argument("--sims", type=int, default=56)
    p_arena.add_argument("--c-puct", type=float, default=1.5)
    p_arena.add_argument("--device", default="auto")
    p_arena.set_defaults(func=_cmd_arena)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
