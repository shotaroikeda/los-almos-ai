"""Render a 6-panel dark-mode matplotlib dashboard for Los Alamos AlphaZero training metrics."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _rolling(arr: np.ndarray, window: int = 5) -> np.ndarray:
    """Centered-left trailing rolling mean ignoring NaNs."""
    out = np.full_like(arr, np.nan, dtype=np.float64)
    for i in range(len(arr)):
        chunk = arr[max(0, i - window + 1) : i + 1]
        finite = chunk[np.isfinite(chunk)]
        if len(finite) > 0:
            out[i] = float(np.mean(finite))
    return out


def _series(metrics: list[dict], getter) -> np.ndarray:
    vals: list[float] = []
    for e in metrics:
        try:
            v = getter(e)
            vals.append(float(v) if v is not None else float("nan"))
        except (KeyError, TypeError, ValueError):
            vals.append(float("nan"))
    return np.array(vals, dtype=np.float64)


def _style_ax(ax: plt.Axes, title: str, ylabel: str, *, xlabel: str = "Elapsed Minutes") -> None:
    ax.set_facecolor("#161b22")
    ax.grid(True, color="#2a3340", linestyle="--", linewidth=0.7, alpha=0.85)
    ax.set_title(title, color="#e6edf3", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, color="#8b949e", fontsize=9.5)
    ax.set_ylabel(ylabel, color="#8b949e", fontsize=9.5)
    ax.tick_params(colors="#8b949e", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#30363d")


def _plot_with_roll(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    color: str,
    label: str,
    *,
    linestyle: str = "-",
    linewidth: float = 2.1,
    window: int = 5,
    alpha_raw: float = 0.28,
) -> None:
    if not np.any(np.isfinite(y)):
        return
    ax.plot(x, y, color=color, alpha=alpha_raw, linewidth=1.0, linestyle=linestyle)
    ax.plot(x, _rolling(y, window), color=color, linewidth=linewidth, linestyle=linestyle, label=label)


def render_dashboard(metrics_path: Path, out_path: Path, also_out: Path | None = None) -> None:
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not metrics:
        raise SystemExit(f"No metrics found in {metrics_path}")

    # Reconstruct monotonic cumulative elapsed seconds across any resumed segments
    raw_sec = _series(metrics, lambda e: float(e["total_elapsed_sec"]))
    cum_sec = np.empty_like(raw_sec)
    offset = 0.0
    prev = 0.0
    for i, s in enumerate(raw_sec):
        if np.isfinite(s):
            if i > 0 and s + offset < prev:
                offset = prev
            cum_sec[i] = s + offset
            prev = cum_sec[i]
        else:
            cum_sec[i] = prev
    use_hours = bool(len(cum_sec) > 0 and cum_sec[-1] >= 7200.0)
    x_vals = cum_sec / 3600.0 if use_hours else cum_sec / 60.0
    x_label = "Elapsed Hours" if use_hours else "Elapsed Minutes"
    win = max(5, min(25, len(metrics) // 35))

    last = metrics[-1]
    total_games = sum(int(e.get("games", 0)) for e in metrics)
    avg_pos_s = float(np.nanmean(_series(metrics, lambda e: e["rollouts"]["nn_pos_per_sec"])))
    avg_batch = float(np.nanmean(_series(metrics, lambda e: e["rollouts"]["avg_gpu_batch_size"])))
    preset = last.get("preset", "medium")
    activation = last.get("activation", "relu2")
    precision = last.get("precision", "bf16")
    val_head = last.get("value_head", "spatial_wdl")
    elapsed_str = f"{cum_sec[-1] / 3600.0:.2f} hr" if use_hours else f"{cum_sec[-1] / 60.0:.1f} min"
    buf_size = int(last.get("buffer_size", 0))

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=180)
    fig.patch.set_facecolor("#0d1117")
    d_in = last.get("draw_input")
    sn_tag = "+sandwich" if last.get("sandwich_norm") else ""
    if d_in == "2ch":
        stem_tag = f" · coord_mlp+draw2+qknorm{sn_tag}"
    elif d_in in (True, "36ch"):
        stem_tag = f" · coord_mlp+draw49+qknorm{sn_tag}"
    elif last.get("stem_type") == "coord_mlp":
        stem_tag = f" · coord_mlp+qknorm{sn_tag}"
    else:
        stem_tag = ""
    fig.suptitle(
        f"Los Alamos AlphaZero Training — {preset} · {activation}{stem_tag} · {val_head} · xavier · {precision}  |  "
        f"Epoch {last['iteration']} · {elapsed_str} · {total_games:,} games",
        color="#e6edf3",
        fontsize=11.8,
        fontweight="bold",
        y=0.975,
    )

    # Panel 1: Policy Cross-Entropy Loss & Policy Surprise KL(pi || P)
    ax = axes[0, 0]
    _style_ax(ax, "Policy CE Loss & Policy Surprise (↓)", "Cross-Entropy (nats)", xlabel=x_label)
    p_train = _series(metrics, lambda e: e["policy_loss"])
    p_fresh = _series(metrics, lambda e: e["fresh_policy_loss"])
    surp_avg = _series(
        metrics,
        lambda e: e.get("avg_policy_surprise")
        if e.get("avg_policy_surprise") is not None
        else e.get("fresh_policy_kl"),
    )
    surp_sampled = _series(metrics, lambda e: e.get("sampled_policy_surprise"))
    _plot_with_roll(ax, x_vals, p_train, "#4c9aff", f"Train Policy L ({win}-ep)", window=win)
    _plot_with_roll(ax, x_vals, p_fresh, "#b388ff", f"Fresh Policy L ({win}-ep)", linestyle="--", window=win)
    ax2 = ax.twinx()
    ax2.set_ylabel("Policy Surprise KL(π‖P) (nats)", color="#f0883e", fontsize=9.5)
    ax2.tick_params(colors="#f0883e", labelsize=8.5)
    for spine in ax2.spines.values():
        spine.set_color("#30363d")
    _plot_with_roll(ax2, x_vals, surp_avg, "#f0883e", "Avg Policy Surprise (R)", linestyle="-.", alpha_raw=0.22, window=win)
    _plot_with_roll(ax2, x_vals, surp_sampled, "#39c5cf", "Sampled Surprise (R)", linestyle=":", linewidth=1.9, alpha_raw=0.25, window=win)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=7.6, loc="upper right")

    # Panel 2: Policy Top-1 Accuracy (%) & MCTS Override %
    ax = axes[0, 1]
    _style_ax(ax, "Policy Top-1 (↑) & MCTS Override (↓)", "Rate (%)", xlabel=x_label)
    top1_tr = _series(metrics, lambda e: e["policy_top1_acc"] * 100.0)
    top1_fr = _series(metrics, lambda e: e["fresh_top1_acc"] * 100.0)
    mod_played = _series(metrics, lambda e: e["exploration"]["model_top1_rate"] * 100.0)
    mcts_ov = _series(metrics, lambda e: e["exploration"].get("mcts_overrode_model_rate") * 100.0 if e["exploration"].get("mcts_overrode_model_rate") is not None else None)
    _plot_with_roll(ax, x_vals, top1_tr, "#4c9aff", f"Train Top-1 ({win}-ep)", window=win)
    _plot_with_roll(ax, x_vals, top1_fr, "#b388ff", f"Fresh Top-1 ({win}-ep)", linestyle="--", window=win)
    _plot_with_roll(ax, x_vals, mod_played, "#f2c94c", f"Matched Model #1 ({win}-ep)", linestyle=":", window=win)
    _plot_with_roll(ax, x_vals, mcts_ov, "#ff7b72", f"MCTS Overrode #1 ↓ ({win}-ep)", linestyle="-.", alpha_raw=0.20, window=win)
    ax.legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=7.8, loc="lower right")

    # Panel 3: Value Loss (MSE for spatial_tanh, or legacy 3-Way WDL CE)
    ax = axes[0, 2]
    v_tr = _series(metrics, lambda e: e["value_loss"])
    v_fr = _series(metrics, lambda e: e["fresh_value_loss"])
    if val_head == "spatial_tanh":
        _style_ax(ax, "Value MSE Loss (v - z_γ)² (↓)", "MSE Loss", xlabel=x_label)
        _plot_with_roll(ax, x_vals, v_tr, "#3fb950", f"Train Value MSE ({win}-ep)", window=win)
        _plot_with_roll(ax, x_vals, v_fr, "#ff7b72", f"Fresh Value MSE ({win}-ep)", linestyle="--", window=win)
        ax.axhline(0.50, color="#8b949e", linestyle=":", linewidth=1.2, label="Zero-Pred Baseline ≈ 0.50")
        finite_fr = v_fr[np.isfinite(v_fr)]
        ymax = min(max(0.8, float(np.nanpercentile(finite_fr, 95)) * 1.15) if len(finite_fr) else 1.2, 2.0)
        ax.set_ylim(0.0, ymax)
    else:
        _style_ax(ax, "3-Way WDL Value Cross-Entropy (↓)", "Cross-Entropy (nats)", xlabel=x_label)
        _plot_with_roll(ax, x_vals, v_tr, "#3fb950", f"Train WDL CE ({win}-ep)", window=win)
        _plot_with_roll(ax, x_vals, v_fr, "#ff7b72", f"Fresh WDL CE ({win}-ep)", linestyle="--", window=win)
        ax.axhline(math.log(3.0), color="#8b949e", linestyle=":", linewidth=1.2, label="Random ln(3) = 1.10")
        finite_fr = v_fr[np.isfinite(v_fr)]
        ymax = min(max(2.0, float(np.nanpercentile(finite_fr, 95)) * 1.15) if len(finite_fr) else 2.2, 3.0)
        ax.set_ylim(0.2, ymax)
    ax.legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8.3, loc="upper right")

    # Panel 4: Value MSE & Out-of-Sample WDL Accuracy
    ax = axes[1, 0]
    _style_ax(ax, "Value MSE (↓) & Fresh WDL Acc (↑)", "MSE", xlabel=x_label)
    mse_tr = _series(metrics, lambda e: e.get("value_mse"))
    mse_fr = _series(metrics, lambda e: e.get("fresh_value_mse"))
    wdl_acc_fr = _series(metrics, lambda e: e.get("fresh_value_wdl_acc") * 100.0 if e.get("fresh_value_wdl_acc") is not None else None)
    _plot_with_roll(ax, x_vals, mse_tr, "#3fb950", f"Train MSE ({win}-ep)", window=win)
    _plot_with_roll(ax, x_vals, mse_fr, "#56d364", f"Fresh MSE ({win}-ep)", linestyle="--", window=win)
    ax.set_ylim(bottom=0.0)
    ax2 = ax.twinx()
    ax2.set_ylabel("Fresh WDL Acc (%)", color="#e3b341", fontsize=9.5)
    ax2.tick_params(colors="#e3b341", labelsize=8.5)
    for spine in ax2.spines.values():
        spine.set_color("#30363d")
    _plot_with_roll(ax2, x_vals, wdl_acc_fr, "#e3b341", "Fresh WDL Acc % (R)", linestyle="-.", alpha_raw=0.22, window=win)
    ax2.axhline(33.3, color="#e3b341", linestyle=":", linewidth=0.9, alpha=0.55)
    ax2.set_ylim(0, 100)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=7.9, loc="upper right")

    # Panel 5: Game Length, Search Depth & Outcome Mix
    ax = axes[1, 1]
    _style_ax(ax, "Game Length, Search Depth & Outcomes", "Avg Turns  /  Depth ×10", xlabel=x_label)
    plies = _series(metrics, lambda e: e["avg_plies"])
    depth = _series(metrics, lambda e: e["rollouts"].get("avg_depth"))
    depth10 = depth * 10.0
    _plot_with_roll(ax, x_vals, plies, "#58a6ff", f"Avg Turns (L, {win}-ep)", window=win)
    if np.any(np.isfinite(depth10)):
        roll_d = _rolling(depth, win)
        finite_d = roll_d[np.isfinite(roll_d)]
        last_d = float(finite_d[-1]) if len(finite_d) else float("nan")
        _plot_with_roll(
            ax, x_vals, depth10, "#3fb950", f"Search Depth ×10 (L, {last_d:.2f})", linestyle="-", window=win
        )
    finite_left = np.concatenate([plies[np.isfinite(plies)], depth10[np.isfinite(depth10)]])
    if len(finite_left) > 0:
        lo_l = max(0.0, float(np.nanmin(finite_left)) - 4.0)
        hi_l = max(58.0, float(np.nanmax(finite_left)) * 1.28)
        ax.set_ylim(lo_l, hi_l)
    ax2 = ax.twinx()
    ax2.set_ylabel("Outcome Share (%)", color="#8b949e", fontsize=9.5)
    ax2.tick_params(colors="#8b949e", labelsize=8.5)
    for spine in ax2.spines.values():
        spine.set_color("#30363d")
    games_arr = np.maximum(_series(metrics, lambda e: e["games"]), 1.0)
    w_pct = _series(metrics, lambda e: e["white_wins"]) / games_arr * 100.0
    b_pct = _series(metrics, lambda e: e["black_wins"]) / games_arr * 100.0
    rep_pct = _series(metrics, lambda e: e["outcomes"]["repetition"]) / games_arr * 100.0
    kvk_pct = _series(metrics, lambda e: e["outcomes"]["king_vs_king"]) / games_arr * 100.0
    s_pct = _series(metrics, lambda e: e["draws"]) / games_arr * 100.0
    ax2.plot(x_vals, _rolling(w_pct, win), color="#e6edf3", linewidth=1.6, linestyle="--", label="White W% (R)")
    ax2.plot(x_vals, _rolling(b_pct, win), color="#8b949e", linewidth=1.6, linestyle="--", label="Black W% (R)")
    if np.any(np.isfinite(rep_pct)):
        ax2.plot(x_vals, _rolling(rep_pct, win), color="#f78166", linewidth=1.6, linestyle=":", label="Repetition% (R)")
        ax2.plot(x_vals, _rolling(kvk_pct, win), color="#ffa657", linewidth=1.4, linestyle="-.", label="KvK% (R)")
    else:
        ax2.plot(x_vals, _rolling(s_pct, win), color="#f78166", linewidth=1.6, linestyle=":", label="Stalemate% (R)")
    ax2.set_ylim(0, 82)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(
        h1 + h2,
        l1 + l2,
        facecolor="#0d1117",
        edgecolor="#30363d",
        labelcolor="#e6edf3",
        fontsize=7.4,
        ncol=2,
        loc="upper left",
    )

    # Panel 6: Exploration Decay & Learning Rate
    ax = axes[1, 2]
    _style_ax(ax, "Exploration Decay & Learning Rate", "Rate (%)", xlabel=x_label)
    d_flip = _series(metrics, lambda e: e["exploration"]["dirichlet_flip_rate"] * 100.0)
    puct_ov = _series(metrics, lambda e: e["exploration"]["puct_explore_override_rate"] * 100.0)
    _plot_with_roll(ax, x_vals, d_flip, "#ff7b72", "Noise Flipped #1 % (L)", window=win)
    _plot_with_roll(ax, x_vals, puct_ov, "#d2a8ff", "Exploration % (L)", linestyle="--", window=win)
    ax.set_ylim(0, 100)
    ax2 = ax.twinx()
    ax2.set_ylabel("Learning Rate (×10⁻³)", color="#79c0ff", fontsize=9.5)
    ax2.tick_params(colors="#79c0ff", labelsize=8.5)
    for spine in ax2.spines.values():
        spine.set_color("#30363d")
    lr_milli = _series(metrics, lambda e: float(e.get("lr", 0.0)) * 1e3)
    ax2.plot(x_vals, lr_milli, color="#79c0ff", linewidth=2.0, linestyle="-.", label="LR ×10⁻³ (R)")
    ax2.set_ylim(0, max(1.15, float(np.nanmax(lr_milli)) * 1.15) if np.any(np.isfinite(lr_milli)) else 1.2)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8.0, loc="upper right")

    avg_depth = float(np.nanmean(_series(metrics, lambda e: e["rollouts"].get("avg_depth"))))
    stats_txt = (
        f"Games: {total_games:,}  |  Buffer: {buf_size:,}\n"
        f"Throughput: {avg_pos_s:,.0f} pos/s  |  Depth: {avg_depth:.2f}\n"
        f"Avg GPU Batch: {avg_batch:.1f}  |  LR now: {float(last.get('lr', 0.0)):.2e}"
    )
    ax.text(
        0.03,
        0.04,
        stats_txt,
        transform=ax.transAxes,
        color="#c9d1d9",
        fontsize=8.2,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0d1117", edgecolor="#30363d", alpha=0.9),
        verticalalignment="bottom",
    )

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=180)
    plt.close(fig)

    if also_out is not None and also_out.resolve() != out_path.resolve():
        also_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_path, also_out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Los Alamos AlphaZero training metrics")
    parser.add_argument("--metrics", default="checkpoints/training_metrics.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--also-out", default=None)
    args = parser.parse_args()
    render_dashboard(
        Path(args.metrics),
        Path(args.out),
        Path(args.also_out) if args.also_out else None,
    )
    print(f"Saved plot to {args.out}")


if __name__ == "__main__":
    main()
