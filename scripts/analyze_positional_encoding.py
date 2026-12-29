"""Analyze converged positional & spatial weights in LosAlamosTransformerNet checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from los_alamos.alphazero import load_checkpoint

FILES = ["a", "b", "c", "d", "e", "f"]
RANKS_DESC = ["6", "5", "4", "3", "2", "1"]


def _style_board_ax(ax: plt.Axes, title: str) -> None:
    ax.set_facecolor("#161b22")
    ax.set_title(title, color="#e6edf3", fontsize=11.2, fontweight="bold", pad=9)
    ax.set_xticks(range(6))
    ax.set_xticklabels(FILES, color="#c9d1d9", fontsize=9.5, fontweight="bold")
    ax.set_yticks(range(6))
    ax.set_yticklabels(RANKS_DESC, color="#c9d1d9", fontsize=9.5, fontweight="bold")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_color("#30363d")


def _annotate_grid(ax: plt.Axes, grid_rank_desc: np.ndarray, fmt: str, cmap_mid: float | None = None, highlight_xy: tuple[int, int] | None = None) -> None:
    vmin = float(np.min(grid_rank_desc))
    vmax = float(np.max(grid_rank_desc))
    span = max(1e-9, vmax - vmin)
    for r in range(6):
        for c in range(6):
            val = float(grid_rank_desc[r, c])
            if cmap_mid is not None:
                norm_dist = abs(val - cmap_mid) / max(1e-9, max(abs(vmax - cmap_mid), abs(cmap_mid - vmin)))
                color = "#ffffff" if norm_dist > 0.45 else "#11161c"
            else:
                norm = (val - vmin) / span
                color = "#11161c" if norm > 0.58 else "#e6edf3"
            if highlight_xy is not None and (c, r) == highlight_xy:
                txt = f"K\n{val:{fmt}}"
                rect = plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor="#f2c94c", linewidth=2.6)
                ax.add_patch(rect)
                ax.text(c, r, txt, ha="center", va="center", color="#f2c94c", fontsize=7.6, fontweight="bold")
            else:
                ax.text(c, r, f"{val:{fmt}}", ha="center", va="center", color=color, fontsize=8.3, fontweight="bold")


def render_analysis(ckpt_path: Path, early_ckpt_path: Path, out_path: Path) -> None:
    m_early, i_early = load_checkpoint(early_ckpt_path, device="cpu")
    m_best, i_best = load_checkpoint(ckpt_path, device="cpu")
    ep0 = int(i_early.get("iteration", 5))
    ep1 = int(i_best.get("iteration", 0))

    pe0 = m_early.pos_emb.detach()[0].float().numpy()  # [36, d]
    pe1 = m_best.pos_emb.detach()[0].float().numpy()
    mean_cos = float(
        np.mean(
            np.sum(pe0 * pe1, axis=-1)
            / np.maximum(1e-9, np.linalg.norm(pe0, axis=-1) * np.linalg.norm(pe1, axis=-1))
        )
    )
    drift_pct = (
        np.linalg.norm(pe1 - pe0, axis=-1) / np.maximum(1e-9, np.linalg.norm(pe0, axis=-1)) * 100.0
    ).reshape(6, 6)[::-1]  # flip so rank 6 is top row

    # Layer 0 Head 1 pos_bias from King square d1 (x=3, y=0 -> sq=3)
    pb_all = torch.stack([blk.attn.pos_bias.detach()[0].float() for blk in m_best.blocks]).numpy()  # [L, H, 36, 36]
    d1_sq = 3
    d1_bias = pb_all[0, 1, d1_sq].reshape(6, 6)[::-1]

    # Value head per-square sensitivity: value_fc1.weight [128, 36 * 32]
    v_channels = int(m_best.value_channels)
    vw = m_best.value_fc1.weight.detach().float().numpy().reshape(m_best.value_hidden, 36, v_channels)
    v_imp = np.linalg.norm(vw, axis=(0, 2)).reshape(6, 6)[::-1]

    # Chess geometry RMS magnitude of pos_bias across layers
    geom_masks: dict[str, list[tuple[int, int]]] = {
        "King step (d=1)": [],
        "Knight jump": [],
        "Orthogonal ray (d>=2)": [],
        "Diagonal ray (d>=2)": [],
        "Self (i=j)": [],
    }
    for i in range(36):
        xi, yi = i % 6, i // 6
        for j in range(36):
            xj, yj = j % 6, j // 6
            dx, dy = abs(xi - xj), abs(yi - yj)
            if dx == 0 and dy == 0:
                geom_masks["Self (i=j)"].append((i, j))
            elif max(dx, dy) == 1:
                geom_masks["King step (d=1)"].append((i, j))
            elif (dx, dy) in ((1, 2), (2, 1)):
                geom_masks["Knight jump"].append((i, j))
            elif dx == 0 or dy == 0:
                geom_masks["Orthogonal ray (d>=2)"].append((i, j))
            elif dx == dy:
                geom_masks["Diagonal ray (d>=2)"].append((i, j))

    n_layers = pb_all.shape[0]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11), dpi=180)
    fig.patch.set_facecolor("#0d1117")
    fig.suptitle(
        f"Converged Positional & Spatial Weights — {ckpt_path.name} (Epoch {ep1}) vs {early_ckpt_path.name} (Epoch {ep0})",
        color="#e6edf3",
        fontsize=13.5,
        fontweight="bold",
        y=0.972,
    )

    # Panel 1: pos_emb drift (%)
    ax = axes[0, 0]
    _style_board_ax(ax, f"1. pos_emb Drift % (ep {ep0} → {ep1}, mean cos = {mean_cos:.4f})")
    im1 = ax.imshow(drift_pct, cmap="viridis", aspect="equal")
    _annotate_grid(ax, drift_pct, ".1f")
    cb1 = fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)
    cb1.set_label("% L2 change", color="#8b949e", fontsize=8.8)
    cb1.ax.tick_params(colors="#8b949e", labelsize=8)

    # Panel 2: Layer 0 Head 1 pos_bias from d1
    ax = axes[0, 1]
    _style_board_ax(ax, "2. Layer 0 Head 1 pos_bias From King Square d1")
    vmax_abs = float(np.max(np.abs(d1_bias)))
    im2 = ax.imshow(d1_bias, cmap="coolwarm", vmin=-vmax_abs, vmax=vmax_abs, aspect="equal")
    _annotate_grid(ax, d1_bias, "+.2f", cmap_mid=0.0, highlight_xy=(3, 5))
    cb2 = fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)
    cb2.set_label("Attention logit bias", color="#8b949e", fontsize=8.8)
    cb2.ax.tick_params(colors="#8b949e", labelsize=8)

    # Panel 3: Value head per-square sensitivity
    ax = axes[1, 0]
    _style_board_ax(ax, "3. Value Head (value_fc1) L2 Sensitivity by Square")
    im3 = ax.imshow(v_imp, cmap="magma", aspect="equal")
    _annotate_grid(ax, v_imp, ".2f")
    cb3 = fig.colorbar(im3, ax=ax, fraction=0.046, pad=0.04)
    cb3.set_label("Frobenius norm ||W[:, sq, :]||", color="#8b949e", fontsize=8.8)
    cb3.ax.tick_params(colors="#8b949e", labelsize=8)

    # Panel 4: pos_bias RMS magnitude across layers by chess geometry
    ax = axes[1, 1]
    ax.set_facecolor("#161b22")
    ax.grid(True, axis="y", color="#2a3340", linestyle="--", linewidth=0.7, alpha=0.85)
    ax.set_title("4. pos_bias RMS Magnitude by Chess Geometry (Layers 0–7)", color="#e6edf3", fontsize=11.2, fontweight="bold", pad=9)
    xs = np.arange(n_layers)
    colors = ["#4c9aff", "#b388ff", "#3fb950", "#e3b341", "#ff7b72"]
    width = 0.16
    for idx, (label, pairs) in enumerate(geom_masks.items()):
        ii = [p[0] for p in pairs]
        jj = [p[1] for p in pairs]
        rms_vals = [float(np.sqrt(np.mean(pb_all[l, :, ii, jj] ** 2))) for l in range(n_layers)]
        ax.bar(xs + (idx - 2) * width, rms_vals, width=width, color=colors[idx], label=label, alpha=0.92)
    ax.axhline(0.020, color="#c9d1d9", linestyle=":", linewidth=1.3, label="Init std = 0.020")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"L{l}" for l in range(n_layers)], color="#c9d1d9", fontsize=9)
    ax.set_ylabel("RMS |pos_bias|", color="#8b949e", fontsize=9.5)
    ax.tick_params(axis="y", colors="#8b949e", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#30363d")
    ax.legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=7.8, loc="upper right")

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor(), dpi=180)
    plt.close(fig)
    print(f"Saved positional encoding analysis to {out_path} (ep {ep0} -> {ep1}, mean_cos={mean_cos:.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze converged positional encodings")
    parser.add_argument("--ckpt", default="checkpoints/best.pt")
    parser.add_argument("--early-ckpt", default="checkpoints/iter_005.pt")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    render_analysis(Path(args.ckpt), Path(args.early_ckpt), Path(args.out))


if __name__ == "__main__":
    main()
