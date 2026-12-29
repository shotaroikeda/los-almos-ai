"""Render a 4-panel dark-mode diagnostic plot of v3 weights, attention heads, and policy gaps."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from los_alamos.alphazero.network import load_checkpoint
from los_alamos.alphazero.replay_buffer import ReplayBuffer
from los_alamos.engine import ACTION_TO_MOVE

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_PATH = REPO_ROOT / "checkpoints_v3" / "best.pt"
BUF_PATH = REPO_ROOT / "checkpoints_v3" / "replay_buffer.npz"
OUT_PATH = Path(
    "/Users/shotaroikeda/.gemini/antigravity/brain/0ba47345-daf8-4396-8260-1b022ced4e99/v3_weight_and_head_analysis.png"
)


def _style_ax(ax: plt.Axes, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor("#161b22")
    ax.grid(True, color="#2a3340", linestyle="--", linewidth=0.6, alpha=0.8)
    ax.set_title(title, color="#e6edf3", fontsize=11.5, fontweight="bold", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color="#8b949e", fontsize=9.5)
    if ylabel:
        ax.set_ylabel(ylabel, color="#8b949e", fontsize=9.5)
    ax.tick_params(colors="#8b949e", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#30363d")


def main() -> None:
    model, info = load_checkpoint(CKPT_PATH)
    model.eval()

    buf = ReplayBuffer.load(BUF_PATH)
    rng = np.random.default_rng(42)
    n_eval = min(2048, len(buf))
    states_u8, pi_np, mask_np, z_np, draw_u8 = buf.sample(
        n_eval, rng=rng, return_draw_masks=True
    )

    # --- Panel 1 data: Stem input importance |input * grad| (x1e4) on 512 replay positions ---
    s_n = 512
    x_s = torch.from_numpy(states_u8[:s_n].astype(np.float32))
    pi_s = torch.from_numpy(pi_np[:s_n])
    mask_s = torch.from_numpy(mask_np[:s_n].astype(np.float32))
    z_s = torch.from_numpy(z_np[:s_n])
    draw_s = torch.from_numpy(draw_u8[:s_n].astype(np.float32))

    tokens = x_s.permute(0, 2, 3, 1).reshape(s_n, 36, 10)
    empty = 1.0 - tokens.sum(dim=-1, keepdim=True)
    coords = model.coord_grid.expand(s_n, -1, -1)
    r_flat = torch.zeros((s_n, 36 * 36), dtype=torch.float32)
    r_flat.scatter_(1, model.action_flat_indices.unsqueeze(0).expand(s_n, -1), draw_s)
    r_mat = r_flat.view(s_n, 36, 36)
    stem_in = torch.cat([empty, tokens, coords, r_mat], dim=-1).detach().requires_grad_(True)

    def _fwd(si: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = model.stem_fc2(F.silu(model.stem_fc1(si)))
        for blk in model.blocks:
            h = blk(h)
        h = model.final_norm(h)
        qf, kt = model.policy_from(h), model.policy_to(h)
        gl = torch.matmul(qf, kt.transpose(-2, -1)) * model.policy_scale
        pl = gl.reshape(si.shape[0], 36 * 36).index_select(1, model.action_flat_indices) + model.action_bias
        v_sq = F.silu(model.value_sq_proj(h)).reshape(si.shape[0], -1)
        wdl = model.value_fc2(F.silu(model.value_fc1(v_sq)))
        return pl, wdl

    pl_s, wdl_s = _fwd(stem_in)
    mb = (mask_s > 0.5) | (pi_s > 0.0)
    logp = F.log_softmax(pl_s.masked_fill(~mb, -1e9), dim=-1)
    p_loss = -(pi_s * logp).sum(-1).mean()
    p_loss.backward(retain_graph=True)
    p_ig = (stem_in.detach().abs() * stem_in.grad.detach().abs()).mean(dim=(0, 1)) * 1e4
    stem_in.grad.zero_()

    wdl_tgt = torch.round(z_s).long().clamp(-1, 1) + 1
    v_loss = F.cross_entropy(wdl_s, wdl_tgt)
    v_loss.backward()
    v_ig = (stem_in.detach().abs() * stem_in.grad.detach().abs()).mean(dim=(0, 1)) * 1e4

    feat_labels = [
        "coord_y",
        "coord_x",
        "EMPTY",
        "opp_R",
        "own_R",
        "opp_P",
        "own_P",
        "own_Q",
        "opp_N",
        "own_N",
        "opp_Q",
        "opp_K",
        "own_K",
        "draw_36 (sum)",
    ]
    feat_idx = [12, 11, 0, 8, 3, 10, 5, 2, 9, 4, 7, 6, 1, None]
    pol_imp = [float(p_ig[13:].sum()) if idx is None else float(p_ig[idx]) for idx in feat_idx]
    val_imp = [float(v_ig[13:].sum()) if idx is None else float(v_ig[idx]) for idx in feat_idx]

    # --- Panel 2 & 3 data: Layer trunk RMS + 64 attention heads (B=256) ---
    b_n = 256
    xb = torch.from_numpy(states_u8[:b_n].astype(np.float32))
    db = torch.from_numpy(draw_u8[:b_n].astype(np.float32))
    trunk_rms: list[float] = []
    attn_rms: list[float] = []
    ffn_rms: list[float] = []
    head_rms_mat = np.zeros((model.num_layers, model.num_heads), dtype=np.float64)
    head_ent_mat = np.zeros((model.num_layers, model.num_heads), dtype=np.float64)

    with torch.inference_mode():
        tk = xb.permute(0, 2, 3, 1).reshape(b_n, 36, 10)
        h = model.embed_tokens(tk, draw_mask=db)
        for li, blk in enumerate(model.blocks):
            trunk_rms.append(float(h.pow(2).mean().sqrt()))
            n1 = blk.norm1(h)
            a = blk.attn
            q = a.q_norm(a.q_proj(n1).view(b_n, 36, a.num_heads, a.head_dim).transpose(1, 2))
            k = a.k_norm(a.k_proj(n1).view(b_n, 36, a.num_heads, a.head_dim).transpose(1, 2))
            v = a.v_proj(n1).view(b_n, 36, a.num_heads, a.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * a.scale + a.pos_bias
            attn = torch.softmax(scores, dim=-1)
            ent = -(attn * attn.clamp_min(1e-12).log()).sum(-1).mean(dim=(0, 2))
            hv = torch.matmul(attn, v)
            wo = a.o_proj.weight
            for hi in range(a.num_heads):
                sl = slice(hi * a.head_dim, (hi + 1) * a.head_dim)
                contrib = hv[:, hi] @ wo[:, sl].T
                head_rms_mat[li, hi] = float(contrib.pow(2).mean().sqrt())
                head_ent_mat[li, hi] = float(ent[hi])
            a_out = a.o_proj(hv.transpose(1, 2).contiguous().view(b_n, 36, a.d_model))
            attn_rms.append(float(a_out.pow(2).mean().sqrt()))
            h = h + a_out
            f_out = blk.ffn(blk.norm2(h))
            ffn_rms.append(float(f_out.pow(2).mean().sqrt()))
            h = h + f_out

    # --- Panel 4 data: Policy Top-1 & KL breakdown (N=2048) ---
    x_all = torch.from_numpy(states_u8.astype(np.float32))
    pi_all = torch.from_numpy(pi_np)
    m_all = torch.from_numpy(mask_np.astype(np.float32))
    d_all = torch.from_numpy(draw_u8.astype(np.float32))
    with torch.inference_mode():
        pl_all, _ = model(x_all, draw_mask=d_all)
        mb_all = (m_all > 0.5) | (pi_all > 0.0)
        mpl = pl_all.masked_fill(~mb_all, -1e9)
        lp_all = F.log_softmax(mpl, dim=-1)
        ce_all = -(pi_all * lp_all).sum(-1)
        ent_all = -(pi_all * pi_all.clamp_min(1e-12).log()).sum(-1)
        kl_all = (ce_all - ent_all).clamp_min(0.0).numpy()
        pred_a = mpl.argmax(-1).numpy()
        tgt_a = pi_all.argmax(-1).numpy()
        hits = (pred_a == tgt_a).astype(np.float32)

    groups: dict[str, list[int]] = {
        "Capture": [],
        "Quiet": [],
        "King": [],
        "Pawn": [],
        "Knight": [],
        "Rook": [],
        "Queen": [],
    }
    pnames = ["King", "Queen", "Rook", "Knight", "Pawn"]
    for i in range(n_eval):
        st = states_u8[i]
        mv = ACTION_TO_MOVE[int(tgt_a[i])]
        fy, fx = mv.from_sq // 6, mv.from_sq % 6
        ty, tx = mv.to_sq // 6, mv.to_sq % 6
        p_idx = -1
        for p in range(5):
            if st[p, fy, fx] > 0:
                p_idx = p
                break
        if p_idx >= 0:
            groups[pnames[p_idx]].append(i)
        is_cap = st[5:, ty, tx].sum() > 0
        is_promo = p_idx == 4 and ty == 5
        if is_cap:
            groups["Capture"].append(i)
        elif not is_promo:
            groups["Quiet"].append(i)

    g_labels = ["Capture", "Quiet", "King", "Pawn", "Knight", "Rook", "Queen"]
    g_top1 = [float(hits[groups[k]].mean() * 100.0) for k in g_labels]
    g_kl = [float(kl_all[groups[k]].mean()) for k in g_labels]
    g_counts = [len(groups[k]) for k in g_labels]

    # --- Plot 2x2 Dark-Mode Figure ---
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), dpi=180)
    fig.patch.set_facecolor("#0d1117")
    fig.suptitle(
        f"Los Alamos AlphaZero v3 Weight, Attention-Head & Policy-Gap Analysis  |  Epoch {info['iteration']} · 2.00 hr · medium · draw49+qknorm",
        color="#e6edf3",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )

    # Panel 1: Stem Input Importance
    ax = axes[0, 0]
    _style_ax(
        ax,
        "Stem Input Importance (|input × grad| × 10⁴, n=512)",
        xlabel="Mean |input × grad| × 10⁴",
    )
    y_pos = np.arange(len(feat_labels))[::-1]
    bh = 0.36
    ax.barh(y_pos + bh / 2, val_imp, height=bh, color="#3fb950", alpha=0.9, label="Value Head (WDL CE)")
    ax.barh(y_pos - bh / 2, pol_imp, height=bh, color="#4c9aff", alpha=0.9, label="Policy Head (Masked CE)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feat_labels, color="#e6edf3", fontsize=8.5)
    ax.legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8.3, loc="lower right")
    ax.text(
        0.51,
        0.24,
        "coord_y is 3.6× > coord_x (pol)\ndraw_36 sum ≈ 0.00 (sparse!)",
        transform=ax.transAxes,
        color="#ffa657",
        fontsize=8.2,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#0d1117", edgecolor="#30363d", alpha=0.92),
    )

    # Panel 2: Residual Trunk RMS vs Sublayer RMS
    ax = axes[0, 1]
    _style_ax(
        ax,
        "Residual Trunk vs. Sublayer Output RMS (L0–L7)",
        xlabel="Transformer Layer",
        ylabel="Empirical Activation RMS (B=256)",
    )
    lx = np.arange(model.num_layers)
    bw = 0.26
    ax.bar(lx - bw, trunk_rms, width=bw, color="#58a6ff", alpha=0.88, label="Trunk Input RMS")
    ax.bar(lx, attn_rms, width=bw, color="#b388ff", alpha=0.88, label="Attn Output RMS")
    ax.bar(lx + bw, ffn_rms, width=bw, color="#ff7b72", alpha=0.88, label="FFN Output RMS")
    ax.set_xticks(lx)
    ax.set_xticklabels([f"L{i}" for i in lx], color="#e6edf3", fontsize=9)
    ax.annotate(
        f"L0 FFN = {ffn_rms[0]:.1f}\n(trunk 0.62 → 52.3)",
        xy=(0 + bw, ffn_rms[0]),
        xytext=(-0.32, 60.5),
        color="#ff7b72",
        fontsize=8.0,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#ff7b72", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#0d1117", edgecolor="#ff7b72", alpha=0.95),
    )
    ax.annotate(
        "L1–L5 FFNs only\n1.0–2.1 RMS (2–4%)",
        xy=(2 + bw, ffn_rms[2]),
        xytext=(1.75, 22.0),
        color="#ffa657",
        fontsize=8.0,
        family="monospace",
        arrowprops=dict(arrowstyle="->", color="#ffa657", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#0d1117", edgecolor="#30363d", alpha=0.95),
    )
    ax.set_ylim(0, 82)
    ax.legend(
        facecolor="#0d1117",
        edgecolor="#30363d",
        labelcolor="#e6edf3",
        fontsize=8.1,
        loc="upper right",
        ncol=3,
    )

    # Panel 3: 8x8 Attention Head Heatmap (RMS + Entropy)
    ax = axes[1, 0]
    _style_ax(
        ax,
        "64 Attention Heads: Output RMS & Entropy H (nats)",
        xlabel="Head Index",
        ylabel="Layer",
    )
    ax.grid(False)
    im = ax.imshow(head_rms_mat, cmap="magma", aspect="auto", vmin=0.0, vmax=float(head_rms_mat.max()))
    ax.set_xticks(range(model.num_heads))
    ax.set_xticklabels([f"H{h}" for h in range(model.num_heads)], color="#e6edf3", fontsize=8.5)
    ax.set_yticks(range(model.num_layers))
    ax.set_yticklabels([f"L{l}" for l in range(model.num_layers)], color="#e6edf3", fontsize=8.5)
    vmax = float(head_rms_mat.max())
    for li in range(model.num_layers):
        for hi in range(model.num_heads):
            r = head_rms_mat[li, hi]
            e = head_ent_mat[li, hi]
            txt_c = "#0d1117" if r > vmax * 0.58 else "#e6edf3"
            ax.text(
                hi,
                li,
                f"{r:.1f}\nH={e:.2f}",
                ha="center",
                va="center",
                color=txt_c,
                fontsize=6.9,
                fontweight="bold" if r > 4.5 or e < 1.1 else "normal",
            )
    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label("Head Residual RMS", color="#8b949e", fontsize=8.5)
    cbar.ax.tick_params(colors="#8b949e", labelsize=8)

    # Panel 4: Policy Top-1 Accuracy & True KL Breakdown
    ax = axes[1, 1]
    _style_ax(
        ax,
        "Policy Gaps: Top-1 Acc (↑) & True KL (↓) (n=2,048)",
        ylabel="Top-1 Accuracy (%)",
    )
    gx = np.arange(len(g_labels))
    bar_colors = ["#3fb950", "#ff7b72", "#4c9aff", "#4c9aff", "#58a6ff", "#ffa657", "#f85149"]
    bars = ax.bar(gx, g_top1, width=0.58, color=bar_colors, alpha=0.88, label="Top-1 Acc % (L)")
    ax.set_xticks(gx)
    ax.set_xticklabels([f"{lbl}\n(n={c})" for lbl, c in zip(g_labels, g_counts)], color="#e6edf3", fontsize=8.0)
    ax.set_ylim(0, 96)
    ax.axvline(1.5, color="#30363d", linestyle=":", linewidth=1.3)
    for b_rect, t1 in zip(bars, g_top1):
        ax.text(
            b_rect.get_x() + b_rect.get_width() / 2,
            t1 + 1.8,
            f"{t1:.1f}%",
            ha="center",
            va="bottom",
            color="#e6edf3",
            fontsize=7.6,
            fontweight="bold",
        )
    ax2 = ax.twinx()
    ax2.set_ylabel("Mean Policy KL (nats)", color="#e3b341", fontsize=9.5)
    ax2.tick_params(colors="#e3b341", labelsize=8.5)
    for spine in ax2.spines.values():
        spine.set_color("#30363d")
    ax2.plot(gx, g_kl, color="#e3b341", marker="o", linewidth=2.2, markersize=6, label="Mean KL (R)")
    ax2.set_ylim(0.0, 0.44)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8.2, loc="upper left")

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, facecolor=fig.get_facecolor(), dpi=180)
    plt.close(fig)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
