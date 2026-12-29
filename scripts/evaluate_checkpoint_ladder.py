"""Evaluate W/L/D and Bradley-Terry Elo across saved milestone checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from los_alamos.alphazero.arena import ArenaResult
from los_alamos.alphazero.mcts import (
    BranchingMCTS,
    MCTSNode,
    advance_tree,
    attach_immediate_terminals,
    expand_win_in_one_leaf,
    masked_softmax_priors,
    scan_immediate_move_outcomes,
    select_action,
    winning_immediate_moves,
)
from los_alamos.alphazero.network import (
    EvalCache,
    EvalRequest,
    NeuralEvaluator,
    load_checkpoint,
    select_device,
)
from los_alamos.engine import Board, BoardState, GameTermination, Move, Player, all_legal_moves, evaluate_termination

REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = REPO_ROOT / "checkpoints"
DEFAULT_JSON_OUT = CKPT_DIR / "checkpoint_convergence_arena.json"
DEFAULT_PNG_OUT = Path(
    "/Users/shotaroikeda/.gemini/antigravity/brain/0ba47345-daf8-4396-8260-1b022ced4e99/checkpoint_convergence_2h.png"
)

MILESTONES: list[tuple[str, int]] = [
    ("iter_000.pt", 0),
    ("iter_040.pt", 40),
    ("iter_085.pt", 85),
    ("iter_150.pt", 150),
    ("iter_250.pt", 250),
    ("iter_300.pt", 300),
    ("iter_450.pt", 450),
    ("iter_600.pt", 600),
    ("iter_725.pt", 725),
    ("best.pt", 882),
]


def load_elapsed_hours_by_iter(metrics_path: Path) -> dict[int, float]:
    """Reconstruct monotonic cumulative elapsed hours across resumed training segments."""
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    by_iter: dict[int, float] = {0: 0.0}
    offset = 0.0
    prev = 0.0
    for i, entry in enumerate(metrics):
        s = float(entry["total_elapsed_sec"])
        if i > 0 and s + offset < prev:
            offset = prev
        cum = s + offset
        prev = cum
        by_iter[int(entry["iteration"])] = cum / 3600.0
    return by_iter


@dataclass(slots=True)
class _GameSlot:
    game_idx: int
    cand_color: Player
    state: BoardState
    visited: set[BoardState] = field(default_factory=set)
    move_history: list[Move] = field(default_factory=list)
    cand_root: MCTSNode | None = None
    base_root: MCTSNode | None = None
    sims_done: int = 0
    done: bool = False
    winner: Player | None = None
    # Per-step pending state
    active_is_cand: bool = True
    pending_root_idx: int | None = None
    pending_root_legal: list[Move] | None = None
    pending_root_imm_terms: dict[Move, tuple[float, GameTermination]] | None = None
    pending_leaf_indices: list[int] = field(default_factory=list)
    pending_leaf_paths: list[list[MCTSNode]] = field(default_factory=list)
    pending_leaf_legals: list[list[Move]] = field(default_factory=list)
    pending_leaf_imm_terms: list[dict[Move, tuple[float, GameTermination]]] = field(default_factory=list)
    in_flight_vl_paths: list[list[MCTSNode]] = field(default_factory=list)

    def clear_pending(self) -> None:
        self.pending_root_idx = None
        self.pending_root_legal = None
        self.pending_root_imm_terms = None
        self.pending_leaf_indices.clear()
        self.pending_leaf_paths.clear()
        self.pending_leaf_legals.clear()
        self.pending_leaf_imm_terms.clear()
        self.in_flight_vl_paths.clear()


def run_batched_arena(
    candidate: NeuralEvaluator,
    baseline: NeuralEvaluator,
    *,
    num_games: int = 20,
    simulations: int = 64,
    c_puct: float = 1.5,
    leaves_per_game: int = 16,
    opening_temp_plies: int = 4,
    opening_temperature: float = 0.35,
    seed: int = 42,
) -> ArenaResult:
    """Run all `num_games` alternating-color games concurrently, batching GPU leaf evals.

    Follows the exact rules and PUCT selection logic of `los_alamos.alphazero.arena.run_arena`.
    """
    rng = np.random.default_rng(seed)
    cand_mcts = BranchingMCTS(candidate, c_puct=c_puct, batch_size=leaves_per_game)
    base_mcts = BranchingMCTS(baseline, c_puct=c_puct, batch_size=leaves_per_game)

    slots: list[_GameSlot] = []
    for g in range(num_games):
        cand_color = Player.WHITE if g % 2 == 0 else Player.BLACK
        state = BoardState(Board.los_alamos(), Player.WHITE)
        slots.append(
            _GameSlot(
                game_idx=g,
                cand_color=cand_color,
                state=state,
                cand_root=cand_mcts.make_root(state, ply=0),
                base_root=base_mcts.make_root(state, ply=0),
            )
        )

    def _finish_game_move(slot: _GameSlot) -> None:
        mcts = cand_mcts if slot.active_is_cand else base_mcts
        root = slot.cand_root if slot.active_is_cand else slot.base_root
        assert root is not None
        if root.is_terminal and root.termination is not None:
            slot.done = True
            slot.winner = root.termination.winner
            return

        ply = len(slot.move_history)
        temp = opening_temperature if ply < opening_temp_plies else 0.0
        move, _ = select_action(root, temperature=temp, rng=rng)
        slot.visited.add(slot.state)
        slot.move_history.append(move)
        slot.state = slot.state.make_move(move)
        slot.cand_root = advance_tree(slot.cand_root, move)
        slot.base_root = advance_tree(slot.base_root, move)
        slot.sims_done = 0

    while True:
        cand_reqs: list[EvalRequest] = []
        base_reqs: list[EvalRequest] = []
        active_slots: list[_GameSlot] = []

        for slot in slots:
            if slot.done:
                continue

            # Start of ply termination check (only when no sims have run on current ply)
            if slot.sims_done == 0:
                term = evaluate_termination(slot.state, slot.visited, move_history=slot.move_history)
                if term is not None:
                    slot.done = True
                    slot.winner = term.winner
                    continue
                slot.active_is_cand = slot.state.player == slot.cand_color

            is_cand = slot.active_is_cand
            mcts = cand_mcts if is_cand else base_mcts
            reqs = cand_reqs if is_cand else base_reqs
            root = slot.cand_root if is_cand else slot.base_root
            if root is None:
                root = mcts.make_root(slot.state, ply=len(slot.move_history))
                if is_cand:
                    slot.cand_root = root
                else:
                    slot.base_root = root

            slot.clear_pending()

            if root.is_terminal:
                slot.done = True
                slot.winner = root.termination.winner if root.termination is not None else None
                continue

            # Queue root expansion if needed (matches BranchingMCTS._expand_root_if_needed)
            if not root.is_expanded:
                legal = all_legal_moves(root.state.board, root.state.player)
                term = evaluate_termination(
                    root.state,
                    slot.visited,
                    move_history=slot.move_history,
                    legal_moves=legal,
                )
                if term is not None:
                    root.is_terminal = True
                    root.terminal_value = term.value_for(root.state.player)
                    root.termination = term
                    root.visit_count += 1
                    root.value_sum += root.terminal_value
                    slot.done = True
                    slot.winner = term.winner
                    continue

                draw_actions, imm_terms = scan_immediate_move_outcomes(root.state, legal, slot.visited)
                slot.pending_root_idx = len(reqs)
                slot.pending_root_legal = legal
                slot.pending_root_imm_terms = imm_terms
                reqs.append(EvalRequest(root.state.board, root.state.player, draw_actions=draw_actions))
                active_slots.append(slot)
                continue

            if slot.sims_done >= simulations:
                _finish_game_move(slot)
                continue

            # Collect up to `leaves_per_game` virtual-loss paths for this game
            cur_batch = min(leaves_per_game, simulations - slot.sims_done)
            pending_leaf_ids: set[int] = set()

            for _ in range(cur_batch):
                node = root
                path: list[MCTSNode] = [root]
                path_visited: set[BoardState] = set()
                path_moves: list[Move] = list(slot.move_history)

                node.virtual_loss += 1
                slot.in_flight_vl_paths.append(path)

                while node.is_expanded and not node.is_terminal:
                    move, _ = mcts._select_child_move(node)
                    path_visited.add(node.state)
                    path_moves.append(move)

                    child = node.children.get(move)
                    if child is None:
                        next_state = node.state.make_move(move)
                        child = MCTSNode(state=next_state, ply=node.ply + 1)
                        node.children[move] = child

                    child.virtual_loss += 1
                    path.append(child)
                    node = child

                if node.is_terminal:
                    mcts._release_virtual_loss(path)
                    slot.in_flight_vl_paths.pop()
                    mcts._backup_path(path, node.terminal_value)
                    slot.sims_done += 1
                    continue

                if id(node) in pending_leaf_ids:
                    continue

                legal = all_legal_moves(node.state.board, node.state.player)
                term = evaluate_termination(
                    node.state,
                    slot.visited | path_visited,
                    move_history=path_moves,
                    legal_moves=legal,
                )
                if term is not None:
                    node.is_terminal = True
                    node.terminal_value = term.value_for(node.state.player)
                    node.termination = term
                    mcts._release_virtual_loss(path)
                    slot.in_flight_vl_paths.pop()
                    mcts._backup_path(path, node.terminal_value)
                    slot.sims_done += 1
                    continue

                draw_actions, imm_terms = scan_immediate_move_outcomes(
                    node.state, legal, slot.visited | path_visited
                )
                win_moves = winning_immediate_moves(imm_terms)
                if win_moves:
                    expand_win_in_one_leaf(node, legal, imm_terms, win_moves)
                    mcts._release_virtual_loss(path)
                    slot.in_flight_vl_paths.pop()
                    mcts._backup_path(path, mcts.gamma)
                    slot.sims_done += 1
                    continue
                pending_leaf_ids.add(id(node))
                slot.pending_leaf_indices.append(len(reqs))
                slot.pending_leaf_paths.append(path)
                slot.pending_leaf_legals.append(legal)
                slot.pending_leaf_imm_terms.append(imm_terms)
                reqs.append(EvalRequest(node.state.board, node.state.player, draw_actions=draw_actions))

            if not slot.pending_leaf_indices:
                for path in slot.in_flight_vl_paths:
                    mcts._release_virtual_loss(path)
                slot.in_flight_vl_paths.clear()
                if slot.sims_done >= simulations:
                    _finish_game_move(slot)
                continue

            active_slots.append(slot)

        if not active_slots:
            if all(s.done for s in slots):
                break
            continue

        # Submit both model batches before finishing either to maximize MPS overlap
        cand_in_flight = candidate.submit_batch(cand_reqs) if cand_reqs else None
        base_in_flight = baseline.submit_batch(base_reqs) if base_reqs else None
        cand_outputs = candidate.finish_batch(cand_in_flight) if cand_in_flight is not None else []
        base_outputs = baseline.finish_batch(base_in_flight) if base_in_flight is not None else []

        for slot in active_slots:
            is_cand = slot.active_is_cand
            mcts = cand_mcts if is_cand else base_mcts
            outputs = cand_outputs if is_cand else base_outputs
            root = slot.cand_root if is_cand else slot.base_root
            assert root is not None

            if slot.pending_root_idx is not None and slot.pending_root_legal is not None:
                logits, val = outputs[slot.pending_root_idx]
                priors = masked_softmax_priors(logits, slot.pending_root_legal, root.state.player)
                root.raw_priors = dict(priors)
                root.priors = dict(priors)
                root.is_expanded = True
                root.visit_count += 1
                root.value_sum += val
                if slot.pending_root_imm_terms:
                    attach_immediate_terminals(root, slot.pending_root_imm_terms)
                slot.clear_pending()
                continue

            for req_idx, path, legal, imm_terms in zip(
                slot.pending_leaf_indices,
                slot.pending_leaf_paths,
                slot.pending_leaf_legals,
                slot.pending_leaf_imm_terms,
            ):
                logits, val = outputs[req_idx]
                leaf = path[-1]
                priors = masked_softmax_priors(logits, legal, leaf.state.player)
                leaf.raw_priors = dict(priors)
                leaf.priors = dict(priors)
                leaf.is_expanded = True
                if imm_terms:
                    attach_immediate_terminals(leaf, imm_terms)
                mcts._backup_path(path, val)
                slot.sims_done += 1

            for path in slot.in_flight_vl_paths:
                mcts._release_virtual_loss(path)
            slot.clear_pending()

            if slot.sims_done >= simulations:
                _finish_game_move(slot)

    cand_wins = 0
    base_wins = 0
    draws = 0
    total_plies = 0
    for slot in slots:
        total_plies += len(slot.move_history)
        if slot.winner is None:
            draws += 1
        elif slot.winner == slot.cand_color:
            cand_wins += 1
        else:
            base_wins += 1

    score = (cand_wins + 0.5 * draws) / num_games
    return ArenaResult(
        games=num_games,
        candidate_wins=cand_wins,
        baseline_wins=base_wins,
        draws=draws,
        score=score,
        promoted=score >= 0.55,
        avg_plies=total_plies / num_games,
    )


def fit_bradley_terry_elo(
    player_names: list[str],
    matches: list[dict],
    *,
    anchor_name: str = "iter_000.pt",
    l2_reg: float = 1e-4,
    max_iter: int = 200,
    tol: float = 1e-11,
) -> tuple[dict[str, float], dict[str, float]]:
    """Fit L2-regularized maximum-likelihood Bradley-Terry Elo ratings via damped Newton."""
    n = len(player_names)
    idx = {name: i for i, name in enumerate(player_names)}
    games = np.zeros((n, n), dtype=np.float64)
    score_sum = np.zeros((n, n), dtype=np.float64)

    for m in matches:
        i = idx[m["candidate"]]
        j = idx[m["baseline"]]
        w = float(m["candidate_wins"])
        l = float(m["baseline_wins"])
        d = float(m["draws"])
        s = w + 0.5 * d
        g = w + l + d
        games[i, j] += g
        games[j, i] += g
        score_sum[i, j] += s
        score_sum[j, i] += g - s

    theta = np.zeros(n, dtype=np.float64)
    eye = np.eye(n, dtype=np.float64)

    def _nll(t: np.ndarray) -> float:
        diff = t[:, None] - t[None, :]
        # log(1 + exp(diff)) stable
        log1p = np.logaddexp(0.0, diff)
        # Upper triangle only to avoid double-counting pairs
        iu = np.triu_indices(n, k=1)
        g_u = games[iu]
        s_u = score_sum[iu]
        ll = np.sum(s_u * diff[iu] - g_u * log1p[iu])
        return float(-ll + 0.5 * l2_reg * np.sum(t * t))

    for _ in range(max_iter):
        diff = theta[:, None] - theta[None, :]
        # sigmoid(diff)
        p = np.where(diff >= 0.0, 1.0 / (1.0 + np.exp(-diff)), np.exp(diff) / (1.0 + np.exp(diff)))
        grad = np.sum(games * p - score_sum, axis=1) + l2_reg * theta
        grad_norm = float(np.max(np.abs(grad)))
        if grad_norm < tol:
            break

        w_mat = games * p * (1.0 - p)
        hess = np.diag(np.sum(w_mat, axis=1) + l2_reg) - w_mat
        step = np.linalg.solve(hess + 1e-12 * eye, grad)

        cur_nll = _nll(theta)
        alpha = 1.0
        while alpha > 1e-8:
            cand = theta - alpha * step
            if _nll(cand) <= cur_nll + 1e-12:
                theta = cand
                break
            alpha *= 0.5
        else:
            theta = theta - alpha * step

    # Verify convergence and compute approximate diagonal SEs from inverse Fisher information
    diff = theta[:, None] - theta[None, :]
    p = np.where(diff >= 0.0, 1.0 / (1.0 + np.exp(-diff)), np.exp(diff) / (1.0 + np.exp(diff)))
    grad = np.sum(games * p - score_sum, axis=1) + l2_reg * theta
    if float(np.max(np.abs(grad))) > 1e-6:
        raise RuntimeError(f"Bradley-Terry optimization did not converge (max grad={np.max(np.abs(grad)):.3e})")

    w_mat = games * p * (1.0 - p)
    hess = np.diag(np.sum(w_mat, axis=1) + l2_reg) - w_mat
    # Variance of (theta_i - theta_anchor)
    anchor_idx = idx[anchor_name]
    cov = np.linalg.inv(hess)
    scale = 400.0 / math.log(10.0)
    theta_shifted = theta - theta[anchor_idx]

    elos: dict[str, float] = {}
    ses: dict[str, float] = {}
    for name, i in idx.items():
        elos[name] = float(theta_shifted[i] * scale)
        if i == anchor_idx:
            ses[name] = 0.0
        else:
            var = max(0.0, cov[i, i] + cov[anchor_idx, anchor_idx] - 2.0 * cov[i, anchor_idx])
            ses[name] = float(math.sqrt(var) * scale)
    return elos, ses


def render_convergence_plot(data: dict, out_png: Path) -> None:
    milestones = data["milestones"]
    stepwise = data["stepwise_ladder"]
    gauntlet = data["gauntlet_vs_best"]

    hours = np.array([m["elapsed_hours"] for m in milestones], dtype=np.float64)
    elos = np.array([m["elo"] for m in milestones], dtype=np.float64)
    elo_ses = np.array([m.get("elo_se", 0.0) for m in milestones], dtype=np.float64)
    iters = [m["iteration"] for m in milestones]

    fig, (ax_elo, ax_sc) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=180)
    fig.patch.set_facecolor("#0d1117")
    cfg = data["settings"]
    fig.suptitle(
        "Los Alamos AlphaZero — Checkpoint Strength Convergence  |  "
        f"{cfg['games_per_pairing']} games/pair · {cfg['simulations']} sims · c_puct={cfg['c_puct']} · "
        f"bf16 · Bradley-Terry MLE (iter_000 = 0 Elo)",
        color="#e6edf3",
        fontsize=12.2,
        fontweight="bold",
        y=0.968,
    )

    for ax in (ax_elo, ax_sc):
        ax.set_facecolor("#161b22")
        ax.grid(True, color="#2a3340", linestyle="--", linewidth=0.7, alpha=0.85)
        ax.tick_params(colors="#8b949e", labelsize=8.8)
        ax.set_xlabel("Elapsed Training Hours", color="#8b949e", fontsize=9.8)
        for spine in ax.spines.values():
            spine.set_color("#30363d")
        ax.axvline(2.0, color="#f0883e", linestyle="--", linewidth=1.4, alpha=0.9, zorder=2)

    # Left Panel: Fitted Elo vs Elapsed Hours
    ax_elo.set_title("Fitted Bradley-Terry Elo Rating", color="#e6edf3", fontsize=11.5, fontweight="bold", pad=8)
    ax_elo.set_ylabel("Elo Rating (anchored: iter_000 = 0)", color="#8b949e", fontsize=9.8)

    ax_elo.fill_between(hours, elos - elo_ses, elos + elo_ses, color="#4c9aff", alpha=0.14, label="±1 SE (relative to iter_000)")
    ax_elo.plot(hours, elos, color="#4c9aff", linewidth=2.3, marker="o", markersize=6.2,
                markerfacecolor="#0d1117", markeredgewidth=2.0, zorder=4, label="Fitted Elo")
    ax_elo.axhline(elos[-1], color="#3fb950", linestyle=":", linewidth=1.1, alpha=0.75, label=f"Final (12.69h): {elos[-1]:.0f}")

    y_span = max(100.0, float(np.max(elos) - np.min(elos)))
    ax_elo.text(2.14, float(np.min(elos)) + 0.06 * y_span, "2.0h mark", color="#f0883e", fontsize=8.4, fontweight="bold")

    # Careful per-point label offsets to prevent any overlap
    elo_offsets = [
        (10, -10),  # 0.00h ep0
        (10, -14),  # 0.46h ep40
        (10, -14),  # 1.03h ep85
        (-6, 12),   # 1.88h ep150
        (0, 12),    # 3.18h ep250
        (0, -18),   # 3.86h ep300
        (0, 12),    # 5.98h ep450
        (0, 12),    # 8.27h ep600
        (0, -18),   # 10.23h ep725
        (-4, 12),   # 12.69h best
    ]
    for i, (h, e, it) in enumerate(zip(hours, elos, iters)):
        dx, dy = elo_offsets[i]
        lbl = f"ep{it}\n{e:.0f}" if i < len(iters) - 1 else f"best ({it})\n{e:.0f}"
        ax_elo.annotate(
            lbl,
            xy=(h, e),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            color="#e6edf3",
            ha="right" if i == len(iters) - 1 else ("center" if abs(dx) <= 6 else "left"),
            va="bottom" if dy > 0 else "top",
        )

    ax_elo.set_xlim(-0.5, 13.7)
    ax_elo.set_ylim(float(np.min(elos)) - 0.16 * y_span, float(np.max(elos)) + 0.19 * y_span)
    ax_elo.legend(loc="lower right", facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8.3)

    # Right Panel: Gauntlet Score % vs Final (12.69h) AND Stepwise Score % vs Previous
    ax_sc.set_title("Arena Score %: Gauntlet vs. Final & Stepwise Ladder", color="#e6edf3", fontsize=11.5, fontweight="bold", pad=8)
    ax_sc.set_ylabel("Score %  ((W + 0.5·D) / N)", color="#8b949e", fontsize=9.8)
    ax_sc.axhline(50.0, color="#8b949e", linestyle="--", linewidth=1.1, alpha=0.8, label="50% Parity")

    g_hours = np.array([m["candidate_hours"] for m in gauntlet], dtype=np.float64)
    g_scores = np.array([100.0 * m["score"] for m in gauntlet], dtype=np.float64)
    # Include final self-reference at 50% as dashed extension
    g_hours_ext = np.append(g_hours, hours[-1])
    g_scores_ext = np.append(g_scores, 50.0)

    s_hours = np.array([m["candidate_hours"] for m in stepwise], dtype=np.float64)
    s_scores = np.array([100.0 * m["score"] for m in stepwise], dtype=np.float64)

    ax_sc.plot(g_hours_ext[:-1], g_scores_ext[:-1], color="#3fb950", linewidth=2.3, marker="o", markersize=6.0,
               markerfacecolor="#0d1117", markeredgewidth=2.0, zorder=4, label="vs. Final best.pt (12.69h)")
    ax_sc.plot(g_hours_ext[-2:], g_scores_ext[-2:], color="#3fb950", linewidth=1.6, linestyle=":", zorder=3)
    ax_sc.scatter([hours[-1]], [50.0], color="#3fb950", s=46, facecolor="#161b22", edgecolor="#3fb950", linewidth=1.8, zorder=5)

    ax_sc.plot(s_hours, s_scores, color="#b388ff", linewidth=2.0, linestyle="--", marker="s", markersize=5.4,
               markerfacecolor="#0d1117", markeredgewidth=1.8, zorder=4, label="Stepwise (t vs. t_prev)")

    ax_sc.text(2.14, 5.0, "2.0h mark", color="#f0883e", fontsize=8.4, fontweight="bold")

    # Compact exact-percentage labels on Gauntlet curve, offset to avoid markers/lines
    g_offsets = [
        (9, -3),    # 0.00h 2.5%
        (10, -10),  # 0.46h 22.5%
        (-6, 9),    # 1.03h 37.5%
        (8, -11),   # 1.88h 42.5%
        (0, 9),     # 3.18h 52.5%
        (4, -13),   # 3.86h 50%
        (0, 9),     # 5.98h 55%
        (0, -13),   # 8.27h 45%
        (0, 9),     # 10.23h 50%
    ]
    for i, (h, sc) in enumerate(zip(g_hours, g_scores)):
        dx, dy = g_offsets[i] if i < len(g_offsets) else (0, 9)
        lbl = f"{sc:.0f}%" if abs(sc - round(sc)) < 1e-6 else f"{sc:.1f}%"
        ax_sc.annotate(
            lbl,
            xy=(h, sc),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.1,
            color="#7ee787",
            ha="center" if abs(dx) <= 6 else ("left" if dx > 0 else "right"),
            va="bottom" if dy > 0 else "top",
        )

    ax_sc.set_xlim(-0.5, 13.7)
    ax_sc.set_ylim(-5, 108)
    ax_sc.legend(loc="lower right", facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8.3)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.925])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=fig.get_facecolor(), dpi=180)
    plt.close(fig)


def run_evaluation(
    *,
    num_games: int = 20,
    simulations: int = 64,
    c_puct: float = 1.5,
    leaves_per_game: int = 16,
    opening_temp_plies: int = 4,
    opening_temperature: float = 0.35,
    seed: int = 42,
    json_out: Path = DEFAULT_JSON_OUT,
    png_out: Path = DEFAULT_PNG_OUT,
) -> dict:
    device = select_device("mps")
    print(f"Using device: {device} | games/pair={num_games} | sims={simulations} | leaves/game={leaves_per_game}")
    by_iter = load_elapsed_hours_by_iter(CKPT_DIR / "training_metrics.json")

    milestone_meta: list[dict] = []
    for fname, expected_iter in MILESTONES:
        path = CKPT_DIR / fname
        if not path.exists():
            raise FileNotFoundError(f"Missing milestone checkpoint: {path}")
        milestone_meta.append(
            {
                "name": fname,
                "iteration": expected_iter,
                "elapsed_hours": round(by_iter[expected_iter], 4),
            }
        )
    meta_by_name = {m["name"]: m for m in milestone_meta}

    # Keep loaded evaluators on MPS (bf16, ~50MB total across all 10 checkpoints) for zero reload overhead
    evaluators: dict[str, NeuralEvaluator] = {}
    for m in milestone_meta:
        model, info = load_checkpoint(CKPT_DIR / m["name"], device=torch.device("cpu"))
        actual_iter = int(info["iteration"])
        if actual_iter != m["iteration"]:
            print(f"WARNING: {m['name']} reported iteration {actual_iter} (expected {m['iteration']})")
        evaluators[m["name"]] = NeuralEvaluator(
            model,
            device,
            cache=EvalCache(max_size=40_000),
            use_bf16=True,
        )
        print(f"Loaded {m['name']:12s} (ep {actual_iter:3d}, {m['elapsed_hours']:5.2f}h) -> mps bf16")

    # Define 17 unique pairings (reuse best vs iter_725 inverted for gauntlet)
    stepwise_pairs = [
        (milestone_meta[i]["name"], milestone_meta[i - 1]["name"])
        for i in range(1, len(milestone_meta))
    ]
    gauntlet_new_pairs = [
        (milestone_meta[i]["name"], "best.pt")
        for i in range(len(milestone_meta) - 2)  # iter_000 .. iter_600 vs best.pt
    ]

    t_start = time.perf_counter()
    stepwise_results: list[dict] = []
    gauntlet_results: list[dict] = []
    all_unique_matches: list[dict] = []

    def _run_pair(label: str, cand_name: str, base_name: str, pair_idx: int) -> dict:
        cand_ev = evaluators[cand_name]
        base_ev = evaluators[base_name]
        cand_ev.clear_cache()
        base_ev.clear_cache()
        t0 = time.perf_counter()
        res = run_batched_arena(
            cand_ev,
            base_ev,
            num_games=num_games,
            simulations=simulations,
            c_puct=c_puct,
            leaves_per_game=leaves_per_game,
            opening_temp_plies=opening_temp_plies,
            opening_temperature=opening_temperature,
            seed=seed,
        )
        dt = time.perf_counter() - t0
        entry = {
            "kind": label,
            "pair_index": pair_idx,
            "candidate": cand_name,
            "baseline": base_name,
            "candidate_iter": meta_by_name[cand_name]["iteration"],
            "baseline_iter": meta_by_name[base_name]["iteration"],
            "candidate_hours": meta_by_name[cand_name]["elapsed_hours"],
            "baseline_hours": meta_by_name[base_name]["elapsed_hours"],
            "games": res.games,
            "candidate_wins": res.candidate_wins,
            "baseline_wins": res.baseline_wins,
            "draws": res.draws,
            "score": round(res.score, 4),
            "avg_plies": round(res.avg_plies, 2),
            "avg_turns": round(res.avg_plies / 2.0, 2),
            "elapsed_sec": round(dt, 2),
            "cand_gpu_batches": cand_ev.gpu_batches,
            "cand_gpu_positions": cand_ev.gpu_positions,
            "base_gpu_batches": base_ev.gpu_batches,
            "base_gpu_positions": base_ev.gpu_positions,
        }
        print(
            f"[{pair_idx:2d}/17] {label:8s} | {cand_name:11s} vs {base_name:11s} | "
            f"W-L-D={res.candidate_wins:2d}-{res.baseline_wins:2d}-{res.draws:2d} | "
            f"Score={100*res.score:5.1f}% | AvgTurns={res.avg_plies/2.0:4.1f} | {dt:5.1f}s",
            flush=True,
        )
        return entry

    pair_idx = 1
    print("\n=== Stepwise Ladder (t vs t_prev) ===")
    for cand_name, base_name in stepwise_pairs:
        entry = _run_pair("stepwise", cand_name, base_name, pair_idx)
        stepwise_results.append(entry)
        all_unique_matches.append(entry)
        pair_idx += 1

    print("\n=== Gauntlet vs Final best.pt (12.69h) ===")
    for cand_name, base_name in gauntlet_new_pairs:
        entry = _run_pair("gauntlet", cand_name, base_name, pair_idx)
        gauntlet_results.append(entry)
        all_unique_matches.append(entry)
        pair_idx += 1

    # Invert the stepwise `best.pt vs iter_725.pt` result for `iter_725.pt vs best.pt`
    last_step = stepwise_results[-1]
    assert last_step["candidate"] == "best.pt" and last_step["baseline"] == "iter_725.pt"
    inv_score = (last_step["baseline_wins"] + 0.5 * last_step["draws"]) / last_step["games"]
    inv_entry = {
        "kind": "gauntlet_reused_stepwise",
        "pair_index": last_step["pair_index"],
        "candidate": "iter_725.pt",
        "baseline": "best.pt",
        "candidate_iter": meta_by_name["iter_725.pt"]["iteration"],
        "baseline_iter": meta_by_name["best.pt"]["iteration"],
        "candidate_hours": meta_by_name["iter_725.pt"]["elapsed_hours"],
        "baseline_hours": meta_by_name["best.pt"]["elapsed_hours"],
        "games": last_step["games"],
        "candidate_wins": last_step["baseline_wins"],
        "baseline_wins": last_step["candidate_wins"],
        "draws": last_step["draws"],
        "score": round(inv_score, 4),
        "avg_plies": last_step["avg_plies"],
        "avg_turns": last_step["avg_turns"],
        "elapsed_sec": 0.0,
    }
    gauntlet_results.append(inv_entry)
    print(
        f"[reused] gauntlet | {'iter_725.pt':11s} vs {'best.pt':11s} | "
        f"W-L-D={inv_entry['candidate_wins']:2d}-{inv_entry['baseline_wins']:2d}-{inv_entry['draws']:2d} | "
        f"Score={100*inv_entry['score']:5.1f}% | AvgTurns={inv_entry['avg_turns']:4.1f} | (inverted from #{last_step['pair_index']})",
        flush=True,
    )

    player_names = [m["name"] for m in milestone_meta]
    elos, elo_ses = fit_bradley_terry_elo(
        player_names,
        all_unique_matches,
        anchor_name="iter_000.pt",
        l2_reg=1e-4,
    )

    for m in milestone_meta:
        m["elo"] = round(elos[m["name"]], 2)
        m["elo_se"] = round(elo_ses[m["name"]], 2)

    # Check fit residuals against observed pairing scores
    scale = 400.0 / math.log(10.0)
    sq_errs = []
    for match in all_unique_matches:
        diff = elos[match["candidate"]] - elos[match["baseline"]]
        pred = 1.0 / (1.0 + 10.0 ** (-diff / 400.0))
        sq_errs.append((pred - match["score"]) ** 2)
    fit_rmse = math.sqrt(sum(sq_errs) / len(sq_errs))

    total_sec = time.perf_counter() - t_start
    payload = {
        "settings": {
            "games_per_pairing": num_games,
            "unique_pairings": len(all_unique_matches),
            "total_games_played": num_games * len(all_unique_matches),
            "simulations": simulations,
            "c_puct": c_puct,
            "leaves_per_game": leaves_per_game,
            "opening_temp_plies": opening_temp_plies,
            "opening_temperature": opening_temperature,
            "seed": seed,
            "eval_cache_max_size": 40_000,
            "use_bf16": True,
            "device": str(device),
            "bradley_terry_l2_reg": 1e-4,
            "bradley_terry_anchor": "iter_000.pt",
            "bradley_terry_score_rmse": round(fit_rmse, 4),
            "elo_scale": round(scale, 4),
            "total_elapsed_sec": round(total_sec, 2),
        },
        "milestones": milestone_meta,
        "stepwise_ladder": stepwise_results,
        "gauntlet_vs_best": gauntlet_results,
        "unique_matches": all_unique_matches,
    }

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved JSON: {json_out}")
    print(f"Total arena wall time: {total_sec:.1f}s | BT score RMSE: {fit_rmse:.4f}")

    render_convergence_plot(payload, png_out)
    print(f"Saved PNG:  {png_out}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate milestone checkpoint Elo ladder.")
    parser.add_argument("--plot-only", action="store_true", help="Re-render PNG from existing JSON.")
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--png-out", type=Path, default=DEFAULT_PNG_OUT)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--sims", type=int, default=64)
    parser.add_argument("--leaves-per-game", type=int, default=16)
    args = parser.parse_args()

    if args.plot_only:
        data = json.loads(args.json_out.read_text(encoding="utf-8"))
        render_convergence_plot(data, args.png_out)
        print(f"Re-rendered PNG: {args.png_out}")
        return

    run_evaluation(
        num_games=args.games,
        simulations=args.sims,
        leaves_per_game=args.leaves_per_game,
        json_out=args.json_out,
        png_out=args.png_out,
    )


if __name__ == "__main__":
    main()
