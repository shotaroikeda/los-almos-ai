"""Branching PUCT Monte-Carlo Tree Search (AlphaZero re-implementation).

Sign convention (critical):
- Every MCTSNode stores `value_sum` (W) and `mean_value()` (Q = W / N) from
  `node.state.player`'s own perspective.
- Terminal node values:
    * King captured (opponent won): -1.0 for `node.state.player`
    * Draw: 0.0
- Parent scores a child branch from the PARENT's perspective as `-child.mean_value()`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from los_alamos.alphazero.network import EvalRequest, LeafEvaluator
from los_alamos.engine import (
    Board,
    BoardState,
    DrawReason,
    EMPTY,
    GameTermination,
    MAX_DEPTH,
    Move,
    NUM_ACTIONS,
    PieceType,
    Player,
    all_legal_moves,
    decode_piece,
    evaluate_termination,
    move_to_canonical_action,
    piece_char,
    sq_to_alg,
)
from los_alamos.engine.moves import KING_TARGETS


def format_move_notation(board: Board, move: Move, player: Player) -> str:
    """Compact human-readable move notation including capture 'x' and mandatory '=Q' promotion."""
    moving_val = board.get(move.from_sq)
    captured_val = board.get(move.to_sq)
    _, pt = decode_piece(moving_val)
    to_alg = sq_to_alg(move.to_sq)
    is_cap = captured_val != 0
    is_promo = pt == 4 and (move.to_sq // 6 == 0 or move.to_sq // 6 == 5)
    cap_sym = "x" if is_cap else ""
    promo_sym = "=Q" if is_promo else ""
    if pt == 4:  # Pawn
        from_file = sq_to_alg(move.from_sq)[0]
        return f"{from_file}x{to_alg}{promo_sym}" if is_cap else f"{to_alg}{promo_sym}"
    p_sym = piece_char(moving_val).upper()
    return f"{p_sym}{cap_sym}{to_alg}"


@dataclass(slots=True)
class MCTSNode:
    state: BoardState
    ply: int
    visit_count: int = 0
    value_sum: float = 0.0
    virtual_loss: int = 0
    is_expanded: bool = False
    has_nn_priors: bool = True
    is_terminal: bool = False
    is_noisy_root: bool = False
    terminal_value: float = 0.0
    termination: GameTermination | None = None
    priors: dict[Move, float] = field(default_factory=dict)
    raw_priors: dict[Move, float] = field(default_factory=dict)
    children: dict[Move, "MCTSNode"] = field(default_factory=dict)

    def mean_value(self) -> float:
        if self.is_terminal:
            return self.terminal_value
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def child_mean_value_from_parent(self, gamma: float = 0.99) -> float:
        """Return child value from parent's perspective (-terminal_value, or -gamma * mean_value)."""
        if self.is_terminal:
            return -self.terminal_value
        if self.visit_count == 0:
            return 0.0
        return -gamma * (self.value_sum / self.visit_count)


def masked_softmax_priors(logits: np.ndarray, legal_moves: Sequence[Move], player: Player) -> dict[Move, float]:
    """Extract canonical logits for legal moves and compute numerically stable softmax priors."""
    if not legal_moves:
        return {}
    raw = np.empty(len(legal_moves), dtype=np.float64)
    for i, m in enumerate(legal_moves):
        idx = move_to_canonical_action(m, player)
        val = float(logits[idx])
        if not math.isfinite(val):
            val = 0.0
        raw[i] = val
    raw -= raw.max()
    exp_vals = np.exp(raw)
    total = float(exp_vals.sum())
    if total <= 0.0 or not math.isfinite(total):
        p = 1.0 / len(legal_moves)
        return {m: p for m in legal_moves}
    probs = exp_vals / total
    return {m: float(probs[i]) for i, m in enumerate(legal_moves)}


def entropy_cosine_temperature(priors: dict[Move, float]) -> float:
    """Return tau = 1 + g(H) in [1.0, 2.0] where g(H) = 0.5 * (1 + cos(pi * H_norm))."""
    k = len(priors)
    if k <= 1:
        return 1.0
    h = 0.0
    for p in priors.values():
        if p > 1e-12:
            h -= p * math.log(p)
    h_norm = min(1.0, max(0.0, h / math.log(k)))
    g_h = 0.5 * (1.0 + math.cos(math.pi * h_norm))
    return 1.0 + g_h


def add_dirichlet_noise(
    node: MCTSNode,
    *,
    alpha: float = 0.35,
    eps: float = 0.25,
    use_entropy_temp: bool = True,
    rng: np.random.Generator | None = None,
) -> bool:
    """Apply entropy-cosine prior softening (tau_cos1) and/or Dirichlet noise against raw priors.

    Leaves `node.raw_priors` untouched so clean-prior policy target pruning stays exact.
    Returns True iff the resulting top-1 prior move changed relative to raw priors.
    """
    base = node.raw_priors if node.raw_priors else node.priors
    if not base or len(base) <= 1:
        return False
    if not use_entropy_temp and eps <= 0.0:
        return False
    gen = rng if rng is not None else np.random.default_rng()
    moves = list(base.keys())
    raw_top1 = max(moves, key=lambda m: base[m])
    if use_entropy_temp:
        tau = entropy_cosine_temperature(base)
        if tau > 1.0001:
            inv_tau = 1.0 / tau
            soft_vals = [max(base[m], 1e-12) ** inv_tau for m in moves]
            soft_sum = sum(soft_vals)
            if soft_sum > 0.0 and math.isfinite(soft_sum):
                effective_base = {m: soft_vals[i] / soft_sum for i, m in enumerate(moves)}
            else:
                effective_base = base
        else:
            effective_base = base
    else:
        effective_base = base

    if eps > 0.0:
        noise = gen.dirichlet([alpha] * len(moves))
        prior_w = 1.0 - eps
        node.priors = {m: prior_w * effective_base[m] + eps * float(noise[i]) for i, m in enumerate(moves)}
    else:
        node.priors = dict(effective_base)
    node.is_noisy_root = True
    noisy_top1 = max(moves, key=lambda m: node.priors[m])
    return noisy_top1 != raw_top1


def scan_immediate_move_outcomes(
    state: BoardState,
    legal_moves: Sequence[Move],
    visited: set[BoardState],
) -> tuple[tuple[int, ...], dict[Move, tuple[float, GameTermination]]]:
    """Identify immediate 1-ply terminal moves (King captures & instant draws).

    Returns (canonical_draw_actions, immediate_terminals) where immediate_terminals
    maps Move -> (terminal_value_for_child_player, GameTermination).
    """
    board = state.board
    player = state.player
    squares = board.squares
    opp_king_sq = board.king_sq(player.next)
    own_king_sq = board.king_sq(player)
    hit_move_limit = (len(visited) + 1) >= MAX_DEPTH

    draw_actions: list[int] = []
    immediate: dict[Move, tuple[float, GameTermination]] = {}

    for m in legal_moves:
        if opp_king_sq is not None and m.to_sq == opp_king_sq:
            immediate[m] = (-1.0, GameTermination(winner=player))
        elif hit_move_limit:
            term = GameTermination(winner=None, draw_reason=DrawReason.MOVE_LIMIT)
            immediate[m] = (0.0, term)
            draw_actions.append(move_to_canonical_action(m, player))
        elif squares[m.to_sq] == EMPTY:
            _, pt = decode_piece(squares[m.from_sq])
            if pt != PieceType.PAWN and visited:
                c_state = state.make_move(m)
                if c_state in visited:
                    term = GameTermination(winner=None, draw_reason=DrawReason.REPETITION)
                    immediate[m] = (0.0, term)
                    draw_actions.append(move_to_canonical_action(m, player))
        elif board.piece_count == 3 and own_king_sq is not None and opp_king_sq is not None:
            own_k_after = m.to_sq if m.from_sq == own_king_sq else own_king_sq
            if opp_king_sq not in KING_TARGETS[own_k_after]:
                term = GameTermination(winner=None, draw_reason=DrawReason.KING_VS_KING)
                immediate[m] = (0.0, term)
                draw_actions.append(move_to_canonical_action(m, player))

    return (tuple(sorted(set(draw_actions))), immediate)


def attach_immediate_terminals(
    node: MCTSNode,
    immediate: dict[Move, tuple[float, GameTermination]],
) -> None:
    """Tag known 1-ply terminal children without incrementing visit counts."""
    for move, (term_val, term) in immediate.items():
        child = node.children.get(move)
        if child is not None:
            child.is_terminal = True
            child.terminal_value = term_val
            child.termination = term
        else:
            node.children[move] = MCTSNode(
                state=node.state.make_move(move),
                ply=node.ply + 1,
                is_terminal=True,
                terminal_value=term_val,
                termination=term,
            )


def winning_immediate_moves(
    immediate: dict[Move, tuple[float, GameTermination]],
) -> list[Move]:
    """Return moves in `immediate` that capture the opponent's King in 1 ply (term_val == -1.0)."""
    return [m for m, (term_val, _) in immediate.items() if term_val == -1.0]


def expand_win_in_one_leaf(
    node: MCTSNode,
    legal_moves: Sequence[Move],
    immediate: dict[Move, tuple[float, GameTermination]],
    win_moves: Sequence[Move],
) -> None:
    """Expand a non-root leaf on CPU when `node.state.player` has an immediate King capture.

    Keeps all `legal_moves` keys in `priors` / `raw_priors` so legal-mask extraction stays exact,
    puts 100% prior mass on `win_moves`, and marks `has_nn_priors = False` so if `advance_tree`
    promotes `node` to a game root, root expansion still fetches authentic NN `raw_priors`.
    """
    w_prob = 1.0 / len(win_moves)
    win_set = set(win_moves)
    priors = {m: (w_prob if m in win_set else 0.0) for m in legal_moves}
    node.raw_priors = dict(priors)
    node.priors = dict(priors)
    node.is_expanded = True
    node.has_nn_priors = False
    attach_immediate_terminals(node, immediate)


def draw_mask_from_actions(draw_actions: Sequence[int]) -> np.ndarray:
    """Return a uint8 (740,) canonical immediate-draw mask for `draw_actions`."""
    mask = np.zeros(NUM_ACTIONS, dtype=np.uint8)
    if draw_actions:
        mask[list(draw_actions)] = 1
    return mask


@dataclass(slots=True)
class SearchStats:
    simulations: int
    total_root_visits: int
    elapsed_ms: float
    sims_per_sec: float
    root_value: float
    cache_hits: int = 0
    cache_misses: int = 0
    cache_hits_delta: int = 0
    cache_misses_delta: int = 0
    nn_leaf_evals: int = 0
    terminal_leaf_hits: int = 0
    depth_sum: int = 0
    max_depth: int = 0
    puct_decisions: int = 0
    puct_explore_overrides: int = 0
    noise_applied: bool = False
    noise_flipped_top1: bool = False


def piece_scaled_fpu_reduction(
    piece_count: int,
    c_open: float = 0.20,
    c_end: float = 0.50,
    *,
    max_pieces: int = 24,
    min_pieces: int = 2,
) -> float:
    """Linearly interpolate c_fpu from c_open (at 24 pieces) to c_end (at 2 pieces)."""
    clamped = min(max_pieces, max(min_pieces, int(piece_count)))
    frac = (max_pieces - clamped) / float(max_pieces - min_pieces)
    return c_open + frac * (c_end - c_open)


class BranchingMCTS:
    """Multi-branch AlphaZero PUCT search with virtual-loss batching and subtree reuse."""

    def __init__(
        self,
        evaluator: LeafEvaluator,
        *,
        c_puct: float = 1.5,
        batch_size: int = 8,
        dirichlet_alpha: float = 0.35,
        dirichlet_eps: float = 0.25,
        use_entropy_temp: bool = True,
        gamma: float = 0.99,
        fpu_reduction: float = 0.20,
        fpu_reduction_end: float | None = 0.50,
        root_fpu_reduction: float = 0.10,
        root_fpu_reduction_end: float | None = 0.50,
        flag_path: Path | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.c_puct = c_puct
        self.batch_size = max(1, batch_size)
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.use_entropy_temp = use_entropy_temp
        self.gamma = gamma
        self.fpu_reduction = fpu_reduction
        self.fpu_reduction_end = fpu_reduction_end
        self.root_fpu_reduction = root_fpu_reduction
        self.root_fpu_reduction_end = root_fpu_reduction_end
        self.flag_path = flag_path

    def fpu_reduction_for(self, node: MCTSNode) -> float:
        n_pcs = node.state.board.piece_count
        if node.is_noisy_root:
            if self.root_fpu_reduction_end is None:
                return self.root_fpu_reduction
            return piece_scaled_fpu_reduction(
                n_pcs, self.root_fpu_reduction, self.root_fpu_reduction_end
            )
        if self.fpu_reduction_end is None:
            return self.fpu_reduction
        return piece_scaled_fpu_reduction(
            n_pcs, self.fpu_reduction, self.fpu_reduction_end
        )

    def make_root(self, state: BoardState, ply: int = 0) -> MCTSNode:
        return MCTSNode(state=state, ply=ply)

    def _select_child_move(self, parent: MCTSNode) -> tuple[Move, bool]:
        eff_parent_n = max(1, parent.visit_count + parent.virtual_loss)
        sqrt_parent = math.sqrt(eff_parent_n)
        c_puct = self.c_puct
        gamma = self.gamma
        parent_v = (parent.value_sum / parent.visit_count) if parent.visit_count > 0 else 0.0
        raw_base = parent.raw_priors if parent.raw_priors else parent.priors
        visited_prior_sum = sum(
            raw_base.get(m, 0.0) for m, ch in parent.children.items() if ch.visit_count > 0
        )
        c_fpu = self.fpu_reduction_for(parent)
        q_fpu = max(-1.0, parent_v - c_fpu * math.sqrt(min(1.0, max(0.0, visited_prior_sum))))

        best_move: Move | None = None
        best_score = -math.inf
        best_q_move: Move | None = None
        best_q_val = -math.inf
        has_visited_child = False

        for move, prior in parent.priors.items():
            child = parent.children.get(move)
            if child is not None:
                eff_n = child.visit_count + child.virtual_loss
                if child.is_terminal:
                    q_from_parent = -child.terminal_value
                    if child.visit_count > 0:
                        has_visited_child = True
                        if q_from_parent > best_q_val:
                            best_q_val = q_from_parent
                            best_q_move = move
                elif eff_n > 0:
                    # Discounted backup sign-flip + virtual loss penalty from parent's view
                    q_from_parent = (-gamma * child.value_sum - child.virtual_loss) / eff_n
                    if child.visit_count > 0:
                        has_visited_child = True
                        if q_from_parent > best_q_val:
                            best_q_val = q_from_parent
                            best_q_move = move
                else:
                    q_from_parent = q_fpu
            else:
                eff_n = 0
                q_from_parent = q_fpu

            score = q_from_parent + c_puct * prior * sqrt_parent / (1.0 + eff_n)
            if score > best_score:
                best_score = score
                best_move = move

        assert best_move is not None, "Cannot select move from empty priors"
        explored_over_q = has_visited_child and best_move != best_q_move
        return best_move, explored_over_q

    def _expand_root_if_needed(
        self,
        root: MCTSNode,
        game_visited: set[BoardState],
        move_history: Sequence[Move],
        root_noise: bool,
        rng: np.random.Generator | None,
    ) -> tuple[int, bool, bool]:
        if root.is_terminal or (root.is_expanded and root.has_nn_priors):
            if root_noise and root.is_expanded and not root.is_terminal:
                flipped = add_dirichlet_noise(
                    root,
                    alpha=self.dirichlet_alpha,
                    eps=self.dirichlet_eps,
                    use_entropy_temp=self.use_entropy_temp,
                    rng=rng,
                )
                return 0, True, flipped
            return 0, False, False

        if root.is_expanded and not root.has_nn_priors:
            legal = list(root.priors.keys()) if root.priors else all_legal_moves(root.state.board, root.state.player)
            draw_actions, imm_terms = scan_immediate_move_outcomes(root.state, legal, game_visited)
            req = EvalRequest(root.state.board, root.state.player, draw_actions=draw_actions)
            logits, _ = self.evaluator.evaluate_batch([req])[0]
            priors = masked_softmax_priors(logits, legal, root.state.player)
            root.raw_priors = dict(priors)
            root.priors = dict(priors)
            root.has_nn_priors = True
            attach_immediate_terminals(root, imm_terms)
            if root_noise:
                flipped = add_dirichlet_noise(
                    root,
                    alpha=self.dirichlet_alpha,
                    eps=self.dirichlet_eps,
                    use_entropy_temp=self.use_entropy_temp,
                    rng=rng,
                )
                return 1, True, flipped
            return 1, False, False

        legal = all_legal_moves(root.state.board, root.state.player)
        term = evaluate_termination(
            root.state,
            game_visited,
            move_history=move_history,
            flag_path=self.flag_path,
            legal_moves=legal,
        )
        if term is not None:
            root.is_terminal = True
            root.terminal_value = term.value_for(root.state.player)
            root.termination = term
            root.visit_count += 1
            root.value_sum += root.terminal_value
            return 0, False, False

        draw_actions, imm_terms = scan_immediate_move_outcomes(root.state, legal, game_visited)
        req = EvalRequest(root.state.board, root.state.player, draw_actions=draw_actions)
        logits, val = self.evaluator.evaluate_batch([req])[0]
        priors = masked_softmax_priors(logits, legal, root.state.player)
        init_val = self.gamma if winning_immediate_moves(imm_terms) else val
        root.raw_priors = dict(priors)
        root.priors = dict(priors)
        root.is_expanded = True
        root.has_nn_priors = True
        root.visit_count += 1
        root.value_sum += init_val
        attach_immediate_terminals(root, imm_terms)
        if root_noise:
            flipped = add_dirichlet_noise(
                root,
                alpha=self.dirichlet_alpha,
                eps=self.dirichlet_eps,
                use_entropy_temp=self.use_entropy_temp,
                rng=rng,
            )
            return 1, True, flipped
        return 1, False, False

    def _backup_path(self, path: list[MCTSNode], leaf_value_for_leaf_player: float) -> None:
        v = leaf_value_for_leaf_player
        gamma = self.gamma
        for node in reversed(path):
            node.visit_count += 1
            node.value_sum += v
            v = -gamma * v

    def _release_virtual_loss(self, path: list[MCTSNode]) -> None:
        for node in path:
            node.virtual_loss = max(0, node.virtual_loss - 1)

    def search(
        self,
        root: MCTSNode,
        game_visited: set[BoardState],
        num_simulations: int,
        *,
        move_history: Sequence[Move] = (),
        root_noise: bool = False,
        rng: np.random.Generator | None = None,
    ) -> SearchStats:
        t0 = time.perf_counter()
        cache_obj = getattr(self.evaluator, "cache", None)
        hits_before = cache_obj.hits if cache_obj is not None else 0
        misses_before = cache_obj.misses if cache_obj is not None else 0

        root_nn_evals, noise_applied, noise_flipped = self._expand_root_if_needed(
            root, game_visited, move_history, root_noise, rng
        )
        nn_leaf_evals = root_nn_evals
        terminal_leaf_hits = 0
        depth_sum = 0
        max_depth = 0
        puct_decisions = 0
        puct_explore_overrides = 0

        if root.is_terminal or num_simulations <= 0:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            hits_after = cache_obj.hits if cache_obj is not None else 0
            misses_after = cache_obj.misses if cache_obj is not None else 0
            return SearchStats(
                simulations=0,
                total_root_visits=root.visit_count,
                elapsed_ms=elapsed_ms,
                sims_per_sec=0.0,
                root_value=root.mean_value(),
                cache_hits=hits_after,
                cache_misses=misses_after,
                cache_hits_delta=hits_after - hits_before,
                cache_misses_delta=misses_after - misses_before,
                nn_leaf_evals=nn_leaf_evals,
                terminal_leaf_hits=1 if root.is_terminal else 0,
                noise_applied=noise_applied,
                noise_flipped_top1=noise_flipped,
            )

        remaining = num_simulations
        done = 0
        while remaining > 0:
            cur_batch = min(self.batch_size, remaining)
            pending_eval_paths: list[list[MCTSNode]] = []
            pending_eval_reqs: list[EvalRequest] = []
            pending_legal: list[list[Move]] = []
            pending_imm_terms: list[dict[Move, tuple[float, GameTermination]]] = []
            in_flight_paths: list[list[MCTSNode]] = []
            pending_leaf_ids: set[int] = set()

            for _ in range(cur_batch):
                node = root
                path: list[MCTSNode] = [root]
                # Separate per-path visited set prevents sibling contamination inside a batch
                path_visited: set[BoardState] = set()
                path_moves: list[Move] = list(move_history)

                node.virtual_loss += 1
                in_flight_paths.append(path)

                while node.is_expanded and not node.is_terminal:
                    move, explored_over_q = self._select_child_move(node)
                    puct_decisions += 1
                    if explored_over_q:
                        puct_explore_overrides += 1
                    path_visited.add(node.state)
                    path_moves.append(move)

                    child = node.children.get(move)
                    if child is None:
                        next_state = node.state.make_move(move)
                        child = MCTSNode(
                            state=next_state,
                            ply=node.ply + 1,
                        )
                        node.children[move] = child

                    child.virtual_loss += 1
                    path.append(child)
                    node = child

                if node.is_terminal:
                    self._release_virtual_loss(path)
                    in_flight_paths.pop()
                    self._backup_path(path, node.terminal_value)
                    d = len(path) - 1
                    depth_sum += d
                    if d > max_depth:
                        max_depth = d
                    terminal_leaf_hits += 1
                    done += 1
                    continue

                # Avoid double-queueing the exact same unexpanded leaf in a single batch
                if id(node) in pending_leaf_ids:
                    # Wait for the pending evaluation already queued for this leaf; keep vl until backup
                    continue

                legal = all_legal_moves(node.state.board, node.state.player)
                combined_visited = game_visited | path_visited
                term = evaluate_termination(
                    node.state,
                    combined_visited,
                    move_history=path_moves,
                    flag_path=self.flag_path,
                    legal_moves=legal,
                )
                if term is not None:
                    node.is_terminal = True
                    node.terminal_value = term.value_for(node.state.player)
                    node.termination = term
                    self._release_virtual_loss(path)
                    in_flight_paths.pop()
                    self._backup_path(path, node.terminal_value)
                    d = len(path) - 1
                    depth_sum += d
                    if d > max_depth:
                        max_depth = d
                    terminal_leaf_hits += 1
                    done += 1
                    continue

                draw_actions, imm_terms = scan_immediate_move_outcomes(node.state, legal, combined_visited)
                win_moves = winning_immediate_moves(imm_terms)
                if win_moves:
                    expand_win_in_one_leaf(node, legal, imm_terms, win_moves)
                    self._release_virtual_loss(path)
                    in_flight_paths.pop()
                    self._backup_path(path, self.gamma)
                    d = len(path) - 1
                    depth_sum += d
                    if d > max_depth:
                        max_depth = d
                    terminal_leaf_hits += 1
                    done += 1
                    continue
                pending_leaf_ids.add(id(node))
                pending_eval_paths.append(path)
                pending_eval_reqs.append(
                    EvalRequest(node.state.board, node.state.player, draw_actions=draw_actions)
                )
                pending_legal.append(legal)
                pending_imm_terms.append(imm_terms)

            if pending_eval_reqs:
                outputs = self.evaluator.evaluate_batch(pending_eval_reqs)
                nn_leaf_evals += len(outputs)
                for path, legal, imm_terms, (logits, val) in zip(
                    pending_eval_paths, pending_legal, pending_imm_terms, outputs
                ):
                    leaf = path[-1]
                    priors = masked_softmax_priors(logits, legal, leaf.state.player)
                    leaf.raw_priors = dict(priors)
                    leaf.priors = dict(priors)
                    leaf.is_expanded = True
                    attach_immediate_terminals(leaf, imm_terms)
                    self._backup_path(path, val)
                    d = len(path) - 1
                    depth_sum += d
                    if d > max_depth:
                        max_depth = d
                    done += 1

            # Release virtual loss for all in-flight paths (including duplicate collisions)
            for path in in_flight_paths:
                self._release_virtual_loss(path)

            remaining -= cur_batch

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        sps = (done / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        hits_after = cache_obj.hits if cache_obj is not None else 0
        misses_after = cache_obj.misses if cache_obj is not None else 0
        return SearchStats(
            simulations=done,
            total_root_visits=root.visit_count,
            elapsed_ms=elapsed_ms,
            sims_per_sec=sps,
            root_value=root.mean_value(),
            cache_hits=hits_after,
            cache_misses=misses_after,
            cache_hits_delta=hits_after - hits_before,
            cache_misses_delta=misses_after - misses_before,
            nn_leaf_evals=nn_leaf_evals,
            terminal_leaf_hits=terminal_leaf_hits,
            depth_sum=depth_sum,
            max_depth=max_depth,
            puct_decisions=puct_decisions,
            puct_explore_overrides=puct_explore_overrides,
            noise_applied=noise_applied,
            noise_flipped_top1=noise_flipped,
        )


def legal_mask_from_moves(moves: Sequence[Move], player: Player) -> np.ndarray:
    """Return a uint8 (740,) canonical legal-action mask for `moves`."""
    mask = np.zeros(NUM_ACTIONS, dtype=np.uint8)
    for m in moves:
        mask[move_to_canonical_action(m, player)] = 1
    return mask


def greedy_mcts_move(root: MCTSNode) -> Move:
    """Return the top move MCTS would pick under greedy (temperature=0) selection."""
    if not root.priors:
        raise ValueError("Cannot select greedy move from an unexpanded or terminal root node")
    moves = list(root.priors.keys())
    return max(
        moves,
        key=lambda m: (
            root.children[m].visit_count if m in root.children else 0,
            root.children[m].child_mean_value_from_parent() if m in root.children else -math.inf,
            root.priors[m],
        ),
    )


def prune_policy_visits(
    root: MCTSNode,
    *,
    c_puct: float = 1.5,
    gamma: float = 0.99,
) -> dict[Move, float]:
    """Prune exploratory visits against raw Q(a*) using raw-PUCT-padded Q_pad(a) and clean raw priors.

    - Compute Q_pad(a) = Q(a) + c_puct * P_raw(a) * sqrt(N) / (1 + N_a).
    - Moves with Q_pad(a) >= Q(a*) keep 100% of their visits.
    - Moves with Q_pad(a) < Q(a*) are capped at floor(c_puct * P_raw(a) * sqrt(N) / (Q(a*) - Q_pad(a)))
      (exact k-th visit condition without -1).
    """
    raw_base = root.raw_priors if root.raw_priors else root.priors
    visited = {m: ch for m, ch in root.children.items() if ch.visit_count > 0}
    if not visited:
        return {}
    total_n = sum(ch.visit_count for ch in visited.values())
    sqrt_n = math.sqrt(max(1, total_n))
    a_star = max(
        visited.keys(),
        key=lambda m: (
            visited[m].visit_count,
            visited[m].child_mean_value_from_parent(gamma=gamma),
            raw_base.get(m, 0.0),
        ),
    )
    q_star = visited[a_star].child_mean_value_from_parent(gamma=gamma)
    pruned: dict[Move, float] = {}
    for m, ch in visited.items():
        if m == a_star:
            pruned[m] = float(ch.visit_count)
            continue
        p_raw = raw_base.get(m, 0.0)
        q_m = ch.child_mean_value_from_parent(gamma=gamma)
        q_pad = q_m + c_puct * p_raw * sqrt_n / (1.0 + ch.visit_count)
        if q_pad >= q_star:
            pruned[m] = float(ch.visit_count)
            continue
        gap = q_star - q_pad
        n_max = math.floor(c_puct * p_raw * sqrt_n / max(gap, 1e-9))
        kept = min(float(ch.visit_count), float(max(0, n_max)))
        if kept > 0.0:
            pruned[m] = kept
    return pruned


def select_action(
    root: MCTSNode,
    temperature: float = 0.0,
    rng: np.random.Generator | None = None,
    *,
    prune_target: bool = False,
    c_puct: float = 1.5,
    gamma: float = 0.99,
) -> tuple[Move, np.ndarray]:
    """Select a move from root's visited branches and return (move, pi_740_target)."""
    if not root.priors:
        raise ValueError("Cannot select action from an unexpanded or terminal root node")

    moves = list(root.priors.keys())
    raw_base = root.raw_priors if root.raw_priors else root.priors
    raw_visits = np.array(
        [root.children[m].visit_count if m in root.children else 0 for m in moves],
        dtype=np.float64,
    )
    visits = raw_visits
    total_visits = float(visits.sum())

    if prune_target and total_visits > 0.0:
        pruned = prune_policy_visits(root, c_puct=c_puct, gamma=gamma)
        p_visits = np.array([pruned.get(m, 0.0) for m in moves], dtype=np.float64)
        p_total = float(p_visits.sum())
        if p_total > 0.0:
            visits = p_visits
            total_visits = p_total

    pi = np.zeros(NUM_ACTIONS, dtype=np.float32)

    if total_visits <= 0.0:
        # Fallback to prior distribution
        probs = np.array([raw_base[m] for m in moves], dtype=np.float64)
        probs /= probs.sum()
    else:
        probs = visits / total_visits

    for i, m in enumerate(moves):
        idx = move_to_canonical_action(m, root.state.player)
        pi[idx] = float(probs[i])

    if temperature <= 1e-3:
        # Greedy tie-break: (effective visits, child mean value from root's perspective, prior)
        visit_map = {m: float(visits[i]) for i, m in enumerate(moves)}
        best_move = max(
            moves,
            key=lambda m: (
                visit_map[m],
                root.children[m].child_mean_value_from_parent(gamma=gamma) if m in root.children else -math.inf,
                raw_base[m],
            ),
        )
        return best_move, pi

    if total_visits <= 0.0:
        sample_p = probs
    else:
        scaled = np.power(np.maximum(visits, 0.0), 1.0 / temperature)
        s_sum = float(scaled.sum())
        sample_p = (scaled / s_sum) if (s_sum > 0.0 and math.isfinite(s_sum)) else probs

    gen = rng if rng is not None else np.random.default_rng()
    choice_idx = int(gen.choice(len(moves), p=sample_p))
    return moves[choice_idx], pi


def advance_tree(root: MCTSNode | None, move: Move) -> MCTSNode | None:
    """Reuse the child subtree when advancing the game by `move`."""
    if root is None:
        return None
    child = root.children.get(move)
    if child is not None:
        child.is_noisy_root = False
        if child.raw_priors:
            child.priors = dict(child.raw_priors)
    return child


def _extract_pv(node: MCTSNode, max_plies: int = 5, gamma: float = 0.99) -> list[str]:
    pv: list[str] = []
    cur = node
    for _ in range(max_plies):
        if not cur.children:
            break
        best_m, best_child = max(
            cur.children.items(),
            key=lambda kv: (kv[1].visit_count, kv[1].child_mean_value_from_parent(gamma=gamma)),
        )
        if best_child.visit_count == 0:
            break
        pv.append(format_move_notation(cur.state.board, best_m, cur.state.player))
        cur = best_child
    return pv


def _serialize_children(
    node: MCTSNode,
    *,
    depth: int,
    max_depth: int,
    top_k: int,
    gamma: float = 0.99,
) -> list[dict[str, object]]:
    if depth >= max_depth or not node.priors:
        return []
    total_child_visits = sum(
        node.children[m].visit_count for m in node.priors if m in node.children
    )
    items = sorted(
        node.priors.items(),
        key=lambda kv: (
            node.children[kv[0]].visit_count if kv[0] in node.children else 0,
            node.children[kv[0]].child_mean_value_from_parent(gamma=gamma)
            if kv[0] in node.children
            else -math.inf,
            kv[1],
        ),
        reverse=True,
    )
    out: list[dict[str, object]] = []
    for move, prior in items[:top_k]:
        child = node.children.get(move)
        visits = child.visit_count if child is not None else 0
        q_val = child.child_mean_value_from_parent(gamma=gamma) if child is not None else 0.0
        win_prob = 0.5 * (q_val + 1.0)
        visit_share = (visits / total_child_visits) if total_child_visits > 0 else 0.0
        is_term = child.is_terminal if child is not None else False
        term_label = child.termination.label if (child is not None and child.termination is not None) else None
        pv = [format_move_notation(node.state.board, move, node.state.player)]
        if child is not None:
            pv.extend(_extract_pv(child, max_plies=4, gamma=gamma))
        sub_children: list[dict[str, object]] = []
        if child is not None and child.visit_count > 0 and depth + 1 < max_depth:
            sub_children = _serialize_children(
                child,
                depth=depth + 1,
                max_depth=max_depth,
                top_k=max(3, top_k - 1),
                gamma=gamma,
            )
        out.append(
            {
                "move_uci": move.uci(),
                "notation": format_move_notation(node.state.board, move, node.state.player),
                "from_sq": move.from_sq,
                "to_sq": move.to_sq,
                "from_alg": sq_to_alg(move.from_sq),
                "to_alg": sq_to_alg(move.to_sq),
                "player": node.state.player.label.lower(),
                "visits": visits,
                "visit_share": round(visit_share, 4),
                "q_value": round(q_val, 4),
                "win_prob": round(win_prob, 4),
                "prior": round(prior, 4),
                "is_terminal": is_term,
                "termination_label": term_label,
                "pv": pv,
                "children": sub_children,
            }
        )
    return out


def serialize_mcts_tree(
    root: MCTSNode,
    *,
    stats: SearchStats | None = None,
    checkpoint: str = "",
    max_depth: int = 3,
    top_k: int = 6,
    gamma: float = 0.99,
) -> dict[str, object]:
    """Serialize root evaluation and multi-ply MCTS branch tree for the Web UI."""
    root_q = root.mean_value()
    root_q_white = root_q if root.state.player == Player.WHITE else -root_q
    branches = _serialize_children(root, depth=0, max_depth=max_depth, top_k=top_k, gamma=gamma)
    return {
        "fen6": root.state.board.to_fen6(root.state.player),
        "player_to_move": root.state.player.label.lower(),
        "checkpoint": checkpoint,
        "root_visits": root.visit_count,
        "root_value": round(root_q, 4),
        "root_value_white": round(root_q_white, 4),
        "root_win_prob_white": round(0.5 * (root_q_white + 1.0), 4),
        "is_terminal": root.is_terminal,
        "termination": root.termination.to_dict() if root.termination is not None else None,
        "stats": {
            "simulations": stats.simulations,
            "elapsed_ms": round(stats.elapsed_ms, 1),
            "sims_per_sec": round(stats.sims_per_sec, 1),
            "cache_hits": stats.cache_hits,
            "cache_misses": stats.cache_misses,
        }
        if stats is not None
        else None,
        "branches": branches,
    }
