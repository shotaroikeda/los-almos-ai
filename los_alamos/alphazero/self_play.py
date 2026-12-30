"""Self-play runner with double-buffered multi-game CPU MCTS <-> large-batch GPU inference."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from los_alamos.alphazero.encoding import encode_state_uint8
from los_alamos.alphazero.mcts import (
    BranchingMCTS,
    MCTSNode,
    add_dirichlet_noise,
    advance_tree,
    attach_immediate_terminals,
    draw_mask_from_actions,
    expand_win_in_one_leaf,
    greedy_mcts_move,
    legal_mask_from_moves,
    masked_softmax_priors,
    scan_immediate_move_outcomes,
    select_action,
    winning_immediate_moves,
)
from los_alamos.alphazero.network import EvalRequest, InFlightBatch, LeafEvaluator
from los_alamos.engine import (
    Board,
    BoardState,
    EMPTY,
    GameTermination,
    Move,
    PieceType,
    Player,
    all_legal_moves,
    decode_piece,
    evaluate_termination,
    move_to_canonical_action,
)


def _policy_surprise_kl(pi: np.ndarray, raw_priors: dict[Move, float], player: Player) -> float:
    """Compute policy surprise D_KL(pi || P_raw) in nats for a searched position."""
    kl = 0.0
    for move, prior in raw_priors.items():
        idx = move_to_canonical_action(move, player)
        p_pi = float(pi[idx])
        if p_pi > 0.0:
            p_raw = max(float(prior), 1e-12)
            kl += p_pi * math.log(p_pi / p_raw)
    return max(0.0, kl)


@dataclass(slots=True)
class SelfPlayConfig:
    simulations: int = 56
    fast_simulations: int = 18
    full_search_prob: float = 0.5
    use_playout_cap: bool = True
    c_puct: float = 1.5
    batch_size: int = 8  # leaves per game per GPU batch
    concurrent_games: int = 32  # total concurrent games split across 2 double-buffered cohorts
    dirichlet_alpha: float = 0.35
    dirichlet_eps: float = 0.25
    use_entropy_temp: bool = True
    use_policy_target_pruning: bool = True
    gamma: float = 0.99
    fpu_reduction: float = 0.20
    fpu_reduction_end: float | None = 0.50
    root_fpu_reduction: float = 0.10
    root_fpu_reduction_end: float | None = 0.50
    temp_drop_ply: int = 12
    flag_path: Path | None = None


@dataclass(slots=True)
class GameTelemetry:
    # Game actions
    plies: int = 0
    captures: int = 0
    promotions: int = 0
    # Model vs. random exploration
    full_noisy_plies: int = 0
    fast_pure_model_plies: int = 0
    dirichlet_prior_flips: int = 0
    greedy_plies: int = 0
    temp_plies: int = 0
    random_temp_deviations: int = 0
    played_matched_model_top1: int = 0
    played_explored_off_model: int = 0
    mcts_overrode_model_top1: int = 0
    puct_decisions: int = 0
    puct_explore_overrides: int = 0
    # Rollout & tree stats
    total_simulations: int = 0
    nn_leaf_evals: int = 0
    terminal_leaf_hits: int = 0
    depth_sum: int = 0
    max_depth: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    tree_reuses: int = 0
    inherited_visits_sum: int = 0
    legal_moves_sum: int = 0
    model_entropy_sum: float = 0.0
    mcts_entropy_sum: float = 0.0
    root_abs_q_sum: float = 0.0
    policy_surprise_sum: float = 0.0
    policy_surprise_count: int = 0


@dataclass(slots=True)
class SelfPlayGameResult:
    samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]]  # (state_u8, pi_740, legal_740, z, draw_740)
    termination: GameTermination
    plies: int
    moves_uci: list[str]
    telemetry: GameTelemetry = field(default_factory=GameTelemetry)


@dataclass(slots=True)
class _GameSlot:
    state: BoardState
    visited: set[BoardState]
    move_history: list[Move]
    raw_examples: list[tuple[np.ndarray, np.ndarray, np.ndarray, Player, np.ndarray, int]]
    tel: GameTelemetry
    root: MCTSNode | None
    ply_initialized: bool = False
    is_full: bool = True
    target_sims: int = 0
    sims_done: int = 0
    noise_applied_this_ply: bool = False
    # Per-batch transient state while GPU runs
    pending_root_req_idx: int | None = None
    pending_root_legal: list[Move] | None = None
    pending_root_imm_terms: dict[Move, tuple[float, GameTermination]] | None = None
    pending_leaf_req_indices: list[int] = field(default_factory=list)
    pending_leaf_paths: list[list[MCTSNode]] = field(default_factory=list)
    pending_leaf_legals: list[list[Move]] = field(default_factory=list)
    pending_leaf_imm_terms: list[dict[Move, tuple[float, GameTermination]]] = field(default_factory=list)
    in_flight_vl_paths: list[list[MCTSNode]] = field(default_factory=list)


@dataclass(slots=True)
class _InFlightCohortJob:
    in_flight: InFlightBatch | None
    active_slots: list[_GameSlot]


def _entropy_of_probs(probs) -> float:
    h = 0.0
    for p in probs:
        fp = float(p)
        if fp > 1e-12:
            h -= fp * math.log(fp)
    return h


class SelfPlayRunner:
    def __init__(self, evaluator: LeafEvaluator, config: SelfPlayConfig | None = None) -> None:
        self.evaluator = evaluator
        self.config = config or SelfPlayConfig()
        self.mcts = BranchingMCTS(
            evaluator,
            c_puct=self.config.c_puct,
            batch_size=self.config.batch_size,
            dirichlet_alpha=self.config.dirichlet_alpha,
            dirichlet_eps=self.config.dirichlet_eps,
            use_entropy_temp=self.config.use_entropy_temp,
            gamma=self.config.gamma,
            fpu_reduction=self.config.fpu_reduction,
            fpu_reduction_end=self.config.fpu_reduction_end,
            root_fpu_reduction=self.config.root_fpu_reduction,
            root_fpu_reduction_end=self.config.root_fpu_reduction_end,
            flag_path=self.config.flag_path,
        )

    def _new_slot(self) -> _GameSlot:
        board = Board.los_alamos()
        state = BoardState(board, Player.WHITE)
        root = self.mcts.make_root(state, ply=0)
        return _GameSlot(
            state=state,
            visited=set(),
            move_history=[],
            raw_examples=[],
            tel=GameTelemetry(),
            root=root,
        )

    def _finalize_slot(self, slot: _GameSlot, term: GameTermination) -> SelfPlayGameResult:
        total_plies = len(slot.move_history)
        slot.tel.plies = total_plies
        gamma = self.config.gamma
        samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, float]] = []
        for item in slot.raw_examples:
            if len(item) == 7:
                st_u8, pi, mask, pl, draw_u8, sample_ply, surprise = item
            else:
                st_u8, pi, mask, pl, draw_u8, sample_ply = item
                surprise = -1.0
            raw_v = term.value_for(pl)
            if raw_v == 0.0 or gamma >= 1.0:
                disc_v = float(raw_v)
            else:
                plies_to_end = max(1, total_plies - sample_ply)
                disc_v = float(raw_v * (gamma ** plies_to_end))
            samples.append((st_u8, pi, mask, disc_v, draw_u8, surprise))
        return SelfPlayGameResult(
            samples=samples,
            termination=term,
            plies=total_plies,
            moves_uci=[m.uci() for m in slot.move_history],
            telemetry=slot.tel,
        )

    def _apply_ply_move(self, slot: _GameSlot, rng: np.random.Generator) -> None:
        root = slot.root
        assert root is not None
        ply = len(slot.move_history)
        temperature = 1.0 if ply < self.config.temp_drop_ply else 0.0
        move, pi = select_action(
            root,
            temperature=temperature,
            rng=rng,
            prune_target=(slot.is_full and self.config.use_policy_target_pruning),
            c_puct=self.config.c_puct,
            gamma=self.config.gamma,
        )
        mcts_top1 = greedy_mcts_move(root)
        raw_base = root.raw_priors if root.raw_priors else root.priors
        raw_model_top1 = max(raw_base, key=lambda m: raw_base[m])

        tel = slot.tel
        if temperature <= 1e-3:
            tel.greedy_plies += 1
        else:
            tel.temp_plies += 1
            if move != mcts_top1:
                tel.random_temp_deviations += 1

        if move == raw_model_top1:
            tel.played_matched_model_top1 += 1
        else:
            tel.played_explored_off_model += 1

        if mcts_top1 != raw_model_top1:
            tel.mcts_overrode_model_top1 += 1

        tel.legal_moves_sum += len(root.priors)
        tel.model_entropy_sum += _entropy_of_probs(raw_base.values())
        tel.mcts_entropy_sum += _entropy_of_probs(pi[pi > 0.0])
        tel.root_abs_q_sum += abs(root.mean_value())

        if slot.state.board.get(move.to_sq) != EMPTY:
            tel.captures += 1
        moving_val = slot.state.board.get(move.from_sq)
        if moving_val != EMPTY:
            _, pt = decode_piece(moving_val)
            to_y = move.to_sq // 6
            if pt == PieceType.PAWN and (to_y == 0 or to_y == 5):
                tel.promotions += 1

        if slot.is_full:
            surprise = _policy_surprise_kl(pi, raw_base, slot.state.player)
            tel.policy_surprise_sum += surprise
            tel.policy_surprise_count += 1
            st_u8 = encode_state_uint8(slot.state.board, slot.state.player)
            legal_list = list(root.priors.keys())
            mask_u8 = legal_mask_from_moves(legal_list, slot.state.player)
            draw_actions, _ = scan_immediate_move_outcomes(slot.state, legal_list, slot.visited)
            draw_u8 = draw_mask_from_actions(draw_actions)
            slot.raw_examples.append((st_u8, pi, mask_u8, slot.state.player, draw_u8, ply, surprise))

        slot.visited.add(slot.state)
        slot.move_history.append(move)
        slot.state = slot.state.make_move(move)
        slot.root = advance_tree(root, move)
        slot.ply_initialized = False
        slot.sims_done = 0
        slot.noise_applied_this_ply = False

    def _prepare_and_submit_cohort(
        self,
        cohort: list[_GameSlot | None],
        *,
        num_games: int,
        games_started: list[int],
        completed: list[SelfPlayGameResult],
        rng: np.random.Generator,
        on_game_done: Callable[[SelfPlayGameResult], None] | None,
    ) -> _InFlightCohortJob:
        requests: list[EvalRequest] = []
        active_slots: list[_GameSlot] = []
        leaves_per_game = max(1, self.config.batch_size)

        for idx in range(len(cohort)):
            while True:
                slot = cohort[idx]
                if slot is None:
                    if games_started[0] < num_games:
                        slot = self._new_slot()
                        cohort[idx] = slot
                        games_started[0] += 1
                    else:
                        break

                slot.pending_root_req_idx = None
                slot.pending_root_legal = None
                slot.pending_root_imm_terms = None
                slot.pending_leaf_req_indices.clear()
                slot.pending_leaf_paths.clear()
                slot.pending_leaf_legals.clear()
                slot.pending_leaf_imm_terms.clear()
                slot.in_flight_vl_paths.clear()

                # Initialize ply if needed
                if not slot.ply_initialized:
                    term = evaluate_termination(
                        slot.state,
                        slot.visited,
                        move_history=slot.move_history,
                        flag_path=self.config.flag_path,
                    )
                    if term is not None:
                        res = self._finalize_slot(slot, term)
                        completed.append(res)
                        if on_game_done is not None:
                            on_game_done(res)
                        cohort[idx] = None
                        continue

                    if self.config.use_playout_cap and self.config.fast_simulations < self.config.simulations:
                        slot.is_full = bool(rng.random() < self.config.full_search_prob)
                        slot.target_sims = self.config.simulations if slot.is_full else self.config.fast_simulations
                    else:
                        slot.is_full = True
                        slot.target_sims = self.config.simulations

                    ply = len(slot.move_history)
                    if slot.root is None:
                        slot.root = self.mcts.make_root(slot.state, ply=ply)
                    elif ply > 0 and slot.root.is_expanded:
                        slot.tel.tree_reuses += 1
                        slot.tel.inherited_visits_sum += slot.root.visit_count

                    slot.sims_done = 0
                    slot.noise_applied_this_ply = False
                    slot.ply_initialized = True

                root = slot.root
                assert root is not None

                # Case A: Root itself needs expansion or authentic NN priors
                if (not root.is_expanded or not root.has_nn_priors) and not root.is_terminal:
                    if root.is_expanded and not root.has_nn_priors:
                        legal = (
                            list(root.priors.keys())
                            if root.priors
                            else all_legal_moves(root.state.board, root.state.player)
                        )
                    else:
                        legal = all_legal_moves(root.state.board, root.state.player)
                        term = evaluate_termination(
                            root.state,
                            slot.visited,
                            move_history=slot.move_history,
                            flag_path=self.config.flag_path,
                            legal_moves=legal,
                        )
                        if term is not None:
                            root.is_terminal = True
                            root.terminal_value = term.value_for(root.state.player)
                            root.termination = term
                            root.visit_count += 1
                            root.value_sum += root.terminal_value
                            slot.tel.terminal_leaf_hits += 1
                            res = self._finalize_slot(slot, term)
                            completed.append(res)
                            if on_game_done is not None:
                                on_game_done(res)
                            cohort[idx] = None
                            continue

                    draw_actions, imm_terms = scan_immediate_move_outcomes(root.state, legal, slot.visited)
                    slot.pending_root_req_idx = len(requests)
                    slot.pending_root_legal = legal
                    slot.pending_root_imm_terms = imm_terms
                    requests.append(EvalRequest(root.state.board, root.state.player, draw_actions=draw_actions))
                    active_slots.append(slot)
                    break

                if root.is_terminal and root.termination is not None:
                    res = self._finalize_slot(slot, root.termination)
                    completed.append(res)
                    if on_game_done is not None:
                        on_game_done(res)
                    cohort[idx] = None
                    continue

                # Case B: Root is expanded -> apply Dirichlet noise once per ply if full search
                if not slot.noise_applied_this_ply:
                    slot.noise_applied_this_ply = True
                    if slot.is_full:
                        flipped = add_dirichlet_noise(
                            root,
                            alpha=self.config.dirichlet_alpha,
                            eps=self.config.dirichlet_eps,
                            use_entropy_temp=self.config.use_entropy_temp,
                            rng=rng,
                        )
                        slot.tel.full_noisy_plies += 1
                        if flipped:
                            slot.tel.dirichlet_prior_flips += 1
                    else:
                        slot.tel.fast_pure_model_plies += 1

                # Traverse up to `leaves_per_game` virtual-loss paths for this game
                cur_batch = min(leaves_per_game, slot.target_sims - slot.sims_done)
                pending_leaf_ids: set[int] = set()
                tel = slot.tel

                for _ in range(cur_batch):
                    node = root
                    path: list[MCTSNode] = [root]
                    path_visited: set[BoardState] = set()
                    path_moves: list[Move] = list(slot.move_history)

                    node.virtual_loss += 1
                    slot.in_flight_vl_paths.append(path)

                    while node.is_expanded and not node.is_terminal:
                        move, explored_over_q = self.mcts._select_child_move(node)
                        tel.puct_decisions += 1
                        if explored_over_q:
                            tel.puct_explore_overrides += 1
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
                        self.mcts._release_virtual_loss(path)
                        slot.in_flight_vl_paths.pop()
                        self.mcts._backup_path(path, node.terminal_value)
                        d = len(path) - 1
                        tel.depth_sum += d
                        if d > tel.max_depth:
                            tel.max_depth = d
                        tel.terminal_leaf_hits += 1
                        tel.total_simulations += 1
                        slot.sims_done += 1
                        continue

                    if id(node) in pending_leaf_ids:
                        continue

                    legal = all_legal_moves(node.state.board, node.state.player)
                    term = evaluate_termination(
                        node.state,
                        slot.visited | path_visited,
                        move_history=path_moves,
                        flag_path=self.config.flag_path,
                        legal_moves=legal,
                    )
                    if term is not None:
                        node.is_terminal = True
                        node.terminal_value = term.value_for(node.state.player)
                        node.termination = term
                        self.mcts._release_virtual_loss(path)
                        slot.in_flight_vl_paths.pop()
                        self.mcts._backup_path(path, node.terminal_value)
                        d = len(path) - 1
                        tel.depth_sum += d
                        if d > tel.max_depth:
                            tel.max_depth = d
                        tel.terminal_leaf_hits += 1
                        tel.total_simulations += 1
                        slot.sims_done += 1
                        continue

                    draw_actions, imm_terms = scan_immediate_move_outcomes(
                        node.state, legal, slot.visited | path_visited
                    )
                    win_moves = winning_immediate_moves(imm_terms)
                    if win_moves:
                        expand_win_in_one_leaf(node, legal, imm_terms, win_moves)
                        self.mcts._release_virtual_loss(path)
                        slot.in_flight_vl_paths.pop()
                        self.mcts._backup_path(path, self.config.gamma)
                        d = len(path) - 1
                        tel.depth_sum += d
                        if d > tel.max_depth:
                            tel.max_depth = d
                        tel.terminal_leaf_hits += 1
                        tel.total_simulations += 1
                        slot.sims_done += 1
                        continue
                    pending_leaf_ids.add(id(node))
                    slot.pending_leaf_req_indices.append(len(requests))
                    slot.pending_leaf_paths.append(path)
                    slot.pending_leaf_legals.append(legal)
                    slot.pending_leaf_imm_terms.append(imm_terms)
                    requests.append(EvalRequest(node.state.board, node.state.player, draw_actions=draw_actions))

                # Release any vl paths right away if no GPU evals queued for this slot
                if not slot.pending_leaf_req_indices:
                    for path in slot.in_flight_vl_paths:
                        self.mcts._release_virtual_loss(path)
                    slot.in_flight_vl_paths.clear()
                    if slot.sims_done >= slot.target_sims:
                        self._apply_ply_move(slot, rng)
                        continue
                    active_slots.append(slot)
                    break

                active_slots.append(slot)
                break

        if requests:
            in_flight = self.evaluator.submit_batch(requests)
        else:
            in_flight = None
        return _InFlightCohortJob(in_flight=in_flight, active_slots=active_slots)

    def _finish_and_advance_cohort(
        self,
        job: _InFlightCohortJob,
        rng: np.random.Generator,
    ) -> None:
        outputs = (
            self.evaluator.finish_batch(job.in_flight)
            if job.in_flight is not None
            else []
        )

        for slot in job.active_slots:
            tel = slot.tel
            # Finish root expansion if pending
            if slot.pending_root_req_idx is not None and slot.pending_root_legal is not None:
                logits, val = outputs[slot.pending_root_req_idx]
                root = slot.root
                assert root is not None
                priors = masked_softmax_priors(logits, slot.pending_root_legal, root.state.player)
                init_val = (
                    self.config.gamma
                    if (slot.pending_root_imm_terms and winning_immediate_moves(slot.pending_root_imm_terms))
                    else val
                )
                root.raw_priors = dict(priors)
                root.priors = dict(priors)
                root.has_nn_priors = True
                if not root.is_expanded:
                    root.is_expanded = True
                    root.visit_count += 1
                    root.value_sum += init_val
                if slot.pending_root_imm_terms:
                    attach_immediate_terminals(root, slot.pending_root_imm_terms)
                tel.nn_leaf_evals += 1
                slot.pending_root_req_idx = None
                slot.pending_root_legal = None
                slot.pending_root_imm_terms = None

            # Finish rollout leaf expansions
            if slot.pending_leaf_req_indices:
                for req_idx, path, legal, imm_terms in zip(
                    slot.pending_leaf_req_indices,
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
                    self.mcts._backup_path(path, val)
                    d = len(path) - 1
                    tel.depth_sum += d
                    if d > tel.max_depth:
                        tel.max_depth = d
                    tel.nn_leaf_evals += 1
                    tel.total_simulations += 1
                    slot.sims_done += 1

                for path in slot.in_flight_vl_paths:
                    self.mcts._release_virtual_loss(path)
                slot.in_flight_vl_paths.clear()
                slot.pending_leaf_req_indices.clear()
                slot.pending_leaf_paths.clear()
                slot.pending_leaf_legals.clear()
                slot.pending_leaf_imm_terms.clear()

            if slot.ply_initialized and slot.sims_done >= slot.target_sims and slot.root is not None and slot.root.is_expanded:
                self._apply_ply_move(slot, rng)

    def play_games(
        self,
        num_games: int,
        *,
        rng: np.random.Generator | None = None,
        stop_check: Callable[[], bool] | None = None,
        on_game_done: Callable[[SelfPlayGameResult], None] | None = None,
    ) -> list[SelfPlayGameResult]:
        """Play `num_games` concurrently using 2 double-buffered cohorts to overlap CPU & GPU."""
        if num_games <= 0:
            return []
        gen = rng if rng is not None else np.random.default_rng()
        total_conc = max(1, min(self.config.concurrent_games, num_games))
        c0_size = max(1, (total_conc + 1) // 2)
        c1_size = max(0, total_conc - c0_size)

        cohorts: list[list[_GameSlot | None]] = [[None] * c0_size]
        if c1_size > 0:
            cohorts.append([None] * c1_size)

        cache_obj = getattr(self.evaluator, "cache", None)
        hits_before = cache_obj.hits if cache_obj is not None else 0
        misses_before = cache_obj.misses if cache_obj is not None else 0

        games_started = [0]
        completed: list[SelfPlayGameResult] = []
        jobs: list[_InFlightCohortJob | None] = [None] * len(cohorts)

        def _has_active(c_idx: int) -> bool:
            return any(s is not None for s in cohorts[c_idx])

        def _any_cohort_active() -> bool:
            return any(_has_active(i) for i in range(len(cohorts)))

        # Prime cohort 0
        jobs[0] = self._prepare_and_submit_cohort(
            cohorts[0],
            num_games=num_games,
            games_started=games_started,
            completed=completed,
            rng=gen,
            on_game_done=on_game_done,
        )

        # Double-buffered overlap loop
        while any(j is not None and j.active_slots for j in jobs) or _any_cohort_active() or games_started[0] < num_games:
            if stop_check is not None and stop_check():
                # Finish any in-flight GPU work cleanly before returning
                for j in jobs:
                    if j is not None and j.in_flight is not None:
                        self.evaluator.finish_batch(j.in_flight)
                break

            if len(cohorts) == 1:
                job0 = jobs[0]
                if job0 is not None and job0.active_slots:
                    self._finish_and_advance_cohort(job0, gen)
                if games_started[0] < num_games or _has_active(0):
                    jobs[0] = self._prepare_and_submit_cohort(
                        cohorts[0],
                        num_games=num_games,
                        games_started=games_started,
                        completed=completed,
                        rng=gen,
                        on_game_done=on_game_done,
                    )
                else:
                    jobs[0] = None
            else:
                # While cohort 0's GPU batch executes, prepare & submit cohort 1 on CPU
                if jobs[1] is None and (games_started[0] < num_games or _has_active(1)):
                    jobs[1] = self._prepare_and_submit_cohort(
                        cohorts[1],
                        num_games=num_games,
                        games_started=games_started,
                        completed=completed,
                        rng=gen,
                        on_game_done=on_game_done,
                    )

                # Sync & advance cohort 0, immediately resubmit next batch for cohort 0 while cohort 1 runs
                job0 = jobs[0]
                if job0 is not None and job0.active_slots:
                    self._finish_and_advance_cohort(job0, gen)
                if games_started[0] < num_games or _has_active(0):
                    jobs[0] = self._prepare_and_submit_cohort(
                        cohorts[0],
                        num_games=num_games,
                        games_started=games_started,
                        completed=completed,
                        rng=gen,
                        on_game_done=on_game_done,
                    )
                else:
                    jobs[0] = None

                # Sync & advance cohort 1
                job1 = jobs[1]
                if job1 is not None and job1.active_slots:
                    self._finish_and_advance_cohort(job1, gen)
                    jobs[1] = None

        # Assign exact aggregate cache hit/miss deltas onto the first completed game telemetry
        if completed:
            hits_after = cache_obj.hits if cache_obj is not None else 0
            misses_after = cache_obj.misses if cache_obj is not None else 0
            completed[0].telemetry.cache_hits = hits_after - hits_before
            completed[0].telemetry.cache_misses = misses_after - misses_before

        return completed

    def play_game(
        self,
        *,
        rng: np.random.Generator | None = None,
        stop_check: Callable[[], bool] | None = None,
    ) -> SelfPlayGameResult | None:
        results = self.play_games(1, rng=rng, stop_check=stop_check)
        return results[0] if results else None
