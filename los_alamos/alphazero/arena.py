"""Arena evaluation pitting a candidate checkpoint against the current best model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from los_alamos.alphazero.mcts import BranchingMCTS, advance_tree, select_action
from los_alamos.alphazero.network import LeafEvaluator
from los_alamos.engine import Board, BoardState, Move, Player, evaluate_termination


@dataclass(slots=True)
class ArenaResult:
    games: int
    candidate_wins: int
    baseline_wins: int
    draws: int
    score: float
    promoted: bool
    avg_plies: float

    def to_dict(self) -> dict[str, int | float | bool]:
        return {
            "games": self.games,
            "candidate_wins": self.candidate_wins,
            "baseline_wins": self.baseline_wins,
            "draws": self.draws,
            "score": round(self.score, 4),
            "promoted": self.promoted,
            "avg_plies": round(self.avg_plies, 1),
        }


def run_arena(
    candidate: LeafEvaluator,
    baseline: LeafEvaluator,
    *,
    num_games: int = 10,
    simulations: int = 40,
    c_puct: float = 1.5,
    batch_size: int = 8,
    promotion_threshold: float = 0.55,
    opening_temp_plies: int = 4,
    opening_temperature: float = 0.35,
    flag_path: Path | None = None,
    seed: int | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> ArenaResult:
    """Play alternating-color games between `candidate` and `baseline`."""
    rng = np.random.default_rng(seed)
    cand_mcts = BranchingMCTS(candidate, c_puct=c_puct, batch_size=batch_size, flag_path=flag_path)
    base_mcts = BranchingMCTS(baseline, c_puct=c_puct, batch_size=batch_size, flag_path=flag_path)

    cand_wins = 0
    base_wins = 0
    draws = 0
    total_plies = 0
    played = 0

    for g in range(num_games):
        if stop_check is not None and stop_check():
            break
        cand_color = Player.WHITE if g % 2 == 0 else Player.BLACK
        board = Board.los_alamos()
        state = BoardState(board, Player.WHITE)
        visited: set[BoardState] = set()
        move_history: list[Move] = []
        cand_root = cand_mcts.make_root(state, ply=0)
        base_root = base_mcts.make_root(state, ply=0)

        term = None
        while True:
            if stop_check is not None and stop_check():
                break
            term = evaluate_termination(
                state,
                visited,
                move_history=move_history,
                flag_path=flag_path,
            )
            if term is not None:
                break

            ply = len(move_history)
            is_cand_turn = state.player == cand_color
            mcts = cand_mcts if is_cand_turn else base_mcts
            root = cand_root if is_cand_turn else base_root
            if root is None:
                root = mcts.make_root(state, ply=ply)

            mcts.search(root, visited, simulations, move_history=move_history, root_noise=False, rng=rng)
            if root.is_terminal and root.termination is not None:
                term = root.termination
                break

            temp = opening_temperature if ply < opening_temp_plies else 0.0
            move, _ = select_action(root, temperature=temp, rng=rng)

            visited.add(state)
            move_history.append(move)
            state = state.make_move(move)
            cand_root = advance_tree(cand_root, move)
            base_root = advance_tree(base_root, move)

        if term is None:
            break
        played += 1
        total_plies += len(move_history)
        if term.winner is None:
            draws += 1
        elif term.winner == cand_color:
            cand_wins += 1
        else:
            base_wins += 1

    if played == 0:
        return ArenaResult(
            games=0,
            candidate_wins=0,
            baseline_wins=0,
            draws=0,
            score=0.0,
            promoted=False,
            avg_plies=0.0,
        )
    score = (cand_wins + 0.5 * draws) / played
    return ArenaResult(
        games=played,
        candidate_wins=cand_wins,
        baseline_wins=base_wins,
        draws=draws,
        score=score,
        promoted=score >= promotion_threshold,
        avg_plies=total_plies / played,
    )
