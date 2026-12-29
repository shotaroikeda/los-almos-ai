"""Exact 740-action geometric policy space for 6x6 Los Alamos Chess."""

from __future__ import annotations

import numpy as np

from los_alamos.engine.types import (
    HEIGHT,
    Move,
    NUM_SQUARES,
    Player,
    WIDTH,
    flip_move_for_player,
    in_bounds,
    sq_from_xy,
)

_DIRECTIONS = (
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
    (2, 1),
    (2, -1),
    (-2, 1),
    (-2, -1),
    (1, 2),
    (1, -2),
    (-1, 2),
    (-1, -2),
)


def _build_action_space() -> tuple[tuple[Move, ...], np.ndarray]:
    unique_moves: set[tuple[int, int, int, int]] = set()
    for y in range(HEIGHT):
        for x in range(WIDTH):
            for dx, dy in _DIRECTIONS:
                if abs(dx) == 2 or abs(dy) == 2:
                    nx, ny = x + dx, y + dy
                    if in_bounds(nx, ny):
                        unique_moves.add((x, y, nx, ny))
                else:
                    nx, ny = x + dx, y + dy
                    while in_bounds(nx, ny):
                        unique_moves.add((x, y, nx, ny))
                        nx += dx
                        ny += dy

    sorted_coords = sorted(unique_moves)
    action_to_move = tuple(
        Move(from_sq=sq_from_xy(fx, fy), to_sq=sq_from_xy(tx, ty))
        for fx, fy, tx, ty in sorted_coords
    )
    move_to_action = np.full((NUM_SQUARES, NUM_SQUARES), -1, dtype=np.int16)
    for idx, m in enumerate(action_to_move):
        move_to_action[m.from_sq, m.to_sq] = idx
    return action_to_move, move_to_action


ACTION_TO_MOVE, MOVE_TO_ACTION = _build_action_space()
NUM_ACTIONS = len(ACTION_TO_MOVE)
assert NUM_ACTIONS == 740, f"Expected 740 geometric actions on 6x6, got {NUM_ACTIONS}"


def mirror_sq_x(sq: int) -> int:
    """Horizontal file reflection (a..f <-> f..a) on the 6x6 board (self-inverse)."""
    return (sq // WIDTH) * WIDTH + (WIDTH - 1 - (sq % WIDTH))


def _build_mirror_action_perm() -> np.ndarray:
    perm = np.empty(NUM_ACTIONS, dtype=np.int64)
    for idx, m in enumerate(ACTION_TO_MOVE):
        mi = int(MOVE_TO_ACTION[mirror_sq_x(m.from_sq), mirror_sq_x(m.to_sq)])
        if mi < 0:
            raise ValueError(f"Mirrored move for {m.uci()} missing from action space")
        perm[idx] = mi
    assert np.array_equal(perm[perm], np.arange(NUM_ACTIONS)), "MIRROR_ACTION_PERM must be an involution"
    return perm


MIRROR_ACTION_PERM = _build_mirror_action_perm()


def move_to_canonical_action(move: Move, player: Player) -> int:
    """Map an actual board move to its canonical policy index in 0..739."""
    cm = flip_move_for_player(move, player)
    idx = int(MOVE_TO_ACTION[cm.from_sq, cm.to_sq])
    if idx < 0:
        raise ValueError(f"Move {move.uci()} (canonical {cm.uci()}) not in 740-action space")
    return idx


def canonical_action_to_move(action_idx: int, player: Player) -> Move:
    """Map a canonical policy index in 0..739 back to the actual board move."""
    cm = ACTION_TO_MOVE[action_idx]
    return flip_move_for_player(cm, player)
