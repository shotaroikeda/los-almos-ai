"""Canonical (10, 6, 6) neural network input encoding for Los Alamos Chess.

Matches aeubanks/fairy src/nn/mod.rs:
- 5 friendly piece planes (K, Q, R, N, P)
- 5 opponent piece planes (K, Q, R, N, P)
- Zero history frames, zero metadata planes.
"""

from __future__ import annotations

import numpy as np

from los_alamos.engine import (
    Board,
    EMPTY,
    HEIGHT,
    NUM_PIECE_TYPES,
    Player,
    WIDTH,
)

IN_CHANNELS = 2 * NUM_PIECE_TYPES  # 10 (5 friendly + 5 opponent)


def encode_state(
    board: Board,
    player: Player,
    *,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Encode `board` from `player`'s perspective into (10, 6, 6).

    If `player == BLACK`, ranks are vertically flipped (y -> 5 - y) and piece colors swapped.
    Plane ordering:
      0..4 = friendly K, Q, R, N, P
      5..9 = opponent K, Q, R, N, P
    """
    arr = np.zeros((IN_CHANNELS, HEIGHT, WIDTH), dtype=dtype)
    flip = player == Player.BLACK
    squares = board.squares

    for sq, val in enumerate(squares):
        if val == EMPTY:
            continue
        y = sq // WIDTH
        x = sq % WIDTH
        if flip:
            y = HEIGHT - 1 - y
        if val <= NUM_PIECE_TYPES:
            # White piece
            pt = val - 1
            plane = pt + NUM_PIECE_TYPES if flip else pt
        else:
            # Black piece
            pt = val - 1 - NUM_PIECE_TYPES
            plane = pt if flip else pt + NUM_PIECE_TYPES
        arr[plane, y, x] = 1

    return arr


def encode_state_uint8(board: Board, player: Player) -> np.ndarray:
    """Compact uint8 representation for replay buffer storage (10 * 36 = 360 bytes/state)."""
    return encode_state(board, player, dtype=np.uint8)


def unpack_uint8_batch(states_u8: np.ndarray) -> np.ndarray:
    """Convert a (B, 10, 6, 6) uint8 replay batch to float32."""
    return states_u8.astype(np.float32, copy=True)
