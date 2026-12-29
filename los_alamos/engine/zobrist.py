"""Deterministic 64-bit Zobrist hash keys for Los Alamos Chess (6x6)."""

from __future__ import annotations

import numpy as np

from los_alamos.engine.types import NUM_PIECE_TYPES, NUM_SQUARES

_RNG = np.random.Generator(np.random.PCG64(0xFA12705A1A405001))

# Shape: (11, 36) where index 0 is unused (EMPTY) and 1..10 are encoded piece values.
_RAW_PIECE_KEYS = _RNG.integers(0, 1 << 64, size=(2 * NUM_PIECE_TYPES, NUM_SQUARES), dtype=np.uint64)

PIECE_KEYS: tuple[tuple[int, ...], ...] = (
    (0,) * NUM_SQUARES,
    *(tuple(int(v) for v in row) for row in _RAW_PIECE_KEYS),
)

BLACK_TO_MOVE_KEY: int = int(_RNG.integers(0, 1 << 64, dtype=np.uint64))
