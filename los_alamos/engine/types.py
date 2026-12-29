"""Core constants, player/piece enums, square helpers, and Move type."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

WIDTH = 6
HEIGHT = 6
NUM_SQUARES = WIDTH * HEIGHT
MAX_DEPTH = 200

FILES = "abcdef"
RANKS = "123456"


class Player(IntEnum):
    WHITE = 0
    BLACK = 1

    @property
    def next(self) -> "Player":
        return Player.BLACK if self == Player.WHITE else Player.WHITE

    @property
    def label(self) -> str:
        return "White" if self == Player.WHITE else "Black"

    @property
    def fen_char(self) -> str:
        return "w" if self == Player.WHITE else "b"


class PieceType(IntEnum):
    """Piece type ordering matching aeubanks/fairy src/nn/mod.rs."""

    KING = 0
    QUEEN = 1
    ROOK = 2
    KNIGHT = 3
    PAWN = 4


NUM_PIECE_TYPES = 5

PIECE_CHARS: tuple[str, ...] = ("K", "Q", "R", "N", "P")
CHAR_TO_PIECE_TYPE: dict[str, PieceType] = {
    "k": PieceType.KING,
    "q": PieceType.QUEEN,
    "r": PieceType.ROOK,
    "n": PieceType.KNIGHT,
    "p": PieceType.PAWN,
}

# Encoded square values: 0 = empty, 1..5 = White K,Q,R,N,P, 6..10 = Black k,q,r,n,p
EMPTY = 0


def encode_piece(player: Player, piece_type: PieceType) -> int:
    return 1 + int(player) * NUM_PIECE_TYPES + int(piece_type)


def decode_piece(val: int) -> tuple[Player, PieceType]:
    idx = val - 1
    if idx < NUM_PIECE_TYPES:
        return Player.WHITE, PieceType(idx)
    return Player.BLACK, PieceType(idx - NUM_PIECE_TYPES)


def piece_char(val: int) -> str:
    if val == EMPTY:
        return "."
    player, pt = decode_piece(val)
    ch = PIECE_CHARS[pt]
    return ch if player == Player.WHITE else ch.lower()


def sq_from_xy(x: int, y: int) -> int:
    return y * WIDTH + x


def sq_to_xy(sq: int) -> tuple[int, int]:
    return sq % WIDTH, sq // WIDTH


def in_bounds(x: int, y: int) -> bool:
    return 0 <= x < WIDTH and 0 <= y < HEIGHT


def flip_sq_y(sq: int) -> int:
    x = sq % WIDTH
    y = sq // WIDTH
    return (HEIGHT - 1 - y) * WIDTH + x


def sq_to_alg(sq: int) -> str:
    x, y = sq_to_xy(sq)
    return f"{FILES[x]}{RANKS[y]}"


def alg_to_sq(s: str) -> int:
    if len(s) != 2:
        raise ValueError(f"Invalid algebraic square: {s!r}")
    x = FILES.find(s[0])
    y = RANKS.find(s[1])
    if x < 0 or y < 0:
        raise ValueError(f"Invalid algebraic square: {s!r}")
    return sq_from_xy(x, y)


@dataclass(frozen=True, slots=True)
class Move:
    from_sq: int
    to_sq: int

    def uci(self) -> str:
        return f"{sq_to_alg(self.from_sq)}{sq_to_alg(self.to_sq)}"

    def coords_str(self) -> str:
        fx, fy = sq_to_xy(self.from_sq)
        tx, ty = sq_to_xy(self.to_sq)
        return f"{fx} {fy} -> {tx} {ty}"

    @classmethod
    def from_uci(cls, s: str) -> "Move":
        if len(s) != 4:
            raise ValueError(f"Invalid move UCI string: {s!r}")
        return cls(from_sq=alg_to_sq(s[:2]), to_sq=alg_to_sq(s[2:4]))


def flip_move_for_player(move: Move, player: Player) -> Move:
    """Vertical reflection matching aeubanks/fairy::flip_move_for_player (self-inverse)."""
    if player == Player.WHITE:
        return move
    return Move(from_sq=flip_sq_y(move.from_sq), to_sq=flip_sq_y(move.to_sq))
