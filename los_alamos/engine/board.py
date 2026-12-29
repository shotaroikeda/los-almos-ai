"""Compact 6x6 Los Alamos Chess board state with incremental Zobrist hashing."""

from __future__ import annotations

from dataclasses import dataclass

from los_alamos.engine.types import (
    CHAR_TO_PIECE_TYPE,
    EMPTY,
    HEIGHT,
    Move,
    NUM_SQUARES,
    PieceType,
    Player,
    WIDTH,
    decode_piece,
    encode_piece,
    piece_char,
    sq_from_xy,
    sq_to_xy,
)
from los_alamos.engine.zobrist import PIECE_KEYS

WHITE_KING_VAL = encode_piece(Player.WHITE, PieceType.KING)
BLACK_KING_VAL = encode_piece(Player.BLACK, PieceType.KING)
WHITE_PAWN_VAL = encode_piece(Player.WHITE, PieceType.PAWN)
BLACK_PAWN_VAL = encode_piece(Player.BLACK, PieceType.PAWN)
WHITE_QUEEN_VAL = encode_piece(Player.WHITE, PieceType.QUEEN)
BLACK_QUEEN_VAL = encode_piece(Player.BLACK, PieceType.QUEEN)

BACK_RANK_TYPES: tuple[PieceType, ...] = (
    PieceType.ROOK,
    PieceType.KNIGHT,
    PieceType.QUEEN,
    PieceType.KING,
    PieceType.KNIGHT,
    PieceType.ROOK,
)


@dataclass(frozen=True, slots=True)
class Board:
    """Immutable 6x6 board matching aeubanks/fairy presets::los_alamos."""

    squares: tuple[int, ...]
    king_sq_white: int | None
    king_sq_black: int | None
    piece_count: int
    zobrist: int

    @classmethod
    def from_squares(cls, squares: list[int] | tuple[int, ...]) -> "Board":
        if len(squares) != NUM_SQUARES:
            raise ValueError(f"Expected {NUM_SQUARES} squares, got {len(squares)}")
        sq_tuple = tuple(int(v) for v in squares)
        k_white: int | None = None
        k_black: int | None = None
        count = 0
        z = 0
        for sq, val in enumerate(sq_tuple):
            if val != EMPTY:
                count += 1
                z ^= PIECE_KEYS[val][sq]
                if val == WHITE_KING_VAL:
                    k_white = sq
                elif val == BLACK_KING_VAL:
                    k_black = sq
        return cls(
            squares=sq_tuple,
            king_sq_white=k_white,
            king_sq_black=k_black,
            piece_count=count,
            zobrist=z,
        )

    @classmethod
    def empty(cls) -> "Board":
        return cls(
            squares=(EMPTY,) * NUM_SQUARES,
            king_sq_white=None,
            king_sq_black=None,
            piece_count=0,
            zobrist=0,
        )

    @classmethod
    def with_pieces(cls, pieces: list[tuple[int, int, Player, PieceType]]) -> "Board":
        """Build a board from (x, y, player, piece_type) tuples."""
        arr = [EMPTY] * NUM_SQUARES
        for x, y, player, pt in pieces:
            sq = sq_from_xy(x, y)
            if arr[sq] != EMPTY:
                raise ValueError(f"Duplicate piece at ({x}, {y})")
            arr[sq] = encode_piece(player, pt)
        return cls.from_squares(arr)

    @classmethod
    def los_alamos(cls) -> "Board":
        """Standard 6x6 Los Alamos setup: RNQKNR / PPPPPP / 6 / 6 / pppppp / rnqknr."""
        arr = [EMPTY] * NUM_SQUARES
        for x, pt in enumerate(BACK_RANK_TYPES):
            arr[sq_from_xy(x, 0)] = encode_piece(Player.WHITE, pt)
            arr[sq_from_xy(x, 1)] = WHITE_PAWN_VAL
            arr[sq_from_xy(x, HEIGHT - 2)] = BLACK_PAWN_VAL
            arr[sq_from_xy(x, HEIGHT - 1)] = encode_piece(Player.BLACK, pt)
        return cls.from_squares(arr)

    def get(self, sq: int) -> int:
        return self.squares[sq]

    def get_xy(self, x: int, y: int) -> int:
        return self.squares[y * WIDTH + x]

    def king_sq(self, player: Player) -> int | None:
        return self.king_sq_white if player == Player.WHITE else self.king_sq_black

    def make_move(self, move: Move) -> "Board":
        """Execute a pseudo-legal move with mandatory queen promotion and no castling/ep."""
        from_sq = move.from_sq
        to_sq = move.to_sq
        if from_sq == to_sq:
            raise ValueError(f"Zero-length move: {move}")

        moving = self.squares[from_sq]
        if moving == EMPTY:
            raise ValueError(f"No piece on source square {from_sq}")

        captured = self.squares[to_sq]
        player, pt = decode_piece(moving)
        if captured != EMPTY:
            cap_player, _ = decode_piece(captured)
            if cap_player == player:
                raise ValueError(f"Cannot capture own piece with move {move.uci()}")

        # Mandatory queen promotion on rank 0 or rank 5
        to_y = to_sq // WIDTH
        placed = moving
        if pt == PieceType.PAWN and (to_y == 0 or to_y == HEIGHT - 1):
            placed = WHITE_QUEEN_VAL if player == Player.WHITE else BLACK_QUEEN_VAL

        arr = list(self.squares)
        arr[from_sq] = EMPTY
        arr[to_sq] = placed

        z = self.zobrist
        z ^= PIECE_KEYS[moving][from_sq]
        if captured != EMPTY:
            z ^= PIECE_KEYS[captured][to_sq]
        z ^= PIECE_KEYS[placed][to_sq]

        piece_count = self.piece_count - (1 if captured != EMPTY else 0)

        k_white = self.king_sq_white
        k_black = self.king_sq_black
        if captured == WHITE_KING_VAL:
            k_white = None
        elif captured == BLACK_KING_VAL:
            k_black = None
        if moving == WHITE_KING_VAL:
            k_white = to_sq
        elif moving == BLACK_KING_VAL:
            k_black = to_sq

        return Board(
            squares=tuple(arr),
            king_sq_white=k_white,
            king_sq_black=k_black,
            piece_count=piece_count,
            zobrist=z,
        )

    def to_fen6(self, player: Player) -> str:
        """Return a 6-rank FEN-like string (ranks 6 down to 1) plus side to move."""
        rows: list[str] = []
        for y in range(HEIGHT - 1, -1, -1):
            empty_run = 0
            row_chars: list[str] = []
            for x in range(WIDTH):
                val = self.squares[y * WIDTH + x]
                if val == EMPTY:
                    empty_run += 1
                else:
                    if empty_run:
                        row_chars.append(str(empty_run))
                        empty_run = 0
                    row_chars.append(piece_char(val))
            if empty_run:
                row_chars.append(str(empty_run))
            rows.append("".join(row_chars))
        return f"{'/'.join(rows)} {player.fen_char}"

    @classmethod
    def from_fen6(cls, fen: str) -> tuple["Board", Player]:
        """Parse a 6-rank FEN-like string like 'rnqknr/pppppp/6/6/PPPPPP/RNQKNR w'."""
        parts = fen.strip().split()
        if len(parts) not in (1, 2):
            raise ValueError(f"Invalid fen6 string: {fen!r}")
        rows = parts[0].split("/")
        if len(rows) != HEIGHT:
            raise ValueError(f"Expected {HEIGHT} ranks in fen6, got {len(rows)}: {fen!r}")
        arr = [EMPTY] * NUM_SQUARES
        for row_idx, row in enumerate(rows):
            y = HEIGHT - 1 - row_idx
            x = 0
            for ch in row:
                if ch.isdigit():
                    x += int(ch)
                else:
                    pt = CHAR_TO_PIECE_TYPE.get(ch.lower())
                    if pt is None:
                        raise ValueError(f"Unsupported piece char {ch!r} in fen6: {fen!r}")
                    player = Player.WHITE if ch.isupper() else Player.BLACK
                    if x >= WIDTH:
                        raise ValueError(f"Rank overflow in fen6 row {row!r}")
                    arr[sq_from_xy(x, y)] = encode_piece(player, pt)
                    x += 1
            if x != WIDTH:
                raise ValueError(f"Rank width mismatch in fen6 row {row!r} (got {x})")
        player = Player.WHITE
        if len(parts) == 2:
            if parts[1] == "w":
                player = Player.WHITE
            elif parts[1] == "b":
                player = Player.BLACK
            else:
                raise ValueError(f"Invalid side to move in fen6: {parts[1]!r}")
        return cls.from_squares(arr), player

    def to_ascii(self) -> str:
        lines: list[str] = []
        for y in range(HEIGHT - 1, -1, -1):
            rank_str = "".join(piece_char(self.squares[y * WIDTH + x]) for x in range(WIDTH))
            lines.append(f"{y + 1} {rank_str}")
        lines.append("  abcdef")
        return "\n".join(lines)

    def piece_counts_by_side(self) -> dict[str, dict[str, int]]:
        w: dict[str, int] = {"K": 0, "Q": 0, "R": 0, "N": 0, "P": 0}
        b: dict[str, int] = {"K": 0, "Q": 0, "R": 0, "N": 0, "P": 0}
        for val in self.squares:
            if val == EMPTY:
                continue
            player, pt = decode_piece(val)
            ch = piece_char(val).upper()
            if player == Player.WHITE:
                w[ch] += 1
            else:
                b[ch] += 1
        return {"white": w, "black": b}
