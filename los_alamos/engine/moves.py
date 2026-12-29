"""Precomputed pseudo-legal move generation for Los Alamos Chess (6x6).

Matches aeubanks/fairy rules:
- Moves are pseudo-legal (stepping into check or leaving King attacked is allowed).
- Capturing the enemy King is a normal move.
- No castling, no double pawn push, no en passant.
"""

from __future__ import annotations

from los_alamos.engine.board import Board
from los_alamos.engine.types import (
    EMPTY,
    HEIGHT,
    Move,
    NUM_PIECE_TYPES,
    NUM_SQUARES,
    PieceType,
    Player,
    WIDTH,
    in_bounds,
    sq_from_xy,
    sq_to_xy,
)

_KING_DIRS = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))
_KNIGHT_DIRS = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
_ROOK_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
_BISHOP_DIRS = ((1, 1), (1, -1), (-1, 1), (-1, -1))
_QUEEN_DIRS = _ROOK_DIRS + _BISHOP_DIRS


def _build_leaper_targets(dirs: tuple[tuple[int, int], ...]) -> tuple[tuple[int, ...], ...]:
    table: list[tuple[int, ...]] = []
    for sq in range(NUM_SQUARES):
        x, y = sq_to_xy(sq)
        targets = [sq_from_xy(x + dx, y + dy) for dx, dy in dirs if in_bounds(x + dx, y + dy)]
        table.append(tuple(targets))
    return tuple(table)


def _build_rays(dirs: tuple[tuple[int, int], ...]) -> tuple[tuple[tuple[int, ...], ...], ...]:
    table: list[tuple[tuple[int, ...], ...]] = []
    for sq in range(NUM_SQUARES):
        x, y = sq_to_xy(sq)
        rays: list[tuple[int, ...]] = []
        for dx, dy in dirs:
            ray: list[int] = []
            nx, ny = x + dx, y + dy
            while in_bounds(nx, ny):
                ray.append(sq_from_xy(nx, ny))
                nx += dx
                ny += dy
            if ray:
                rays.append(tuple(ray))
        table.append(tuple(rays))
    return tuple(table)


def _build_pawn_tables() -> tuple[tuple[tuple[int | None, ...], ...], tuple[tuple[tuple[int, ...], ...], ...]]:
    pushes: list[tuple[int | None, ...]] = []
    captures: list[tuple[tuple[int, ...], ...]] = []
    for player in (Player.WHITE, Player.BLACK):
        dy = 1 if player == Player.WHITE else -1
        p_row: list[int | None] = []
        c_row: list[tuple[int, ...]] = []
        for sq in range(NUM_SQUARES):
            x, y = sq_to_xy(sq)
            ny = y + dy
            if 0 <= ny < HEIGHT:
                p_row.append(sq_from_xy(x, ny))
                caps = [sq_from_xy(x + dx, ny) for dx in (-1, 1) if 0 <= x + dx < WIDTH]
                c_row.append(tuple(caps))
            else:
                p_row.append(None)
                c_row.append(())
        pushes.append(tuple(p_row))
        captures.append(tuple(c_row))
    return tuple(pushes), tuple(captures)


KING_TARGETS = _build_leaper_targets(_KING_DIRS)
KNIGHT_TARGETS = _build_leaper_targets(_KNIGHT_DIRS)
ROOK_RAYS = _build_rays(_ROOK_DIRS)
QUEEN_RAYS = _build_rays(_QUEEN_DIRS)
PAWN_PUSH, PAWN_CAPTURES = _build_pawn_tables()


def all_legal_moves(board: Board, player: Player) -> list[Move]:
    """Return all pseudo-legal moves for `player` (matches fairy::all_legal_moves on 6x6)."""
    moves: list[Move] = []
    squares = board.squares
    is_white = player == Player.WHITE
    own_lo = 1 if is_white else 1 + NUM_PIECE_TYPES
    own_hi = own_lo + NUM_PIECE_TYPES
    opp_lo = 1 + NUM_PIECE_TYPES if is_white else 1
    opp_hi = opp_lo + NUM_PIECE_TYPES
    p_idx = int(player)

    for sq in range(NUM_SQUARES):
        val = squares[sq]
        if not (own_lo <= val < own_hi):
            continue
        pt = val - own_lo
        if pt == PieceType.KING:
            for t in KING_TARGETS[sq]:
                tv = squares[t]
                if tv == EMPTY or (opp_lo <= tv < opp_hi):
                    moves.append(Move(sq, t))
        elif pt == PieceType.KNIGHT:
            for t in KNIGHT_TARGETS[sq]:
                tv = squares[t]
                if tv == EMPTY or (opp_lo <= tv < opp_hi):
                    moves.append(Move(sq, t))
        elif pt == PieceType.ROOK:
            for ray in ROOK_RAYS[sq]:
                for t in ray:
                    tv = squares[t]
                    if tv == EMPTY:
                        moves.append(Move(sq, t))
                    elif opp_lo <= tv < opp_hi:
                        moves.append(Move(sq, t))
                        break
                    else:
                        break
        elif pt == PieceType.QUEEN:
            for ray in QUEEN_RAYS[sq]:
                for t in ray:
                    tv = squares[t]
                    if tv == EMPTY:
                        moves.append(Move(sq, t))
                    elif opp_lo <= tv < opp_hi:
                        moves.append(Move(sq, t))
                        break
                    else:
                        break
        else:  # PAWN (single step only, no double push, no en passant)
            push_sq = PAWN_PUSH[p_idx][sq]
            if push_sq is not None and squares[push_sq] == EMPTY:
                moves.append(Move(sq, push_sq))
            for cap_sq in PAWN_CAPTURES[p_idx][sq]:
                tv = squares[cap_sq]
                if opp_lo <= tv < opp_hi:
                    moves.append(Move(sq, cap_sq))

    return moves


def is_king_attacked(board: Board, player: Player) -> bool:
    """Diagnostic/UI helper only: True iff opponent can capture `player`'s King next ply."""
    k_sq = board.king_sq(player)
    if k_sq is None:
        return False
    return is_square_attacked(board, k_sq, by_player=player.next)


def is_square_attacked(board: Board, target_sq: int, by_player: Player) -> bool:
    """Return True if `by_player` attacks `target_sq`."""
    squares = board.squares
    atk_offset = 1 + int(by_player) * NUM_PIECE_TYPES
    atk_king = atk_offset + PieceType.KING
    atk_queen = atk_offset + PieceType.QUEEN
    atk_rook = atk_offset + PieceType.ROOK
    atk_knight = atk_offset + PieceType.KNIGHT
    atk_pawn = atk_offset + PieceType.PAWN

    for sq in KING_TARGETS[target_sq]:
        if squares[sq] == atk_king:
            return True
    for sq in KNIGHT_TARGETS[target_sq]:
        if squares[sq] == atk_knight:
            return True
    for ray in ROOK_RAYS[target_sq]:
        for sq in ray:
            tv = squares[sq]
            if tv == EMPTY:
                continue
            if tv == atk_rook or tv == atk_queen:
                return True
            break
    # Diagonal rays for queen
    tx, ty = sq_to_xy(target_sq)
    for dx, dy in _BISHOP_DIRS:
        nx, ny = tx + dx, ty + dy
        while in_bounds(nx, ny):
            tv = squares[ny * WIDTH + nx]
            if tv == EMPTY:
                nx += dx
                ny += dy
                continue
            if tv == atk_queen:
                return True
            break
    # Pawn attacks: attacker is on the opposite vertical side of target_sq
    defender_idx = int(by_player.next)
    for sq in PAWN_CAPTURES[defender_idx][target_sq]:
        if squares[sq] == atk_pawn:
            return True
    return False
