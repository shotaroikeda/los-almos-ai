"""Unit tests for the Los Alamos Chess rules engine matching aeubanks/fairy + user overrides."""

from __future__ import annotations

import json
import random
from pathlib import Path

from los_alamos.engine import (
    ACTION_TO_MOVE,
    Board,
    BoardState,
    DrawReason,
    MAX_DEPTH,
    Move,
    NUM_ACTIONS,
    PieceType,
    Player,
    alg_to_sq,
    all_legal_moves,
    canonical_action_to_move,
    decode_piece,
    encode_piece,
    evaluate_termination,
    flip_move_for_player,
    is_king_attacked,
    move_to_canonical_action,
    read_flagged_states,
    sq_from_xy,
)


def test_initial_setup_and_opening_counts() -> None:
    board = Board.los_alamos()
    assert board.to_fen6(Player.WHITE) == "rnqknr/pppppp/6/6/PPPPPP/RNQKNR w"
    assert board.piece_count == 24

    white_moves = all_legal_moves(board, Player.WHITE)
    # 6 single pawn pushes + 4 knight jumps (Nb1->a3,c3; Ne1->d3,f3) = 10
    assert len(white_moves) == 10
    ucis = {m.uci() for m in white_moves}
    assert "a2a3" in ucis and "a2a4" not in ucis  # no double pawn push
    assert "b1a3" in ucis and "b1c3" in ucis
    assert "e1d3" in ucis and "e1f3" in ucis

    # 2-ply sequences from start: 10 * 10 = 100
    total_2ply = 0
    for wm in white_moves:
        b2 = board.make_move(wm)
        total_2ply += len(all_legal_moves(b2, Player.BLACK))
    assert total_2ply == 100


def test_no_en_passant_and_no_castling() -> None:
    # Even with adjacent enemy pawn, no en passant capture onto empty square exists
    board, player = Board.from_fen6("3k2/6/6/2pP2/6/3K2 w")
    moves = {m.uci() for m in all_legal_moves(board, player)}
    assert "d3d4" in moves
    assert "d3c4" not in moves

    # King next to Rook has no castling move onto Rook
    b_castle, p_castle = Board.from_fen6("r2k1r/6/6/6/6/R2K1R w")
    c_moves = {m.uci() for m in all_legal_moves(b_castle, p_castle)}
    assert "d1a1" not in c_moves and "d1f1" not in c_moves


def test_mandatory_queen_promotion_both_sides() -> None:
    b_w, p_w = Board.from_fen6("3k2/1P4/6/6/6/3K2 w")
    b_w2 = b_w.make_move(Move.from_uci("b5b6"))
    pl, pt = decode_piece(b_w2.get(alg_to_sq("b6")))
    assert (pl, pt) == (Player.WHITE, PieceType.QUEEN)

    b_b, p_b = Board.from_fen6("3k2/6/6/6/1p4/3K2 b")
    b_b2 = b_b.make_move(Move.from_uci("b2b1"))
    pl2, pt2 = decode_piece(b_b2.get(alg_to_sq("b1")))
    assert (pl2, pt2) == (Player.BLACK, PieceType.QUEEN)


def test_pseudo_legal_king_capture_and_no_classic_stalemate() -> None:
    # Classic chess stalemate position: Black ka6 vs White Qb4, Kc4
    board, player = Board.from_fen6("k5/6/1Q4/2K3/6/6 b")
    # Wait: put Q on b4 (y=3, x=1) so it doesn't attack a6 directly, leaving classic stalemate
    board = Board.with_pieces(
        [
            (0, 5, Player.BLACK, PieceType.KING),  # a6
            (1, 3, Player.WHITE, PieceType.QUEEN),  # b4
            (2, 3, Player.WHITE, PieceType.KING),  # c4
        ]
    )
    player = Player.BLACK
    legal = all_legal_moves(board, player)
    assert len(legal) > 0  # moving into check is legal!
    assert {m.uci() for m in legal} == {"a6b6", "a6b5", "a6a5"}

    # Moving a6->a5 walks into Queen's attack; NOT a stalemate draw!
    state_b = BoardState(board, player)
    assert evaluate_termination(state_b, set()) is None

    state_w = state_b.make_move(Move.from_uci("a6a5"))
    assert is_king_attacked(state_w.board, Player.BLACK) is True
    assert evaluate_termination(state_w, {state_b}) is None

    # White captures Black King on a5 -> immediate win
    state_end = state_w.make_move(Move.from_uci("b4a5"))
    term = evaluate_termination(state_end, {state_b, state_w})
    assert term is not None
    assert term.winner == Player.WHITE
    assert term.value_for(Player.WHITE) == 1.0
    assert term.value_for(Player.BLACK) == -1.0


def test_king_vs_king_is_stalemate_draw() -> None:
    board = Board.with_pieces(
        [
            (0, 0, Player.WHITE, PieceType.KING),
            (5, 5, Player.BLACK, PieceType.KING),
        ]
    )
    state = BoardState(board, Player.WHITE)
    term = evaluate_termination(state, set())
    assert term is not None
    assert term.is_draw
    assert term.draw_reason == DrawReason.KING_VS_KING
    assert term.value_for(Player.WHITE) == 0.0


def test_king_capturing_last_piece_adjacent_to_enemy_king_loses_to_recapture() -> None:
    # Kd3 vs Kd5, Qd4 (White to move): White plays Kxd4, leaving adjacent Kings on d4/d5.
    board = Board.with_pieces(
        [
            (3, 2, Player.WHITE, PieceType.KING),
            (3, 4, Player.BLACK, PieceType.KING),
            (3, 3, Player.BLACK, PieceType.QUEEN),
        ]
    )
    s0 = BoardState(board, Player.WHITE)
    s1 = s0.make_move(Move.from_uci("d3d4"))
    assert s1.board.piece_count == 2
    assert evaluate_termination(s1, {s0}) is None
    assert "d5d4" in {m.uci() for m in all_legal_moves(s1.board, Player.BLACK)}

    # Black captures White King -> immediate win for Black
    s_win = s1.make_move(Move.from_uci("d5d4"))
    term = evaluate_termination(s_win, {s0, s1})
    assert term is not None
    assert term.winner == Player.BLACK
    assert term.value_for(Player.BLACK) == 1.0

    # Walking away leaves non-adjacent Kings -> draw
    s_walk_away = s1.make_move(Move.from_uci("d5d6"))
    term2 = evaluate_termination(s_walk_away, {s0, s1})
    assert term2 is not None
    assert term2.is_draw
    assert term2.draw_reason == DrawReason.KING_VS_KING


def test_repetition_and_move_limit() -> None:
    board = Board.los_alamos()
    s0 = BoardState(board, Player.WHITE)
    # 2-fold state repetition matches aeubanks/fairy
    term_rep = evaluate_termination(s0, {s0})
    assert term_rep is not None and term_rep.draw_reason == DrawReason.REPETITION

    # Move limit MAX_DEPTH
    visited_dummy = set()
    b_cur = board
    for i in range(MAX_DEPTH):
        # Create distinct dummy states by moving pieces or shifting pawn squares
        arr = [0] * 36
        arr[0] = encode_piece(Player.WHITE, PieceType.KING)
        arr[35] = encode_piece(Player.BLACK, PieceType.KING)
        arr[1 + (i % 30)] = encode_piece(Player.WHITE, PieceType.ROOK)
        arr[2 + (i // 30)] = encode_piece(Player.BLACK, PieceType.PAWN)
        visited_dummy.add(BoardState(Board.from_squares(arr), Player.WHITE))
    s_test = BoardState(b_cur, Player.WHITE)
    assert len(visited_dummy) == MAX_DEPTH
    term_limit = evaluate_termination(s_test, visited_dummy)
    assert term_limit is not None and term_limit.draw_reason == DrawReason.MOVE_LIMIT


def test_zero_pseudo_legal_moves_flagged_to_jsonl(tmp_path: Path) -> None:
    flag_file = tmp_path / "flagged_states.jsonl"
    # On rank 6 (y=5), White pawns have PAWN_PUSH=None and PAWN_CAPTURES=()!
    zero_board = Board.with_pieces(
        [
            (0, 5, Player.WHITE, PieceType.KING),   # a6
            (1, 5, Player.WHITE, PieceType.PAWN),   # b6 (cannot move!)
            (0, 4, Player.WHITE, PieceType.PAWN),   # a5 (blocked by a6=K, capture b6=own)
            (1, 4, Player.WHITE, PieceType.PAWN),   # b5 (blocked by b6=own, capture a6=own, c6=empty)
            (5, 0, Player.BLACK, PieceType.KING),   # f1
        ]
    )
    # Notice b5 has no move because c6 is empty (not enemy). Confirm 0 moves!
    assert all_legal_moves(zero_board, Player.WHITE) == []

    state = BoardState(zero_board, Player.WHITE)
    term = evaluate_termination(state, set(), move_history=[Move.from_uci("f2f1")], flag_path=flag_file)
    assert term is not None
    assert term.is_draw
    assert term.draw_reason == DrawReason.STALEMATE_FLAGGED

    records = read_flagged_states(flag_file)
    assert len(records) == 1
    assert records[0]["fen6"] == zero_board.to_fen6(Player.WHITE)
    assert records[0]["player"] == "white"

    # Calling again deduplicates
    evaluate_termination(state, set(), flag_path=flag_file)
    assert len(read_flagged_states(flag_file)) == 1


def test_action_space_740_and_random_game_fuzz() -> None:
    assert NUM_ACTIONS == 740
    assert len(ACTION_TO_MOVE) == 740

    # Round-trip check for both players
    for idx in range(NUM_ACTIONS):
        for player in (Player.WHITE, Player.BLACK):
            m = canonical_action_to_move(idx, player)
            assert move_to_canonical_action(m, player) == idx
            assert flip_move_for_player(flip_move_for_player(m, player), player) == m

    # Fuzz 40 random games verifying every legal move maps to 0..739 and incremental zobrist matches full recompute
    rng = random.Random(42)
    for _ in range(40):
        board = Board.los_alamos()
        player = Player.WHITE
        visited: set[BoardState] = set()
        for _ply in range(120):
            state = BoardState(board, player)
            legal = all_legal_moves(board, player)
            if evaluate_termination(state, visited, legal_moves=legal) is not None:
                break
            for m in legal:
                idx = move_to_canonical_action(m, player)
                assert 0 <= idx < 740
            chosen = rng.choice(legal)
            visited.add(state)
            next_board = board.make_move(chosen)
            # Verify incremental Zobrist hash equals full recompute
            recomputed = Board.from_squares(next_board.squares)
            assert next_board.zobrist == recomputed.zobrist
            assert next_board.piece_count == recomputed.piece_count
            assert next_board.king_sq_white == recomputed.king_sq_white
            assert next_board.king_sq_black == recomputed.king_sq_black
            board = next_board
            player = player.next
