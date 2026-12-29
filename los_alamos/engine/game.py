"""Game state, termination rules, and 0-move manual-review flagging."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Sequence

from los_alamos.engine.board import Board
from los_alamos.engine.moves import KING_TARGETS, all_legal_moves
from los_alamos.engine.types import MAX_DEPTH, Move, Player
from los_alamos.engine.zobrist import BLACK_TO_MOVE_KEY

DEFAULT_FLAG_PATH = Path(__file__).resolve().parents[2] / "data" / "flagged_states.jsonl"

_FLAG_LOCK = threading.Lock()
_LOGGED_FLAG_HASHES: set[str] = set()


class DrawReason(str, Enum):
    KING_VS_KING = "king_vs_king"
    REPETITION = "repetition"
    MOVE_LIMIT = "move_limit"
    STALEMATE_FLAGGED = "stalemate_flagged"


@dataclass(frozen=True, slots=True)
class GameTermination:
    """Terminal result of a Los Alamos Chess position."""

    winner: Player | None  # None indicates draw
    draw_reason: DrawReason | None = None

    @property
    def is_draw(self) -> bool:
        return self.winner is None

    def value_for(self, player: Player) -> float:
        if self.winner is None:
            return 0.0
        return 1.0 if self.winner == player else -1.0

    def to_dict(self) -> dict[str, str | None]:
        return {
            "winner": self.winner.label.lower() if self.winner is not None else None,
            "draw_reason": self.draw_reason.value if self.draw_reason is not None else None,
            "label": self.label,
        }

    @property
    def label(self) -> str:
        if self.winner is not None:
            return f"{self.winner.label} wins (King captured)"
        if self.draw_reason == DrawReason.KING_VS_KING:
            return "Draw (King vs. King stalemate)"
        if self.draw_reason == DrawReason.REPETITION:
            return "Draw (Repetition)"
        if self.draw_reason == DrawReason.MOVE_LIMIT:
            return "Draw (Move limit reached)"
        if self.draw_reason == DrawReason.STALEMATE_FLAGGED:
            return "Draw (0 moves — flagged for manual review)"
        return "Draw"


class BoardState:
    """Unflipped board paired with side-to-move, with O(1) Zobrist hashing and exact equality."""

    __slots__ = ("board", "player", "state_hash")

    def __init__(self, board: Board, player: Player) -> None:
        self.board = board
        self.player = player
        self.state_hash = board.zobrist ^ (BLACK_TO_MOVE_KEY if player == Player.BLACK else 0)

    def make_move(self, move: Move) -> "BoardState":
        return BoardState(self.board.make_move(move), self.player.next)

    def __hash__(self) -> int:
        return self.state_hash

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BoardState):
            return False
        return (
            self.state_hash == other.state_hash
            and self.player == other.player
            and self.board.squares == other.board.squares
        )

    def __repr__(self) -> str:
        return f"BoardState({self.board.to_fen6(self.player)!r})"


def flag_zero_move_state(
    state: BoardState,
    move_history: Sequence[Move] = (),
    flag_path: Path | None = None,
) -> dict[str, object]:
    """Append a deduplicated 0-pseudo-legal-move position to flagged_states.jsonl."""
    path = flag_path or DEFAULT_FLAG_PATH
    zobrist_hex = f"{state.state_hash:016x}"
    record: dict[str, object] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "fen6": state.board.to_fen6(state.player),
        "player": state.player.label.lower(),
        "zobrist_hex": zobrist_hex,
        "moves_uci": [m.uci() for m in move_history],
        "ascii_board": state.board.to_ascii(),
    }
    dedupe_key = f"{path.resolve()}::{zobrist_hex}"
    with _FLAG_LOCK:
        if dedupe_key in _LOGGED_FLAG_HASHES:
            return record
        path.parent.mkdir(parents=True, exist_ok=True)
        # Also avoid duplicating entries already written in a previous process run
        existing_hashes: set[str] = set()
        if path.exists():
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        obj = json.loads(line)
                        if "zobrist_hex" in obj:
                            existing_hashes.add(str(obj["zobrist_hex"]))
            except OSError:
                pass
        if zobrist_hex not in existing_hashes:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        _LOGGED_FLAG_HASHES.add(dedupe_key)
    return record


def read_flagged_states(flag_path: Path | None = None) -> list[dict[str, object]]:
    path = flag_path or DEFAULT_FLAG_PATH
    if not path.exists():
        return []
    items: list[dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return items


def evaluate_termination(
    state: BoardState,
    visited: set[BoardState],
    move_history: Sequence[Move] = (),
    flag_path: Path | None = None,
    legal_moves: Sequence[Move] | None = None,
) -> GameTermination | None:
    """Evaluate terminal condition at the start of `state.player`'s turn."""
    # 1. King captured
    own_king_sq = state.board.king_sq(state.player)
    if own_king_sq is None:
        return GameTermination(winner=state.player.next)

    # 2. Move limit (matching fairy MAX_DEPTH=200)
    if len(visited) >= MAX_DEPTH:
        return GameTermination(winner=None, draw_reason=DrawReason.MOVE_LIMIT)

    # 3. 2-fold repetition along the active game path (matching fairy/src/nn_ai/game.rs)
    if state in visited:
        return GameTermination(winner=None, draw_reason=DrawReason.REPETITION)

    # 4. Non-adjacent King vs. King draw (single training shortcut over fairy: avoids
    # uninformative K-vs-K shuffling, while allowing immediate King capture when adjacent)
    opp_king_sq = state.board.king_sq(state.player.next)
    if (
        state.board.piece_count == 2
        and opp_king_sq is not None
        and opp_king_sq not in KING_TARGETS[own_king_sq]
    ):
        return GameTermination(winner=None, draw_reason=DrawReason.KING_VS_KING)

    # 5. Zero pseudo-legal moves -> flag for manual review and draw (matching fairy Stalemate)
    moves = legal_moves if legal_moves is not None else all_legal_moves(state.board, state.player)
    if len(moves) == 0:
        flag_zero_move_state(state, move_history=move_history, flag_path=flag_path)
        return GameTermination(winner=None, draw_reason=DrawReason.STALEMATE_FLAGGED)

    return None
