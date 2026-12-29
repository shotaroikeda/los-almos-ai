"""FastAPI REST + WebSocket application for playing & training Los Alamos AlphaZero."""

from __future__ import annotations

import asyncio
import math
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from los_alamos.alphazero import (
    AlphaZeroTrainer,
    BranchingMCTS,
    DEFAULT_ACTIVATION,
    DEFAULT_CHECKPOINT_DIR,
    EvalCache,
    EvalRequest,
    LeafEvaluator,
    MCTSNode,
    NeuralEvaluator,
    TrainConfig,
    UniformEvaluator,
    advance_tree,
    format_move_notation,
    list_checkpoints,
    load_checkpoint,
    load_training_metrics,
    select_action,
    select_device,
    serialize_mcts_tree,
)
from los_alamos.alphazero.mcts import (
    masked_softmax_priors,
    scan_immediate_move_outcomes,
    winning_immediate_moves,
)
from los_alamos.engine import (
    Board,
    BoardState,
    DEFAULT_FLAG_PATH,
    GameTermination,
    Move,
    Player,
    all_legal_moves,
    evaluate_termination,
    is_king_attacked,
    piece_char,
    read_flagged_states,
    sq_to_alg,
)

WEB_DIR = Path(__file__).resolve().parents[1] / "web"

_SIBLING_CKPT_DIRS: dict[str, str] = {
    "v4/best.pt": "checkpoints_v4",
    "v3/best.pt": "checkpoints_v3",
    "v2/best.pt": "checkpoints_v2",
    "v1/best.pt": "checkpoints",
}


class NewGameRequest(BaseModel):
    human_side: str = Field(default="white", pattern="^(white|black|both|none)$")
    checkpoint: str = "best.pt"
    simulations: int = Field(default=100, ge=1, le=5000)
    c_puct: float = Field(default=1.5, gt=0.05, le=10.0)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    fen6: str | None = None


class MoveRequest(BaseModel):
    node_id: str | None = None
    from_sq: int = Field(ge=0, le=35)
    to_sq: int = Field(ge=0, le=35)


class AiMoveRequest(BaseModel):
    node_id: str | None = None
    checkpoint: str | None = None
    simulations: int | None = Field(default=None, ge=1, le=5000)
    c_puct: float | None = Field(default=None, gt=0.05, le=10.0)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class AnalyzeRequest(BaseModel):
    node_id: str | None = None
    checkpoint: str | None = None
    simulations: int | None = Field(default=None, ge=1, le=5000)
    c_puct: float | None = Field(default=None, gt=0.05, le=10.0)


class SelectNodeRequest(BaseModel):
    node_id: str


class SettingsUpdateRequest(BaseModel):
    human_side: str | None = Field(default=None, pattern="^(white|black|both|none)$")
    checkpoint: str | None = None
    simulations: int | None = Field(default=None, ge=1, le=5000)
    c_puct: float | None = Field(default=None, gt=0.05, le=10.0)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class TrainStartRequest(BaseModel):
    iterations: int = Field(default=10, ge=1, le=1000)
    max_seconds: float | None = Field(default=None, ge=5.0, le=7200.0)
    games_per_iter: int = Field(default=10, ge=1, le=200)
    simulations: int = Field(default=56, ge=8, le=1600)
    train_steps: int = Field(default=32, ge=1, le=500)
    batch_size: int = Field(default=128, ge=8, le=1024)
    preset: str = Field(default="medium", pattern="^(tiny|fast|standard|medium|large)$")
    activation: str = Field(default=DEFAULT_ACTIVATION, pattern="^(swiglu|silu|gelu|relu2|relu)$")
    lr: float = Field(default=1e-3, gt=1e-6, le=1e-1)


@dataclass
class VariationNode:
    id: str
    parent_id: str | None
    move: Move | None
    move_uci: str | None
    move_label: str
    ply: int
    state: BoardState
    move_history: tuple[Move, ...]
    visited_states: set[BoardState]
    termination: GameTermination | None
    mcts_snapshot: dict[str, Any] | None = None
    nn_value_white: float | None = None
    one_ply_value_white: float | None = None
    children_ids: list[str] = field(default_factory=list)
    by_move_uci: dict[str, str] = field(default_factory=dict)

    def to_summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "parent_id": self.parent_id,
            "move_uci": self.move_uci,
            "move_label": self.move_label,
            "ply": self.ply,
            "player_to_move": self.state.player.label.lower(),
            "fen6": self.state.board.to_fen6(self.state.player),
            "children_ids": list(self.children_ids),
            "has_mcts": self.mcts_snapshot is not None,
            "root_win_prob_white": (
                self.mcts_snapshot.get("root_win_prob_white")
                if self.mcts_snapshot is not None
                else None
            ),
            "termination": self.termination.to_dict() if self.termination is not None else None,
        }


class ConnectionManager:
    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._connections.discard(ws)

    async def broadcast(self, message: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        for ws in list(self._connections):
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._connections.discard(ws)

    def broadcast_threadsafe(self, message: dict[str, Any]) -> None:
        if self._loop is None or not self._connections:
            return
        try:
            asyncio.run_coroutine_threadsafe(self.broadcast(message), self._loop)
        except RuntimeError:
            pass


class GameSessionManager:
    """Thread-safe game session with variation tree, checkpoint cache, and MCTS subtree reuse."""

    def __init__(
        self,
        checkpoint_dir: Path | None = None,
        flag_path: Path | None = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir or DEFAULT_CHECKPOINT_DIR)
        self.flag_path = Path(flag_path or DEFAULT_FLAG_PATH)
        self.lock = threading.RLock()
        self.ws = ConnectionManager()

        self.human_side = "white"
        self.checkpoint_name = self._default_checkpoint_name()
        self.simulations = 100
        self.c_puct = 1.5
        self.temperature = 0.0

        self.nodes: dict[str, VariationNode] = {}
        self.root_id: str = ""
        self.current_node_id: str = ""

        # Cache loaded evaluators and live MCTS subtrees per (node_id) when checkpoint matches
        self._evaluator_cache: dict[str, tuple[float, LeafEvaluator]] = {}
        self._mcts_roots: dict[str, tuple[str, MCTSNode]] = {}

        # Background training state
        self._train_thread: threading.Thread | None = None
        self._train_stop_event = threading.Event()
        self._train_status: dict[str, Any] = {
            "running": False,
            "phase": "idle",
            "iteration": 0,
            "game": 0,
            "games_total": 0,
            "buffer_size": 0,
            "device": str(select_device("auto")),
            "error": None,
        }

        self.new_game()

    def _default_checkpoint_name(self) -> str:
        ckpts = list_checkpoints(self.checkpoint_dir)
        for item in ckpts:
            if item["name"] == "best.pt":
                return "best.pt"
        return ckpts[0]["name"] if ckpts else "uniform-mcts"

    def _resolve_checkpoint_path(self, checkpoint_name: str) -> Path | None:
        if checkpoint_name in _SIBLING_CKPT_DIRS:
            return self.checkpoint_dir.parent / _SIBLING_CKPT_DIRS[checkpoint_name] / "best.pt"
        base = self.checkpoint_dir.resolve()
        candidate = (base / checkpoint_name).resolve()
        if not candidate.is_relative_to(base):
            return None
        return candidate

    def _get_evaluator(self, checkpoint_name: str) -> tuple[str, LeafEvaluator]:
        """Load or reuse an evaluator for `checkpoint_name`, falling back to uniform-mcts."""
        if checkpoint_name == "uniform-mcts":
            if "uniform-mcts" not in self._evaluator_cache:
                self._evaluator_cache["uniform-mcts"] = (0.0, UniformEvaluator(use_material_value=True))
            return "uniform-mcts", self._evaluator_cache["uniform-mcts"][1]

        path = self._resolve_checkpoint_path(checkpoint_name)
        if path is None or not path.exists():
            if "uniform-mcts" not in self._evaluator_cache:
                self._evaluator_cache["uniform-mcts"] = (0.0, UniformEvaluator(use_material_value=True))
            return "uniform-mcts", self._evaluator_cache["uniform-mcts"][1]

        mtime = path.stat().st_mtime
        cached = self._evaluator_cache.get(checkpoint_name)
        if cached is not None and cached[0] == mtime:
            return checkpoint_name, cached[1]

        try:
            device = select_device("auto")
            model, _ = load_checkpoint(path, device=device)
        except Exception:
            if "uniform-mcts" not in self._evaluator_cache:
                self._evaluator_cache["uniform-mcts"] = (0.0, UniformEvaluator(use_material_value=True))
            return "uniform-mcts", self._evaluator_cache["uniform-mcts"][1]

        evaluator = NeuralEvaluator(model, device, cache=EvalCache(max_size=40_000))
        self._evaluator_cache[checkpoint_name] = (mtime, evaluator)
        self._mcts_roots = {
            nid: pair for nid, pair in self._mcts_roots.items() if pair[0] != checkpoint_name
        }
        return checkpoint_name, evaluator

    def new_game(self, req: NewGameRequest | None = None) -> dict[str, Any]:
        with self.lock:
            if req is not None:
                self.human_side = req.human_side
                self.checkpoint_name = req.checkpoint
                self.simulations = req.simulations
                self.c_puct = req.c_puct
                self.temperature = req.temperature
                if req.fen6:
                    board, player = Board.from_fen6(req.fen6)
                else:
                    board, player = Board.los_alamos(), Player.WHITE
            else:
                board, player = Board.los_alamos(), Player.WHITE

            state = BoardState(board, player)
            visited: set[BoardState] = set()
            term = evaluate_termination(state, visited, flag_path=self.flag_path)

            root_id = "n0"
            root_node = VariationNode(
                id=root_id,
                parent_id=None,
                move=None,
                move_uci=None,
                move_label="Start",
                ply=0,
                state=state,
                move_history=(),
                visited_states=visited,
                termination=term,
            )
            self.nodes = {root_id: root_node}
            self.root_id = root_id
            self.current_node_id = root_id
            self._mcts_roots.clear()
            return self.get_state_payload()

    def _create_or_reuse_child(
        self,
        parent: VariationNode,
        move: Move,
        *,
        mcts_snapshot: dict[str, Any] | None = None,
    ) -> VariationNode:
        uci = move.uci()
        if uci in parent.by_move_uci:
            existing = self.nodes[parent.by_move_uci[uci]]
            if mcts_snapshot is not None:
                existing.mcts_snapshot = mcts_snapshot
            return existing

        next_ply = parent.ply + 1
        move_no = (parent.ply // 2) + 1
        notation = format_move_notation(parent.state.board, move, parent.state.player)
        move_label = f"{move_no}. {notation}" if parent.state.player == Player.WHITE else f"{move_no}... {notation}"

        next_visited = set(parent.visited_states)
        next_visited.add(parent.state)
        next_state = parent.state.make_move(move)
        next_moves = (*parent.move_history, move)
        term = evaluate_termination(
            next_state,
            next_visited,
            move_history=next_moves,
            flag_path=self.flag_path,
        )

        node_id = f"n{len(self.nodes)}_{uuid.uuid4().hex[:4]}"
        child = VariationNode(
            id=node_id,
            parent_id=parent.id,
            move=move,
            move_uci=uci,
            move_label=move_label,
            ply=next_ply,
            state=next_state,
            move_history=next_moves,
            visited_states=next_visited,
            termination=term,
            mcts_snapshot=mcts_snapshot,
        )
        self.nodes[node_id] = child
        parent.children_ids.append(node_id)
        parent.by_move_uci[uci] = node_id

        # Reuse MCTS subtree if parent had one cached
        if parent.id in self._mcts_roots:
            ckpt_name, parent_mcts_root = self._mcts_roots[parent.id]
            next_mcts = advance_tree(parent_mcts_root, move)
            if next_mcts is not None:
                self._mcts_roots[node_id] = (ckpt_name, next_mcts)

        return child

    def apply_move(self, req: MoveRequest) -> dict[str, Any]:
        with self.lock:
            target_id = req.node_id or self.current_node_id
            node = self.nodes.get(target_id)
            if node is None:
                raise HTTPException(status_code=404, detail=f"Node {target_id!r} not found")
            if node.termination is not None:
                raise HTTPException(status_code=400, detail="Position is already terminal")

            move = Move(req.from_sq, req.to_sq)
            legal = all_legal_moves(node.state.board, node.state.player)
            if move not in legal:
                raise HTTPException(status_code=400, detail=f"Illegal move {move.uci()}")

            child = self._create_or_reuse_child(node, move)
            self.current_node_id = child.id
            return self.get_state_payload()

    def select_node(self, node_id: str) -> dict[str, Any]:
        with self.lock:
            if node_id not in self.nodes:
                raise HTTPException(status_code=404, detail=f"Node {node_id!r} not found")
            self.current_node_id = node_id
            return self.get_state_payload()

    def update_settings(self, req: SettingsUpdateRequest) -> dict[str, Any]:
        with self.lock:
            if req.human_side is not None:
                self.human_side = req.human_side
            if req.checkpoint is not None:
                self.checkpoint_name = req.checkpoint
            if req.simulations is not None:
                self.simulations = req.simulations
            if req.c_puct is not None:
                self.c_puct = req.c_puct
            if req.temperature is not None:
                self.temperature = req.temperature
            return self.get_state_payload()

    def _run_mcts_on_node(
        self,
        node: VariationNode,
        checkpoint: str,
        simulations: int,
        c_puct: float,
        reuse_sufficient: bool = False,
    ) -> tuple[str, MCTSNode, dict[str, Any]]:
        effective_ckpt, evaluator = self._get_evaluator(checkpoint)
        mcts = BranchingMCTS(
            evaluator,
            c_puct=c_puct,
            batch_size=8,
            flag_path=self.flag_path,
        )

        cached_entry = self._mcts_roots.get(node.id)
        if cached_entry is not None and cached_entry[0] == effective_ckpt:
            root = cached_entry[1]
        else:
            root = mcts.make_root(node.state, ply=node.ply)

        sims_to_run = simulations
        if reuse_sufficient and root.is_expanded and root.has_nn_priors:
            existing_sims = max(0, root.visit_count - 1)
            sims_to_run = max(0, simulations - existing_sims)

        fen = node.state.board.to_fen6(node.state.player)
        if sims_to_run > 0 or not root.is_expanded or not root.has_nn_priors:
            stats = mcts.search(
                root,
                node.visited_states,
                sims_to_run,
                move_history=node.move_history,
                root_noise=False,
            )
            stats_arg = stats
        else:
            stats_arg = None

        self._mcts_roots[node.id] = (effective_ckpt, root)
        snapshot = serialize_mcts_tree(
            root,
            stats=stats_arg,
            checkpoint=effective_ckpt,
            max_depth=3,
            top_k=6,
            gamma=mcts.gamma,
        )
        if stats_arg is None and node.mcts_snapshot is not None and node.mcts_snapshot.get("fen6") == fen:
            snapshot["stats"] = node.mcts_snapshot.get("stats")
        node.mcts_snapshot = snapshot
        if node.nn_value_white is None and isinstance(evaluator, NeuralEvaluator):
            cached_eval = evaluator.cache._store.get((node.state.board.zobrist, int(node.state.player)))
            if cached_eval is not None:
                _, raw_v = cached_eval
                node.nn_value_white = raw_v if node.state.player == Player.WHITE else -raw_v
        return effective_ckpt, root, snapshot

    def analyze(self, req: AnalyzeRequest) -> dict[str, Any]:
        with self.lock:
            target_id = req.node_id or self.current_node_id
            node = self.nodes.get(target_id)
            if node is None:
                raise HTTPException(status_code=404, detail=f"Node {target_id!r} not found")
            ckpt = req.checkpoint or self.checkpoint_name
            sims = req.simulations or self.simulations
            c_puct = req.c_puct or self.c_puct
            if req.checkpoint is not None:
                self.checkpoint_name = req.checkpoint
            if req.simulations is not None:
                self.simulations = req.simulations
            if req.c_puct is not None:
                self.c_puct = req.c_puct

            self._run_mcts_on_node(node, ckpt, sims, c_puct, reuse_sufficient=False)
            payload = self.get_state_payload()
            self.ws.broadcast_threadsafe({"type": "mcts_update", "mcts": node.mcts_snapshot})
            return payload

    def ai_move(self, req: AiMoveRequest) -> dict[str, Any]:
        with self.lock:
            target_id = req.node_id or self.current_node_id
            node = self.nodes.get(target_id)
            if node is None:
                raise HTTPException(status_code=404, detail=f"Node {target_id!r} not found")
            if node.termination is not None:
                return self.get_state_payload()

            ckpt = req.checkpoint or self.checkpoint_name
            sims = req.simulations or self.simulations
            c_puct = req.c_puct or self.c_puct
            temp = self.temperature if req.temperature is None else req.temperature

            if req.checkpoint is not None:
                self.checkpoint_name = req.checkpoint
            if req.simulations is not None:
                self.simulations = req.simulations
            if req.c_puct is not None:
                self.c_puct = req.c_puct
            if req.temperature is not None:
                self.temperature = req.temperature

            _, root, snapshot = self._run_mcts_on_node(node, ckpt, sims, c_puct, reuse_sufficient=True)
            if root.is_terminal:
                node.termination = root.termination
                return self.get_state_payload()

            move, _ = select_action(root, temperature=temp)
            child = self._create_or_reuse_child(node, move)
            # Keep the snapshot from the decision point on the played child as well for convenient viewing
            child.mcts_snapshot = {**snapshot, "played_move_uci": move.uci()}
            self.current_node_id = child.id
            payload = self.get_state_payload()
            self.ws.broadcast_threadsafe({"type": "mcts_update", "mcts": child.mcts_snapshot})
            return payload

    def _active_line_ids(self, node_id: str) -> list[str]:
        line: list[str] = []
        cur: str | None = node_id
        while cur is not None:
            line.append(cur)
            cur = self.nodes[cur].parent_id
        line.reverse()
        return line

    def _compute_position_debug(
        self,
        node: VariationNode,
        legal: list[Move],
    ) -> dict[str, Any]:
        """Evaluate root policy P(s,a) and per-move Q-values (-V(s')) in one batched pass."""
        effective_ckpt, evaluator = self._get_evaluator(self.checkpoint_name)
        board = node.state.board
        player = node.state.player

        if node.termination is not None or not legal:
            term_v = node.termination.value_for(player) if node.termination is not None else 0.0
            term_vw = term_v if player == Player.WHITE else -term_v
            node.nn_value_white = term_vw
            node.one_ply_value_white = term_vw
            return {
                "checkpoint": effective_ckpt,
                "player_to_move": player.label.lower(),
                "nn_value": round(term_v, 4),
                "nn_value_white": round(term_vw, 4),
                "one_ply_value": round(term_v, 4),
                "one_ply_value_white": round(term_vw, 4),
                "inherited_mcts_q": None,
                "inherited_mcts_visits": 0,
                "mcts_root_q": node.mcts_snapshot.get("root_value") if node.mcts_snapshot else None,
                "mcts_root_visits": node.mcts_snapshot.get("root_visits") if node.mcts_snapshot else 0,
                "ai_pick_uci": None,
                "mcts_is_inherited": False,
                "q_source": "terminal",
                "policy_entropy": 0.0,
                "moves": [],
            }

        # Build single batch: [root_state, non_terminal_child_states...]
        root_draw_actions, _ = scan_immediate_move_outcomes(node.state, legal, node.visited_states)
        reqs: list[EvalRequest] = [EvalRequest(board, player, draw_actions=root_draw_actions)]
        child_term_vals: dict[int, float] = {}
        child_req_indices: dict[int, int] = {}

        for i, m in enumerate(legal):
            c_state = node.state.make_move(m)
            c_visited = set(node.visited_states)
            c_visited.add(node.state)
            c_legal = all_legal_moves(c_state.board, c_state.player)
            c_term = evaluate_termination(
                c_state,
                c_visited,
                move_history=(*node.move_history, m),
                flag_path=self.flag_path,
                legal_moves=c_legal,
            )
            if c_term is not None:
                # Express terminal value from current mover's perspective
                child_term_vals[i] = c_term.value_for(player)
            else:
                c_draw_actions, c_imm_terms = scan_immediate_move_outcomes(c_state, c_legal, c_visited)
                if winning_immediate_moves(c_imm_terms):
                    child_term_vals[i] = -(0.99 * 0.99)
                else:
                    child_req_indices[i] = len(reqs)
                    reqs.append(EvalRequest(c_state.board, c_state.player, draw_actions=c_draw_actions))

        outputs = evaluator.evaluate_batch(reqs)
        root_logits, root_val = outputs[0]
        priors = masked_softmax_priors(root_logits, legal, player)
        root_val_white = root_val if player == Player.WHITE else -root_val
        node.nn_value_white = root_val_white

        # Policy entropy H(P)
        entropy = -sum(p * math.log(max(p, 1e-12)) for p in priors.values())

        # Merge MCTS stats if this node has explicit snapshot OR inherited visits in cached tree
        fen = board.to_fen6(player)
        mcts_by_uci: dict[str, dict[str, Any]] = {}
        has_explicit_mcts = False
        mcts_root_q = None
        mcts_root_visits = 0
        if node.mcts_snapshot is not None and node.mcts_snapshot.get("fen6") == fen:
            has_explicit_mcts = True
            mcts_root_q = node.mcts_snapshot.get("root_value")
            mcts_root_visits = int(node.mcts_snapshot.get("root_visits") or 0)
            for b in node.mcts_snapshot.get("branches", []):
                mcts_by_uci[str(b["move_uci"])] = b

        cached_mcts = self._mcts_roots.get(node.id)
        cached_root = (
            cached_mcts[1]
            if (cached_mcts is not None and cached_mcts[0] == effective_ckpt and cached_mcts[1].is_expanded)
            else None
        )
        total_child_visits = 0
        if cached_root is not None:
            total_child_visits = sum(
                cached_root.children[m].visit_count
                for m in legal
                if m in cached_root.children
            )
        has_inherited_mcts = (not has_explicit_mcts) and total_child_visits > 0
        has_any_mcts = has_explicit_mcts or has_inherited_mcts

        inh_q: float | None = None
        inh_visits = 0
        if has_inherited_mcts and cached_root is not None:
            inh_q = cached_root.mean_value()
            inh_visits = cached_root.visit_count

        move_items: list[dict[str, Any]] = []
        one_ply_val = 0.0
        for i, m in enumerate(legal):
            uci = m.uci()
            if i in child_term_vals:
                nn_q = child_term_vals[i]
                is_term_move = True
            else:
                _, child_val = outputs[child_req_indices[i]]
                nn_q = -0.99 * child_val  # match BranchingMCTS 1-step discounted backup (-gamma * V(s'))
                is_term_move = False

            one_ply_val += float(priors[m]) * float(nn_q)

            if cached_root is not None and has_any_mcts:
                ch = cached_root.children.get(m)
                mcts_visits = ch.visit_count if ch is not None else 0
                mcts_share = (mcts_visits / total_child_visits) if total_child_visits > 0 else 0.0
                mcts_q = ch.child_mean_value_from_parent(0.99) if (ch is not None and mcts_visits > 0) else None
            elif has_explicit_mcts:
                m_info = mcts_by_uci.get(uci)
                mcts_visits = int(m_info["visits"]) if m_info is not None else None
                mcts_share = float(m_info["visit_share"]) if m_info is not None else None
                mcts_q = float(m_info["q_value"]) if (m_info is not None and (m_info.get("visits") or 0) > 0) else None
            else:
                mcts_visits = None
                mcts_share = None
                mcts_q = None
            effective_q = mcts_q if mcts_q is not None else nn_q

            move_items.append(
                {
                    "move_uci": uci,
                    "notation": format_move_notation(board, m, player),
                    "from_sq": m.from_sq,
                    "to_sq": m.to_sq,
                    "policy_prob": round(float(priors[m]), 4),
                    "nn_q_value": round(float(nn_q), 4),
                    "mcts_visits": mcts_visits,
                    "mcts_visit_share": round(mcts_share, 4) if mcts_share is not None else None,
                    "mcts_q_value": round(mcts_q, 4) if mcts_q is not None else None,
                    "effective_q": round(float(effective_q), 4),
                    "is_terminal_move": is_term_move,
                }
            )

        one_ply_val_white = one_ply_val if player == Player.WHITE else -one_ply_val
        node.one_ply_value_white = one_ply_val_white

        ai_pick_uci: str | None = None
        any_visited = any((item["mcts_visits"] or 0) > 0 for item in move_items)
        if has_any_mcts and any_visited:
            move_items.sort(
                key=lambda item: (
                    item["mcts_visits"] if item["mcts_visits"] is not None else -1,
                    item["mcts_q_value"] if item["mcts_q_value"] is not None else -math.inf,
                    item["policy_prob"],
                ),
                reverse=True,
            )
            ai_pick_uci = move_items[0]["move_uci"]
        else:
            move_items.sort(key=lambda item: item["policy_prob"], reverse=True)

        q_source = (
            f"MCTS (N={mcts_root_visits})"
            if has_explicit_mcts
            else (f"Inherited MCTS (N={inh_visits})" if has_inherited_mcts else "Direct Net Eval (-γV(s'))")
        )

        return {
            "checkpoint": effective_ckpt,
            "player_to_move": player.label.lower(),
            "nn_value": round(float(root_val), 4),
            "nn_value_white": round(float(root_val_white), 4),
            "one_ply_value": round(float(one_ply_val), 4),
            "one_ply_value_white": round(float(one_ply_val_white), 4),
            "inherited_mcts_q": round(float(inh_q), 4) if inh_q is not None else None,
            "inherited_mcts_visits": inh_visits,
            "mcts_root_q": mcts_root_q,
            "mcts_root_visits": mcts_root_visits,
            "ai_pick_uci": ai_pick_uci,
            "mcts_is_inherited": has_inherited_mcts,
            "q_source": q_source,
            "policy_entropy": round(float(entropy), 4),
            "moves": move_items,
        }

    def _build_eval_history(self, active_line_ids: list[str]) -> list[dict[str, Any]]:
        history: list[dict[str, Any]] = []
        for nid in active_line_ids:
            n = self.nodes[nid]
            nn_raw_w = n.termination.value_for(Player.WHITE) if n.termination is not None else n.nn_value_white
            one_ply_w = n.termination.value_for(Player.WHITE) if n.termination is not None else n.one_ply_value_white
            eval_w: float | None = None
            source = "none"
            visits: int | None = None
            if n.termination is not None:
                eval_w = n.termination.value_for(Player.WHITE)
                source = "terminal"
            elif (
                n.mcts_snapshot is not None
                and n.mcts_snapshot.get("fen6") == n.state.board.to_fen6(n.state.player)
                and n.mcts_snapshot.get("root_value_white") is not None
            ):
                eval_w = float(n.mcts_snapshot["root_value_white"])
                source = "mcts"
                visits = int(n.mcts_snapshot.get("root_visits") or 0)
            else:
                cached_mcts = self._mcts_roots.get(n.id)
                if (
                    cached_mcts is not None
                    and cached_mcts[0] == self.checkpoint_name
                    and cached_mcts[1].visit_count >= 2
                ):
                    mv = cached_mcts[1].mean_value()
                    eval_w = mv if n.state.player == Player.WHITE else -mv
                    source = "mcts-reuse"
                    visits = int(cached_mcts[1].visit_count)
                elif n.one_ply_value_white is not None:
                    eval_w = float(n.one_ply_value_white)
                    source = "1-ply"
                elif n.nn_value_white is not None:
                    eval_w = float(n.nn_value_white)
                    source = "nn"
            history.append(
                {
                    "node_id": n.id,
                    "ply": n.ply,
                    "move_label": n.move_label,
                    "eval_white": round(eval_w, 4) if eval_w is not None else None,
                    "nn_raw_white": round(nn_raw_w, 4) if nn_raw_w is not None else None,
                    "one_ply_white": round(one_ply_w, 4) if one_ply_w is not None else None,
                    "source": source,
                    "visits": visits,
                }
            )
        return history

    def get_state_payload(self) -> dict[str, Any]:
        with self.lock:
            node = self.nodes[self.current_node_id]
            board = node.state.board
            legal = [] if node.termination is not None else all_legal_moves(board, node.state.player)
            legal_payload = [
                {
                    "from_sq": m.from_sq,
                    "to_sq": m.to_sq,
                    "uci": m.uci(),
                    "notation": format_move_notation(board, m, node.state.player),
                }
                for m in legal
            ]
            last_move = None
            if node.move is not None:
                last_move = {
                    "from_sq": node.move.from_sq,
                    "to_sq": node.move.to_sq,
                    "uci": node.move.uci(),
                }

            debug_eval = self._compute_position_debug(node, legal)
            active_line_ids = self._active_line_ids(node.id)
            eval_history = self._build_eval_history(active_line_ids)

            return {
                "current_node_id": node.id,
                "root_id": self.root_id,
                "ply": node.ply,
                "player_to_move": node.state.player.label.lower(),
                "fen6": board.to_fen6(node.state.player),
                "squares": [piece_char(v) for v in board.squares],
                "piece_counts": board.piece_counts_by_side(),
                "king_in_danger": {
                    "white": is_king_attacked(board, Player.WHITE),
                    "black": is_king_attacked(board, Player.BLACK),
                },
                "king_sq": {
                    "white": board.king_sq(Player.WHITE),
                    "black": board.king_sq(Player.BLACK),
                },
                "legal_moves": legal_payload,
                "last_move": last_move,
                "termination": node.termination.to_dict() if node.termination is not None else None,
                "settings": {
                    "human_side": self.human_side,
                    "checkpoint": self.checkpoint_name,
                    "simulations": self.simulations,
                    "c_puct": self.c_puct,
                    "temperature": self.temperature,
                },
                "mcts": node.mcts_snapshot,
                "debug_eval": debug_eval,
                "eval_history": eval_history,
                "variation_tree": {
                    "root_id": self.root_id,
                    "active_line_ids": active_line_ids,
                    "nodes": {nid: n.to_summary() for nid, n in self.nodes.items()},
                },
                "checkpoints": list_checkpoints(self.checkpoint_dir),
                "training": self.get_training_status(),
                "flagged_states": read_flagged_states(self.flag_path),
            }

    def get_training_status(self) -> dict[str, Any]:
        return {
            **self._train_status,
            "metrics": load_training_metrics(self.checkpoint_dir),
        }

    def start_training(self, req: TrainStartRequest) -> dict[str, Any]:
        with self.lock:
            if self._train_thread is not None and self._train_thread.is_alive():
                raise HTTPException(status_code=409, detail="Training is already running")
            self._train_stop_event.clear()
            cfg = TrainConfig(
                iterations=req.iterations,
                max_seconds=req.max_seconds,
                games_per_iter=req.games_per_iter,
                concurrent_games=min(32, max(1, req.games_per_iter)),
                simulations=req.simulations,
                fast_simulations=max(8, req.simulations // 3),
                train_steps=req.train_steps,
                train_batch_size=req.batch_size,
                lr=req.lr,
                preset=req.preset,
                activation=req.activation,
                checkpoint_dir=self.checkpoint_dir,
                flag_path=self.flag_path,
            )
            self._train_status = {
                "running": True,
                "phase": "starting",
                "iteration": 0,
                "game": 0,
                "games_total": req.games_per_iter,
                "buffer_size": 0,
                "device": str(select_device("auto")),
                "error": None,
            }

            def _on_progress(payload: dict[str, object]) -> None:
                with self.lock:
                    self._train_status.update(payload)
                    self._train_status["running"] = True
                self.ws.broadcast_threadsafe(
                    {"type": "training_update", "training": self.get_training_status()}
                )

            def _worker() -> None:
                try:
                    trainer = AlphaZeroTrainer(cfg, on_progress=_on_progress)
                    trainer.run(stop_event=self._train_stop_event)
                    with self.lock:
                        self._train_status["running"] = False
                        self._train_status["phase"] = (
                            "stopped" if self._train_stop_event.is_set() else "completed"
                        )
                        # Clear evaluator cache so new best.pt is picked up immediately
                        self._evaluator_cache.clear()
                except Exception as exc:
                    with self.lock:
                        self._train_status["running"] = False
                        self._train_status["phase"] = "error"
                        self._train_status["error"] = str(exc)
                finally:
                    self.ws.broadcast_threadsafe(
                        {
                            "type": "training_update",
                            "training": self.get_training_status(),
                            "checkpoints": list_checkpoints(self.checkpoint_dir),
                        }
                    )

            self._train_thread = threading.Thread(target=_worker, daemon=True)
            self._train_thread.start()
            return self.get_training_status()

    def stop_training(self) -> dict[str, Any]:
        with self.lock:
            self._train_stop_event.set()
            if self._train_status.get("running"):
                self._train_status["phase"] = "stopping"
            return self.get_training_status()


def create_app(
    checkpoint_dir: Path | None = None,
    flag_path: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="Los Alamos AlphaZero")
    manager = GameSessionManager(checkpoint_dir=checkpoint_dir, flag_path=flag_path)
    app.state.manager = manager

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.on_event("startup")
    async def _startup() -> None:
        manager.ws.set_loop(asyncio.get_running_loop())

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        return manager.get_state_payload()

    @app.post("/api/new-game")
    def new_game(req: NewGameRequest) -> dict[str, Any]:
        try:
            return manager.new_game(req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/move")
    def make_move(req: MoveRequest) -> dict[str, Any]:
        return manager.apply_move(req)

    @app.post("/api/ai-move")
    def ai_move(req: AiMoveRequest) -> dict[str, Any]:
        return manager.ai_move(req)

    @app.post("/api/analyze")
    def analyze(req: AnalyzeRequest) -> dict[str, Any]:
        return manager.analyze(req)

    @app.post("/api/select-node")
    def select_node(req: SelectNodeRequest) -> dict[str, Any]:
        return manager.select_node(req.node_id)

    @app.post("/api/settings")
    def update_settings(req: SettingsUpdateRequest) -> dict[str, Any]:
        return manager.update_settings(req)

    @app.get("/api/checkpoints")
    def checkpoints() -> dict[str, Any]:
        return {"checkpoints": list_checkpoints(manager.checkpoint_dir)}

    @app.post("/api/train/start")
    def train_start(req: TrainStartRequest) -> dict[str, Any]:
        return manager.start_training(req)

    @app.post("/api/train/stop")
    def train_stop() -> dict[str, Any]:
        return manager.stop_training()

    @app.get("/api/train/status")
    def train_status() -> dict[str, Any]:
        return manager.get_training_status()

    @app.get("/api/flagged-states")
    def flagged_states() -> dict[str, Any]:
        return {"flagged_states": read_flagged_states(manager.flag_path)}

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await manager.ws.connect(ws)
        try:
            await ws.send_json({"type": "hello", "state": manager.get_state_payload()})
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            manager.ws.disconnect(ws)
        except Exception:
            manager.ws.disconnect(ws)

    return app
