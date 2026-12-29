"""API integration tests for the FastAPI Los Alamos AlphaZero server."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from los_alamos.engine import alg_to_sq
from los_alamos.server.app import create_app


def test_server_play_branch_fork_and_analyze(tmp_path: Path) -> None:
    app = create_app(
        checkpoint_dir=tmp_path / "checkpoints",
        flag_path=tmp_path / "flagged.jsonl",
    )
    client = TestClient(app)

    # Index HTML served
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "Los Alamos AlphaZero" in r_idx.text

    # Initial state
    st = client.get("/api/state").json()
    assert st["player_to_move"] == "white"
    assert len(st["legal_moves"]) == 10
    assert "debug_eval" in st
    assert len(st["debug_eval"]["moves"]) == 10
    assert "policy_prob" in st["debug_eval"]["moves"][0]
    assert "nn_q_value" in st["debug_eval"]["moves"][0]
    assert len(st["eval_history"]) == 1
    root_id = st["current_node_id"]

    # Human move 1: a2 -> a3
    st1 = client.post(
        "/api/move",
        json={"node_id": root_id, "from_sq": alg_to_sq("a2"), "to_sq": alg_to_sq("a3")},
    ).json()
    assert st1["player_to_move"] == "black"
    assert st1["last_move"]["uci"] == "a2a3"
    assert len(st1["eval_history"]) == 2
    n1_id = st1["current_node_id"]

    # Analyze position (uniform-mcts fallback when no checkpoint trained yet)
    st_an = client.post(
        "/api/analyze",
        json={"node_id": n1_id, "checkpoint": "uniform-mcts", "simulations": 24},
    ).json()
    assert st_an["mcts"] is not None
    assert len(st_an["mcts"]["branches"]) > 0
    assert st_an["debug_eval"]["q_source"].startswith("MCTS")
    assert st_an["debug_eval"]["moves"][0]["mcts_visit_share"] is not None
    assert st_an["debug_eval"]["moves"][0]["mcts_q_value"] is not None

    # AI move from n1
    st_ai = client.post(
        "/api/ai-move",
        json={"node_id": n1_id, "checkpoint": "uniform-mcts", "simulations": 24},
    ).json()
    assert st_ai["player_to_move"] == "white"
    assert st_ai["ply"] == 2

    # Jump back to root and fork a variation branch: b1 -> c3
    st_back = client.post("/api/select-node", json={"node_id": root_id}).json()
    assert st_back["current_node_id"] == root_id
    st_fork = client.post(
        "/api/move",
        json={"node_id": root_id, "from_sq": alg_to_sq("b1"), "to_sq": alg_to_sq("c3")},
    ).json()
    assert st_fork["last_move"]["uci"] == "b1c3"
    vt_root = st_fork["variation_tree"]["nodes"][root_id]
    assert len(vt_root["children_ids"]) == 2  # Two distinct variation forks from root!

    # Checkpoints & flagged states endpoints
    assert client.get("/api/checkpoints").status_code == 200
    assert client.get("/api/flagged-states").json() == {"flagged_states": []}


def test_server_v4_sibling_discovery_and_discounted_q_debug(tmp_path: Path) -> None:
    import torch
    from los_alamos.alphazero.network import LosAlamosTransformerNet, save_checkpoint

    v4_dir = tmp_path / "checkpoints_v4"
    v3_dir = tmp_path / "checkpoints_v3"
    torch.manual_seed(0)
    v4_model = LosAlamosTransformerNet.from_preset("tiny")
    v3_model = LosAlamosTransformerNet.from_preset(
        "tiny", draw_input="36ch", sandwich_norm=False, value_head="spatial_wdl"
    )
    save_checkpoint(v4_dir / "best.pt", v4_model, iteration=1)
    save_checkpoint(v3_dir / "best.pt", v3_model, iteration=1)

    app = create_app(checkpoint_dir=v4_dir, flag_path=tmp_path / "flagged.jsonl")
    client = TestClient(app)

    ckpts = [c["name"] for c in client.get("/api/checkpoints").json()["checkpoints"]]
    assert "best.pt" in ckpts
    assert "v3/best.pt" in ckpts
    assert "v4/best.pt" not in ckpts  # should not duplicate active dir

    st = client.get("/api/state").json()
    assert st["debug_eval"]["checkpoint"] == "best.pt"
    assert st["debug_eval"]["q_source"] == "Direct Net Eval (-γV(s'))"

    # Switching analyze to sibling v3/best.pt works seamlessly without copying files
    st_v3 = client.post(
        "/api/analyze",
        json={"node_id": st["current_node_id"], "checkpoint": "v3/best.pt", "simulations": 16},
    ).json()
    assert st_v3["mcts"]["checkpoint"] == "v3/best.pt"
    assert st_v3["debug_eval"]["q_source"].startswith("MCTS")

    # Live settings update preserves position/ply and manual Black move works regardless of human_side
    st_w = client.post(
        "/api/move",
        json={"node_id": st["current_node_id"], "from_sq": alg_to_sq("a2"), "to_sq": alg_to_sq("a3")},
    ).json()
    assert st_w["player_to_move"] == "black"
    st_set = client.post(
        "/api/settings",
        json={"human_side": "both", "checkpoint": "best.pt"},
    ).json()
    assert st_set["settings"]["human_side"] == "both"
    assert st_set["settings"]["checkpoint"] == "best.pt"
    assert st_set["current_node_id"] == st_w["current_node_id"]
    assert st_set["ply"] == st_w["ply"]
    st_b = client.post(
        "/api/move",
        json={"node_id": st_w["current_node_id"], "from_sq": alg_to_sq("a5"), "to_sq": alg_to_sq("a4")},
    ).json()
    assert st_b["player_to_move"] == "white"
    assert st_b["last_move"]["uci"] == "a5a4"
