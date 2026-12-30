"""Unit tests for LosAlamosZeroNet, canonical encoding, branching MCTS tactics, and AlphaZero loop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from los_alamos.alphazero import (
    AlphaZeroTrainer,
    BranchingMCTS,
    DEFAULT_ACTIVATION,
    EvalCache,
    EvalRequest,
    IN_CHANNELS,
    LosAlamosTransformerNet,
    MODEL_PRESETS,
    NeuralEvaluator,
    SUPPORTED_ACTIVATIONS,
    SelfPlayConfig,
    SelfPlayRunner,
    TrainConfig,
    UniformEvaluator,
    advance_tree,
    encode_state,
    load_checkpoint,
    save_checkpoint,
    select_action,
    select_device,
    serialize_mcts_tree,
)
from los_alamos.engine import Board, BoardState, Move, NUM_ACTIONS, PieceType, Player


def test_network_shapes_symmetry_and_value_bounds() -> None:
    model = LosAlamosTransformerNet.from_preset("tiny")
    assert model.num_layers >= 4
    model.eval()
    board = Board.los_alamos()
    st_w = encode_state(board, Player.WHITE)
    st_b = encode_state(board, Player.BLACK)
    assert IN_CHANNELS == 10
    assert st_w.shape == (10, 6, 6)
    assert st_b.shape == (10, 6, 6)
    # Pure 10-plane canonical encoding is identical for White and Black at the symmetric start position
    assert np.array_equal(st_w, st_b)

    batch = torch.from_numpy(np.stack([st_w, st_b], axis=0))
    with torch.inference_mode():
        logits, val = model(batch)
    assert logits.shape == (2, NUM_ACTIONS)
    assert val.shape == (2, 1)
    assert bool(torch.all((val >= -1.0) & (val <= 1.0)))


def test_transformer_bidirectional_attention_gradients() -> None:
    """Verify per-head 36x36 positional bias N(0,0.02^2) init and bidirectional attention: a1 <-> f6."""
    model = LosAlamosTransformerNet.from_preset("tiny")
    model.eval()
    assert model.config()["pos_encoding"] == "bias_36x36"
    for block in model.blocks:
        pb = block.attn.pos_bias
        assert pb.shape == (1, model.num_heads, 36, 36)
        pb_std = float(pb.detach().std().item())
        assert 0.01 <= pb_std <= 0.03

    # Verify medium and large presets instantiate cleanly across 2-matrix & 3-matrix activations
    med = LosAlamosTransformerNet.from_preset("medium")
    lrg = LosAlamosTransformerNet.from_preset("large")
    assert med.num_layers == 8 and med.d_model == 256 and 5_000_000 <= med.num_parameters() <= 7_600_000
    assert lrg.num_layers == 8 and lrg.d_model == 384 and 11_500_000 <= lrg.num_parameters() <= 16_500_000
    assert med.config()["value_head"] == "spatial_tanh"
    assert med.config()["draw_input"] == "2ch"
    assert med.config()["sandwich_norm"] is True
    assert med.config()["activation"] == DEFAULT_ACTIVATION

    board = Board.los_alamos()
    x = torch.from_numpy(encode_state(board, Player.WHITE)).unsqueeze(0).clone().requires_grad_(True)
    logits, _ = model(x)
    from los_alamos.engine import ACTION_TO_MOVE
    a1_idx = next(i for i, m in enumerate(ACTION_TO_MOVE) if m.from_sq == 0)
    f6_idx = next(i for i, m in enumerate(ACTION_TO_MOVE) if m.from_sq == 35)

    logits[0, a1_idx].backward()
    grad_on_f6_from_a1 = x.grad[0, :, 5, 5].abs().sum().item()
    assert grad_on_f6_from_a1 > 0.0
    for block in model.blocks:
        assert block.attn.pos_bias.grad is not None
        assert block.attn.pos_bias.grad.abs().sum().item() > 0.0

    model.zero_grad(set_to_none=True)
    x2 = torch.from_numpy(encode_state(board, Player.WHITE)).unsqueeze(0).clone().requires_grad_(True)
    logits2, _ = model(x2)
    logits2[0, f6_idx].backward()
    grad_on_a1_from_f6 = x2.grad[0, :, 0, 0].abs().sum().item()
    assert grad_on_a1_from_f6 > 0.0


def test_eval_cache_hits_across_transpositions() -> None:
    # Two move orders reaching the exact same board:
    # Line A: 1. a2a3 a5a4 2. b1c3
    # Line B: 1. b1c3 a5a4 2. a2a3
    start = Board.los_alamos()
    board_a = (
        start.make_move(Move.from_uci("a2a3"))
        .make_move(Move.from_uci("a5a4"))
        .make_move(Move.from_uci("b1c3"))
    )
    board_b = (
        start.make_move(Move.from_uci("b1c3"))
        .make_move(Move.from_uci("a5a4"))
        .make_move(Move.from_uci("a2a3"))
    )
    assert board_a.zobrist == board_b.zobrist

    model = LosAlamosTransformerNet.from_preset("tiny")
    cache = EvalCache(max_size=100)
    evaluator = NeuralEvaluator(model, torch.device("cpu"), cache=cache)

    evaluator.evaluate_batch([EvalRequest(board_a, Player.BLACK)])
    assert cache.misses == 1 and cache.hits == 0

    evaluator.evaluate_batch([EvalRequest(board_b, Player.BLACK)])
    assert cache.misses == 1 and cache.hits == 1


def test_mcts_captures_king_in_one_and_positive_root_value() -> None:
    # White Queen on d4 can immediately capture Black King on d6
    board = Board.with_pieces(
        [
            (3, 0, Player.WHITE, PieceType.KING),   # d1
            (3, 3, Player.WHITE, PieceType.QUEEN),  # d4
            (3, 5, Player.BLACK, PieceType.KING),   # d6
            (0, 5, Player.BLACK, PieceType.ROOK),   # a6
        ]
    )
    state = BoardState(board, Player.WHITE)
    evaluator = UniformEvaluator(use_material_value=False)
    mcts = BranchingMCTS(evaluator, c_puct=1.5, batch_size=8)
    root = mcts.make_root(state, ply=0)
    stats = mcts.search(root, set(), num_simulations=120)

    move, pi = select_action(root, temperature=0.0)
    assert move == Move.from_uci("d4d6")
    assert stats.root_value > 0.75
    assert abs(float(pi.sum()) - 1.0) < 1e-4

    # Subtree reuse
    next_root = advance_tree(root, move)
    assert next_root is not None
    assert next_root.is_terminal
    assert next_root.terminal_value == -1.0  # opponent's perspective: lost King!

    tree = serialize_mcts_tree(root, stats=stats, checkpoint="uniform-mcts", max_depth=3, top_k=5)
    assert tree["branches"][0]["move_uci"] == "d4d6"
    assert tree["branches"][0]["q_value"] == 1.0
    assert tree["branches"][0]["is_terminal"] is True


def test_mcts_escapes_immediate_king_capture() -> None:
    # Black King on a6 is attacked by White Rook on a1 along the a-file; Black must step off the a-file.
    board = Board.with_pieces(
        [
            (0, 0, Player.WHITE, PieceType.ROOK),   # a1
            (5, 0, Player.WHITE, PieceType.KING),   # f1
            (0, 5, Player.BLACK, PieceType.KING),   # a6 (attacked by Ra1!)
            (5, 4, Player.BLACK, PieceType.PAWN),   # f5 (non-saving distractor move)
        ]
    )
    state = BoardState(board, Player.BLACK)
    evaluator = UniformEvaluator(use_material_value=False)
    mcts = BranchingMCTS(evaluator, c_puct=1.5, batch_size=4)
    root = mcts.make_root(state, ply=0)
    mcts.search(root, set(), num_simulations=160)

    move, _ = select_action(root, temperature=0.0)
    # Staying on a-file (a6a5) or pushing pawn (f5f4) lets White play a1a6/a1a5 next move!
    assert move in {Move.from_uci("a6b6"), Move.from_uci("a6b5")}


def test_one_iteration_alphazero_training_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    cdir = tmp_path / "checkpoints"
    cfg = TrainConfig(
        iterations=1,
        games_per_iter=2,
        simulations=12,
        fast_simulations=6,
        use_playout_cap=False,
        mcts_batch_size=4,
        train_batch_size=8,
        train_steps=10,
        preset="tiny",
        device="cpu",
        checkpoint_dir=cdir,
        flag_path=tmp_path / "flagged.jsonl",
    )
    trainer = AlphaZeroTrainer(cfg)
    metrics = trainer.run()
    assert len(metrics) == 1
    m = metrics[0]
    assert m["arch"] == "transformer"
    assert m["value_head"] == "spatial_tanh"
    assert m["draw_input"] == "2ch"
    assert m["sandwich_norm"] is True
    assert "policy_loss" in m and "fresh_policy_loss" in m
    assert "policy_kl" in m and "policy_top1_acc" in m
    assert "value_mse" in m and "value_wdl_acc" in m
    assert "flops_per_pos" in m and m["flops_per_pos"] > 0
    assert "arena" not in m
    assert (cdir / "iter_000.pt").exists()
    assert (cdir / "iter_001.pt").exists()
    assert (cdir / "best.pt").exists()
    assert (cdir / "replay_buffer.npz").exists()

    model, info = load_checkpoint(cdir / "iter_001.pt")
    assert info["iteration"] == 1
    assert info["model_config"]["arch"] == "transformer"
    assert info["model_config"]["value_head"] == "spatial_tanh"
    assert info["model_config"]["draw_input"] == "2ch"
    assert info["model_config"]["sandwich_norm"] is True
    assert model.num_layers == 4 and model.d_model == 64
    out = save_checkpoint(cdir / "copy.pt", model, iteration=1)
    assert out.exists()


def test_spatial_wdl_and_all_activations_roundtrip(tmp_path: Path) -> None:
    """Verify 3-way WDL value equivalence, FLOPs scaling, gradients, and checkpoint round-trips."""
    board = Board.los_alamos()
    x = torch.from_numpy(np.stack([encode_state(board, Player.WHITE), encode_state(board, Player.BLACK)], axis=0))
    targets = torch.tensor([2, 0], dtype=torch.long)

    med_swiglu = LosAlamosTransformerNet.from_preset("medium", activation="swiglu")
    med_swiglu_2d = LosAlamosTransformerNet.from_preset("medium", activation="swiglu", ffn_dim_override=512)
    med_silu = LosAlamosTransformerNet.from_preset("medium", activation="silu")
    assert med_silu.forward_flops_per_pos() < med_swiglu.forward_flops_per_pos()
    assert med_silu.forward_flops_per_pos() == med_swiglu_2d.forward_flops_per_pos()
    ratio = 1.0 - (med_silu.forward_flops_per_pos() / med_swiglu.forward_flops_per_pos())
    assert 0.20 <= ratio <= 0.25

    for act in SUPPORTED_ACTIVATIONS:
        model = LosAlamosTransformerNet.from_preset("tiny", activation=act, value_head="spatial_wdl")
        model.train()
        logits, val, wdl_logits = model(x, return_wdl=True)
        assert logits.shape == (2, NUM_ACTIONS)
        assert val.shape == (2, 1)
        assert wdl_logits.shape == (2, 3)

        probs = torch.softmax(wdl_logits.float(), dim=-1)
        expected_val = probs[:, 2:3] - probs[:, 0:1]
        assert torch.allclose(val.float(), expected_val, atol=1e-5)
        assert bool(torch.all((val >= -1.0) & (val <= 1.0)))

        loss = torch.nn.functional.cross_entropy(wdl_logits.float(), targets)
        model.zero_grad(set_to_none=True)
        loss.backward()
        assert model.value_sq_proj.weight.grad is not None and model.value_sq_proj.weight.grad.abs().sum().item() > 0.0
        assert model.value_fc1.weight.grad is not None and model.value_fc1.weight.grad.abs().sum().item() > 0.0
        assert model.value_fc2.weight.grad is not None and model.value_fc2.weight.grad.abs().sum().item() > 0.0

        ckpt_path = tmp_path / f"tiny_{act}.pt"
        save_checkpoint(ckpt_path, model, iteration=3)
        reloaded, info = load_checkpoint(ckpt_path)
        assert info["model_config"]["activation"] == act
        assert info["model_config"]["value_head"] == "spatial_wdl"
        with torch.inference_mode():
            l1, v1 = model.eval()(x)
            l2, v2 = reloaded.eval()(x)
        assert torch.allclose(l1, l2, atol=1e-5)
        assert torch.allclose(v1, v2, atol=1e-5)


def test_xavier_initialization_signal_and_gradient_balance() -> None:
    """Verify scaled Xavier init gives O(1) QK scores, unbiased readouts, and flat depth gradients."""
    board = Board.los_alamos()
    x = torch.from_numpy(encode_state(board, Player.WHITE)).unsqueeze(0)
    pi = torch.full((1, NUM_ACTIONS), 1.0 / NUM_ACTIONS)
    tgt = torch.tensor([1], dtype=torch.long)

    for preset in ("fast", "medium"):
        for act in SUPPORTED_ACTIVATIONS:
            torch.manual_seed(42)
            model = LosAlamosTransformerNet.from_preset(preset, activation=act)
            assert model.config()["init"] == "xavier"

            # Check Layer-0 QK^T / sqrt(d_head) pre-softmax score std is O(1)
            tokens = x.permute(0, 2, 3, 1).reshape(1, 36, IN_CHANNELS)
            h0 = model.embed_tokens(tokens)
            n0 = model.blocks[0].norm1(h0)
            attn0 = model.blocks[0].attn
            q = attn0.q_proj(n0).view(1, 36, attn0.num_heads, attn0.head_dim).transpose(1, 2)
            k = attn0.k_proj(n0).view(1, 36, attn0.num_heads, attn0.head_dim).transpose(1, 2)
            if attn0.q_norm is not None and attn0.k_norm is not None:
                q = attn0.q_norm(q)
                k = attn0.k_norm(k)
            qk_std = float((torch.matmul(q, k.transpose(-2, -1)) * attn0.scale).detach().std().item())
            assert 0.5 <= qk_std <= 1.6, f"{preset}/{act} qk_std={qk_std}"

            logits, val, _ = model(x, return_wdl=True)
            assert abs(float(val.item())) < 0.10, f"{preset}/{act} val={val.item()}"
            assert float(logits.detach().std().item()) < 0.30, f"{preset}/{act} logit_std={logits.std().item()}"

            loss = -(pi * torch.log_softmax(logits.float(), dim=-1)).sum(-1).mean() + torch.nn.functional.mse_loss(val.float().squeeze(-1), torch.zeros(1))
            model.zero_grad(set_to_none=True)
            loss.backward()
            gns = [float(blk.ffn.up_proj.weight.grad.norm().item()) for blk in model.blocks]
            ratio = max(gns) / max(min(gns), 1e-12)
            assert ratio < 2.5, f"{preset}/{act} grad ratio={ratio:.2f} gns={gns}"


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS backend not available")
def test_mps_device_end_to_end(tmp_path: Path) -> None:
    auto_dev = select_device("auto")
    assert auto_dev.type == "mps"
    mps_dev = select_device("mps")

    model = LosAlamosTransformerNet.from_preset("tiny")
    evaluator = NeuralEvaluator(model, mps_dev, cache=EvalCache(max_size=16), use_bf16=True)
    assert evaluator.use_bf16 is True
    assert evaluator.infer_dtype == torch.bfloat16
    board = Board.los_alamos()
    out = evaluator.evaluate_batch([EvalRequest(board, Player.WHITE)])
    assert len(out) == 1
    logits, val = out[0]
    assert logits.shape == (NUM_ACTIONS,)
    assert -1.0 <= val <= 1.0

    # Verify double-buffered multi-game self-play produces batched GPU calls
    sp_runner = SelfPlayRunner(
        evaluator,
        SelfPlayConfig(simulations=12, fast_simulations=6, use_playout_cap=False, concurrent_games=4, batch_size=4),
    )
    evaluator.clear_cache()
    sp_games = sp_runner.play_games(4)
    assert len(sp_games) == 4
    assert evaluator.gpu_batches > 0
    assert (evaluator.gpu_positions / evaluator.gpu_batches) > 1.0

    cdir = tmp_path / "mps_checkpoints"
    cfg = TrainConfig(
        iterations=2,
        games_per_iter=4,
        concurrent_games=4,
        simulations=12,
        fast_simulations=6,
        use_playout_cap=False,
        mcts_batch_size=4,
        train_batch_size=8,
        train_steps=4,
        preset="tiny",
        use_bf16=True,
        device="mps",
        checkpoint_dir=cdir,
        flag_path=tmp_path / "flagged.jsonl",
    )
    trainer = AlphaZeroTrainer(cfg)
    assert trainer.device.type == "mps"
    assert trainer.use_bf16 is True
    assert next(trainer.model.parameters()).dtype == torch.float32
    metrics = trainer.run()
    assert len(metrics) == 2
    assert metrics[0]["device"] == "mps"
    assert metrics[0]["precision"] == "bf16"
    assert metrics[0]["policy_kl"] >= 0.0
    # Verify FIFO ring replay buffer accumulates across iterations (never flushed)
    assert metrics[1]["buffer_size"] > metrics[0]["buffer_size"]
    assert next(trainer.model.parameters()).dtype == torch.float32

    reloaded, info = load_checkpoint(cdir / "best.pt", device=mps_dev)
    assert info["model_config"]["arch"] == "transformer"
    assert info["model_config"]["in_channels"] == 10
    assert next(reloaded.parameters()).device.type == "mps"


def test_epoch_telemetry_invariants(tmp_path: Path) -> None:
    cdir = tmp_path / "tel_checkpoints"
    cfg = TrainConfig(
        iterations=1,
        games_per_iter=3,
        simulations=16,
        fast_simulations=8,
        use_playout_cap=True,
        mcts_batch_size=4,
        train_batch_size=8,
        train_steps=4,
        preset="tiny",
        device="cpu",
        checkpoint_dir=cdir,
        flag_path=tmp_path / "flagged.jsonl",
    )
    metrics = AlphaZeroTrainer(cfg).run()
    assert len(metrics) == 1
    entry = metrics[0]

    oc = entry["outcomes"]
    ex = entry["exploration"]
    ro = entry["rollouts"]

    # Outcomes accounting invariants
    assert oc["white_wins"] + oc["black_wins"] + oc["stalemates"] == entry["games"]
    assert (
        oc["king_vs_king"]
        + oc["repetition"]
        + oc["move_limit"]
        + oc["flagged_zero_moves"]
        == oc["stalemates"]
    )
    assert entry["min_plies"] <= entry["avg_plies"] <= entry["max_plies"]

    # Exploration accounting invariants
    assert ex["played_matched_model_top1"] + ex["played_explored_off_model"] == ex["total_plies"]
    assert ex["greedy_plies"] + ex["temp_plies"] == ex["total_plies"]
    assert 0 <= ex["random_temp_deviations"] <= ex["temp_plies"]
    assert 0 <= ex["dirichlet_prior_flips"] <= ex["full_noisy_plies"]
    assert 0.0 <= ex["puct_explore_override_rate"] <= 1.0

    # Rollout invariants
    assert ro["total_simulations"] > 0
    assert 0.0 <= ro["terminal_leaf_rate"] <= 1.0
    assert 0.0 <= ro["cache_hit_rate"] <= 1.0
    assert 0.0 <= ro["tree_reuse_rate"] <= 1.0
    assert ro["avg_depth"] >= 0.0 and ro["max_depth"] >= 0


def test_fresh_reset_and_cosine_lr_schedule(tmp_path: Path) -> None:
    cdir = tmp_path / "cosine_ckpts"
    cdir.mkdir(parents=True, exist_ok=True)
    # Place sentinel benchmark file that --fresh must preserve
    bench_file = cdir / "activation_benchmark.json"
    bench_file.write_text("{}", encoding="utf-8")

    cfg = TrainConfig(
        iterations=2,
        games_per_iter=2,
        simulations=8,
        fast_simulations=4,
        use_playout_cap=False,
        mcts_batch_size=4,
        train_batch_size=8,
        train_steps=2,
        lr=1e-3,
        min_lr=2e-4,
        preset="tiny",
        device="cpu",
        checkpoint_dir=cdir,
        flag_path=tmp_path / "flagged.jsonl",
    )
    m1 = AlphaZeroTrainer(cfg).run()
    assert len(m1) == 2
    assert m1[0]["lr"] == pytest.approx(1e-3, rel=1e-3)
    assert m1[1]["lr"] == pytest.approx(2e-4, rel=1e-3)

    # fresh=True should clear prior iterations/metrics while preserving benchmark json
    cfg_fresh = TrainConfig(
        iterations=1,
        games_per_iter=2,
        simulations=8,
        fast_simulations=4,
        use_playout_cap=False,
        mcts_batch_size=4,
        train_batch_size=8,
        train_steps=2,
        lr=1e-3,
        min_lr=2e-4,
        fresh=True,
        preset="tiny",
        device="cpu",
        checkpoint_dir=cdir,
        flag_path=tmp_path / "flagged.jsonl",
    )
    m2 = AlphaZeroTrainer(cfg_fresh).run()
    assert len(m2) == 1
    assert m2[0]["iteration"] == 1
    assert bench_file.exists()


def test_resume_preserves_ring_buffer_order_and_elapsed_time(tmp_path: Path) -> None:
    from los_alamos.alphazero.replay_buffer import ReplayBuffer

    buf = ReplayBuffer(capacity=4)
    dummy_st = np.zeros((10, 6, 6), dtype=np.uint8)
    dummy_pi = np.zeros((NUM_ACTIONS,), dtype=np.float32)
    dummy_mask = np.zeros((NUM_ACTIONS,), dtype=np.uint8)
    # Add 6 items so ring wraps to write_idx=2 (physical values: [4.0, 5.0, 2.0, 3.0])
    for v in range(6):
        buf.add(dummy_st, dummy_pi, dummy_mask, float(v))
    assert buf.write_idx == 2 and buf.size == 4

    npz_path = tmp_path / "ring.npz"
    buf.save(npz_path)
    loaded = ReplayBuffer.load(npz_path, capacity=4)
    assert loaded.write_idx == 2 and loaded.size == 4
    # Next add must overwrite oldest element (2.0 at index 2), NOT 4.0 at index 0
    loaded.add(dummy_st, dummy_pi, dummy_mask, 99.0)
    assert float(loaded.values[2]) == 99.0
    assert float(loaded.values[0]) == 4.0

    # Verify trainer resume keeps constant lr=2e-4 and monotonic cumulative total_elapsed_sec
    cdir = tmp_path / "resume_ckpts"
    cfg1 = TrainConfig(
        iterations=1,
        games_per_iter=2,
        simulations=8,
        fast_simulations=4,
        use_playout_cap=False,
        mcts_batch_size=4,
        train_batch_size=8,
        train_steps=2,
        lr=1e-3,
        preset="tiny",
        device="cpu",
        checkpoint_dir=cdir,
        flag_path=tmp_path / "flagged.jsonl",
    )
    m1 = AlphaZeroTrainer(cfg1).run()
    t1 = float(m1[-1]["total_elapsed_sec"])

    cfg2 = TrainConfig(
        iterations=1,
        games_per_iter=2,
        simulations=8,
        fast_simulations=4,
        use_playout_cap=False,
        mcts_batch_size=4,
        train_batch_size=8,
        train_steps=2,
        lr=2e-4,
        min_lr=None,
        preset="tiny",
        device="cpu",
        checkpoint_dir=cdir,
        flag_path=tmp_path / "flagged.jsonl",
    )
    m2 = AlphaZeroTrainer(cfg2).run()
    assert len(m2) == 2
    assert m2[1]["iteration"] == 2
    assert m2[1]["lr"] == pytest.approx(2e-4, rel=1e-5)
    assert float(m2[1]["total_elapsed_sec"]) >= t1


def test_v2_coord_mlp_stem_qknorm_and_v1_backward_compat(tmp_path: Path) -> None:
    """Verify v2 defaults (silu, coord_mlp, QK-Norm), empty-square uniqueness, and v1 checkpoint loading."""
    assert DEFAULT_ACTIVATION == "silu"

    torch.manual_seed(42)
    v2 = LosAlamosTransformerNet.from_preset(
        "tiny", draw_input=False, sandwich_norm=False, value_head="spatial_wdl"
    )
    v2.eval()
    assert v2.pos_emb is None
    assert v2.input_proj is None
    assert v2.stem_fc1 is not None and v2.stem_fc1.in_features == 13
    assert v2.draw_input is False
    assert v2.sandwich_norm is False
    assert v2.value_head == "spatial_wdl"
    assert v2.stem_fc2 is not None
    assert v2.qk_norm is True
    assert float(v2.coord_grid.min().item()) == pytest.approx(-1.0)
    assert float(v2.coord_grid.max().item()) == pytest.approx(1.0)
    assert abs(float(v2.coord_grid.mean().item())) < 1e-6

    board = Board.los_alamos()
    x = torch.from_numpy(encode_state(board, Player.WHITE)).unsqueeze(0)
    tokens = x.permute(0, 2, 3, 1).reshape(1, 36, IN_CHANNELS)
    with torch.inference_mode():
        h0 = v2.embed_tokens(tokens)
        n0 = v2.blocks[0].norm1(h0)
        empty_mask = (tokens[0].sum(dim=-1) == 0)
        empty_vecs = torch.nn.functional.normalize(n0[0, empty_mask], dim=-1)
        assert empty_vecs.shape[0] == 12
        cos_mat = empty_vecs @ empty_vecs.T
        max_off_diag_cos = float((cos_mat - torch.eye(12)).max().item())
        assert max_off_diag_cos < 0.99, f"Expected 12 distinct empty vectors, max cos={max_off_diag_cos}"

        # QK-Norm makes Layer-0 pre-softmax attention scores scale-invariant to ||W_Q||
        attn0 = v2.blocks[0].attn
        assert attn0.q_norm is not None and attn0.k_norm is not None
        q1 = attn0.q_norm(attn0.q_proj(n0).view(1, 36, attn0.num_heads, attn0.head_dim).transpose(1, 2))
        k1 = attn0.k_norm(attn0.k_proj(n0).view(1, 36, attn0.num_heads, attn0.head_dim).transpose(1, 2))
        s1 = torch.matmul(q1, k1.transpose(-2, -1)) * attn0.scale

        with torch.no_grad():
            attn0.q_proj.weight.mul_(100.0)
        q2 = attn0.q_norm(attn0.q_proj(n0).view(1, 36, attn0.num_heads, attn0.head_dim).transpose(1, 2))
        k2 = attn0.k_norm(attn0.k_proj(n0).view(1, 36, attn0.num_heads, attn0.head_dim).transpose(1, 2))
        s2 = torch.matmul(q2, k2.transpose(-2, -1)) * attn0.scale
        assert torch.allclose(s1, s2, atol=1e-4)

    # Restore weight & verify v2 checkpoint round-trip
    with torch.no_grad():
        attn0.q_proj.weight.div_(100.0)
    v2_path = tmp_path / "v2_tiny.pt"
    save_checkpoint(v2_path, v2, iteration=7)
    v2_loaded, v2_info = load_checkpoint(v2_path)
    assert v2_info["model_config"]["stem_type"] == "coord_mlp"
    assert v2_info["model_config"]["qk_norm"] is True
    assert v2_info["model_config"]["draw_input"] is False
    assert v2_info["model_config"]["sandwich_norm"] is False
    assert v2_info["model_config"]["value_head"] == "spatial_wdl"
    assert v2_info["model_config"]["activation"] == "silu"
    with torch.inference_mode():
        assert torch.allclose(v2(x)[0], v2_loaded(x)[0], atol=1e-5)

    # Legacy v1 checkpoint round-trip (no stem_type / qk_norm / draw_input keys)
    v1 = LosAlamosTransformerNet.from_preset(
        "tiny", activation="relu2", stem_type="pos_emb", qk_norm=False, draw_input=False
    )
    v1.eval()
    v1_path = tmp_path / "v1_legacy.pt"
    legacy_cfg = {
        k: v
        for k, v in v1.config().items()
        if k not in ("stem_type", "stem_hidden", "qk_norm", "draw_input")
    }
    torch.save(
        {
            "model_config": legacy_cfg,
            "state_dict": {k: v.detach().cpu() for k, v in v1.state_dict().items()},
            "iteration": 12,
            "metadata": {},
        },
        v1_path,
    )
    v1_loaded, v1_info = load_checkpoint(v1_path)
    assert v1_loaded.stem_type == "pos_emb"
    assert v1_loaded.qk_norm is False
    assert v1_loaded.activation == "relu2"
    assert v1_info["iteration"] == 12
    with torch.inference_mode():
        assert torch.allclose(v1(x)[0], v1_loaded(x)[0], atol=1e-5)

    # Also verify real on-disk v1 & v2 checkpoints load cleanly if present
    repo_root = Path(__file__).resolve().parents[1]
    disk_v1 = repo_root / "checkpoints" / "best.pt"
    if disk_v1.exists():
        real_v1, _ = load_checkpoint(disk_v1)
        assert real_v1.stem_type == "pos_emb"
        assert real_v1.qk_norm is False
        assert real_v1.draw_input is False
        assert real_v1.activation == "relu2"
        with torch.inference_mode():
            l_real, v_real = real_v1(x)
        assert l_real.shape == (1, NUM_ACTIONS) and v_real.shape == (1, 1)

    disk_v2 = repo_root / "checkpoints_v2" / "best.pt"
    if disk_v2.exists():
        real_v2, _ = load_checkpoint(disk_v2)
        assert real_v2.stem_type == "coord_mlp"
        assert real_v2.qk_norm is True
        assert real_v2.draw_input is False
        assert real_v2.sandwich_norm is False
        assert real_v2.value_head == "spatial_wdl"
        assert real_v2.stem_fc1 is not None and real_v2.stem_fc1.in_features == 13
        with torch.inference_mode():
            l_v2, v_v2 = real_v2(x)
        assert l_v2.shape == (1, NUM_ACTIONS) and v_v2.shape == (1, 1)

    disk_v3 = repo_root / "checkpoints_v3" / "best.pt"
    if disk_v3.exists():
        real_v3, _ = load_checkpoint(disk_v3)
        assert real_v3.stem_type == "coord_mlp"
        assert real_v3.qk_norm is True
        assert real_v3.draw_input == "36ch"
        assert real_v3.sandwich_norm is False
        assert real_v3.value_head == "spatial_wdl"
        assert real_v3.stem_fc1 is not None and real_v3.stem_fc1.in_features == 49
        with torch.inference_mode():
            l_v3, v_v3 = real_v3(x)
        assert l_v3.shape == (1, NUM_ACTIONS) and v_v3.shape == (1, 1)


def test_v3_draw_input_mirror_aug_fpu_and_eager_terminals(tmp_path: Path) -> None:
    """Verify 49-ch draw mask effect, mirror involution, packed replay buffer, and eager terminals/gamma."""
    from los_alamos.alphazero.mcts import attach_immediate_terminals, scan_immediate_move_outcomes
    from los_alamos.alphazero.replay_buffer import ReplayBuffer
    from los_alamos.engine import MIRROR_ACTION_PERM, all_legal_moves, move_to_canonical_action

    # 1. Draw mask changes logits in v3
    torch.manual_seed(7)
    v3 = LosAlamosTransformerNet.from_preset(
        "tiny", draw_input="36ch", sandwich_norm=False, value_head="spatial_wdl"
    )
    v3.eval()
    assert v3.draw_input == "36ch"
    assert v3.stem_fc1 is not None and v3.stem_fc1.in_features == 49
    board = Board.los_alamos()
    x = torch.from_numpy(encode_state(board, Player.WHITE)).unsqueeze(0)
    zero_draw = torch.zeros((1, NUM_ACTIONS), dtype=torch.float32)
    one_draw = torch.zeros((1, NUM_ACTIONS), dtype=torch.float32)
    a_idx = move_to_canonical_action(Move.from_uci("a2a3"), Player.WHITE)
    one_draw[0, a_idx] = 1.0
    with torch.inference_mode():
        l0, _ = v3(x, draw_mask=zero_draw)
        l1, _ = v3(x, draw_mask=one_draw)
    assert float((l1 - l0).abs().max().item()) > 1e-4

    # 2. Horizontal mirror permutation is a self-inverse bijection
    assert np.array_equal(MIRROR_ACTION_PERM[MIRROR_ACTION_PERM], np.arange(NUM_ACTIONS))

    # 3. ReplayBuffer packed draw_masks round-trip
    buf = ReplayBuffer(capacity=4)
    st = np.zeros((10, 6, 6), dtype=np.uint8)
    pi = np.zeros((NUM_ACTIONS,), dtype=np.float32)
    lmask = np.zeros((NUM_ACTIONS,), dtype=np.uint8)
    dmask = np.zeros((NUM_ACTIONS,), dtype=np.uint8)
    dmask[a_idx] = 1
    dmask[739] = 1
    buf.add(st, pi, lmask, 0.0, draw_mask=dmask)
    npz_path = tmp_path / "draw_buf.npz"
    buf.save(npz_path)
    loaded = ReplayBuffer.load(npz_path, capacity=4)
    _, _, _, _, unpacked_d = loaded.sample(1, return_draw_masks=True)
    assert unpacked_d.shape == (1, NUM_ACTIONS)
    assert unpacked_d[0, a_idx] == 1 and unpacked_d[0, 739] == 1
    assert int(unpacked_d[0].sum()) == 2

    # 4. Eager terminal child tagging: 0-visit King capture (+1.0) and 0-visit repetition draw (0.0)
    win_board = Board.with_pieces(
        [
            (3, 0, Player.WHITE, PieceType.KING),
            (3, 3, Player.WHITE, PieceType.QUEEN),
            (3, 5, Player.BLACK, PieceType.KING),
        ]
    )
    win_state = BoardState(win_board, Player.WHITE)
    win_legal = all_legal_moves(win_board, Player.WHITE)
    d_acts, imm = scan_immediate_move_outcomes(win_state, win_legal, set())
    assert Move.from_uci("d4d6") in imm
    assert imm[Move.from_uci("d4d6")][0] == -1.0  # parent sees +1.0!
    assert len(d_acts) == 0

    mcts = BranchingMCTS(UniformEvaluator(use_material_value=False), gamma=0.99, fpu_reduction=0.25)
    root = mcts.make_root(win_state, ply=0)
    root.raw_priors = {m: 1.0 / len(win_legal) for m in win_legal}
    root.priors = dict(root.raw_priors)
    root.is_expanded = True
    root.visit_count = 1
    root.value_sum = 0.0
    attach_immediate_terminals(root, imm)
    assert root.children[Move.from_uci("d4d6")].visit_count == 0
    picked, _ = mcts._select_child_move(root)
    assert picked == Move.from_uci("d4d6")

    # Repetition draw move detection
    start_state = BoardState(Board.los_alamos(), Player.WHITE)
    rook_board = Board.with_pieces(
        [
            (0, 0, Player.WHITE, PieceType.KING),
            (2, 2, Player.WHITE, PieceType.ROOK),
            (5, 5, Player.BLACK, PieceType.KING),
        ]
    )
    s0 = BoardState(rook_board, Player.WHITE)
    s_rep = s0.make_move(Move.from_uci("c3d3"))
    s_legal = all_legal_moves(rook_board, Player.WHITE)
    rep_acts, rep_imm = scan_immediate_move_outcomes(s0, s_legal, {start_state, s_rep})
    rep_idx = move_to_canonical_action(Move.from_uci("c3d3"), Player.WHITE)
    assert rep_idx in rep_acts
    assert rep_imm[Move.from_uci("c3d3")][0] == 0.0


def test_piece_scaled_fpu_and_discounted_wdl_value_targets() -> None:
    """Verify linear c_fpu(24->2): 0.20->0.50 scaling and Bellman-consistent soft WDL targets."""
    import torch.nn.functional as F

    from los_alamos.alphazero.mcts import piece_scaled_fpu_reduction
    from los_alamos.alphazero.self_play import GameTelemetry, _GameSlot
    from los_alamos.alphazero.trainer import _compute_masked_policy_and_value_metrics
    from los_alamos.engine import GameTermination

    # 1. Exact linear interpolation + clamping
    assert piece_scaled_fpu_reduction(24) == pytest.approx(0.20)
    assert piece_scaled_fpu_reduction(13) == pytest.approx(0.35)
    assert piece_scaled_fpu_reduction(3) == pytest.approx(0.20 + 0.30 * (21.0 / 22.0))
    assert piece_scaled_fpu_reduction(2) == pytest.approx(0.50)
    assert piece_scaled_fpu_reduction(1) == pytest.approx(0.50)
    assert piece_scaled_fpu_reduction(30) == pytest.approx(0.20)

    mcts = BranchingMCTS(
        UniformEvaluator(use_material_value=False),
        fpu_reduction=0.20,
        fpu_reduction_end=0.50,
        root_fpu_reduction=0.10,
        root_fpu_reduction_end=0.50,
    )
    n24 = mcts.make_root(BoardState(Board.los_alamos(), Player.WHITE))
    b3 = Board.with_pieces(
        [
            (0, 0, Player.WHITE, PieceType.KING),
            (1, 1, Player.WHITE, PieceType.ROOK),
            (5, 5, Player.BLACK, PieceType.KING),
        ]
    )
    n3 = mcts.make_root(BoardState(b3, Player.WHITE))
    b2 = Board.with_pieces(
        [
            (2, 2, Player.WHITE, PieceType.KING),
            (2, 3, Player.BLACK, PieceType.KING),
        ]
    )
    n2 = mcts.make_root(BoardState(b2, Player.WHITE))

    assert mcts.fpu_reduction_for(n24) == pytest.approx(0.20)
    assert mcts.fpu_reduction_for(n3) == pytest.approx(0.20 + 0.30 * (21.0 / 22.0))
    assert mcts.fpu_reduction_for(n2) == pytest.approx(0.50)
    n24.is_noisy_root = True
    n3.is_noisy_root = True
    n2.is_noisy_root = True
    assert mcts.fpu_reduction_for(n24) == pytest.approx(0.10)
    assert mcts.fpu_reduction_for(n3) == pytest.approx(0.10 + 0.40 * (21.0 / 22.0))
    assert mcts.fpu_reduction_for(n2) == pytest.approx(0.50)

    # 2. Exact remaining-ply discounting in SelfPlayRunner._finalize_slot (even with skipped fast plies)
    gamma = 0.95
    runner = SelfPlayRunner(
        UniformEvaluator(use_material_value=False),
        SelfPlayConfig(gamma=gamma),
    )
    dummy_st = np.zeros((10, 6, 6), dtype=np.uint8)
    dummy_pi = np.full((NUM_ACTIONS,), 1.0 / NUM_ACTIONS, dtype=np.float32)
    dummy_mask = np.ones((NUM_ACTIONS,), dtype=np.uint8)
    dummy_draw = np.zeros((NUM_ACTIONS,), dtype=np.uint8)
    dummy_moves = [Move.from_uci("a2a3")] * 10
    slot = _GameSlot(
        state=BoardState(Board.los_alamos(), Player.WHITE),
        visited=set(),
        move_history=dummy_moves,
        raw_examples=[
            (dummy_st, dummy_pi, dummy_mask, Player.WHITE, dummy_draw, 2),
            (dummy_st, dummy_pi, dummy_mask, Player.BLACK, dummy_draw, 5),
            (dummy_st, dummy_pi, dummy_mask, Player.WHITE, dummy_draw, 9),
        ],
        tel=GameTelemetry(),
        root=None,
    )
    win_res = runner._finalize_slot(slot, GameTermination(winner=Player.WHITE))
    assert win_res.samples[0][3] == pytest.approx(gamma ** 8)
    assert win_res.samples[1][3] == pytest.approx(-(gamma ** 5))
    assert win_res.samples[2][3] == pytest.approx(gamma ** 1)

    draw_res = runner._finalize_slot(slot, GameTermination(winner=None))
    assert all(s[3] == 0.0 for s in draw_res.samples)

    # 3. Legacy 3-way WDL CE applies to 3-logit outputs; scalar tanh outputs use direct MSE (no CE).
    logits = torch.zeros((3, NUM_ACTIONS), dtype=torch.float32)
    pi_t = torch.full((3, NUM_ACTIONS), 1.0 / NUM_ACTIONS, dtype=torch.float32)
    mask_t = torch.ones((3, NUM_ACTIONS), dtype=torch.float32)

    z_hard = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32)
    w_rand = torch.tensor([[1.2, -0.3, 0.4], [-0.5, 0.8, 0.1], [0.2, 0.1, 1.5]], dtype=torch.float32)
    v_rand = torch.softmax(w_rand, dim=-1)[:, 2:3] - torch.softmax(w_rand, dim=-1)[:, 0:1]
    _, m_hard = _compute_masked_policy_and_value_metrics(logits, v_rand, w_rand, pi_t, mask_t, z_hard)
    expected_ce = float(F.cross_entropy(w_rand, torch.tensor([0, 1, 2], dtype=torch.long)).item())
    assert m_hard["value_loss"] == pytest.approx(expected_ce, abs=1e-6)

    d_val = gamma ** 4
    z_disc = torch.tensor([d_val, -d_val, 0.0], dtype=torch.float32)
    v_pred = torch.tensor([[d_val], [-0.5], [0.1]], dtype=torch.float32)
    v_raw = torch.atanh(v_pred.clamp(-0.999, 0.999))
    _, m_mse = _compute_masked_policy_and_value_metrics(logits, v_pred, v_raw, pi_t, mask_t, z_disc)
    expected_mse = float(F.mse_loss(v_pred.squeeze(-1), z_disc).item())
    assert m_mse["value_loss"] == pytest.approx(expected_mse, abs=1e-6)
    assert m_mse["value_mse"] == pytest.approx(expected_mse, abs=1e-6)


def test_v4_sandwich_norm_2ch_draw_and_scalar_mse_value(tmp_path: Path) -> None:
    """Verify v4 defaults: Sandwich-Norm invariance, 15-ch [draw_from, draw_to] stem, and scalar tanh MSE."""
    from los_alamos.alphazero.trainer import _compute_masked_policy_and_value_metrics
    from los_alamos.engine import alg_to_sq, move_to_canonical_action

    torch.manual_seed(11)
    v4 = LosAlamosTransformerNet.from_preset("tiny")
    v4.eval()
    assert v4.draw_input == "2ch"
    assert v4.sandwich_norm is True
    assert v4.value_head == "spatial_tanh"
    assert v4.stem_fc1 is not None and v4.stem_fc1.in_features == 15
    assert v4.value_fc2.out_features == 1

    # Verify draw_from/draw_to marks only a2 and a3 for draw move a2a3 and shifts policy + value
    board = Board.los_alamos()
    x = torch.from_numpy(encode_state(board, Player.WHITE)).unsqueeze(0)
    zero_draw = torch.zeros((1, NUM_ACTIONS), dtype=torch.float32)
    one_draw = torch.zeros((1, NUM_ACTIONS), dtype=torch.float32)
    a2a3_idx = move_to_canonical_action(Move.from_uci("a2a3"), Player.WHITE)
    one_draw[0, a2a3_idx] = 1.0

    # Check exact scatter into 2ch [draw_from, draw_to]
    r_flat = torch.zeros((1, 36 * 36), dtype=torch.float32)
    r_flat.scatter_(1, v4.action_flat_indices.unsqueeze(0), one_draw)
    r_mat = r_flat.view(1, 36, 36)
    draw_from = r_mat.amax(dim=-1)
    draw_to = r_mat.amax(dim=-2)
    assert int(draw_from.sum().item()) == 1 and draw_from[0, alg_to_sq("a2")] == 1.0
    assert int(draw_to.sum().item()) == 1 and draw_to[0, alg_to_sq("a3")] == 1.0

    with torch.inference_mode():
        l0, v0, raw0 = v4(x, draw_mask=zero_draw, return_wdl=True)
        l1, v1, raw1 = v4(x, draw_mask=one_draw, return_wdl=True)
    assert raw0.shape == (1, 1) and v0.shape == (1, 1)
    assert torch.allclose(v0, torch.tanh(raw0.float()), atol=1e-6)
    assert float((l1 - l0).abs().max().item()) > 1e-4
    assert float((v1 - v0).abs().max().item()) > 1e-5

    # Sandwich-Norm post_ffn_norm makes Layer-0 FFN output scale-invariant to ||down_proj.weight||
    blk0 = v4.blocks[0]
    assert blk0.post_attn_norm is not None and blk0.post_ffn_norm is not None
    with torch.inference_mode():
        tokens = x.permute(0, 2, 3, 1).reshape(1, 36, IN_CHANNELS)
        h_stem = v4.embed_tokens(tokens, draw_mask=zero_draw)
        h_out1 = blk0(h_stem)
        with torch.no_grad():
            blk0.ffn.down_proj.weight.mul_(100.0)
        h_out2 = blk0(h_stem)
        with torch.no_grad():
            blk0.ffn.down_proj.weight.div_(100.0)
    assert torch.allclose(h_out1, h_out2, atol=1e-4)

    # Checkpoint round-trip preserves all v4 config fields
    ckpt = tmp_path / "v4_tiny.pt"
    save_checkpoint(ckpt, v4, iteration=2)
    reloaded, info = load_checkpoint(ckpt)
    assert info["model_config"]["draw_input"] == "2ch"
    assert info["model_config"]["sandwich_norm"] is True
    assert info["model_config"]["value_head"] == "spatial_tanh"
    with torch.inference_mode():
        rl, rv = reloaded(x, draw_mask=one_draw)
    assert torch.allclose(rl, l1, atol=1e-5)
    assert torch.allclose(rv, v1, atol=1e-5)

    # Pure scalar MSE loss matches (v - z)^2 exactly on v4 outputs
    pi_t = torch.full((1, NUM_ACTIONS), 1.0 / NUM_ACTIONS, dtype=torch.float32)
    mask_t = torch.ones((1, NUM_ACTIONS), dtype=torch.float32)
    z_t = torch.tensor([0.99 ** 5], dtype=torch.float32)
    _, m = _compute_masked_policy_and_value_metrics(l1, v1, raw1, pi_t, mask_t, z_t)
    expected = float(((v1.squeeze(-1) - z_t) ** 2).mean().item())
    assert m["value_loss"] == pytest.approx(expected, abs=1e-6)
    assert m["value_mse"] == pytest.approx(expected, abs=1e-6)


def test_win_in_one_king_capture_leaf_backup_solves_sacrificial_checkmate() -> None:
    """CPU win-in-1-ply leaf backup locks in +gamma on hung-King leaves and refreshes NN root priors."""
    from los_alamos.engine import all_legal_moves, move_to_canonical_action

    board, player = Board.from_fen6("r2k1N/pqpn2/1p2Q1/3P1N/PPP1nP/R2K1R w")
    state = BoardState(board, player)
    qxd5 = Move.from_uci("e4d5")
    kxd5 = Move.from_uci("d6d5")
    nxd5_fav = Move.from_uci("f6d5")

    class _SacrificeBlindEvaluator:
        def __init__(self) -> None:
            self.cache = EvalCache()

        def evaluate_batch(self, requests):
            out = []
            for req in requests:
                logits = np.zeros(NUM_ACTIONS, dtype=np.float32)
                if req.board == board and req.player == Player.WHITE:
                    # Strongly favor Nxd5 over Qxd5 (Qxd5 <= 4% prior, ranked mid-pack)
                    for m in all_legal_moves(req.board, req.player):
                        idx = move_to_canonical_action(m, req.player)
                        logits[idx] = -0.5
                    logits[move_to_canonical_action(nxd5_fav, req.player)] = 2.2
                    logits[move_to_canonical_action(qxd5, req.player)] = -0.2
                    val = 0.40
                else:
                    # Value head misses the hung Black King on d5 (returns neutral 0.0)
                    val = 0.0
                out.append((logits, val))
            return out

    ev = _SacrificeBlindEvaluator()
    mcts = BranchingMCTS(ev, c_puct=1.5, batch_size=8, gamma=0.99)
    root = mcts.make_root(state, ply=22)
    mcts.search(root, set(), 100, root_noise=False)

    assert root.raw_priors[qxd5] <= 0.04
    best_move, _ = select_action(root, temperature=0.0)
    assert best_move == qxd5
    assert root.children[qxd5].child_mean_value_from_parent(gamma=0.99) > 0.90

    # Advancing into the CPU-expanded win-in-1 grandchild refreshes authentic NN priors without double-counting
    child = advance_tree(root, qxd5)
    assert child is not None
    grandchild = advance_tree(child, kxd5)
    assert grandchild is not None
    assert grandchild.is_expanded is True
    assert grandchild.has_nn_priors is False
    visits_before = grandchild.visit_count
    mcts.search(grandchild, set(), 4, root_noise=True)
    assert grandchild.has_nn_priors is True
    assert len(grandchild.priors) == len(all_legal_moves(grandchild.state.board, grandchild.state.player))
    assert grandchild.visit_count == visits_before + 4


def test_policy_surprise_weighted_replay_and_legacy_backfill(tmp_path: Path) -> None:
    """Verify ReplayBuffer surprise round-trip, weighted sampling lift, cap, and legacy backfill."""
    from los_alamos.alphazero.replay_buffer import ReplayBuffer

    buf = ReplayBuffer(capacity=16)
    st = np.zeros((IN_CHANNELS, 6, 6), dtype=np.uint8)
    pi = np.full((NUM_ACTIONS,), 1.0 / NUM_ACTIONS, dtype=np.float32)
    mask = np.ones((NUM_ACTIONS,), dtype=np.uint8)
    draw = np.zeros((NUM_ACTIONS,), dtype=np.uint8)

    # 8 low-surprise (0.05) and 8 high-surprise (0.95) positions, plus verify cap on outlier (50.0)
    samples = []
    for i in range(8):
        samples.append((st, pi, mask, 0.2, draw, 0.05))
    for i in range(7):
        samples.append((st, pi, mask, -0.2, draw, 0.95))
    samples.append((st, pi, mask, 0.5, draw, 50.0))  # extreme outlier capped by cap_mult=5.0
    buf.extend(samples)
    assert len(buf) == 16

    # Save/load round-trip preserves surprises
    npz_path = tmp_path / "buf_surprise.npz"
    buf.save(npz_path)
    reloaded = ReplayBuffer.load(npz_path)
    assert np.allclose(reloaded.surprises[:16], buf.surprises[:16])

    # Weighted sampling upweights high-surprise samples while capping the 50.0 outlier
    probs = reloaded.build_sampling_probs(surprise_weight=0.5, surprise_cap_mult=5.0)
    assert probs is not None
    assert abs(float(probs.sum()) - 1.0) < 1e-9
    assert float(probs[8:15].mean()) > 1.5 * float(probs[:8].mean())
    assert float(probs[15]) < 0.45  # capped outlier cannot hijack the entire buffer
    assert float(probs[15]) < 0.5 * (50.0 / 16.0)  # strictly smaller than uncapped ratio

    # Without an extreme outlier, ratio between 0.95 and 0.05 exceeds 2.5x
    clean_buf = ReplayBuffer(capacity=16)
    clean_buf.extend([(st, pi, mask, 0.0, draw, 0.05)] * 8 + [(st, pi, mask, 0.0, draw, 0.95)] * 8)
    clean_probs = clean_buf.build_sampling_probs(surprise_weight=0.5, surprise_cap_mult=5.0)
    assert clean_probs is not None
    assert float(clean_probs[8:].mean()) > 2.5 * float(clean_probs[:8].mean())

    rng = np.random.default_rng(7)
    _, _, _, _, _, sampled_s = reloaded.sample(
        2000, rng=rng, return_draw_masks=True, probs=probs, return_surprises=True
    )
    assert float(np.mean(sampled_s[:])) > float(reloaded.mean_surprise())

    # Legacy .npz without "surprises" loads cleanly with -1.0 sentinel
    legacy_path = tmp_path / "legacy.npz"
    np.savez_compressed(
        legacy_path,
        capacity=np.array([16], dtype=np.int64),
        size=np.array([4], dtype=np.int64),
        write_idx=np.array([4], dtype=np.int64),
        states=buf.states[:4],
        policies=buf.policies[:4],
        legal_masks=buf.legal_masks[:4],
        draw_masks_packed=buf.draw_masks_packed[:4],
        values=buf.values[:4],
    )
    legacy = ReplayBuffer.load(legacy_path)
    assert np.all(legacy.surprises[:4] == -1.0)
    assert legacy.build_sampling_probs(surprise_weight=0.5) is None

    # End-to-end trainer run populates avg/buffer/sampled surprise AND backfills legacy buffer on resume
    cdir = tmp_path / "trn_surp"
    cfg1 = TrainConfig(
        iterations=1,
        games_per_iter=2,
        simulations=8,
        fast_simulations=4,
        use_playout_cap=False,
        mcts_batch_size=4,
        train_batch_size=8,
        train_steps=4,
        preset="tiny",
        device="cpu",
        policy_surprise_weight=0.5,
        checkpoint_dir=cdir,
        flag_path=tmp_path / "flagged.jsonl",
    )
    t1 = AlphaZeroTrainer(cfg1)
    m1 = t1.run()
    row = m1[-1]
    assert row["policy_surprise_weight"] == 0.5
    assert row["avg_policy_surprise"] >= 0.0
    assert row["buffer_avg_policy_surprise"] >= 0.0
    assert row["sampled_policy_surprise"] >= 0.0
    assert row["rollouts"]["avg_policy_surprise"] == row["avg_policy_surprise"]

    # Overwrite saved buffer with legacy unscored entries (-1.0) and confirm resume backfills them
    raw_npz = dict(np.load(cdir / "replay_buffer.npz"))
    raw_npz.pop("surprises", None)
    np.savez_compressed(cdir / "replay_buffer.npz", **raw_npz)
    t2 = AlphaZeroTrainer(cfg1)
    assert len(t2.buffer) > 0
    assert np.all(t2.buffer.surprises[: len(t2.buffer)] >= 0.0)
    assert t2.buffer.mean_surprise() >= 0.0


def test_entropy_cosine_temp_and_raw_q_policy_pruning() -> None:
    """Verify tau_cos1 bounds, raw_priors immutability, and PUCT_raw-padded Q_pad pruning."""
    import math

    from los_alamos.alphazero.mcts import (
        MCTSNode,
        add_dirichlet_noise,
        entropy_cosine_temperature,
        prune_policy_visits,
    )
    from los_alamos.engine import Move, all_legal_moves, move_to_canonical_action

    state = BoardState(Board.los_alamos(), Player.WHITE)
    legal = all_legal_moves(state.board, state.player)
    assert len(legal) >= 5
    m0, m1, m2, m3, m4 = legal[:5]

    # 1. tau_cos1 == 1.0 on uniform priors, and in (1.0, 2.0] on peaked priors
    uniform_p = {m: 1.0 / len(legal) for m in legal}
    assert entropy_cosine_temperature(uniform_p) == pytest.approx(1.0)

    peaked_p = {m: (0.88 if m == m0 else 0.12 / (len(legal) - 1)) for m in legal}
    tau = entropy_cosine_temperature(peaked_p)
    assert 1.5 < tau <= 2.0

    # 2. add_dirichlet_noise with use_entropy_temp=True lifts runners-up while keeping raw_priors untouched
    node = MCTSNode(state=state, ply=0, is_expanded=True, has_nn_priors=True)
    node.raw_priors = dict(peaked_p)
    node.priors = dict(peaked_p)
    add_dirichlet_noise(node, eps=0.0, use_entropy_temp=True, rng=np.random.default_rng(0))
    assert node.raw_priors == peaked_p
    assert node.priors[m0] < peaked_p[m0]
    assert node.priors[m1] > peaked_p[m1]
    assert node.is_noisy_root is True

    # 3. prune_policy_visits pads non-optimal Q(a) with raw PUCT bonus (total N=70, sqrt(70)=8.3666):
    #    - m0: anchor (N=40, P_raw=0.70, Q=+0.50) -> keeps 40
    #    - m1: higher-Q discovery (N=5, P_raw=0.01, Q=+0.90) -> keeps 5
    #    - m2: plausible runner-up (N=10, P_raw=0.20, Q=+0.20):
    #          Q_pad = 0.20 + 1.5 * 0.20 * sqrt(70) / 11 = 0.4282, gap = 0.0718 -> F > 10 -> keeps ALL 10
    #    - m3: partial-prune move (N=10, P_raw=0.08, Q=+0.05):
    #          Q_pad = 0.05 + 1.5 * 0.08 * sqrt(70) / 11 = 0.1413, gap = 0.3587
    #          F = 1.5 * 0.08 * sqrt(70) / 0.3587 = 2.799 -> floor(F) = 2
    #    - m4: clear blunder (N=5, P_raw=0.01, Q=-0.40) -> F < 1 -> pruned completely (0)
    gamma = 0.99
    root = MCTSNode(state=state, ply=0, is_expanded=True, has_nn_priors=True)
    root.raw_priors = {m0: 0.70, m1: 0.01, m2: 0.20, m3: 0.08, m4: 0.01}
    root.priors = dict(root.raw_priors)

    def _mk_child(mv: Move, visits: int, q_from_parent: float) -> MCTSNode:
        ch = MCTSNode(state=state.make_move(mv), ply=1, is_expanded=True)
        ch.visit_count = visits
        ch.value_sum = (-q_from_parent / gamma) * visits
        return ch

    root.children = {
        m0: _mk_child(m0, 40, 0.50),
        m1: _mk_child(m1, 5, 0.90),
        m2: _mk_child(m2, 10, 0.20),
        m3: _mk_child(m3, 10, 0.05),
        m4: _mk_child(m4, 5, -0.40),
    }

    sqrt_n = math.sqrt(70)
    q_pad_m3 = 0.05 + 1.5 * 0.08 * sqrt_n / 11.0
    expected_m3 = math.floor(1.5 * 0.08 * sqrt_n / (0.50 - q_pad_m3))
    assert expected_m3 == 2

    pruned = prune_policy_visits(root, c_puct=1.5, gamma=gamma)
    assert pruned[m0] == pytest.approx(40.0)
    assert pruned[m1] == pytest.approx(5.0)
    assert pruned[m2] == pytest.approx(10.0)
    assert pruned[m3] == pytest.approx(float(expected_m3))
    assert m4 not in pruned

    # select_action(..., prune_target=True) reflects pruned target distribution exactly (total = 57)
    _, pi = select_action(root, temperature=0.0, prune_target=True, c_puct=1.5, gamma=gamma)
    assert pi[move_to_canonical_action(m0, state.player)] == pytest.approx(40.0 / 57.0)
    assert pi[move_to_canonical_action(m1, state.player)] == pytest.approx(5.0 / 57.0)
    assert pi[move_to_canonical_action(m2, state.player)] == pytest.approx(10.0 / 57.0)
    assert pi[move_to_canonical_action(m3, state.player)] == pytest.approx(2.0 / 57.0)
    assert pi[move_to_canonical_action(m4, state.player)] == pytest.approx(0.0)


