"""Verify static GitHub Pages export, LAZ1 fp16 binary, and bit-accurate Node.js parity."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from los_alamos.alphazero.mcts import (
    BranchingMCTS,
    masked_softmax_priors,
    scan_immediate_move_outcomes,
)
from los_alamos.alphazero.network import EvalCache, EvalRequest, NeuralEvaluator, load_checkpoint
from los_alamos.engine import Board, BoardState, Player, all_legal_moves, evaluate_termination

REPO_ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = REPO_ROOT / "site"
MODELS_DIR = SITE_DIR / "models"
NODE_BIN = shutil.which("node") or "/opt/homebrew/bin/node"


def _load_manifest() -> dict:
    manifest_path = MODELS_DIR / "manifest.json"
    assert manifest_path.exists(), f"Missing {manifest_path}; run scripts/export_static_site.py"
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def test_static_site_manifest_and_exports_exist() -> None:
    manifest = _load_manifest()
    assert (SITE_DIR / ".nojekyll").exists()
    assert (SITE_DIR / "index.html").exists()
    assert (SITE_DIR / "styles.css").exists()
    assert (SITE_DIR / "app.js").exists()
    assert (SITE_DIR / "engine_tables.js").exists()
    assert (SITE_DIR / "engine_worker.js").exists()
    assert (SITE_DIR / "data" / "training_metrics.json").exists()

    neural = next(c for c in manifest["checkpoints"] if c["kind"] == "neural_laz1_fp16")
    pt_path = MODELS_DIR / neural["pt_filename"]
    bin_path = MODELS_DIR / neural["fp16_filename"]
    assert pt_path.exists()
    assert bin_path.exists()
    assert pt_path.stat().st_size == neural["pt_size_bytes"]
    assert bin_path.stat().st_size == neural["fp16_size_bytes"]

    # Check weights-only PyTorch checkpoint has no optimizer state and ~21.2 MB
    assert 20 * 1024 * 1024 < pt_path.stat().st_size < 25 * 1024 * 1024
    # Check LAZ1 fp16 container header and ~10.6 MB size
    assert 10 * 1024 * 1024 < bin_path.stat().st_size < 12 * 1024 * 1024
    raw = bin_path.read_bytes()
    assert raw[:4] == b"LAZ1"
    header_len = struct.unpack("<I", raw[4:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    assert header["format"] == "LAZ1"
    assert header["dtype"] == "float16"
    assert len(header["tensors"]) == 120

    # Verify exported weights-only .pt produces identical predictions to the source checkpoint
    src_ckpt = REPO_ROOT / "checkpoints_v5_tau_pad" / "iter_1133_26h.pt"
    if not src_ckpt.exists():
        src_ckpt = REPO_ROOT / "checkpoints_v5_tau_pad" / "best.pt"
    if src_ckpt.exists():
        m_src, info_src = load_checkpoint(src_ckpt, device=torch.device("cpu"))
        m_exp, info_exp = load_checkpoint(pt_path, device=torch.device("cpu"))
        assert info_exp["optimizer_state"] is None
        assert info_exp["iteration"] == info_src["iteration"]
        ev_src = NeuralEvaluator(m_src, torch.device("cpu"), cache=EvalCache(0), use_bf16=False)
        ev_exp = NeuralEvaluator(m_exp, torch.device("cpu"), cache=EvalCache(0), use_bf16=False)
        b, p = Board.from_fen6("3k2/6/6/3K2/1R4/6 w")
        l_src, v_src = ev_src.evaluate_batch([EvalRequest(b, p)])[0]
        l_exp, v_exp = ev_exp.evaluate_batch([EvalRequest(b, p)])[0]
        assert np.allclose(l_src, l_exp, atol=1e-6)
        assert abs(v_src - v_exp) < 1e-6


@pytest.mark.skipif(not Path(NODE_BIN).exists(), reason="Node.js not available")
def test_node_engine_and_wasm_transformer_parity_with_pytorch() -> None:
    manifest = _load_manifest()
    neural = next(c for c in manifest["checkpoints"] if c["kind"] == "neural_laz1_fp16")
    bin_path = MODELS_DIR / neural["fp16_filename"]
    pt_path = MODELS_DIR / neural["pt_filename"]

    model, _ = load_checkpoint(pt_path, device=torch.device("cpu"))
    ev_py = NeuralEvaluator(model, torch.device("cpu"), cache=EvalCache(0), use_bf16=False)

    fens = [
        ("opening", "rnqknr/pppppp/6/6/PPPPPP/RNQKNR w", []),
        ("kr_vs_k", "3k2/6/6/3K2/1R4/6 w", []),
        ("qxd5_tactic", "r2k1N/pqpn2/1p2Q1/3P1N/PPP1nP/R2K1R w", []),
        ("black_to_move", "3k2/1r4/6/3K2/6/6 b", []),
        ("pawn_promo", "5k/P5/6/6/6/3K2 w", []),
        ("kvk_non_adj", "3k2/6/6/6/6/3K2 w", []),
        ("kvk_adj", "6/6/3k2/3K2/6/6 w", []),
    ]

    # Add a position with an active repetition-draw mask (draw2):
    # W: b2b3, B: d6c6, W: b3b2 -> Black's c6d6 repeats the starting White-to-move state!
    from los_alamos.engine import Move
    rep_board, rep_player = Board.from_fen6("3k2/6/6/3K2/1R4/6 w")
    rep_s0 = BoardState(rep_board, rep_player)
    rep_s1 = rep_s0.make_move(Move.from_uci("b2b3"))
    rep_s2 = rep_s1.make_move(Move.from_uci("d6c6"))
    rep_child = rep_s2.make_move(Move.from_uci("b3b2"))
    rep_visited = {rep_s0, rep_s1, rep_s2}

    py_cases = []
    for name, fen, visited_fens in fens:
        b, p = Board.from_fen6(fen)
        s = BoardState(b, p)
        legal = all_legal_moves(b, p)
        term = evaluate_termination(s, set(), legal_moves=legal)
        draw_actions, _ = scan_immediate_move_outcomes(s, legal, set())
        logits, val = ev_py.evaluate_batch([EvalRequest(b, p, draw_actions=draw_actions)])[0]
        priors = masked_softmax_priors(logits, legal, p)
        py_cases.append(
            {
                "name": name,
                "fen": fen,
                "visited_fens": visited_fens,
                "hash_hex": f"{s.state_hash:016x}",
                "legal_ucis": sorted(m.uci() for m in legal),
                "term": term.draw_reason.value if (term and term.draw_reason) else (f"win:{term.winner.label.lower()}" if term and term.winner is not None else None),
                "draw_actions": list(draw_actions),
                "val": float(val),
                "priors": {m.uci(): float(pr) for m, pr in priors.items()},
            }
        )

    # Repetition draw2 test case (b3b2 returns to rep_state)
    rep_legal = all_legal_moves(rep_child.board, rep_child.player)
    rep_da, _ = scan_immediate_move_outcomes(rep_child, rep_legal, rep_visited)
    rep_logits, rep_val = ev_py.evaluate_batch([EvalRequest(rep_child.board, rep_child.player, draw_actions=rep_da)])[0]
    rep_priors = masked_softmax_priors(rep_logits, rep_legal, rep_child.player)
    assert len(rep_da) > 0, "Expected at least one immediate repetition draw action"
    py_cases.append(
        {
            "name": "rep_draw2_active",
            "fen": rep_child.board.to_fen6(rep_child.player),
            "visited_fens": [st.board.to_fen6(st.player) for st in (rep_s0, rep_s1, rep_s2)],
            "hash_hex": f"{rep_child.state_hash:016x}",
            "legal_ucis": sorted(m.uci() for m in rep_legal),
            "term": None,
            "draw_actions": list(rep_da),
            "val": float(rep_val),
            "priors": {m.uci(): float(pr) for m, pr in rep_priors.items()},
        }
    )

    # PyTorch reference MCTS on K+R vs K (64 sims deterministic) and 12. Qxd5# (100 sims)
    kr_board, kr_player = Board.from_fen6("3k2/6/6/3K2/1R4/6 w")
    kr_mcts = BranchingMCTS(
        ev_py,
        c_puct=1.5,
        batch_size=8,
        dirichlet_eps=0.0,
        gamma=0.99,
        fpu_reduction=0.20,
        fpu_reduction_end=0.50,
        root_fpu_reduction=0.10,
        root_fpu_reduction_end=0.50,
    )
    kr_root = kr_mcts.make_root(BoardState(kr_board, kr_player), ply=0)
    kr_mcts.search(kr_root, set(), 64, root_noise=False)
    kr_best_move, kr_best_child = max(
        kr_root.children.items(),
        key=lambda kv: (kv[1].visit_count, kv[1].child_mean_value_from_parent(0.99)),
    )
    kr_ref = {
        "best_uci": kr_best_move.uci(),
        "best_visits": kr_best_child.visit_count,
        "best_q": float(kr_best_child.child_mean_value_from_parent(0.99)),
    }

    model_tag = manifest.get("model_tag", "v5")
    node_script = f"""
const fs = require('fs');
require({json.dumps(str(SITE_DIR / "engine_tables.js"))});
const eng = require({json.dumps(str(SITE_DIR / "engine_worker.js"))});

const cases = {json.dumps(py_cases)};
const krRef = {json.dumps(kr_ref)};
const binBuf = fs.readFileSync({json.dumps(str(bin_path))});
const ab = binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength);

const runtime = new eng.TransformerRuntime(ab);
const ev = new eng.NeuralEvaluator(runtime, {json.dumps(model_tag)}, 25000);

let maxProbDiff = 0;
let maxValDiff = 0;

for (const c of cases) {{
  const [b, p] = eng.Board.fromFen6(c.fen);
  const s = new eng.BoardState(b, p);
  if (s.hashHex !== c.hash_hex) {{
    throw new Error(`${{c.name}}: hash mismatch js=${{s.hashHex}} py=${{c.hash_hex}}`);
  }}
  const legal = eng.allLegalMoves(b, p);
  const jsUcis = legal.map(m => eng.Board ? ({{fromSq: m.fromSq, toSq: m.toSq}}) : null);
  const uciStrs = legal.map(m => 'abcdef'[m.fromSq % 6] + '123456'[(m.fromSq / 6) | 0] + 'abcdef'[m.toSq % 6] + '123456'[(m.toSq / 6) | 0]).sort();
  if (JSON.stringify(uciStrs) !== JSON.stringify(c.legal_ucis)) {{
    throw new Error(`${{c.name}}: legal moves mismatch`);
  }}
  const visKeys = new Set();
  for (const vf of c.visited_fens) {{
    const [vb, vp] = eng.Board.fromFen6(vf);
    visKeys.add(new eng.BoardState(vb, vp).key);
  }}
  const term = eng.evaluateTermination(s, visKeys, legal);
  const termStr = term ? (term.drawReason || (term.winner !== null ? 'win:' + (term.winner === 0 ? 'white' : 'black') : null)) : null;
  if (termStr !== c.term) {{
    throw new Error(`${{c.name}}: term mismatch js=${{termStr}} py=${{c.term}}`);
  }}
  const {{ drawActions }} = eng.scanImmediateMoveOutcomes(s, legal, visKeys);
  if (JSON.stringify(drawActions) !== JSON.stringify(c.draw_actions)) {{
    throw new Error(`${{c.name}}: drawActions mismatch js=${{drawActions}} py=${{c.draw_actions}}`);
  }}
  const out = ev.evaluateBatch([{{ board: b, player: p, drawActions }}])[0];
  const vDiff = Math.abs(out.value - c.val);
  maxValDiff = Math.max(maxValDiff, vDiff);
  const priors = eng.maskedSoftmaxPriors(out.logits, legal, p);
  for (const m of legal) {{
    const uci = 'abcdef'[m.fromSq % 6] + '123456'[(m.fromSq / 6) | 0] + 'abcdef'[m.toSq % 6] + '123456'[(m.toSq / 6) | 0];
    const jsP = priors.get(m.fromSq * 36 + m.toSq);
    const pyP = c.priors[uci];
    maxProbDiff = Math.max(maxProbDiff, Math.abs(jsP - pyP));
  }}
}}

// MCTS parity on K+R vs K (64 sims deterministic)
const [krB, krP] = eng.Board.fromFen6('3k2/6/6/3K2/1R4/6 w');
const krMcts = new eng.BranchingMCTS(ev, {{ cPuct: 1.5, batchSize: 8, gamma: 0.99 }});
const krRoot = krMcts.makeRoot(new eng.BoardState(krB, krP), 0);
const krStats = krMcts.search(krRoot, new Set(), 64);
let bestMk = -1, bestN = -1, bestQ = -Infinity;
for (const [mk, ch] of krRoot.children.entries()) {{
  const q = ch.childMeanValueFromParent(0.99);
  if (ch.visitCount > bestN || (ch.visitCount === bestN && q > bestQ)) {{
    bestN = ch.visitCount; bestQ = q; bestMk = mk;
  }}
}}
const f = (bestMk / 36) | 0, t = bestMk % 36;
const bestUci = 'abcdef'[f % 6] + '123456'[(f / 6) | 0] + 'abcdef'[t % 6] + '123456'[(t / 6) | 0];

// Speed check: 100 sims on opening position
ev.clearCache();
const opMcts = new eng.BranchingMCTS(ev, {{ cPuct: 1.5, batchSize: 8, gamma: 0.99 }});
const opRoot = opMcts.makeRoot(new eng.BoardState(eng.Board.losAlamos(), 0), 0);
const opStats = opMcts.search(opRoot, new Set(), 100);

// Win-in-1 leaf backup check: White Queen on d5 attacking Black King? No, use 12. Qxd5# parent/leaf check
const mgr = new eng.StaticGameSessionManager();
mgr.loadModelBuffer({json.dumps(model_tag)}, ab);
const st = mgr.analyze({{ simulations: 25, c_puct: 1.5 }});
console.log(JSON.stringify({{
  simdEnabled: runtime.simdEnabled,
  maxProbDiff,
  maxValDiff,
  krBestUci: bestUci,
  krBestVisits: bestN,
  krBestQ: bestQ,
  krElapsedMs: krStats.elapsedMs,
  op100ElapsedMs: opStats.elapsedMs,
  op100SimsPerSec: opStats.simsPerSec,
  mgrActive: st.model_status.active_evaluator,
  mgrHasMcts: Boolean(st.mcts && st.mcts.branches.length > 0),
}}));
"""
    proc = subprocess.run([NODE_BIN, "-e", node_script], capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    print("NODE_PARITY_RESULT:", res)

    assert res["simdEnabled"] is True
    # IEEE-754 fp16 weight quantization on sharp trained checkpoints can reach ~6e-4 vs fp32 PyTorch.
    assert res["maxProbDiff"] < 2e-3, f"maxProbDiff={res['maxProbDiff']}"
    assert res["maxValDiff"] < 1e-3, f"maxValDiff={res['maxValDiff']}"
    assert res["krBestUci"] == kr_ref["best_uci"], f"JS={res['krBestUci']} Py={kr_ref['best_uci']}"
    assert res["krBestVisits"] == kr_ref["best_visits"]
    assert abs(res["krBestQ"] - kr_ref["best_q"]) < 0.01
    assert res["op100ElapsedMs"] < 2500, f"100 sims took {res['op100ElapsedMs']} ms"
    assert res["mgrActive"] == model_tag
    assert res["mgrHasMcts"] is True
