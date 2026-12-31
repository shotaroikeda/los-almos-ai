# Los Alamos AlphaZero

A `6×6` Los Alamos Chess engine, AlphaZero re-implementation (branching PUCT MCTS + bidirectional decoder-only Transformer with per-head `36×36` positional bias), and local Web UI following `https://github.com/aeubanks/fairy` (`presets::los_alamos`).

See **[ARCHITECTURE_AND_TRAINING.md](ARCHITECTURE_AND_TRAINING.md)** for full details on the network architecture, loss metrics, MCTS design, and 10-minute MPS training benchmarks (including the `36×36` positional bias vs. 2D RoPE comparison).

- Mandatory queen promotion (exact `740`-action canonical geometric policy space)
- Pseudo-legal moves / King-capture victory (no classic stalemate draws)
- `King vs. King` stalemate draw (plus 2-fold repetition and 200-ply move-limit draws)
- Deduplicated logging of any rare 0-pseudo-legal-move positions to `data/flagged_states.jsonl`
- Pure **`10 × 6 × 6`** canonical input planes (`5` friendly `{K, Q, R, N, P}` + `5` opponent `{k, q, r, n, p}`, zero history/metadata planes)

## Setup (`uv`)

Python `3.12` is pinned via `.python-version`. On Apple Silicon Macs, `torch` installs with the Metal Performance Shaders (**MPS**) GPU backend built in.

```bash
uv sync
```

## Usage

```bash
# Run the test suite (includes end-to-end MPS test on Apple Silicon)
uv run pytest -v

# Train with AlphaZero self-play on Apple Silicon MPS
uv run los-alamos train --device mps --iterations 10 --games-per-iter 16 --sims 80 --preset fast

# Pit two checkpoints against each other in the arena
uv run los-alamos arena checkpoints/iter_002.pt checkpoints/best.pt --games 10 --sims 60

# Start the interactive play & training Web UI at http://127.0.0.1:8000
uv run los-alamos serve --port 8000
```

`--device auto` (the default) automatically selects `mps` on Apple Silicon Macs, `cuda` when available, or `cpu` otherwise. Checkpoints are saved with CPU-portable tensors so they can be loaded on any device.

## Static GitHub Pages Site (`site/`)

A zero-backend static web build lives in `site/` so anyone can play against the best `v5` checkpoint directly in the browser (Web Worker + inline WebAssembly `f32x4` SIMD `sgemm` kernel, no CDN or `COOP`/`COEP` headers required) and download the model weights with exact sizes shown:

- **Browser weights (`LAZ1` fp16):** `site/models/los_alamos_v5_ep1133_fp16.bin` (`10.6 MB`, cached in the browser after first load)
- **PyTorch checkpoint (weights-only):** `site/models/los_alamos_v5_ep1133.pt` (`21.2 MB`, strips `AdamW` optimizer state)

```bash
# Re-export site/ from a checkpoint directory
uv run python scripts/export_static_site.py --checkpoint-dir checkpoints_v5_tau_pad --checkpoint-name iter_1133_26h.pt --model-tag v5 --out-dir site

# Preview locally (Web Workers require http:// rather than file://)
python3 -m http.server 8090 --directory site

# Verify Python <-> Node.js/WASM parity
uv run pytest tests/test_static_site_export.py -v -s
```

To publish on GitHub Pages, commit `site/` and configure **Settings → Pages** to serve from the `site/` folder (or deploy `site/` via GitHub Actions). `site/.nojekyll` is already included and all asset URLs are relative, so it works at both root domains and `/<repo>/` subpaths.
