# Los Alamos AlphaZero — Architecture & Training Guide

This document details the rules representation, neural network architecture (`LosAlamosTransformerNet`), branching PUCT Monte-Carlo Tree Search, single-network AlphaZero training loop, empirical 10-minute Apple Silicon MPS training results (including a controlled head-to-head comparison against 2D RoPE), and how to debug predictions in the Web UI.

---

## 1. Game Rules & Compact Domain Spaces

The rules engine ([los_alamos/engine/](los_alamos/engine/)) follows `https://github.com/aeubanks/fairy` (`presets::los_alamos`) with two user-specified overrides:

| Property | Specification |
| :--- | :--- |
| **Board** | `6 × 6` (`a1`–`f6`, 36 squares); initial position `rnqknr/pppppp/6/6/PPPPPP/RNQKNR w` |
| **Missing Rules** | No bishops, no castling, no double pawn push, no en passant |
| **Promotion** | **Mandatory Queen promotion** on rank 6 (White) or rank 1 (Black) |
| **Legality** | **Pseudo-legal moves** — moving into check or leaving your King attacked is legal |
| **Victory** | Capturing the opponent's King immediately ends the game (`+1` capturer / `-1` captured); classic stalemates become forced moves rather than draws |
| **Draws (`0.0`)** | 2-fold state repetition along the active game path and `200`-turn move limit (matching `fairy`), plus non-adjacent `King vs. King` draw (single training shortcut — if the two Kings are adjacent, play continues so the side to move can capture the opposing King) |
| **0 Pseudo-Legal Moves** | Rare self-entombment edge case: deduplicated JSONL log written to `data/flagged_states.jsonl` for manual review, episode ends as `0.0` |
| **State Tensor** | `[B, 10, 6, 6]` `uint8`: planes `0..4` friendly `K, Q, R, N, P`; `5..9` opponent `K, Q, R, N, P` (vertically flipped and color-swapped for Black) |
| **Action Space** | Exact `740` canonical geometric `(from_sq, to_sq)` moves: `360` orthogonal + `220` diagonal + `160` knight ([action_space.py](los_alamos/engine/action_space.py)) |

---

## 2. Network Architecture (`LosAlamosTransformerNet`)

Implemented in [los_alamos/alphazero/network.py](los_alamos/alphazero/network.py) as a **pre-RMSNorm Bidirectional Decoder-Only Transformer** with a learnable **per-head `36 × 36` positional bias table**.

```mermaid
flowchart TD
    In["Input Board Tensor [B, 10, 6, 6]"] --> Tok["Flatten 6x6 -> 36 Square Tokens [B, 36, 10]"]
    Tok --> Proj["Linear(10, d_model) + pos_emb [1, 36, d_model]"]
    Proj --> B1["Block 1..L: RMSNorm -> Bidirectional Self-Attn (+ per-head 36x36 pos_bias) -> Residual -> RMSNorm -> FFN (default: 2-matrix relu2) -> Residual"]
    B1 --> FN["final_norm: RMSNorm(d_model)"]
    FN --> PF["policy_from: Linear(d_model, policy_dim)"]
    FN --> PT["policy_to: Linear(d_model, policy_dim)"]
    PF --> Bilin["Bilinear Grid Logits [B, 36, 36] / sqrt(policy_dim)"]
    PT --> Bilin
    Bilin --> Gather["index_select(740 geometric pairs) + action_bias -> Policy Logits [B, 740]"]
    FN --> VS["value_sq_proj: Linear(d_model, 32) -> Act [B, 36, 32]"]
    VS --> VF["Flatten [B, 1152] -> Linear(1152, 128) -> Act -> Linear(128, 3)"]
    VF --> WDL["WDL Logits [Loss, Draw, Win] -> V = P(Win) - P(Loss) in [-1, 1]"]
```

### Key Architectural Choices

1. **Tokenization**:
   * External input stays **`[B, 10, 6, 6]`**.
   * `x.permute(0, 2, 3, 1).reshape(B, 36, 10)` produces one token per square `sq = y * 6 + x`.
   * Projected via `nn.Linear(10, d_model)` plus a learned absolute embedding `pos_emb` of shape `(1, 36, d_model)` (`normal_(0, 0.02)`).
2. **Bidirectional Self-Attention with Per-Head `36 × 36` Positional Bias Table**:
   * No causal mask or dummy all-zeros mask—full all-to-all bidirectional attention runs directly across all 36 squares.
   * Each layer owns a learnable parameter `pos_bias` of shape **`(1, num_heads, 36, 36)`** (`N(0, 0.02^2)`-initialized):
     $$\text{logits}_{b,h,i,j} = \frac{Q_{b,h,i} \cdot K_{b,h,j}}{\sqrt{d_{\text{head}}}} + B_{h,i,j}$$
     where $B_{h,i,j}$ is the learned bias between source square $i$ and target square $j$ for head $h$.
   * **Why `36 × 36` positional bias beats 2D RoPE on `6 × 6` chess**: Continuous rotational frequencies struggle to isolate discrete chess geometry (ranks, files, diagonals, knight offsets, promotion ranks, and edge squares). A direct pairwise table lets individual attention heads specialize immediately on knight-jump graphs, orthogonal/diagonal rays, and king-proximity rings—at only `5,184` parameters per layer (`4 × 36 × 36`).
3. **Feed-Forward & Normalization**:
   * Pre-norm pure-`float32` **`RMSNorm(d_model, eps=1e-5)`**.
   * Configurable `FeedForward` block (`--activation`: `relu2` [default], `swiglu`, `silu`, `gelu`, `relu`, all `bias=False`):
     * `swiglu`: 3-matrix gated FFN (`down(SiLU(gate(x)) * up(x))`).
     * `relu2` / `silu` / `gelu` / `relu`: 2-matrix FFN (`down(act(up(x)))`, **-33.3% FFN FLOPs & params**).
     * Value-head MLP keeps `F.relu` when `activation == "relu2"` so activations are never double-squared outside a pre-RMSNorm residual block.
4. **Spatial Heads**:
   * **Bilinear Query-Key Policy Head**: Evaluates candidate moves in three stages:
     1. Compute the full `36 × 36` `(from_sq -> to_sq)` decision matrix: `(q_from @ k_to.T) / sqrt(policy_dim)`.
     2. `index_select` the `740` geometrically reachable square pairs via precomputed `action_flat_indices` and add learnable `action_bias` (`[740]`).
     3. Mask out illegal moves for the current board position (`-1e9` prior to `softmax`), producing probabilities over only the `~15–20` playable moves.
   * **Per-Square Bottleneck + Flatten 3-Way WDL Value Head**: Projects each square independently (`Linear(d_model, 32) -> Act`), flattens to `[B, 1152]` so every square keeps its own coordinate slot (no convex softmax pooling!), then maps `Linear(1152, 128) -> Act -> Linear(128, 3)` (`[Loss, Draw, Win]` logits). Exposes exact expected value $V(s) = P(\text{Win}) - P(\text{Loss}) \in [-1, 1]$ to MCTS and the Web UI while eliminating `tanh` saturation and distinguishing `50/50` tactical fights from dead `K vs K` / repetition draws.

### Presets, Parameters & Forward FLOPs

| Preset | Layers | `d_model` | Heads | `ffn_dim` | `policy_dim` | `relu2` Params (default) | `relu2` MFLOP/pos | `swiglu` Params | `swiglu` MFLOP/pos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tiny` | `4` | `64` | `4` | `192` | `32` | `343,111` | `13.99` | `392,263` | `17.53` |
| `fast` | `4` | `128` | `4` | `384` | `64` | `852,615` | `51.87` | `1,049,223` | `66.02` |
| `standard` | `6` | `192` | `6` | `512` | `64` | `2,302,151` | `157.42` | `2,891,975` | `199.89` |
| `medium` *(default)* | `8` | `256` | `8` | `768` | `64` | **`5,532,039`** | **`391.70`** | `7,104,903` | `504.95` |
| `large` | `8` | `384` | `8` | `1152` | `96` | `12,138,951` | `872.29` | `15,677,895` | `1,127.09` |

Each layer's `pos_bias` `(1, num_heads, 36, 36)` is initialized with **`N(0, 0.02^2)`** noise to break head symmetry gently alongside unit-variance $Q K^\top / \sqrt{d_{\text{head}}}$. All linear layers use **scaled Pre-Norm Xavier initialization** (`config.init = "xavier"`):
* Internal projections (`q_proj`, `k_proj`, `v_proj`, `up_proj`, `gate_proj`, `value_sq_proj`, `value_fc1`): `xavier_uniform_(gain=1.0)`, zero bias.
* Input stem (`input_proj.weight` and `pos_emb`): `N(0, 0.5^2)` to compensate for sparse 1-of-10 one-hot board tokens and keep Layer-0 entry RMS $\mathcal{O}(1)$.
* Pre-Norm residual output projections (`attn.o_proj`, `ffn.down_proj`): `xavier_uniform_(gain = 1 / sqrt(2L))` so residual stream variance and per-layer gradients stay flat across depth.
* Readout projections: `policy_from` / `policy_to` at `gain = 0.25` and `value_fc2` at `gain = 0.05` so Epoch-0 MCTS starts unbiased ($V \approx 0$, near-uniform priors) without starving gradients.

`RMSNorm` variance reduction and attention `softmax` execute in `fp32` while all `Q/K/V/O`, FFN, and spatial WDL value-head GEMMs execute in **`bf16`** on MPS.

Checkpoints are serialized with CPU-detached tensors (`config.arch = "transformer"`, `config.pos_encoding = "bias_36x36"`, `config.value_head = "spatial_wdl"`, `config.init = "xavier"`, `config.activation = ...`) for portability across `mps`, `cpu`, and `cuda`.

### Is `SwiGLU` Preferred Over Standard `Swish` / Cheaper Activations? (Empirical Ablation)

To test whether `SwiGLU`'s extra 3rd matrix pays for itself on `6 × 6` Los Alamos Chess, we ran [scripts/benchmark_activations.py](scripts/benchmark_activations.py) on Apple M4 MPS (`bf16`) comparing `swiglu` (3-matrix, `ffn = 3d`), `swiglu_2d` (FLOP-matched 3-matrix, `ffn = 2d`), and four 2-matrix FFNs (`silu` [Swish], `gelu`, `relu2` [Squared ReLU], `relu`). Full results are saved in `checkpoints/activation_benchmark.json`.

**1. Synchronized M4 MPS `bf16` Hardware Throughput (`medium`: `8L, d256`)**

| Variant | `ffn_dim` | Params | MFLOP/pos | Inf `B=128` ms (`pos/s`) | Trn `B=128` ms (`pos/s`) | NaN/Inf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `swiglu` | `768` | `7,104,903` | `504.95` | `42.73 ms` (`2,996`) | `143.68 ms` (`891`) | no |
| `swiglu_2d` | `512` | `5,532,039` | `391.70` | `36.18 ms` (`3,538`) | `123.51 ms` (`1,036`) | no |
| `silu` *(Swish)* | `768` | `5,532,039` | `391.70` | **`35.94 ms` (`3,562`)** | **`117.34 ms` (`1,091`)** | no |
| `gelu` | `768` | `5,532,039` | `391.70` | `36.31 ms` (`3,526`) | `118.27 ms` (`1,082`) | no |
| `relu2` *(default)* | `768` | `5,532,039` | `391.70` | `36.85 ms` (`3,474`) | `137.09 ms` (`934`) | no |
| `relu` | `768` | `5,532,039` | `391.70` | `36.13 ms` (`3,542`) | `117.76 ms` (`1,087`) | no |

*(Hardware note: on MPS, `F.relu(x).square()` lacks a fused backward Metal kernel, so `relu2` training steps are ~`16%` slower than `silu`/`gelu`/`relu` at equal FLOPs—still faster than `swiglu`—while self-play `bf16` inference is **`+16.0%` faster** than `swiglu`.)*

**2. Seed-Matched (`seed=42`) End-to-End AlphaZero WDL Ablation (`fast`, `65s` each, `32` concurrent games)**

Equal-epoch comparison (Epoch 7 — quality per step & per FLOP):

| Variant | MFLOP/pos | `p_loss` | `fresh_p` | `top1%` | `fresh_top1%` | `v_wdl` | `fresh_wdl` | `v_mse` | `wdl_acc%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `swiglu` | `66.02` | `2.5743` | `2.5477` | `21.3%` | `29.8%` | `0.8867` | `1.3608` | `0.6307` | `57.2%` |
| `swiglu_2d` | `51.87` | `2.5593` | **`2.3655`** | `22.7%` | `39.8%` | `0.6797` | **`0.9379`** | `0.5141` | `69.0%` |
| `silu` *(Swish)* | `51.87` | `2.5512` | `2.4823` | `22.9%` | `21.4%` | `1.0654` | `1.1971` | `0.7239` | `39.4%` |
| `gelu` | `51.87` | `2.6137` | `2.4957` | `24.9%` | `22.6%` | **`0.4755`** | `1.3552` | `0.3847` | **`79.2%`** |
| **`relu2`** | **`51.87`** | **`2.4900`** | `2.4739` | **`36.8%`** | **`44.2%`** | `0.6594` | `1.0228` | **`0.3807`** | `69.8%` |
| `relu` | `51.87` | `2.5679` | `2.4969` | `23.5%` | `34.2%` | `0.7100` | `1.2734` | `0.4465` | `67.9%` |

Equal-wall-clock (~`65s`) & **last-3-epoch out-of-sample (`fresh_*`) averages**:

| Variant | Epochs | Games | Avg Plies | `pos/s` | `fresh_top1%` | `fresh_wdl` | `fresh_mse` | `fresh_wdl_acc%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `swiglu` | `8` | `256` | `25.2` | `3,565` | `29.7%` | `1.224` | `0.634` | `42.0%` |
| `swiglu_2d` | `9` | `288` | `21.7` | `3,952` | `33.6%` | `1.236` | `0.577` | `49.5%` |
| `silu` *(Swish)* | `8` | `256` | `26.5` | **`4,077`** | `20.0%` | `1.144` | `0.563` | `32.6%` |
| `gelu` | `8` | `256` | `23.6` | `3,849` | `19.6%` | `1.616` | `0.924` | `41.6%` |
| **`relu2`** | `7` | `224` | **`28.2`** | `3,982` | **`42.1%`** | **`1.057`** | **`0.496`** | **`50.7%`** |
| `relu` | `8` | `256` | `27.0` | `3,854` | `26.4%` | `1.286` | `0.653` | `44.1%` |

**Takeaway** (single-seed, `65s` `fast` ablation):
* **No — full 3-matrix `SwiGLU` is not worth its `+22.4%` FLOPs on Los Alamos Chess.** Even FLOP-matched `swiglu_2d` beat it on both speed and accuracy.
* **`relu2` (Squared ReLU)** swept **all four out-of-sample generalization metrics** (`fresh_top1 = 42.1%`, `fresh_wdl = 1.057`, `fresh_mse = 0.496`, `fresh_wdl_acc = 50.7%`) and produced the longest, most balanced self-play games (`28.2` plies, `82W/81B/61D`), with zero NaNs and **`22.4%` fewer FLOPs** than `swiglu`. It is now the default activation.
* Plain 2-matrix `silu` (Swish) is the fastest raw hardware kernel (`3,562 pos/s` inf, `1,091 pos/s` trn on `medium`), but trailed significantly in WDL accuracy (`32.6%` fresh) and spiked early (`fresh_wdl = 4.83` at ep 2; `relu` similarly spiked to `8.49`). `gelu` fit the replay buffer aggressively (`79.2%` train WDL acc) but overfit out-of-sample (`fresh_wdl = 1.616`).

**3. `N(0, 0.02)` vs. Scaled Xavier Initialization (`fast`, `seed=42`, `65s` each — Last-3-Epoch Averages)**

Replacing hardcoded `N(0, 0.02^2)` weights (which starved `Q·K^T`, `SwiGLU`, and `ReLU²` products by `10×–25×`) with scaled Pre-Norm Xavier dramatically accelerated **every single activation** (saved in `checkpoints/activation_benchmark_xavier.json`):

| Variant | Init | Avg Plies | `top1%` | `fresh_top1%` | `p_loss` | `fresh_p` | `wdl_acc%` | `fresh_wdl` | `fresh_mse` | `fresh_wdl_acc%` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `swiglu` | `N(0,0.02)` | `25.2` | `21.0%` | `29.7%` | `2.573` | `2.537` | `57.8%` | `1.224` | `0.634` | `42.0%` |
| `swiglu` | **Xavier** | `27.7` | `48.6%` | `36.9%` | `2.250` | `2.325` | `85.6%` | `2.039` | `0.737` | `45.0%` |
| `swiglu_2d` | `N(0,0.02)` | `21.7` | `24.5%` | `33.6%` | `2.551` | `2.444` | `69.4%` | `1.236` | `0.577` | `49.5%` |
| `swiglu_2d` | **Xavier** | `29.1` | **`54.0%`** | `41.5%` | **`2.240`** | `2.338` | **`86.0%`** | `1.925` | `0.728` | `44.4%` |
| `silu` | `N(0,0.02)` | `26.5` | `22.2%` | `20.0%` | `2.558` | `2.547` | `40.9%` | `1.144` | `0.563` | `32.6%` |
| `silu` | **Xavier** | `24.7` | `43.8%` | `45.5%` | `2.278` | **`2.148`** | `84.4%` | `1.722` | `0.665` | `46.8%` |
| `gelu` | `N(0,0.02)` | `23.6` | `25.7%` | `19.6%` | `2.609` | `2.554` | `77.6%` | `1.616` | `0.924` | `41.6%` |
| `gelu` | **Xavier** | `26.8` | `45.6%` | `44.7%` | `2.351` | `2.393` | `79.5%` | `1.879` | `0.729` | `41.6%` |
| **`relu2`** | `N(0,0.02)` | `28.2` | `35.2%` | `42.1%` | `2.495` | `2.436` | `67.9%` | `1.057` | `0.496` | `50.7%` |
| **`relu2`** | **Xavier** | **`31.4`** | `45.8%` | **`48.1%`** | `2.456` | `2.444` | `83.0%` | **`1.625`** | **`0.487`** | **`58.0%`** |
| `relu` | `N(0,0.02)` | `27.0` | `22.9%` | `26.4%` | `2.561` | `2.531` | `66.3%` | `1.286` | `0.653` | `44.1%` |
| `relu` | **Xavier** | `28.0` | `46.6%` | `44.1%` | `2.388` | `2.376` | `80.6%` | `1.858` | `0.707` | `44.6%` |

*Key insight: Xavier eliminated the early warm-up plateau across **all 6** activations (`swiglu` jumped `+27.6 pts` train top-1 and `+27.8 pts` WDL acc; `silu` jumped `+25.5 pts` fresh top-1 and hit the best `fresh_p = 2.148`). Even with every activation healthy, **`relu2`** still led all 4 out-of-sample generalization metrics (`fresh_top1 = 48.1%`, `fresh_wdl = 1.625`, `fresh_mse = 0.487`, `fresh_wdl_acc = 58.0%`) with zero NaNs and longest, most balanced self-play games (`31.4` plies, `71W/70B/83D`), so `relu2` remains the default.*

---

## 3. Branching MCTS & Single-Network AlphaZero Training

### Branching PUCT MCTS ([mcts.py](los_alamos/alphazero/mcts.py))
* **Sign convention**: Each `MCTSNode` stores `value_sum` (`W`) and `mean_value()` (`Q = W/N`) from its *own* `state.player`'s perspective. Terminal King-capture nodes store `-1.0` for the player whose King was captured; the parent scores each child branch as **`-child.mean_value()`** (so capturing the enemy King scores `+1.0`).
* **PUCT selection**:
  $$a^* = \arg\max_a \left[ Q_{\text{parent}}(s, a) + c_{\text{puct}} \cdot P(s, a) \cdot \frac{\sqrt{N_{\text{parent}}}}{1 + N(s, a)} \right]$$
* **Batched evaluation**: Virtual-loss mini-batching (`batch_size = 8`) with separate per-path `visited` sets (preventing sibling contamination) and a Zobrist-keyed `EvalCache` (`25K`–`50K` entries).
* **Self-play exploration**: Temperature $\tau = 1.0$ for `ply < 12` then $\tau = 0.0$, KataGo playout-cap randomization (`50%` full search recorded into the replay buffer, `50%` fast search at `sims // 3`), and Dirichlet root noise on full searches (detailed below).
* **Subtree reuse**: `advance_tree(root, move)` preserves already-searched deeper branches across consecutive turns.

#### Dirichlet Root Noise & Exploration
* **Purpose**: Prevents deterministic opening collapse from the fixed `RNQKNR` starting position and ensures MCTS continues probing alternative candidate moves even when the network's raw prior is confident.
* **Formula** (applied at the root node only, over the legal moves; raw priors remain stored separately as `raw_priors` for telemetry):
  $$P_{\text{noisy}}(s_{\text{root}}, a) = (1 - \varepsilon)\, P_{\text{raw}}(s_{\text{root}}, a) + \varepsilon\, \eta_a, \qquad \boldsymbol{\eta} \sim \text{Dir}(\alpha, \dots, \alpha)$$
  with $\alpha = 0.35$ and $\varepsilon = 0.25$.
* **Why $\alpha < 1$**: Following AlphaZero's inverse-branching scaling ($\alpha \approx 10 / \bar{K}$, with Los Alamos averaging $\bar{K} \approx 20\text{--}30$ legal moves vs. $\sim 35$ in chess where $\alpha = 0.3$), values of $\alpha < 1$ draw *spiky* noise vectors rather than uniform ones—concentrating most of the `25%` noise mass onto `1–2` random legal moves so PUCT gives each surprise candidate a meaningful burst of visits.
* **When active**: Only on **full-search self-play plies** (`50%` of moves). Disabled on fast-search plies (`sims // 3`), evaluation, and Web UI human play/analysis.
* **Reading `dirichlet_prior_flips`**: Measures the fraction of full-search plies where adding Dirichlet noise changed which move had the highest prior (`argmax`). Expect **`~80–90%`** early in training when $P_{\text{raw}}$ is nearly flat, falling toward **`~25–35%`** as the network sharpens and assigns clear margins to strong moves.

### Single-Network Training Loop (No Arena Gating) ([trainer.py](los_alamos/alphazero/trainer.py))
Following **AlphaZero (Silver et al., 2018)**—rather than AlphaGo Zero's 2017 gating match—there is **no Arena gating** during training:
1. Generate `games_per_iter` self-play games with the latest `self.model`.
2. Compute **out-of-sample pre-update metrics (`fresh_*`)** on the newly generated positions under `torch.inference_mode()`.
3. Append `(state_u8, policy_740, legal_mask_740, outcome_z)` to the sliding `ReplayBuffer` (`capacity = 25,000`).
4. Run `train_steps` gradient steps with **`AdamW(lr=1e-3, betas=(0.9, 0.98), weight_decay=1e-4)`** and gradient norm clipping (`1.0`).
5. Save `best.pt` (latest continuous weights) and periodic `iter_XXX.pt` snapshots.

### Masked Loss & Convergence Metrics
Illegal actions are masked to `-1e9` prior to `log_softmax`:
* **Policy Loss (`policy_loss`)**: Legal-move-masked cross-entropy $-\frac{1}{B}\sum \boldsymbol{\pi}^\top \log \hat{\mathbf{p}}_{\text{legal}}$.
* **Policy KL Error (`policy_kl`)**: $D_{\text{KL}}(\boldsymbol{\pi} \,\|\, \hat{\mathbf{p}}_{\text{legal}}) = \text{policy\_loss} - H(\boldsymbol{\pi}) \ge 0$ (`0.0` = exact distribution match).
* **Top-1 Accuracy (`policy_top1_acc`)**: Fraction of positions where $\arg\max(\text{masked logits}) == \arg\max(\boldsymbol{\pi})$.
* **Value Loss (`value_loss`)**: 3-way **WDL cross-entropy** over `{0: Loss, 1: Draw, 2: Win}` (mapped from `z ∈ {-1, 0, +1}`) in `fp32`; MCTS receives exact expected value $V = P(\text{Win}) - P(\text{Loss})$. Diagnostic `value_mse` and `value_wdl_acc` are logged alongside it.
* **Total Loss**: `policy_loss + value_loss`.

---

## 4. Empirical 10-Minute Apple Silicon MPS Results

Both architectures were trained from scratch on Apple Silicon `mps` for `600s` with identical hyperparameters: `preset=fast`, `games_per_iter=10`, `sims=56`, `train_steps=32`, `batch_size=128`, `lr=1e-3`, `buffer_capacity=25,000`.

### New `36 × 36` Positional Bias Run (`108` iters · `1,074` games · `17,226` positions · `601.6s`)

| Iterations | Policy Loss | Fresh Policy L | KL Error | Fresh KL | Top-1 Acc | Fresh Top-1 | Value Loss | Avg Plies |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1–10` | `2.5330` | `2.4776` | `0.2666` | `0.3654` | `29.3%` | `34.0%` | `0.5466` | `19.1` |
| `21–30` | `2.3643` | `2.3912` | `0.3117` | `0.3597` | `43.3%` | `39.0%` | `0.3079` | `36.3` |
| `46–55` | `2.3365` | `2.3188` | `0.2847` | `0.2896` | `44.9%` | `43.7%` | `0.2867` | `35.4` |
| `71–80` | `2.3166` | `2.3139` | `0.2791` | `0.2757` | `46.3%` | `46.6%` | `0.2909` | `32.1` |
| `91–100` | `2.3011` | `2.3052` | `0.2795` | `0.3131` | `47.1%` | `43.4%` | `0.3046` | `36.9` |
| `99–108` | **`2.2976`** | **`2.2706`** | `0.2796` | `0.3152` | **`47.2%`** | **`44.8%`** | **`0.3107`** | `40.3` |

Cumulative outcomes: **`W/B/D = 414 / 345 / 315`**.

### Head-to-Head vs. Previous 2D RoPE 10-Minute Run

| Metric (final 10 iterations) | 2D RoPE (`100` iters) | **`36 × 36` Pos Bias (`108` iters)** | Delta |
| :--- | :---: | :---: | :---: |
| **Throughput (10 min)** | `100` iters / `1,000` games | **`108` iters / `1,074` games** | **`+7.4%` faster** |
| **Policy Loss (train)** | `2.5179` | **`2.2976`** | **`-0.2203`** |
| **Fresh Policy Loss** | `2.4769` | **`2.2706`** | **`-0.2063`** |
| **Top-1 Policy Acc (train)** | `27.7%` | **`47.2%`** | **`+19.5 pts`** |
| **Fresh Top-1 Policy Acc** | `29.1%` | **`44.8%`** | **`+15.7 pts`** |
| **Value Loss** | `0.4010` | **`0.3107`** *(low `0.2867`)* | **`-0.0903`** |

The per-head `36 × 36` positional bias table both ran faster (eliminating per-layer RoPE splits/rotations) and delivered a dramatic jump in both policy accuracy and value calibration—confirming that direct pairwise square biases are a much better inductive bias for `6 × 6` chess geometry than continuous 2D RoPE.

*(Note: KL error remained ~`0.28` even as cross-entropy fell steeply because sharper value predictions caused `56`-sim MCTS to output much lower-entropy tactical policy targets than in the flat early RoPE run.)*

---

## 5. Debugging in the Web UI & Running Longer Training

* **Bottom `Policy Prediction & Q-Value Debugger` (`http://127.0.0.1:8000`)**:
  * **Policy `P(s, a)` (blue)** vs. **MCTS Visit % (purple)** bars aligned over every legal move.
  * **Q-value bar centered at `0.0`** (green `> 0`, red `< 0`): shows `MCTS Q` once analyzed, or direct 1-ply `Net Q = -V(s')` immediately at every position.
  * Hover any move column to preview its arrow on the `6 × 6` board and read exact stats; click to play.
  * Below it, the **Game Evaluation Timeline** tracks White-perspective evaluation by ply (click any dot to jump).
* **Training Studio tab**: Shows live `Policy Loss`, `Fresh Policy L`, `KL Error`, `Top-1 Acc %`, and `Value Loss` curves and table with zero Arena noise.

### Commands
```bash
# Run full test suite (verifies pos_bias gradients, bidirectional attention, and MPS end-to-end)
uv run pytest -v

# Continue training from checkpoints/best.pt with sharper 128-sim MCTS targets
uv run los-alamos train --device mps --max-seconds 1800 --games-per-iter 10 --sims 128 --train-steps 48 --batch-size 128 --preset fast

# Launch the interactive Web UI
uv run los-alamos serve --port 8000
```

---

## 6. Per-Epoch Telemetry Reference

Every training epoch prints a 4-line telemetry summary (use `--compact-log` for single-line output), persists all nested fields in `checkpoints/training_metrics.json`, and displays them in the **Training Studio** tab of the Web UI:

1. **`[1] Loss`**: `policy_loss`, `fresh_policy_loss`, `policy_kl`, `fresh_policy_kl`, `policy_top1_acc`, `fresh_top1_acc`, `value_loss`, `fresh_value_loss`.
2. **`[2] Outcomes`**: Total games, `white_wins`, `black_wins`, `stalemates` broken down by `DrawReason` (`king_vs_king`, `repetition`, `move_limit`, `flagged_zero_moves`), plus `plies` (`avg [min..max]`), `captures`, and `promotions`.
3. **`[3] Explore` (Model vs. Random Exploration)**:
   * `played_matched_model_top1` vs `played_explored_off_model` (`%`): how often the played move agreed with the raw neural network's #1 prior vs. explored a different move.
   * `greedy_plies` ($\tau = 0$) vs `temp_plies` ($\tau = 1$) and `random_temp_deviations`: how often stochastic temperature sampling picked a move different from MCTS's greedy best move.
   * `full_noisy_plies` vs `fast_pure_model_plies` and `dirichlet_prior_flips`: how often random Dirichlet root noise flipped the #1 prior before search.
   * `puct_explore_override_rate`: fraction of internal PUCT steps where the exploration bonus $U$ overrode pure $Q$ exploitation.
4. **`[4] Rollouts`**: `games_per_sec`, `nn_pos_per_sec`, `avg_gpu_batch_size` (`gpu_batches`), `precision` (`bf16`/`fp32`), `total_simulations` (`sims_per_sec`), `avg_depth` / `max_depth`, `nn_leaf_evals` vs `terminal_leaf_hits (%)`, `cache_hit_rate`, `tree_reuse_rate` (`avg_inherited_visits`), `avg_legal_moves`, `avg_mcts_entropy` $H(\boldsymbol{\pi})$ vs `avg_model_entropy` $H(P)$, and `avg_root_abs_q`.

---

## 7. Scaled `medium` (`7.0M`) `bf16` Pipeline on Apple M4 MPS

* **Mixed Precision (`bf16`)**: Master weights and `AdamW` optimizer state remain strictly in `fp32`. Training forward/backward runs under `torch.autocast("mps", dtype=torch.bfloat16)` with masked `log_softmax`, KL, and MSE computed in `fp32`. Self-play leaf inference uses a dedicated `bf16` mirror (`infer_model`) synced once per epoch.
* **Double-Buffered Multi-Game Self-Play Pipeline**: `SelfPlayRunner.play_games` advances `32` concurrent games split across 2 cohorts (`16` games each × `8` leaves/game). While MPS executes `cohort_0`'s async `bf16` batch (`submit_batch`), CPU performs MCTS traversal, move generation, and backup for `cohort_1`, then swaps.
* **FIFO Sliding Ring Replay Buffer**: Never wiped between iterations (`capacity = 25,000`), preserving diverse positions as the network improves.

### Timed 6-Minute `medium` `bf16` MPS Run (`15` epochs · `480` games · `7,578` buffer positions · `367.7s`)

| Epoch | Policy L | Fresh P-L | KL Err | Top-1 Acc | Fresh Top-1 | Value L | Fresh V-L | `games/s` | `nn_pos/s` | Avg GPU Batch |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01` | `2.5576` | `2.6578` | `0.1235` | `15.7%` | `5.2%` | `0.9150` | `0.9101` | `3.08` | `1,746` | `49.5` |
| `05` | `2.6541` | `2.6741` | `0.0922` | `19.7%` | `19.9%` | `0.6619` | `0.5073` | `1.64` | `2,182` | `40.9` |
| `10` | `2.6236` | `2.6305` | `0.1140` | `20.5%` | `21.6%` | `0.5892` | `0.5081` | `1.51` | `2,068` | `36.7` |
| `15` | `2.6241` | `2.6318` | `0.1085` | `22.3%` | `23.7%` | `0.5396` | `0.4414` | `1.58` | **`2,213`** | `43.5` |

* **Averages across all 15 epochs**: **`2,066 nn_pos/s`** (max `2,213`), **`1.96 games/s`**, `avg_gpu_batch = 39.5`, `sp = 17.02s/epoch`, `trn = 6.99s/epoch`, `W/B/S = 193 / 163 / 124` (`KvsK = 3`, `Rep = 121`).
* **Raw GPU ceiling on M4 MPS (`B=128`, pure `bf16`)**: `3,474 pos/s` (`36.8 ms/batch`). Pipelining achieved **`~60–64%` of raw GPU ceiling** end-to-end including CPU move-gen, Zobrist hashing, repetition checks, and MCTS tree backups. Passing `--games-per-iter 64` or `128` keeps both cohorts full longer to raise `avg_gpu_batch` toward `64–96`.

---

## 8. Full 1-Hour `medium` `relu2` `bf16` Xavier Run (`checkpoints/best.pt`)

Fresh 1-hour run (`--fresh --max-seconds 3600 --preset medium --activation relu2 --games-per-iter 64 --concurrent-games 32 --sims 64 --train-steps 64 --batch-size 128 --buffer-capacity 40000 --lr 1e-3 --min-lr 2e-4`), dashboard generated by [scripts/plot_training_metrics.py](scripts/plot_training_metrics.py) → `checkpoints/training_progress.png`.

* **Scale & Throughput**: `83` epochs · `3,625.2s` (`60.4 min`) · **`5,312` self-play games** · **`8,385,763` MCTS simulations** (`max_depth = 12`) · **`2,655 nn_pos/s` avg** (peak **`2,944`**, **`~76%`** of raw M4 MPS `bf16` ceiling) · **`avg_gpu_batch = 63.0`** · `1.93 games/s` avg.
* **Cumulative Outcomes**: `W/B/S = 1,848 / 1,587 / 1,877` (`KvsK = 137`, `Rep = 1,740`, `Limit = 0`, `Flag0 = 0`). Zero NaNs/Infs or late-horizon `ReLU²` blowups.

| Window | Policy L | Fresh P-L | Top-1 | Fresh Top-1 | WDL CE | Fresh WDL CE | MSE | Fresh MSE | Fresh WDL Acc | Avg Plies | Dirichlet Flip |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Epochs 1–5` | `2.5662` | `2.5653` | `25.7%` | `24.5%` | `0.7349` | `1.8273` | `0.5721` | `0.6775` | `35.6%` | `25.3` | `74.9%` |
| `Epochs 40–44` | `2.3411` | `2.3230` | `38.7%` | `40.2%` | `0.6724` | `1.2050` | `0.3171` | `0.5170` | `48.5%` | `39.6` | `47.7%` |
| `Epochs 79–83` | **`2.2939`** | **`2.3014`** | **`43.6%`** | **`43.0%`** | `0.7201` | **`1.1097`** | `0.3227` | **`0.4722`** | **`50.3%`** | **`39.5`** | **`41.8%`** |

*(Final Epoch 83 hit `top1 = 44.3%`, `fresh_wdl = 0.9658`, `fresh_mse = 0.3716`, `fresh_wdl_acc = 53.6%`.)*

### Head-to-Head Strength Verification (`20` games each, `64` sims)
* `best.pt` (Epoch 83) vs. `iter_005.pt` (Epoch 5): **`16 W – 0 L – 4 D` (`90.0%` score, `avg_plies = 47.4`)**
* `best.pt` (Epoch 83) vs. `uniform-mcts` (pure MCTS + material): **`17 W – 0 L – 3 D` (`92.5%` score, `avg_plies = 26.7`)**

---

## 9. Overnight 12.7-Hour Run & Converged Positional Analysis (`Epoch 882`)

Extended the `medium` `relu2` `bf16` Xavier run at constant `lr = 2.00e-04` (`--games-per-iter 64 --concurrent-games 32 --sims 64 --train-steps 64 --batch-size 128 --buffer-capacity 40000`). At **Epoch 238**, the `King vs. King` draw rule was hot-swapped to match `aeubanks/fairy` plus the single **non-adjacent** `K vs K` shortcut (allowing immediate recapture when Kings end adjacent after capturing the last piece), resuming from `best.pt` + AdamW state + 40k FIFO replay buffer.

* **Scale & Throughput**: `882` epochs · `45,694.4s` (`12.69 hr`) · **`56,448` self-play games** · **`100,326,127` MCTS simulations** (`max_depth = 15`) · **`2,506.1 nn_pos/s` avg** (peak **`2,943.5`**) · **`avg_gpu_batch = 67.8`**.
* **Cumulative Outcomes**: `W/B/D = 17,890 / 14,886 / 23,672` (`KvK = 2,450`, `Rep = 21,222`, `Limit = 0`, `Flag0 = 0`). Zero NaNs/Infs.

| Window | Policy L | Fresh P-L | Top-1 | Fresh Top-1 | WDL CE | Fresh WDL CE | Fresh MSE | Fresh WDL Acc | Avg Turns | KvK / Rep (ep) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `First 10 (1–10)` | `2.5096` | `2.4749` | `29.6%` | `29.8%` | `0.6793` | `1.5423` | `0.6000` | `42.6%` | `29.1` | `0.2 / 18.7` |
| `1hr End (74–83)` | `2.2938` | `2.2960` | `43.3%` | `43.8%` | `0.7141` | `1.0790` | `0.4535` | `51.0%` | `39.3` | `2.9 / 22.4` |
| `Pre-Fix (229–238)` | `2.2789` | `2.2780` | `48.7%` | `50.1%` | `0.7224` | `1.0088` | `0.4230` | `53.6%` | `39.9` | `2.6 / 23.1` |
| `Final 10 (873–882)` | **`2.2760`** | **`2.2637`** | `47.1%` | `47.0%` | **`0.6741`** | `1.0427` | `0.4288` | `53.7%` | **`42.4`** | `1.7 / 25.3` |

### 8:00 AM Arena Matches (`20` games each, `64` sims)
* `best.pt` (Epoch 882) vs. `iter_250.pt` (Epoch 250): **`6 W – 5 L – 9 D` (`52.5%` score, `avg_plies = 47.5`)** — *plateaued past Epoch 250 under constant `lr = 2e-4`, blind repetition state, and no LR cooldown*.
* `best.pt` (Epoch 882) vs. `iter_080.pt` (Epoch 80): **`10 W – 1 L – 9 D` (`72.5%` score, `avg_plies = 54.1`)**
* `best.pt` (Epoch 882) vs. `uniform-mcts` (pure MCTS + material): **`18 W – 0 L – 2 D` (`95.0%` score, `avg_plies = 19.9`)**

### Converged Positional Encoding Takeaways (`scripts/analyze_positional_encoding.py`)
* `pos_emb [36, 256]` remained ~99.5% static (`mean cos = 0.9951` vs `iter_005.pt`, ~7–12% L2 drift), acting as fixed orthogonal square-ID barcodes.
* `pos_bias [8, 8, 36, 36]` grew 4–5× from init (`std 0.029 → 0.082`, `cos = 0.37` vs `iter_005.pt`), specializing most strongly in Layer 0 on `King step (d=1)` (`RMS ≈ 0.115`) and `Knight jump` (`RMS ≈ 0.101`).
* `value_fc1` square sensitivity peaked on **Rank 5** (`a5 = 6.01`, `b5 = 5.98`, `e5 = 5.97` — one step from mandatory Queen promotion) and kingside King-safety (`e1 = 5.98`, `f1 = 5.97`).
* Next high-leverage upgrades: `36 × 36` repetition edge bias `(R, R^T)` in attention/policy, attention-map-to-policy pair track, free 2× horizontal-flip symmetry augmentation, smaller/structured `pos_emb`, `γ = 0.99` MCTS backup discount + parent-relative FPU, and cosine LR cooldown.

---

## 10. v2 Architecture (`coord_mlp` Stem, `QK-Norm`, `SiLU`)

Motivated by the v1 positional diagnostics (where the `256`-D random `pos_emb` stayed `99.4%` frozen and forced `Q @ Kᵀ / √32` up to `±180`, drowning out `pos_bias [1, H, 36, 36]`) and the 340-game checkpoint Elo ladder (`iter_150.pt` at `1.88h` already captured `98.9%` of final `12.69h` Elo):

* **Input representation stays `[B, 10, 6, 6]`** externally (zero replay-buffer format change).
* **2-Layer Per-Square Coordinate + Explicit-Empty Stem (`stem_type="coord_mlp"`)**:
  * Builds `[B, 36, 13]` inside `forward()` from **`1` `EMPTY` channel (`1 - sum(pieces)`) + `10` piece planes + `2` centered board coordinates `(x, y) ∈ {-1.0, -0.6, -0.2, +0.2, +0.6, +1.0}²`**.
  * Runs `Linear(13, 64) → SiLU → Linear(64, d_model)` (initialized `stem_fc1 ~ N(0, 0.6²)`, `stem_fc2` Xavier `gain=2.0`) so position modulates every piece feature immediately before Layer 0, empty squares remain distinct post-`RMSNorm`, and the frozen `256`-D `pos_emb` table is removed completely.
* **Per-Head `QK-Norm` (`qk_norm=True`)**:
  * Applies `RMSNorm(head_dim)` to `Q` and `K` right before `Q @ Kᵀ / √head_dim`, bounding attention logits to `O(1)` so the learnable per-head `pos_bias [1, H, 36, 36]` stays active across all 8 layers.
* **Default Activation `SiLU` (`DEFAULT_ACTIVATION="silu"`)**:
  * Replaces `relu2` in the 2-matrix FFN and value head (`+16.8%` faster training throughput and `+2.5%` faster inference on M4 Metal MPS `bf16` with identical parameter count/FLOPs).
* **100% Backward Compatibility**:
  * `LosAlamosTransformerNet.from_config` defaults missing legacy keys to `stem_type="pos_emb"`, `qk_norm=False`, `activation="relu2"`, so all v1 checkpoints in `checkpoints/` load seamlessly for side-by-side arena comparisons.
  * v2 experiments train into `checkpoints_v2/` without touching `checkpoints/`.

---

## 11. v3 Architecture & Training Upgrades (`draw49` Stem, `2×` Flip Aug, Eager Terminals, `γ = 0.99`, `Q_FPU`)

Building on v2 (`68.8%` vs v1 at `2h`, `50.0%` vs v1 `12.7h`), v3 adds exact immediate-draw awareness, symmetry augmentation, and KataGo/LCZero search refinements:

* **Draw-Aware 2-Layer Stem (`[B, 36, 49]`, `draw_input=True`)**:
  * Extends each `from_sq` token directly with the `36`-bit row `R[from_sq, :]` indicating which destination squares `to_sq` immediately produce a draw (`2-fold repetition`, non-adjacent `King vs. King`, or `200`-move limit): `[EMPTY (1), 10 pieces, x, y (2), R_draw_to (36)]`.
  * Stored bit-packed as `93 bytes/sample` (`np.packbits`) inside `ReplayBuffer` and scattered `[B, 740] → [B, 36, 36]` once per forward pass (`0` extra Metal kernel launches in the backbone).
* **Free `2×` Horizontal-Flip Augmentation (`augment_flip=True`)**:
  * On each training batch, flips a random `50%` subset horizontally (`x ↔ 5 - x`) across board planes, policy targets, legal masks, and draw masks via `MIRROR_ACTION_PERM[740]` (exact in Los Alamos since there is no castling).
* **MCTS Search Upgrades**:
  * **Eager 1-ply terminal child tagging**: `scan_immediate_move_outcomes` pre-marks 1-move King captures (`+1.0` for parent) and instant draws (`0.0`) at `0` visits so PUCT never overlooks them.
  * **Discounted tree backup & soft-WDL value targets (`γ = 0.99`)**: Prefers faster wins and stubborn resistance consistently across MCTS backups and training targets. Decisive self-play outcomes are discounted by exact remaining plies $z_t = \gamma^{T - t} z_{\text{outcome}}$ (`0.0` on draws, explicitly recording each sampled move's `ply` so skipped fast-search plies do not distort distance-to-end) and trained against soft 3-way WDL targets $[\max(0, -z_t), 1 - |z_t|, \max(0, z_t)]$ so $P(\text{Win}) - P(\text{Loss}) = \mathbb{E}[z_t \mid s]$.
  * **Piece-scaled parent-relative `Q_FPU`**: Untried non-terminal moves start at `max(-1, V_parent - c_fpu(n_pieces) * √P_visited)` where `piece_scaled_fpu_reduction` interpolates linearly from `0.20` (`24` pieces, `0.10` at noisy self-play roots) to `0.50` (`2` pieces) so noisy openings stay broad while cleaner low-piece endgames search deeper.
* **Backward Compatibility**: `from_config` defaults missing `draw_input` to `False`, so `v1` (`checkpoints/`) and `v2` (`checkpoints_v2/`) load seamlessly alongside `v3` (`checkpoints_v3/`).

---

## 12. v4 Architecture & Value Loss (Sandwich-Norm, `draw2` Stem, Scalar `tanh` MSE)

Informed by the `v3` weight/norm analysis (where Layer 0's unnormalized FFN jumped the residual trunk `0.62 → 51.8` RMS and the `36`-column `draw49` stem starved for gradients) and the rook endgame audit:

* **Sandwich-Norm (`sandwich_norm=True`)**: Adds `post_attn_norm` and `post_ffn_norm` (`RMSNorm(d_model)` initialized to `res_gain = (2L)^-0.5`) on the outputs of Attention and FFN before adding to the residual highway `h`, eliminating Layer 0's `84×` trunk jump while keeping the identity gradient path.
* **`2`-Feature `[draw_from, draw_to]` Stem (`draw_input="2ch"`, `15` channels total)**: Replaces `v3`'s `36`-channel destination table (`49` dims) with `2` shared binary per-square flags `[EMPTY (1), 10 pieces, x, y (2), draw_from (1), draw_to (1)]` into `Linear(15, 64) → SiLU → Linear(64, d_model)` (`36×` denser updates per weight column).
* **Scalar `tanh` Value Head + Direct MSE Loss (`value_head="spatial_tanh"`)**: Replaces the 3-way WDL cross-entropy head with `value_fc2: Linear(128, 1) → tanh` trained directly with **`F.mse_loss(v, z_t)`** against discounted scalar returns $z_t = \gamma^{T - t} z_{\text{outcome}} \in [-1, +1]$ (`0.0` on draws). Cross-entropy is no longer used on value because discounted returns are not categorical WDL probabilities.
* **Piece-Scaled `Q_FPU`**: `piece_scaled_fpu_reduction` linearly scales `c_fpu` from `0.20` (`24` pieces, `0.10` noisy root) to `0.50` (`2` pieces).
* **Full Backward Compatibility**: `v1` (`pos_emb`, `spatial_wdl`), `v2` (`coord_mlp`, `draw_input=False`, `spatial_wdl`), and `v3` (`coord_mlp`, `draw_input="36ch"`, `spatial_wdl`) checkpoints continue to load and evaluate identically alongside `v4`.





