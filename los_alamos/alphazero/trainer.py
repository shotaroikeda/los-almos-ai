"""Single-network AlphaZero trainer with bf16 mixed precision on MPS & pipelined self-play."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from los_alamos.alphazero.encoding import unpack_uint8_batch
from los_alamos.alphazero.network import (
    DEFAULT_ACTIVATION,
    EvalCache,
    LosAlamosTransformerNet,
    MODEL_PRESETS,
    NeuralEvaluator,
    load_checkpoint,
    save_checkpoint,
    select_device,
)
from los_alamos.alphazero.replay_buffer import ReplayBuffer
from los_alamos.alphazero.self_play import GameTelemetry, SelfPlayConfig, SelfPlayRunner
from los_alamos.engine import DrawReason, MIRROR_ACTION_PERM, NUM_ACTIONS

DEFAULT_CHECKPOINT_DIR = Path(__file__).resolve().parents[2] / "checkpoints"


@dataclass
class TrainConfig:
    iterations: int = 10
    max_seconds: float | None = None
    games_per_iter: int = 32
    concurrent_games: int = 32
    simulations: int = 56
    fast_simulations: int = 18
    full_search_prob: float = 0.5
    use_playout_cap: bool = True
    c_puct: float = 1.5
    use_entropy_temp: bool = True
    use_policy_target_pruning: bool = True
    gamma: float = 0.99
    fpu_reduction: float = 0.20
    fpu_reduction_end: float | None = 0.50
    root_fpu_reduction: float = 0.10
    root_fpu_reduction_end: float | None = 0.50
    mcts_batch_size: int = 8  # leaves per game per GPU batch
    train_batch_size: int = 128
    train_steps: int = 48
    lr: float = 1e-3
    min_lr: float | None = None
    weight_decay: float = 1e-4
    buffer_capacity: int = 25_000
    policy_surprise_weight: float = 0.5
    policy_surprise_cap_mult: float = 5.0
    preset: str = "medium"
    activation: str = DEFAULT_ACTIVATION
    ffn_dim_override: int | None = None
    seed: int | None = None
    fresh: bool = False
    use_bf16: bool = True
    augment_flip: bool = True
    device: str = "auto"
    checkpoint_dir: Path = field(default_factory=lambda: DEFAULT_CHECKPOINT_DIR)
    flag_path: Path | None = None


def list_checkpoints(checkpoint_dir: Path | None = None) -> list[dict[str, object]]:
    """List available checkpoint files plus the built-in uniform-mcts baseline."""
    cdir = checkpoint_dir or DEFAULT_CHECKPOINT_DIR
    items: list[dict[str, object]] = []
    if cdir.exists():
        pt_files = sorted(cdir.glob("*.pt"))
        pt_files.sort(key=lambda p: (0 if p.name == "best.pt" else 1, p.name))
        for p in pt_files:
            stat = p.stat()
            items.append(
                {
                    "name": p.name,
                    "label": f"{p.name} (latest)" if p.name == "best.pt" else p.name,
                    "path": str(p),
                    "size_kb": round(stat.st_size / 1024.0, 1),
                    "modified_ts": stat.st_mtime,
                }
            )
    sibling_specs = [
        ("v4/best.pt", "checkpoints_v4", "v4 live"),
        ("v3/best.pt", "checkpoints_v3", "v3 2h"),
        ("v2/best.pt", "checkpoints_v2", "v2 2h"),
        ("v1/best.pt", "checkpoints", "v1 12.7h"),
    ]
    if cdir.exists():
        cdir_resolved = cdir.resolve()
        for alias, dirname, tag in sibling_specs:
            sib_dir = cdir.parent / dirname
            sib_pt = sib_dir / "best.pt"
            if sib_pt.exists() and sib_dir.resolve() != cdir_resolved:
                st = sib_pt.stat()
                items.append(
                    {
                        "name": alias,
                        "label": f"{alias} ({tag})",
                        "path": str(sib_pt),
                        "size_kb": round(st.st_size / 1024.0, 1),
                        "modified_ts": st.st_mtime,
                    }
                )
    items.append(
        {
            "name": "uniform-mcts",
            "label": "uniform-mcts (pure MCTS + material)",
            "path": "",
            "size_kb": 0.0,
            "modified_ts": 0.0,
        }
    )
    return items


def load_training_metrics(checkpoint_dir: Path | None = None) -> list[dict[str, object]]:
    cdir = checkpoint_dir or DEFAULT_CHECKPOINT_DIR
    metrics_path = cdir / "training_metrics.json"
    if not metrics_path.exists():
        return []
    try:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []


def _save_training_metrics(checkpoint_dir: Path, metrics: list[dict[str, object]]) -> None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    target = checkpoint_dir / "training_metrics.json"
    tmp_path = checkpoint_dir / "training_metrics.json.tmp"
    tmp_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    tmp_path.replace(target)


def _compute_masked_policy_and_value_metrics(
    logits_f32: torch.Tensor,
    values_f32: torch.Tensor,
    wdl_logits_f32: torch.Tensor | None,
    pi_t: torch.Tensor,
    legal_mask_t: torch.Tensor,
    z_t: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute legal-move-masked policy CE/KL/top-1 and value MSE (or legacy WDL CE) in fp32."""
    mask_bool = (legal_mask_t > 0.5) | (pi_t > 0.0)
    masked_logits = logits_f32.masked_fill(~mask_bool, -1e9)
    log_probs = F.log_softmax(masked_logits, dim=-1)

    policy_loss = -(pi_t * log_probs).sum(dim=-1).mean()
    pi_safe = torch.clamp(pi_t, min=1e-12)
    target_entropy = -(pi_t * torch.log(pi_safe)).sum(dim=-1).mean()
    policy_kl = torch.clamp(policy_loss - target_entropy, min=0.0)

    pred_top1 = masked_logits.argmax(dim=-1)
    tgt_top1 = pi_t.argmax(dim=-1)
    top1_acc = (pred_top1 == tgt_top1).float().mean()

    z_clamped = z_t.clamp(-1.0, 1.0)
    value_pred = values_f32.squeeze(-1)
    value_mse = F.mse_loss(value_pred, z_clamped)
    if wdl_logits_f32 is not None and wdl_logits_f32.shape[-1] == 3:
        # Legacy 3-way WDL checkpoint evaluation only
        wdl_targets = torch.round(z_clamped).long().clamp(-1, 1) + 1
        value_loss = F.cross_entropy(wdl_logits_f32, wdl_targets)
        value_wdl_acc = (wdl_logits_f32.argmax(dim=-1) == wdl_targets).float().mean()
    else:
        # Direct MSE regression on discounted scalar return z_t in [-1, 1] (no cross-entropy)
        value_loss = value_mse
        pred_bucket = torch.where(value_pred > 0.15, 2, torch.where(value_pred < -0.15, 0, 1))
        tgt_bucket = torch.where(z_clamped > 0.15, 2, torch.where(z_clamped < -0.15, 0, 1))
        value_wdl_acc = (pred_bucket == tgt_bucket).float().mean()
    total_loss = policy_loss + value_loss

    return total_loss, {
        "total_loss": float(total_loss.detach().cpu().item()),
        "policy_loss": float(policy_loss.detach().cpu().item()),
        "policy_kl": float(policy_kl.detach().cpu().item()),
        "policy_top1_acc": float(top1_acc.detach().cpu().item()),
        "value_loss": float(value_loss.detach().cpu().item()),
        "value_mse": float(value_mse.detach().cpu().item()),
        "value_wdl_acc": float(value_wdl_acc.detach().cpu().item()),
    }


def _preset_matches_config(
    preset: str,
    cfg: dict[str, object],
    *,
    activation: str,
    ffn_dim_override: int | None = None,
) -> bool:
    if preset not in MODEL_PRESETS:
        return False
    if cfg.get("value_head") != "spatial_tanh":
        return False
    if cfg.get("init") != "xavier":
        return False
    if cfg.get("stem_type", "pos_emb") != "coord_mlp":
        return False
    if bool(cfg.get("qk_norm", False)) is not True:
        return False
    if bool(cfg.get("sandwich_norm", False)) is not True:
        return False
    if cfg.get("draw_input") != "2ch":
        return False
    if cfg.get("activation") != activation:
        return False
    want = dict(MODEL_PRESETS[preset])
    if ffn_dim_override is not None:
        want["ffn_dim"] = int(ffn_dim_override)
    return all(int(cfg.get(k, -1)) == v for k, v in want.items())


class AlphaZeroTrainer:
    """Single-network AlphaZero trainer: fp32 master weights, bf16 autocast/inference, FIFO buffer."""

    def __init__(
        self,
        config: TrainConfig,
        *,
        on_progress: Callable[[dict[str, object]], None] | None = None,
    ) -> None:
        self.config = config
        self.on_progress = on_progress
        self.device = select_device(config.device)
        self.use_bf16 = bool(config.use_bf16) and self.device.type in ("mps", "cuda")
        self.precision_label = "bf16" if self.use_bf16 else "fp32"
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.buffer_path = self.checkpoint_dir / "replay_buffer.npz"
        if config.fresh:
            for p in list(self.checkpoint_dir.glob("iter_*.pt")) + [
                self.checkpoint_dir / "best.pt",
                self.buffer_path,
                self.checkpoint_dir / "training_metrics.json",
            ]:
                if p.exists():
                    p.unlink()
            self.metrics = []
        else:
            self.metrics = load_training_metrics(self.checkpoint_dir)

        if config.seed is not None:
            torch.manual_seed(config.seed)

        best_path = self.checkpoint_dir / "best.pt"
        loaded = False
        loaded_opt_state = None
        if not config.fresh and best_path.exists():
            try:
                candidate, info = load_checkpoint(best_path, device=self.device)
                if _preset_matches_config(
                    config.preset,
                    info["model_config"],
                    activation=config.activation,
                    ffn_dim_override=config.ffn_dim_override,
                ):
                    self.model = candidate
                    self.start_iter = int(info.get("iteration", 0))
                    loaded_opt_state = info.get("optimizer_state")
                    loaded = True
            except ValueError:
                loaded = False

        if not loaded:
            self.model = LosAlamosTransformerNet.from_preset(
                config.preset,
                activation=config.activation,
                ffn_dim_override=config.ffn_dim_override,
            ).to(self.device)
            self.start_iter = 0
            meta = {
                "preset": config.preset,
                "activation": self.model.activation,
                "stem_type": self.model.stem_type,
                "qk_norm": bool(self.model.qk_norm),
                "draw_input": self.model.draw_input,
                "sandwich_norm": bool(self.model.sandwich_norm),
                "augment_flip": bool(self.config.augment_flip),
                "value_head": self.model.value_head,
                "flops_per_pos": self.model.forward_flops_per_pos(),
                "device": str(self.device),
                "precision": self.precision_label,
                "params": self.model.num_parameters(),
            }
            save_checkpoint(self.checkpoint_dir / "iter_000.pt", self.model, iteration=0, metadata=meta)
            save_checkpoint(best_path, self.model, iteration=0, metadata=meta)

        # Master weights & AdamW optimizer stay strictly in fp32
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.lr,
            betas=(0.9, 0.98),
            weight_decay=config.weight_decay,
        )
        if loaded and loaded_opt_state is not None:
            try:
                self.optimizer.load_state_dict(loaded_opt_state)
            except Exception:
                pass

        # Keep FIFO sliding ring replay buffer across epochs (never flush between iterations)
        if loaded and self.buffer_path.exists():
            try:
                self.buffer = ReplayBuffer.load(self.buffer_path, capacity=config.buffer_capacity)
            except Exception:
                self.buffer = ReplayBuffer(capacity=config.buffer_capacity)
        else:
            self.buffer = ReplayBuffer(capacity=config.buffer_capacity)

        if (
            self.config.policy_surprise_weight > 0.0
            and len(self.buffer) > 0
            and np.any(self.buffer.surprises[: len(self.buffer)] < 0.0)
        ):
            self._backfill_buffer_surprises()

    def _backfill_buffer_surprises(self) -> int:
        """Compute KL(pi || P) once for unscored legacy buffer entries on resume."""
        size = len(self.buffer)
        missing_idx = np.where(self.buffer.surprises[:size] < 0.0)[0]
        if len(missing_idx) == 0:
            return 0
        from los_alamos.alphazero.replay_buffer import _unpack_action_masks

        t0 = time.perf_counter()
        self.model.eval()
        bs = 256
        with torch.inference_mode():
            for start in range(0, len(missing_idx), bs):
                idx = missing_idx[start : start + bs]
                states_t = torch.from_numpy(unpack_uint8_batch(self.buffer.states[idx])).to(
                    self.device, dtype=torch.float32
                )
                pi_t = torch.from_numpy(self.buffer.policies[idx]).to(
                    self.device, dtype=torch.float32
                )
                mask_t = torch.from_numpy(self.buffer.legal_masks[idx]).to(
                    self.device, dtype=torch.float32
                )
                draw_u8 = _unpack_action_masks(self.buffer.draw_masks_packed[idx])
                draw_t = torch.from_numpy(draw_u8).to(self.device, dtype=torch.float32)
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    logits, _ = self.model(states_t, draw_mask=draw_t)
                mask_bool = (mask_t > 0.5) | (pi_t > 0.0)
                masked_logits = logits.float().masked_fill(~mask_bool, -1e9)
                log_probs = F.log_softmax(masked_logits, dim=-1)
                ce = -(pi_t * log_probs).sum(dim=-1)
                ent_pi = -(pi_t * torch.log(torch.clamp(pi_t, min=1e-12))).sum(dim=-1)
                kl = torch.clamp(ce - ent_pi, min=0.0).detach().cpu().numpy().astype(np.float32)
                self.buffer.surprises[idx] = kl
        dt = time.perf_counter() - t0
        print(
            f"Backfilled policy surprise for {len(missing_idx):,}/{size:,} buffer states "
            f"in {dt:.2f}s (mean={self.buffer.mean_surprise():.4f} nats)",
            flush=True,
        )
        return int(len(missing_idx))

    def _emit(self, payload: dict[str, object]) -> None:
        if self.on_progress is not None:
            self.on_progress(payload)

    def _update_lr(self, elapsed_sec: float, offset: int, max_iters: int) -> float:
        if self.config.min_lr is None:
            cur_lr = float(self.config.lr)
        else:
            if self.config.max_seconds is not None and self.config.max_seconds > 0:
                progress = elapsed_sec / self.config.max_seconds
            else:
                progress = (offset - 1) / max(1, max_iters - 1)
            progress = min(1.0, max(0.0, progress))
            cur_lr = self.config.min_lr + 0.5 * (self.config.lr - self.config.min_lr) * (
                1.0 + math.cos(math.pi * progress)
            )
        for pg in self.optimizer.param_groups:
            pg["lr"] = cur_lr
        return cur_lr

    def evaluate_samples(
        self,
        samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    ) -> dict[str, float]:
        """Out-of-sample pre-update evaluation on fresh self-play positions."""
        if not samples:
            return {
                "total_loss": 0.0,
                "policy_loss": 0.0,
                "policy_kl": 0.0,
                "policy_top1_acc": 0.0,
                "value_loss": 0.0,
                "value_mse": 0.0,
                "value_wdl_acc": 0.0,
            }
        self.model.eval()
        states_u8 = np.stack([s[0] for s in samples], axis=0)
        pi_np = np.stack([s[1] for s in samples], axis=0)
        mask_np = np.stack([s[2] for s in samples], axis=0)
        z_np = np.array([s[3] for s in samples], dtype=np.float32)
        if len(samples[0]) >= 5:
            draw_np = np.stack([s[4] for s in samples], axis=0)
        else:
            draw_np = np.zeros((len(samples), NUM_ACTIONS), dtype=np.uint8)

        bs = max(64, self.config.train_batch_size)
        agg: dict[str, list[float]] = {
            "total_loss": [],
            "policy_loss": [],
            "policy_kl": [],
            "policy_top1_acc": [],
            "value_loss": [],
            "value_mse": [],
            "value_wdl_acc": [],
        }
        with torch.inference_mode():
            for start in range(0, len(samples), bs):
                end = min(start + bs, len(samples))
                states_t = torch.from_numpy(unpack_uint8_batch(states_u8[start:end])).to(
                    self.device, dtype=torch.float32
                )
                pi_t = torch.from_numpy(pi_np[start:end]).to(self.device, dtype=torch.float32)
                mask_t = torch.from_numpy(mask_np[start:end]).to(self.device, dtype=torch.float32)
                z_t = torch.from_numpy(z_np[start:end]).to(self.device, dtype=torch.float32)
                draw_t = torch.from_numpy(draw_np[start:end]).to(self.device, dtype=torch.float32)

                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    logits, values, wdl_logits = self.model(states_t, draw_mask=draw_t, return_wdl=True)
                _, m = _compute_masked_policy_and_value_metrics(
                    logits.float(), values.float(), wdl_logits.float(), pi_t, mask_t, z_t
                )
                w = float(end - start)
                for k, v in m.items():
                    agg[k].append(v * w)

        n = float(len(samples))
        return {k: sum(vs) / n for k, vs in agg.items()}

    def train_step_epoch(self, rng: np.random.Generator) -> dict[str, float]:
        if len(self.buffer) == 0:
            return {
                "total_loss": 0.0,
                "policy_loss": 0.0,
                "policy_kl": 0.0,
                "policy_top1_acc": 0.0,
                "value_loss": 0.0,
                "value_mse": 0.0,
                "value_wdl_acc": 0.0,
                "sampled_policy_surprise": 0.0,
            }

        self.model.train()
        agg: dict[str, list[float]] = {
            "total_loss": [],
            "policy_loss": [],
            "policy_kl": [],
            "policy_top1_acc": [],
            "value_loss": [],
            "value_mse": [],
            "value_wdl_acc": [],
        }
        sampled_surprises: list[float] = []
        sampling_probs = self.buffer.build_sampling_probs(
            surprise_weight=self.config.policy_surprise_weight,
            surprise_cap_mult=self.config.policy_surprise_cap_mult,
        )

        for _ in range(self.config.train_steps):
            states_u8, pi_np, mask_np, z_np, draw_np, surp_np = self.buffer.sample(
                self.config.train_batch_size,
                rng=rng,
                return_draw_masks=True,
                probs=sampling_probs,
                return_surprises=True,
            )
            valid_s = surp_np[surp_np >= 0.0]
            if len(valid_s) > 0:
                sampled_surprises.append(float(np.mean(valid_s)))
            if self.config.augment_flip:
                flip = rng.random(states_u8.shape[0]) < 0.5
                if np.any(flip):
                    states_u8 = states_u8.copy()
                    pi_np = pi_np.copy()
                    mask_np = mask_np.copy()
                    draw_np = draw_np.copy()
                    states_u8[flip] = states_u8[flip, :, :, ::-1]
                    pi_np[flip] = pi_np[flip][:, MIRROR_ACTION_PERM]
                    mask_np[flip] = mask_np[flip][:, MIRROR_ACTION_PERM]
                    draw_np[flip] = draw_np[flip][:, MIRROR_ACTION_PERM]

            states_t = torch.from_numpy(unpack_uint8_batch(states_u8)).to(
                self.device, dtype=torch.float32
            )
            pi_t = torch.from_numpy(pi_np).to(self.device, dtype=torch.float32)
            mask_t = torch.from_numpy(mask_np).to(self.device, dtype=torch.float32)
            z_t = torch.from_numpy(z_np).to(self.device, dtype=torch.float32)
            draw_t = torch.from_numpy(draw_np).to(self.device, dtype=torch.float32)

            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                logits, values, wdl_logits = self.model(states_t, draw_mask=draw_t, return_wdl=True)
            # Keep masked log_softmax cross-entropy, KL, and WDL CE/MSE strictly in fp32
            loss, m = _compute_masked_policy_and_value_metrics(
                logits.float(), values.float(), wdl_logits.float(), pi_t, mask_t, z_t
            )

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            for k, v in m.items():
                agg[k].append(v)

        self.model.eval()
        out = {k: float(np.mean(vs)) for k, vs in agg.items()}
        out["sampled_policy_surprise"] = float(np.mean(sampled_surprises)) if sampled_surprises else 0.0
        return out

    def run(self, stop_event: threading.Event | None = None) -> list[dict[str, object]]:
        rng = np.random.default_rng(self.config.seed)
        stop_check = stop_event.is_set if stop_event is not None else (lambda: False)
        run_t0 = time.perf_counter()
        base_elapsed_sec = (
            float(self.metrics[-1].get("total_elapsed_sec", 0.0))
            if (self.start_iter > 0 and self.metrics)
            else 0.0
        )
        max_iters = 10_000 if self.config.max_seconds is not None else self.config.iterations

        caffeinate_proc: subprocess.Popen | None = None
        if (
            sys.platform == "darwin"
            and (self.config.max_seconds or 0) >= 600
            and Path("/usr/bin/caffeinate").exists()
        ):
            try:
                caffeinate_proc = subprocess.Popen(
                    ["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())]
                )
            except OSError:
                caffeinate_proc = None

        sp_eval = NeuralEvaluator(
            self.model,
            self.device,
            cache=EvalCache(max_size=40_000),
            use_bf16=self.use_bf16,
        )
        sp_cfg = SelfPlayConfig(
            simulations=self.config.simulations,
            fast_simulations=self.config.fast_simulations,
            full_search_prob=self.config.full_search_prob,
            use_playout_cap=self.config.use_playout_cap,
            c_puct=self.config.c_puct,
            use_entropy_temp=self.config.use_entropy_temp,
            use_policy_target_pruning=self.config.use_policy_target_pruning,
            gamma=self.config.gamma,
            fpu_reduction=self.config.fpu_reduction,
            fpu_reduction_end=self.config.fpu_reduction_end,
            root_fpu_reduction=self.config.root_fpu_reduction,
            root_fpu_reduction_end=self.config.root_fpu_reduction_end,
            batch_size=self.config.mcts_batch_size,
            concurrent_games=self.config.concurrent_games,
            flag_path=self.config.flag_path,
        )
        runner = SelfPlayRunner(sp_eval, sp_cfg)

        try:
            for offset in range(1, max_iters + 1):
                if stop_check():
                    break
                if self.config.max_seconds is not None and (time.perf_counter() - run_t0) >= self.config.max_seconds:
                    break

                iteration = self.start_iter + offset
                iter_t0 = time.perf_counter()

                # 1. Pipelined multi-game self-play (pure bf16 inference mirror on MPS)
                self.model.eval()
                sp_eval.clear_cache()

                self._emit(
                    {
                        "phase": "self_play",
                        "iteration": iteration,
                        "game": 0,
                        "games_total": self.config.games_per_iter,
                        "buffer_size": len(self.buffer),
                        "device": str(self.device),
                        "precision": self.precision_label,
                        "elapsed_total_sec": round(base_elapsed_sec + (time.perf_counter() - run_t0), 1),
                    }
                )

                sp_t0 = time.perf_counter()
                games_done_count = [0]

                def _on_game_done(_res) -> None:
                    games_done_count[0] += 1
                    if games_done_count[0] % 8 == 0 or games_done_count[0] == self.config.games_per_iter:
                        self._emit(
                            {
                                "phase": "self_play",
                                "iteration": iteration,
                                "game": games_done_count[0],
                                "games_total": self.config.games_per_iter,
                                "buffer_size": len(self.buffer),
                                "device": str(self.device),
                                "precision": self.precision_label,
                                "elapsed_total_sec": round(base_elapsed_sec + (time.perf_counter() - run_t0), 1),
                            }
                        )

                game_results = runner.play_games(
                    self.config.games_per_iter,
                    rng=rng,
                    stop_check=stop_check,
                    on_game_done=_on_game_done,
                )
                self_play_sec = time.perf_counter() - sp_t0
                gpu_batches = sp_eval.gpu_batches
                gpu_positions = sp_eval.gpu_positions

                white_wins = 0
                black_wins = 0
                draws = 0
                kvk_draws = 0
                rep_draws = 0
                limit_draws = 0
                flagged_draws = 0
                game_plies_list: list[int] = []
                agg_tel = GameTelemetry()
                fresh_samples: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []

                for game_res in game_results:
                    fresh_samples.extend(game_res.samples)
                    game_plies_list.append(game_res.plies)
                    gt = game_res.telemetry
                    agg_tel.plies += gt.plies
                    agg_tel.captures += gt.captures
                    agg_tel.promotions += gt.promotions
                    agg_tel.full_noisy_plies += gt.full_noisy_plies
                    agg_tel.fast_pure_model_plies += gt.fast_pure_model_plies
                    agg_tel.dirichlet_prior_flips += gt.dirichlet_prior_flips
                    agg_tel.greedy_plies += gt.greedy_plies
                    agg_tel.temp_plies += gt.temp_plies
                    agg_tel.random_temp_deviations += gt.random_temp_deviations
                    agg_tel.played_matched_model_top1 += gt.played_matched_model_top1
                    agg_tel.played_explored_off_model += gt.played_explored_off_model
                    agg_tel.mcts_overrode_model_top1 += gt.mcts_overrode_model_top1
                    agg_tel.puct_decisions += gt.puct_decisions
                    agg_tel.puct_explore_overrides += gt.puct_explore_overrides
                    agg_tel.total_simulations += gt.total_simulations
                    agg_tel.nn_leaf_evals += gt.nn_leaf_evals
                    agg_tel.terminal_leaf_hits += gt.terminal_leaf_hits
                    agg_tel.depth_sum += gt.depth_sum
                    if gt.max_depth > agg_tel.max_depth:
                        agg_tel.max_depth = gt.max_depth
                    agg_tel.cache_hits += gt.cache_hits
                    agg_tel.cache_misses += gt.cache_misses
                    agg_tel.tree_reuses += gt.tree_reuses
                    agg_tel.inherited_visits_sum += gt.inherited_visits_sum
                    agg_tel.legal_moves_sum += gt.legal_moves_sum
                    agg_tel.model_entropy_sum += gt.model_entropy_sum
                    agg_tel.mcts_entropy_sum += gt.mcts_entropy_sum
                    agg_tel.root_abs_q_sum += gt.root_abs_q_sum
                    agg_tel.policy_surprise_sum += gt.policy_surprise_sum
                    agg_tel.policy_surprise_count += gt.policy_surprise_count

                    if game_res.termination.winner is None:
                        draws += 1
                        dr = game_res.termination.draw_reason
                        if dr == DrawReason.KING_VS_KING:
                            kvk_draws += 1
                        elif dr == DrawReason.REPETITION:
                            rep_draws += 1
                        elif dr == DrawReason.MOVE_LIMIT:
                            limit_draws += 1
                        elif dr == DrawReason.STALEMATE_FLAGGED:
                            flagged_draws += 1
                    elif game_res.termination.winner.value == 0:
                        white_wins += 1
                    else:
                        black_wins += 1

                if stop_check() or not fresh_samples:
                    break

                # 2. Out-of-sample pre-update evaluation on fresh self-play positions
                fresh_metrics = self.evaluate_samples(fresh_samples)
                # Append to FIFO sliding ring replay buffer (never wipe between epochs)
                self.buffer.extend(fresh_samples)

                # 3. Gradient optimization in bf16 autocast with fp32 master weights & loss
                self._emit(
                    {
                        "phase": "training",
                        "iteration": iteration,
                        "buffer_size": len(self.buffer),
                        "device": str(self.device),
                        "precision": self.precision_label,
                        "elapsed_total_sec": round(base_elapsed_sec + (time.perf_counter() - run_t0), 1),
                    }
                )
                cur_lr = self._update_lr(time.perf_counter() - run_t0, offset, max_iters)
                trn_t0 = time.perf_counter()
                losses = self.train_step_epoch(rng)
                train_sec = time.perf_counter() - trn_t0
                sp_eval.sync_weights(self.model)

                ckpt_path = self.checkpoint_dir / f"iter_{iteration:03d}.pt"
                meta = {
                    "preset": self.config.preset,
                    "activation": self.model.activation,
                    "stem_type": self.model.stem_type,
                    "qk_norm": bool(self.model.qk_norm),
                    "draw_input": self.model.draw_input,
                    "sandwich_norm": bool(self.model.sandwich_norm),
                    "augment_flip": bool(self.config.augment_flip),
                    "value_head": self.model.value_head,
                    "flops_per_pos": self.model.forward_flops_per_pos(),
                    "device": str(self.device),
                    "precision": self.precision_label,
                    "params": self.model.num_parameters(),
                    "buffer_size": len(self.buffer),
                    "losses": losses,
                    "fresh_metrics": fresh_metrics,
                }
                if iteration <= 5 or (iteration <= 100 and iteration % 5 == 0) or iteration % 25 == 0:
                    save_checkpoint(ckpt_path, self.model, iteration=iteration, metadata=meta)
                save_checkpoint(
                    self.checkpoint_dir / "best.pt",
                    self.model,
                    iteration=iteration,
                    optimizer_state=self.optimizer.state_dict(),
                    metadata=meta,
                )

                if iteration <= 3 or iteration % 5 == 0 or (
                    self.config.max_seconds is not None
                    and (time.perf_counter() - run_t0) >= self.config.max_seconds
                ):
                    self.buffer.save(self.buffer_path)

                games_played = white_wins + black_wins + draws
                total_plies = agg_tel.plies
                plies_denom = max(1, total_plies)
                sims_denom = max(1, agg_tel.total_simulations)
                cache_total = agg_tel.cache_hits + agg_tel.cache_misses
                reuse_denom = max(1, total_plies - games_played)
                noisy_denom = max(1, agg_tel.full_noisy_plies)
                temp_denom = max(1, agg_tel.temp_plies)
                puct_denom = max(1, agg_tel.puct_decisions)

                entry: dict[str, object] = {
                    "iteration": iteration,
                    "device": str(self.device),
                    "precision": self.precision_label,
                    "arch": "transformer",
                    "preset": self.config.preset,
                    "activation": self.model.activation,
                    "stem_type": self.model.stem_type,
                    "qk_norm": bool(self.model.qk_norm),
                    "draw_input": self.model.draw_input,
                    "sandwich_norm": bool(self.model.sandwich_norm),
                    "augment_flip": bool(self.config.augment_flip),
                    "value_head": self.model.value_head,
                    "flops_per_pos": self.model.forward_flops_per_pos(),
                    "lr": round(cur_lr, 6),
                    "elapsed_sec": round(time.perf_counter() - iter_t0, 2),
                    "self_play_sec": round(self_play_sec, 2),
                    "train_sec": round(train_sec, 2),
                    "total_elapsed_sec": round(base_elapsed_sec + (time.perf_counter() - run_t0), 1),
                    "games": games_played,
                    "white_wins": white_wins,
                    "black_wins": black_wins,
                    "draws": draws,
                    "avg_plies": round(total_plies / max(1, games_played), 1),
                    "min_plies": min(game_plies_list) if game_plies_list else 0,
                    "max_plies": max(game_plies_list) if game_plies_list else 0,
                    "captures": agg_tel.captures,
                    "promotions": agg_tel.promotions,
                    "new_samples": len(fresh_samples),
                    "buffer_size": len(self.buffer),
                    "total_loss": round(losses["total_loss"], 4),
                    "policy_loss": round(losses["policy_loss"], 4),
                    "policy_kl": round(losses["policy_kl"], 4),
                    "policy_top1_acc": round(losses["policy_top1_acc"], 4),
                    "value_loss": round(losses["value_loss"], 4),
                    "value_mse": round(losses["value_mse"], 4),
                    "value_wdl_acc": round(losses["value_wdl_acc"], 4),
                    "fresh_policy_loss": round(fresh_metrics["policy_loss"], 4),
                    "fresh_policy_kl": round(fresh_metrics["policy_kl"], 4),
                    "fresh_top1_acc": round(fresh_metrics["policy_top1_acc"], 4),
                    "fresh_value_loss": round(fresh_metrics["value_loss"], 4),
                    "fresh_value_mse": round(fresh_metrics["value_mse"], 4),
                    "fresh_value_wdl_acc": round(fresh_metrics["value_wdl_acc"], 4),
                    "policy_surprise_weight": round(float(self.config.policy_surprise_weight), 3),
                    "avg_policy_surprise": round(
                        (agg_tel.policy_surprise_sum / agg_tel.policy_surprise_count)
                        if agg_tel.policy_surprise_count > 0
                        else fresh_metrics["policy_kl"],
                        4,
                    ),
                    "buffer_avg_policy_surprise": round(self.buffer.mean_surprise(), 4),
                    "sampled_policy_surprise": round(losses["sampled_policy_surprise"], 4),
                    "outcomes": {
                        "white_wins": white_wins,
                        "black_wins": black_wins,
                        "stalemates": draws,
                        "king_vs_king": kvk_draws,
                        "repetition": rep_draws,
                        "move_limit": limit_draws,
                        "flagged_zero_moves": flagged_draws,
                    },
                    "exploration": {
                        "total_plies": total_plies,
                        "played_matched_model_top1": agg_tel.played_matched_model_top1,
                        "played_explored_off_model": agg_tel.played_explored_off_model,
                        "model_top1_rate": round(agg_tel.played_matched_model_top1 / plies_denom, 4),
                        "explored_off_model_rate": round(agg_tel.played_explored_off_model / plies_denom, 4),
                        "mcts_overrode_model_top1": agg_tel.mcts_overrode_model_top1,
                        "mcts_overrode_model_rate": round(agg_tel.mcts_overrode_model_top1 / plies_denom, 4),
                        "greedy_plies": agg_tel.greedy_plies,
                        "temp_plies": agg_tel.temp_plies,
                        "random_temp_deviations": agg_tel.random_temp_deviations,
                        "random_temp_deviation_rate": round(agg_tel.random_temp_deviations / temp_denom, 4) if agg_tel.temp_plies else 0.0,
                        "full_noisy_plies": agg_tel.full_noisy_plies,
                        "fast_pure_model_plies": agg_tel.fast_pure_model_plies,
                        "dirichlet_prior_flips": agg_tel.dirichlet_prior_flips,
                        "dirichlet_flip_rate": round(agg_tel.dirichlet_prior_flips / noisy_denom, 4) if agg_tel.full_noisy_plies else 0.0,
                        "puct_decisions": agg_tel.puct_decisions,
                        "puct_explore_overrides": agg_tel.puct_explore_overrides,
                        "puct_explore_override_rate": round(agg_tel.puct_explore_overrides / puct_denom, 4) if agg_tel.puct_decisions else 0.0,
                    },
                    "rollouts": {
                        "precision": self.precision_label,
                        "games_per_sec": round(games_played / max(1e-6, self_play_sec), 2),
                        "total_simulations": agg_tel.total_simulations,
                        "sims_per_sec": round(agg_tel.total_simulations / max(1e-6, self_play_sec), 1),
                        "nn_pos_per_sec": round(agg_tel.nn_leaf_evals / max(1e-6, self_play_sec), 1),
                        "gpu_batches": gpu_batches,
                        "avg_gpu_batch_size": round(gpu_positions / max(1, gpu_batches), 1) if gpu_batches else 0.0,
                        "avg_depth": round(agg_tel.depth_sum / sims_denom, 2),
                        "max_depth": agg_tel.max_depth,
                        "nn_leaf_evals": agg_tel.nn_leaf_evals,
                        "terminal_leaf_hits": agg_tel.terminal_leaf_hits,
                        "terminal_leaf_rate": round(agg_tel.terminal_leaf_hits / sims_denom, 4),
                        "cache_hits": agg_tel.cache_hits,
                        "cache_misses": agg_tel.cache_misses,
                        "cache_hit_rate": round(agg_tel.cache_hits / cache_total, 4) if cache_total else 0.0,
                        "tree_reuses": agg_tel.tree_reuses,
                        "tree_reuse_rate": round(agg_tel.tree_reuses / reuse_denom, 4) if total_plies > games_played else 0.0,
                        "avg_inherited_visits": round(agg_tel.inherited_visits_sum / max(1, agg_tel.tree_reuses), 1) if agg_tel.tree_reuses else 0.0,
                        "avg_legal_moves": round(agg_tel.legal_moves_sum / plies_denom, 1),
                        "avg_model_entropy": round(agg_tel.model_entropy_sum / plies_denom, 3),
                        "avg_mcts_entropy": round(agg_tel.mcts_entropy_sum / plies_denom, 3),
                        "avg_root_abs_q": round(agg_tel.root_abs_q_sum / plies_denom, 3),
                        "avg_policy_surprise": round(
                            (agg_tel.policy_surprise_sum / agg_tel.policy_surprise_count)
                            if agg_tel.policy_surprise_count > 0
                            else fresh_metrics["policy_kl"],
                            4,
                        ),
                    },
                    "checkpoint": ckpt_path.name if ckpt_path.exists() else "best.pt",
                }
                self.metrics.append(entry)
                _save_training_metrics(self.checkpoint_dir, self.metrics)
                self._emit({"phase": "iteration_done", **entry})

            self.buffer.save(self.buffer_path)
            _save_training_metrics(self.checkpoint_dir, self.metrics)
            return self.metrics
        finally:
            if caffeinate_proc is not None and caffeinate_proc.poll() is None:
                caffeinate_proc.terminate()
                try:
                    caffeinate_proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    caffeinate_proc.kill()
