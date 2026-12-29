"""Bidirectional Decoder-Only Transformer (LosAlamosTransformerNet), EvalCache, and bf16 evaluators.

Architecture:
- Input stays [B, 10, 6, 6] (5 friendly + 5 opponent piece planes).
- Flattens spatial grid to 36 square tokens -> v2 2-layer [EMPTY, 10 pieces, x, y] SiLU stem
  (or legacy v1 Linear(10, d_model) + learned pos_emb when stem_type="pos_emb").
- Pre-norm decoder-only blocks (RMSNorm, Bidirectional Self-Attention with optional QK-Norm and a
  learnable per-head 36x36 positional bias table N(0, 0.02^2), configurable FFN activation).
- Bilinear query-key policy head gathered onto the exact 740 geometric actions.
- Per-square bottleneck + flatten 3-way WDL [Loss, Draw, Win] value head,
  exposing expected scalar value V = P(Win) - P(Loss) in [-1, 1].
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from los_alamos.alphazero.encoding import IN_CHANNELS, encode_state_uint8
from los_alamos.engine import (
    ACTION_TO_MOVE,
    Board,
    EMPTY,
    HEIGHT,
    NUM_ACTIONS,
    NUM_PIECE_TYPES,
    NUM_SQUARES,
    Player,
    WIDTH,
)

RMS_NORM_EPS = 1e-5
SUPPORTED_ACTIVATIONS: tuple[str, ...] = ("swiglu", "silu", "gelu", "relu2", "relu")
DEFAULT_ACTIVATION: str = "silu"
SUPPORTED_STEM_TYPES: tuple[str, ...] = ("coord_mlp", "pos_emb")
DEFAULT_STEM_TYPE: str = "coord_mlp"
DEFAULT_STEM_HIDDEN: int = 64
SUPPORTED_VALUE_HEADS: tuple[str, ...] = ("spatial_tanh", "spatial_wdl")
DEFAULT_VALUE_HEAD: str = "spatial_tanh"
SUPPORTED_DRAW_INPUTS: tuple[str | bool, ...] = (False, True, "none", "2ch", "36ch")
DEFAULT_DRAW_INPUT: str = "2ch"


def _normalize_draw_input(draw_input: bool | str) -> str | bool:
    if draw_input is False or draw_input == "none":
        return False
    if draw_input is True or draw_input == "36ch":
        return "36ch"
    if draw_input == "2ch":
        return "2ch"
    raise ValueError(
        f"Unsupported draw_input {draw_input!r}. Expected False, '2ch', or '36ch'."
    )


def _validate_activation(activation: str) -> str:
    if activation not in SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"Unsupported activation {activation!r}. Choices: {list(SUPPORTED_ACTIVATIONS)}"
        )
    return activation


def _apply_ffn_activation(x: torch.Tensor, activation: str) -> torch.Tensor:
    if activation == "silu":
        return F.silu(x)
    if activation == "gelu":
        return F.gelu(x)
    if activation == "relu":
        return F.relu(x)
    if activation == "relu2":
        return F.relu(x).square()
    raise ValueError(f"Unexpected non-gated FFN activation: {activation!r}")


def _apply_value_activation(x: torch.Tensor, activation: str) -> torch.Tensor:
    # Keep Squared ReLU strictly in pre-RMSNorm FFN blocks to avoid double-squaring in bf16 MLP.
    if activation in ("swiglu", "silu"):
        return F.silu(x)
    if activation == "gelu":
        return F.gelu(x)
    if activation in ("relu", "relu2"):
        return F.relu(x)
    raise ValueError(f"Unexpected value-head activation: {activation!r}")

MODEL_PRESETS: dict[str, dict[str, int]] = {
    "tiny": {
        "num_layers": 4,
        "d_model": 64,
        "num_heads": 4,
        "ffn_dim": 192,
        "policy_dim": 32,
    },
    "fast": {
        "num_layers": 4,
        "d_model": 128,
        "num_heads": 4,
        "ffn_dim": 384,
        "policy_dim": 64,
    },
    "standard": {
        "num_layers": 6,
        "d_model": 192,
        "num_heads": 6,
        "ffn_dim": 512,
        "policy_dim": 64,
    },
    "medium": {
        "num_layers": 8,
        "d_model": 256,
        "num_heads": 8,
        "ffn_dim": 768,
        "policy_dim": 64,
    },
    "large": {
        "num_layers": 8,
        "d_model": 384,
        "num_heads": 8,
        "ffn_dim": 1152,
        "policy_dim": 96,
    },
}

# Material weights for optional pure-MCTS baseline heuristic (in pawn units)
_MATERIAL_WEIGHTS = (0.0, 9.0, 5.0, 3.0, 1.0)  # K, Q, R, N, P


def select_device(prefer: str = "auto") -> torch.device:
    if prefer == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if prefer == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(
            "PyTorch MPS backend was requested but is not available in this environment."
        )
    return torch.device(prefer)


class RMSNorm(nn.Module):
    """Dtype-clean RMSNorm: variance reduction in fp32, output in input dtype."""

    def __init__(self, dim: int, eps: float = RMS_NORM_EPS) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * rms).to(orig_dtype) * self.weight.to(orig_dtype)


class BidirectionalSelfAttentionPosBias(nn.Module):
    """Full bidirectional multi-head self-attention with per-head 36x36 positional bias table."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        height: int = HEIGHT,
        width: int = WIDTH,
        *,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5
        self.qk_norm = qk_norm

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        if qk_norm:
            self.q_norm: RMSNorm | None = RMSNorm(self.head_dim)
            self.k_norm: RMSNorm | None = RMSNorm(self.head_dim)
        else:
            self.q_norm = None
            self.k_norm = None

        seq_len = height * width
        # Learnable per-head 36x36 pairwise square bias table, initialized with N(0, 0.02^2).
        self.pos_bias = nn.Parameter(torch.empty(1, num_heads, seq_len, seq_len))
        nn.init.normal_(self.pos_bias, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # Full bidirectional attention across all 36 square tokens + per-head 36x36 bias
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores + self.pos_bias.to(scores.dtype)
        attn = torch.softmax(scores.float(), dim=-1).to(v.dtype)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.o_proj(out)


class FeedForward(nn.Module):
    """Configurable Transformer FFN: 3-matrix SwiGLU or 2-matrix activation FFN."""

    def __init__(self, d_model: int, ffn_dim: int, activation: str = DEFAULT_ACTIVATION) -> None:
        super().__init__()
        self.activation = _validate_activation(activation)
        if self.activation == "swiglu":
            self.gate_proj: nn.Linear | None = nn.Linear(d_model, ffn_dim, bias=False)
        else:
            self.gate_proj = None
        self.up_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gate_proj is not None:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return self.down_proj(_apply_ffn_activation(self.up_proj(x), self.activation))


class SwiGLU(FeedForward):
    """Backwards-compatible alias for the 3-matrix SwiGLU feed-forward block."""

    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__(d_model=d_model, ffn_dim=ffn_dim, activation="swiglu")


class TransformerDecoderBlock(nn.Module):
    """Pre-norm (or Sandwich-norm) decoder-only block with bidirectional full self-attention."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        activation: str = DEFAULT_ACTIVATION,
        *,
        qk_norm: bool = True,
        sandwich_norm: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = BidirectionalSelfAttentionPosBias(
            d_model=d_model,
            num_heads=num_heads,
            qk_norm=qk_norm,
        )
        self.post_attn_norm: RMSNorm | None = RMSNorm(d_model) if sandwich_norm else None
        self.norm2 = RMSNorm(d_model)
        self.ffn = FeedForward(d_model=d_model, ffn_dim=ffn_dim, activation=activation)
        self.post_ffn_norm: RMSNorm | None = RMSNorm(d_model) if sandwich_norm else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a_out = self.attn(self.norm1(x))
        if self.post_attn_norm is not None:
            a_out = self.post_attn_norm(a_out)
        h = x + a_out
        f_out = self.ffn(self.norm2(h))
        if self.post_ffn_norm is not None:
            f_out = self.post_ffn_norm(f_out)
        return h + f_out


class LosAlamosTransformerNet(nn.Module):
    """Bidirectional decoder-only Transformer taking [B, 10, 6, 6] inputs."""

    def __init__(
        self,
        in_channels: int = IN_CHANNELS,
        num_layers: int = 4,
        d_model: int = 128,
        num_heads: int = 4,
        ffn_dim: int = 384,
        policy_dim: int = 64,
        num_actions: int = NUM_ACTIONS,
        activation: str = DEFAULT_ACTIVATION,
        value_channels: int = 32,
        value_hidden: int = 128,
        *,
        stem_type: str = DEFAULT_STEM_TYPE,
        stem_hidden: int = DEFAULT_STEM_HIDDEN,
        qk_norm: bool = True,
        draw_input: bool | str = DEFAULT_DRAW_INPUT,
        sandwich_norm: bool = True,
        value_head: str = DEFAULT_VALUE_HEAD,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if stem_type not in SUPPORTED_STEM_TYPES:
            raise ValueError(
                f"Unsupported stem_type {stem_type!r}. Choices: {list(SUPPORTED_STEM_TYPES)}"
            )
        if value_head not in SUPPORTED_VALUE_HEADS:
            raise ValueError(
                f"Unsupported value_head {value_head!r}. Choices: {list(SUPPORTED_VALUE_HEADS)}"
            )
        self.activation = _validate_activation(activation)
        self.in_channels = in_channels
        self.num_layers = num_layers
        self.d_model = d_model
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.policy_dim = policy_dim
        self.num_actions = num_actions
        self.value_channels = value_channels
        self.value_hidden = value_hidden
        self.stem_type = stem_type
        self.stem_hidden = stem_hidden
        self.qk_norm = qk_norm
        self.draw_input: str | bool = _normalize_draw_input(draw_input)
        self.sandwich_norm = bool(sandwich_norm)
        self.value_head = value_head

        if stem_type == "coord_mlp":
            self.input_proj: nn.Linear | None = None
            self.pos_emb: nn.Parameter | None = None
            half_w = (WIDTH - 1) / 2.0
            half_h = (HEIGHT - 1) / 2.0
            coords = torch.tensor(
                [
                    [((sq % WIDTH) - half_w) / half_w, ((sq // WIDTH) - half_h) / half_h]
                    for sq in range(NUM_SQUARES)
                ],
                dtype=torch.float32,
            ).unsqueeze(0)  # [1, 36, 2] in {-1.0, -0.6, -0.2, +0.2, +0.6, +1.0}^2
            self.register_buffer("coord_grid", coords, persistent=False)
            draw_channels = (
                2 if self.draw_input == "2ch" else (NUM_SQUARES if self.draw_input == "36ch" else 0)
            )
            stem_in_dim = in_channels + 3 + draw_channels
            self.stem_fc1: nn.Linear | None = nn.Linear(stem_in_dim, stem_hidden, bias=True)
            self.stem_fc2: nn.Linear | None = nn.Linear(stem_hidden, d_model, bias=True)
        else:
            self.stem_fc1 = None
            self.stem_fc2 = None
            self.input_proj = nn.Linear(in_channels, d_model)
            self.pos_emb = nn.Parameter(torch.empty(1, NUM_SQUARES, d_model))

        self.blocks = nn.ModuleList(
            [
                TransformerDecoderBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    activation=self.activation,
                    qk_norm=self.qk_norm,
                    sandwich_norm=self.sandwich_norm,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)

        # Bilinear query-key policy head mapped cleanly onto the 740 geometric actions
        self.policy_from = nn.Linear(d_model, policy_dim, bias=True)
        self.policy_to = nn.Linear(d_model, policy_dim, bias=True)
        flat_indices = torch.tensor(
            [m.from_sq * NUM_SQUARES + m.to_sq for m in ACTION_TO_MOVE],
            dtype=torch.long,
        )
        self.register_buffer("action_flat_indices", flat_indices, persistent=False)
        self.action_bias = nn.Parameter(torch.zeros(num_actions))
        self.policy_scale = policy_dim ** -0.5

        # Per-square bottleneck + flatten value head (spatial_tanh scalar or legacy spatial_wdl)
        self.value_sq_proj = nn.Linear(d_model, value_channels, bias=True)
        self.value_fc1 = nn.Linear(NUM_SQUARES * value_channels, value_hidden, bias=True)
        val_out_dim = 1 if self.value_head == "spatial_tanh" else 3
        self.value_fc2 = nn.Linear(value_hidden, val_out_dim, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        # Pre-Norm Transformer scaled Xavier (Glorot) initialization.
        # Note: intentionally only re-inits nn.Linear + stem/pos_emb so pos_bias keeps N(0, 0.02^2).
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight, gain=1.0)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

        # Compensate for sparse one-hot board tokens on the input stem.
        if self.stem_type == "coord_mlp":
            assert self.stem_fc1 is not None and self.stem_fc2 is not None
            base_dim = self.in_channels + 3
            nn.init.normal_(self.stem_fc1.weight[:, :base_dim], mean=0.0, std=0.6)
            if self.draw_input == "2ch":
                nn.init.normal_(self.stem_fc1.weight[:, base_dim:], mean=0.0, std=0.5)
            elif self.draw_input == "36ch":
                nn.init.normal_(self.stem_fc1.weight[:, base_dim:], mean=0.0, std=0.2)
            nn.init.xavier_uniform_(self.stem_fc2.weight, gain=2.0)
        else:
            assert self.input_proj is not None and self.pos_emb is not None
            nn.init.normal_(self.input_proj.weight, mean=0.0, std=0.5)
            nn.init.normal_(self.pos_emb, mean=0.0, std=0.5)

        # Bound residual stream variance across depth with 1/sqrt(2L) scaling.
        res_gain = (2.0 * self.num_layers) ** -0.5
        for block in self.blocks:
            if block.post_attn_norm is not None and block.post_ffn_norm is not None:
                nn.init.constant_(block.post_attn_norm.weight, res_gain)
                nn.init.constant_(block.post_ffn_norm.weight, res_gain)
            else:
                nn.init.xavier_uniform_(block.attn.o_proj.weight, gain=res_gain)
                nn.init.xavier_uniform_(block.ffn.down_proj.weight, gain=res_gain)

        # Quiet Xavier readout gains so Epoch-0 MCTS starts unbiased without killing gradients.
        nn.init.xavier_uniform_(self.policy_from.weight, gain=0.25)
        nn.init.xavier_uniform_(self.policy_to.weight, gain=0.25)
        nn.init.xavier_uniform_(self.value_fc2.weight, gain=0.05)

    def embed_tokens(
        self,
        tokens: torch.Tensor,
        draw_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.stem_type == "coord_mlp":
            assert self.stem_fc1 is not None and self.stem_fc2 is not None
            bsz = tokens.shape[0]
            empty = 1.0 - tokens.sum(dim=-1, keepdim=True)  # [B, 36, 1]
            coords = self.coord_grid.to(dtype=tokens.dtype).expand(bsz, -1, -1)
            if self.draw_input:
                r_flat = torch.zeros(
                    (bsz, NUM_SQUARES * NUM_SQUARES),
                    dtype=tokens.dtype,
                    device=tokens.device,
                )
                if draw_mask is not None:
                    idx = self.action_flat_indices.unsqueeze(0).expand(bsz, -1)
                    r_flat.scatter_(1, idx, draw_mask.to(dtype=tokens.dtype))
                r_mat = r_flat.view(bsz, NUM_SQUARES, NUM_SQUARES)  # [B, 36 (from), 36 (to)]
                if self.draw_input == "2ch":
                    draw_from = r_mat.amax(dim=-1, keepdim=True)  # [B, 36, 1] in {0, 1}
                    draw_to = r_mat.amax(dim=-2).unsqueeze(-1)  # [B, 36, 1] in {0, 1}
                    stem_in = torch.cat([empty, tokens, coords, draw_from, draw_to], dim=-1)  # [B, 36, 15]
                else:
                    stem_in = torch.cat([empty, tokens, coords, r_mat], dim=-1)  # [B, 36, 49]
            else:
                stem_in = torch.cat([empty, tokens, coords], dim=-1)  # [B, 36, 13]
            return self.stem_fc2(F.silu(self.stem_fc1(stem_in)))
        assert self.input_proj is not None and self.pos_emb is not None
        return self.input_proj(tokens) + self.pos_emb.to(tokens.dtype)

    def forward(
        self,
        x: torch.Tensor,
        *,
        draw_mask: torch.Tensor | None = None,
        return_wdl: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Keep external input shape as [B, 10, 6, 6]
        bsz = x.shape[0]
        tokens = x.permute(0, 2, 3, 1).reshape(bsz, NUM_SQUARES, self.in_channels)
        h = self.embed_tokens(tokens, draw_mask=draw_mask)

        for block in self.blocks:
            h = block(h)
        h = self.final_norm(h)

        # Bilinear policy head (keep dtype consistent in pure bf16 inference)
        q_from = self.policy_from(h)  # [B, 36, policy_dim]
        k_to = self.policy_to(h)  # [B, 36, policy_dim]
        grid_logits = torch.matmul(q_from, k_to.transpose(-2, -1)) * self.policy_scale  # [B, 36, 36]
        policy_logits = (
            grid_logits.reshape(bsz, NUM_SQUARES * NUM_SQUARES).index_select(1, self.action_flat_indices)
            + self.action_bias.to(grid_logits.dtype)
        )

        # Per-square bottleneck + flatten value head (spatial_tanh scalar or legacy spatial_wdl)
        v_sq = _apply_value_activation(self.value_sq_proj(h), self.activation)  # [B, 36, C_v]
        v_flat = v_sq.reshape(bsz, NUM_SQUARES * self.value_channels)
        v_hid = _apply_value_activation(self.value_fc1(v_flat), self.activation)
        v_out = self.value_fc2(v_hid)  # [B, 1] for spatial_tanh or [B, 3] for spatial_wdl
        if self.value_head == "spatial_tanh":
            value = torch.tanh(v_out.float()).to(h.dtype)  # [B, 1] in (-1, 1)
        else:
            wdl_probs = torch.softmax(v_out.float(), dim=-1)
            value = (wdl_probs[:, 2:3] - wdl_probs[:, 0:1]).to(h.dtype)  # [B, 1] in [-1, 1]
        if return_wdl:
            return policy_logits, value, v_out
        return policy_logits, value

    def forward_flops_per_pos(self) -> int:
        """Analytical forward MAC->FLOPs (1 MAC = 2 FLOPs) for one 36-token board position."""
        s = NUM_SQUARES
        d = self.d_model
        ffn_mats = 3 if self.activation == "swiglu" else 2

        if self.stem_type == "coord_mlp":
            draw_channels = (
                2 if self.draw_input == "2ch" else (NUM_SQUARES if self.draw_input == "36ch" else 0)
            )
            stem_in_dim = self.in_channels + 3 + draw_channels
            input_flops = 2 * s * (stem_in_dim * self.stem_hidden + self.stem_hidden * d)
        else:
            input_flops = 2 * s * self.in_channels * d
        attn_qkv_o = 4 * (2 * s * d * d)
        attn_matmuls = 2 * (2 * s * s * d)
        ffn_flops = ffn_mats * (2 * s * d * self.ffn_dim)
        layers_flops = self.num_layers * (attn_qkv_o + attn_matmuls + ffn_flops)
        policy_flops = 2 * (2 * s * d * self.policy_dim) + (2 * s * s * self.policy_dim)
        val_out_dim = 1 if self.value_head == "spatial_tanh" else 3
        value_flops = (
            (2 * s * d * self.value_channels)
            + (2 * s * self.value_channels * self.value_hidden)
            + (2 * self.value_hidden * val_out_dim)
        )
        return input_flops + layers_flops + policy_flops + value_flops

    def config(self) -> dict[str, int | str | bool]:
        return {
            "arch": "transformer",
            "pos_encoding": "bias_36x36",
            "value_head": self.value_head,
            "init": "xavier",
            "stem_type": self.stem_type,
            "stem_hidden": self.stem_hidden,
            "qk_norm": bool(self.qk_norm),
            "sandwich_norm": bool(self.sandwich_norm),
            "draw_input": self.draw_input,
            "activation": self.activation,
            "in_channels": self.in_channels,
            "num_layers": self.num_layers,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "ffn_dim": self.ffn_dim,
            "policy_dim": self.policy_dim,
            "num_actions": self.num_actions,
            "value_channels": self.value_channels,
            "value_hidden": self.value_hidden,
        }

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def from_config(cls, cfg: dict[str, int | str | bool]) -> "LosAlamosTransformerNet":
        return cls(
            in_channels=int(cfg["in_channels"]),
            num_layers=int(cfg["num_layers"]),
            d_model=int(cfg["d_model"]),
            num_heads=int(cfg["num_heads"]),
            ffn_dim=int(cfg["ffn_dim"]),
            policy_dim=int(cfg["policy_dim"]),
            num_actions=int(cfg["num_actions"]),
            activation=str(cfg.get("activation", "relu2")),
            value_channels=int(cfg.get("value_channels", 32)),
            value_hidden=int(cfg.get("value_hidden", 128)),
            stem_type=str(cfg.get("stem_type", "pos_emb")),
            stem_hidden=int(cfg.get("stem_hidden", 64)),
            qk_norm=bool(cfg.get("qk_norm", False)),
            draw_input=cfg.get("draw_input", False),
            sandwich_norm=bool(cfg.get("sandwich_norm", False)),
            value_head=str(cfg.get("value_head", "spatial_wdl")),
        )

    @classmethod
    def from_preset(
        cls,
        preset: str = "fast",
        *,
        activation: str = DEFAULT_ACTIVATION,
        ffn_dim_override: int | None = None,
        stem_type: str = DEFAULT_STEM_TYPE,
        stem_hidden: int = DEFAULT_STEM_HIDDEN,
        qk_norm: bool = True,
        draw_input: bool | str = DEFAULT_DRAW_INPUT,
        sandwich_norm: bool = True,
        value_head: str = DEFAULT_VALUE_HEAD,
    ) -> "LosAlamosTransformerNet":
        if preset not in MODEL_PRESETS:
            raise ValueError(f"Unknown model preset {preset!r}. Choices: {list(MODEL_PRESETS)}")
        cfg = MODEL_PRESETS[preset]
        return cls(
            num_layers=cfg["num_layers"],
            d_model=cfg["d_model"],
            num_heads=cfg["num_heads"],
            ffn_dim=int(ffn_dim_override) if ffn_dim_override is not None else cfg["ffn_dim"],
            policy_dim=cfg["policy_dim"],
            activation=activation,
            stem_type=stem_type,
            stem_hidden=stem_hidden,
            qk_norm=qk_norm,
            draw_input=draw_input,
            sandwich_norm=sandwich_norm,
            value_head=value_head,
        )


# Clean alias matching existing imports across the repo
LosAlamosZeroNet = LosAlamosTransformerNet


def save_checkpoint(
    path: Path,
    model: LosAlamosTransformerNet,
    *,
    iteration: int = 0,
    optimizer_state: dict | None = None,
    metadata: dict | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_config": model.config(),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "iteration": iteration,
        "metadata": metadata or {},
    }
    if optimizer_state is not None:
        payload["optimizer_state"] = optimizer_state
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)
    return path


def load_checkpoint(
    path: Path,
    device: torch.device | None = None,
) -> tuple[LosAlamosTransformerNet, dict]:
    target_device = device or torch.device("cpu")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = payload["model_config"]
    if (
        cfg.get("arch") != "transformer"
        or cfg.get("pos_encoding") != "bias_36x36"
        or cfg.get("value_head") not in SUPPORTED_VALUE_HEADS
    ):
        raise ValueError(
            f"Checkpoint {path} has unsupported config "
            f"(arch={cfg.get('arch', 'resnet')!r}, pos_encoding={cfg.get('pos_encoding', 'rope')!r}, "
            f"value_head={cfg.get('value_head', 'pool_tanh')!r}); "
            f"expected arch='transformer', pos_encoding='bias_36x36', and value_head in {list(SUPPORTED_VALUE_HEADS)}."
        )
    model = LosAlamosTransformerNet.from_config(cfg)
    model.load_state_dict(payload["state_dict"])
    model.to(target_device)
    model.eval()
    info = {
        "iteration": int(payload.get("iteration", 0)),
        "metadata": payload.get("metadata", {}),
        "model_config": cfg,
        "optimizer_state": payload.get("optimizer_state"),
    }
    return model, info


@dataclass(frozen=True, slots=True)
class EvalRequest:
    board: Board
    player: Player
    draw_actions: tuple[int, ...] = ()

    def cache_key(self) -> tuple[int, int, tuple[int, ...]]:
        return (self.board.zobrist, int(self.player), self.draw_actions)


@dataclass(slots=True)
class InFlightBatch:
    """Handle for an asynchronous GPU inference batch submitted prior to .cpu() sync."""

    results: list[tuple[np.ndarray, float] | None]
    miss_indices: list[int]
    miss_keys: list[tuple[int, int]]
    logits_t: torch.Tensor | None = None
    values_t: torch.Tensor | None = None


class EvalCache:
    """LRU cache for NN leaf evaluations keyed by (board.zobrist, player)."""

    def __init__(self, max_size: int = 50_000) -> None:
        self.max_size = max_size
        self._store: OrderedDict[tuple[int, int], tuple[np.ndarray, float]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[int, int]) -> tuple[np.ndarray, float] | None:
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
            self.hits += 1
            return val
        self.misses += 1
        return None

    def put(self, key: tuple[int, int], logits: np.ndarray, value: float) -> None:
        if self.max_size <= 0:
            return
        if key in self._store:
            self._store.move_to_end(key)
            self._store[key] = (logits, value)
            return
        self._store[key] = (logits, value)
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._store)


class LeafEvaluator(Protocol):
    def evaluate_batch(self, requests: Sequence[EvalRequest]) -> list[tuple[np.ndarray, float]]:
        ...

    def submit_batch(self, requests: Sequence[EvalRequest]) -> InFlightBatch:
        ...

    def finish_batch(self, batch: InFlightBatch) -> list[tuple[np.ndarray, float]]:
        ...

    def clear_cache(self) -> None:
        ...


class NeuralEvaluator:
    """Batched PyTorch inference evaluator with pure bf16 MPS inference & async submit/finish."""

    def __init__(
        self,
        model: LosAlamosTransformerNet,
        device: torch.device,
        cache: EvalCache | None = None,
        use_bf16: bool | None = None,
    ) -> None:
        self.model = model
        self.device = device
        self.cache = cache if cache is not None else EvalCache(max_size=50_000)
        self.use_bf16 = (device.type in ("mps", "cuda")) if use_bf16 is None else (
            bool(use_bf16) and device.type in ("mps", "cuda")
        )
        self.infer_dtype = torch.bfloat16 if self.use_bf16 else torch.float32
        self.gpu_batches = 0
        self.gpu_positions = 0

        self.model.to(self.device)
        self.model.eval()
        if self.use_bf16:
            cfg = self.model.config()
            self.infer_model = LosAlamosTransformerNet.from_config(cfg)
            self.infer_model.load_state_dict({k: v.detach().cpu() for k, v in self.model.state_dict().items()})
            self.infer_model.to(self.device, dtype=torch.bfloat16)
            self.infer_model.eval()
        else:
            self.infer_model = self.model

    def sync_weights(self, master_model: LosAlamosTransformerNet | None = None) -> None:
        """Refresh the bf16 inference mirror from fp32 master weights and clear EvalCache."""
        src = master_model if master_model is not None else self.model
        if self.use_bf16:
            self.infer_model.load_state_dict({k: v.detach().cpu() for k, v in src.state_dict().items()})
            self.infer_model.to(self.device, dtype=torch.bfloat16)
            self.infer_model.eval()
        elif src is not self.model:
            self.model.load_state_dict({k: v.detach().cpu() for k, v in src.state_dict().items()})
            self.model.to(self.device)
            self.model.eval()
            self.infer_model = self.model
        self.clear_cache()

    def clear_cache(self) -> None:
        self.cache.clear()
        self.gpu_batches = 0
        self.gpu_positions = 0

    def submit_batch(self, requests: Sequence[EvalRequest]) -> InFlightBatch:
        n = len(requests)
        if n == 0:
            return InFlightBatch(results=[], miss_indices=[], miss_keys=[])

        results: list[tuple[np.ndarray, float] | None] = [None] * n
        miss_indices: list[int] = []
        miss_keys: list[tuple[int, int]] = []
        miss_u8: list[np.ndarray] = []

        for i, req in enumerate(requests):
            key = req.cache_key()
            cached = self.cache.get(key)
            if cached is not None:
                results[i] = cached
            else:
                miss_indices.append(i)
                miss_keys.append(key)
                miss_u8.append(encode_state_uint8(req.board, req.player))

        if not miss_indices:
            return InFlightBatch(results=results, miss_indices=[], miss_keys=[])

        batch_np = np.stack(miss_u8, axis=0)
        batch_t = torch.from_numpy(batch_np).to(self.device, dtype=self.infer_dtype)
        with torch.inference_mode():
            if self.infer_model.draw_input:
                draw_np = np.zeros((len(miss_indices), NUM_ACTIONS), dtype=np.uint8)
                for j, req_idx in enumerate(miss_indices):
                    d_acts = requests[req_idx].draw_actions
                    if d_acts:
                        draw_np[j, list(d_acts)] = 1
                draw_t = torch.from_numpy(draw_np).to(self.device, dtype=self.infer_dtype)
                logits_t, values_t = self.infer_model(batch_t, draw_mask=draw_t)
            else:
                logits_t, values_t = self.infer_model(batch_t)
        self.gpu_batches += 1
        self.gpu_positions += len(miss_indices)
        return InFlightBatch(
            results=results,
            miss_indices=miss_indices,
            miss_keys=miss_keys,
            logits_t=logits_t,
            values_t=values_t,
        )

    def finish_batch(self, batch: InFlightBatch) -> list[tuple[np.ndarray, float]]:
        if batch.logits_t is not None and batch.values_t is not None and batch.miss_indices:
            logits_np = batch.logits_t.float().detach().cpu().numpy().astype(np.float32, copy=False)
            values_np = batch.values_t.float().detach().cpu().numpy().reshape(-1)
            for j, req_idx in enumerate(batch.miss_indices):
                entry = (logits_np[j], float(values_np[j]))
                self.cache.put(batch.miss_keys[j], entry[0], entry[1])
                batch.results[req_idx] = entry
        return [r for r in batch.results if r is not None]

    def evaluate_batch(self, requests: Sequence[EvalRequest]) -> list[tuple[np.ndarray, float]]:
        return self.finish_batch(self.submit_batch(requests))


def material_heuristic(board: Board, player: Player) -> float:
    """Fast bounded material score in (-1, 1) from `player`'s perspective."""
    diff = 0.0
    for val in board.squares:
        if val == EMPTY:
            continue
        if val <= NUM_PIECE_TYPES:
            pt = val - 1
            diff += _MATERIAL_WEIGHTS[pt]
        else:
            pt = val - 1 - NUM_PIECE_TYPES
            diff -= _MATERIAL_WEIGHTS[pt]
    if player == Player.BLACK:
        diff = -diff
    return math.tanh(diff / 10.0)


class UniformEvaluator:
    """Untrained baseline evaluator (uniform policy + optional material heuristic value)."""

    def __init__(self, use_material_value: bool = True) -> None:
        self.use_material_value = use_material_value
        self._zero_logits = np.zeros(NUM_ACTIONS, dtype=np.float32)
        self.gpu_batches = 0
        self.gpu_positions = 0

    def clear_cache(self) -> None:
        return None

    def submit_batch(self, requests: Sequence[EvalRequest]) -> InFlightBatch:
        out = self.evaluate_batch(requests)
        return InFlightBatch(results=list(out), miss_indices=[], miss_keys=[])

    def finish_batch(self, batch: InFlightBatch) -> list[tuple[np.ndarray, float]]:
        return [r for r in batch.results if r is not None]

    def evaluate_batch(self, requests: Sequence[EvalRequest]) -> list[tuple[np.ndarray, float]]:
        out: list[tuple[np.ndarray, float]] = []
        for req in requests:
            val = material_heuristic(req.board, req.player) if self.use_material_value else 0.0
            out.append((self._zero_logits, val))
        return out
