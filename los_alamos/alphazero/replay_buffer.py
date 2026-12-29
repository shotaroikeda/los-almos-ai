"""Circular Replay Buffer storing uint8 (10, 6, 6) states, (740,) policies, legal masks, and values."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from los_alamos.alphazero.encoding import IN_CHANNELS
from los_alamos.engine import HEIGHT, NUM_ACTIONS, WIDTH

PACKED_ACTION_BYTES = (NUM_ACTIONS + 7) // 8  # 93 bytes for 740-bit masks


def _pack_action_mask(mask: np.ndarray | None) -> np.ndarray:
    if mask is None:
        return np.zeros((PACKED_ACTION_BYTES,), dtype=np.uint8)
    packed = np.packbits((mask > 0).astype(np.uint8), axis=-1)
    return packed[:PACKED_ACTION_BYTES]


def _unpack_action_masks(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed, axis=-1)[:, :NUM_ACTIONS].astype(np.uint8, copy=False)


class ReplayBuffer:
    def __init__(self, capacity: int = 25_000) -> None:
        self.capacity = capacity
        self.states = np.zeros((capacity, IN_CHANNELS, HEIGHT, WIDTH), dtype=np.uint8)
        self.policies = np.zeros((capacity, NUM_ACTIONS), dtype=np.float32)
        self.legal_masks = np.zeros((capacity, NUM_ACTIONS), dtype=np.uint8)
        self.draw_masks_packed = np.zeros((capacity, PACKED_ACTION_BYTES), dtype=np.uint8)
        self.values = np.zeros((capacity,), dtype=np.float32)
        self.surprises = np.full((capacity,), -1.0, dtype=np.float32)
        self.size = 0
        self.write_idx = 0

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        state_u8: np.ndarray,
        policy: np.ndarray,
        legal_mask: np.ndarray,
        value: float,
        draw_mask: np.ndarray | None = None,
        surprise: float = -1.0,
    ) -> None:
        self.states[self.write_idx] = state_u8
        self.policies[self.write_idx] = policy
        self.legal_masks[self.write_idx] = legal_mask
        self.draw_masks_packed[self.write_idx] = _pack_action_mask(draw_mask)
        self.values[self.write_idx] = value
        self.surprises[self.write_idx] = float(surprise)
        self.write_idx = (self.write_idx + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def extend(self, samples: list[tuple]) -> None:
        for item in samples:
            if len(item) == 6:
                state_u8, policy, legal_mask, value, draw_mask, surprise = item
                self.add(state_u8, policy, legal_mask, value, draw_mask=draw_mask, surprise=surprise)
            elif len(item) == 5:
                state_u8, policy, legal_mask, value, draw_mask = item
                self.add(state_u8, policy, legal_mask, value, draw_mask=draw_mask)
            else:
                state_u8, policy, legal_mask, value = item
                self.add(state_u8, policy, legal_mask, value, draw_mask=None)

    def mean_surprise(self) -> float:
        if self.size == 0:
            return 0.0
        s = self.surprises[: self.size]
        valid = s >= 0.0
        if not np.any(valid):
            return 0.0
        return float(np.mean(s[valid]))

    def build_sampling_probs(
        self,
        surprise_weight: float = 0.0,
        surprise_cap_mult: float = 5.0,
    ) -> np.ndarray | None:
        """Compute KataGo-style policy-surprise sampling distribution over active buffer slots."""
        if self.size == 0 or surprise_weight <= 0.0:
            return None
        s = self.surprises[: self.size].astype(np.float64, copy=True)
        valid = s >= 0.0
        if not np.any(valid):
            return None
        if not np.all(valid):
            s[~valid] = float(np.mean(s[valid]))
        mean_raw = max(1e-6, float(np.mean(s)))
        cap = max(1.0, float(surprise_cap_mult) * mean_raw)
        s_clip = np.minimum(np.maximum(s, 0.0), cap)
        s_mean = max(1e-6, float(np.mean(s_clip)))
        alpha = min(1.0, max(0.0, float(surprise_weight)))
        weights = (1.0 - alpha) + alpha * (s_clip / s_mean)
        total = float(np.sum(weights))
        if total <= 0.0 or not np.isfinite(total):
            return None
        return (weights / total).astype(np.float64)

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator | None = None,
        *,
        return_draw_masks: bool = False,
        probs: np.ndarray | None = None,
        return_surprises: bool = False,
    ) -> tuple[np.ndarray, ...]:
        if self.size == 0:
            raise ValueError("Cannot sample from an empty replay buffer")
        gen = rng if rng is not None else np.random.default_rng()
        replace = batch_size > self.size
        if probs is not None:
            replace = replace or (int(np.count_nonzero(probs > 0)) < batch_size)
            indices = gen.choice(self.size, size=batch_size, replace=replace, p=probs)
        else:
            indices = gen.choice(self.size, size=batch_size, replace=replace)
        out: list[np.ndarray] = [
            self.states[indices],
            self.policies[indices],
            self.legal_masks[indices],
            self.values[indices],
        ]
        if return_draw_masks:
            out.append(_unpack_action_masks(self.draw_masks_packed[indices]))
        if return_surprises:
            out.append(self.surprises[indices])
        return tuple(out)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(
            tmp_path,
            capacity=np.array([self.capacity], dtype=np.int64),
            size=np.array([self.size], dtype=np.int64),
            write_idx=np.array([self.write_idx], dtype=np.int64),
            states=self.states[: self.size],
            policies=self.policies[: self.size],
            legal_masks=self.legal_masks[: self.size],
            draw_masks_packed=self.draw_masks_packed[: self.size],
            values=self.values[: self.size],
            surprises=self.surprises[: self.size],
        )
        tmp_path.replace(path)
        return path

    @classmethod
    def load(cls, path: Path, capacity: int | None = None) -> "ReplayBuffer":
        data = np.load(path)
        stored_cap = int(data["capacity"][0])
        stored_size = int(data["size"][0])
        stored_write_idx = int(data["write_idx"][0]) if "write_idx" in data else (stored_size % stored_cap)
        cap = capacity if capacity is not None else stored_cap
        buf = cls(capacity=cap)
        n = min(stored_size, cap)

        states = data["states"][:stored_size]
        policies = data["policies"][:stored_size]
        if "legal_masks" in data:
            legal_masks = data["legal_masks"][:stored_size]
        else:
            legal_masks = (policies > 0).astype(np.uint8)
        if "draw_masks_packed" in data:
            draw_masks_packed = data["draw_masks_packed"][:stored_size]
        else:
            draw_masks_packed = np.zeros((stored_size, PACKED_ACTION_BYTES), dtype=np.uint8)
        values = data["values"][:stored_size]
        if "surprises" in data:
            surprises = data["surprises"][:stored_size]
        else:
            surprises = np.full((stored_size,), -1.0, dtype=np.float32)

        if stored_size == stored_cap and cap == stored_cap:
            # Exact-capacity wrapped ring buffer: preserve physical layout & write_idx pointer
            buf.states[:n] = states[:n]
            buf.policies[:n] = policies[:n]
            buf.legal_masks[:n] = legal_masks[:n]
            buf.draw_masks_packed[:n] = draw_masks_packed[:n]
            buf.values[:n] = values[:n]
            buf.surprises[:n] = surprises[:n]
            buf.size = n
            buf.write_idx = stored_write_idx % cap
        elif stored_size == stored_cap:
            # Unroll chronologically before slicing the most recent `n` samples
            w = stored_write_idx % stored_cap
            buf.states[:n] = np.concatenate([states[w:stored_size], states[:w]], axis=0)[-n:]
            buf.policies[:n] = np.concatenate([policies[w:stored_size], policies[:w]], axis=0)[-n:]
            buf.legal_masks[:n] = np.concatenate([legal_masks[w:stored_size], legal_masks[:w]], axis=0)[-n:]
            buf.draw_masks_packed[:n] = np.concatenate(
                [draw_masks_packed[w:stored_size], draw_masks_packed[:w]], axis=0
            )[-n:]
            buf.values[:n] = np.concatenate([values[w:stored_size], values[:w]], axis=0)[-n:]
            buf.surprises[:n] = np.concatenate([surprises[w:stored_size], surprises[:w]], axis=0)[-n:]
            buf.size = n
            buf.write_idx = n % cap
        else:
            buf.states[:n] = states[-n:]
            buf.policies[:n] = policies[-n:]
            buf.legal_masks[:n] = legal_masks[-n:]
            buf.draw_masks_packed[:n] = draw_masks_packed[-n:]
            buf.values[:n] = values[-n:]
            buf.surprises[:n] = surprises[-n:]
            buf.size = n
            buf.write_idx = n % cap
        return buf
