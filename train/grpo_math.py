"""Pure math/bookkeeping helpers for GRPO training. No MLX imports: everything
here is plain Python/NumPy so it is unit-testable without Apple-Silicon deps
(the differentiable loss itself lives in grpo_v22.py, built from MLX ops).
"""
from __future__ import annotations

import numpy as np


def group_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """GRPO group-relative advantages: (r - mean) / (std + eps), computed within
    one prompt's candidate group. If every candidate got the same reward there is
    no learning signal — return zeros rather than dividing noise by ~0."""
    r = np.asarray(rewards, dtype=np.float64)
    std = float(r.std())
    if std < eps:
        return [0.0] * len(rewards)
    return list((r - r.mean()) / (std + eps))


def response_target_span(prompt_len: int, total_len: int) -> tuple[int, int]:
    """Span of RESPONSE positions in the shifted-targets frame.

    With inputs = tokens[:-1] and targets = tokens[1:], the response tokens
    (indices [prompt_len, total_len) of the full sequence) sit at target indices
    [prompt_len - 1, total_len - 1). The prompt never contributes to the loss."""
    if prompt_len < 1 or total_len <= prompt_len:
        return (0, 0)
    return (prompt_len - 1, total_len - 1)
