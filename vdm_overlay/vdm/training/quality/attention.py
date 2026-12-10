# Copyright 2026 Visual Jev contributors.
# Licensed under the Apache License, Version 2.0.
"""Two-way (bidirectional) attention over a prompt.

H2O-Lightning trains the full-attention layers so the answer position sees the
record, the question and the options in both directions. Qwen3-VL has only
full-attention layers, so the same pattern is a non-causal mask over the real
tokens. Padding stays blocked. A positive temperature later cannot change
which option wins; this mask is only about what the readout is allowed to see.
"""
from __future__ import annotations

import numpy as np


def bidirectional_keep(real_mask: np.ndarray) -> np.ndarray:
    """Return a boolean attention keep-mask of shape [B, L, L].

    ``real_mask`` is [B, L], true where the token is content rather than padding.
    Content tokens may attend to every content token. A padding query or key
    is blocked, so the mask is symmetric.
    """
    real = np.asarray(real_mask).astype(bool)
    if real.ndim != 2:
        raise ValueError("real_mask must be [batch, length]")
    keep = real[:, None, :] & real[:, :, None]
    return keep


def mask_is_bidirectional(keep: np.ndarray, real_mask: np.ndarray) -> bool:
    """The property the serving build relies on: full attention, padding excluded."""
    real = np.asarray(real_mask).astype(bool)
    keep = np.asarray(keep).astype(bool)
    if keep.shape != (real.shape[0], real.shape[1], real.shape[1]):
        return False
    if not np.array_equal(keep, np.swapaxes(keep, 1, 2)):
        return False
    for b in range(real.shape[0]):
        content = np.where(real[b])[0]
        pad = np.where(~real[b])[0]
        if content.size and not keep[b][np.ix_(content, content)].all():
            return False
        if pad.size and keep[b][:, pad].any():
            return False
        if pad.size and keep[b][pad, :].any():
            return False
    return True
