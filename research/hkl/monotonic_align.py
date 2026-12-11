"""Monotonic alignment search (MAS) for VITS training, with no compile step.

finetune-hf-vits ships a Cython kernel (``monotonic_align/core.pyx``) that needs a C
compiler on every machine. This module ports the identical dynamic programme to numba
(JIT-compiled on first use) and falls back to the Cython build when it is importable.
``maximum_path`` has the same signature as the Cython wrapper and is passed to
``VitsModelForPreTraining.forward(monotonic_alignment_function=...)``.

tests/test_hkl_model.py checks it against the pure-PyTorch reference
``modeling_vits_training.monotonic_align_max_path``.
"""
from __future__ import annotations

import numpy as np
import torch

try:  # prefer the Cython build if someone compiled it
    from monotonic_align import maximum_path as _cython_maximum_path  # type: ignore
except Exception:  # pragma: no cover - depends on machine
    _cython_maximum_path = None

try:
    from numba import njit, prange
except ImportError as e:  # pragma: no cover
    raise ImportError("numba is required for research.hkl.monotonic_align (pip install numba)") from e


@njit(cache=True, nogil=True)
def _maximum_path_each(path, value, t_y, t_x, max_neg_val=-1e9):
    index = t_x - 1
    for y in range(t_y):
        lo = max(0, t_x + y - t_y)
        hi = min(t_x, y + 1)
        for x in range(lo, hi):
            if x == y:
                v_cur = max_neg_val
            else:
                v_cur = value[y - 1, x]
            if x == 0:
                if y == 0:
                    v_prev = 0.0
                else:
                    v_prev = max_neg_val
            else:
                v_prev = value[y - 1, x - 1]
            value[y, x] += max(v_prev, v_cur)
    for y in range(t_y - 1, -1, -1):
        path[y, index] = 1
        if index != 0 and y != 0 and (index == y or value[y - 1, index] < value[y - 1, index - 1]):
            index -= 1


@njit(parallel=True, cache=True, nogil=True)
def _maximum_path_batch(paths, values, t_ys, t_xs):
    for i in prange(paths.shape[0]):
        _maximum_path_each(paths[i], values[i], t_ys[i], t_xs[i])


def maximum_path_numba(neg_cent: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """neg_cent, mask: [b, t_text, t_latent] -> int path [b, t_text, t_latent] (same dtype as neg_cent)."""
    device, dtype = neg_cent.device, neg_cent.dtype
    values = np.ascontiguousarray(neg_cent.detach().cpu().numpy().astype(np.float32))
    paths = np.zeros(values.shape, dtype=np.int32)
    t_ys = mask.sum(1)[:, 0].detach().cpu().numpy().astype(np.int32)
    t_xs = mask.sum(2)[:, 0].detach().cpu().numpy().astype(np.int32)
    _maximum_path_batch(paths, values, t_ys, t_xs)
    return torch.from_numpy(paths).to(device=device, dtype=dtype)


def maximum_path(neg_cent: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if _cython_maximum_path is not None:
        return _cython_maximum_path(neg_cent, mask)
    return maximum_path_numba(neg_cent, mask)


BACKEND = "cython" if _cython_maximum_path is not None else "numba"
