"""Autocast PyTorch tensors to numpy arrays for matplotlib.

Strategy: patch ``torch.Tensor.__array__`` so that any numpy conversion of a
tensor (on any device, with any grad state) detaches, moves to CPU, and returns
an ndarray. matplotlib's plotting paths all funnel through ``np.array(x)`` /
``x.__array__()``, so this single hook covers ``plot``, ``scatter``, ``imshow``,
``bar``, ``hist``, etc.

Notes:
- This is intentionally a global patch on torch, scoped to when the package is
  activated. It also silences numpy 2.0's ``copy`` kwarg deprecation warning
  that affects torch's stock ``__array__``.
- matplotlib's ``units`` registry is not used: matplotlib's
  ``cbook._unpack_to_numpy`` runs before unit conversion and erases the torch
  type, so a registered converter would never be reached.
"""
from __future__ import annotations

import torch

__all__ = ["activate", "deactivate", "is_active"]

_ORIGINAL_array = torch.Tensor.__array__


def __array__(self, dtype=None, copy=None):
    # Unconditional detach + cpu: handles CUDA/MPS/CPU, leaf/non-leaf,
    # requires_grad True/False, in one path. Matches the package contract that
    # tensors on any device "just work" with matplotlib.
    arr = self.detach().cpu().numpy()
    if dtype is not None:
        arr = arr.astype(dtype)
    return arr


def activate() -> None:
    """Install the torch-aware ``__array__`` patch."""
    torch.Tensor.__array__ = __array__


def deactivate() -> None:
    """Restore torch's stock ``__array__``."""
    torch.Tensor.__array__ = _ORIGINAL_array


def is_active() -> bool:
    return torch.Tensor.__array__ is __array__
