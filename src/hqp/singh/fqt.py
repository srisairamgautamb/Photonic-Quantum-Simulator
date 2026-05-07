"""``hqp.singh.fqt`` — Fourier Quadrature Transforms (FCQT and FSQT).

Implements the eight Fourier Cosine Quadrature Transforms (FCQTs) and eight
Fourier Sine Quadrature Transforms (FSQTs) defined in Singh (2018) Eq. (3.3),
plus the explicit DCT-2 closed form Eq. (3.7) — the workhorse used by all of
Phase 0 figure validation and by every higher layer.

References
----------
Singh, P. (2018). R. Soc. Open Sci. **5**: 181131.
    - Eq. (3.3):  unifying definition of all 8 FCQTs and 8 FSQTs    (page 6)
    - Eq. (3.7):  closed form FCQT-2  ``x̃_{c2}[n] = √(2/N) Σ X_{c2}[k] sin(πk(2n+1)/(2N))``  (page 6)
    - Eq. (3.8):  inverse map ``X̃_{c2}[k]`` from ``x̃_{c2}[n]``         (page 6)
    - Eq. (3.9):  zero-DC convention ``X̃_{c2}[0] = 0``                (page 6)

This module is *signal processing only*. The mapping to LOQC is in
``docs/bridge.md``.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from hqp.constants import DC_TOL
from hqp.singh.dct_dst import (
    C1, C2, C3, C4, C5, C6, C7, C8,
    S1, S2, S3, S4, S5, S6, S7, S8,
    dct2,
)
from hqp.singh.tilde import (
    C_tilde_1, C_tilde_2, C_tilde_3, C_tilde_4,
    C_tilde_5, C_tilde_6, C_tilde_7, C_tilde_8,
    S_tilde_1, S_tilde_2, S_tilde_3, S_tilde_4,
    S_tilde_5, S_tilde_6, S_tilde_7, S_tilde_8,
)

# ----------------------------------------------------------------------------- #
# DCT-2 closed-form FCQT  --  the Phase-0 / LOQC workhorse                      #
# ----------------------------------------------------------------------------- #


def fcqt2(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Forward FCQT for DCT-2  --  Implements Singh 2018 Eq. (3.7).

    Computes the quadrature partner of ``x`` directly from its DCT-2 spectrum:

        x̃_{c2}[n] = √(2/N) · Σ_{k=0}^{N−1} X_{c2}[k] · sin(πk(2n+1)/(2N))

    The ``k = 0`` term contributes zero (``sin(0) = 0``), so this also
    automatically obeys the zero-DC convention of Eq. (3.9).

    Parameters
    ----------
    x : ndarray, shape ``(N,)``, dtype float64
        Real-valued input signal.

    Returns
    -------
    ndarray, shape ``(N,)``, dtype float64
        The quadrature companion of ``x``.

    Notes
    -----
    The implementation builds the explicit ``N × N`` sin basis matrix; this is
    ``O(N²)`` in time and memory but is the most transparent way to verify
    against the paper. For ``N ≥ 4096`` consider replacing with ``scipy.fft.idst``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1:
        raise ValueError(f"fcqt2 expects 1-D input; got shape {x_arr.shape}")
    N = x_arr.size
    if N < 1:
        raise ValueError("fcqt2 requires N >= 1")
    X = dct2(x_arr)  # Eq. (3.4)
    n = np.arange(N).reshape(N, 1)
    k = np.arange(N).reshape(1, N)
    sin_basis = np.sin((n + 0.5) * k * np.pi / N)  # shape (N, N)
    b = math.sqrt(2.0 / N)
    return b * (sin_basis @ X)


def ifcqt2(x_tilde: NDArray[np.float64]) -> NDArray[np.float64]:
    """Inverse FCQT-2  --  Implements Singh 2018 Eq. (3.8).

    Given a quadrature signal ``x̃_{c2}[n]``, recovers ``X̃_{c2}[k]`` via

        X̃_{c2}[k] = √(2/N) · Σ_n x̃_{c2}[n] · sin(πk(2n+1)/(2N))

    with ``X̃_{c2}[0] = 0`` enforced (Eq. 3.9). For a zero-mean input this
    recovers the original ``X_{c2}[k]`` for ``k ≥ 1``; for non-zero-mean
    inputs the difference at ``k = 0`` is the DC-component lost by the
    quadrature operation.
    """
    x_arr = np.asarray(x_tilde, dtype=np.float64)
    if x_arr.ndim != 1:
        raise ValueError(f"ifcqt2 expects 1-D input; got shape {x_arr.shape}")
    N = x_arr.size
    n = np.arange(N).reshape(N, 1)
    k = np.arange(N).reshape(1, N)
    # Eq. (3.8): same sin basis used as the forward map; the transpose
    # gives the inverse owing to the orthogonality of Eq. (3.10).
    sin_basis_T = np.sin((n + 0.5) * k * np.pi / N).T  # shape (N, N), rows = k
    b = math.sqrt(2.0 / N)
    Xt = b * (sin_basis_T @ x_arr)
    # Zero-DC enforcement, Eq. (3.9):
    if abs(Xt[0]) > DC_TOL * max(abs(Xt).max(), 1.0):  # pragma: no cover - sanity
        Xt = Xt.copy()
    Xt[0] = 0.0
    return Xt


# ----------------------------------------------------------------------------- #
# Generic FCQT_i  --  Implements Singh 2018 Eq. (3.3), x̃_{ci} = S̃_iᵀ C_i x      #
# ----------------------------------------------------------------------------- #

_C_MATS = {1: C1, 2: C2, 3: C3, 4: C4, 5: C5, 6: C6, 7: C7, 8: C8}
_S_MATS = {1: S1, 2: S2, 3: S3, 4: S4, 5: S5, 6: S6, 7: S7, 8: S8}
_S_TILDE = {
    1: S_tilde_1, 2: S_tilde_2, 3: S_tilde_3, 4: S_tilde_4,
    5: S_tilde_5, 6: S_tilde_6, 7: S_tilde_7, 8: S_tilde_8,
}
_C_TILDE = {
    1: C_tilde_1, 2: C_tilde_2, 3: C_tilde_3, 4: C_tilde_4,
    5: C_tilde_5, 6: C_tilde_6, 7: C_tilde_7, 8: C_tilde_8,
}


def fcqt(i: int, x: NDArray[np.float64]) -> NDArray[np.float64]:
    """``i``-th Fourier Cosine Quadrature Transform of ``x``  --  Singh 2018 Eq. (3.3).

    Computes ``x̃_{ci} = S̃_i · (C_iᵀ · x)`` where ``C_i`` is the ``i``-th DCT
    matrix from ``dct_dst.py`` (Eq. 3.1) and ``S̃_i`` is the ``i``-th sine
    companion from ``tilde.py`` (Eq. 3.2). Used for variants other than ``i = 2``
    (for ``i = 2`` prefer the closed form ``fcqt2`` above).

    Notes
    -----
    Singh's matrix-vector convention writes the element ``(C_i)_{nk}`` with
    ``n`` as the *input* index and ``k`` as the *output* index, so his
    "``X_{ci} = C_i x``" maps to standard NumPy as ``X = C_i.T @ x`` (forward
    DCT). By the same convention his "``x̃_{ci} = S̃_iᵀ X_{ci}``" maps to
    standard NumPy as ``x̃ = S̃_i @ X`` (the implicit double-transpose
    cancels). For ``i = 2`` this composition is verified bit-exactly against
    the closed-form Eq. (3.7) in ``tests/test_singh_eq37.py``.
    """
    if i not in _C_MATS:
        raise ValueError(f"FCQT variant must be in 1..8; got {i}")
    x_arr = np.asarray(x, dtype=np.float64)
    N = x_arr.size
    Cmat = _C_MATS[i](N)  # shape may be N×N or (N-1)×(N-1) for i ∈ {1, 5}
    Stmat = _S_TILDE[i](N)  # shape always N×N

    if Cmat.shape[0] != N:
        # DCT-1 / DCT-5 reduce to (N-1) order. Pad to N for dimensional alignment
        # with the N×N tilde matrix; we apply C_i to the trailing (N - pad)
        # samples of x and zero-pad the leading frequency bin.
        pad = N - Cmat.shape[0]
        X_red = Cmat.T @ x_arr[pad:]
        X = np.zeros(N, dtype=np.float64)
        X[pad:] = X_red
    else:
        X = Cmat.T @ x_arr
    return Stmat @ X


def fsqt(i: int, x: NDArray[np.float64]) -> NDArray[np.float64]:
    """``i``-th Fourier Sine Quadrature Transform of ``x``  --  Singh 2018 Eq. (3.3).

    Computes ``x̃_{si} = C̃_i · (S_iᵀ · x)``  (see notes on ``fcqt`` for the
    Singh ↔ NumPy convention).
    """
    if i not in _S_MATS:
        raise ValueError(f"FSQT variant must be in 1..8; got {i}")
    x_arr = np.asarray(x, dtype=np.float64)
    N = x_arr.size
    Smat = _S_MATS[i](N)
    Ctmat = _C_TILDE[i](N)

    if Smat.shape[0] != N:
        pad = N - Smat.shape[0]
        X_red = Smat.T @ x_arr[pad:]
        X = np.zeros(N, dtype=np.float64)
        X[pad:] = X_red
    else:
        X = Smat.T @ x_arr
    return Ctmat @ X


__all__ = ["fcqt2", "ifcqt2", "fcqt", "fsqt"]
