"""``hqp.singh.dct_dst`` — Singh 2018 DCT and DST transform matrices.

Implements the **eight** ``C_i`` (Discrete Cosine Transform) and **eight** ``S_i``
(Discrete Sine Transform) matrices defined in Singh (2018) Eq. (3.1), p. 5.

References
----------
Singh, P. (2018). R. Soc. Open Sci. **5**: 181131.
    - Eq. (3.1):  the 8 + 8 transform matrices                           (page 5)
    - Eq. (3.4):  forward DCT-2 closed form                              (page 6)
    - Eq. (3.5):  IDCT-2 closed form                                     (page 6)
    - Eq. (3.6):  cosine-basis orthogonality                             (page 6)
    - Eq. (3.10): sine-basis orthogonality                               (page 7)

Conventions
-----------
* Matrix elements are written exactly as in the paper: ``(C_i)_{nk} = …``.
* In NumPy ``M @ x`` does ``y[i] = Σ_j M[i,j] x[j]``. With Singh's literal
  ``(C_2)_{nk} = b σ_k cos((n+½)kπ/N)`` we therefore have
  ``C2(N) @ x  ==  IDCT-2(x)`` (synthesis: time domain from DCT coefficients)
  and ``C2(N).T @ x  ==  forward DCT-2(x)`` (analysis: DCT coefficients from
  time-domain signal). The convenience wrappers below take the user-friendly
  view: ``dct2(x)`` returns the **forward** DCT-2.
* DST-1 (``S1``) and DCT-5 (``C5``) are of order ``(N − 1)``; their matrices
  are returned as ``(N − 1) × (N − 1)`` arrays indexed by ``n, k ∈ {1, …, N − 1}``.
  All other 14 matrices are ``N × N`` indexed by ``n, k ∈ {0, …, N − 1}``.

This module is *signal processing only*. The mapping to LOQC is in
``docs/bridge.md``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.fft import dct as _scipy_dct
from scipy.fft import dst as _scipy_dst
from scipy.fft import idct as _scipy_idct
from scipy.fft import idst as _scipy_idst

from hqp.constants import SQRT_HALF

# ----------------------------------------------------------------------------- #
# Boundary-weight helpers (Singh Eq. 3.1 prose)                                 #
# ----------------------------------------------------------------------------- #


def _gamma(idx: NDArray[np.int_], N: int) -> NDArray[np.float64]:
    """``γ_n = 1/√2`` if ``n ∈ {0, N−1}``, else ``1``.  (Singh Eq. 3.1 prose)"""
    return np.where((idx == 0) | (idx == N - 1), SQRT_HALF, 1.0)


def _sigma(idx: NDArray[np.int_]) -> NDArray[np.float64]:
    """``σ_n = 1/√2`` if ``n = 0``, else ``1``.  (Singh Eq. 3.1 prose)"""
    return np.where(idx == 0, SQRT_HALF, 1.0)


def _epsilon(idx: NDArray[np.int_], N: int) -> NDArray[np.float64]:
    """``ε_n = 1/√2`` if ``n = N−1``, else ``1``.  (Singh Eq. 3.1 prose)"""
    return np.where(idx == N - 1, SQRT_HALF, 1.0)


def _grids(N: int, *, start: int = 0) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
    """Return ``(n_col, k_row)`` 2-D index grids for a square matrix of order ``N − start``."""
    n = np.arange(start, N).reshape(-1, 1)
    k = np.arange(start, N).reshape(1, -1)
    return n, k


# ----------------------------------------------------------------------------- #
# DCT matrices  --  Implements Singh 2018 Eq. (3.1), 8 cosine variants          #
# ----------------------------------------------------------------------------- #


def C1(N: int) -> NDArray[np.float64]:
    """``(C₁)_{nk} = a γ_n γ_k cos(nkπ/(N−1))``  --  Singh 2018 Eq. (3.1) C₁.

    Order ``N``, indices ``0 ≤ n, k ≤ N−1``. Uses ``a = √(2/(N−1))``.
    """
    if N < 2:
        raise ValueError(f"DCT-1 requires N >= 2; got {N}")
    n, k = _grids(N)
    a = math.sqrt(2.0 / (N - 1))
    return a * _gamma(n, N) * _gamma(k, N) * np.cos(n * k * np.pi / (N - 1))


def C2(N: int) -> NDArray[np.float64]:
    """``(C₂)_{nk} = b σ_k cos((n+½) k π / N)``  --  Singh 2018 Eq. (3.1) C₂.

    Order ``N``, indices ``0 ≤ n, k ≤ N−1``. Uses ``b = √(2/N)``.
    """
    if N < 1:
        raise ValueError(f"DCT-2 requires N >= 1; got {N}")
    n, k = _grids(N)
    b = math.sqrt(2.0 / N)
    return b * _sigma(k) * np.cos((n + 0.5) * k * np.pi / N)


def C3(N: int) -> NDArray[np.float64]:
    """``(C₃)_{nk} = b σ_n cos((k+½) n π / N)``  --  Singh 2018 Eq. (3.1) C₃."""
    if N < 1:
        raise ValueError(f"DCT-3 requires N >= 1; got {N}")
    n, k = _grids(N)
    b = math.sqrt(2.0 / N)
    return b * _sigma(n) * np.cos((k + 0.5) * n * np.pi / N)


def C4(N: int) -> NDArray[np.float64]:
    """``(C₄)_{nk} = b cos((n+½)(k+½) π / N)``  --  Singh 2018 Eq. (3.1) C₄."""
    if N < 1:
        raise ValueError(f"DCT-4 requires N >= 1; got {N}")
    n, k = _grids(N)
    b = math.sqrt(2.0 / N)
    return b * np.cos((n + 0.5) * (k + 0.5) * np.pi / N)


def C5(N: int) -> NDArray[np.float64]:
    """``(C₅)_{nk} = c σ_n σ_k cos(nk · 2π / (2N−1))``  --  Singh 2018 Eq. (3.1) C₅.

    Order ``N − 1``, indices ``1 ≤ n, k ≤ N − 1``. Uses ``c = 2/√(2N−1)``.
    """
    if N < 2:
        raise ValueError(f"DCT-5 requires N >= 2; got {N}")
    n, k = _grids(N, start=1)
    c = 2.0 / math.sqrt(2 * N - 1)
    # σ at idx=0 doesn't apply because indices start at 1; kept here for fidelity.
    return c * _sigma(n) * _sigma(k) * np.cos(n * k * 2.0 * np.pi / (2 * N - 1))


def C6(N: int) -> NDArray[np.float64]:
    """``(C₆)_{nk} = c ε_n σ_k cos((n+½) · k · 2π / (2N−1))``  --  Singh 2018 Eq. (3.1) C₆."""
    if N < 1:
        raise ValueError(f"DCT-6 requires N >= 1; got {N}")
    n, k = _grids(N)
    c = 2.0 / math.sqrt(2 * N - 1)
    return c * _epsilon(n, N) * _sigma(k) * np.cos((n + 0.5) * k * 2.0 * np.pi / (2 * N - 1))


def C7(N: int) -> NDArray[np.float64]:
    """``(C₇)_{nk} = c ε_k σ_n cos((k+½) · n · 2π / (2N−1))``  --  Singh 2018 Eq. (3.1) C₇."""
    if N < 1:
        raise ValueError(f"DCT-7 requires N >= 1; got {N}")
    n, k = _grids(N)
    c = 2.0 / math.sqrt(2 * N - 1)
    return c * _epsilon(k, N) * _sigma(n) * np.cos((k + 0.5) * n * 2.0 * np.pi / (2 * N - 1))


def C8(N: int) -> NDArray[np.float64]:
    """``(C₈)_{nk} = d cos((n+½)(k+½) · 2π / (2N+1))``  --  Singh 2018 Eq. (3.1) C₈.

    Uses ``d = 2/√(2N+1)``.
    """
    if N < 1:
        raise ValueError(f"DCT-8 requires N >= 1; got {N}")
    n, k = _grids(N)
    d = 2.0 / math.sqrt(2 * N + 1)
    return d * np.cos((n + 0.5) * (k + 0.5) * 2.0 * np.pi / (2 * N + 1))


# ----------------------------------------------------------------------------- #
# DST matrices  --  Implements Singh 2018 Eq. (3.1), 8 sine variants            #
# ----------------------------------------------------------------------------- #


def S1(N: int) -> NDArray[np.float64]:
    """``(S₁)_{nk} = b sin(nkπ/N)``  --  Singh 2018 Eq. (3.1) S₁.

    Order ``N − 1``, indices ``1 ≤ n, k ≤ N − 1``. Uses ``b = √(2/N)``.
    """
    if N < 2:
        raise ValueError(f"DST-1 requires N >= 2; got {N}")
    n, k = _grids(N, start=1)
    b = math.sqrt(2.0 / N)
    return b * np.sin(n * k * np.pi / N)


def S2(N: int) -> NDArray[np.float64]:
    """``(S₂)_{nk} = b ε_k sin((n+½)(k+1)π/N)``  --  Singh 2018 Eq. (3.1) S₂."""
    if N < 1:
        raise ValueError(f"DST-2 requires N >= 1; got {N}")
    n, k = _grids(N)
    b = math.sqrt(2.0 / N)
    return b * _epsilon(k, N) * np.sin((n + 0.5) * (k + 1) * np.pi / N)


def S3(N: int) -> NDArray[np.float64]:
    """``(S₃)_{nk} = b ε_n sin((k+½)(n+1)π/N)``  --  Singh 2018 Eq. (3.1) S₃."""
    if N < 1:
        raise ValueError(f"DST-3 requires N >= 1; got {N}")
    n, k = _grids(N)
    b = math.sqrt(2.0 / N)
    return b * _epsilon(n, N) * np.sin((k + 0.5) * (n + 1) * np.pi / N)


def S4(N: int) -> NDArray[np.float64]:
    """``(S₄)_{nk} = b sin((n+½)(k+½)π/N)``  --  Singh 2018 Eq. (3.1) S₄."""
    if N < 1:
        raise ValueError(f"DST-4 requires N >= 1; got {N}")
    n, k = _grids(N)
    b = math.sqrt(2.0 / N)
    return b * np.sin((n + 0.5) * (k + 0.5) * np.pi / N)


def S5(N: int) -> NDArray[np.float64]:
    """``(S₅)_{nk} = c sin(nk · 2π / (2N−1))``  --  Singh 2018 Eq. (3.1) S₅."""
    if N < 1:
        raise ValueError(f"DST-5 requires N >= 1; got {N}")
    n, k = _grids(N)
    c = 2.0 / math.sqrt(2 * N - 1)
    return c * np.sin(n * k * 2.0 * np.pi / (2 * N - 1))


def S6(N: int) -> NDArray[np.float64]:
    """``(S₆)_{nk} = c sin((n+½) · k · 2π / (2N−1))``  --  Singh 2018 Eq. (3.1) S₆."""
    if N < 1:
        raise ValueError(f"DST-6 requires N >= 1; got {N}")
    n, k = _grids(N)
    c = 2.0 / math.sqrt(2 * N - 1)
    return c * np.sin((n + 0.5) * k * 2.0 * np.pi / (2 * N - 1))


def S7(N: int) -> NDArray[np.float64]:
    """``(S₇)_{nk} = c sin((k+½)(n+1) · 2π / (2N−1))``  --  Singh 2018 Eq. (3.1) S₇."""
    if N < 1:
        raise ValueError(f"DST-7 requires N >= 1; got {N}")
    n, k = _grids(N)
    c = 2.0 / math.sqrt(2 * N - 1)
    return c * np.sin((k + 0.5) * (n + 1) * 2.0 * np.pi / (2 * N - 1))


def S8(N: int) -> NDArray[np.float64]:
    """``(S₈)_{nk} = c ε_n ε_k sin((n+½)(k+½) · 2π / (2N−1))``  --  Singh 2018 Eq. (3.1) S₈."""
    if N < 1:
        raise ValueError(f"DST-8 requires N >= 1; got {N}")
    n, k = _grids(N)
    c = 2.0 / math.sqrt(2 * N - 1)
    return c * _epsilon(n, N) * _epsilon(k, N) * np.sin(
        (n + 0.5) * (k + 0.5) * 2.0 * np.pi / (2 * N - 1)
    )


# ----------------------------------------------------------------------------- #
# Registries (used by tests for orthogonality sweep)                            #
# ----------------------------------------------------------------------------- #

#: Mapping of DCT variant index ``i`` (1..8) to constructor.
DCT_MATRICES: Final[dict[int, Callable[[int], NDArray[np.float64]]]] = {
    1: C1,
    2: C2,
    3: C3,
    4: C4,
    5: C5,
    6: C6,
    7: C7,
    8: C8,
}

#: Mapping of DST variant index ``i`` (1..8) to constructor.
DST_MATRICES: Final[dict[int, Callable[[int], NDArray[np.float64]]]] = {
    1: S1,
    2: S2,
    3: S3,
    4: S4,
    5: S5,
    6: S6,
    7: S7,
    8: S8,
}


# ----------------------------------------------------------------------------- #
# Forward / inverse DCT-2 wrappers (the workhorses of Phase 0–4)                #
# ----------------------------------------------------------------------------- #


def dct2(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Forward orthonormal DCT-2 of ``x``  --  Implements Singh 2018 Eq. (3.4).

    Uses ``scipy.fft.dct`` with ``type=2, norm='ortho'``, which agrees exactly
    with Singh's formula

        X_{c2}[k] = √(2/N) · σ_k · Σ_{n=0}^{N−1} x[n] · cos(πk(2n+1)/(2N)).

    A direct test against ``C2(N).T @ x`` to ``< 1e-12`` is in
    ``tests/test_singh_eq31.py``.
    """
    return _scipy_dct(np.asarray(x, dtype=np.float64), type=2, norm="ortho")


def idct2(X: NDArray[np.float64]) -> NDArray[np.float64]:
    """Inverse orthonormal DCT-2 (i.e. DCT-3 of an orthonormal pair) of ``X``  --  Singh Eq. (3.5)."""
    return _scipy_idct(np.asarray(X, dtype=np.float64), type=2, norm="ortho")


# ----------------------------------------------------------------------------- #
# Forward / inverse DCT and DST for all eight types (general convenience)       #
# ----------------------------------------------------------------------------- #


def dct_type(x: NDArray[np.float64], i: int) -> NDArray[np.float64]:
    """Forward DCT type ``i ∈ {1, 2, 3, 4}`` via SciPy with ``norm='ortho'``.

    Singh's DCT-1..4 (his Eq. 3.1, with ``b = √(2/N)`` weights) coincide with
    SciPy's ``norm='ortho'`` orthonormal definitions for ``i = 1..4``. Variants
    5..8 are implemented only as explicit matrices (see ``C5(N)`` etc.); for
    those, use ``Ci(N).T @ x``.
    """
    if i not in (1, 2, 3, 4):
        raise NotImplementedError(
            f"Forward DCT-{i} not provided by SciPy; use C{i}(N).T @ x instead."
        )
    return _scipy_dct(np.asarray(x, dtype=np.float64), type=i, norm="ortho")


def idct_type(X: NDArray[np.float64], i: int) -> NDArray[np.float64]:
    """Inverse DCT type ``i ∈ {1, 2, 3, 4}`` via SciPy with ``norm='ortho'``."""
    if i not in (1, 2, 3, 4):
        raise NotImplementedError(
            f"Inverse DCT-{i} not provided by SciPy; use C{i}(N) @ X instead."
        )
    return _scipy_idct(np.asarray(X, dtype=np.float64), type=i, norm="ortho")


def dst_type(x: NDArray[np.float64], i: int) -> NDArray[np.float64]:
    """Forward DST type ``i ∈ {1, 2, 3, 4}`` via SciPy with ``norm='ortho'``."""
    if i not in (1, 2, 3, 4):
        raise NotImplementedError(
            f"Forward DST-{i} not provided by SciPy; use S{i}(N).T @ x instead."
        )
    return _scipy_dst(np.asarray(x, dtype=np.float64), type=i, norm="ortho")


def idst_type(X: NDArray[np.float64], i: int) -> NDArray[np.float64]:
    """Inverse DST type ``i ∈ {1, 2, 3, 4}`` via SciPy with ``norm='ortho'``."""
    if i not in (1, 2, 3, 4):
        raise NotImplementedError(
            f"Inverse DST-{i} not provided by SciPy; use S{i}(N) @ X instead."
        )
    return _scipy_idst(np.asarray(X, dtype=np.float64), type=i, norm="ortho")


__all__ = [
    "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8",
    "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8",
    "DCT_MATRICES", "DST_MATRICES",
    "dct2", "idct2",
    "dct_type", "idct_type", "dst_type", "idst_type",
]
