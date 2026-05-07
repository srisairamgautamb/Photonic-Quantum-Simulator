"""``hqp.singh.tilde`` — Singh 2018 companion (tilde) matrices.

Implements the eight ``S̃_i`` and eight ``C̃_i`` matrices defined in
Singh (2018) Eq. (3.2), p. 5. These are the **structural partners** of the
``C_i`` and ``S_i`` matrices from ``dct_dst.py`` and combine with them through
the FCQT/FSQT product ``S̃_iᵀ C_i`` / ``C̃_iᵀ S_i`` defined in Eq. (3.3).

References
----------
Singh, P. (2018). R. Soc. Open Sci. **5**: 181131.
    - Eq. (3.2): the 8 ``S̃_i`` and 8 ``C̃_i`` companion matrices    (page 5)
    - Eq. (3.3): how the tildes combine with C/S to give the FQTs    (page 6)

Shape conventions
-----------------
For Eq. (3.3) ``x̃_{ci} = S̃_iᵀ C_i x`` to be a square ``N → N`` linear map
with input vector ``x ∈ ℝ^N``, every Singh matrix in this module must be
returned as an ``N × N`` array. The paper's "(N − 1)-th order" remark on the
last sentence of p. 5 refers to the **rank** of these matrices (some have a
zero column at ``k = 0`` or a zero row at ``n = N − 1`` from the ``sin(0) = 0``
or ``sin(Nπ/N) = 0`` boundary), not to their physical shape.

This module is *signal processing only*. The mapping to LOQC is in
``docs/bridge.md``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Final

import numpy as np
from numpy.typing import NDArray

from hqp.constants import SQRT_HALF


def _gamma(idx: NDArray[np.int_], N: int) -> NDArray[np.float64]:
    """``γ_n = 1/√2`` if ``n ∈ {0, N−1}``, else ``1``."""
    return np.where((idx == 0) | (idx == N - 1), SQRT_HALF, 1.0)


def _sigma(idx: NDArray[np.int_]) -> NDArray[np.float64]:
    """``σ_n = 1/√2`` if ``n = 0``, else ``1``."""
    return np.where(idx == 0, SQRT_HALF, 1.0)


def _epsilon(idx: NDArray[np.int_], N: int) -> NDArray[np.float64]:
    """``ε_n = 1/√2`` if ``n = N−1``, else ``1``."""
    return np.where(idx == N - 1, SQRT_HALF, 1.0)


def _grids(N: int) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
    n = np.arange(N).reshape(-1, 1)
    k = np.arange(N).reshape(1, -1)
    return n, k


# ----------------------------------------------------------------------------- #
# S̃ companion matrices  --  Singh 2018 Eq. (3.2), 8 sine variants               #
# ----------------------------------------------------------------------------- #


def S_tilde_1(N: int) -> NDArray[np.float64]:
    """``(S̃₁)_{nk} = a γ_n γ_k sin(nkπ/(N−1))``  --  Singh 2018 Eq. (3.2) S̃₁."""
    if N < 2:
        raise ValueError(f"S̃₁ requires N >= 2; got {N}")
    n, k = _grids(N)
    a = math.sqrt(2.0 / (N - 1))
    return a * _gamma(n, N) * _gamma(k, N) * np.sin(n * k * np.pi / (N - 1))


def S_tilde_2(N: int) -> NDArray[np.float64]:
    """``(S̃₂)_{nk} = b sin((n+½) k π / N)``  --  Singh 2018 Eq. (3.2) S̃₂.

    Column ``k = 0`` is identically zero (``sin(0) = 0``), which combined with
    the ``S̃_iᵀ C_i`` product enforces ``X̃_{c2}[0] = 0`` (Singh Eq. 3.9).
    """
    if N < 1:
        raise ValueError(f"S̃₂ requires N >= 1; got {N}")
    n, k = _grids(N)
    b = math.sqrt(2.0 / N)
    return b * np.sin((n + 0.5) * k * np.pi / N)


def S_tilde_3(N: int) -> NDArray[np.float64]:
    """``(S̃₃)_{nk} = b σ_n sin((k+½) n π / N)``  --  Singh 2018 Eq. (3.2) S̃₃."""
    if N < 1:
        raise ValueError(f"S̃₃ requires N >= 1; got {N}")
    n, k = _grids(N)
    b = math.sqrt(2.0 / N)
    return b * _sigma(n) * np.sin((k + 0.5) * n * np.pi / N)


def S_tilde_4(N: int) -> NDArray[np.float64]:
    """``(S̃₄)_{nk} = b sin((n+½)(k+½) π / N)``  --  Singh 2018 Eq. (3.2) S̃₄."""
    if N < 1:
        raise ValueError(f"S̃₄ requires N >= 1; got {N}")
    n, k = _grids(N)
    b = math.sqrt(2.0 / N)
    return b * np.sin((n + 0.5) * (k + 0.5) * np.pi / N)


def S_tilde_5(N: int) -> NDArray[np.float64]:
    """``(S̃₅)_{nk} = c σ_n σ_k sin(nk · 2π / (2N − 1))``  --  Singh 2018 Eq. (3.2) S̃₅."""
    if N < 1:
        raise ValueError(f"S̃₅ requires N >= 1; got {N}")
    n, k = _grids(N)
    c = 2.0 / math.sqrt(2 * N - 1)
    return c * _sigma(n) * _sigma(k) * np.sin(n * k * 2.0 * np.pi / (2 * N - 1))


def S_tilde_6(N: int) -> NDArray[np.float64]:
    """``(S̃₆)_{nk} = c ε_n σ_k sin((n+½) k · 2π / (2N − 1))``  --  Singh 2018 Eq. (3.2) S̃₆."""
    if N < 1:
        raise ValueError(f"S̃₆ requires N >= 1; got {N}")
    n, k = _grids(N)
    c = 2.0 / math.sqrt(2 * N - 1)
    return c * _epsilon(n, N) * _sigma(k) * np.sin((n + 0.5) * k * 2.0 * np.pi / (2 * N - 1))


def S_tilde_7(N: int) -> NDArray[np.float64]:
    """``(S̃₇)_{nk} = c ε_k σ_n sin((k+½) n · 2π / (2N − 1))``  --  Singh 2018 Eq. (3.2) S̃₇."""
    if N < 1:
        raise ValueError(f"S̃₇ requires N >= 1; got {N}")
    n, k = _grids(N)
    c = 2.0 / math.sqrt(2 * N - 1)
    return c * _epsilon(k, N) * _sigma(n) * np.sin((k + 0.5) * n * 2.0 * np.pi / (2 * N - 1))


def S_tilde_8(N: int) -> NDArray[np.float64]:
    """``(S̃₈)_{nk} = d sin((n+½)(k+½) · 2π / (2N + 1))``  --  Singh 2018 Eq. (3.2) S̃₈.

    Uses ``d = 2/√(2N + 1)``.
    """
    if N < 1:
        raise ValueError(f"S̃₈ requires N >= 1; got {N}")
    n, k = _grids(N)
    d = 2.0 / math.sqrt(2 * N + 1)
    return d * np.sin((n + 0.5) * (k + 0.5) * 2.0 * np.pi / (2 * N + 1))


# ----------------------------------------------------------------------------- #
# C̃ companion matrices  --  Singh 2018 Eq. (3.2), 8 cosine variants             #
# ----------------------------------------------------------------------------- #


def C_tilde_1(N: int) -> NDArray[np.float64]:
    """``(C̃₁)_{nk} = b cos(nkπ/N)``  --  Singh 2018 Eq. (3.2) C̃₁."""
    if N < 1:
        raise ValueError(f"C̃₁ requires N >= 1; got {N}")
    n, k = _grids(N)
    b = math.sqrt(2.0 / N)
    return b * np.cos(n * k * np.pi / N)


def C_tilde_2(N: int) -> NDArray[np.float64]:
    """``(C̃₂)_{nk} = b ε_k cos((n+½)(k+1) π / N)``  --  Singh 2018 Eq. (3.2) C̃₂."""
    if N < 1:
        raise ValueError(f"C̃₂ requires N >= 1; got {N}")
    n, k = _grids(N)
    b = math.sqrt(2.0 / N)
    return b * _epsilon(k, N) * np.cos((n + 0.5) * (k + 1) * np.pi / N)


def C_tilde_3(N: int) -> NDArray[np.float64]:
    """``(C̃₃)_{nk} = b ε_n cos((k+½)(n+1) π / N)``  --  Singh 2018 Eq. (3.2) C̃₃."""
    if N < 1:
        raise ValueError(f"C̃₃ requires N >= 1; got {N}")
    n, k = _grids(N)
    b = math.sqrt(2.0 / N)
    return b * _epsilon(n, N) * np.cos((k + 0.5) * (n + 1) * np.pi / N)


def C_tilde_4(N: int) -> NDArray[np.float64]:
    """``(C̃₄)_{nk} = b cos((n+½)(k+½) π / N)``  --  Singh 2018 Eq. (3.2) C̃₄."""
    if N < 1:
        raise ValueError(f"C̃₄ requires N >= 1; got {N}")
    n, k = _grids(N)
    b = math.sqrt(2.0 / N)
    return b * np.cos((n + 0.5) * (k + 0.5) * np.pi / N)


def C_tilde_5(N: int) -> NDArray[np.float64]:
    """``(C̃₅)_{nk} = c cos(nk · 2π / (2N − 1))``  --  Singh 2018 Eq. (3.2) C̃₅."""
    if N < 1:
        raise ValueError(f"C̃₅ requires N >= 1; got {N}")
    n, k = _grids(N)
    c = 2.0 / math.sqrt(2 * N - 1)
    return c * np.cos(n * k * 2.0 * np.pi / (2 * N - 1))


def C_tilde_6(N: int) -> NDArray[np.float64]:
    """``(C̃₆)_{nk} = c cos((n+½) k · 2π / (2N − 1))``  --  Singh 2018 Eq. (3.2) C̃₆."""
    if N < 1:
        raise ValueError(f"C̃₆ requires N >= 1; got {N}")
    n, k = _grids(N)
    c = 2.0 / math.sqrt(2 * N - 1)
    return c * np.cos((n + 0.5) * k * 2.0 * np.pi / (2 * N - 1))


def C_tilde_7(N: int) -> NDArray[np.float64]:
    """``(C̃₇)_{nk} = c cos((k+½)(n+1) · 2π / (2N − 1))``  --  Singh 2018 Eq. (3.2) C̃₇."""
    if N < 1:
        raise ValueError(f"C̃₇ requires N >= 1; got {N}")
    n, k = _grids(N)
    c = 2.0 / math.sqrt(2 * N - 1)
    return c * np.cos((k + 0.5) * (n + 1) * 2.0 * np.pi / (2 * N - 1))


def C_tilde_8(N: int) -> NDArray[np.float64]:
    """``(C̃₈)_{nk} = c ε_n ε_k cos((n+½)(k+½) · 2π / (2N − 1))``  --  Singh 2018 Eq. (3.2) C̃₈."""
    if N < 1:
        raise ValueError(f"C̃₈ requires N >= 1; got {N}")
    n, k = _grids(N)
    c = 2.0 / math.sqrt(2 * N - 1)
    return c * _epsilon(n, N) * _epsilon(k, N) * np.cos(
        (n + 0.5) * (k + 0.5) * 2.0 * np.pi / (2 * N - 1)
    )


# ----------------------------------------------------------------------------- #
# Registries                                                                    #
# ----------------------------------------------------------------------------- #

#: Mapping of variant ``i`` (1..8) to ``S̃_i`` constructor.
S_TILDE_MATRICES: Final[dict[int, Callable[[int], NDArray[np.float64]]]] = {
    1: S_tilde_1,
    2: S_tilde_2,
    3: S_tilde_3,
    4: S_tilde_4,
    5: S_tilde_5,
    6: S_tilde_6,
    7: S_tilde_7,
    8: S_tilde_8,
}

#: Mapping of variant ``i`` (1..8) to ``C̃_i`` constructor.
C_TILDE_MATRICES: Final[dict[int, Callable[[int], NDArray[np.float64]]]] = {
    1: C_tilde_1,
    2: C_tilde_2,
    3: C_tilde_3,
    4: C_tilde_4,
    5: C_tilde_5,
    6: C_tilde_6,
    7: C_tilde_7,
    8: C_tilde_8,
}


__all__ = [
    "S_tilde_1", "S_tilde_2", "S_tilde_3", "S_tilde_4",
    "S_tilde_5", "S_tilde_6", "S_tilde_7", "S_tilde_8",
    "C_tilde_1", "C_tilde_2", "C_tilde_3", "C_tilde_4",
    "C_tilde_5", "C_tilde_6", "C_tilde_7", "C_tilde_8",
    "S_TILDE_MATRICES", "C_TILDE_MATRICES",
]
