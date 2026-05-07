"""``hqp.singh.fdm`` — DCT-Fourier Decomposition Method (Algorithm 1).

Implements Singh's adaptive zero-phase-filter-bank decomposition of a signal
``x[n]`` into ``M`` band-limited Fourier intrinsic band functions (FIBFs) and
their analytic Fourier intrinsic band function (AFIBF) counterparts.

References
----------
Singh, P. (2018). R. Soc. Open Sci. **5**: 181131.
    - Eq. (3.13): FSAS-FDM  ``z̃_{c2}[n] = Σᵢ z̃_{c2,i}[n]``                    (page 7)
    - Eq. (3.14): AFIBF formula for the ``i``-th band                          (page 8)
    - Eq. (3.15): GAS-FDM  ``ẑ[n] = Σᵢ ẑ_i[n]``                                 (page 8)
    - Eq. (3.16): FIBF  ``x_i[n] = √(2/N) Σ_{k=N_{i−1}+1}^{N_i} X[k] cos(πk(2n+1)/(2N))``  (page 8)
    - Eq. (3.17): ZPF mask  ``H_i[k] = 1`` on band, else ``0``                  (page 8)
    - Algorithm 1: DCT-FDM five-step pipeline                                  (page 9)

This module is *signal processing only*. The mapping to LOQC is in
``docs/bridge.md``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from hqp.singh.dct_dst import dct2, idct2

CutoffMode = Literal["dyadic", "equal", "equal_energy"]
Band = tuple[int, int]  # inclusive [low, high] in DCT-bin index space


# ----------------------------------------------------------------------------- #
# Cut-off helpers  --  Singh 2018 Algorithm 1 step 1                            #
# ----------------------------------------------------------------------------- #


def dyadic_cutoffs(N: int, M: int) -> list[Band]:
    """Singh's example dyadic cut-offs from Algorithm 1, p. 9.

    For ``M`` bands of length ``N``: ``N_i = round(N / 2^{M+1−i})`` for
    ``i = 1, …, M``. Bands are inclusive intervals ``[low, high]`` in
    DCT-bin index space:

      * Band 1:   ``[0, N_1]``
      * Band i:   ``(N_{i−1}, N_i]``  for ``i = 2, …, M``

    The final band's upper bound is clamped to ``N − 1`` so that all
    spectral bins are covered.
    """
    if M < 1:
        raise ValueError(f"FDM band count M must be >= 1; got {M}")
    if N < 2:
        raise ValueError(f"FDM requires N >= 2; got {N}")
    bands: list[Band] = []
    prev = -1
    for i in range(1, M + 1):
        Ni = int(round(N / (2 ** (M + 1 - i))))
        Ni = max(Ni, prev + 1)
        Ni = min(Ni, N - 1)
        low = prev + 1
        bands.append((low, Ni))
        prev = Ni
    # Clamp final band to Nyquist bin so that ``Σ H_i[k] = 1`` for all k.
    bands[-1] = (bands[-1][0], N - 1)
    return bands


def equal_cutoffs(N: int, M: int) -> list[Band]:
    """Equal-width cut-offs covering ``[0, N − 1]``."""
    if M < 1:
        raise ValueError(f"FDM band count M must be >= 1; got {M}")
    if N < 2:
        raise ValueError(f"FDM requires N >= 2; got {N}")
    edges = np.linspace(-1, N - 1, M + 1).round().astype(int)
    bands = [(int(edges[i] + 1), int(edges[i + 1])) for i in range(M)]
    return bands


def equal_energy_cutoffs(X: NDArray[np.float64], M: int) -> list[Band]:
    """Cut-offs chosen so each band carries roughly equal DCT-spectrum energy."""
    if M < 1:
        raise ValueError(f"FDM band count M must be >= 1; got {M}")
    energy = X.astype(np.float64) ** 2
    cum = np.cumsum(energy)
    total = cum[-1]
    if total <= 0.0:
        # Degenerate (zero) signal; fall back to equal split.
        return equal_cutoffs(X.size, M)
    targets = np.linspace(0.0, total, M + 1)[1:-1]
    edges = [int(np.searchsorted(cum, t)) for t in targets]
    edges = sorted(set(edges))
    bands: list[Band] = []
    prev = -1
    for e in edges:
        bands.append((prev + 1, e))
        prev = e
    bands.append((prev + 1, X.size - 1))
    # If we collapsed bands due to ties, pad with empty bands at the end so
    # the caller still gets exactly M items. Empty bands produce zero AFIBFs.
    while len(bands) < M:
        bands.append((X.size - 1, X.size - 2))  # empty (high < low)
    return bands[:M]


def cutoffs(
    N: int,
    M: int,
    mode: CutoffMode = "dyadic",
    *,
    X: NDArray[np.float64] | None = None,
) -> list[Band]:
    """Resolve a cut-off mode name into an explicit list of bands."""
    if mode == "dyadic":
        return dyadic_cutoffs(N, M)
    if mode == "equal":
        return equal_cutoffs(N, M)
    if mode == "equal_energy":
        if X is None:
            raise ValueError("equal_energy cut-offs require the DCT spectrum X")
        return equal_energy_cutoffs(X, M)
    raise ValueError(f"Unknown cut-off mode: {mode!r}")


# ----------------------------------------------------------------------------- #
# ZPF mask  --  Singh 2018 Eq. (3.17)                                            #
# ----------------------------------------------------------------------------- #


def zpf_mask(N: int, low: int, high: int) -> NDArray[np.float64]:
    """Zero-phase filter mask  --  Implements Singh 2018 Eq. (3.17).

    ``H_i[k] = 1`` if ``low ≤ k ≤ high`` else ``0``.  The DCT cosine basis
    is unaltered in magnitude and phase inside the band, hence "zero-phase".
    """
    if low < 0 or high >= N:
        raise ValueError(f"Band [{low}, {high}] out of range for N={N}")
    h = np.zeros(N, dtype=np.float64)
    if high >= low:
        h[low:high + 1] = 1.0
    return h


# ----------------------------------------------------------------------------- #
# AFIBF / FIBF construction  --  Singh 2018 Eq. (3.13), (3.14), (3.16)            #
# ----------------------------------------------------------------------------- #


def _sin_basis(N: int) -> NDArray[np.float64]:
    """Return the ``N × N`` matrix ``B[n, k] = sin((n + ½) k π / N)``."""
    n = np.arange(N).reshape(N, 1)
    k = np.arange(N).reshape(1, N)
    return np.sin((n + 0.5) * k * np.pi / N)


def fibf(X: NDArray[np.float64], low: int, high: int) -> NDArray[np.float64]:
    """``i``-th FIBF  --  Implements Singh 2018 Eq. (3.16).

    ``x_i[n] = √(2/N) Σ_{k = low}^{high} X[k] · cos(πk(2n+1)/(2N))``.
    """
    N = X.size
    Xb = np.zeros_like(X, dtype=np.float64)
    if high >= low:
        Xb[low:high + 1] = X[low:high + 1]
    return idct2(Xb)


def afibf(X: NDArray[np.float64], low: int, high: int) -> NDArray[np.complex128]:
    """``i``-th AFIBF  --  Implements Singh 2018 Eq. (3.14).

    ``z̃_{c2,i}[n] = √(2/N) Σ_{k=low}^{high} X[k] · exp(jπk(2n+1)/(2N))
                  = x_i[n] + j · x̃_{c2,i}[n]``.

    The sin basis used for the imaginary part is the same one used by
    ``fqt.fcqt2`` (Eq. 3.7) — restricting summation to the band.
    """
    N = X.size
    Xb = np.zeros_like(X, dtype=np.float64)
    if high >= low:
        Xb[low:high + 1] = X[low:high + 1]
    # FIBF (real part) via SciPy IDCT-2.
    x_real = idct2(Xb)
    # Quadrature partner via explicit sin basis  --  Eq. (3.7) applied to Xb.
    sin_basis = _sin_basis(N)
    b = math.sqrt(2.0 / N)
    x_imag = b * (sin_basis @ Xb)
    z = np.empty(N, dtype=np.complex128)
    z.real = x_real
    z.imag = x_imag
    return z


# ----------------------------------------------------------------------------- #
# DCT-FDM driver  --  Singh 2018 Algorithm 1                                    #
# ----------------------------------------------------------------------------- #


def fdm_dct_fsas(
    x: NDArray[np.float64],
    M: int,
    *,
    mode: CutoffMode = "dyadic",
    bands: Sequence[Band] | None = None,
) -> tuple[list[NDArray[np.complex128]], list[Band]]:
    """Decompose ``x`` into ``M`` AFIBFs via DCT-FDM  --  Implements Singh 2018 Algorithm 1.

    Parameters
    ----------
    x : ndarray, shape ``(N,)``, dtype float64
        Real signal.
    M : int
        Number of AFIBFs.
    mode : {"dyadic", "equal", "equal_energy"}, default "dyadic"
        Cut-off scheme. Ignored when ``bands`` is provided.
    bands : sequence of ``(low, high)`` tuples, optional
        Explicit band boundaries. If given, overrides ``mode``.

    Returns
    -------
    afibfs : list of ``M`` complex128 arrays of shape ``(N,)``
        ``z̃_{c2,i}[n]`` for ``i = 1, …, M`` (Eq. 3.13–3.14).
    bands : list of ``M`` ``(low, high)`` tuples
        The DCT-bin index ranges that produced each AFIBF.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1:
        raise ValueError(f"FDM expects 1-D input; got shape {x_arr.shape}")
    N = x_arr.size
    X = dct2(x_arr)  # Algorithm 1 step 2.
    resolved_bands: list[Band]
    if bands is not None:
        resolved_bands = list(bands)
    else:
        resolved_bands = cutoffs(N, M, mode, X=X)
    if len(resolved_bands) != M:
        raise ValueError(
            f"Resolved {len(resolved_bands)} bands but M={M}; "
            "supply explicit bands to override."
        )
    afibfs = [afibf(X, low, high) for low, high in resolved_bands]
    return afibfs, resolved_bands


def fdm_dct_gas(
    x: NDArray[np.float64],
    M: int,
    *,
    mode: CutoffMode = "dyadic",
    bands: Sequence[Band] | None = None,
) -> tuple[list[NDArray[np.complex128]], list[Band]]:
    """DCT-GAS-FDM decomposition  --  Implements Singh 2018 Eq. (3.15)–(3.16).

    Same as ``fdm_dct_fsas`` but the imaginary part of each output is the
    Hilbert transform of the FIBF (so the output satisfies all five GAS
    properties P1–P5, not only P1–P2 like the FSAS variant).
    """
    from scipy.signal import hilbert  # local import: optional dep

    afibfs_fsas, resolved_bands = fdm_dct_fsas(x, M, mode=mode, bands=bands)
    # Replace each imaginary part with the HT of the FIBF (Eq. 3.15).
    afibfs_gas: list[NDArray[np.complex128]] = []
    for z in afibfs_fsas:
        x_i = z.real
        z_gas = np.asarray(hilbert(x_i), dtype=np.complex128)
        afibfs_gas.append(z_gas)
    return afibfs_gas, resolved_bands


def reconstruct(afibfs: list[NDArray[np.complex128]]) -> NDArray[np.complex128]:
    """Sum the AFIBFs back into the full FSAS  --  Singh 2018 Eq. (2.7), (3.13)."""
    if not afibfs:
        raise ValueError("reconstruct requires at least one AFIBF")
    out = np.zeros_like(afibfs[0], dtype=np.complex128)
    for z in afibfs:
        out += z
    return out


__all__ = [
    "Band",
    "CutoffMode",
    "dyadic_cutoffs",
    "equal_cutoffs",
    "equal_energy_cutoffs",
    "cutoffs",
    "zpf_mask",
    "fibf",
    "afibf",
    "fdm_dct_fsas",
    "fdm_dct_gas",
    "reconstruct",
]
