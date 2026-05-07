"""``hqp.singh.tfe`` — instantaneous amplitude/phase/frequency and TFE.

Implements the time–frequency–energy primitives of Singh (2018) §2 and the
FDM-aware polar form of Eq. (3.18).

References
----------
Singh, P. (2018). R. Soc. Open Sci. **5**: 181131.
    - Eq. (2.4a): polar form  ``z[n] = a[n] e^{j φ[n]}``                   (page 4)
    - Eq. (2.4b): IA  ``a[n] = √(x²[n] + x̃²[n])``                          (page 4)
    - Eq. (2.4c): IP  ``φ[n] = arctan(x̃[n]/x[n])``  (use ``atan2``)        (page 4)
    - Eq. (2.4d): IF  ``f[n] = ω_d[n] / (2π)``                              (page 4)
    - Eq. (2.5a–c): FFD / BFD / CFD finite-difference of phase              (page 4)
    - Eq. (2.6):   positive-IF rule  ``ω = φ_d`` if ``≥ 0`` else ``φ_d + π``   (page 4)
    - Eq. (3.18a/b): polar form for FSAS-FDM and GAS-FDM AFIBFs              (page 8)

This module is *signal processing only*. The mapping to LOQC is in
``docs/bridge.md``.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

PhaseDiffMode = Literal["ffd", "bfd", "cfd"]


# ----------------------------------------------------------------------------- #
# Polar decomposition  --  Singh 2018 Eq. (2.4a-c)                              #
# ----------------------------------------------------------------------------- #


def instantaneous_amplitude(z: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Instantaneous amplitude  --  Implements Singh 2018 Eq. (2.4b).

    ``a[n] = |z[n]| = √(Re(z)² + Im(z)²)``.
    """
    return np.abs(np.asarray(z, dtype=np.complex128))


def instantaneous_phase(z: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Instantaneous phase  --  Implements Singh 2018 Eq. (2.4c).

    Uses ``atan2(Im(z), Re(z))`` (range ``(-π, π]``) per Singh page 4 prose.
    """
    return np.angle(np.asarray(z, dtype=np.complex128))


def polar(z: NDArray[np.complex128]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Joint polar decomposition  --  Implements Singh 2018 Eq. (2.4a).

    Returns
    -------
    (amplitude, phase) : tuple of float64 arrays.
    """
    z_arr = np.asarray(z, dtype=np.complex128)
    return np.abs(z_arr), np.angle(z_arr)


# ----------------------------------------------------------------------------- #
# Phase finite differences  --  Singh 2018 Eq. (2.5a-c)                         #
# ----------------------------------------------------------------------------- #


def phase_diff(
    phi: NDArray[np.float64],
    *,
    mode: PhaseDiffMode = "cfd",
    unwrap: bool = True,
) -> NDArray[np.float64]:
    """Discrete phase derivative  --  Implements Singh 2018 Eq. (2.5a/b/c).

    Parameters
    ----------
    phi : ndarray, shape ``(N,)``
        Wrapped or unwrapped instantaneous phase, in radians.
    mode : {"ffd", "bfd", "cfd"}
        Finite-difference scheme:

          * ``ffd`` -- forward, ``φ[n+1] − φ[n]``                  (Eq. 2.5a)
          * ``bfd`` -- backward, ``φ[n] − φ[n−1]``                 (Eq. 2.5b)
          * ``cfd`` -- central, ``(φ[n+1] − φ[n−1]) / 2``           (Eq. 2.5c)
    unwrap : bool, default True
        If True, apply ``numpy.unwrap`` first so that branch jumps in ``atan2``
        do not contaminate the derivative. Set False to obtain the literal
        finite difference of the wrapped phase, then rely on Eq. (2.6) to
        recover a positive IF.

    Returns
    -------
    ndarray, shape ``(N,)``, dtype float64
        Discrete phase derivative ``φ_d[n]`` in rad/sample. Boundary samples
        are filled by replicating the nearest interior value (no NaNs).
    """
    phi_arr = np.asarray(phi, dtype=np.float64).copy()
    if unwrap:
        phi_arr = np.unwrap(phi_arr)
    N = phi_arr.size
    out = np.empty(N, dtype=np.float64)
    if mode == "ffd":  # Eq. (2.5a)
        out[:-1] = phi_arr[1:] - phi_arr[:-1]
        out[-1] = out[-2] if N >= 2 else 0.0
    elif mode == "bfd":  # Eq. (2.5b)
        out[1:] = phi_arr[1:] - phi_arr[:-1]
        out[0] = out[1] if N >= 2 else 0.0
    elif mode == "cfd":  # Eq. (2.5c)
        out[1:-1] = 0.5 * (phi_arr[2:] - phi_arr[:-2])
        out[0] = phi_arr[1] - phi_arr[0] if N >= 2 else 0.0
        out[-1] = phi_arr[-1] - phi_arr[-2] if N >= 2 else 0.0
    else:  # pragma: no cover - guarded by Literal
        raise ValueError(f"phase_diff: unknown mode {mode!r}; expected ffd/bfd/cfd")
    return out


def positive_if(phi_d: NDArray[np.float64]) -> NDArray[np.float64]:
    """Positive-IF rule  --  Implements Singh 2018 Eq. (2.6).

    ``ω[n] = φ_d[n]`` if ``φ_d ≥ 0``, else ``ω[n] = φ_d[n] + π`` (because
    ``tan(φ) = tan(φ + kπ)``).
    """
    arr = np.asarray(phi_d, dtype=np.float64)
    return np.where(arr >= 0.0, arr, arr + np.pi)


# ----------------------------------------------------------------------------- #
# Instantaneous frequency in physical units (Hz)  --  Singh 2018 Eq. (2.4d)     #
# ----------------------------------------------------------------------------- #


def instantaneous_frequency(
    z: NDArray[np.complex128],
    fs: float,
    *,
    mode: PhaseDiffMode = "cfd",
    unwrap: bool = True,
    enforce_positive: bool = True,
) -> NDArray[np.float64]:
    """Instantaneous frequency in Hz  --  Implements Singh 2018 Eq. (2.4d).

    ``f[n] = ω[n] · F_s / (2π)``, where ``ω[n]`` is the (optionally
    sign-corrected) phase derivative of the analytic signal ``z``.

    Parameters
    ----------
    z : ndarray of complex128
        FSAS or GAS analytic signal, length ``N``.
    fs : float
        Sampling frequency in Hz.
    mode : {"ffd", "bfd", "cfd"}, default "cfd"
        Phase-difference scheme (Eq. 2.5).
    unwrap : bool, default True
        Apply ``numpy.unwrap`` to the phase before differencing.
    enforce_positive : bool, default True
        Apply the Eq. (2.6) positive-IF rule. Setting False returns the raw
        (possibly negative) IF, which can be useful for diagnostics on
        multicomponent signals (Singh page 4 caveat).

    Returns
    -------
    ndarray, shape ``(N,)``, dtype float64
        Instantaneous frequency in Hz. With ``enforce_positive=True`` the
        result lies in ``[0, F_s / 2]``.
    """
    if fs <= 0.0:
        raise ValueError(f"fs must be > 0; got {fs}")
    phi = instantaneous_phase(z)
    phi_d = phase_diff(phi, mode=mode, unwrap=unwrap)
    omega = positive_if(phi_d) if enforce_positive else phi_d
    return omega * fs / (2.0 * np.pi)


# ----------------------------------------------------------------------------- #
# 3-D Time–Frequency–Energy distribution  --  Singh 2018 Eq. (3.18)             #
# ----------------------------------------------------------------------------- #


def tfe_distribution(
    z: NDArray[np.complex128],
    fs: float,
    *,
    energy: bool = True,
    mode: PhaseDiffMode = "cfd",
    unwrap: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """3-D TFE distribution  --  Implements Singh 2018 Eq. (3.18).

    Returns three length-``N`` arrays ``(t, f, w)`` representing time
    (in seconds), instantaneous frequency (Hz), and the third axis ``w``
    which is the squared amplitude (energy density) when ``energy=True``
    or the linear amplitude when ``energy=False``. These are the per-sample
    coordinates of Singh's 3-D plots ``{n, f̂_i[n], â_i²[n]}`` (Eq. 3.18).
    """
    z_arr = np.asarray(z, dtype=np.complex128)
    N = z_arr.size
    t = np.arange(N) / fs
    f = instantaneous_frequency(z_arr, fs, mode=mode, unwrap=unwrap)
    a = instantaneous_amplitude(z_arr)
    w = a * a if energy else a
    return t, f, w


def tfe_fsas_fdm(
    z_list: list[NDArray[np.complex128]],
    fs: float,
    *,
    energy: bool = True,
) -> list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]]:
    """Per-AFIBF TFE distributions for FSAS-FDM output  --  Singh 2018 Eq. (3.18a).

    Given a list of ``M`` AFIBFs ``z̃_{c2,i}[n]`` (typically returned by
    ``hqp.singh.fdm.fdm_dct_fsas``), produce the per-band ``(t, f̂_i, â_i²)``
    TFE coordinates as described by Eq. (3.18a).
    """
    return [tfe_distribution(z, fs, energy=energy) for z in z_list]


__all__ = [
    "instantaneous_amplitude",
    "instantaneous_phase",
    "polar",
    "phase_diff",
    "positive_if",
    "instantaneous_frequency",
    "tfe_distribution",
    "tfe_fsas_fdm",
]
