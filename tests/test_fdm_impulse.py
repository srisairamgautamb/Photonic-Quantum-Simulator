"""Reproduce Singh 2018 Fig. 2 — unit-impulse FSAS instantaneous frequency.

Setup (Singh §4.1, page 9):

    x[n] = δ[n − n₀]   with   n₀ = 499,   F_s = 100 Hz,   N = 1000.

Singh's analytical result is that the FSAS representation gives instantaneous
frequency

    ω[n] = π/2  rad/sample   ⟺   f[n] = F_s / 4 = 25 Hz

at the impulse location, valid for the band-limited continuous-time analytic
signal of an impulse.

Acceptance gate (Phase-0 spec, see ``docs/equations.md`` §4):

    | f[n₀] − F_s/4 | / (F_s/4)  <  IMPULSE_IF_TOL  =  1e-6.

Notes
-----
Singh's Fig. 2(b)(ii) plots IF as a flat line at 25 Hz across the whole signal;
discretely, the FSAS imaginary part flips sign every sample away from ``n₀``,
so pointwise IF alternates between 0 and ``F_s/2`` (mean ``F_s/4``). The exact
impulse-location identity is preserved bit-for-bit by ``numpy.angle`` — see
``docs/phase_notes/phase0.md`` for a full derivation. The mean of |IF − F_s/4|
across the central region is therefore monitored separately, with a wider
tolerance.
"""

from __future__ import annotations

import numpy as np
import pytest

from hqp.constants import IMPULSE_IF_TOL
from hqp.singh.fsas import fsas_dct2
from hqp.singh.tfe import (
    instantaneous_amplitude,
    instantaneous_frequency,
    instantaneous_phase,
)

_FS = 100.0
_N = 1000
_N0 = 499


def _impulse() -> np.ndarray:
    x = np.zeros(_N, dtype=np.float64)
    x[_N0] = 1.0
    return x


@pytest.mark.paper
@pytest.mark.physics
def test_fsas_impulse_if_at_n0() -> None:
    """Singh Fig. 2 acceptance gate — IF at impulse location is exactly F_s/4."""
    x = _impulse()
    z = fsas_dct2(x)
    f_if = instantaneous_frequency(z, fs=_FS, mode="cfd", unwrap=True)
    target = _FS / 4.0
    rel_err = abs(f_if[_N0] - target) / target
    assert rel_err < IMPULSE_IF_TOL, (
        f"Impulse IF[n0] failed: got {f_if[_N0]:.10f} Hz, target {target} Hz, "
        f"rel-err {rel_err:.3e} > {IMPULSE_IF_TOL:.0e}"
    )


@pytest.mark.paper
def test_fsas_impulse_phase_pattern() -> None:
    """Around ``n₀`` the FSAS phase obeys the (π/2)·(n − n₀) discrete signature.

    At ``n = n₀ ± 1`` the real part of the FSAS is exactly zero (the impulse
    sits on a single sample), so ``atan2(Im, 0) = ± π/2`` is robust.
    """
    z = fsas_dct2(_impulse())
    phi = instantaneous_phase(z)
    # Adjacent samples to the impulse must have phases ±π/2.
    assert np.isclose(phi[_N0 - 1], -np.pi / 2, atol=1e-12), (
        f"phi[n0-1] = {phi[_N0 - 1]} (expected -π/2)"
    )
    assert np.isclose(phi[_N0 + 1], +np.pi / 2, atol=1e-12), (
        f"phi[n0+1] = {phi[_N0 + 1]} (expected +π/2)"
    )


@pytest.mark.paper
def test_fsas_impulse_amplitude_peaks_at_n0() -> None:
    """The FSAS instantaneous amplitude has its maximum at ``n = n₀``."""
    z = fsas_dct2(_impulse())
    a = instantaneous_amplitude(z)
    n_peak = int(np.argmax(a))
    assert n_peak == _N0, f"FSAS IA peaks at n={n_peak}, expected n0={_N0}"
    # Singh's continuous theory: a[n0] = 1 (impulse magnitude). The discrete
    # version should hit 1 exactly because the real part at n0 is x[n0] = 1
    # and the imaginary part vanishes by symmetry of the sin basis around n0.
    assert np.isclose(a[_N0], 1.0, atol=1e-6), f"a[n0] = {a[_N0]}, expected 1.0"


@pytest.mark.paper
def test_fsas_impulse_mean_if_ffd_matches_paper() -> None:
    """Singh Fig. 2(b)(ii) — FFD-IF averages to F_s/4 = 25 Hz across the signal.

    The discrete FSAS imaginary part flips sign every sample, so the FFD
    phase difference is alternately ``+π`` (→ ω = π by Eq. 2.6) and ``-π``
    (→ ω = 0). The arithmetic mean of these is ``π/2`` rad/sample =
    ``F_s/4 = 25 Hz``, reproducing Singh's "constant 25 Hz" claim in Fig.
    2(b)(ii) on average. We exclude 50 boundary samples on each side because
    the FFD approaches the boundary with a one-sided stencil.
    """
    z = fsas_dct2(_impulse())
    f_if_ffd = instantaneous_frequency(z, fs=_FS, mode="ffd", unwrap=False)
    central = f_if_ffd[50:-50]
    mean = float(np.mean(central))
    assert abs(mean - _FS / 4.0) < 0.05, (
        f"FFD-IF central mean = {mean:.6f} Hz, expected ≈ {_FS/4} Hz"
    )


@pytest.mark.paper
def test_fsas_impulse_if_in_nyquist_band() -> None:
    """The Eq. (2.6) positive-IF rule keeps every IF estimate in ``[0, F_s/2]``."""
    z = fsas_dct2(_impulse())
    f_if = instantaneous_frequency(z, fs=_FS, mode="cfd", unwrap=True)
    # Allow a tiny floating-point overshoot at boundary samples.
    eps = 1e-6
    assert (f_if >= -eps).all(), f"IF below 0: min = {f_if.min()}"
    assert (f_if <= _FS / 2.0 + eps).all(), f"IF above F_s/2: max = {f_if.max()}"
