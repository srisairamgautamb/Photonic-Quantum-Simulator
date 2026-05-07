"""Reproduce Singh 2018 Fig. 3 — chirp-signal FSAS time–frequency-energy plot.

Setup (Singh §4.2, page 9):

    x(t) = cos( 2π · ∫₀ᵗ f(τ) dτ )    with    f(t) = 5 + 95 t  Hz,
    F_s = 1000 Hz,   t ∈ [0, 1) s,   N = 1000.

Singh's Fig. 3(b) shows the FSAS-derived TFE ridge tracking the analytic IF
``f(t) = 5 + 95 t`` Hz; his Fig. 3(c) shows the GAS-via-Hilbert ridge with
visibly more leakage at both ends. We reproduce both observations.

Acceptance gate (Phase-0 spec, see ``docs/equations.md`` §4):

    relative MAE of FSAS-IF vs analytic IF  <  CHIRP_RIDGE_REL_MAE_TOL = 5e-3
                                                (normalised by 95 Hz span)

We additionally require that the FSAS estimator beats the GAS-via-HT
estimator on the same signal (Singh's §4.2 qualitative claim).
"""

from __future__ import annotations

import numpy as np
import pytest

from hqp.constants import CHIRP_BOUNDARY_TRIM, CHIRP_RIDGE_REL_MAE_TOL
from hqp.singh.fsas import fsas_dct2, gas_via_ht
from hqp.singh.tfe import instantaneous_frequency, tfe_distribution

_FS = 1000.0
_N = 1000
_F0 = 5.0
_F1 = 100.0
_F_SPAN = _F1 - _F0  # 95 Hz


def _chirp() -> tuple[np.ndarray, np.ndarray]:
    """Return ``(x, f_analytic)`` for a 5–100 Hz linear chirp at F_s = 1000 Hz."""
    t = np.arange(_N, dtype=np.float64) / _FS
    # Phase: 2π·∫₀ᵗ (5 + 95·τ) dτ = 2π·(5t + 95·t²/2)
    phi = 2.0 * np.pi * (_F0 * t + 0.5 * (_F1 - _F0) * t * t)
    x = np.cos(phi)
    f_true = _F0 + (_F1 - _F0) * t
    return x, f_true


@pytest.mark.paper
@pytest.mark.physics
def test_chirp_fsas_if_tracks_analytic() -> None:
    """Phase-0 acceptance gate: FSAS-IF MAE on chirp ridge < ``CHIRP_RIDGE_REL_MAE_TOL``."""
    x, f_true = _chirp()
    z = fsas_dct2(x)
    f_if = instantaneous_frequency(z, fs=_FS, mode="cfd", unwrap=True)
    trim = CHIRP_BOUNDARY_TRIM
    err = np.abs(f_if[trim:-trim] - f_true[trim:-trim])
    rel_mae = float(err.mean() / _F_SPAN)
    assert rel_mae < CHIRP_RIDGE_REL_MAE_TOL, (
        f"FSAS-IF rel-MAE on chirp ridge = {rel_mae:.3e} > {CHIRP_RIDGE_REL_MAE_TOL:.0e}"
    )


@pytest.mark.paper
def test_chirp_fsas_beats_gas_via_ht() -> None:
    """FSAS error < GAS-via-HT error on the chirp (Singh §4.2 qualitative claim)."""
    x, f_true = _chirp()
    z_fsas = fsas_dct2(x)
    z_gas = gas_via_ht(x)
    f_fsas = instantaneous_frequency(z_fsas, fs=_FS)
    f_gas = instantaneous_frequency(z_gas, fs=_FS)
    trim = CHIRP_BOUNDARY_TRIM
    mae_fsas = float(np.abs(f_fsas[trim:-trim] - f_true[trim:-trim]).mean())
    mae_gas = float(np.abs(f_gas[trim:-trim] - f_true[trim:-trim]).mean())
    assert mae_fsas < mae_gas, (
        f"Singh §4.2 violated: FSAS MAE {mae_fsas:.3f} ≥ GAS-HT MAE {mae_gas:.3f}"
    )


@pytest.mark.paper
def test_chirp_tfe_distribution_shape() -> None:
    """``tfe_distribution`` returns three length-N arrays with sensible ranges."""
    x, _ = _chirp()
    z = fsas_dct2(x)
    t, f, w = tfe_distribution(z, fs=_FS)
    assert t.shape == (_N,) and f.shape == (_N,) and w.shape == (_N,)
    # IF in [0, F_s/2]
    eps = 1e-6
    assert (f >= -eps).all() and (f <= _FS / 2.0 + eps).all()
    # Energy density non-negative
    assert (w >= 0.0).all()


@pytest.mark.paper
def test_chirp_if_endpoints_close_to_target() -> None:
    """Away from the very edges (50-sample inset), FSAS-IF tracks the chirp.

    The DCT-2 spectrum of a finite-length chirp has end-of-record leakage
    that blows up the IF estimate within the last ~10 samples (typical
    boundary effect of any windowed estimator). At an inset of 50 samples
    the residual error is bounded by ``2 · CHIRP_RIDGE_REL_MAE_TOL · 95 Hz``.
    """
    x, f_true = _chirp()
    z = fsas_dct2(x)
    f_if = instantaneous_frequency(z, fs=_FS)
    inset = 50
    bound = 2 * CHIRP_RIDGE_REL_MAE_TOL * _F_SPAN
    assert abs(f_if[inset] - f_true[inset]) < bound, (
        f"Start IF off-target: {f_if[inset]:.3f} vs {f_true[inset]:.3f} (bound {bound:.3f})"
    )
    assert abs(f_if[-1 - inset] - f_true[-1 - inset]) < bound, (
        f"End IF off-target: {f_if[-1 - inset]:.3f} vs {f_true[-1 - inset]:.3f} (bound {bound:.3f})"
    )
