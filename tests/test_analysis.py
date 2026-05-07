"""Phase-7 tests — ``hqp.analysis.*`` TFE pipeline, classical-sim, SOQCS bench.

Locks in the contracts spelled out in ``docs/phase_notes/phase6.md`` §5
and in :mod:`hqp.analysis`'s submodule docstrings.
"""

from __future__ import annotations

import numpy as np
import pytest

from hqp.analysis import (
    chirp_acceptance,
    chirp_signal,
    crosscheck_canonical_distributions,
    dft_unitary,
    dominant_ridge,
    hong_ou_mandel_distribution,
    hong_ou_mandel_reference,
    is_classically_tractable,
    max_efficiency_for_classical_regime,
    tfe_pipeline_fsas,
    three_photon_dft_distribution,
    three_photon_dft_reference,
)
from hqp.constants import CHIRP_RIDGE_REL_MAE_TOL


# ----------------------------------------------------------------------------- #
# TFE pipeline                                                                  #
# ----------------------------------------------------------------------------- #


def test_pipeline_validates_inputs() -> None:
    with pytest.raises(ValueError):
        tfe_pipeline_fsas(np.zeros((3, 3)), fs=100.0)
    with pytest.raises(ValueError):
        tfe_pipeline_fsas(np.zeros(8), fs=0.0)


def test_pipeline_M_property() -> None:
    x, _ = chirp_signal(fs=100.0, N=64)
    result = tfe_pipeline_fsas(x, fs=100.0, M=4)
    assert result.M == 4
    assert result.N == 64
    assert result.f_per_band.shape == (4, 64)
    assert result.a_per_band.shape == (4, 64)


def test_chirp_signal_endpoints() -> None:
    x, f_target = chirp_signal(f0=10.0, f1=20.0, fs=100.0, N=200)
    assert x.shape == (200,)
    assert np.isclose(f_target[0], 10.0)
    assert f_target[-1] == pytest.approx(20.0 - (20.0 - 10.0) / 200, abs=1e-12)


@pytest.mark.physics
@pytest.mark.paper
def test_chirp_acceptance_passes_phase0_tol() -> None:
    """Phase-7 acceptance gate: chirp ridge rel-MAE < CHIRP_RIDGE_REL_MAE_TOL.

    Uses the M = 1 single-band path (equivalent to direct fsas_dct2);
    multi-band FDM has known band-switching artefacts that exceed
    this tolerance — see F7.1 in ``docs/findings.md``.
    """
    err = chirp_acceptance()
    assert err < CHIRP_RIDGE_REL_MAE_TOL, (
        f"chirp rel-MAE = {err:.4e} >= {CHIRP_RIDGE_REL_MAE_TOL:.0e}"
    )


def test_dominant_ridge_shape() -> None:
    x, _ = chirp_signal(fs=200.0, N=128)
    result = tfe_pipeline_fsas(x, fs=200.0, M=4)
    ridge = dominant_ridge(result)
    assert ridge.shape == (128,)


def test_chirp_ridge_relative_mae_validates_inputs() -> None:
    from hqp.analysis import chirp_ridge_relative_mae

    a = np.zeros(10)
    b = np.zeros(11)
    with pytest.raises(ValueError):
        chirp_ridge_relative_mae(a, b, span=1.0)
    with pytest.raises(ValueError):
        chirp_ridge_relative_mae(a, np.zeros(10), span=0.0)


# ----------------------------------------------------------------------------- #
# Classical simulability (Rahimi-Keshari)                                       #
# ----------------------------------------------------------------------------- #


def test_max_efficiency_zero_dark_count_is_unity() -> None:
    """``ν = 0 ⇒ η_th = 1``: any efficiency is in the classical regime."""
    assert max_efficiency_for_classical_regime(n_photons=3, dark_count_rate=0.0) == 1.0


def test_max_efficiency_decreases_with_dark_counts() -> None:
    eta1 = max_efficiency_for_classical_regime(3, 0.1)
    eta2 = max_efficiency_for_classical_regime(3, 1.0)
    assert eta1 > eta2


def test_max_efficiency_explicit_formula() -> None:
    """``η_th = 1 / (1 + 2 ν / n)`` (Rahimi-Keshari Eq. 19)."""
    n, nu = 4, 0.5
    expected = 1.0 / (1.0 + 2.0 * nu / n)
    assert max_efficiency_for_classical_regime(n, nu) == pytest.approx(expected)


def test_is_classically_tractable_below_threshold() -> None:
    """Phase-7 acceptance gate: low-eta + non-zero dark counts is classical."""
    assert is_classically_tractable(
        n_photons=3, detection_efficiency=0.1, dark_count_rate=2.0
    )


def test_is_classically_tractable_above_threshold() -> None:
    """High-η with non-trivial dark counts pushed *above* the threshold:
    not in the Rahimi-Keshari classical regime.
    """
    # η_th = 1 / (1 + 2·ν/n); pick (η, ν, n) so that η > η_th cleanly.
    # n = 3, ν = 1.0 → η_th = 1/(1 + 2/3) = 0.6.
    assert not is_classically_tractable(
        n_photons=3, detection_efficiency=0.95, dark_count_rate=1.0
    )


def test_classical_simulability_validates_inputs() -> None:
    with pytest.raises(ValueError):
        max_efficiency_for_classical_regime(n_photons=0, dark_count_rate=1.0)
    with pytest.raises(ValueError):
        max_efficiency_for_classical_regime(n_photons=3, dark_count_rate=-0.1)
    with pytest.raises(ValueError):
        is_classically_tractable(
            n_photons=3, detection_efficiency=1.5, dark_count_rate=0.0
        )


# ----------------------------------------------------------------------------- #
# SOQCS / canonical-reference cross-checks                                      #
# ----------------------------------------------------------------------------- #


def test_HOM_distribution_matches_reference() -> None:
    """Phase-7 acceptance gate: HOM matches Loudon-canonical to ``< 1e-10``."""
    obs = hong_ou_mandel_distribution()
    ref = hong_ou_mandel_reference()
    for k, p_ref in ref.items():
        assert np.isclose(obs[k], p_ref, atol=1e-10), (
            f"HOM mismatch on |{k}>: obs={obs[k]}, ref={p_ref}"
        )


def test_DFT3_3photon_distribution_matches_brute_force() -> None:
    """Phase-7 acceptance gate: 3-photon DFT_3 distribution matches brute-force
    permanent definition to ``< 1e-10`` for every output basis state.
    """
    obs = three_photon_dft_distribution()
    ref = three_photon_dft_reference()
    assert set(obs) == set(ref)
    for k, p_ref in ref.items():
        assert np.isclose(obs[k], p_ref, atol=1e-10), (
            f"DFT3 mismatch on |{k}>: obs={obs[k]}, ref={p_ref}"
        )


def test_DFT3_distribution_sums_to_one() -> None:
    obs = three_photon_dft_distribution()
    assert sum(obs.values()) == pytest.approx(1.0, abs=1e-10)


def test_dft_unitary_is_unitary() -> None:
    for M in (2, 3, 4, 6):
        U = dft_unitary(M)
        assert np.allclose(U @ U.conj().T, np.eye(M), atol=1e-12)


def test_crosscheck_aggregator_passes_all_cases() -> None:
    """The ``crosscheck_canonical_distributions`` aggregator returns all-true."""
    flags = crosscheck_canonical_distributions(atol=1e-10)
    assert all(flags.values()), f"some cases failed: {flags}"
