"""Phase-5 tests — ``hqp.algorithms.boson_sampling`` Aaronson–Arkhipov primitive.

Locks in the contracts spelled out in ``docs/phase_notes/phase4.md`` §5
and in :mod:`hqp.algorithms.boson_sampling`'s module docstring.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from scipy.stats import chisquare

from hqp.algorithms.boson_sampling import (
    _hand_amplitude_brute,
    boson_sampling_distribution,
    boson_sampling_sample,
    haar_unitary,
    output_basis_size,
    output_probability,
)
from hqp.optics.fock import FockState, apply_unitary


# ----------------------------------------------------------------------------- #
# Haar unitary                                                                  #
# ----------------------------------------------------------------------------- #


@pytest.mark.parametrize("M", [1, 2, 3, 5, 8])
def test_haar_unitary_is_unitary(M: int) -> None:
    rng = np.random.default_rng(0xAA + M)
    U = haar_unitary(M, rng=rng)
    assert U.shape == (M, M)
    assert U.dtype == np.complex128
    assert np.allclose(U @ U.conj().T, np.eye(M), atol=1e-12)


def test_haar_unitary_validates_M() -> None:
    with pytest.raises(ValueError):
        haar_unitary(0)


def test_haar_unitary_default_rng() -> None:
    """Default RNG path is exercised."""
    U = haar_unitary(3)
    assert np.allclose(U @ U.conj().T, np.eye(3), atol=1e-12)


# ----------------------------------------------------------------------------- #
# Output probability formula                                                    #
# ----------------------------------------------------------------------------- #


def test_output_probability_photon_number_mismatch_is_zero() -> None:
    rng = np.random.default_rng(0xBB)
    U = haar_unitary(3, rng=rng)
    p = output_probability(U, n_in=[1, 1, 0], m_out=[1, 0, 0])
    assert p == 0.0


def test_output_probability_vacuum_is_unit() -> None:
    """``\\|⟨0\\|U\\|0⟩\\|² = 1`` for any unitary ``U``."""
    rng = np.random.default_rng(0xCC)
    U = haar_unitary(4, rng=rng)
    p = output_probability(U, n_in=[0, 0, 0, 0], m_out=[0, 0, 0, 0])
    assert p == pytest.approx(1.0, abs=1e-15)


@pytest.mark.physics
@pytest.mark.parametrize("M, n", [(2, 1), (2, 2), (3, 2), (4, 2), (4, 3)])
def test_output_probability_matches_brute_force(M: int, n: int) -> None:
    """Ryser-based probability matches the brute-force permutation sum."""
    rng = np.random.default_rng(0x100 + 10 * M + n)
    U = haar_unitary(M, rng=rng)
    # Random integer composition for n_in
    n_in = [0] * M
    for k in range(n):
        n_in[k % M] += 1
    basis, probs = boson_sampling_distribution(U, n_in)
    for i, m in enumerate(basis):
        amp = _hand_amplitude_brute(U, n_in, m)
        assert np.isclose(probs[i], abs(amp) ** 2, atol=1e-12)


def test_output_probability_validates_inputs() -> None:
    U = haar_unitary(3, rng=np.random.default_rng(0xDD))
    with pytest.raises(ValueError):
        output_probability(np.zeros((2, 3), dtype=np.complex128), [0, 0], [0, 0, 0])
    with pytest.raises(ValueError):
        output_probability(U, n_in=[1, 0], m_out=[1, 0, 0])  # wrong length
    with pytest.raises(ValueError):
        output_probability(U, n_in=[-1, 0, 0], m_out=[0, 0, 0])  # negative


# ----------------------------------------------------------------------------- #
# Distribution                                                                  #
# ----------------------------------------------------------------------------- #


@pytest.mark.physics
@pytest.mark.parametrize("M, n", [(2, 1), (3, 2), (4, 3), (6, 3)])
def test_distribution_sums_to_one(M: int, n: int) -> None:
    """``Σ p(m \\| n) = 1`` for any unitary ``U`` (a unitarity statement)."""
    rng = np.random.default_rng(0x200 + 10 * M + n)
    U = haar_unitary(M, rng=rng)
    n_in = [0] * M
    for k in range(n):
        n_in[k % M] += 1
    _, probs = boson_sampling_distribution(U, n_in)
    assert probs.sum() == pytest.approx(1.0, abs=1e-12)


def test_distribution_basis_cardinality() -> None:
    """Basis cardinality matches ``C(M + n − 1, n)``."""
    rng = np.random.default_rng(0x300)
    M, n = 5, 3
    U = haar_unitary(M, rng=rng)
    n_in = (1, 1, 1, 0, 0)
    basis, probs = boson_sampling_distribution(U, n_in)
    assert len(basis) == output_basis_size(M, n)
    assert probs.size == output_basis_size(M, n)


def test_distribution_validates_inputs() -> None:
    U = haar_unitary(3, rng=np.random.default_rng(0xEE))
    with pytest.raises(ValueError):
        boson_sampling_distribution(U, n_in=[1, 0])  # wrong length
    with pytest.raises(ValueError):
        boson_sampling_distribution(U, n_in=[-1, 0, 0])
    with pytest.raises(ValueError):
        boson_sampling_distribution(np.zeros((2, 3), dtype=np.complex128), [0, 0])


# ----------------------------------------------------------------------------- #
# Cross-check with apply_unitary                                                #
# ----------------------------------------------------------------------------- #


@pytest.mark.physics
def test_distribution_matches_apply_unitary() -> None:
    """``boson_sampling_distribution`` matches ``\\|apply_unitary.amplitude\\|²``.

    Both code paths use the same Aaronson–Arkhipov permanent formula
    internally; consistency between them is a sanity check on
    integration with Phase 3.
    """
    rng = np.random.default_rng(0x400)
    M = 4
    U = haar_unitary(M, rng=rng)
    n_in = (1, 1, 1, 0)
    state = FockState.basis_state(M=M, occupations=list(n_in))
    out = apply_unitary(U, state)
    basis, probs = boson_sampling_distribution(U, n_in)
    for i, m in enumerate(basis):
        amp = out.amplitude(m)
        assert np.isclose(probs[i], abs(amp) ** 2, atol=1e-12), (
            f"|{m}>: probs={probs[i]}, |apply_unitary|²={abs(amp)**2}"
        )


# ----------------------------------------------------------------------------- #
# Phase-5 acceptance gate: n = 3, M = 6 analytical match                        #
# ----------------------------------------------------------------------------- #


@pytest.mark.physics
@pytest.mark.paper
def test_n3_M6_DFT_distribution_matches_brute_force() -> None:
    """Phase-4 hand-off acceptance gate (1):
    Ryser-based ``apply_unitary`` reproduces every analytical amplitude
    in the ``n = 3, M = 6`` test case to ``< 1e-12``.

    Test case: discrete Fourier transform on ``M = 6`` modes,
    input ``\\|1, 1, 1, 0, 0, 0⟩``. Compare every output probability
    against the brute-force ``Σ_σ ∏ A[i, σ(i)]`` permanent definition.
    """
    M = 6
    omega = np.exp(2j * np.pi / M)
    DFT = (1.0 / np.sqrt(M)) * np.array(
        [[omega ** (i * j) for j in range(M)] for i in range(M)],
        dtype=np.complex128,
    )
    n_in = (1, 1, 1, 0, 0, 0)
    basis, probs = boson_sampling_distribution(DFT, n_in)
    assert len(basis) == 56  # C(8, 3) = 56
    assert probs.sum() == pytest.approx(1.0, abs=1e-12)
    for i, m in enumerate(basis):
        amp = _hand_amplitude_brute(DFT, n_in, m)
        assert np.isclose(probs[i], abs(amp) ** 2, atol=1e-12), (
            f"DFT |{m}>: probs={probs[i]:.12f}, brute=|{amp}|²={abs(amp)**2:.12f}"
        )


# ----------------------------------------------------------------------------- #
# Phase-5 acceptance gate: sampling consistency                                 #
# ----------------------------------------------------------------------------- #


@pytest.mark.physics
@pytest.mark.paper
def test_sampling_chisquare_passes_at_p_gt_0_01() -> None:
    """Phase-4 hand-off acceptance gate (2):
    Drawing ``10⁴`` shots from the BosonSampling distribution and
    comparing the empirical histogram against the analytical PMF
    passes a chi-square test at ``p > 0.01`` (with seeded RNG).
    """
    rng = np.random.default_rng(0xC0FFEE)
    M = 4
    U = haar_unitary(M, rng=rng)
    n_in = (1, 1, 0, 0)
    basis, probs = boson_sampling_distribution(U, n_in)

    n_shots = 10_000
    samples = boson_sampling_sample(U, n_in, n_shots, rng=rng)
    counts = Counter(samples)
    observed = np.array([counts.get(b, 0) for b in basis], dtype=np.float64)
    expected = probs * n_shots

    # Drop bins with expected count < 5 (chi-square asymptotic regime).
    mask = expected >= 5.0
    assert mask.sum() >= 4, "Need at least 4 bins for a meaningful chi-square"
    obs_kept = observed[mask]
    exp_kept = expected[mask]
    # Renormalise so totals match (drops some shots with low-prob bins).
    obs_kept = obs_kept * (exp_kept.sum() / obs_kept.sum())
    chi2_stat, p_value = chisquare(f_obs=obs_kept, f_exp=exp_kept)
    assert p_value > 0.01, (
        f"chi-square p-value {p_value:.4f} below 0.01 — "
        f"chi2={chi2_stat:.2f}, dof={len(exp_kept) - 1}"
    )


# ----------------------------------------------------------------------------- #
# Sampler — basic checks                                                        #
# ----------------------------------------------------------------------------- #


def test_sampler_returns_correct_count() -> None:
    rng = np.random.default_rng(0x500)
    U = haar_unitary(3, rng=rng)
    samples = boson_sampling_sample(U, [1, 1, 0], n_shots=42, rng=rng)
    assert len(samples) == 42
    for s in samples:
        assert sum(s) == 2  # photon-number conservation


def test_sampler_zero_shots_is_empty() -> None:
    rng = np.random.default_rng(0x501)
    U = haar_unitary(2, rng=rng)
    samples = boson_sampling_sample(U, [1, 0], n_shots=0, rng=rng)
    assert samples == []


def test_sampler_validates_n_shots() -> None:
    rng = np.random.default_rng(0x502)
    U = haar_unitary(2, rng=rng)
    with pytest.raises(ValueError):
        boson_sampling_sample(U, [1, 0], n_shots=-1, rng=rng)


def test_sampler_default_rng() -> None:
    """Default RNG path is exercised; result is non-deterministic but well-formed."""
    U = haar_unitary(2, rng=np.random.default_rng(0x503))
    samples = boson_sampling_sample(U, [1, 0], n_shots=5)
    assert len(samples) == 5


def test_sampler_seeded_reproducible() -> None:
    """Same seed → same samples."""
    rng_U = np.random.default_rng(0x504)
    U = haar_unitary(3, rng=rng_U)
    s1 = boson_sampling_sample(U, [1, 1, 0], 100, rng=np.random.default_rng(0xAB))
    s2 = boson_sampling_sample(U, [1, 1, 0], 100, rng=np.random.default_rng(0xAB))
    assert s1 == s2


# ----------------------------------------------------------------------------- #
# output_basis_size convenience                                                 #
# ----------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "M, n, expected",
    [(2, 1, 2), (3, 2, 6), (4, 3, 20), (6, 3, 56), (8, 4, 330)],
)
def test_output_basis_size(M: int, n: int, expected: int) -> None:
    assert output_basis_size(M, n) == expected
