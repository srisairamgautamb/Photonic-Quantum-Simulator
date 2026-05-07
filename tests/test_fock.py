"""Phase-3 tests — ``hqp.optics.fock`` Fock space, permanent, HOM, ladder ops.

Locks in the contracts spelled out in ``docs/phase_notes/phase2.md`` §5
and in :mod:`hqp.optics.fock`'s module docstring.
"""

from __future__ import annotations

from itertools import permutations as iter_permutations

import numpy as np
import pytest
from scipy.stats import unitary_group

from hqp.constants import ENERGY_TOL
from hqp.optics.fock import (
    FockState,
    annihilation_op,
    apply_unitary,
    creation_op,
    fock_dim,
    permanent,
)
from hqp.optics.gates import BeamSplitter, compose_gates, reck_decomposition


# ----------------------------------------------------------------------------- #
# Permanent (Ryser)                                                             #
# ----------------------------------------------------------------------------- #


def _permanent_brute(A: np.ndarray) -> complex:
    """Definition: ``perm(A) = Σ_σ ∏_i A[i, σ(i)]`` over all permutations σ."""
    n = A.shape[0]
    if n == 0:
        return 1.0 + 0.0j
    return complex(
        sum(np.prod([A[i, p[i]] for i in range(n)]) for p in iter_permutations(range(n)))
    )


def test_permanent_empty_matrix_is_one() -> None:
    assert permanent(np.zeros((0, 0), dtype=np.complex128)) == 1.0 + 0.0j


def test_permanent_one_by_one() -> None:
    assert permanent(np.array([[3.0 + 4.0j]])) == 3.0 + 4.0j


def test_permanent_two_by_two_known_value() -> None:
    A = np.array([[1, 2], [3, 4]], dtype=np.complex128)
    # perm = a*d + b*c
    assert permanent(A) == 1 * 4 + 2 * 3


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_permanent_matches_brute_force(n: int) -> None:
    rng = np.random.default_rng(0xC0DE + n)
    A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    A = A.astype(np.complex128)
    assert np.isclose(permanent(A), _permanent_brute(A), atol=1e-12)


def test_permanent_rejects_nonsquare() -> None:
    with pytest.raises(ValueError):
        permanent(np.zeros((2, 3), dtype=np.complex128))


# ----------------------------------------------------------------------------- #
# fock_dim and basis enumeration                                                #
# ----------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "M, N, expected",
    [
        (1, 0, 1), (1, 5, 1),
        (2, 0, 1), (2, 1, 2), (2, 2, 3), (2, 3, 4),
        (3, 0, 1), (3, 1, 3), (3, 2, 6), (3, 3, 10),
        (4, 2, 10), (4, 3, 20),
    ],
)
def test_fock_dim_matches_stars_and_bars(M: int, N: int, expected: int) -> None:
    assert fock_dim(M, N) == expected


def test_fock_dim_validates_inputs() -> None:
    with pytest.raises(ValueError):
        fock_dim(M=0, N=2)
    with pytest.raises(ValueError):
        fock_dim(M=2, N=-1)


# ----------------------------------------------------------------------------- #
# FockState — factories and properties                                          #
# ----------------------------------------------------------------------------- #


def test_vacuum_is_dim_one() -> None:
    v = FockState.vacuum(M=4)
    assert v.M == 4 and v.N == 0
    assert v.dim == 1
    assert v.amplitudes[0] == 1.0 + 0.0j
    assert v.norm == pytest.approx(1.0)


def test_basis_state_amplitudes_unit_at_correct_index() -> None:
    s = FockState.basis_state(M=3, occupations=[2, 0, 1])
    assert s.M == 3 and s.N == 3
    # Find the basis index that should hold the 1.0
    idx = s.basis.index((2, 0, 1))
    assert s.amplitudes[idx] == 1.0 + 0.0j
    # All other entries are zero.
    others = np.delete(s.amplitudes, idx)
    assert np.all(others == 0.0)


def test_basis_state_validates_inputs() -> None:
    with pytest.raises(ValueError):
        FockState.basis_state(M=2, occupations=[1, 1, 1])  # length mismatch
    with pytest.raises(ValueError):
        FockState.basis_state(M=2, occupations=[-1, 1])  # negative


def test_amplitude_lookup_and_out_of_sector() -> None:
    s = FockState.basis_state(M=2, occupations=[2, 0])
    assert s.amplitude((2, 0)) == 1.0 + 0.0j
    assert s.amplitude((1, 1)) == 0.0
    # Out-of-sector or wrong-shape returns 0
    assert s.amplitude((1, 0)) == 0.0  # wrong N
    assert s.amplitude((1,)) == 0.0  # wrong M
    assert s.amplitude((-1, 3)) == 0.0  # negative entry


def test_probabilities_sum_to_norm_squared() -> None:
    s = FockState.basis_state(M=3, occupations=[1, 0, 1])
    p = s.probabilities()
    assert p.sum() == pytest.approx(s.norm ** 2)


def test_isclose_and_repr() -> None:
    a = FockState.basis_state(M=2, occupations=[1, 1])
    b = FockState.basis_state(M=2, occupations=[1, 1])
    c = FockState.basis_state(M=2, occupations=[2, 0])
    assert a.isclose(b)
    assert not a.isclose(c)
    assert "FockState" in repr(a) and "M=2" in repr(a)


def test_fockstate_validates_inputs() -> None:
    with pytest.raises(ValueError):
        FockState(M=0, N=1, amplitudes=np.zeros(1, dtype=np.complex128))
    with pytest.raises(ValueError):
        FockState(M=2, N=-1, amplitudes=np.zeros(1, dtype=np.complex128))
    with pytest.raises(ValueError):
        FockState(M=2, N=2, amplitudes=np.zeros((3, 3), dtype=np.complex128))  # 2-D
    with pytest.raises(ValueError):
        FockState(M=2, N=2, amplitudes=np.zeros(2, dtype=np.complex128))  # wrong size


def test_fockstate_promotes_dtype() -> None:
    s = FockState(M=2, N=1, amplitudes=np.array([1.0, 0.0], dtype=np.float64))
    assert s.amplitudes.dtype == np.complex128


# ----------------------------------------------------------------------------- #
# apply_unitary — Hong–Ou–Mandel                                                #
# ----------------------------------------------------------------------------- #


@pytest.mark.physics
@pytest.mark.paper
def test_HOM_dip_zero_amplitude_on_11() -> None:
    """``|1, 1⟩`` through 50:50 BS produces zero amplitude on the ``|1, 1⟩`` output."""
    BS50 = (1.0 / np.sqrt(2.0)) * np.array(
        [[1.0, 1.0j], [1.0j, 1.0]], dtype=np.complex128
    )
    state = FockState.basis_state(M=2, occupations=[1, 1])
    out = apply_unitary(BS50, state)
    assert abs(out.amplitude((1, 1))) < 1e-12


@pytest.mark.physics
@pytest.mark.paper
def test_HOM_full_output_amplitudes() -> None:
    """``|1,1⟩`` through ``BS₅₀`` gives ``(i/√2)(|2,0⟩ + |0,2⟩)``."""
    BS50 = (1.0 / np.sqrt(2.0)) * np.array(
        [[1.0, 1.0j], [1.0j, 1.0]], dtype=np.complex128
    )
    state = FockState.basis_state(M=2, occupations=[1, 1])
    out = apply_unitary(BS50, state)
    target = 1j / np.sqrt(2.0)
    assert np.isclose(out.amplitude((2, 0)), target, atol=1e-12)
    assert np.isclose(out.amplitude((0, 2)), target, atol=1e-12)
    assert out.norm == pytest.approx(1.0, abs=1e-12)


# ----------------------------------------------------------------------------- #
# apply_unitary — general properties                                            #
# ----------------------------------------------------------------------------- #


def test_apply_identity_returns_same_state() -> None:
    s = FockState.basis_state(M=3, occupations=[1, 1, 0])
    out = apply_unitary(np.eye(3, dtype=np.complex128), s)
    assert out.isclose(s)


def test_apply_to_vacuum_is_vacuum() -> None:
    """``U |0⟩ = |0⟩`` for any passive-optical ``U``."""
    rng = np.random.default_rng(0x42)
    for M in (2, 3, 5):
        U = unitary_group.rvs(M, random_state=rng)
        v = FockState.vacuum(M=M)
        out = apply_unitary(U, v)
        assert out.isclose(v)


@pytest.mark.physics
@pytest.mark.parametrize("M, N", [(2, 1), (2, 2), (3, 2), (3, 3), (4, 2)])
def test_apply_unitary_preserves_norm(M: int, N: int) -> None:
    """Unitary evolution preserves Σ |c_i|² to ``< 1e-12``."""
    rng = np.random.default_rng(0xBB + 10 * M + N)
    U = unitary_group.rvs(M, random_state=rng)
    # Random superposition over the (M, N) sector
    D = fock_dim(M, N)
    amp = rng.standard_normal(D) + 1j * rng.standard_normal(D)
    amp /= np.linalg.norm(amp)
    s = FockState(M=M, N=N, amplitudes=amp.astype(np.complex128))
    out = apply_unitary(U, s)
    assert out.norm == pytest.approx(1.0, abs=1e-12)


@pytest.mark.physics
def test_apply_unitary_preserves_photon_number() -> None:
    """Output state has the same total photon number ``N`` as the input."""
    rng = np.random.default_rng(0xC1)
    U = unitary_group.rvs(4, random_state=rng)
    s = FockState.basis_state(M=4, occupations=[2, 0, 1, 0])
    out = apply_unitary(U, s)
    assert out.N == s.N == 3


def test_apply_unitary_validates_shape_and_M() -> None:
    s = FockState.basis_state(M=3, occupations=[1, 0, 0])
    with pytest.raises(ValueError):
        apply_unitary(np.zeros((2, 3), dtype=np.complex128), s)  # nonsquare
    with pytest.raises(ValueError):
        apply_unitary(np.eye(2, dtype=np.complex128), s)  # M mismatch


@pytest.mark.physics
def test_apply_unitary_M3_N2_hand_computed() -> None:
    """Hand-computed ``⟨m | U | n⟩`` matches Ryser-based ``apply_unitary`` to ``< 1e-12``.

    Pick a known U (Discrete Fourier Transform on 3 modes), input ``|1, 1, 0⟩``,
    and compare every output amplitude to the formula
    ``perm(U_S) / sqrt(prod m! prod n!)``.
    """
    M, N = 3, 2
    omega = np.exp(2j * np.pi / M)
    U = (1.0 / np.sqrt(M)) * np.array(
        [[1.0, 1.0, 1.0],
         [1.0, omega, omega ** 2],
         [1.0, omega ** 2, omega ** 4]],
        dtype=np.complex128,
    )
    n_in = (1, 1, 0)
    s = FockState.basis_state(M=M, occupations=list(n_in))
    out = apply_unitary(U, s)
    cols = []
    for i, ni in enumerate(n_in):
        cols.extend([i] * ni)
    for m in out.basis:
        rows = []
        for j, mj in enumerate(m):
            rows.extend([j] * mj)
        sub = U[np.ix_(rows, cols)] if rows else np.empty((0, 0), dtype=np.complex128)
        from math import factorial
        denom = np.sqrt(
            float(factorial(m[0]) * factorial(m[1]) * factorial(m[2]))
            * float(factorial(n_in[0]) * factorial(n_in[1]) * factorial(n_in[2]))
        )
        expected = _permanent_brute(sub) / denom
        assert np.isclose(out.amplitude(m), expected, atol=1e-12), (
            f"|{m}>: got {out.amplitude(m)}, expected {expected}"
        )


@pytest.mark.physics
def test_apply_unitary_chains_with_reck() -> None:
    """``apply_unitary(reck_compose(U), state)`` equals ``apply_unitary(U, state)``."""
    rng = np.random.default_rng(0xD3D3)
    M = 4
    U = unitary_group.rvs(M, random_state=rng)
    gates, D = reck_decomposition(U)
    U_recon = compose_gates(gates, M) @ np.diag(D)
    s = FockState.basis_state(M=M, occupations=[1, 0, 1, 0])
    out_direct = apply_unitary(U, s)
    out_recon = apply_unitary(U_recon, s)
    assert out_direct.isclose(out_recon, atol=1e-10)


# ----------------------------------------------------------------------------- #
# Creation / annihilation operators                                             #
# ----------------------------------------------------------------------------- #


def test_creation_op_acts_on_vacuum() -> None:
    """``a†_0 |0, 0⟩ = |1, 0⟩``."""
    A = creation_op(M=2, N=0, mode_idx=0)
    v = FockState.vacuum(M=2).amplitudes
    out = A @ v
    expected = FockState.basis_state(M=2, occupations=[1, 0]).amplitudes
    assert np.allclose(out, expected)


def test_creation_op_sqrt_n_plus_1_factor() -> None:
    """``a†_0 |1, 0⟩ = √2 |2, 0⟩``."""
    A = creation_op(M=2, N=1, mode_idx=0)
    s = FockState.basis_state(M=2, occupations=[1, 0]).amplitudes
    out = A @ s
    target_amp = np.sqrt(2.0)
    expected = target_amp * FockState.basis_state(M=2, occupations=[2, 0]).amplitudes
    assert np.allclose(out, expected)


def test_annihilation_op_sqrt_n_factor() -> None:
    """``a_0 |2, 0⟩ = √2 |1, 0⟩``."""
    A = annihilation_op(M=2, N=2, mode_idx=0)
    s = FockState.basis_state(M=2, occupations=[2, 0]).amplitudes
    out = A @ s
    expected = np.sqrt(2.0) * FockState.basis_state(M=2, occupations=[1, 0]).amplitudes
    assert np.allclose(out, expected)


def test_annihilation_zeroes_unoccupied_mode() -> None:
    """``a_1 |1, 0⟩ = 0``."""
    A = annihilation_op(M=2, N=1, mode_idx=1)
    s = FockState.basis_state(M=2, occupations=[1, 0]).amplitudes
    out = A @ s
    assert np.all(out == 0)


@pytest.mark.physics
def test_canonical_commutator_equals_delta_ij() -> None:
    """``[a_i, a†_j] = δ_{ij} · I`` on each ``F^N`` for which both sides are defined.

    Lift to ``F^N → F^{N+1} → F^N`` for ``a_i a†_j`` and
    ``F^N → F^{N-1} → F^N`` for ``a†_j a_i`` (requires ``N ≥ 1``).
    """
    M = 3
    for N in (0, 1, 2):
        for i in range(M):
            for j in range(M):
                a_dag_j = creation_op(M, N, j)        # F^N -> F^{N+1}
                a_i_after = annihilation_op(M, N + 1, i)  # F^{N+1} -> F^N
                term1 = a_i_after @ a_dag_j           # F^N -> F^N
                if N >= 1:
                    a_i = annihilation_op(M, N, i)    # F^N -> F^{N-1}
                    a_dag_j_after = creation_op(M, N - 1, j)  # F^{N-1} -> F^N
                    term2 = a_dag_j_after @ a_i
                else:
                    term2 = np.zeros_like(term1)
                comm = term1 - term2
                D = fock_dim(M, N)
                expected = (1.0 if i == j else 0.0) * np.eye(D, dtype=np.complex128)
                assert np.allclose(comm, expected, atol=ENERGY_TOL), (
                    f"[a_{i}, a†_{j}] on F^{N} mismatch:\n"
                    f"got\n{comm}\nexpected\n{expected}"
                )


def test_creation_op_validates_inputs() -> None:
    with pytest.raises(ValueError):
        creation_op(M=0, N=0, mode_idx=0)
    with pytest.raises(ValueError):
        creation_op(M=2, N=-1, mode_idx=0)
    with pytest.raises(ValueError):
        creation_op(M=2, N=0, mode_idx=2)


def test_annihilation_op_validates_inputs() -> None:
    with pytest.raises(ValueError):
        annihilation_op(M=2, N=0, mode_idx=0)  # vacuum annihilation undefined
    with pytest.raises(ValueError):
        annihilation_op(M=0, N=1, mode_idx=0)
    with pytest.raises(ValueError):
        annihilation_op(M=2, N=1, mode_idx=2)


# ----------------------------------------------------------------------------- #
# Integration with Phase-2 BeamSplitter                                         #
# ----------------------------------------------------------------------------- #


@pytest.mark.physics
def test_HOM_via_phase2_BeamSplitter_matrix() -> None:
    """A Phase-2 BeamSplitter at a 50:50 setting reproduces the HOM dip."""
    # Reck T(θ=π/4, φ=π/2) on a 2-mode system has |T_{00}| = |T_{01}| = 1/√2.
    bs = BeamSplitter(p=0, q=1, theta=np.pi / 4.0, phi=np.pi / 2.0, M=2)
    state = FockState.basis_state(M=2, occupations=[1, 1])
    out = apply_unitary(bs.matrix(), state)
    # The Reck T family always produces a HOM-style cancellation when
    # |T_{00}|² = |T_{01}|² = 1/2: the (1,1) -> (1,1) amplitude is
    # T_{00}·T_{11} + T_{01}·T_{10}, which evaluates to 0 for this choice.
    assert abs(out.amplitude((1, 1))) < 1e-12
    assert out.norm == pytest.approx(1.0, abs=1e-12)
