"""Phase-6 tests — ``hqp.algorithms.vqe_heisenberg`` four-site Heisenberg VQE.

Locks in the contracts spelled out in ``docs/phase_notes/phase5.md`` §5
and in :mod:`hqp.algorithms.vqe_heisenberg`'s module docstring.
"""

from __future__ import annotations

import numpy as np
import pytest

from hqp.algorithms.klm import dual_rail_basis_state
from hqp.algorithms.vqe_heisenberg import (
    cnot_lifted,
    energy_expectation,
    exact_eigenvalues,
    exact_ground_state_energy,
    frustrated_edges,
    hardware_efficient_ansatz,
    heisenberg_hamiltonian,
    relative_energy_error,
    ring_edges,
    vqe,
)


# ----------------------------------------------------------------------------- #
# Hamiltonian construction                                                      #
# ----------------------------------------------------------------------------- #


def test_heisenberg_is_hermitian() -> None:
    H = heisenberg_hamiltonian(ring_edges())
    assert np.allclose(H, H.conj().T, atol=1e-15)


def test_heisenberg_eigenvalues_are_real() -> None:
    H = heisenberg_hamiltonian(ring_edges())
    eigs = np.linalg.eigvals(H)
    assert np.allclose(eigs.imag, 0.0, atol=1e-12)


def test_two_qubit_heisenberg_eigenvalues() -> None:
    """``H = X_0 X_1 + Y_0 Y_1 + Z_0 Z_1`` has eigenvalues ``{−3, +1, +1, +1}``."""
    H = heisenberg_hamiltonian([(0, 1, 1.0)], n_qubits=2)
    eigs = exact_eigenvalues(H)
    assert np.allclose(sorted(eigs.tolist()), [-3.0, 1.0, 1.0, 1.0], atol=1e-12)


@pytest.mark.physics
@pytest.mark.paper
def test_four_site_ring_ground_state_energy_is_minus_8() -> None:
    """4-site Heisenberg cycle (``J = 1``) has ``E_0 = −8``."""
    H = heisenberg_hamiltonian(ring_edges(n_qubits=4, J=1.0))
    assert exact_ground_state_energy(H) == pytest.approx(-8.0, abs=1e-12)


@pytest.mark.physics
@pytest.mark.paper
def test_four_site_frustrated_ground_state_energy_is_minus_6() -> None:
    """``K_4`` antiferromagnet (``J = J_diag = 1``) has ``E_0 = −6``."""
    H = heisenberg_hamiltonian(frustrated_edges(J=1.0, J_diag=1.0))
    assert exact_ground_state_energy(H) == pytest.approx(-6.0, abs=1e-12)


def test_heisenberg_validates_inputs() -> None:
    with pytest.raises(ValueError):
        heisenberg_hamiltonian([(0, 1, 1.0)], n_qubits=1)
    with pytest.raises(ValueError):
        heisenberg_hamiltonian([(0, 0, 1.0)])  # i == j
    with pytest.raises(ValueError):
        heisenberg_hamiltonian([(0, 5, 1.0)])  # out of range


def test_ring_edges_structure() -> None:
    edges = ring_edges(n_qubits=4, J=2.0)
    assert edges == [(0, 1, 2.0), (1, 2, 2.0), (2, 3, 2.0), (3, 0, 2.0)]


def test_frustrated_edges_structure() -> None:
    edges = frustrated_edges(J=1.0, J_diag=0.5)
    assert (0, 2, 0.5) in edges
    assert (1, 3, 0.5) in edges
    assert len(edges) == 6


# ----------------------------------------------------------------------------- #
# CNOT lifted                                                                   #
# ----------------------------------------------------------------------------- #


def test_cnot_lifted_truth_table_2qubits() -> None:
    """``CNOT_{0, 1}`` on 2 qubits maps ``|c, t⟩ → |c, c ⊕ t⟩``."""
    U = cnot_lifted(0, 1, n_qubits=2)
    # Basis: |00⟩=0, |01⟩=1, |10⟩=2, |11⟩=3 (qubit 0 is high bit).
    expected = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=np.complex128,
    )
    assert np.array_equal(U, expected)


def test_cnot_lifted_is_unitary() -> None:
    U = cnot_lifted(0, 2, n_qubits=4)
    assert np.allclose(U @ U.conj().T, np.eye(16), atol=1e-15)


def test_cnot_lifted_validates_inputs() -> None:
    with pytest.raises(ValueError):
        cnot_lifted(-1, 1, n_qubits=4)
    with pytest.raises(ValueError):
        cnot_lifted(0, 4, n_qubits=4)
    with pytest.raises(ValueError):
        cnot_lifted(2, 2, n_qubits=4)


# ----------------------------------------------------------------------------- #
# Hardware-efficient ansatz                                                     #
# ----------------------------------------------------------------------------- #


def test_ansatz_zero_angles_returns_basis_state_zero() -> None:
    """``θ = 0`` gives ``|0…0⟩`` after any layer count."""
    n_qubits = 4
    n_layers = 3
    theta = np.zeros(2 * n_qubits * n_layers, dtype=np.float64)
    state = hardware_efficient_ansatz(theta, n_qubits, n_layers)
    expected = np.zeros(1 << n_qubits, dtype=np.complex128)
    expected[0] = 1.0
    assert np.allclose(state, expected, atol=1e-15)


def test_ansatz_state_is_normalised() -> None:
    rng = np.random.default_rng(0x111)
    n_qubits = 4
    n_layers = 3
    theta = rng.uniform(0, 2 * np.pi, size=2 * n_qubits * n_layers)
    state = hardware_efficient_ansatz(theta, n_qubits, n_layers)
    assert np.isclose(np.linalg.norm(state), 1.0, atol=1e-12)


def test_ansatz_validates_inputs() -> None:
    with pytest.raises(ValueError):
        hardware_efficient_ansatz([0.0] * 24, n_qubits=1, n_layers=3)  # n_qubits < 2
    with pytest.raises(ValueError):
        hardware_efficient_ansatz([0.0] * 24, n_qubits=4, n_layers=0)
    with pytest.raises(ValueError):
        hardware_efficient_ansatz([0.0] * 5, n_qubits=4, n_layers=3)  # wrong size


def test_ansatz_custom_entangling_edges() -> None:
    """Passing custom edges produces a different state than the default ring."""
    n_qubits, n_layers = 4, 2
    rng = np.random.default_rng(0x222)
    theta = rng.uniform(0, 2 * np.pi, size=2 * n_qubits * n_layers)
    state_default = hardware_efficient_ansatz(theta, n_qubits, n_layers)
    state_custom = hardware_efficient_ansatz(
        theta, n_qubits, n_layers, entangling_edges=[(0, 1), (2, 3)]
    )
    assert not np.allclose(state_default, state_custom)


# ----------------------------------------------------------------------------- #
# Energy expectation                                                            #
# ----------------------------------------------------------------------------- #


def test_energy_expectation_real_for_hermitian_H() -> None:
    H = heisenberg_hamiltonian(ring_edges())
    rng = np.random.default_rng(0x333)
    theta = rng.uniform(0, 2 * np.pi, size=24)
    E = energy_expectation(theta, H, n_qubits=4, n_layers=3)
    assert isinstance(E, float)
    # Double-check imaginary part is negligible
    psi = hardware_efficient_ansatz(theta, 4, 3)
    val = psi.conj() @ H @ psi
    assert abs(val.imag) < 1e-12


def test_energy_expectation_zero_angles_gives_diagonal_value() -> None:
    """At ``θ = 0`` the state is ``|0000⟩``; for the Heisenberg ring the
    diagonal Z·Z terms sum to ``+4`` and X·X, Y·Y both zero out.
    """
    H = heisenberg_hamiltonian(ring_edges(n_qubits=4, J=1.0))
    theta = np.zeros(24, dtype=np.float64)
    E = energy_expectation(theta, H, n_qubits=4, n_layers=3)
    assert E == pytest.approx(4.0, abs=1e-12)


# ----------------------------------------------------------------------------- #
# VQE — Phase-6 acceptance gates                                                #
# ----------------------------------------------------------------------------- #


@pytest.mark.physics
@pytest.mark.paper
@pytest.mark.slow
def test_vqe_unfrustrated_ring_reaches_E0_within_1e_minus_3() -> None:
    """Phase-5 hand-off acceptance gate (2):
    Un-frustrated 4-site ring VQE reaches ``E_0`` to
    ``(E_VQE − E_0) / (E_max − E_0) < 1e-3``.
    """
    H = heisenberg_hamiltonian(ring_edges(n_qubits=4, J=1.0))
    eigs = exact_eigenvalues(H)
    E_0 = float(eigs[0])
    E_max = float(eigs[-1])

    rng = np.random.default_rng(0xCAFE)
    E_vqe, _ = vqe(H, n_qubits=4, n_layers=3, n_restarts=8, rng=rng)
    rel_err = relative_energy_error(E_vqe, E_0, E_max)
    assert rel_err < 1e-3, f"rel_err={rel_err:.2e}, E_vqe={E_vqe:.6f}, E_0={E_0:.6f}"


@pytest.mark.physics
@pytest.mark.paper
@pytest.mark.slow
def test_vqe_frustrated_K4_reaches_E0_within_1e_minus_3() -> None:
    """Phase-5 hand-off acceptance gate (3):
    Frustrated ``K_4`` antiferromagnet VQE reaches ``E_0`` to
    ``(E_VQE − E_0) / (E_max − E_0) < 1e-3``.
    """
    H = heisenberg_hamiltonian(frustrated_edges(J=1.0, J_diag=1.0))
    eigs = exact_eigenvalues(H)
    E_0 = float(eigs[0])
    E_max = float(eigs[-1])

    rng = np.random.default_rng(0xBEEF)
    E_vqe, _ = vqe(H, n_qubits=4, n_layers=3, n_restarts=8, rng=rng)
    rel_err = relative_energy_error(E_vqe, E_0, E_max)
    assert rel_err < 1e-3, f"rel_err={rel_err:.2e}, E_vqe={E_vqe:.6f}, E_0={E_0:.6f}"


def test_vqe_validates_inputs() -> None:
    H = heisenberg_hamiltonian(ring_edges())
    with pytest.raises(ValueError):
        vqe(H, n_qubits=4, n_layers=3, n_restarts=0)


def test_vqe_default_rng_path() -> None:
    """``vqe`` accepts ``rng=None`` (default RNG)."""
    H = heisenberg_hamiltonian([(0, 1, 1.0)], n_qubits=2)
    E_vqe, _ = vqe(H, n_qubits=2, n_layers=2, n_restarts=2, max_iter=200)
    # Two-qubit Heisenberg has E_0 = -3, but with only 2 layers and 2
    # restarts we just check the result is at most equal to that bound.
    assert E_vqe >= -3.0 - 1e-9


# ----------------------------------------------------------------------------- #
# Reference utilities                                                           #
# ----------------------------------------------------------------------------- #


def test_exact_eigenvalues_returns_real_ascending() -> None:
    H = heisenberg_hamiltonian(frustrated_edges())
    eigs = exact_eigenvalues(H)
    assert eigs.dtype == np.float64
    assert np.all(np.diff(eigs) >= -1e-12)


def test_relative_energy_error_value() -> None:
    e = relative_energy_error(E_vqe=-7.5, E_0=-8.0, E_max=4.0)
    assert e == pytest.approx(0.5 / 12.0, abs=1e-15)


def test_relative_energy_error_rejects_degenerate_spectrum() -> None:
    with pytest.raises(ValueError):
        relative_energy_error(0.0, 1.0, 1.0)


# ----------------------------------------------------------------------------- #
# Phase-4 dual-rail cross-check                                                 #
# ----------------------------------------------------------------------------- #


def test_logical_state_lifts_to_dual_rail_fock_state() -> None:
    """The 16-dim logical basis ``|q_0, q_1, q_2, q_3⟩`` corresponds to a
    dual-rail Fock state on 8 modes with one photon per qubit pair.

    Verifies that this module's logical convention matches the Phase-4
    encoding: namely, qubit ``q`` has its rail-0 mode at ``2 q`` and
    rail-1 mode at ``2 q + 1``, with ``|0⟩_L = |1, 0⟩`` and
    ``|1⟩_L = |0, 1⟩``.

    For each four-bit logical basis state ``b``, build the corresponding
    dual-rail Fock state and check it lives at ``M = 8`` modes with
    ``N = 4`` photons.
    """
    for b in range(16):
        bits = [(b >> (3 - q)) & 1 for q in range(4)]
        fock = dual_rail_basis_state(bits)
        assert fock.M == 8
        assert fock.N == 4
        # The single non-zero amplitude lives at the basis tuple with
        # one photon in mode 2*q + bits[q] for each q.
        expected_occ = [0] * 8
        for q in range(4):
            expected_occ[2 * q + bits[q]] = 1
        assert fock.amplitude(tuple(expected_occ)) == 1.0 + 0.0j
