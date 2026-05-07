"""Phase-4 tests — ``hqp.algorithms.klm`` dual-rail qubits, single-qubit
gates, partial measurement, and the KLM CZ/CNOT linear-optical
construction.

Locks in the contracts spelled out in ``docs/phase_notes/phase3.md`` §5
and in :mod:`hqp.algorithms.klm`'s module docstring.
"""

from __future__ import annotations

import numpy as np
import pytest

from hqp.algorithms.klm import (
    HadamardGate,
    NS1_UNITARY,
    RXGate,
    RZGate,
    XGate,
    ZGate,
    decode_dual_rail,
    dual_rail_basis_state,
    klm_cnot,
    klm_cz,
    partial_measure,
)
from hqp.constants import UNITARITY_TOL
from hqp.optics.fock import FockState, apply_unitary


# ----------------------------------------------------------------------------- #
# NS-1 unitary                                                                   #
# ----------------------------------------------------------------------------- #


def test_NS1_unitary_is_unitary() -> None:
    assert np.allclose(
        NS1_UNITARY @ NS1_UNITARY.conj().T,
        np.eye(3),
        atol=UNITARITY_TOL,
    )


def test_NS1_is_real() -> None:
    """The closed-form NS-1 unitary used here has real entries."""
    assert np.allclose(NS1_UNITARY.imag, 0.0, atol=UNITARITY_TOL)


@pytest.mark.physics
@pytest.mark.parametrize(
    "n_signal, expected_amp",
    [(0, 0.5), (1, 0.5), (2, -0.5)],
)
def test_NS1_post_selection_amplitudes(n_signal: int, expected_amp: float) -> None:
    """NS-1 with ancilla input ``|1, 0⟩`` and post-selection on output ``|1, 0⟩``
    yields signal amplitude ``+1/2, +1/2, −1/2`` on ``|0⟩, |1⟩, |2⟩`` respectively.

    These three numbers are the defining property of the
    Knill 2002 NS-1 gate; success probability per branch is ``(1/2)² = 1/4``.
    """
    state = FockState.basis_state(M=3, occupations=[n_signal, 1, 0])
    out = apply_unitary(NS1_UNITARY, state)
    amp = out.amplitude((n_signal, 1, 0))
    assert np.isclose(amp, expected_amp, atol=1e-12)


# ----------------------------------------------------------------------------- #
# Dual-rail encoding                                                            #
# ----------------------------------------------------------------------------- #


def test_dual_rail_basis_state_one_qubit() -> None:
    s0 = dual_rail_basis_state([0])
    s1 = dual_rail_basis_state([1])
    assert s0.M == 2 and s0.N == 1 and s1.M == 2 and s1.N == 1
    assert s0.amplitude((1, 0)) == 1.0 + 0.0j
    assert s1.amplitude((0, 1)) == 1.0 + 0.0j


def test_dual_rail_basis_state_two_qubits() -> None:
    s = dual_rail_basis_state([1, 0])  # |1, 0>_L
    # Expect physical state |0, 1, 1, 0⟩
    assert s.amplitude((0, 1, 1, 0)) == 1.0 + 0.0j


def test_dual_rail_basis_state_validates_inputs() -> None:
    with pytest.raises(ValueError):
        dual_rail_basis_state([])
    with pytest.raises(ValueError):
        dual_rail_basis_state([0, 2])  # not a bit


def test_decode_dual_rail_round_trip() -> None:
    s = dual_rail_basis_state([1, 0, 1])
    decoded = decode_dual_rail(s)
    assert decoded[(1, 0, 1)] == 1.0 + 0.0j


def test_decode_dual_rail_validates_state_shape() -> None:
    s = FockState.basis_state(M=3, occupations=[1, 0, 0])  # M not divisible by 2
    with pytest.raises(ValueError):
        decode_dual_rail(s)


def test_decode_dual_rail_rejects_non_dual_rail_amplitude() -> None:
    """A state with two photons in the same physical rail violates dual-rail."""
    # M = 4 (so n_qubits = 2), N = 2, but with both photons in mode 0:
    s = FockState.basis_state(M=4, occupations=[2, 0, 0, 0])
    with pytest.raises(ValueError):
        decode_dual_rail(s)


# ----------------------------------------------------------------------------- #
# Single-qubit gates — Hadamard                                                 #
# ----------------------------------------------------------------------------- #


@pytest.mark.physics
@pytest.mark.paper
def test_Hadamard_acceptance_gate() -> None:
    """Phase-3 hand-off acceptance gate:
    ``H |0⟩_L = (|0⟩_L + |1⟩_L) / √2``, locked to ``< 1e-12``.
    """
    state = dual_rail_basis_state([0])
    H = HadamardGate(0, 1)
    out = apply_unitary(H.matrix(), state)
    decoded = decode_dual_rail(out)
    target = 1.0 / np.sqrt(2.0)
    assert np.isclose(decoded[(0,)], target, atol=1e-12)
    assert np.isclose(decoded[(1,)], target, atol=1e-12)


@pytest.mark.physics
def test_Hadamard_squared_is_identity() -> None:
    """``H · H = I``."""
    H = HadamardGate(0, 1).matrix()
    assert np.allclose(H @ H, np.eye(2), atol=1e-13)


def test_Hadamard_acts_on_one_qubit_only() -> None:
    """``H_q`` on a multi-qubit state changes only qubit ``q``."""
    state = dual_rail_basis_state([1, 0, 1])
    H1 = HadamardGate(qubit_idx=1, n_qubits=3).matrix()
    out = apply_unitary(H1, state)
    decoded = decode_dual_rail(out)
    target = 1.0 / np.sqrt(2.0)
    assert np.isclose(decoded[(1, 0, 1)], target, atol=1e-12)
    assert np.isclose(decoded[(1, 1, 1)], target, atol=1e-12)


def test_Hadamard_validates_inputs() -> None:
    with pytest.raises(ValueError):
        HadamardGate(qubit_idx=0, n_qubits=0)
    with pytest.raises(ValueError):
        HadamardGate(qubit_idx=2, n_qubits=2)


def test_Hadamard_is_unitary() -> None:
    assert HadamardGate(0, 3).is_unitary()


# ----------------------------------------------------------------------------- #
# Single-qubit gates — X, Z                                                     #
# ----------------------------------------------------------------------------- #


def test_XGate_swaps_logical_basis() -> None:
    s0 = dual_rail_basis_state([0])
    s1 = dual_rail_basis_state([1])
    X = XGate(0, 1).matrix()
    assert decode_dual_rail(apply_unitary(X, s0))[(1,)] == 1.0 + 0.0j
    assert decode_dual_rail(apply_unitary(X, s1))[(0,)] == 1.0 + 0.0j


def test_ZGate_phase_flips_one() -> None:
    s1 = dual_rail_basis_state([1])
    Z = ZGate(0, 1).matrix()
    out = apply_unitary(Z, s1)
    assert decode_dual_rail(out)[(1,)] == -1.0 + 0.0j


def test_ZGate_leaves_zero_unchanged() -> None:
    s0 = dual_rail_basis_state([0])
    Z = ZGate(0, 1).matrix()
    out = apply_unitary(Z, s0)
    assert decode_dual_rail(out)[(0,)] == 1.0 + 0.0j


def test_XGate_is_unitary() -> None:
    assert XGate(0, 2).is_unitary()


def test_ZGate_is_unitary() -> None:
    assert ZGate(0, 2).is_unitary()


def test_X_validates_inputs() -> None:
    with pytest.raises(ValueError):
        XGate(qubit_idx=0, n_qubits=0)
    with pytest.raises(ValueError):
        XGate(qubit_idx=3, n_qubits=2)


def test_Z_validates_inputs() -> None:
    with pytest.raises(ValueError):
        ZGate(qubit_idx=0, n_qubits=0)
    with pytest.raises(ValueError):
        ZGate(qubit_idx=3, n_qubits=2)


# ----------------------------------------------------------------------------- #
# Single-qubit rotation gates                                                   #
# ----------------------------------------------------------------------------- #


@pytest.mark.physics
@pytest.mark.paper
def test_RZ_acceptance_gate() -> None:
    """Phase-3 hand-off acceptance gate (corrected):
    ``RZGate(qubit, n, θ)`` enacts ``diag(1, e^{i θ})`` on the logical
    qubit; locked to ``< 1e-12``.

    (Phase-3 hand-off claimed ``R_z(2 φ)`` with phase shifter ``φ`` on
    one rail; that was off by a factor of 2 — see F4.1 in
    ``docs/findings.md``. The physical relationship is
    ``PhaseShifter(rail-1, θ) ↔ R_z(θ)`` up to global phase.)
    """
    theta = 0.7
    s1 = dual_rail_basis_state([1])
    Rz = RZGate(0, 1, theta).matrix()
    out = apply_unitary(Rz, s1)
    decoded = decode_dual_rail(out)
    expected = np.exp(1j * theta)
    assert np.isclose(decoded[(1,)], expected, atol=1e-12)


def test_RZ_zero_angle_is_identity() -> None:
    Rz = RZGate(0, 1, 0.0).matrix()
    assert np.allclose(Rz, np.eye(2), atol=1e-15)


def test_RZ_pi_equals_Z() -> None:
    """``R_z(π)`` equals ``Z`` up to a global phase."""
    Rz = RZGate(0, 1, np.pi).matrix()
    Z = ZGate(0, 1).matrix()
    # diag(1, -1) vs diag(1, e^{iπ}) — they should match exactly modulo numerical eps
    assert np.allclose(Rz, Z, atol=1e-13)


def test_RX_pi_equals_X_up_to_phase() -> None:
    """``R_x(π) = H · R_z(π) · H = H · Z · H = X`` up to global phase."""
    Rx = RXGate(0, 1, np.pi).matrix()
    X = XGate(0, 1).matrix()
    # Rx is a 2x2 unitary; it should equal X up to a global phase.
    # Compute the phase from a non-zero entry.
    ratio = Rx[0, 1] / X[0, 1]
    assert np.allclose(Rx, ratio * X, atol=1e-13)


def test_RX_zero_angle_is_identity() -> None:
    Rx = RXGate(0, 1, 0.0).matrix()
    assert np.allclose(Rx, np.eye(2), atol=1e-13)


def test_RZ_RX_validate_inputs() -> None:
    with pytest.raises(ValueError):
        RZGate(0, 0, 0.1)
    with pytest.raises(ValueError):
        RZGate(2, 2, 0.1)
    with pytest.raises(ValueError):
        RXGate(0, 0, 0.1)
    with pytest.raises(ValueError):
        RXGate(2, 2, 0.1)


def test_RZ_is_unitary() -> None:
    assert RZGate(0, 2, 1.3).is_unitary()


def test_RX_is_unitary() -> None:
    assert RXGate(0, 2, 1.3).is_unitary()


# ----------------------------------------------------------------------------- #
# Partial measurement                                                           #
# ----------------------------------------------------------------------------- #


def test_partial_measure_HOM_dip_post_selection() -> None:
    """``|1, 1⟩`` through ``BS₅₀`` post-selected on mode 0 = 0 gives ``|2⟩`` on mode 1."""
    BS50 = (1.0 / np.sqrt(2.0)) * np.array(
        [[1.0, 1.0j], [1.0j, 1.0]], dtype=np.complex128
    )
    state = FockState.basis_state(M=2, occupations=[1, 1])
    out = apply_unitary(BS50, state)
    post, prob = partial_measure(out, mode_indices=[0], expected_occupations=[0])
    assert post is not None
    # Post-selected branch is |2⟩ on mode 1; probability = |i/√2|² = 1/2.
    assert prob == pytest.approx(0.5, abs=1e-12)
    assert abs(post.amplitude((2,))) == pytest.approx(1.0, abs=1e-12)


def test_partial_measure_zero_probability_returns_none() -> None:
    state = FockState.basis_state(M=2, occupations=[1, 0])
    post, prob = partial_measure(state, mode_indices=[0], expected_occupations=[0])
    assert post is None
    assert prob == 0.0


def test_partial_measure_validates_inputs() -> None:
    state = FockState.basis_state(M=3, occupations=[1, 0, 0])
    with pytest.raises(ValueError):
        partial_measure(state, mode_indices=[0, 1], expected_occupations=[0])
    with pytest.raises(ValueError):
        partial_measure(state, mode_indices=[0, 0], expected_occupations=[0, 0])
    with pytest.raises(ValueError):
        partial_measure(state, mode_indices=[3], expected_occupations=[0])
    with pytest.raises(ValueError):
        partial_measure(state, mode_indices=[0], expected_occupations=[-1])
    with pytest.raises(ValueError):
        partial_measure(state, mode_indices=[0, 1, 2], expected_occupations=[0, 0, 0])


def test_partial_measure_negative_N_returns_none() -> None:
    """If expected occupations exceed total photon number, prob = 0."""
    state = FockState.basis_state(M=2, occupations=[1, 0])
    post, prob = partial_measure(state, mode_indices=[0], expected_occupations=[2])
    assert post is None
    assert prob == 0.0


# ----------------------------------------------------------------------------- #
# KLM CZ                                                                        #
# ----------------------------------------------------------------------------- #


@pytest.mark.physics
@pytest.mark.parametrize(
    "c, t, expected_phase",
    [(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, -1.0)],
)
def test_klm_cz_phase_table(c: int, t: int, expected_phase: float) -> None:
    """``CZ |c, t⟩_L = (−1)^{c·t} |c, t⟩_L``."""
    state = dual_rail_basis_state([c, t])
    out, prob = klm_cz(state, control=0, target=1, n_qubits=2)
    assert out is not None
    decoded = decode_dual_rail(out)
    assert np.isclose(decoded[(c, t)], expected_phase, atol=1e-12)
    assert prob == pytest.approx(1.0 / 16.0, abs=1e-12)


def test_klm_cz_validates_inputs() -> None:
    state = dual_rail_basis_state([0, 0])
    with pytest.raises(ValueError):
        klm_cz(state, control=0, target=1, n_qubits=3)  # state.M mismatch
    with pytest.raises(ValueError):
        klm_cz(state, control=0, target=2, n_qubits=2)  # target out of range
    with pytest.raises(ValueError):
        klm_cz(state, control=0, target=0, n_qubits=2)  # same qubit


# ----------------------------------------------------------------------------- #
# KLM CNOT — the Phase-4 acceptance gate                                        #
# ----------------------------------------------------------------------------- #


@pytest.mark.physics
@pytest.mark.paper
@pytest.mark.parametrize(
    "c, t, expected_c, expected_t",
    [(0, 0, 0, 0), (0, 1, 0, 1), (1, 0, 1, 1), (1, 1, 1, 0)],
)
def test_KLM_CNOT_truth_table(
    c: int, t: int, expected_c: int, expected_t: int
) -> None:
    """Phase-3 hand-off acceptance gate:
    ``CNOT |c, t⟩_L = |c, c ⊕ t⟩_L`` for all four logical inputs,
    success probability ``1/16``.
    """
    state = dual_rail_basis_state([c, t])
    out, prob = klm_cnot(state, control=0, target=1, n_qubits=2)
    assert out is not None
    decoded = decode_dual_rail(out)
    assert np.isclose(decoded[(expected_c, expected_t)], 1.0, atol=1e-12)
    # All other logical components are zero
    for k, v in decoded.items():
        if k != (expected_c, expected_t):
            assert abs(v) < 1e-12, f"non-zero amplitude on {k}: {v}"
    assert prob == pytest.approx(1.0 / 16.0, abs=1e-12)


def test_KLM_CNOT_handles_target_first() -> None:
    """``CNOT`` works when control > target index, too."""
    state = dual_rail_basis_state([0, 1])
    out, prob = klm_cnot(state, control=1, target=0, n_qubits=2)
    assert out is not None
    decoded = decode_dual_rail(out)
    # c (qubit 1) = 1, t (qubit 0) = 0 → t = 0 ⊕ 1 = 1; out is |1, 1⟩_L
    assert np.isclose(decoded[(1, 1)], 1.0, atol=1e-12)
    assert prob == pytest.approx(1.0 / 16.0, abs=1e-12)
