"""Tests for ``hqp.simulator.PhotonicCircuit`` (Qiskit-style API)."""

from __future__ import annotations

import numpy as np
import pytest

from hqp.algorithms.klm import decode_dual_rail
from hqp.simulator import Op, PhotonicCircuit


# ----------------------------------------------------------------------------- #
# Construction + validation                                                     #
# ----------------------------------------------------------------------------- #


def test_circuit_init_validates_n_qubits() -> None:
    with pytest.raises(ValueError):
        PhotonicCircuit(n_qubits=0)


def test_circuit_validates_qubit_index() -> None:
    qc = PhotonicCircuit(n_qubits=2)
    with pytest.raises(ValueError):
        qc.h(2)
    with pytest.raises(ValueError):
        qc.x(-1)


def test_cnot_rejects_same_target_control() -> None:
    qc = PhotonicCircuit(n_qubits=2)
    with pytest.raises(ValueError):
        qc.cnot(0, 0)
    with pytest.raises(ValueError):
        qc.cz(1, 1)


# ----------------------------------------------------------------------------- #
# Bell, GHZ, etc.                                                               #
# ----------------------------------------------------------------------------- #


def test_bell_state() -> None:
    qc = PhotonicCircuit(n_qubits=2)
    qc.bell(0, 1)
    psi = qc.statevector()
    expected = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
    assert np.allclose(psi, expected, atol=1e-12)


def test_ghz_4_state() -> None:
    qc = PhotonicCircuit(n_qubits=4)
    qc.ghz()
    psi = qc.statevector()
    assert np.isclose(psi[0], 1.0 / np.sqrt(2.0))
    assert np.isclose(psi[-1], 1.0 / np.sqrt(2.0))
    # All other amplitudes zero
    assert np.allclose(psi[1:-1], 0.0, atol=1e-12)


def test_ghz_validates_minimum_qubits() -> None:
    qc = PhotonicCircuit(n_qubits=2)
    with pytest.raises(ValueError):
        qc.ghz(qubits=[0])


def test_run_bell_counts_split_50_50() -> None:
    qc = PhotonicCircuit(n_qubits=2)
    qc.bell(0, 1)
    counts = qc.run(shots=4000, seed=0xCAFE)
    assert set(counts.keys()) == {(0, 0), (1, 1)}
    # Within ~3σ of 50:50: |observed - 2000| < 3·sqrt(1000) ≈ 95
    assert abs(counts[(0, 0)] - 2000) < 200


def test_run_validates_shots() -> None:
    qc = PhotonicCircuit(n_qubits=1)
    qc.h(0)
    with pytest.raises(ValueError):
        qc.run(shots=-1)


def test_run_zero_shots() -> None:
    qc = PhotonicCircuit(n_qubits=1)
    qc.h(0)
    counts = qc.run(shots=0)
    assert counts == {}


# ----------------------------------------------------------------------------- #
# Single-qubit gates                                                            #
# ----------------------------------------------------------------------------- #


def test_X_flips_zero_to_one() -> None:
    qc = PhotonicCircuit(n_qubits=1)
    qc.x(0)
    psi = qc.statevector()
    assert np.allclose(psi, [0.0, 1.0])


def test_Z_keeps_zero_unchanged() -> None:
    qc = PhotonicCircuit(n_qubits=1)
    qc.z(0)
    assert np.allclose(qc.statevector(), [1.0, 0.0])


def test_Z_flips_phase_of_one() -> None:
    qc = PhotonicCircuit(n_qubits=1)
    qc.x(0).z(0)
    assert np.allclose(qc.statevector(), [0.0, -1.0])


def test_RZ_pi_equals_Z_on_one() -> None:
    qc = PhotonicCircuit(n_qubits=1)
    qc.x(0).rz(0, np.pi)
    psi = qc.statevector()
    # diag(1, e^{i π}) on (0, 1) state-after-x = (0, 1) → (0, -1) up to global phase
    # The compiled RZ uses diag(e^{-iπ/2}, e^{iπ/2}) = diag(-i, i)
    assert np.isclose(np.abs(psi[1]), 1.0)


def test_RX_pi_equals_X_up_to_global_phase() -> None:
    qc = PhotonicCircuit(n_qubits=1)
    qc.rx(0, np.pi)
    psi = qc.statevector()
    # RX(π) applied to |0⟩ gives -i|1⟩ (up to global phase)
    assert np.isclose(abs(psi[1]), 1.0)
    assert np.isclose(abs(psi[0]), 0.0, atol=1e-12)


# ----------------------------------------------------------------------------- #
# Two-qubit gates                                                               #
# ----------------------------------------------------------------------------- #


def test_CX_truth_table() -> None:
    """CX |c, t⟩ = |c, c ⊕ t⟩."""
    cases = [
        ([0, 0], [0, 0]),
        ([0, 1], [0, 1]),
        ([1, 0], [1, 1]),
        ([1, 1], [1, 0]),
    ]
    for ins, outs in cases:
        qc = PhotonicCircuit(n_qubits=2)
        for i, b in enumerate(ins):
            if b == 1:
                qc.x(i)
        qc.cnot(0, 1)
        idx = (outs[0] << 1) | outs[1]
        psi = qc.statevector()
        assert np.isclose(abs(psi[idx]), 1.0), (
            f"CX|{ins}> wanted |{outs}>, got psi={psi}"
        )


def test_CZ_phase_table() -> None:
    """CZ |c, t⟩ = (−1)^{c·t} |c, t⟩."""
    cases = [
        ([0, 0], 1.0),
        ([0, 1], 1.0),
        ([1, 0], 1.0),
        ([1, 1], -1.0),
    ]
    for ins, expected_phase in cases:
        qc = PhotonicCircuit(n_qubits=2)
        for i, b in enumerate(ins):
            if b == 1:
                qc.x(i)
        qc.cz(0, 1)
        idx = (ins[0] << 1) | ins[1]
        psi = qc.statevector()
        assert np.isclose(psi[idx], expected_phase, atol=1e-12)


# ----------------------------------------------------------------------------- #
# Compilation + dual-rail Fock embedding                                        #
# ----------------------------------------------------------------------------- #


def test_to_logical_unitary_is_unitary() -> None:
    qc = PhotonicCircuit(n_qubits=3)
    qc.h(0).cnot(0, 1).rz(2, 0.7).cz(1, 2)
    U = qc.to_logical_unitary()
    assert np.allclose(U @ U.conj().T, np.eye(8), atol=1e-12)


def test_fock_state_matches_decoded_logical_amplitudes() -> None:
    qc = PhotonicCircuit(n_qubits=2)
    qc.bell(0, 1)
    psi = qc.statevector()
    fs = qc.fock_state()
    decoded = decode_dual_rail(fs)
    for k in range(4):
        bits = ((k >> 1) & 1, k & 1)
        assert np.isclose(decoded.get(bits, 0.0), psi[k], atol=1e-12)


def test_expectation_validates_observable_shape() -> None:
    qc = PhotonicCircuit(n_qubits=2)
    qc.bell(0, 1)
    with pytest.raises(ValueError):
        qc.expectation(np.zeros((3, 3), dtype=np.complex128))


def test_expectation_value_for_bell_state() -> None:
    """Bell state gives ⟨Z⊗Z⟩ = ⟨X⊗X⟩ = 1."""
    qc = PhotonicCircuit(n_qubits=2)
    qc.bell(0, 1)
    Z = np.diag([1, -1]).astype(np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    assert qc.expectation(np.kron(Z, Z)) == pytest.approx(1.0, abs=1e-12)
    assert qc.expectation(np.kron(X, X)) == pytest.approx(1.0, abs=1e-12)


# ----------------------------------------------------------------------------- #
# Op / repr / draw                                                              #
# ----------------------------------------------------------------------------- #


def test_circuit_len_counts_ops() -> None:
    qc = PhotonicCircuit(n_qubits=2)
    qc.h(0).cnot(0, 1).z(1).barrier()
    assert len(qc) == 4


def test_draw_returns_multiline_string() -> None:
    qc = PhotonicCircuit(n_qubits=2)
    qc.h(0).cnot(0, 1)
    s = qc.draw()
    assert "q0" in s and "q1" in s
    assert "H" in s and "●" in s and "⊕" in s


def test_repr_includes_op_list() -> None:
    qc = PhotonicCircuit(n_qubits=1)
    qc.h(0).rz(0, 0.5)
    r = repr(qc)
    assert "PhotonicCircuit" in r and "H" in r and "RZ" in r


def test_op_repr_with_and_without_params() -> None:
    op_h = Op("H", (0,))
    op_rz = Op("RZ", (1,), (0.7,))
    assert "H" in repr(op_h)
    assert "RZ" in repr(op_rz) and "0.7" in repr(op_rz)


def test_barrier_no_op_in_compilation() -> None:
    """Adding a BARRIER does not change the compiled unitary."""
    qc1 = PhotonicCircuit(n_qubits=2)
    qc1.h(0).cnot(0, 1)
    qc2 = PhotonicCircuit(n_qubits=2)
    qc2.h(0).barrier().cnot(0, 1)
    assert np.allclose(qc1.to_logical_unitary(), qc2.to_logical_unitary())
