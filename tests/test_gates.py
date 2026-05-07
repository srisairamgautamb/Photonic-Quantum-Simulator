"""Phase-2 tests — ``hqp.optics.gates`` PhaseShifter, BeamSplitter, MZI, Reck.

Locks in the contracts spelled out in ``docs/phase_notes/phase1.md`` §5
and in :mod:`hqp.optics.gates`'s module docstring.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import unitary_group

from hqp.constants import ENERGY_TOL, UNITARITY_TOL
from hqp.optics.gates import (
    BeamSplitter,
    Gate,
    MZI,
    PhaseShifter,
    compose_gates,
    reck_decomposition,
)
from hqp.optics.modes import MultiMode, PhotonMode


# ----------------------------------------------------------------------------- #
# PhaseShifter                                                                  #
# ----------------------------------------------------------------------------- #


def test_phase_shifter_matrix_is_diag_with_eiphi() -> None:
    g = PhaseShifter(mode_idx=2, phi=0.7, M=5)
    U = g.matrix()
    assert U.shape == (5, 5)
    assert U.dtype == np.complex128
    expected = np.eye(5, dtype=np.complex128)
    expected[2, 2] = np.exp(1j * 0.7)
    assert np.allclose(U, expected, atol=1e-15)


@pytest.mark.physics
def test_phase_shifter_is_unitary() -> None:
    for phi in (-1.3, 0.0, 0.4, np.pi):
        g = PhaseShifter(mode_idx=1, phi=phi, M=4)
        assert g.is_unitary()


def test_phase_shifter_validates_inputs() -> None:
    with pytest.raises(ValueError):
        PhaseShifter(mode_idx=0, phi=0.0, M=0)
    with pytest.raises(ValueError):
        PhaseShifter(mode_idx=-1, phi=0.0, M=3)
    with pytest.raises(ValueError):
        PhaseShifter(mode_idx=3, phi=0.0, M=3)


def test_phase_shifter_apply_matches_photonmode_apply_phase() -> None:
    """``PhaseShifter`` on a single mode equals ``PhotonMode.apply_phase``."""
    rng = np.random.default_rng(0xA1)
    modes = [PhotonMode.from_real_signal(rng.standard_normal(32)) for _ in range(3)]
    mm = MultiMode.from_modes(modes)
    g = PhaseShifter(mode_idx=1, phi=0.55, M=3)
    out = g.apply(mm)
    # mode 1 should have rotated; modes 0 and 2 should be unchanged.
    expected_mode1 = modes[1].apply_phase(0.55)
    assert out[1].isclose(expected_mode1)
    assert out[0].isclose(modes[0])
    assert out[2].isclose(modes[2])


def test_phase_shifter_repr() -> None:
    r = repr(PhaseShifter(mode_idx=0, phi=0.5, M=3))
    assert "PhaseShifter" in r and "mode_idx=0" in r and "M=3" in r


# ----------------------------------------------------------------------------- #
# BeamSplitter (Reck T element)                                                 #
# ----------------------------------------------------------------------------- #


def test_beamsplitter_subblock_matches_reck_T_formula() -> None:
    theta, phi = 0.4, 1.1
    g = BeamSplitter(p=1, q=3, theta=theta, phi=phi, M=5)
    U = g.matrix()
    # Off-block columns/rows must equal the identity.
    for i in (0, 2, 4):
        assert U[i, i] == 1.0 + 0.0j
        for j in range(5):
            if j != i:
                assert U[i, j] == 0.0 + 0.0j or i == 1 or i == 3
    # Sub-block at (1, 3): T[p,p]=e^{iφ}cos θ, T[p,q]=-e^{iφ}sin θ,
    # T[q,p]=sin θ, T[q,q]=cos θ.
    eip = np.exp(1j * phi)
    assert np.isclose(U[1, 1], eip * np.cos(theta))
    assert np.isclose(U[1, 3], -eip * np.sin(theta))
    assert np.isclose(U[3, 1], np.sin(theta))
    assert np.isclose(U[3, 3], np.cos(theta))


@pytest.mark.physics
def test_beamsplitter_is_unitary() -> None:
    for theta, phi in [(0.0, 0.0), (0.5, 0.7), (np.pi / 4, np.pi / 3),
                        (1.2, -0.4), (np.pi / 2, np.pi)]:
        g = BeamSplitter(p=0, q=1, theta=theta, phi=phi, M=2)
        assert g.is_unitary()


def test_beamsplitter_validates_indices() -> None:
    with pytest.raises(ValueError):
        BeamSplitter(p=0, q=1, theta=0.0, phi=0.0, M=1)  # M < 2
    with pytest.raises(ValueError):
        BeamSplitter(p=-1, q=1, theta=0.0, phi=0.0, M=3)
    with pytest.raises(ValueError):
        BeamSplitter(p=0, q=3, theta=0.0, phi=0.0, M=3)
    with pytest.raises(ValueError):
        BeamSplitter(p=2, q=1, theta=0.0, phi=0.0, M=3)  # p >= q


def test_beamsplitter_apply_preserves_total_energy() -> None:
    rng = np.random.default_rng(0xB2)
    modes = [PhotonMode.from_real_signal(rng.standard_normal(64)) for _ in range(4)]
    mm = MultiMode.from_modes(modes)
    g = BeamSplitter(p=1, q=2, theta=0.7, phi=-0.3, M=4)
    out = g.apply(mm)
    assert out.total_energy == pytest.approx(mm.total_energy, abs=ENERGY_TOL * 1e3)


def test_beamsplitter_apply_only_touches_pq_rows() -> None:
    """Rows other than ``(p, q)`` are unchanged after :py:meth:`apply`."""
    rng = np.random.default_rng(0xB3)
    modes = [PhotonMode.from_real_signal(rng.standard_normal(16)) for _ in range(5)]
    mm = MultiMode.from_modes(modes)
    g = BeamSplitter(p=1, q=3, theta=0.5, phi=0.2, M=5)
    out = g.apply(mm)
    for i in (0, 2, 4):
        assert out[i].isclose(modes[i])


def test_beamsplitter_repr() -> None:
    r = repr(BeamSplitter(0, 1, 0.5, 0.7, M=2))
    assert "BeamSplitter" in r and "p=0" in r and "q=1" in r


# ----------------------------------------------------------------------------- #
# MZI                                                                           #
# ----------------------------------------------------------------------------- #


@pytest.mark.physics
def test_mzi_closed_form() -> None:
    """``MZI(θ, φ)`` matches the analytical ``BS₅₀·PS·BS₅₀·PS`` composition."""
    theta, phi = 0.5, 0.7
    U = MZI(0, 1, theta, phi, M=2).matrix()
    expected = 1j * np.exp(1j * theta) * np.array(
        [
            [np.exp(1j * phi) * np.sin(theta), np.cos(theta)],
            [np.exp(1j * phi) * np.cos(theta), -np.sin(theta)],
        ],
        dtype=np.complex128,
    )
    assert np.allclose(U, expected, atol=1e-13)


@pytest.mark.physics
def test_mzi_is_unitary() -> None:
    for theta, phi in [(0.0, 0.0), (0.5, 1.1), (np.pi / 3, -0.2), (np.pi / 2, np.pi / 4)]:
        g = MZI(p=0, q=1, theta=theta, phi=phi, M=2)
        assert g.is_unitary()


def test_mzi_validates_indices() -> None:
    with pytest.raises(ValueError):
        MZI(0, 1, 0.0, 0.0, M=1)
    with pytest.raises(ValueError):
        MZI(-1, 1, 0.0, 0.0, M=3)
    with pytest.raises(ValueError):
        MZI(0, 3, 0.0, 0.0, M=3)
    with pytest.raises(ValueError):
        MZI(1, 1, 0.0, 0.0, M=3)


def test_mzi_apply_preserves_energy() -> None:
    rng = np.random.default_rng(0xC1)
    mm = MultiMode.from_modes(
        [PhotonMode.from_real_signal(rng.standard_normal(32)) for _ in range(3)]
    )
    g = MZI(0, 2, 0.9, 1.4, M=3)
    out = g.apply(mm)
    assert out.total_energy == pytest.approx(mm.total_energy, abs=ENERGY_TOL * 1e3)


def test_mzi_repr() -> None:
    r = repr(MZI(0, 2, 0.4, 0.5, M=3))
    assert "MZI" in r and "theta" in r


# ----------------------------------------------------------------------------- #
# Gate.apply mode-count validation                                              #
# ----------------------------------------------------------------------------- #


def test_gate_apply_rejects_dimension_mismatch() -> None:
    g = BeamSplitter(0, 1, 0.5, 0.5, M=3)
    mm = MultiMode.vacuum(M=4, N=8, fs=1.0)
    with pytest.raises(ValueError):
        g.apply(mm)


def test_gate_is_abstract() -> None:
    """``Gate`` cannot be instantiated directly."""
    with pytest.raises(TypeError):
        Gate()  # type: ignore[abstract]


# ----------------------------------------------------------------------------- #
# compose_gates                                                                 #
# ----------------------------------------------------------------------------- #


def test_compose_gates_empty_list_returns_identity() -> None:
    U = compose_gates([], M=4)
    assert np.array_equal(U, np.eye(4, dtype=np.complex128))


def test_compose_gates_validates_M() -> None:
    with pytest.raises(ValueError):
        compose_gates([], M=0)


def test_compose_gates_rejects_M_mismatch() -> None:
    g = BeamSplitter(0, 1, 0.5, 0.5, M=3)
    with pytest.raises(ValueError):
        compose_gates([g], M=4)


def test_compose_gates_left_to_right_order() -> None:
    """``compose_gates([G0, G1])`` returns ``G0.matrix() @ G1.matrix()``."""
    g0 = PhaseShifter(0, 0.7, M=2)
    g1 = BeamSplitter(0, 1, 0.5, 0.3, M=2)
    U = compose_gates([g0, g1], M=2)
    assert np.allclose(U, g0.matrix() @ g1.matrix())


# ----------------------------------------------------------------------------- #
# Reck decomposition                                                            #
# ----------------------------------------------------------------------------- #


@pytest.mark.physics
@pytest.mark.parametrize("M", [2, 3, 5, 8, 16])
def test_reck_reconstructs_haar_unitary(M: int) -> None:
    """Recomposing the Reck factors reproduces a Haar-random ``U`` to ``< 1e-10``."""
    rng = np.random.default_rng(0xD0 + M)
    U = unitary_group.rvs(M, random_state=rng)
    gates, D = reck_decomposition(U)
    U_recon = compose_gates(gates, M) @ np.diag(D)
    assert np.max(np.abs(U_recon - U)) < 1e-10


@pytest.mark.parametrize("M", [2, 3, 5, 8])
def test_reck_returns_M_choose_2_beamsplitters(M: int) -> None:
    """Reck triangular factor count is exactly ``M(M-1)/2``."""
    rng = np.random.default_rng(0x111 + M)
    U = unitary_group.rvs(M, random_state=rng)
    gates, _ = reck_decomposition(U)
    assert len(gates) == M * (M - 1) // 2


def test_reck_phases_are_unit_modulus() -> None:
    """Diagonal output ``|D[i]| == 1`` to ``UNITARITY_TOL``."""
    rng = np.random.default_rng(0x222)
    U = unitary_group.rvs(7, random_state=rng)
    _, D = reck_decomposition(U)
    assert np.allclose(np.abs(D), 1.0, atol=UNITARITY_TOL)


@pytest.mark.physics
def test_reck_returned_gates_are_unitary() -> None:
    rng = np.random.default_rng(0x333)
    U = unitary_group.rvs(6, random_state=rng)
    gates, _ = reck_decomposition(U)
    for g in gates:
        assert g.is_unitary()


def test_reck_handles_identity() -> None:
    """``reck_decomposition(I)`` returns no gates and ``D = (1, …, 1)``."""
    M = 5
    I = np.eye(M, dtype=np.complex128)
    gates, D = reck_decomposition(I)
    assert gates == []
    assert np.allclose(D, np.ones(M))


def test_reck_handles_diagonal_phases() -> None:
    """Reck of a diagonal phase matrix returns no gates and matches ``D``."""
    phases = np.exp(1j * np.array([0.1, -0.7, 1.4, 2.0]))
    U = np.diag(phases).astype(np.complex128)
    gates, D = reck_decomposition(U)
    assert gates == []
    assert np.allclose(D, phases)


def test_reck_validates_input_shape() -> None:
    with pytest.raises(ValueError):
        reck_decomposition(np.zeros((3, 4), dtype=np.complex128))
    with pytest.raises(ValueError):
        reck_decomposition(np.zeros((3, 3, 3), dtype=np.complex128))


def test_reck_validates_M_geq_2() -> None:
    with pytest.raises(ValueError):
        reck_decomposition(np.array([[1.0 + 0.0j]]))


def test_reck_rejects_non_unitary() -> None:
    bad = np.array([[1.0, 0.5], [0.5, 1.0]], dtype=np.complex128)
    with pytest.raises(ValueError):
        reck_decomposition(bad)


@pytest.mark.physics
def test_reck_apply_chain_matches_direct_multiplication() -> None:
    """Applying the Reck gate chain to a MultiMode equals ``U @ Z`` directly.

    Convention: ``reck_decomposition`` returns gates in *math order* — the
    list is read left-to-right as a matrix product
    ``U = G_0 · G_1 · … · G_K · diag(D)``. To enact the same transformation
    on a state ``Z`` via successive ``gate.apply`` calls, the application
    order is the *reverse* (``D`` first, then ``G_K``, …, ``G_0``), since
    the gate closest to ``Z`` in the matrix product acts first.
    """
    M = 5
    rng = np.random.default_rng(0x444)
    U = unitary_group.rvs(M, random_state=rng)
    gates, D = reck_decomposition(U)

    modes = [PhotonMode.from_real_signal(rng.standard_normal(32)) for _ in range(M)]
    mm = MultiMode.from_modes(modes)

    # Step 1: apply the diagonal phase to Z.
    Z_after_D = np.diag(D) @ mm.Z
    out = MultiMode(Z=Z_after_D, fs=mm.fs)
    # Step 2: apply the BS gates in REVERSE order (closest-to-state first).
    for g in reversed(gates):
        out = g.apply(out)

    direct = U @ mm.Z
    assert np.allclose(out.Z, direct, atol=1e-10)
