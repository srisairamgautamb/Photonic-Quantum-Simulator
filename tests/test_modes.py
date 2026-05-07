"""Phase-1 tests — ``hqp.optics.modes`` PhotonMode and MultiMode.

Locks in the contracts spelled out in
``docs/phase_notes/phase0.md`` §6 and ``docs/phase_notes/phase1.md``.
"""

from __future__ import annotations

import numpy as np
import pytest

from hqp.constants import IMPULSE_IF_TOL
from hqp.optics.modes import MultiMode, PhotonMode
from hqp.singh.fsas import fsas_dct2


# ----------------------------------------------------------------------------- #
# PhotonMode — factories                                                        #
# ----------------------------------------------------------------------------- #


def test_vacuum_factory() -> None:
    """``PhotonMode.vacuum`` is the all-zero FSAS."""
    v = PhotonMode.vacuum(N=64, fs=100.0)
    assert v.N == 64
    assert v.fs == 100.0
    assert v.is_vacuum
    assert v.energy == 0.0
    assert np.all(v.amplitude == 0.0)
    assert v.z.dtype == np.complex128


def test_vacuum_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        PhotonMode.vacuum(N=0)
    with pytest.raises(ValueError):
        PhotonMode.vacuum(N=8, fs=0.0)
    with pytest.raises(ValueError):
        PhotonMode.vacuum(N=8, fs=-1.0)


@pytest.mark.physics
def test_single_photon_peak_at_n0() -> None:
    """Single-photon FSAS amplitude peaks at the injection sample (Singh §4.1)."""
    N = 1000
    n0 = 499
    sp = PhotonMode.single_photon(N=N, n0=n0, fs=100.0)
    assert int(np.argmax(sp.amplitude)) == n0
    # Real part is the impulse itself.
    assert np.isclose(sp.z.real[n0], 1.0)
    assert np.allclose(sp.z.real[:n0], 0.0)
    assert np.allclose(sp.z.real[n0 + 1:], 0.0)


@pytest.mark.paper
@pytest.mark.physics
def test_single_photon_if_at_n0_matches_paper() -> None:
    """``IF[n₀] = F_s/4`` for a single-photon mode (Singh Fig. 2(b))."""
    N, n0, fs = 1000, 499, 100.0
    sp = PhotonMode.single_photon(N=N, n0=n0, fs=fs)
    f_if = sp.instantaneous_frequency(mode="cfd")
    target = fs / 4.0
    rel_err = abs(f_if[n0] - target) / target
    assert rel_err < IMPULSE_IF_TOL, f"single-photon IF[n0]={f_if[n0]} (rel err {rel_err:.3e})"


def test_single_photon_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        PhotonMode.single_photon(N=0, n0=0)
    with pytest.raises(ValueError):
        PhotonMode.single_photon(N=10, n0=-1)
    with pytest.raises(ValueError):
        PhotonMode.single_photon(N=10, n0=10)


def test_from_real_signal_matches_fsas_dct2() -> None:
    """``PhotonMode.from_real_signal`` is exactly ``fsas_dct2``."""
    rng = np.random.default_rng(0xABCD)
    x = rng.standard_normal(64)
    pm = PhotonMode.from_real_signal(x, fs=10.0)
    assert pm.N == 64 and pm.fs == 10.0
    assert np.array_equal(pm.z, fsas_dct2(x))
    # Real part round-trips exactly to the input.
    assert np.allclose(pm.z.real, x)


# ----------------------------------------------------------------------------- #
# PhotonMode — properties                                                        #
# ----------------------------------------------------------------------------- #


def test_time_grid_and_dt() -> None:
    pm = PhotonMode.vacuum(N=5, fs=4.0)
    assert pm.dt == pytest.approx(0.25)
    assert np.allclose(pm.t, [0.0, 0.25, 0.5, 0.75, 1.0])


def test_energy_of_random_signal_matches_norm() -> None:
    """Energy is ``Σ |z|²``, computed directly via ``np.vdot``."""
    rng = np.random.default_rng(0xE)
    x = rng.standard_normal(128)
    pm = PhotonMode.from_real_signal(x)
    expected = float(np.sum(np.abs(pm.z) ** 2))
    assert pm.energy == pytest.approx(expected, rel=1e-12)


def test_phase_property_uses_atan2() -> None:
    """``phase`` is exactly ``np.angle(z)``."""
    rng = np.random.default_rng(0x9)
    x = rng.standard_normal(64)
    pm = PhotonMode.from_real_signal(x)
    assert np.array_equal(pm.phase, np.angle(pm.z))


def test_amplitude_property_uses_abs() -> None:
    rng = np.random.default_rng(0xA)
    x = rng.standard_normal(64)
    pm = PhotonMode.from_real_signal(x)
    assert np.allclose(pm.amplitude, np.abs(pm.z))


# ----------------------------------------------------------------------------- #
# PhotonMode — algebra                                                           #
# ----------------------------------------------------------------------------- #


def test_apply_phase_preserves_amplitude_shifts_phase() -> None:
    """``apply_phase(φ)`` rotates each sample by ``e^{j φ}``; magnitudes unchanged."""
    rng = np.random.default_rng(0xB)
    x = rng.standard_normal(64)
    pm = PhotonMode.from_real_signal(x)
    pm2 = pm.apply_phase(np.pi / 3)
    assert np.allclose(pm2.amplitude, pm.amplitude)
    delta = np.angle(pm2.z) - np.angle(pm.z)
    # Account for atan2 wrap-around on the principal branch.
    delta = (delta + np.pi) % (2 * np.pi) - np.pi
    assert np.allclose(delta, np.pi / 3, atol=1e-12)


def test_superposition_adds_FSAS_componentwise() -> None:
    """``a + b`` returns a PhotonMode with FSAS ``a.z + b.z``."""
    rng = np.random.default_rng(0xC)
    x1 = rng.standard_normal(64)
    x2 = rng.standard_normal(64)
    a = PhotonMode.from_real_signal(x1, fs=10.0)
    b = PhotonMode.from_real_signal(x2, fs=10.0)
    s = a + b
    assert np.allclose(s.z, a.z + b.z)
    # FSAS is linear in x: a + b should equal the FSAS of (x1 + x2).
    s_direct = PhotonMode.from_real_signal(x1 + x2, fs=10.0)
    assert s.isclose(s_direct)


def test_subtraction_and_negation() -> None:
    rng = np.random.default_rng(0xD)
    a = PhotonMode.from_real_signal(rng.standard_normal(32))
    b = PhotonMode.from_real_signal(rng.standard_normal(32))
    diff = a - b
    assert np.allclose(diff.z, a.z - b.z)
    neg = -a
    assert np.allclose(neg.z, -a.z)


def test_scalar_multiplication() -> None:
    rng = np.random.default_rng(0xE2)
    a = PhotonMode.from_real_signal(rng.standard_normal(32))
    out_left = 2.0 * a
    out_right = a * 2.0
    out_complex = a * (1.0 + 1j)
    assert np.allclose(out_left.z, 2.0 * a.z)
    assert np.allclose(out_right.z, 2.0 * a.z)
    assert np.allclose(out_complex.z, (1.0 + 1j) * a.z)


def test_add_rejects_mismatched_N() -> None:
    a = PhotonMode.vacuum(N=8, fs=1.0)
    b = PhotonMode.vacuum(N=16, fs=1.0)
    with pytest.raises(ValueError):
        _ = a + b


def test_add_rejects_mismatched_fs() -> None:
    a = PhotonMode.vacuum(N=8, fs=1.0)
    b = PhotonMode.vacuum(N=8, fs=2.0)
    with pytest.raises(ValueError):
        _ = a + b


def test_add_rejects_non_photonmode() -> None:
    a = PhotonMode.vacuum(N=8, fs=1.0)
    with pytest.raises(TypeError):
        _ = a + 1.0  # type: ignore[operator]


# ----------------------------------------------------------------------------- #
# PhotonMode — equality and repr                                                 #
# ----------------------------------------------------------------------------- #


def test_equality_strict_and_isclose() -> None:
    rng = np.random.default_rng(0xF)
    x = rng.standard_normal(32)
    a = PhotonMode.from_real_signal(x)
    b = PhotonMode.from_real_signal(x)
    c = PhotonMode.from_real_signal(x + 1e-15)
    assert a == b
    assert a != c  # bit-strict
    assert a.isclose(c)  # numerically equivalent
    assert (a == 42) is False  # falls through NotImplemented to False


def test_repr_format() -> None:
    v = PhotonMode.vacuum(N=8, fs=1.0)
    sp = PhotonMode.single_photon(N=8, n0=4, fs=1.0)
    assert "vacuum" in repr(v)
    assert "E=" in repr(sp)


def test_len_returns_N() -> None:
    pm = PhotonMode.vacuum(N=17, fs=1.0)
    assert len(pm) == 17


# ----------------------------------------------------------------------------- #
# PhotonMode — direct constructor input validation                               #
# ----------------------------------------------------------------------------- #


def test_direct_constructor_validates_dim() -> None:
    with pytest.raises(ValueError):
        PhotonMode(z=np.zeros((4, 4), dtype=np.complex128))


def test_direct_constructor_validates_size() -> None:
    with pytest.raises(ValueError):
        PhotonMode(z=np.zeros(0, dtype=np.complex128))


def test_direct_constructor_validates_fs() -> None:
    with pytest.raises(ValueError):
        PhotonMode(z=np.zeros(4, dtype=np.complex128), fs=0.0)


def test_direct_constructor_promotes_dtype() -> None:
    z = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    pm = PhotonMode(z=z, fs=1.0)
    assert pm.z.dtype == np.complex128


# ----------------------------------------------------------------------------- #
# MultiMode                                                                     #
# ----------------------------------------------------------------------------- #


def test_multimode_vacuum() -> None:
    mm = MultiMode.vacuum(M=3, N=16, fs=10.0)
    assert mm.M == 3 and mm.N == 16 and mm.fs == 10.0
    assert mm.total_energy == 0.0
    assert all(m.is_vacuum for m in mm)


def test_multimode_with_single_photon_one_mode_only() -> None:
    """With a single-photon injection, exactly one mode is non-vacuum."""
    mm = MultiMode.with_single_photon(M=4, N=128, mode_idx=2, n0=63, fs=10.0)
    for i in range(4):
        if i == 2:
            assert not mm[i].is_vacuum
            assert int(np.argmax(mm[i].amplitude)) == 63
        else:
            assert mm[i].is_vacuum


def test_multimode_from_modes_round_trip() -> None:
    rng = np.random.default_rng(0x123)
    modes = [PhotonMode.from_real_signal(rng.standard_normal(32), fs=2.0) for _ in range(5)]
    mm = MultiMode.from_modes(modes)
    assert mm.M == 5 and mm.N == 32 and mm.fs == 2.0
    for i, m in enumerate(modes):
        assert mm[i].isclose(m)


def test_multimode_iter_protocol() -> None:
    mm = MultiMode.vacuum(M=3, N=8, fs=1.0)
    assert sum(1 for _ in mm) == 3
    assert len(mm) == 3


def test_multimode_total_energy_equals_sum_per_mode() -> None:
    rng = np.random.default_rng(0x456)
    modes = [PhotonMode.from_real_signal(rng.standard_normal(32)) for _ in range(4)]
    mm = MultiMode.from_modes(modes)
    expected = sum(m.energy for m in modes)
    assert mm.total_energy == pytest.approx(expected, rel=1e-12)


def test_multimode_index_validation() -> None:
    mm = MultiMode.vacuum(M=3, N=8, fs=1.0)
    with pytest.raises(IndexError):
        _ = mm[3]
    with pytest.raises(IndexError):
        _ = mm[-1]  # negative indices not supported


def test_multimode_from_modes_rejects_empty() -> None:
    with pytest.raises(ValueError):
        MultiMode.from_modes([])


def test_multimode_from_modes_rejects_mismatched_N() -> None:
    a = PhotonMode.vacuum(N=8, fs=1.0)
    b = PhotonMode.vacuum(N=16, fs=1.0)
    with pytest.raises(ValueError):
        MultiMode.from_modes([a, b])


def test_multimode_from_modes_rejects_mismatched_fs() -> None:
    a = PhotonMode.vacuum(N=8, fs=1.0)
    b = PhotonMode.vacuum(N=8, fs=2.0)
    with pytest.raises(ValueError):
        MultiMode.from_modes([a, b])


def test_multimode_with_single_photon_invalid_index() -> None:
    with pytest.raises(ValueError):
        MultiMode.with_single_photon(M=2, N=16, mode_idx=2, n0=8)


def test_multimode_constructor_input_validation() -> None:
    with pytest.raises(ValueError):
        MultiMode(Z=np.zeros((0, 16), dtype=np.complex128))
    with pytest.raises(ValueError):
        MultiMode(Z=np.zeros((4,), dtype=np.complex128))  # 1-D
    with pytest.raises(ValueError):
        MultiMode(Z=np.zeros((4, 4), dtype=np.complex128), fs=-1.0)


def test_multimode_equality_and_isclose() -> None:
    a = MultiMode.vacuum(M=2, N=8, fs=1.0)
    b = MultiMode.vacuum(M=2, N=8, fs=1.0)
    c = MultiMode.vacuum(M=2, N=8, fs=2.0)
    assert a == b
    assert a != c
    assert a.isclose(b)
    assert (a == "not a multimode") is False


def test_multimode_repr_format() -> None:
    mm = MultiMode.vacuum(M=2, N=8, fs=1.0)
    r = repr(mm)
    assert "MultiMode" in r and "M=2" in r and "N=8" in r
