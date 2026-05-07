"""Phase-0 coverage smoke tests.

Exercises public surfaces that the paper-specific tests above don't reach:
the tilde matrices, the GAS reference implementations, the 16-FSAS dictionary,
the SciPy wrappers for variants 1..4, the FDM driver across all three cut-off
modes, the FIBF/AFIBF / ZPF helpers, and reconstruction from AFIBFs.
"""

from __future__ import annotations

import numpy as np
import pytest

from hqp.singh import dct_dst, fdm, fqt, fsas, tfe, tilde


# ----------------------------------------------------------------------------- #
# tilde.py — every function returns a non-degenerate matrix of correct shape    #
# ----------------------------------------------------------------------------- #


@pytest.mark.parametrize("N", [16, 33])
@pytest.mark.parametrize("i", list(range(1, 9)))
def test_S_tilde_matrices(N: int, i: int) -> None:
    M = tilde.S_TILDE_MATRICES[i](N)
    assert M.shape == (N, N)
    assert np.isfinite(M).all()
    # Degenerate constructors raise.
    if i in (1,):  # S̃₁ requires N >= 2
        with pytest.raises(ValueError):
            tilde.S_TILDE_MATRICES[i](1)


@pytest.mark.parametrize("N", [16, 33])
@pytest.mark.parametrize("i", list(range(1, 9)))
def test_C_tilde_matrices(N: int, i: int) -> None:
    M = tilde.C_TILDE_MATRICES[i](N)
    assert M.shape == (N, N)
    assert np.isfinite(M).all()


# ----------------------------------------------------------------------------- #
# dct_dst.py — SciPy wrapper convenience surface for variants 1..4              #
# ----------------------------------------------------------------------------- #


@pytest.mark.parametrize("i", [1, 2, 3, 4])
def test_dct_dst_wrappers_round_trip(i: int) -> None:
    rng = np.random.default_rng(42 + i)
    N = 64 if i != 1 else 65  # DCT-1 needs N >= 2; some types prefer N >= 4
    x = rng.standard_normal(N)
    X = dct_dst.dct_type(x, i)
    x_back = dct_dst.idct_type(X, i)
    assert np.allclose(x_back, x, atol=1e-12)
    Y = dct_dst.dst_type(x, i)
    y_back = dct_dst.idst_type(Y, i)
    assert np.allclose(y_back, x, atol=1e-12)


def test_dct_dst_wrappers_reject_invalid_variant() -> None:
    x = np.zeros(8)
    for fn in (dct_dst.dct_type, dct_dst.idct_type, dct_dst.dst_type, dct_dst.idst_type):
        with pytest.raises(NotImplementedError):
            fn(x, 5)
    # Negative N raises in matrix builders too.
    with pytest.raises(ValueError):
        dct_dst.C2(0)
    with pytest.raises(ValueError):
        dct_dst.S1(1)


# ----------------------------------------------------------------------------- #
# fqt.py — generic FCQT/FSQT cover all 8 variants for non-trivial signals       #
# ----------------------------------------------------------------------------- #


@pytest.mark.parametrize("i", list(range(1, 9)))
def test_fcqt_all_variants_finite(i: int) -> None:
    rng = np.random.default_rng(99 + i)
    x = rng.standard_normal(32)
    y = fqt.fcqt(i, x)
    assert y.shape == x.shape and np.isfinite(y).all()


@pytest.mark.parametrize("i", list(range(1, 9)))
def test_fsqt_all_variants_finite(i: int) -> None:
    rng = np.random.default_rng(77 + i)
    x = rng.standard_normal(32)
    y = fqt.fsqt(i, x)
    assert y.shape == x.shape and np.isfinite(y).all()


def test_fqt_rejects_2d_input() -> None:
    with pytest.raises(ValueError):
        fqt.fcqt2(np.zeros((4, 4)))
    with pytest.raises(ValueError):
        fqt.ifcqt2(np.zeros((4, 4)))


def test_fsqt_rejects_invalid_variant() -> None:
    with pytest.raises(ValueError):
        fqt.fsqt(0, np.zeros(8))


# ----------------------------------------------------------------------------- #
# fsas.py — DCT-based + DST-based + dictionary + GAS reference                   #
# ----------------------------------------------------------------------------- #


@pytest.mark.parametrize("i", list(range(1, 9)))
def test_fsas_dct_variants(i: int) -> None:
    rng = np.random.default_rng(101 + i)
    x = rng.standard_normal(32)
    z = fsas.fsas_dct(i, x)
    assert z.dtype == np.complex128
    assert np.allclose(z.real, x)
    assert np.isfinite(z).all()


@pytest.mark.parametrize("i", list(range(1, 9)))
def test_fsas_dst_variants(i: int) -> None:
    rng = np.random.default_rng(202 + i)
    x = rng.standard_normal(32)
    z = fsas.fsas_dst(i, x)
    assert z.dtype == np.complex128
    assert np.allclose(z.imag, x)
    assert np.isfinite(z).all()


def test_fsas_all_keys() -> None:
    rng = np.random.default_rng(303)
    x = rng.standard_normal(16)
    out = fsas.fsas_all(x)
    assert set(out.keys()) == {f"c{i}" for i in range(1, 9)} | {f"s{i}" for i in range(1, 9)}
    for v in out.values():
        assert v.shape == (16,) and v.dtype == np.complex128


def test_fsas_dct2_rejects_2d() -> None:
    with pytest.raises(ValueError):
        fsas.fsas_dct2(np.zeros((4, 4)))


def test_gas_via_idft_real_part_is_signal() -> None:
    rng = np.random.default_rng(404)
    for N in (16, 17):  # even and odd
        x = rng.standard_normal(N)
        z = fsas.gas_via_idft(x)
        assert z.dtype == np.complex128
        assert np.allclose(z.real, x, atol=1e-10)


def test_gas_via_ht_returns_complex() -> None:
    x = np.cos(2 * np.pi * 5 * np.arange(64) / 64.0)
    z = fsas.gas_via_ht(x)
    assert z.dtype == np.complex128
    assert np.allclose(z.real, x, atol=1e-10)


# ----------------------------------------------------------------------------- #
# tfe.py — covered cases not hit by impulse/chirp                                #
# ----------------------------------------------------------------------------- #


def test_tfe_polar_round_trip() -> None:
    rng = np.random.default_rng(0x707)
    z = (rng.standard_normal(32) + 1j * rng.standard_normal(32)).astype(np.complex128)
    a, phi = tfe.polar(z)
    z_back = a * np.exp(1j * phi)
    assert np.allclose(z, z_back)


def test_tfe_phase_diff_modes() -> None:
    phi = np.linspace(0.0, 2.0, 50)
    for mode in ("ffd", "bfd", "cfd"):
        d = tfe.phase_diff(phi, mode=mode, unwrap=False)  # type: ignore[arg-type]
        assert d.shape == phi.shape and np.isfinite(d).all()


def test_tfe_instantaneous_frequency_input_validation() -> None:
    z = np.zeros(8, dtype=np.complex128)
    with pytest.raises(ValueError):
        tfe.instantaneous_frequency(z, fs=0.0)
    # enforce_positive=False path
    f = tfe.instantaneous_frequency(z, fs=1.0, enforce_positive=False)
    assert f.shape == z.shape


def test_tfe_distribution_energy_vs_amplitude() -> None:
    z = np.exp(1j * np.linspace(0, 4 * np.pi, 100)).astype(np.complex128)
    fs = 100.0
    _, f1, w_amp = tfe.tfe_distribution(z, fs=fs, energy=False)
    _, f2, w_eng = tfe.tfe_distribution(z, fs=fs, energy=True)
    assert np.allclose(f1, f2)
    assert np.allclose(w_eng, w_amp ** 2)


# ----------------------------------------------------------------------------- #
# fdm.py — driver across all three cut-off modes + reconstruction               #
# ----------------------------------------------------------------------------- #


@pytest.mark.parametrize("mode", ["dyadic", "equal", "equal_energy"])
def test_fdm_dct_fsas_modes(mode: str) -> None:
    rng = np.random.default_rng(0xFD)
    N = 256
    M = 4
    x = rng.standard_normal(N)
    afibfs, bands = fdm.fdm_dct_fsas(x, M, mode=mode)  # type: ignore[arg-type]
    assert len(afibfs) == M and len(bands) == M
    for z in afibfs:
        assert z.dtype == np.complex128 and z.shape == (N,)
    # FIBFs (real parts) sum back to x within IDCT round-off.
    fibf_sum = sum(z.real for z in afibfs)
    assert np.allclose(fibf_sum, x, atol=1e-10), (
        f"DCT-FDM real-part reconstruction failed for mode={mode}"
    )


def test_fdm_explicit_bands() -> None:
    x = np.zeros(64)
    x[10] = 1.0
    bands = [(0, 15), (16, 31), (32, 63)]
    afibfs, bands_back = fdm.fdm_dct_fsas(x, 3, bands=bands)
    assert bands_back == bands
    # AFIBF reconstruction property (Eq. 3.13)
    z_total = fdm.reconstruct(afibfs)
    z_full = sum(afibfs)
    assert np.allclose(z_total, z_full)


def test_fdm_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        fdm.fdm_dct_fsas(np.zeros(64), 0)
    with pytest.raises(ValueError):
        fdm.fdm_dct_fsas(np.zeros(1), 1)
    with pytest.raises(ValueError):
        fdm.fdm_dct_fsas(np.zeros((4, 4)), 1)
    with pytest.raises(ValueError):
        fdm.fdm_dct_fsas(np.zeros(64), 5, bands=[(0, 10)])  # M mismatch
    # Unknown cut-off mode
    with pytest.raises(ValueError):
        fdm.cutoffs(64, 4, "fancy")  # type: ignore[arg-type]
    # Equal-energy without spectrum
    with pytest.raises(ValueError):
        fdm.cutoffs(64, 4, "equal_energy")
    # Out-of-range ZPF mask
    with pytest.raises(ValueError):
        fdm.zpf_mask(16, -1, 5)
    with pytest.raises(ValueError):
        fdm.zpf_mask(16, 0, 16)


def test_fdm_zpf_mask_basics() -> None:
    h = fdm.zpf_mask(16, 4, 7)
    assert h.shape == (16,)
    assert (h[:4] == 0).all() and (h[4:8] == 1).all() and (h[8:] == 0).all()
    # Empty band returns all-zero mask.
    h_empty = fdm.zpf_mask(16, 5, 4)
    assert (h_empty == 0).all()


def test_fdm_fibf_complementary_to_afibf() -> None:
    rng = np.random.default_rng(0xBAD)
    x = rng.standard_normal(128)
    X = dct_dst.dct2(x)
    z = fdm.afibf(X, 3, 30)
    f_real = fdm.fibf(X, 3, 30)
    assert np.allclose(z.real, f_real, atol=1e-12)


def test_fdm_dct_gas_real_part_matches_fsas() -> None:
    rng = np.random.default_rng(0xBEE)
    x = rng.standard_normal(128)
    afibfs_fsas, _ = fdm.fdm_dct_fsas(x, 4, mode="dyadic")
    afibfs_gas, _ = fdm.fdm_dct_gas(x, 4, mode="dyadic")
    for zf, zg in zip(afibfs_fsas, afibfs_gas):
        assert np.allclose(zf.real, zg.real, atol=1e-10), (
            "DCT-GAS-FDM and DCT-FSAS-FDM real parts must match (both are FIBFs)"
        )


def test_fdm_reconstruct_requires_input() -> None:
    with pytest.raises(ValueError):
        fdm.reconstruct([])


def test_fdm_dyadic_cutoffs_sum_covers_band() -> None:
    bands = fdm.dyadic_cutoffs(N=512, M=5)
    assert len(bands) == 5
    # First band starts at 0, last band ends at N-1.
    assert bands[0][0] == 0
    assert bands[-1][1] == 511
    # Bands are non-overlapping and sequential.
    for (lo1, hi1), (lo2, _hi2) in zip(bands, bands[1:]):
        assert lo2 == hi1 + 1


def test_fdm_equal_energy_with_zero_signal_falls_back() -> None:
    bands = fdm.cutoffs(64, 4, "equal_energy", X=np.zeros(64))
    assert len(bands) == 4
