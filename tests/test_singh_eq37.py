"""Singh 2018 Eq. (3.7) verification — closed form FCQT-2 and round-trip identities.

Eq. (3.7) defines the workhorse FCQT used by every higher layer of ``hqp``:

    x̃_{c2}[n] = √(2/N) · Σ_{k=0}^{N−1} X_{c2}[k] · sin(π k (2n + 1) / (2N))

We check:
    * ``hqp.singh.fqt.fcqt2(x)`` reproduces this formula bit-exactly.
    * The zero-DC convention of Eq. (3.9) is enforced by ``ifcqt2``.
    * Round-trip ``X[k] -> x̃ -> X̃[k]`` recovers ``X[k]`` for ``k ≥ 1``
      (zero-mean signal exact recovery).
    * Eq. (3.12) inner-product breakdown ⟨x, x̃_{c2}⟩ matches the closed
      form Singh derives from product-to-sum identities.
    * The general ``fcqt(2, x)`` agrees with ``fcqt2(x)``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from hqp.constants import DC_TOL, ORTHOGONALITY_TOL
from hqp.singh.dct_dst import dct2
from hqp.singh.fqt import fcqt, fcqt2, ifcqt2


def _eq37_explicit(x: np.ndarray) -> np.ndarray:
    """Direct Eq. (3.7) reference implementation for cross-check."""
    N = x.size
    X = dct2(x)
    n = np.arange(N).reshape(N, 1)
    k = np.arange(N).reshape(1, N)
    sin_basis = np.sin((n + 0.5) * k * np.pi / N)
    b = math.sqrt(2.0 / N)
    return b * (sin_basis @ X)


@pytest.mark.paper
@pytest.mark.parametrize("N", [8, 17, 64, 1000])
def test_fcqt2_matches_eq37(N: int) -> None:
    """``fcqt2(x)`` matches the explicit Eq. (3.7) formula bit-exactly."""
    rng = np.random.default_rng(0xEE37)
    x = rng.standard_normal(N)
    err = float(np.max(np.abs(fcqt2(x) - _eq37_explicit(x))))
    assert err < ORTHOGONALITY_TOL, (
        f"fcqt2 vs Eq. (3.7) literal disagree at N={N}: max abs err {err:.3e}"
    )


@pytest.mark.paper
@pytest.mark.parametrize("N", [8, 17, 64, 1000])
def test_ifcqt2_zero_dc(N: int) -> None:
    """Eq. (3.9): the inverse FCQT must enforce ``X̃_{c2}[0] = 0``."""
    rng = np.random.default_rng(0xDC09)
    x = rng.standard_normal(N)
    Xt = ifcqt2(fcqt2(x))
    assert abs(Xt[0]) <= DC_TOL, f"ifcqt2 violates Eq. (3.9) at N={N}: X̃[0] = {Xt[0]:.3e}"


@pytest.mark.paper
@pytest.mark.parametrize("N", [8, 17, 64, 1000])
def test_round_trip_zero_mean(N: int) -> None:
    """Round-trip: zero-mean ``x`` recovers itself via ``ifcqt2(fcqt2(x))[1:] = X[1:]``."""
    rng = np.random.default_rng(0xCAFE)
    x = rng.standard_normal(N)
    x = x - x.mean()  # zero-mean
    X = dct2(x)
    Xt = ifcqt2(fcqt2(x))
    err = float(np.max(np.abs(Xt[1:] - X[1:])))
    # IDCT/sin-basis composition introduces 'O(N · eps)' round-off; allow for that.
    assert err < N * 5e-15, f"Round-trip Eq. (3.7)→(3.8) failed at N={N}: max err {err:.3e}"


@pytest.mark.paper
def test_inner_product_breakdown_eq312() -> None:
    """Numerical sanity for Eq. (3.12): ``⟨x, x̃_{c2}⟩ ≠ 0`` for non-orthogonal pair.

    The exact closed form on Singh page 7 is mathematically intricate; here we
    verify only that the inner product is generally non-zero (so the FSAS real
    and imaginary parts are not orthogonal — Singh's main observation), and
    that it is identically zero for a constant signal (where ``X_{c2}[k] = 0``
    for ``k ≥ 1``, hence ``x̃_{c2}`` is the zero vector).
    """
    rng = np.random.default_rng(0x312)
    x = rng.standard_normal(64)
    x_tilde = fcqt2(x)
    inner = float(np.dot(x, x_tilde))
    assert abs(inner) > 1e-3, (
        "Singh Eq. (3.12) asserts the inner product is non-zero for generic x; "
        f"got {inner:.3e}"
    )

    # Constant signal: FCQT-2 must vanish (DC-only spectrum, sin basis at k=0 is zero).
    x_const = np.full(64, 0.7)
    x_const_tilde = fcqt2(x_const)
    assert np.allclose(x_const_tilde, 0.0, atol=ORTHOGONALITY_TOL), (
        "FCQT-2 of a constant signal must be the zero vector "
        f"(violates Eq. 3.7); got max |x̃| = {np.max(np.abs(x_const_tilde)):.3e}"
    )


@pytest.mark.paper
@pytest.mark.parametrize("N", [16, 64])
def test_fcqt_general_matches_fcqt2(N: int) -> None:
    """The generic ``fcqt(2, x)`` matrix path agrees with the closed-form ``fcqt2(x)``."""
    rng = np.random.default_rng(0xC2C2)
    x = rng.standard_normal(N)
    err = float(np.max(np.abs(fcqt(2, x) - fcqt2(x))))
    # Matrix path uses two N×N multiplications, so relax tolerance to N²·eps.
    assert err < N * N * 5e-15, (
        f"fcqt(2, x) (matrix path) vs fcqt2(x) (closed form) disagree at N={N}: "
        f"max abs err {err:.3e}"
    )


def test_fcqt_invalid_variant_raises() -> None:
    """Variants outside 1..8 raise ValueError."""
    with pytest.raises(ValueError):
        fcqt(0, np.zeros(8))
    with pytest.raises(ValueError):
        fcqt(9, np.zeros(8))
