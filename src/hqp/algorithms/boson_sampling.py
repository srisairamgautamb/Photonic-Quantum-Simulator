"""``hqp.algorithms.boson_sampling`` — Phase-5 BosonSampling primitive.

A faithful CPU implementation of the Aaronson–Arkhipov 2011 model:
scatter an ``n``-photon Fock-state input through an ``M × M``
passive-optical unitary and draw output photon-number patterns from
the distribution

.. math::

    p(\\mathbf{m} \\,\\vert\\, \\mathbf{n}, U)
        = \\frac{\\lvert \\operatorname{perm}(U_{\\mathbf{m},\\mathbf{n}}) \\rvert^{2}}
               {\\prod_j m_j! \\, \\prod_i n_i!},

where ``U_{m,n}`` repeats column ``i`` of ``U`` exactly ``n_i`` times
and row ``j`` exactly ``m_j`` times. The permanent is evaluated by
Ryser's ``O(n · 2ⁿ)`` algorithm (:func:`hqp.optics.fock.permanent`).

What this module does, and what it does not
-------------------------------------------
This is an *exact-distribution* sampler: :func:`boson_sampling_distribution`
enumerates every output basis vector at fixed ``n`` (``D = C(M + n − 1, n)``
states) and evaluates the probability of each. :func:`boson_sampling_sample`
then draws shots by inverse-CDF sampling. For the Phase-5 sanity cases
(``M ≤ 8``, ``n ≤ 4``) this is fast and obviously correct.

This is **not** a polynomial-time approximate sampler à la
Aaronson–Arkhipov. The Aaronson–Arkhipov approximate sampler relies on
Markov-chain mixing arguments and a careful use of Stockmeyer's
algorithm; we do not implement that here. Our exact sampler is
asymptotically classical and runs in time
``O(D · n · 2ⁿ)`` per shot in the worst case, which is *exponential*
in ``n``. The simulator therefore does **not** demonstrate the
classical hardness of BosonSampling — that hardness is precisely the
``#P``-hardness of the permanent, which we compute directly by paying
the exponential cost.

References
----------
- Aaronson, S., Arkhipov, A. (2011). "The Computational Complexity of
  Linear Optics." Theory of Computing **9**(4).
- Rahimi-Keshari, S., Ralph, T. C., Caves, C. M. (2016). "Sufficient
  Conditions for Efficient Classical Simulation of Quantum Optics."
  Phys. Rev. X **6**, 021039. — gives a thermal-noise threshold
  (``r_th = ε_th / (2 + ε_th)`` with ``ε_th`` the photon-loss
  parameter) above which a classical sampler can simulate the output
  distribution efficiently. Our Phase-5 instances live deeply inside
  the *quantum* (intractable) regime, but the simulator is classical
  by construction.
- Ryser, H. J. (1963). *Combinatorial Mathematics*, MAA Carus Math.
  Monograph No. 14. — the ``O(n · 2ⁿ)`` permanent algorithm.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.stats import unitary_group

from hqp.optics.fock import _factorial_prod, _fock_basis, fock_dim, permanent


# ----------------------------------------------------------------------------- #
# Haar unitary                                                                  #
# ----------------------------------------------------------------------------- #


def haar_unitary(
    M: int,
    *,
    rng: np.random.Generator | None = None,
) -> NDArray[np.complex128]:
    """Sample an ``M × M`` Haar-random unitary via :mod:`scipy.stats`.

    Parameters
    ----------
    M : int
        Dimension of the unitary (``M ≥ 1``).
    rng : ``np.random.Generator``, optional
        Random number generator. If ``None``, ``np.random.default_rng()``
        is used.
    """
    if M < 1:
        raise ValueError(f"haar_unitary requires M >= 1; got M={M}")
    if rng is None:
        rng = np.random.default_rng()
    return unitary_group.rvs(M, random_state=rng).astype(np.complex128)


# ----------------------------------------------------------------------------- #
# Output probability                                                            #
# ----------------------------------------------------------------------------- #


def output_probability(
    U: NDArray[np.complex128],
    n_in: Sequence[int],
    m_out: Sequence[int],
) -> float:
    """``\\|⟨m_out\\|U\\|n_in⟩\\|²`` via the Aaronson–Arkhipov permanent formula.

    Returns ``0.0`` if ``sum(n_in) != sum(m_out)`` (photon-number
    conservation). Otherwise:

    .. math::

        p = \\frac{\\lvert \\operatorname{perm}(U_{m,n}) \\rvert^2}
                 {\\prod_j m_j! \\, \\prod_i n_i!}.
    """
    n_tup = tuple(int(x) for x in n_in)
    m_tup = tuple(int(x) for x in m_out)
    M = U.shape[0]
    if U.ndim != 2 or U.shape[1] != M:
        raise ValueError(f"U must be square; got shape {U.shape}")
    if len(n_tup) != M or len(m_tup) != M:
        raise ValueError(
            f"n_in and m_out must have length M={M}; got {len(n_tup)}, {len(m_tup)}"
        )
    if any(x < 0 for x in n_tup) or any(x < 0 for x in m_tup):
        raise ValueError(f"occupations must be non-negative; got n={n_tup}, m={m_tup}")
    if sum(n_tup) != sum(m_tup):
        return 0.0

    cols: list[int] = []
    for i, ni in enumerate(n_tup):
        cols.extend([i] * ni)
    rows: list[int] = []
    for j, mj in enumerate(m_tup):
        rows.extend([j] * mj)

    if not rows:
        amp = 1.0 + 0.0j
    else:
        sub = U[np.ix_(rows, cols)]
        amp = permanent(sub)

    denom = float(_factorial_prod(n_tup) * _factorial_prod(m_tup))
    return float(abs(amp) ** 2 / denom)


# ----------------------------------------------------------------------------- #
# Distribution                                                                  #
# ----------------------------------------------------------------------------- #


def boson_sampling_distribution(
    U: NDArray[np.complex128],
    n_in: Sequence[int],
) -> tuple[tuple[tuple[int, ...], ...], NDArray[np.float64]]:
    """Enumerate every output basis state ``\\|m⟩`` and its probability.

    Returns ``(basis, probs)`` where ``basis`` is the canonical lex-ordered
    tuple of length-``M`` occupation tuples summing to ``n = sum(n_in)``,
    and ``probs[i]`` is the probability of basis state ``basis[i]``.

    By unitarity, ``probs.sum() == 1`` to floating-point round-off.
    """
    n_tup = tuple(int(x) for x in n_in)
    M = U.shape[0]
    if U.ndim != 2 or U.shape[1] != M:
        raise ValueError(f"U must be square; got shape {U.shape}")
    if len(n_tup) != M:
        raise ValueError(f"n_in must have length M={M}; got {len(n_tup)}")
    if any(x < 0 for x in n_tup):
        raise ValueError(f"n_in must be non-negative; got {n_tup}")

    n = sum(n_tup)
    basis = _fock_basis(M, n)
    probs = np.empty(len(basis), dtype=np.float64)
    for i, m in enumerate(basis):
        probs[i] = output_probability(U, n_tup, m)
    return basis, probs


# ----------------------------------------------------------------------------- #
# Sampler                                                                       #
# ----------------------------------------------------------------------------- #


def boson_sampling_sample(
    U: NDArray[np.complex128],
    n_in: Sequence[int],
    n_shots: int,
    *,
    rng: np.random.Generator | None = None,
) -> list[tuple[int, ...]]:
    """Draw ``n_shots`` output occupation tuples from the BosonSampling distribution.

    Implementation: build the full output PMF via
    :func:`boson_sampling_distribution`, build its CDF, and sample
    ``n_shots`` points by inverse-CDF lookup.

    Practical for the Phase-5 cases (``M ≤ 8``, ``n ≤ 4``): the basis
    has at most ``C(11, 4) = 330`` states; direct evaluation is fast
    and obviously correct.

    Parameters
    ----------
    U : ndarray, shape (M, M), complex128
        Passive-optical unitary.
    n_in : sequence of int
        Input occupation pattern; length ``M``, non-negative entries.
    n_shots : int
        Number of output samples to draw (``≥ 0``).
    rng : numpy Generator, optional
        Random number generator. If ``None``, ``np.random.default_rng()``
        is used.

    Returns
    -------
    list of length-``M`` int-tuples
        The drawn occupation patterns; each appears with frequency
        approaching ``probs[i] * n_shots`` as ``n_shots → ∞``.
    """
    if n_shots < 0:
        raise ValueError(f"n_shots must be non-negative; got {n_shots}")
    if rng is None:
        rng = np.random.default_rng()

    basis, probs = boson_sampling_distribution(U, n_in)
    if n_shots == 0:
        return []

    cdf = np.cumsum(probs)
    # Renormalise to absorb floating-point drift in the last bin.
    cdf = cdf / cdf[-1]
    u = rng.uniform(0.0, 1.0, size=n_shots)
    indices = np.searchsorted(cdf, u, side="left")
    return [basis[int(i)] for i in indices]


# ----------------------------------------------------------------------------- #
# Convenience                                                                   #
# ----------------------------------------------------------------------------- #


def output_basis_size(M: int, n: int) -> int:
    """Cardinality of the ``n``-photon ``M``-mode output basis: ``C(M + n − 1, n)``."""
    return fock_dim(M, n)


def _hand_amplitude_brute(
    U: NDArray[np.complex128],
    n_in: Sequence[int],
    m_out: Sequence[int],
) -> complex:
    """Reference amplitude ``⟨m \\| U \\| n⟩`` via brute-force permutation sum.

    For testing only — exponential cost. Returns the *amplitude*, not
    the probability.
    """
    from itertools import permutations

    n_tup = tuple(int(x) for x in n_in)
    m_tup = tuple(int(x) for x in m_out)
    if sum(n_tup) != sum(m_tup):
        return 0.0 + 0.0j

    cols: list[int] = []
    for i, ni in enumerate(n_tup):
        cols.extend([i] * ni)
    rows: list[int] = []
    for j, mj in enumerate(m_tup):
        rows.extend([j] * mj)
    if not rows:
        amp = 1.0 + 0.0j
    else:
        sub = U[np.ix_(rows, cols)]
        n = sub.shape[0]
        amp = sum(
            np.prod([sub[i, p[i]] for i in range(n)])
            for p in permutations(range(n))
        )
    denom = np.sqrt(
        float(
            _factorial_prod(n_tup) * _factorial_prod(m_tup)
        )
    )
    return complex(amp / denom)


__all__ = [
    "haar_unitary",
    "output_probability",
    "boson_sampling_distribution",
    "boson_sampling_sample",
    "output_basis_size",
]
