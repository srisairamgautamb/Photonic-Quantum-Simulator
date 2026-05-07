"""``hqp.optics.fock`` — Phase-3 bosonic Fock space.

This module is **NEW code, not Singh code.** Singh 2018 supplies the
complex *mode amplitudes* that the Phase-1/2 layers manipulate; it
contains zero quantum-computing content (see ``docs/bridge.md`` §0.1
and §0.4). Phase 3 layers the bosonic statistics on top: truncated
occupation-number vectors, creation/annihilation operators with the
canonical commutation relation ``[a_i, a†_j] = δ_{ij}``, and the
permanent-based pushforward of a passive-optical ``M × M`` unitary onto
a Fock state.

Key types and functions
-----------------------
- :class:`FockState` — pure state at fixed total photon number ``N``,
  stored as a ``complex128`` amplitude vector indexed by the canonical
  lex-ordered basis of ``M``-tuples summing to ``N``.
- :func:`fock_dim` — basis cardinality ``C(M + N − 1, N)``.
- :func:`permanent` — Ryser's ``O(n · 2ⁿ)`` algorithm for the matrix
  permanent (Ryser 1963).
- :func:`apply_unitary` — pushforward
  ``⟨m | U | n⟩ = perm(U_{m,n}) / √(∏ m! ∏ n!)``,
  the standard passive-optical Fock-space transformation
  (Scheel 2004, Aaronson–Arkhipov 2011 Proposition 4.1).
- :func:`creation_op`, :func:`annihilation_op` — explicit dense matrices
  for ``a†_i`` and ``a_i``, mapping the ``N``-photon space to the
  ``(N ± 1)``-photon space.

Honesty
-------
The simulator is asymptotically classical. Aaronson & Arkhipov (2011)
prove that exact sampling from the output distribution of an
``n``-photon BosonSampling experiment is ``#P``-hard via the matrix
permanent. The Singh framework does **not** change this — it only buys
us a structured CPU pipeline for the *amplitudes*. The permanent
itself is computed here with Ryser's classical ``O(n · 2ⁿ)`` algorithm.

References
----------
- Ryser, H. J. (1963). *Combinatorial Mathematics*, Carus Mathematical
  Monographs No. 14, MAA. (The ``O(n · 2ⁿ)`` permanent algorithm.)
- Scheel, S. (2004). "Permanents in linear optical networks."
  arXiv:quant-ph/0406127.
- Aaronson, S., Arkhipov, A. (2011). "The Computational Complexity of
  Linear Optics." Theory of Computing **9**(4), Proposition 4.1.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache, reduce
from math import factorial

import numpy as np
from numpy.typing import NDArray

from hqp.constants import ENERGY_TOL


# ----------------------------------------------------------------------------- #
# Fock basis enumeration                                                        #
# ----------------------------------------------------------------------------- #


@lru_cache(maxsize=None)
def _fock_basis(M: int, N: int) -> tuple[tuple[int, ...], ...]:
    """All ``M``-tuples of non-negative ints summing to ``N``, in lex order.

    Cached. ``M ≥ 1``, ``N ≥ 0``.
    """
    if M < 1:
        raise ValueError(f"_fock_basis requires M >= 1; got M={M}")
    if N < 0:
        raise ValueError(f"_fock_basis requires N >= 0; got N={N}")
    if M == 1:
        return ((N,),)
    out: list[tuple[int, ...]] = []
    for k in range(N + 1):
        for rest in _fock_basis(M - 1, N - k):
            out.append((k,) + rest)
    return tuple(out)


def fock_dim(M: int, N: int) -> int:
    """Dimension of the ``M``-mode ``N``-photon bosonic Fock space.

    ``dim = C(M + N − 1, N)`` (stars-and-bars).
    """
    if M < 1:
        raise ValueError(f"fock_dim requires M >= 1; got M={M}")
    if N < 0:
        raise ValueError(f"fock_dim requires N >= 0; got N={N}")
    return _binomial(M + N - 1, N)


def _binomial(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    k = min(k, n - k)
    val = 1
    for i in range(k):
        val = val * (n - i) // (i + 1)
    return val


def _factorial_prod(occ: tuple[int, ...]) -> int:
    """``∏ n_i!`` for an occupation tuple."""
    return reduce(lambda a, b: a * b, (factorial(int(ni)) for ni in occ), 1)


# ----------------------------------------------------------------------------- #
# Permanent (Ryser)                                                             #
# ----------------------------------------------------------------------------- #


def permanent(A: NDArray[np.complex128]) -> complex:
    """Permanent of an ``n × n`` complex matrix via Ryser's formula.

    Implements ``perm(A) = (−1)ⁿ · Σ_{S ⊆ [n]} (−1)^{|S|} · ∏_i (Σ_{j ∈ S} A_{ij})``,
    summing over all ``2ⁿ`` subsets ``S`` of column indices. Empty matrix
    convention: ``perm`` of the ``0 × 0`` matrix returns ``1``
    (Aaronson–Arkhipov 2011 §3.1).

    Complexity: ``O(n · 2ⁿ)``. Practical for ``n ≤ 25`` or so.
    """
    A = np.asarray(A, dtype=np.complex128)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"permanent requires a square matrix; got shape {A.shape}")
    n = A.shape[0]
    if n == 0:
        return 1.0 + 0.0j
    total = 0.0 + 0.0j
    n_minus = (-1) ** n
    for s in range(1, 1 << n):
        row_sum = np.zeros(n, dtype=np.complex128)
        bits_set = 0
        ss = s
        while ss:
            i = (ss & -ss).bit_length() - 1
            row_sum += A[:, i]
            bits_set += 1
            ss &= ss - 1
        prod = np.prod(row_sum)
        total += ((-1) ** bits_set) * prod
    return complex(n_minus * total)


# ----------------------------------------------------------------------------- #
# Photon submatrix (Aaronson–Arkhipov Prop. 4.1)                                #
# ----------------------------------------------------------------------------- #


def _photon_submatrix(
    U: NDArray[np.complex128],
    n_in: tuple[int, ...],
    m_out: tuple[int, ...],
) -> NDArray[np.complex128]:
    """Build the ``n × n`` submatrix used by ``⟨m | U | n⟩`` (Aaronson–Arkhipov).

    Repeats column ``i`` of ``U`` exactly ``n_in[i]`` times and row ``j``
    exactly ``m_out[j]`` times. ``n = sum(n_in) = sum(m_out)`` is the
    photon number.
    """
    if sum(n_in) != sum(m_out):
        raise ValueError(
            f"photon-number mismatch: sum(n_in)={sum(n_in)}, sum(m_out)={sum(m_out)}"
        )
    cols: list[int] = []
    for i, ni in enumerate(n_in):
        cols.extend([i] * int(ni))
    rows: list[int] = []
    for j, mj in enumerate(m_out):
        rows.extend([j] * int(mj))
    if not rows:
        return np.empty((0, 0), dtype=np.complex128)
    return U[np.ix_(rows, cols)]


# ----------------------------------------------------------------------------- #
# FockState                                                                     #
# ----------------------------------------------------------------------------- #


@dataclass
class FockState:
    """Pure bosonic Fock state at fixed total photon number ``N``.

    Attributes
    ----------
    M : int
        Number of optical modes (``M ≥ 1``).
    N : int
        Total photon number (``N ≥ 0``); conserved under any passive-optical
        unitary.
    amplitudes : ndarray, shape ``(D,)``, dtype complex128
        Coefficients in the canonical lex-ordered basis returned by
        :func:`_fock_basis`. ``D = C(M + N − 1, N)``.
    """

    M: int
    N: int
    amplitudes: NDArray[np.complex128]

    def __post_init__(self) -> None:
        if self.M < 1:
            raise ValueError(f"FockState requires M >= 1; got M={self.M}")
        if self.N < 0:
            raise ValueError(f"FockState requires N >= 0; got N={self.N}")
        amp = np.asarray(self.amplitudes)
        D = fock_dim(self.M, self.N)
        if amp.ndim != 1 or amp.size != D:
            raise ValueError(
                f"amplitudes must be 1-D of length {D}; got shape {amp.shape}"
            )
        if amp.dtype != np.complex128:
            amp = amp.astype(np.complex128, copy=True)
        self.amplitudes = amp

    # Factories ---------------------------------------------------------------- #

    @classmethod
    def vacuum(cls, M: int) -> "FockState":
        """The ``M``-mode bosonic vacuum ``|0, …, 0⟩``."""
        return cls(M=M, N=0, amplitudes=np.array([1.0 + 0.0j], dtype=np.complex128))

    @classmethod
    def basis_state(cls, M: int, occupations: Sequence[int]) -> "FockState":
        """The pure occupation-number basis state ``|n_1, …, n_M⟩``.

        ``len(occupations) == M`` and ``all(n_i >= 0)``.
        """
        n = tuple(int(x) for x in occupations)
        if len(n) != M:
            raise ValueError(f"need M={M} occupations; got {len(n)}")
        if any(ni < 0 for ni in n):
            raise ValueError(f"occupations must be non-negative; got {n}")
        N = sum(n)
        basis = _fock_basis(M, N)
        amp = np.zeros(len(basis), dtype=np.complex128)
        amp[basis.index(n)] = 1.0
        return cls(M=M, N=N, amplitudes=amp)

    # Properties --------------------------------------------------------------- #

    @property
    def basis(self) -> tuple[tuple[int, ...], ...]:
        """Canonical lex-ordered basis (cached at module level)."""
        return _fock_basis(self.M, self.N)

    @property
    def dim(self) -> int:
        """Number of basis states: ``C(M + N − 1, N)``."""
        return int(self.amplitudes.size)

    @property
    def norm(self) -> float:
        """Euclidean norm ``√(Σ |c|²)``."""
        return float(np.linalg.norm(self.amplitudes))

    def probabilities(self) -> NDArray[np.float64]:
        """Born-rule probabilities ``|c_i|²`` per basis state."""
        return np.abs(self.amplitudes) ** 2

    def amplitude(self, occupations: Sequence[int]) -> complex:
        """Amplitude on a specific occupation tuple, or ``0`` if not in this ``N``-sector."""
        n = tuple(int(x) for x in occupations)
        if len(n) != self.M or any(ni < 0 for ni in n) or sum(n) != self.N:
            return 0.0 + 0.0j
        return complex(self.amplitudes[self.basis.index(n)])

    # Comparison --------------------------------------------------------------- #

    def isclose(self, other: "FockState", *, atol: float = ENERGY_TOL) -> bool:
        """Numerical equivalence to ``atol``."""
        if not isinstance(other, FockState):
            return NotImplemented  # type: ignore[return-value]
        return (
            self.M == other.M
            and self.N == other.N
            and bool(np.allclose(self.amplitudes, other.amplitudes, atol=atol, rtol=0))
        )

    def __repr__(self) -> str:
        return (
            f"FockState(M={self.M}, N={self.N}, dim={self.dim}, "
            f"‖·‖={self.norm:.4f})"
        )


# ----------------------------------------------------------------------------- #
# apply_unitary — passive-optical pushforward                                   #
# ----------------------------------------------------------------------------- #


def apply_unitary(U: NDArray[np.complex128], state: FockState) -> FockState:
    """Push a passive-optical ``M × M`` unitary ``U`` onto a Fock state.

    Implements the standard formula

    .. math::
        \\langle m | U | n \\rangle =
        \\frac{\\operatorname{perm}(U_{m,n})}
              {\\sqrt{\\prod_j m_j! \\prod_i n_i!}},

    where ``U_{m,n}`` repeats column ``i`` of ``U`` exactly ``n_i`` times and
    row ``j`` exactly ``m_j`` times (Aaronson–Arkhipov 2011 Prop. 4.1).
    Photon number is conserved: the output state has the same ``N`` as the
    input.

    Complexity: ``O(D² · n · 2ⁿ)`` where ``D = C(M + N − 1, N)`` and
    ``n = N``. Acceptable for the small Phase-3 cases (HOM at ``M = N = 2``,
    test cases at ``M = 3, N = 2``); Phase 5 will introduce a sampling
    routine that does not enumerate the full output basis.
    """
    U = np.asarray(U, dtype=np.complex128)
    if U.ndim != 2 or U.shape[0] != U.shape[1]:
        raise ValueError(f"apply_unitary requires square U; got shape {U.shape}")
    if U.shape[0] != state.M:
        raise ValueError(
            f"U has shape {U.shape}, but state has M={state.M}"
        )

    M = state.M
    N = state.N
    basis = _fock_basis(M, N)
    D = len(basis)
    sqrt_fact = np.array(
        [np.sqrt(_factorial_prod(b)) for b in basis], dtype=np.float64
    )

    out_amp = np.zeros(D, dtype=np.complex128)
    for j, m_out in enumerate(basis):
        amp = 0.0 + 0.0j
        for i, n_in in enumerate(basis):
            c = state.amplitudes[i]
            if c == 0:
                continue
            sub = _photon_submatrix(U, n_in, m_out)
            amp += c * permanent(sub) / sqrt_fact[i]
        out_amp[j] = amp / sqrt_fact[j]

    return FockState(M=M, N=N, amplitudes=out_amp)


# ----------------------------------------------------------------------------- #
# Creation / annihilation operators                                             #
# ----------------------------------------------------------------------------- #


def creation_op(M: int, N: int, mode_idx: int) -> NDArray[np.complex128]:
    """Dense matrix for ``a†_{mode_idx}``: maps ``F^N`` to ``F^{N+1}``.

    Acts as ``a†_i |..., n_i, ...⟩ = √(n_i + 1) |..., n_i + 1, ...⟩``.
    Returns a ``(D_{N+1} × D_N)`` complex matrix.
    """
    if M < 1:
        raise ValueError(f"creation_op requires M >= 1; got M={M}")
    if N < 0:
        raise ValueError(f"creation_op requires N >= 0; got N={N}")
    if not 0 <= mode_idx < M:
        raise ValueError(f"mode_idx out of [0, {M}); got {mode_idx}")
    basis_in = _fock_basis(M, N)
    basis_out = _fock_basis(M, N + 1)
    out_to_idx = {b: i for i, b in enumerate(basis_out)}
    A = np.zeros((len(basis_out), len(basis_in)), dtype=np.complex128)
    for i_in, n in enumerate(basis_in):
        n_new = list(n)
        n_new[mode_idx] += 1
        i_out = out_to_idx[tuple(n_new)]
        A[i_out, i_in] = np.sqrt(n[mode_idx] + 1)
    return A


def annihilation_op(M: int, N: int, mode_idx: int) -> NDArray[np.complex128]:
    """Dense matrix for ``a_{mode_idx}``: maps ``F^N`` to ``F^{N-1}``.

    Acts as ``a_i |..., n_i, ...⟩ = √n_i |..., n_i − 1, ...⟩`` for
    ``n_i ≥ 1`` and zero on the rest. Returns a ``(D_{N−1} × D_N)``
    complex matrix. Requires ``N ≥ 1`` — annihilation on the vacuum is the
    zero map and is undefined as a matrix between proper Fock spaces.
    """
    if M < 1:
        raise ValueError(f"annihilation_op requires M >= 1; got M={M}")
    if N < 1:
        raise ValueError(
            f"annihilation_op requires N >= 1; vacuum annihilation is zero"
        )
    if not 0 <= mode_idx < M:
        raise ValueError(f"mode_idx out of [0, {M}); got {mode_idx}")
    basis_in = _fock_basis(M, N)
    basis_out = _fock_basis(M, N - 1)
    out_to_idx = {b: i for i, b in enumerate(basis_out)}
    A = np.zeros((len(basis_out), len(basis_in)), dtype=np.complex128)
    for i_in, n in enumerate(basis_in):
        if n[mode_idx] == 0:
            continue
        n_new = list(n)
        n_new[mode_idx] -= 1
        i_out = out_to_idx[tuple(n_new)]
        A[i_out, i_in] = np.sqrt(n[mode_idx])
    return A


__all__ = [
    "FockState",
    "fock_dim",
    "permanent",
    "apply_unitary",
    "creation_op",
    "annihilation_op",
]
