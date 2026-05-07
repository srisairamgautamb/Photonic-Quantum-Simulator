"""``hqp.optics.gates`` — Phase-2 LOQC gates and Reck decomposition.

A :class:`Gate` is anything that exposes an ``M × M`` complex unitary matrix
and acts on a :class:`~hqp.optics.modes.MultiMode` by left-multiplying its
``Z`` array (the spatial-mode dimension). Three concrete gates are shipped:

- :class:`PhaseShifter` — single-mode ``e^{i φ}``.
- :class:`BeamSplitter` — Reck/Clements ``T_{p,q}(θ, φ)`` two-mode unitary.
- :class:`MZI` — Mach–Zehnder ``= BS₅₀ · PS · BS₅₀ · PS``; equals the
  :class:`BeamSplitter` ``T`` element up to a global phase (an unobservable).

Plus :func:`reck_decomposition`: factor any ``M × M`` unitary into a
lower-triangular array of :class:`BeamSplitter` gates and a diagonal phase
vector, after Reck *et al.* 1994.

Convention
----------
The two-mode block used here (Reck/Clements ``T``) is

.. math::

    T_{p,q}(\\theta, \\varphi) =
    \\begin{pmatrix}
        e^{i\\varphi} \\cos\\theta & -e^{i\\varphi} \\sin\\theta \\\\
        \\sin\\theta              & \\cos\\theta
    \\end{pmatrix}

embedded in an ``M × M`` identity at rows/columns ``(p, q)``. With this
choice ``T† · U`` zeros ``U[q, k]`` against the anchor ``U[p, k]`` for any
*complex* anchor: pick ``φ = -arg(U[q,k] / U[p,k])`` and
``θ = arctan(|U[q,k]| / |U[p,k]|)``. This is the parametrization used by
:func:`reck_decomposition` to triangularise ``U`` from the bottom up,
column by column.

References
----------
- Reck, M., Zeilinger, A., Bernstein, H. J., Bertani, P. (1994).
  *Experimental realisation of any discrete unitary operator*.
  Phys. Rev. Lett. **73**, 58.
- Clements, W. R., Humphreys, P. C., Metcalf, B. J., Kolthammer, W. S.,
  Walmsley, I. A. (2016). *Optimal design for universal multiport
  interferometers*. Optica **3**, 1460.

Honesty
-------
There is no Singh-equation citation in this module: gate construction and
Reck factorisation are LOQC-side mathematics that sits **above** the Singh
math engine. The bridge from "Singh real-orthogonal block" to "passive-optical
unitary" is described in :mod:`hqp.optics.modes` and :doc:`docs/bridge`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from hqp.constants import UNITARITY_TOL
from hqp.optics.modes import MultiMode

#: Magnitude below which a matrix entry is treated as already-zero during the
#: Reck nulling loop. Smaller than the elimination tolerance ``UNITARITY_TOL``
#: so that we never short-circuit a needed rotation.
_REC_ZERO_PIVOT: Final[float] = 1e-15


# ----------------------------------------------------------------------------- #
# Gate abstract base                                                            #
# ----------------------------------------------------------------------------- #


class Gate(ABC):
    """Abstract ``M``-mode passive-optical gate.

    Concrete subclasses must implement :py:meth:`matrix` returning the
    ``M × M`` ``complex128`` unitary that this gate enacts on the spatial
    mode dimension of a :class:`MultiMode`.
    """

    M: int

    @abstractmethod
    def matrix(self) -> NDArray[np.complex128]:  # pragma: no cover - abstract
        """Return the ``M × M`` unitary matrix of this gate."""

    def apply(self, mm: MultiMode) -> MultiMode:
        """Left-multiply ``mm.Z`` by ``self.matrix()`` and return the result."""
        if mm.M != self.M:
            raise ValueError(
                f"gate acts on M={self.M} modes, MultiMode has M={mm.M}"
            )
        U = self.matrix()
        return MultiMode(Z=U @ mm.Z, fs=mm.fs)

    def is_unitary(self, atol: float = UNITARITY_TOL) -> bool:
        """``True`` iff ``‖U†U − I‖_∞ < atol`` (default :data:`UNITARITY_TOL`)."""
        U = self.matrix()
        return bool(
            np.allclose(U.conj().T @ U, np.eye(U.shape[0]), atol=atol, rtol=0)
        )


# ----------------------------------------------------------------------------- #
# PhaseShifter                                                                  #
# ----------------------------------------------------------------------------- #


@dataclass(eq=False, frozen=True)
class PhaseShifter(Gate):
    """Single-mode phase shifter ``e^{i φ}`` on mode ``mode_idx``.

    The matrix is the ``M × M`` identity with the diagonal entry at
    ``mode_idx`` replaced by ``e^{i φ}``. Equivalent to
    :py:meth:`PhotonMode.apply_phase` when applied to that mode in isolation.
    """

    mode_idx: int
    phi: float
    M: int

    def __post_init__(self) -> None:
        if self.M < 1:
            raise ValueError(f"PhaseShifter requires M >= 1; got M={self.M}")
        if not 0 <= self.mode_idx < self.M:
            raise ValueError(
                f"mode_idx {self.mode_idx} out of [0, {self.M})"
            )

    def matrix(self) -> NDArray[np.complex128]:
        U = np.eye(self.M, dtype=np.complex128)
        U[self.mode_idx, self.mode_idx] = np.exp(1j * float(self.phi))
        return U

    def __repr__(self) -> str:
        return (
            f"PhaseShifter(mode_idx={self.mode_idx}, "
            f"phi={self.phi:.6g}, M={self.M})"
        )


# ----------------------------------------------------------------------------- #
# BeamSplitter (Reck T element)                                                 #
# ----------------------------------------------------------------------------- #


@dataclass(eq=False, frozen=True)
class BeamSplitter(Gate):
    """Reck ``T_{p,q}(θ, φ)`` two-mode unitary embedded in ``M × M`` identity.

    On the ``(p, q)`` sub-block the matrix is

    .. code-block:: text

        [[ e^{iφ} cosθ , -e^{iφ} sinθ ],
         [    sinθ    ,     cosθ     ]]

    All other entries are taken from the identity. Requires ``p < q``.
    """

    p: int
    q: int
    theta: float
    phi: float
    M: int

    def __post_init__(self) -> None:
        if self.M < 2:
            raise ValueError(f"BeamSplitter requires M >= 2; got M={self.M}")
        if not 0 <= self.p < self.M:
            raise ValueError(f"p {self.p} out of [0, {self.M})")
        if not 0 <= self.q < self.M:
            raise ValueError(f"q {self.q} out of [0, {self.M})")
        if self.p >= self.q:
            raise ValueError(
                f"BeamSplitter requires p < q; got p={self.p}, q={self.q}"
            )

    def matrix(self) -> NDArray[np.complex128]:
        return _bs_matrix(self.M, self.p, self.q, self.theta, self.phi)

    def __repr__(self) -> str:
        return (
            f"BeamSplitter(p={self.p}, q={self.q}, "
            f"theta={self.theta:.6g}, phi={self.phi:.6g}, M={self.M})"
        )


def _bs_matrix(
    M: int, p: int, q: int, theta: float, phi: float
) -> NDArray[np.complex128]:
    """Build the embedded ``T_{p,q}(θ, φ)`` matrix without input-validation."""
    U = np.eye(M, dtype=np.complex128)
    c = np.cos(theta)
    s = np.sin(theta)
    eip = np.exp(1j * phi)
    U[p, p] = eip * c
    U[p, q] = -eip * s
    U[q, p] = s
    U[q, q] = c
    return U


# ----------------------------------------------------------------------------- #
# MZI (Mach–Zehnder) — physical realisation of a T element                      #
# ----------------------------------------------------------------------------- #


@dataclass(eq=False, frozen=True)
class MZI(Gate):
    """Mach–Zehnder = ``BS₅₀(p,q) · PS(p, 2θ) · BS₅₀(p,q) · PS(p, φ)``.

    The 50:50 beam splitter used internally is

    .. code-block:: text

        BS₅₀ = (1/√2) [[1,  i ],
                       [i,  1 ]]

    on the ``(p, q)`` sub-block. The closed-form composition is

    .. code-block:: text

        i e^{i θ} [[ e^{i φ} sin θ ,  cos θ  ],
                   [ e^{i φ} cos θ ,  -sin θ ]]

    on the ``(p, q)`` sub-block, identity elsewhere. This is *not* the same
    as :class:`BeamSplitter`'s ``T`` element — they are two different
    two-parameter unitary families. Both are valid LOQC gates; Phase 2's
    :func:`reck_decomposition` returns :class:`BeamSplitter` (the ``T``
    form) because the elimination algebra is cleaner. The :class:`MZI`
    class is exposed for users who want the explicit physical
    ``BS·PS·BS·PS`` sequence.
    """

    p: int
    q: int
    theta: float
    phi: float
    M: int

    def __post_init__(self) -> None:
        if self.M < 2:
            raise ValueError(f"MZI requires M >= 2; got M={self.M}")
        if not 0 <= self.p < self.M:
            raise ValueError(f"p {self.p} out of [0, {self.M})")
        if not 0 <= self.q < self.M:
            raise ValueError(f"q {self.q} out of [0, {self.M})")
        if self.p >= self.q:
            raise ValueError(f"MZI requires p < q; got p={self.p}, q={self.q}")

    def matrix(self) -> NDArray[np.complex128]:
        bs50 = _bs50_matrix(self.M, self.p, self.q)
        ps_inner = PhaseShifter(self.p, 2.0 * self.theta, self.M).matrix()
        ps_outer = PhaseShifter(self.p, self.phi, self.M).matrix()
        return bs50 @ ps_inner @ bs50 @ ps_outer

    def __repr__(self) -> str:
        return (
            f"MZI(p={self.p}, q={self.q}, "
            f"theta={self.theta:.6g}, phi={self.phi:.6g}, M={self.M})"
        )


def _bs50_matrix(M: int, p: int, q: int) -> NDArray[np.complex128]:
    """50:50 beam-splitter matrix on ``(p, q)`` embedded in ``M × M`` identity."""
    U = np.eye(M, dtype=np.complex128)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    U[p, p] = inv_sqrt2
    U[p, q] = 1j * inv_sqrt2
    U[q, p] = 1j * inv_sqrt2
    U[q, q] = inv_sqrt2
    return U


# ----------------------------------------------------------------------------- #
# Composition                                                                   #
# ----------------------------------------------------------------------------- #


def compose_gates(gates: Sequence[Gate], M: int) -> NDArray[np.complex128]:
    """Multiply each gate's matrix in order: ``out = G_0.matrix() @ G_1.matrix() @ …``.

    Useful for replaying a Reck factorisation: pass the returned
    ``BeamSplitter`` sequence and the diagonal phase to recover the original
    unitary (see :func:`reck_decomposition`).
    """
    if M < 1:
        raise ValueError(f"compose_gates requires M >= 1; got M={M}")
    U = np.eye(M, dtype=np.complex128)
    for g in gates:
        if g.M != M:
            raise ValueError(
                f"gate dimension mismatch: gate M={g.M}, expected M={M}"
            )
        U = U @ g.matrix()
    return U


# ----------------------------------------------------------------------------- #
# Reck decomposition                                                            #
# ----------------------------------------------------------------------------- #


def reck_decomposition(
    U: NDArray[np.complex128],
    *,
    atol_unitary: float = 1e-10,
) -> tuple[list[BeamSplitter], NDArray[np.complex128]]:
    """Reck triangular factorisation of an ``M × M`` unitary.

    Returns ``(gates, D)`` where ``gates`` is a list of
    :class:`BeamSplitter` instances and ``D`` is a length-``M`` complex
    vector with ``|D[i]| = 1``. Reconstruction:

    .. code-block:: python

        U_recon = compose_gates(gates, M) @ np.diag(D)
        assert np.allclose(U_recon, U, atol=1e-10)

    The number of beam splitters is exactly ``M (M − 1) / 2`` (one per
    below-diagonal entry of ``U``).

    Parameters
    ----------
    U : ndarray, shape (M, M), complex128
        The unitary to factor. ``M >= 2`` required.
    atol_unitary : float, default 1e-10
        Tolerance used by the input-validation unitarity check. The Reck
        algorithm itself is not iterative; this only guards against being
        called on a non-unitary input.
    """
    U = np.asarray(U)
    if U.ndim != 2 or U.shape[0] != U.shape[1]:
        raise ValueError(f"Reck requires a square matrix; got shape {U.shape}")
    M = U.shape[0]
    if M < 2:
        raise ValueError(f"Reck requires M >= 2; got M={M}")
    if not np.allclose(
        U.conj().T @ U, np.eye(M), atol=atol_unitary, rtol=0
    ):
        raise ValueError(
            f"Reck input is not unitary to atol={atol_unitary:g}"
        )

    R: NDArray[np.complex128] = U.astype(np.complex128, copy=True)
    gates: list[BeamSplitter] = []

    for k in range(M - 1):
        for i in range(M - 1, k, -1):
            p, q = i - 1, i
            a = R[p, k]
            b = R[q, k]
            if abs(b) < _REC_ZERO_PIVOT:
                continue
            theta = float(np.arctan2(abs(b), abs(a)))
            phi = -float(np.angle(b / a)) if abs(a) > _REC_ZERO_PIVOT else 0.0
            T = _bs_matrix(M, p, q, theta, phi)
            R = T.conj().T @ R
            gates.append(BeamSplitter(p=p, q=q, theta=theta, phi=phi, M=M))

    D: NDArray[np.complex128] = np.diag(R).astype(np.complex128, copy=True)
    return gates, D


__all__ = [
    "Gate",
    "PhaseShifter",
    "BeamSplitter",
    "MZI",
    "compose_gates",
    "reck_decomposition",
]
