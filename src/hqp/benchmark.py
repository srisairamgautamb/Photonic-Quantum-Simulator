"""``hqp.benchmark`` — photon-count → computational-power scaling.

Provides three measures of "calculating power" as the photon count
``n`` (and mode count ``M``) grow:

1. :func:`hilbert_dim` — the dimension of the ``n``-photon ``M``-mode
   bosonic Fock space, ``D = C(M + n − 1, n)``. This is the number of
   distinguishable configurations the simulator must track.
2. :func:`permanent_cost` — Ryser's ``O(n · 2ⁿ)`` permanent cost,
   the *per-amplitude* work required to evaluate one
   ``⟨m | U | n⟩`` matrix element.
3. :func:`equivalent_qubit_count` — ``log₂ D``, the number of qubits a
   gate-model simulator would need to represent the same Hilbert
   space. (For dual-rail encoded LOQC at one photon per qubit, this
   equals ``n_qubits``; for general ``M``-mode ``n``-photon
   BosonSampling it is *larger* — that is the source of the
   classical-hardness claim.)

Plus :func:`time_apply_unitary` — wall-clock time for a Phase-3
``apply_unitary`` call on a Haar-random ``M × M`` unitary with the
specified photon number, and :func:`scaling_table` which assembles
the four measures above for a list of ``(M, n)`` pairs.

These are *informational* utilities — they are not part of any
acceptance gate. The point is to make the photon-count → cost story
quantitative and reproducible.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import unitary_group

from hqp.optics.fock import FockState, apply_unitary, fock_dim


# ----------------------------------------------------------------------------- #
# Static measures                                                               #
# ----------------------------------------------------------------------------- #


def hilbert_dim(M: int, n: int) -> int:
    """Bosonic ``n``-photon ``M``-mode Fock-space dimension ``C(M + n − 1, n)``."""
    return fock_dim(M, n)


def permanent_cost(n: int) -> int:
    """Ryser's ``O(n · 2ⁿ)`` permanent-evaluation operation count.

    Returns ``n · 2ⁿ`` exactly. For ``n = 0`` returns ``0`` (the
    permanent of the empty matrix is the convention ``1``, which
    requires no computation).
    """
    if n < 0:
        raise ValueError(f"n must be >= 0; got {n}")
    if n == 0:
        return 0
    return n * (1 << n)


def equivalent_qubit_count(M: int, n: int) -> float:
    """``log₂(C(M + n − 1, n))`` — the qubit count needed to address the
    same Hilbert space as a 1-photon-per-mode ``M``-mode ``n``-photon
    bosonic system.
    """
    D = hilbert_dim(M, n)
    if D <= 1:
        return 0.0
    return float(np.log2(D))


def total_simulation_cost(M: int, n: int) -> int:
    """``D · n · 2ⁿ`` — total work to enumerate every output amplitude.

    This is the cost of one full :func:`hqp.optics.fock.apply_unitary`
    call with all-or-nothing input enumeration, i.e. the BosonSampling
    distribution :func:`hqp.algorithms.boson_sampling.boson_sampling_distribution`.
    """
    return hilbert_dim(M, n) * permanent_cost(n)


# ----------------------------------------------------------------------------- #
# Wall-clock benchmark                                                          #
# ----------------------------------------------------------------------------- #


def time_apply_unitary(
    M: int,
    n: int,
    *,
    n_repeat: int = 1,
    rng: np.random.Generator | None = None,
) -> float:
    """Median wall-clock seconds for one ``apply_unitary`` call.

    Builds a Haar-random ``M × M`` unitary and a Fock basis state
    ``|n, 0, …, 0⟩``, then times :func:`hqp.optics.fock.apply_unitary`
    for ``n_repeat`` runs and returns the median.
    """
    if M < 1 or n < 0:
        raise ValueError(f"M >= 1, n >= 0 required; got M={M}, n={n}")
    if rng is None:
        rng = np.random.default_rng()
    U = unitary_group.rvs(M, random_state=rng).astype(np.complex128)
    occ = [n] + [0] * (M - 1)
    state = FockState.basis_state(M=M, occupations=occ)
    times: list[float] = []
    for _ in range(max(1, int(n_repeat))):
        t0 = time.perf_counter()
        apply_unitary(U, state)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def time_permanent(
    n: int,
    *,
    n_repeat: int = 3,
    rng: np.random.Generator | None = None,
) -> float:
    """Median wall-clock seconds for one ``permanent`` call on an ``n × n`` complex matrix.

    The permanent is the dominant cost of every BosonSampling
    amplitude (one ``perm(U_{m,n}) / √(∏! ∏!)`` per output basis state)
    and scales as Ryser's ``O(n · 2ⁿ)``. Timing the unit cost lets us
    extend the scaling story to ``n`` ≈ 22 in seconds and ``n`` ≈ 25
    in minutes — well past the regime where a *full* output-PMF
    enumeration is feasible.

    Empty matrix (``n = 0``): conventional ``perm = 1`` returned in
    ``O(1)``; we still time it for completeness.
    """
    from hqp.optics.fock import permanent

    if n < 0:
        raise ValueError(f"n must be >= 0; got {n}")
    if rng is None:
        rng = np.random.default_rng()
    if n == 0:
        A = np.zeros((0, 0), dtype=np.complex128)
    else:
        A = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(
            np.complex128
        )
    times: list[float] = []
    for _ in range(max(1, int(n_repeat))):
        t0 = time.perf_counter()
        permanent(A)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


# ----------------------------------------------------------------------------- #
# Scaling table                                                                 #
# ----------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ScalingRow:
    """One row of :func:`scaling_table` output."""

    M: int
    n: int
    hilbert_dim: int
    permanent_cost: int
    equivalent_qubits: float
    total_cost: int
    wall_seconds: float | None = None

    def as_dict(self) -> dict[str, float | int | None]:
        return {
            "M": self.M,
            "n": self.n,
            "hilbert_dim": self.hilbert_dim,
            "permanent_cost": self.permanent_cost,
            "equivalent_qubits": self.equivalent_qubits,
            "total_cost": self.total_cost,
            "wall_seconds": self.wall_seconds,
        }


def scaling_table(
    pairs: Sequence[tuple[int, int]],
    *,
    measure_runtime: bool = False,
    rng: np.random.Generator | None = None,
) -> list[ScalingRow]:
    """Tabulate ``(M, n) → (D, perm cost, equivalent qubits, total cost, runtime)``.

    Parameters
    ----------
    pairs : sequence of ``(M, n)`` tuples
    measure_runtime : bool, default ``False``
        If ``True``, also call :func:`time_apply_unitary` for each
        pair and store the median wall time. Off by default because
        the wall-clock measurement adds substantial overhead.
    rng : numpy Generator, optional
    """
    if rng is None:
        rng = np.random.default_rng()
    rows: list[ScalingRow] = []
    for M, n in pairs:
        D = hilbert_dim(M, n)
        perm = permanent_cost(n)
        eqq = equivalent_qubit_count(M, n)
        tot = D * perm
        wt: float | None = None
        if measure_runtime:
            wt = time_apply_unitary(M, n, rng=rng)
        rows.append(
            ScalingRow(
                M=M,
                n=n,
                hilbert_dim=D,
                permanent_cost=perm,
                equivalent_qubits=eqq,
                total_cost=tot,
                wall_seconds=wt,
            )
        )
    return rows


def format_scaling_table(rows: Sequence[ScalingRow]) -> str:
    """Render a list of :class:`ScalingRow` as a fixed-width text table."""
    header = (
        f"{'M':>4} | {'n':>4} | {'D = dim':>14} | "
        f"{'Ryser n·2ⁿ':>14} | {'log₂ D':>8} | "
        f"{'D · n·2ⁿ':>16} | {'wall [s]':>10}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        wt = "—" if r.wall_seconds is None else f"{r.wall_seconds:.4e}"
        lines.append(
            f"{r.M:>4d} | {r.n:>4d} | {r.hilbert_dim:>14_d} | "
            f"{r.permanent_cost:>14_d} | {r.equivalent_qubits:>8.2f} | "
            f"{r.total_cost:>16_d} | {wt:>10}"
        )
    return "\n".join(lines)


__all__ = [
    "hilbert_dim",
    "permanent_cost",
    "equivalent_qubit_count",
    "total_simulation_cost",
    "time_apply_unitary",
    "time_permanent",
    "ScalingRow",
    "scaling_table",
    "format_scaling_table",
]
