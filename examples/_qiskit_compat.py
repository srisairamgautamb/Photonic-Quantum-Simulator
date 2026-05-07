"""Bit-ordering reconciliation between ``hqp`` and Qiskit.

Convention difference
---------------------
- **hqp.simulator.PhotonicCircuit:** qubit ``0`` is the
  *most-significant* bit of the computational-basis index ``k``
  (matches :func:`hqp.algorithms.vqe_heisenberg.cnot_lifted`). So
  ``|q_0 q_1 q_2⟩`` is read left-to-right as ``q_0`` then ``q_1``
  then ``q_2``.
- **Qiskit:** qubit ``0`` is the *least-significant* bit. The
  output bitstring ``"q_2 q_1 q_0"`` from ``get_counts`` is
  reversed relative to hqp.

The helpers here translate between the two so that examples can do
genuine side-by-side comparisons.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable

import numpy as np


def hqp_state_to_qiskit_order(amp_hqp: np.ndarray, n_qubits: int) -> np.ndarray:
    """Reorder an hqp-MSB amplitude vector into Qiskit-LSB order.

    Element ``k`` in the input corresponds to bits read MSB-first:
    ``bit_q = (k >> (n - 1 - q)) & 1``. Element ``k'`` in the output
    corresponds to bits read LSB-first:
    ``bit_q = (k' >> q) & 1``. The mapping is bit-reversal of
    the index.
    """
    out = np.empty_like(amp_hqp)
    for k in range(1 << n_qubits):
        # Reverse the bit pattern of k
        k_rev = 0
        for q in range(n_qubits):
            bit = (k >> (n_qubits - 1 - q)) & 1
            k_rev |= bit << q
        out[k_rev] = amp_hqp[k]
    return out


def hqp_counts_to_qiskit_strings(
    counts: dict[tuple[int, ...], int]
) -> dict[str, int]:
    """Convert hqp ``{(q0, q1, …): n}`` counts to Qiskit ``{'q_{n-1}…q_1 q_0': n}``."""
    out: Counter[str] = Counter()
    for tup, count in counts.items():
        s = "".join(str(b) for b in reversed(tup))
        out[s] += count
    return dict(out)


def qiskit_counts_to_hqp(counts: dict[str, int], n_qubits: int) -> dict[tuple[int, ...], int]:
    """Convert Qiskit ``{'q_{n-1}…q_1 q_0': n}`` counts to hqp ``{(q0, q1, …): n}``."""
    out: Counter[tuple[int, ...]] = Counter()
    for s, count in counts.items():
        # Strip whitespace/grouping just in case.
        s_clean = "".join(c for c in s if c in "01")
        if len(s_clean) != n_qubits:
            raise ValueError(
                f"qiskit bitstring {s!r} has length {len(s_clean)} != n_qubits={n_qubits}"
            )
        # qiskit MSB → LSB ordering: leftmost char is qubit n-1, rightmost is qubit 0.
        # hqp tuple ordering: (q0, q1, …, q_{n-1}).
        bits = tuple(int(s_clean[n_qubits - 1 - q]) for q in range(n_qubits))
        out[bits] += count
    return dict(out)


def chi_square_counts_match(
    counts_a: dict, counts_b: dict, *, n_shots: int, p_value_min: float = 0.001
) -> tuple[bool, float]:
    """Chi-square goodness-of-fit between two count dicts (same key set).

    Returns ``(matched, p_value)``. ``matched = True`` iff the empirical
    distributions are statistically consistent at the requested
    p-value floor.
    """
    from scipy.stats import chisquare

    keys = sorted(set(counts_a) | set(counts_b))
    a = np.array([counts_a.get(k, 0) for k in keys], dtype=np.float64)
    b = np.array([counts_b.get(k, 0) for k in keys], dtype=np.float64)
    # Treat one as observed, the other as the expected distribution (rescaled).
    if b.sum() == 0:
        return False, 0.0
    expected = b / b.sum() * a.sum()
    mask = expected >= 5.0
    if mask.sum() < 2:
        # Too few bins for a meaningful chi-square — fall through to L1
        l1 = float(np.sum(np.abs(a - b)) / a.sum())
        return l1 < 0.05, 1.0 if l1 < 0.05 else 0.0
    chi2, p = chisquare(f_obs=a[mask], f_exp=expected[mask])
    return p > p_value_min, float(p)


__all__ = [
    "hqp_state_to_qiskit_order",
    "hqp_counts_to_qiskit_strings",
    "qiskit_counts_to_hqp",
    "chi_square_counts_match",
]
