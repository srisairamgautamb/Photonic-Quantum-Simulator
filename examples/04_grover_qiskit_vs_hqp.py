"""Example 4 — Grover search on hqp vs. Qiskit, side-by-side.

Search a 3-qubit database (8 entries) for the marked item ``|101⟩``
using one Grover iteration::

    H⊗3 → Oracle (mark target) → Diffuser (about uniform mean) → measure.

After one iteration with one marked item out of ``N = 8``, the
probability of measuring the marked item is

    P(target) = sin²(3 · arcsin(1/√8)) ≈ 0.7813.

Run::

    PYTHONPATH=src python examples/04_grover_qiskit_vs_hqp.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _qiskit_compat import (  # noqa: E402
    chi_square_counts_match,
    hqp_state_to_qiskit_order,
    qiskit_counts_to_hqp,
)

import hqp  # noqa: E402

try:
    from qiskit import QuantumCircuit
    from qiskit.providers.basic_provider import BasicSimulator
    from qiskit.quantum_info import Statevector
except ImportError as exc:
    raise SystemExit(
        "This example requires Qiskit. Install with `pip install qiskit`."
    ) from exc

N_QUBITS = 3
N_SHOTS = 8_000
SEED = 0xFEED
TARGET_BITS = (1, 0, 1)  # mark |q0=1, q1=0, q2=1⟩


# ----------------------------------------------------------------------------- #
# Sub-circuit builders                                                          #
# ----------------------------------------------------------------------------- #


def _ccz_qiskit(qc: QuantumCircuit, q0: int, q1: int, q2: int) -> None:
    """Three-qubit phase ``CCZ`` via H + CCX standard decomposition.

    ``CCZ |q_0, q_1, q_2⟩ = (-1)^{q_0 q_1 q_2} |q_0, q_1, q_2⟩``.
    """
    qc.h(q2)
    qc.ccx(q0, q1, q2)
    qc.h(q2)


def _ccz_hqp(qc: hqp.PhotonicCircuit, q0: int, q1: int, q2: int) -> None:
    """``CCZ`` decomposed to single-qubit gates and CXs (Nielsen & Chuang Fig. 4.9)."""
    # T-gate-free CCZ (uses RZ(θ) with θ = π/2 = S, and θ = π/4 = T):
    # CCZ = T_a T_b T_c · CX_{ab} · T†_b · CX_{ab} · CX_{bc} · T†_c · CX_{ac} · T_c · CX_{bc}
    # · T†_c · CX_{ac} · T_c
    # We use a simpler "H · Toffoli · H" approach by decomposing Toffoli into
    # the standard 6-CX network.
    qc.h(q2)
    _toffoli_hqp(qc, q0, q1, q2)
    qc.h(q2)


def _toffoli_hqp(qc: hqp.PhotonicCircuit, q0: int, q1: int, q2: int) -> None:
    """Toffoli (CCX) on hqp, standard 6-CX + 7-T decomposition (Nielsen-Chuang Fig. 4.9).

    Qiskit's ``ccx`` synthesises the same gate from this circuit; using
    the same decomposition here lets the simulators agree on the
    statevector to within global phase.
    """
    pi_4 = float(np.pi / 4.0)
    qc.h(q2)
    qc.cnot(q1, q2)
    qc.rz(q2, -pi_4)
    qc.cnot(q0, q2)
    qc.rz(q2, +pi_4)
    qc.cnot(q1, q2)
    qc.rz(q2, -pi_4)
    qc.cnot(q0, q2)
    qc.rz(q1, +pi_4)
    qc.rz(q2, +pi_4)
    qc.cnot(q0, q1)
    qc.h(q2)
    qc.rz(q0, +pi_4)
    qc.rz(q1, -pi_4)
    qc.cnot(q0, q1)


def _grover_oracle_qiskit(qc: QuantumCircuit) -> None:
    """Oracle that flips the phase of ``|TARGET_BITS⟩``."""
    # X-sandwich the bits that should be 0
    for q, b in enumerate(TARGET_BITS):
        if b == 0:
            qc.x(q)
    _ccz_qiskit(qc, 0, 1, 2)
    for q, b in enumerate(TARGET_BITS):
        if b == 0:
            qc.x(q)


def _grover_oracle_hqp(qc: hqp.PhotonicCircuit) -> None:
    for q, b in enumerate(TARGET_BITS):
        if b == 0:
            qc.x(q)
    _ccz_hqp(qc, 0, 1, 2)
    for q, b in enumerate(TARGET_BITS):
        if b == 0:
            qc.x(q)


def _grover_diffuser_qiskit(qc: QuantumCircuit) -> None:
    """``2 |s⟩⟨s| − I`` with ``|s⟩ = H⊗H⊗H |0⟩``."""
    for q in range(N_QUBITS):
        qc.h(q)
    for q in range(N_QUBITS):
        qc.x(q)
    _ccz_qiskit(qc, 0, 1, 2)
    for q in range(N_QUBITS):
        qc.x(q)
    for q in range(N_QUBITS):
        qc.h(q)


def _grover_diffuser_hqp(qc: hqp.PhotonicCircuit) -> None:
    for q in range(N_QUBITS):
        qc.h(q)
    for q in range(N_QUBITS):
        qc.x(q)
    _ccz_hqp(qc, 0, 1, 2)
    for q in range(N_QUBITS):
        qc.x(q)
    for q in range(N_QUBITS):
        qc.h(q)


# ----------------------------------------------------------------------------- #
# Driver                                                                        #
# ----------------------------------------------------------------------------- #


def main() -> int:
    print("=" * 72)
    print(f"Example 4 — Grover search (3 qubits, target = |{''.join(map(str, TARGET_BITS))}⟩)")
    print("=" * 72)

    # ── hqp ───────────────────────────────────────────────────────────── #
    t0 = time.perf_counter()
    qc_hqp = hqp.PhotonicCircuit(n_qubits=N_QUBITS)
    for q in range(N_QUBITS):
        qc_hqp.h(q)  # initial superposition
    _grover_oracle_hqp(qc_hqp)
    _grover_diffuser_hqp(qc_hqp)
    psi_hqp = qc_hqp.statevector()
    counts_hqp = qc_hqp.run(shots=N_SHOTS, seed=SEED)
    dt_hqp = time.perf_counter() - t0

    # ── Qiskit ────────────────────────────────────────────────────────── #
    t0 = time.perf_counter()
    qc_qk = QuantumCircuit(N_QUBITS, N_QUBITS)
    for q in range(N_QUBITS):
        qc_qk.h(q)
    _grover_oracle_qiskit(qc_qk)
    _grover_diffuser_qiskit(qc_qk)
    psi_qk = Statevector(qc_qk).data
    qc_qk_meas = qc_qk.copy()
    qc_qk_meas.measure(range(N_QUBITS), range(N_QUBITS))
    res = BasicSimulator().run(qc_qk_meas, shots=N_SHOTS, seed_simulator=SEED).result()
    counts_qk_str = res.get_counts()
    dt_qk = time.perf_counter() - t0

    # ── Reconcile ─────────────────────────────────────────────────────── #
    psi_hqp_in_qk_order = hqp_state_to_qiskit_order(psi_hqp, n_qubits=N_QUBITS)
    counts_qk = qiskit_counts_to_hqp(counts_qk_str, n_qubits=N_QUBITS)

    probs_hqp = np.abs(psi_hqp_in_qk_order) ** 2
    probs_qk = np.abs(psi_qk) ** 2
    prob_diff = float(np.max(np.abs(probs_hqp - probs_qk)))
    matched, p_value = chi_square_counts_match(
        counts_hqp, counts_qk, n_shots=N_SHOTS, p_value_min=0.001
    )

    # Theoretical Grover-1-iteration probability
    p_target_theory = (np.sin(3 * np.arcsin(1.0 / np.sqrt(8))) ** 2)

    p_target_hqp = counts_hqp.get(TARGET_BITS, 0) / N_SHOTS
    p_target_qk = counts_qk.get(TARGET_BITS, 0) / N_SHOTS

    print(f"\n  hqp wall time                  : {dt_hqp * 1000:.2f} ms")
    print(f"  qiskit wall time               : {dt_qk * 1000:.2f} ms")
    print(f"  P(target) theory               : {p_target_theory:.4f}")
    print(f"  P(target) hqp empirical        : {p_target_hqp:.4f}")
    print(f"  P(target) qiskit empirical     : {p_target_qk:.4f}")
    print(f"  Probability ‖|hqp|² − |qk|²‖_∞ : {prob_diff:.3e}")
    print(f"  Counts chi-square p-value      : {p_value:.4f}  (matched: {matched})")

    print("\n  hqp counts:")
    for k in sorted(counts_hqp):
        marker = "  ← TARGET" if k == TARGET_BITS else ""
        print(f"    |{''.join(map(str, k))}⟩  {counts_hqp[k]}{marker}")

    if prob_diff > 1e-10:
        print("  FAIL: probabilities disagree above 1e-10")
        return 1
    if not matched:
        print("  FAIL: count distributions disagree at p < 0.001")
        return 1
    if abs(p_target_hqp - p_target_theory) > 0.05:
        print(f"  FAIL: hqp P(target) {p_target_hqp:.4f} too far from theory {p_target_theory:.4f}")
        return 1
    print("\n  ✓ Both simulators reproduce the Grover amplification.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
