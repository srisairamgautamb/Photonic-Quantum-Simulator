"""Example 2 — GHZ state on hqp vs. Qiskit, side-by-side.

Same logical circuit (5-qubit GHZ)::

    q0: ─H─●─●─●─●─
    q1: ───⊕─│─│─│─
    q2: ─────⊕─│─│─
    q3: ───────⊕─│─
    q4: ─────────⊕─

Run::

    PYTHONPATH=src python examples/02_ghz_qiskit_vs_hqp.py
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

N_QUBITS = 5
N_SHOTS = 5_000
SEED = 0xBEEF


def main() -> int:
    print("=" * 72)
    print(f"Example 2 — GHZ state on {N_QUBITS} qubits, hqp vs Qiskit")
    print("=" * 72)

    # ── hqp ───────────────────────────────────────────────────────────── #
    t0 = time.perf_counter()
    qc_hqp = hqp.PhotonicCircuit(n_qubits=N_QUBITS)
    qc_hqp.ghz()
    psi_hqp = qc_hqp.statevector()
    counts_hqp = qc_hqp.run(shots=N_SHOTS, seed=SEED)
    dt_hqp = time.perf_counter() - t0

    # ── Qiskit ────────────────────────────────────────────────────────── #
    t0 = time.perf_counter()
    qc_qk = QuantumCircuit(N_QUBITS, N_QUBITS)
    qc_qk.h(0)
    for q in range(1, N_QUBITS):
        qc_qk.cx(0, q)
    psi_qk = Statevector(qc_qk).data
    qc_qk_meas = qc_qk.copy()
    qc_qk_meas.measure(range(N_QUBITS), range(N_QUBITS))
    res = BasicSimulator().run(qc_qk_meas, shots=N_SHOTS, seed_simulator=SEED).result()
    counts_qk_str = res.get_counts()
    dt_qk = time.perf_counter() - t0

    # ── Reconcile and compare ─────────────────────────────────────────── #
    psi_hqp_in_qk_order = hqp_state_to_qiskit_order(psi_hqp, n_qubits=N_QUBITS)
    counts_qk = qiskit_counts_to_hqp(counts_qk_str, n_qubits=N_QUBITS)

    print(f"\n  hqp wall time    : {dt_hqp * 1000:.2f} ms")
    print(f"  qiskit wall time : {dt_qk * 1000:.2f} ms")
    print(f"  hqp counts       : {dict(sorted(counts_hqp.items(), key=lambda x: -x[1]))}")
    print(f"  qiskit counts    : {dict(sorted(counts_qk.items(), key=lambda x: -x[1]))}")

    sv_diff = float(np.max(np.abs(psi_hqp_in_qk_order - psi_qk)))
    matched, p_value = chi_square_counts_match(
        counts_hqp, counts_qk, n_shots=N_SHOTS, p_value_min=0.001
    )
    print(f"\n  Statevector ‖hqp − qiskit‖_∞ = {sv_diff:.3e}")
    print(f"  Counts chi-square p-value    = {p_value:.4f}  (matched: {matched})")

    if sv_diff > 1e-10:
        print("  FAIL: statevectors disagree above 1e-10")
        return 1
    if not matched:
        print("  FAIL: count distributions disagree at p < 0.001")
        return 1
    # Also: GHZ should produce only |0...0⟩ and |1...1⟩
    expected_keys = {(0,) * N_QUBITS, (1,) * N_QUBITS}
    if set(k for k, v in counts_hqp.items() if v > 0) - expected_keys:
        print("  FAIL: hqp produced non-GHZ outcomes")
        return 1
    print(f"\n  ✓ Both produce {N_QUBITS}-qubit GHZ.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
