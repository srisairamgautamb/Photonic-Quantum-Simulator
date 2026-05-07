"""Example 1 — Bell state on hqp vs. Qiskit, side-by-side.

Same logical circuit::

    q0: ─H─●─
    q1: ───⊕─

run on:

1. ``hqp.PhotonicCircuit``  — our CPU dual-rail-photonic backend.
2. ``qiskit.QuantumCircuit`` — IBM Qiskit's reference simulator.

We assert that:

- The two statevectors agree (after bit-order reconciliation) to
  ``< 1e-10`` per amplitude.
- The 5000-shot empirical count distributions agree by a chi-square
  goodness-of-fit at ``p > 0.001``.

Run::

    PYTHONPATH=src python examples/01_bell_qiskit_vs_hqp.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

# Ensure the examples helpers are importable.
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


N_SHOTS = 5_000
SEED = 0xCAFE


def main() -> int:
    print("=" * 72)
    print("Example 1 — Bell state, hqp vs Qiskit")
    print("=" * 72)

    # ── 1. hqp ─────────────────────────────────────────────────────────── #
    t0 = time.perf_counter()
    qc_hqp = hqp.PhotonicCircuit(n_qubits=2)
    qc_hqp.bell(0, 1)
    psi_hqp = qc_hqp.statevector()
    counts_hqp = qc_hqp.run(shots=N_SHOTS, seed=SEED)
    dt_hqp = time.perf_counter() - t0

    # ── 2. Qiskit ─────────────────────────────────────────────────────── #
    t0 = time.perf_counter()
    qc_qk = QuantumCircuit(2, 2)
    qc_qk.h(0)
    qc_qk.cx(0, 1)
    psi_qk = Statevector(qc_qk).data
    qc_qk_meas = qc_qk.copy()
    qc_qk_meas.measure([0, 1], [0, 1])
    backend = BasicSimulator()
    res = backend.run(qc_qk_meas, shots=N_SHOTS, seed_simulator=SEED).result()
    counts_qk_str = res.get_counts()
    dt_qk = time.perf_counter() - t0

    # ── 3. Reconcile ───────────────────────────────────────────────────── #
    psi_hqp_in_qk_order = hqp_state_to_qiskit_order(psi_hqp, n_qubits=2)
    counts_qk = qiskit_counts_to_hqp(counts_qk_str, n_qubits=2)

    # Print
    print(f"\n  hqp circuit (qubit 0 is MSB):")
    print(qc_hqp.draw())
    print(f"\n  hqp statevector  : {psi_hqp}")
    print(f"  hqp counts        : {counts_hqp}")
    print(f"  hqp wall time     : {dt_hqp * 1000:.2f} ms")

    print(f"\n  Qiskit circuit:")
    print(qc_qk)
    print(f"  Qiskit statevector: {psi_qk}")
    print(f"  Qiskit counts     : {counts_qk}  (originally {counts_qk_str})")
    print(f"  Qiskit wall time  : {dt_qk * 1000:.2f} ms")

    # ── 4. Cross-check ─────────────────────────────────────────────────── #
    sv_diff = float(np.max(np.abs(psi_hqp_in_qk_order - psi_qk)))
    matched, p_value = chi_square_counts_match(
        counts_hqp, counts_qk, n_shots=N_SHOTS, p_value_min=0.001
    )

    print(f"\n  Statevector ‖hqp − qiskit‖_∞ = {sv_diff:.3e}")
    print(f"  Counts chi-square p-value    = {p_value:.4f}  (matched: {matched})")

    if sv_diff > 1e-10:
        print("  FAIL: statevectors differ above 1e-10")
        return 1
    if not matched:
        print("  FAIL: count distributions disagree at p < 0.001")
        return 1
    print("\n  ✓ hqp and Qiskit produce identical Bell-state behaviour.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
