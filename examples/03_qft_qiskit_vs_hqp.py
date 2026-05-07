"""Example 3 — Quantum Fourier Transform on hqp vs. Qiskit, side-by-side.

The QFT is *the* canonical Qiskit benchmark — it is the kernel of
Shor's algorithm and phase-estimation. Decomposed into ``H`` and
controlled-phase gates ``CP(λ) = diag(1, 1, 1, e^{i λ})``.

We use the standard QFT decomposition (without the final swap), then
check that hqp's ``RZ`` + ``CZ``-based emulation of ``CP`` produces the
same statevector as Qiskit's native ``CP`` gate.

Run::

    PYTHONPATH=src python examples/03_qft_qiskit_vs_hqp.py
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

N_QUBITS = 4
N_SHOTS = 8_000
SEED = 0xDEAD


def _hqp_cp(qc: hqp.PhotonicCircuit, lam: float, control: int, target: int) -> None:
    """Controlled-phase ``CP(λ) = diag(1, 1, 1, e^{i λ})`` in hqp.

    Decomposition: ``CP(λ) = (RZ_c(λ/2) ⊗ I) · (I ⊗ RZ_t(λ/2)) ·
    CX_{c→t} · (I ⊗ RZ_t(−λ/2)) · CX_{c→t}``.

    Equivalent (modulo a global ``e^{i λ/4}`` phase) to the textbook
    decomposition; either form gives the same observable behaviour.
    """
    qc.rz(control, lam / 2)
    qc.rz(target, lam / 2)
    qc.cnot(control, target)
    qc.rz(target, -lam / 2)
    qc.cnot(control, target)


def _hqp_qft(qc: hqp.PhotonicCircuit, qubits: list[int]) -> None:
    """Standard QFT (no final swap) on the listed qubits.

    Convention: ``qubits[i]`` is the *logical* qubit index ``i`` —
    same numbering convention used by Qiskit's QFT routines. The
    only difference between hqp and Qiskit is the *basis-index
    storage* convention (MSB-first vs. LSB-first), which is handled
    by the bit-reversal helper :func:`hqp_state_to_qiskit_order`.
    """
    n = len(qubits)
    for i in range(n - 1, -1, -1):
        qc.h(qubits[i])
        for j in range(i - 1, -1, -1):
            lam = float(np.pi / (1 << (i - j)))
            _hqp_cp(qc, lam=lam, control=qubits[j], target=qubits[i])


def main() -> int:
    print("=" * 72)
    print(f"Example 3 — {N_QUBITS}-qubit QFT, hqp vs Qiskit")
    print("=" * 72)

    # Use a non-trivial input: |0011⟩ (qubits 0=0, 1=0, 2=1, 3=1).
    input_bits = [0, 0, 1, 1][:N_QUBITS]

    # ── hqp ───────────────────────────────────────────────────────────── #
    t0 = time.perf_counter()
    qc_hqp = hqp.PhotonicCircuit(n_qubits=N_QUBITS)
    for q, b in enumerate(input_bits):
        if b == 1:
            qc_hqp.x(q)
    _hqp_qft(qc_hqp, qubits=list(range(N_QUBITS)))
    psi_hqp = qc_hqp.statevector()
    counts_hqp = qc_hqp.run(shots=N_SHOTS, seed=SEED)
    dt_hqp = time.perf_counter() - t0

    # ── Qiskit ────────────────────────────────────────────────────────── #
    t0 = time.perf_counter()
    qc_qk = QuantumCircuit(N_QUBITS, N_QUBITS)
    # Use the same logical-qubit indexing on both sides. The storage
    # convention difference (MSB-first vs LSB-first) is handled by
    # bit-reversal of the basis index in the cross-check below.
    for q, b in enumerate(input_bits):
        if b == 1:
            qc_qk.x(q)
    # Standard QFT on all qubits, no final swap.
    n = N_QUBITS
    for i in range(n - 1, -1, -1):
        qc_qk.h(i)
        for j in range(i - 1, -1, -1):
            lam = float(np.pi / (1 << (i - j)))
            qc_qk.cp(lam, j, i)
    psi_qk = Statevector(qc_qk).data
    qc_qk_meas = qc_qk.copy()
    qc_qk_meas.measure(range(N_QUBITS), range(N_QUBITS))
    res = BasicSimulator().run(qc_qk_meas, shots=N_SHOTS, seed_simulator=SEED).result()
    counts_qk_str = res.get_counts()
    dt_qk = time.perf_counter() - t0

    # ── Reconcile ─────────────────────────────────────────────────────── #
    psi_hqp_in_qk_order = hqp_state_to_qiskit_order(psi_hqp, n_qubits=N_QUBITS)
    counts_qk = qiskit_counts_to_hqp(counts_qk_str, n_qubits=N_QUBITS)

    # The CP decomposition (R_z + CX + R_z + CX + R_z) misses an
    # overall ``e^{i λ/4}`` global phase per CP gate; multiple CP gates
    # in the QFT therefore accumulate a single overall global phase.
    # Global phase is unobservable: it does not affect probabilities,
    # counts, or any expectation value. We assert agreement on the
    # phase-invariant comparators (``|amp|²`` and counts) and on the
    # statevector after **single global-phase** alignment.
    probs_hqp = np.abs(psi_hqp_in_qk_order) ** 2
    probs_qk = np.abs(psi_qk) ** 2
    prob_diff = float(np.max(np.abs(probs_hqp - probs_qk)))

    # Single global-phase alignment using the largest-magnitude entry.
    k_ref = int(np.argmax(np.abs(psi_qk)))
    phase_factor = (
        psi_qk[k_ref] / psi_hqp_in_qk_order[k_ref]
    )
    psi_aligned = psi_hqp_in_qk_order * phase_factor
    sv_diff = float(np.max(np.abs(psi_aligned - psi_qk)))

    matched, p_value = chi_square_counts_match(
        counts_hqp, counts_qk, n_shots=N_SHOTS, p_value_min=0.001
    )

    print(f"\n  Input bitstring (q0…q{N_QUBITS-1})  : {tuple(input_bits)}")
    print(f"  hqp wall time                  : {dt_hqp * 1000:.2f} ms")
    print(f"  qiskit wall time               : {dt_qk * 1000:.2f} ms")
    print(f"  Probability ‖|hqp|² − |qk|²‖_∞ : {prob_diff:.3e}")
    print(f"  Statevector ‖hqp − qk‖_∞       : {sv_diff:.3e}  (after one global-phase align)")
    print(f"  Counts chi-square p-value      : {p_value:.4f}  (matched: {matched})")

    if prob_diff > 1e-10:
        print("  FAIL: probability distributions disagree above 1e-10")
        return 1
    if sv_diff > 1e-10:
        print("  FAIL: statevectors disagree above 1e-10 even after global-phase alignment")
        return 1
    if not matched:
        print("  FAIL: count distributions disagree at p < 0.001")
        return 1
    print(f"\n  ✓ {N_QUBITS}-qubit QFT matches Qiskit to numerical precision (modulo global phase).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
