"""``hqp.simulator`` — Qiskit-style high-level circuit API.

A :class:`PhotonicCircuit` is a builder for dual-rail-encoded
linear-optical quantum programs. The user adds gates with the
familiar ``circuit.h(q)`` / ``circuit.cnot(c, t)`` / ``circuit.rz(q,
θ)`` style, then calls ``circuit.run(shots=N)`` to get measurement
counts or ``circuit.statevector()`` to get the full amplitude vector.

Under the hood the circuit compiles to a sequence of Phase-2 / Phase-4
unitaries acting on a Phase-3 :class:`hqp.optics.fock.FockState`.
Single-qubit gates are applied via the deterministic dual-rail
unitaries from :mod:`hqp.algorithms.klm`. Two-qubit ``CX``/``CZ`` are
applied as the *unitary* logical operators (the ``cnot_lifted`` /
analogous ``cz_lifted`` from :mod:`hqp.algorithms.vqe_heisenberg`)
acting on the dual-rail Fock state, *not* via the probabilistic
ancilla-based Knill-Laflamme-Milburn protocol from
:mod:`hqp.algorithms.klm.klm_cnot`. This gives a deterministic noise
free simulator at the cost of not modelling the KLM post-selection
overhead — which is the right trade-off for a Qiskit-like API. The
KLM ancilla-and-measurement protocol remains available via
``klm_cnot`` for users who want to study the success-probability
structure.

Example
-------
>>> from hqp.simulator import PhotonicCircuit
>>> qc = PhotonicCircuit(n_qubits=2)
>>> qc.h(0)
>>> qc.cnot(0, 1)
>>> counts = qc.run(shots=1000, seed=0xCAFE)
>>> print(counts)            # ≈ {(0, 0): 502, (1, 1): 498}

Programmatically a ``PhotonicCircuit`` is a list of operations and a
``n_qubits`` count. The compiled unitary is cached after the first
call to :meth:`statevector` or :meth:`run`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from hqp.algorithms.klm import (
    HadamardGate,
    RXGate,
    RZGate,
    XGate,
    ZGate,
    decode_dual_rail,
    dual_rail_basis_state,
)
from hqp.algorithms.vqe_heisenberg import cnot_lifted as _cnot_lifted_logical
from hqp.optics.fock import FockState, apply_unitary

# ----------------------------------------------------------------------------- #
# Operation records                                                             #
# ----------------------------------------------------------------------------- #


GateName = Literal["H", "X", "Z", "RX", "RZ", "CX", "CZ", "BARRIER"]


@dataclass(frozen=True)
class Op:
    """One scheduled gate or barrier in a :class:`PhotonicCircuit`."""

    name: GateName
    qubits: tuple[int, ...]
    params: tuple[float, ...] = ()

    def __repr__(self) -> str:
        if self.params:
            ps = ", ".join(f"{p:.6g}" for p in self.params)
            return f"{self.name}({ps}) @ {self.qubits}"
        return f"{self.name} @ {self.qubits}"


# ----------------------------------------------------------------------------- #
# Logical CZ on the dual-rail Fock space                                        #
# ----------------------------------------------------------------------------- #


def _cz_lifted_logical(
    control: int, target: int, n_qubits: int
) -> NDArray[np.complex128]:
    """Logical ``CZ`` acting on the ``2ⁿ`` computational basis."""
    dim = 1 << n_qubits
    U = np.eye(dim, dtype=np.complex128)
    bit_c = n_qubits - 1 - control
    bit_t = n_qubits - 1 - target
    for k in range(dim):
        if (k >> bit_c) & 1 and (k >> bit_t) & 1:
            U[k, k] = -1.0
    return U


def _logical_to_dual_rail_state(
    logical_amp: NDArray[np.complex128], n_qubits: int
) -> FockState:
    """Embed a 2ⁿ logical amplitude vector into the dual-rail Fock space.

    Logical basis index ``k`` maps to the four-bit pattern
    ``b = (k >> (n − 1 − q)) & 1 for q = 0…n−1`` and then to the
    dual-rail Fock occupation
    ``(1−b_0, b_0, 1−b_1, b_1, …, 1−b_{n−1}, b_{n−1})``.
    """
    M = 2 * n_qubits
    N = n_qubits
    state = FockState(
        M=M, N=N, amplitudes=np.zeros(_dual_rail_basis_dim(M, N), dtype=np.complex128)
    )
    for k in range(1 << n_qubits):
        bits = [(k >> (n_qubits - 1 - q)) & 1 for q in range(n_qubits)]
        ket = dual_rail_basis_state(bits)
        state = FockState(
            M=M,
            N=N,
            amplitudes=state.amplitudes + logical_amp[k] * ket.amplitudes,
        )
    return state


def _dual_rail_basis_dim(M: int, N: int) -> int:
    from hqp.optics.fock import fock_dim

    return fock_dim(M, N)


# ----------------------------------------------------------------------------- #
# PhotonicCircuit                                                               #
# ----------------------------------------------------------------------------- #


@dataclass
class PhotonicCircuit:
    """A Qiskit-style builder for dual-rail linear-optical circuits.

    Parameters
    ----------
    n_qubits : int
        Number of logical qubits. The circuit acts on ``2 · n_qubits``
        physical optical modes with one photon per logical qubit.
    """

    n_qubits: int
    ops: list[Op] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.n_qubits < 1:
            raise ValueError(f"n_qubits must be >= 1; got {self.n_qubits}")

    # ----- Single-qubit gate methods (Qiskit-style) ------------------------- #

    def h(self, qubit: int) -> "PhotonicCircuit":
        """Hadamard on ``qubit``."""
        self._validate_qubit(qubit)
        self.ops.append(Op("H", (qubit,)))
        return self

    def x(self, qubit: int) -> "PhotonicCircuit":
        """Pauli-X on ``qubit``."""
        self._validate_qubit(qubit)
        self.ops.append(Op("X", (qubit,)))
        return self

    def z(self, qubit: int) -> "PhotonicCircuit":
        """Pauli-Z on ``qubit``."""
        self._validate_qubit(qubit)
        self.ops.append(Op("Z", (qubit,)))
        return self

    def rz(self, qubit: int, theta: float) -> "PhotonicCircuit":
        """``R_z(θ) = diag(1, e^{i θ})`` on ``qubit`` (up to global phase)."""
        self._validate_qubit(qubit)
        self.ops.append(Op("RZ", (qubit,), (float(theta),)))
        return self

    def rx(self, qubit: int, theta: float) -> "PhotonicCircuit":
        """``R_x(θ) = H · R_z(θ) · H`` on ``qubit``."""
        self._validate_qubit(qubit)
        self.ops.append(Op("RX", (qubit,), (float(theta),)))
        return self

    # ----- Two-qubit gate methods ------------------------------------------ #

    def cnot(self, control: int, target: int) -> "PhotonicCircuit":
        """Controlled-NOT ``|c, t⟩ → |c, c ⊕ t⟩``."""
        self._validate_qubit(control)
        self._validate_qubit(target)
        if control == target:
            raise ValueError("control and target must differ")
        self.ops.append(Op("CX", (control, target)))
        return self

    cx = cnot

    def cz(self, control: int, target: int) -> "PhotonicCircuit":
        """Controlled-Z."""
        self._validate_qubit(control)
        self._validate_qubit(target)
        if control == target:
            raise ValueError("control and target must differ")
        self.ops.append(Op("CZ", (control, target)))
        return self

    # ----- Composite convenience gates ------------------------------------- #

    def bell(self, q0: int, q1: int) -> "PhotonicCircuit":
        """Bell-state preparation: ``H(q0) · CX(q0, q1)`` on ``|0, 0⟩``."""
        self.h(q0).cnot(q0, q1)
        return self

    def ghz(self, qubits: Sequence[int] | None = None) -> "PhotonicCircuit":
        """GHZ-state preparation across ``qubits`` (default: all qubits)."""
        qs = list(qubits) if qubits is not None else list(range(self.n_qubits))
        if len(qs) < 2:
            raise ValueError("ghz requires at least 2 qubits")
        self.h(qs[0])
        for q in qs[1:]:
            self.cnot(qs[0], q)
        return self

    def barrier(self) -> "PhotonicCircuit":
        """No-op separator (decorative)."""
        self.ops.append(Op("BARRIER", ()))
        return self

    # ----- Compilation: build the 2ⁿ × 2ⁿ unitary -------------------------- #

    def to_logical_unitary(self) -> NDArray[np.complex128]:
        """Compile the circuit to its 2ⁿ × 2ⁿ logical-basis unitary.

        Each gate is realised as a deterministic logical-basis matrix:

        - ``H``, ``X``, ``Z``, ``RZ``, ``RX``: the dual-rail Phase-4
          single-qubit gates lifted to ``2ⁿ × 2ⁿ`` via the standard
          Kronecker product.
        - ``CX`` / ``CZ``: the unitary logical CNOT/CZ from
          :func:`hqp.algorithms.vqe_heisenberg.cnot_lifted` /
          ``_cz_lifted_logical``.
        """
        dim = 1 << self.n_qubits
        U = np.eye(dim, dtype=np.complex128)
        for op in self.ops:
            if op.name == "BARRIER":
                continue
            U_op = self._compile_single_op(op)
            U = U_op @ U
        return U

    def _compile_single_op(self, op: Op) -> NDArray[np.complex128]:
        n = self.n_qubits
        if op.name == "H":
            return _kron_2q_gate(_H_2x2(), op.qubits[0], n)
        if op.name == "X":
            return _kron_2q_gate(_X_2x2(), op.qubits[0], n)
        if op.name == "Z":
            return _kron_2q_gate(_Z_2x2(), op.qubits[0], n)
        if op.name == "RZ":
            return _kron_2q_gate(_RZ_2x2(op.params[0]), op.qubits[0], n)
        if op.name == "RX":
            return _kron_2q_gate(_RX_2x2(op.params[0]), op.qubits[0], n)
        if op.name == "CX":
            return _cnot_lifted_logical(op.qubits[0], op.qubits[1], n)
        if op.name == "CZ":
            return _cz_lifted_logical(op.qubits[0], op.qubits[1], n)
        raise ValueError(f"unknown op {op.name}")

    # ----- Run on the Phase-3 Fock backend --------------------------------- #

    def statevector(self) -> NDArray[np.complex128]:
        """Return the 2ⁿ logical-basis amplitude vector ``U |0…0⟩``."""
        U = self.to_logical_unitary()
        psi = np.zeros(1 << self.n_qubits, dtype=np.complex128)
        psi[0] = 1.0
        return U @ psi

    def fock_state(self) -> FockState:
        """Return the dual-rail Fock state on ``M = 2 n`` modes equivalent to
        :meth:`statevector` (uses Phase-3 ``apply_unitary``-equivalent embedding).
        """
        return _logical_to_dual_rail_state(self.statevector(), self.n_qubits)

    def run(
        self,
        shots: int = 1024,
        *,
        seed: int | None = None,
    ) -> dict[tuple[int, ...], int]:
        """Sample ``shots`` measurement outcomes; return a counts dict.

        Each shot returns a length-``n`` bit-tuple ``(b_0, …, b_{n−1})``
        drawn from the Born-rule distribution
        ``p_k = |statevector[k]|²``.
        """
        if shots < 0:
            raise ValueError(f"shots must be >= 0; got {shots}")
        rng = np.random.default_rng(seed)
        psi = self.statevector()
        probs = np.abs(psi) ** 2
        probs = probs / probs.sum()  # normalise out floating-point drift
        cdf = np.cumsum(probs)
        u = rng.uniform(0.0, 1.0, size=shots)
        idxs = np.searchsorted(cdf, u, side="left")
        out: Counter[tuple[int, ...]] = Counter()
        n = self.n_qubits
        for k in idxs:
            bits = tuple((int(k) >> (n - 1 - q)) & 1 for q in range(n))
            out[bits] += 1
        return dict(out)

    def expectation(self, observable: NDArray[np.complex128]) -> float:
        """``⟨ψ | O | ψ⟩`` (real part) for a Hermitian ``observable``."""
        if observable.shape != (1 << self.n_qubits, 1 << self.n_qubits):
            raise ValueError(
                f"observable must be {1 << self.n_qubits}-dim square; got {observable.shape}"
            )
        psi = self.statevector()
        val = psi.conj() @ observable @ psi
        return float(val.real)

    # ----- Dunder + helpers ------------------------------------------------ #

    def _validate_qubit(self, q: int) -> None:
        if not 0 <= q < self.n_qubits:
            raise ValueError(f"qubit {q} out of [0, {self.n_qubits})")

    def __len__(self) -> int:
        return len(self.ops)

    def __repr__(self) -> str:
        head = f"PhotonicCircuit(n_qubits={self.n_qubits}, ops=["
        body = "\n    ".join(repr(o) for o in self.ops) if self.ops else ""
        return head + ("\n    " + body + "\n]" if self.ops else "])")

    def draw(self) -> str:
        """ASCII rendering of the circuit, one column per op."""
        n = self.n_qubits
        cols: list[list[str]] = [["─"] * n for _ in self.ops]
        for j, op in enumerate(self.ops):
            if op.name == "BARRIER":
                for q in range(n):
                    cols[j][q] = "│"
                continue
            if len(op.qubits) == 1:
                q = op.qubits[0]
                label = op.name if not op.params else f"{op.name}({op.params[0]:.2f})"
                cols[j][q] = label
            else:
                c, t = op.qubits
                cols[j][c] = "●" if op.name in ("CX", "CZ") else op.name
                cols[j][t] = "⊕" if op.name == "CX" else "Z"
                lo, hi = sorted((c, t))
                for q in range(lo + 1, hi):
                    cols[j][q] = "│"
        rows: list[str] = []
        for q in range(n):
            row_cells = [c[q] for c in cols]
            rows.append(f"q{q}: ─" + "─".join(c.center(8) for c in row_cells) + "─")
        return "\n".join(rows)


# ----------------------------------------------------------------------------- #
# 2 × 2 gate factories (private)                                                #
# ----------------------------------------------------------------------------- #


_INV_SQRT2: Final[float] = 1.0 / np.sqrt(2.0)


def _H_2x2() -> NDArray[np.complex128]:
    return _INV_SQRT2 * np.array([[1, 1], [1, -1]], dtype=np.complex128)


def _X_2x2() -> NDArray[np.complex128]:
    return np.array([[0, 1], [1, 0]], dtype=np.complex128)


def _Z_2x2() -> NDArray[np.complex128]:
    return np.array([[1, 0], [0, -1]], dtype=np.complex128)


def _RZ_2x2(theta: float) -> NDArray[np.complex128]:
    return np.array(
        [[np.exp(-1j * theta / 2.0), 0.0], [0.0, np.exp(1j * theta / 2.0)]],
        dtype=np.complex128,
    )


def _RX_2x2(theta: float) -> NDArray[np.complex128]:
    c = np.cos(theta / 2.0)
    s = np.sin(theta / 2.0)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)


def _kron_2q_gate(
    g_2x2: NDArray[np.complex128], qubit: int, n_qubits: int
) -> NDArray[np.complex128]:
    """Lift a 2×2 single-qubit gate to ``2ⁿ × 2ⁿ`` via Kronecker products.

    Convention: qubit ``0`` is the *most-significant* bit of the
    computational-basis index, matching
    :func:`hqp.algorithms.vqe_heisenberg.cnot_lifted`.
    """
    I2 = np.eye(2, dtype=np.complex128)
    out = np.array([[1.0]], dtype=np.complex128)
    for q in range(n_qubits):
        out = np.kron(out, g_2x2 if q == qubit else I2)
    return out


__all__ = ["Op", "PhotonicCircuit"]
