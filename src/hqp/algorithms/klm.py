"""``hqp.algorithms.klm`` — Phase-4 Knill-Laflamme-Milburn (KLM) gates.

Dual-rail logical qubit encoding plus the KLM linear-optical CZ/CNOT
construction with ancilla photons and projective measurement.

Encoding
--------
A logical qubit ``q`` occupies two physical modes: ``2q`` (rail-0,
``|0⟩_L = |1, 0⟩``) and ``2q + 1`` (rail-1, ``|1⟩_L = |0, 1⟩``). An
``n``-qubit register lives on ``M = 2n`` physical modes at total
photon number ``N = n``.

Single-qubit gates
------------------
All single-qubit gates are *deterministic* and realised entirely by
passive optics on the qubit's two-mode pair:

- :class:`HadamardGate` — real Hadamard ``[[1, 1], [1, -1]] / √2``.
- :class:`XGate` — swap of the rail-0 and rail-1 modes.
- :class:`ZGate` — phase shift of ``π`` on the rail-1 mode.
- :class:`RZGate(theta)` — phase shift of ``θ`` on the rail-1 mode;
  enacts ``R_z(θ) = diag(1, e^{i θ})`` on the logical qubit (this
  equals the standard ``R_z`` up to a global ``e^{-i θ/2}`` phase).
- :class:`RXGate(theta)` — composition ``H · RZ(θ) · H``.

Two-qubit gates (KLM, post-selected)
------------------------------------
Linear optics alone cannot produce a deterministic two-qubit
entangling gate without measurement (Knill, Laflamme, Milburn 2001;
Lloyd 1997). The KLM construction uses *ancilla photons* and
*projective measurement* with feed-forward to obtain a probabilistic
gate that succeeds with probability ``< 1``:

- :data:`NS1_UNITARY` — the ``3 × 3`` non-linear-sign-shift unitary
  ``NS_{−1}``: applied to one signal mode plus two ancilla modes, with
  ancilla input ``|1, 0⟩``, projective post-selection on ancilla output
  ``|1, 0⟩`` enacts on the signal:
  ``α₀ |0⟩ + α₁ |1⟩ + α₂ |2⟩ → α₀ |0⟩ + α₁ |1⟩ − α₂ |2⟩``,
  with success probability ``1/4``.
- :func:`klm_cz` — controlled-Z on logical qubits ``(c, t)``, built
  from one Hong–Ou–Mandel beam splitter on the rail-1 modes plus two
  ``NS_{−1}`` gates plus an inverse Hong–Ou–Mandel beam splitter, with
  four ancilla modes carrying ``|1, 0, 1, 0⟩`` input and post-selected
  on the same output. Success probability ``1/16``.
- :func:`klm_cnot` — ``CNOT = (I ⊗ H) · CZ · (I ⊗ H)``. Same success
  probability as ``klm_cz`` because the two ``H`` rotations are
  deterministic.

Honesty
-------
Linear optics is classically simulable up to the cost of evaluating
matrix permanents (Aaronson–Arkhipov 2011). The KLM CNOT is a
probabilistic gate; concatenating ``k`` of them naïvely gives success
probability ``(1/16)^k``. The original KLM paper proves that this
exponential decay can be made polynomial via teleportation gadgets;
that polynomial-overhead protocol is **not** in Phase 4.

References
----------
- Knill, E., Laflamme, R., Milburn, G. (2001). "A scheme for efficient
  quantum computation with linear optics." Nature **409**, 46–52.
- Knill, E. (2002). "Bounds on the probability of success of postselected
  nonlinear sign shifts implemented with linear optics."
  Phys. Rev. A **66**, 052306.
- Kok, P., Munro, W. J., Nemoto, K., Ralph, T. C., Dowling, J. P.,
  Milburn, G. J. (2007). "Linear optical quantum computing with photonic
  qubits." Rev. Mod. Phys. **79**, 135.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

import numpy as np
from numpy.typing import NDArray

from hqp.constants import UNITARITY_TOL
from hqp.optics.fock import FockState, _fock_basis, apply_unitary
from hqp.optics.gates import Gate


# ----------------------------------------------------------------------------- #
# NS-1 unitary (Knill 2002)                                                     #
# ----------------------------------------------------------------------------- #


def _build_ns1_unitary() -> NDArray[np.complex128]:
    """Construct the 3×3 NS-1 unitary directly from the algebraic constraints.

    The constraints (Knill 2002) are that under post-selection on ancilla
    output ``|1, 0⟩`` for ancilla input ``|1, 0⟩``:
        ``⟨0, 1, 0| U |0, 1, 0⟩ = +1/2``
        ``⟨1, 1, 0| U |1, 1, 0⟩ = +1/2``
        ``⟨2, 1, 0| U |2, 1, 0⟩ = −1/2``
    Solving with the partial-symmetry choice ``U[0,1] = U[1,0]`` and the
    cross-product convention for the third row yields the closed-form
    unitary below. Verified by ``tests/test_klm.py::test_NS1_post_selection_amplitudes``.
    """
    sqrt2 = np.sqrt(2.0)
    a = 1.0 - sqrt2
    b = 2.0 ** (-0.25)
    c = np.sqrt((3.0 * sqrt2 - 4.0) / 2.0)
    d = 0.5
    e = np.sqrt((3.0 - 2.0 * sqrt2) / 4.0)
    f = np.sqrt((9.0 - 4.0 * sqrt2) / 4.0)
    return np.array(
        [
            [a, b, -c],
            [b, d, e],
            [c, -e, -f],
        ],
        dtype=np.complex128,
    )


#: NS-1 (sign-flip on ``|2⟩``) ``3 × 3`` unitary, post-selected on
#: ancilla input/output ``|1, 0⟩``. Success probability ``1/4``.
NS1_UNITARY: Final[NDArray[np.complex128]] = _build_ns1_unitary()


# ----------------------------------------------------------------------------- #
# Single-qubit gates (deterministic)                                            #
# ----------------------------------------------------------------------------- #


@dataclass(eq=False, frozen=True)
class HadamardGate(Gate):
    """Real Hadamard on the dual-rail qubit pair ``(2q, 2q + 1)``."""

    qubit_idx: int
    n_qubits: int
    M: int = field(init=False)

    def __post_init__(self) -> None:
        if self.n_qubits < 1:
            raise ValueError(f"n_qubits must be >= 1; got {self.n_qubits}")
        if not 0 <= self.qubit_idx < self.n_qubits:
            raise ValueError(
                f"qubit_idx out of [0, {self.n_qubits}); got {self.qubit_idx}"
            )
        object.__setattr__(self, "M", 2 * self.n_qubits)

    def matrix(self) -> NDArray[np.complex128]:
        U = np.eye(self.M, dtype=np.complex128)
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        r0 = 2 * self.qubit_idx
        r1 = r0 + 1
        U[r0, r0] = inv_sqrt2
        U[r0, r1] = inv_sqrt2
        U[r1, r0] = inv_sqrt2
        U[r1, r1] = -inv_sqrt2
        return U


@dataclass(eq=False, frozen=True)
class XGate(Gate):
    """Pauli-X (logical bit-flip): swap of ``(2q, 2q + 1)``."""

    qubit_idx: int
    n_qubits: int
    M: int = field(init=False)

    def __post_init__(self) -> None:
        if self.n_qubits < 1:
            raise ValueError(f"n_qubits must be >= 1; got {self.n_qubits}")
        if not 0 <= self.qubit_idx < self.n_qubits:
            raise ValueError(
                f"qubit_idx out of [0, {self.n_qubits}); got {self.qubit_idx}"
            )
        object.__setattr__(self, "M", 2 * self.n_qubits)

    def matrix(self) -> NDArray[np.complex128]:
        U = np.eye(self.M, dtype=np.complex128)
        r0 = 2 * self.qubit_idx
        r1 = r0 + 1
        U[r0, r0] = 0.0
        U[r1, r1] = 0.0
        U[r0, r1] = 1.0
        U[r1, r0] = 1.0
        return U


@dataclass(eq=False, frozen=True)
class ZGate(Gate):
    """Pauli-Z (logical phase-flip): phase shift of ``π`` on rail-1."""

    qubit_idx: int
    n_qubits: int
    M: int = field(init=False)

    def __post_init__(self) -> None:
        if self.n_qubits < 1:
            raise ValueError(f"n_qubits must be >= 1; got {self.n_qubits}")
        if not 0 <= self.qubit_idx < self.n_qubits:
            raise ValueError(
                f"qubit_idx out of [0, {self.n_qubits}); got {self.qubit_idx}"
            )
        object.__setattr__(self, "M", 2 * self.n_qubits)

    def matrix(self) -> NDArray[np.complex128]:
        U = np.eye(self.M, dtype=np.complex128)
        U[2 * self.qubit_idx + 1, 2 * self.qubit_idx + 1] = -1.0
        return U


@dataclass(eq=False, frozen=True)
class RZGate(Gate):
    """``R_z(θ)`` on logical qubit: phase shift of ``θ`` on the rail-1 mode.

    Enacts ``diag(1, e^{i θ})`` on the logical computational basis. This
    equals the textbook ``R_z(θ) = diag(e^{−i θ/2}, e^{i θ/2})`` up to a
    global ``e^{−i θ/2}`` phase, which is unobservable in any
    photon-number measurement.
    """

    qubit_idx: int
    n_qubits: int
    theta: float
    M: int = field(init=False)

    def __post_init__(self) -> None:
        if self.n_qubits < 1:
            raise ValueError(f"n_qubits must be >= 1; got {self.n_qubits}")
        if not 0 <= self.qubit_idx < self.n_qubits:
            raise ValueError(
                f"qubit_idx out of [0, {self.n_qubits}); got {self.qubit_idx}"
            )
        object.__setattr__(self, "M", 2 * self.n_qubits)

    def matrix(self) -> NDArray[np.complex128]:
        U = np.eye(self.M, dtype=np.complex128)
        U[2 * self.qubit_idx + 1, 2 * self.qubit_idx + 1] = np.exp(
            1j * float(self.theta)
        )
        return U


@dataclass(eq=False, frozen=True)
class RXGate(Gate):
    """``R_x(θ) = H · R_z(θ) · H`` on the logical qubit."""

    qubit_idx: int
    n_qubits: int
    theta: float
    M: int = field(init=False)

    def __post_init__(self) -> None:
        if self.n_qubits < 1:
            raise ValueError(f"n_qubits must be >= 1; got {self.n_qubits}")
        if not 0 <= self.qubit_idx < self.n_qubits:
            raise ValueError(
                f"qubit_idx out of [0, {self.n_qubits}); got {self.qubit_idx}"
            )
        object.__setattr__(self, "M", 2 * self.n_qubits)

    def matrix(self) -> NDArray[np.complex128]:
        H = HadamardGate(self.qubit_idx, self.n_qubits).matrix()
        Rz = RZGate(self.qubit_idx, self.n_qubits, self.theta).matrix()
        return H @ Rz @ H


# ----------------------------------------------------------------------------- #
# Dual-rail encoding helpers                                                    #
# ----------------------------------------------------------------------------- #


def dual_rail_basis_state(
    qubit_states: list[int] | tuple[int, ...],
) -> FockState:
    """Build the Fock state corresponding to a logical computational basis ket.

    ``qubit_states[q] ∈ {0, 1}`` is the logical bit value of qubit ``q``.
    The returned :class:`FockState` lives on ``M = 2 * len(qubit_states)``
    physical modes at ``N = len(qubit_states)`` photons, with one photon
    placed in mode ``2q + qubit_states[q]`` for each qubit.
    """
    bits = tuple(int(b) for b in qubit_states)
    if any(b not in (0, 1) for b in bits):
        raise ValueError(f"qubit_states entries must be 0 or 1; got {bits}")
    n_qubits = len(bits)
    if n_qubits < 1:
        raise ValueError("dual_rail_basis_state requires at least one qubit")
    occ = [0] * (2 * n_qubits)
    for q, b in enumerate(bits):
        occ[2 * q + b] = 1
    return FockState.basis_state(M=2 * n_qubits, occupations=occ)


def decode_dual_rail(state: FockState) -> dict[tuple[int, ...], complex]:
    """Map an ``n``-qubit dual-rail Fock state to a dict ``{(b_0, …, b_{n−1}): amp}``.

    Returns one entry per logical computational basis ket present in
    ``state`` (zero-amplitude entries are dropped). Raises ``ValueError``
    if ``state`` carries amplitude on a non-dual-rail Fock basis state
    (e.g. two photons in the same rail) above ``UNITARITY_TOL``.
    """
    if state.M % 2 != 0:
        raise ValueError(f"state.M={state.M} is not divisible by 2")
    n_qubits = state.M // 2
    if state.N != n_qubits:
        raise ValueError(
            f"dual-rail state requires N == n_qubits; got N={state.N}, n_qubits={n_qubits}"
        )
    out: dict[tuple[int, ...], complex] = {}
    for i, b in enumerate(state.basis):
        amp = complex(state.amplitudes[i])
        # Each pair (b[2q], b[2q+1]) must be (1, 0) or (0, 1)
        bits: list[int] = []
        is_dual_rail = True
        for q in range(n_qubits):
            pair = (b[2 * q], b[2 * q + 1])
            if pair == (1, 0):
                bits.append(0)
            elif pair == (0, 1):
                bits.append(1)
            else:
                is_dual_rail = False
                break
        if not is_dual_rail:
            if abs(amp) > UNITARITY_TOL:
                raise ValueError(
                    f"state has non-dual-rail amplitude {amp:.3e} on basis {b}"
                )
            continue
        out[tuple(bits)] = amp
    return out


# ----------------------------------------------------------------------------- #
# Partial measurement                                                           #
# ----------------------------------------------------------------------------- #


def partial_measure(
    state: FockState,
    mode_indices: list[int] | tuple[int, ...],
    expected_occupations: list[int] | tuple[int, ...],
) -> tuple[FockState | None, float]:
    """Project ``state`` onto a specific occupation pattern on a subset of modes.

    Returns ``(post_state, probability)`` where:

    - ``post_state`` is a renormalised :class:`FockState` on the *remaining*
      ``M − len(mode_indices)`` modes; ``None`` if the projection is zero.
    - ``probability`` is the Born-rule probability of obtaining the
      ``expected_occupations`` pattern on the measured modes (``≥ 0``,
      ``≤ 1``).
    """
    measured = list(mode_indices)
    expected = tuple(int(x) for x in expected_occupations)
    if len(measured) != len(expected):
        raise ValueError(
            f"mode_indices ({len(measured)}) and expected_occupations ({len(expected)}) "
            f"must have the same length"
        )
    if len(set(measured)) != len(measured):
        raise ValueError(f"mode_indices must be distinct; got {measured}")
    if any(not 0 <= m < state.M for m in measured):
        raise ValueError(
            f"mode_indices must be in [0, {state.M}); got {measured}"
        )
    if any(e < 0 for e in expected):
        raise ValueError(f"expected_occupations must be non-negative; got {expected}")

    keep = [k for k in range(state.M) if k not in set(measured)]
    if not keep:
        raise ValueError("partial_measure must keep at least one mode")
    M_out = len(keep)
    N_out = state.N - sum(expected)
    if N_out < 0:
        return None, 0.0

    basis_out = _fock_basis(M_out, N_out)
    out_to_idx = {b: i for i, b in enumerate(basis_out)}
    out_amp = np.zeros(len(basis_out), dtype=np.complex128)
    for i, b in enumerate(state.basis):
        if all(b[m] == e for m, e in zip(measured, expected)):
            kept = tuple(b[k] for k in keep)
            out_amp[out_to_idx[kept]] += state.amplitudes[i]
    prob = float(np.sum(np.abs(out_amp) ** 2))
    if prob == 0.0:
        return None, 0.0
    out_amp /= np.sqrt(prob)
    return FockState(M=M_out, N=N_out, amplitudes=out_amp), prob


# ----------------------------------------------------------------------------- #
# KLM CZ / CNOT                                                                 #
# ----------------------------------------------------------------------------- #


def _embed_unitary_in_M(
    U_small: NDArray[np.complex128],
    mode_list: list[int],
    M: int,
) -> NDArray[np.complex128]:
    """Embed a small ``k × k`` unitary into the ``M × M`` identity at ``mode_list``."""
    out = np.eye(M, dtype=np.complex128)
    k = U_small.shape[0]
    for i in range(k):
        for j in range(k):
            out[mode_list[i], mode_list[j]] = U_small[i, j]
    return out


def _embed_state_with_ancillas(
    state: FockState,
    ancilla_occ: tuple[int, ...],
) -> FockState:
    """Append ancilla modes with a fixed occupation pattern to a Fock state."""
    M_in = state.M
    M_out = M_in + len(ancilla_occ)
    N_out = state.N + sum(ancilla_occ)
    basis_out = _fock_basis(M_out, N_out)
    out_to_idx = {b: i for i, b in enumerate(basis_out)}
    out_amp = np.zeros(len(basis_out), dtype=np.complex128)
    for i, b in enumerate(state.basis):
        b_full = b + ancilla_occ
        out_amp[out_to_idx[b_full]] = state.amplitudes[i]
    return FockState(M=M_out, N=N_out, amplitudes=out_amp)


def klm_cz(
    state: FockState,
    control: int,
    target: int,
    n_qubits: int,
) -> tuple[FockState | None, float]:
    """KLM controlled-Z on logical qubits ``(control, target)``.

    The protocol:

    1. Append four ancilla modes carrying ``|1, 0, 1, 0⟩``.
    2. Apply a 50:50 beam splitter (Hong–Ou–Mandel) on the rail-1 modes
       of the two qubits.
    3. Apply :data:`NS1_UNITARY` to the control rail-1 mode plus the
       first ancilla pair, and to the target rail-1 mode plus the second
       ancilla pair.
    4. Apply the inverse 50:50 beam splitter on the rail-1 modes.
    5. Project the four ancilla modes onto ``|1, 0, 1, 0⟩``.

    Returns ``(post_state, probability)``. Probability is ``1/16`` per
    branch on every logical computational basis input; the post-selected
    state carries a relative ``−1`` phase only on the ``|1, 1⟩_L``
    component.
    """
    n_q = int(n_qubits)
    M_q = 2 * n_q
    if state.M != M_q:
        raise ValueError(
            f"state.M={state.M} does not match 2 * n_qubits = {M_q}"
        )
    if not 0 <= control < n_q or not 0 <= target < n_q:
        raise ValueError(
            f"control and target must be in [0, {n_q}); got control={control}, target={target}"
        )
    if control == target:
        raise ValueError("control and target qubits must differ")

    state_full = _embed_state_with_ancillas(state, (1, 0, 1, 0))
    M = M_q + 4
    c_rail1 = 2 * control + 1
    t_rail1 = 2 * target + 1
    anc_a = M_q       # NS-1 ancilla pair for control rail-1
    anc_b = M_q + 2   # NS-1 ancilla pair for target rail-1

    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    bs50_2x2 = np.array(
        [[inv_sqrt2, 1j * inv_sqrt2], [1j * inv_sqrt2, inv_sqrt2]],
        dtype=np.complex128,
    )

    U_hom = _embed_unitary_in_M(bs50_2x2, [c_rail1, t_rail1], M)
    U_ns_c = _embed_unitary_in_M(NS1_UNITARY, [c_rail1, anc_a, anc_a + 1], M)
    U_ns_t = _embed_unitary_in_M(NS1_UNITARY, [t_rail1, anc_b, anc_b + 1], M)
    U_hom_inv = _embed_unitary_in_M(bs50_2x2.conj().T, [c_rail1, t_rail1], M)
    U_total = U_hom_inv @ U_ns_t @ U_ns_c @ U_hom

    out_full = apply_unitary(U_total, state_full)
    return partial_measure(
        out_full,
        mode_indices=[M_q, M_q + 1, M_q + 2, M_q + 3],
        expected_occupations=[1, 0, 1, 0],
    )


def klm_cnot(
    state: FockState,
    control: int,
    target: int,
    n_qubits: int,
) -> tuple[FockState | None, float]:
    """KLM controlled-NOT: ``CNOT = (I ⊗ H_target) · CZ · (I ⊗ H_target)``.

    Uses :func:`klm_cz` once between the two Hadamard rotations on the
    target qubit. The two Hadamards are deterministic, so the success
    probability is the same as that of :func:`klm_cz` (``1/16`` per
    branch on logical computational basis inputs).
    """
    H = HadamardGate(qubit_idx=target, n_qubits=n_qubits).matrix()
    state1 = apply_unitary(H, state)
    state2, prob = klm_cz(state1, control, target, n_qubits)
    if state2 is None or prob == 0.0:
        return None, 0.0
    state3 = apply_unitary(H, state2)
    return state3, prob


__all__ = [
    "NS1_UNITARY",
    "HadamardGate",
    "XGate",
    "ZGate",
    "RZGate",
    "RXGate",
    "dual_rail_basis_state",
    "decode_dual_rail",
    "partial_measure",
    "klm_cz",
    "klm_cnot",
]
