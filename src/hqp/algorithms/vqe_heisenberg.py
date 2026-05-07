"""``hqp.algorithms.vqe_heisenberg`` — Phase-6 four-site Heisenberg VQE.

Variational quantum eigensolver for the four-qubit frustrated
Heisenberg Hamiltonian (Ma, Dakić, Brukner, Zeilinger et al., *Sci.
Rep.* **4**, 3583 (2014); ``refs/ma_dakic_2014.pdf``):

.. math::

    H = \\sum_{(i, j) \\in \\mathcal{E}}
        J_{ij} \\bigl( X_i X_j + Y_i Y_j + Z_i Z_j \\bigr).

Two coupling geometries are exposed:

- ``ring_edges()`` — four-site cycle (un-frustrated):
  ``E = {(0,1), (1,2), (2,3), (3,0)}`` with ``J_{ij} = J``.
- ``frustrated_edges()`` — ring plus the two diagonals
  ``(0, 2)`` and ``(1, 3)``: an antiferromagnet on a fully-connected
  4-vertex graph (``K_4``), maximally frustrated when all
  ``J_{ij} > 0``.

Implementation choices
----------------------
This module works in the *logical* 16-dimensional computational basis
(``2^4 = 16``) using dense Pauli matrices and Kronecker products. The
Phase-4 dual-rail Fock-space layer (``M = 8``, ``N = 4``,
``D = C(11, 4) = 330``) is *not* used inside the VQE loop because:

1. The Hamiltonian is Hermitian but not unitary; lifting it to the
   Fock layer would conflate state evolution with operator algebra.
2. The optimisation loop calls the ansatz hundreds of times; the
   16-dim dense path is roughly ``D / 16 ≈ 20×`` faster than going
   through ``hqp.optics.fock`` and is exactly equivalent on the
   dual-rail subspace.

The cross-check ``test_logical_state_lifts_to_dual_rail_fock_state``
verifies that the logical-basis output of the ansatz embeds correctly
into the dual-rail Fock state on `M = 8` modes, locking the
correspondence between this module's "16-dim" Hilbert space and the
Phase-3/4 ``FockState`` representation.

Acceptance gates
----------------
1. **Exact diagonalisation reference:** ``np.linalg.eigh(H)`` returns
   ``E_0 = min(eigvals)`` for both un-frustrated and frustrated cases.
2. **VQE convergence:** ``(E_VQE − E_0) / (E_max − E_0) < 1e-3`` for
   the deterministic surrogate ansatz with ``≥ 3`` layers.

The "deterministic surrogate" replaces the probabilistic Phase-4
:func:`hqp.algorithms.klm.klm_cnot` with the equivalent unitary
``CNOT`` on the logical subspace; the KLM realisation is recovered
post-optimisation by replaying the optimal parameters through the
``klm_cnot`` chain (out of scope here; see Phase 4 for the recipe).

References
----------
- Ma, X.-S., Dakić, B., Naylor, W., Zeilinger, A., Walther, P. (2011).
  *Quantum simulation of the wavefunction to probe frustrated
  Heisenberg spin systems.* Nature Physics **7**, 399.
- Ma, X.-S., Dakić, B., Brukner, Č., Zeilinger, A. (2014).
  *Quantum simulation of frustrated Heisenberg interactions.*
  Sci. Rep. **4**, 3583.
- Peruzzo, A., McClean, J., Shadbolt, P., et al. (2014). *A
  variational eigenvalue solver on a photonic quantum processor.*
  Nat. Commun. **5**, 4213.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize


# ----------------------------------------------------------------------------- #
# Single-qubit Pauli operators                                                  #
# ----------------------------------------------------------------------------- #


_I2: NDArray[np.complex128] = np.eye(2, dtype=np.complex128)
_X: NDArray[np.complex128] = np.array([[0, 1], [1, 0]], dtype=np.complex128)
_Y: NDArray[np.complex128] = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
_Z: NDArray[np.complex128] = np.array([[1, 0], [0, -1]], dtype=np.complex128)


def _kron_chain(ops: Sequence[NDArray[np.complex128]]) -> NDArray[np.complex128]:
    """``ops[0] ⊗ ops[1] ⊗ ··· ⊗ ops[n-1]``."""
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def _pauli_lifted(
    pauli: str, qubit_idx: int, n_qubits: int
) -> NDArray[np.complex128]:
    """Lift a single-qubit Pauli ``X``/``Y``/``Z`` to a ``2ⁿ × 2ⁿ`` operator."""
    op_map = {"I": _I2, "X": _X, "Y": _Y, "Z": _Z}
    if pauli not in op_map:
        raise ValueError(f"pauli must be one of I/X/Y/Z; got {pauli!r}")
    if not 0 <= qubit_idx < n_qubits:
        raise ValueError(
            f"qubit_idx out of [0, {n_qubits}); got {qubit_idx}"
        )
    ops = [op_map[pauli] if q == qubit_idx else _I2 for q in range(n_qubits)]
    return _kron_chain(ops)


def _two_qubit_pauli_string(
    pauli: str, i: int, j: int, n_qubits: int
) -> NDArray[np.complex128]:
    """``P_i · P_j`` with ``P`` ∈ {X, Y, Z}, lifted to ``2ⁿ × 2ⁿ``."""
    return _pauli_lifted(pauli, i, n_qubits) @ _pauli_lifted(pauli, j, n_qubits)


# ----------------------------------------------------------------------------- #
# Heisenberg Hamiltonian                                                        #
# ----------------------------------------------------------------------------- #


def heisenberg_hamiltonian(
    edges: Sequence[tuple[int, int, float]],
    n_qubits: int = 4,
) -> NDArray[np.complex128]:
    """Heisenberg Hamiltonian ``Σ_{(i,j) ∈ edges} J_{ij} (X_i X_j + Y_i Y_j + Z_i Z_j)``.

    Parameters
    ----------
    edges : list of ``(i, j, J)`` triples
        Couplings. Each pair ``(i, j)`` is included once (the operator
        is symmetric in ``i ↔ j``).
    n_qubits : int, default 4
        Number of qubits.

    Returns
    -------
    ndarray, shape ``(2ⁿ, 2ⁿ)``, dtype complex128
        The Hamiltonian. Hermitian by construction.
    """
    if n_qubits < 2:
        raise ValueError(f"n_qubits must be >= 2; got {n_qubits}")
    dim = 1 << n_qubits
    H = np.zeros((dim, dim), dtype=np.complex128)
    for i, j, J in edges:
        if not 0 <= i < n_qubits or not 0 <= j < n_qubits:
            raise ValueError(
                f"edge ({i}, {j}) out of [0, {n_qubits})"
            )
        if i == j:
            raise ValueError(f"edge ({i}, {j}) has i == j")
        for P in ("X", "Y", "Z"):
            H += float(J) * _two_qubit_pauli_string(P, i, j, n_qubits)
    return H


def ring_edges(
    n_qubits: int = 4, J: float = 1.0
) -> list[tuple[int, int, float]]:
    """Nearest-neighbour cycle ``(0, 1), (1, 2), …, (n − 1, 0)`` with coupling ``J``."""
    return [(q, (q + 1) % n_qubits, float(J)) for q in range(n_qubits)]


def frustrated_edges(
    J: float = 1.0, J_diag: float = 1.0
) -> list[tuple[int, int, float]]:
    """Four-site frustrated Heisenberg: ring + diagonals ``(0, 2)``, ``(1, 3)``.

    The default ``J = J_diag = 1`` gives the maximally frustrated
    ``K_4`` antiferromagnet considered in Ma, Dakić, Zeilinger (2014).
    """
    return ring_edges(n_qubits=4, J=J) + [
        (0, 2, float(J_diag)),
        (1, 3, float(J_diag)),
    ]


# ----------------------------------------------------------------------------- #
# Hardware-efficient ansatz                                                     #
# ----------------------------------------------------------------------------- #


def _rz_lifted(qubit_idx: int, theta: float, n_qubits: int) -> NDArray[np.complex128]:
    """``R_z(θ) = e^{-i θ Z/2} = diag(e^{-i θ/2}, e^{i θ/2})`` on qubit ``qubit_idx``."""
    rz = np.array(
        [[np.exp(-1j * theta / 2.0), 0.0], [0.0, np.exp(1j * theta / 2.0)]],
        dtype=np.complex128,
    )
    ops = [rz if q == qubit_idx else _I2 for q in range(n_qubits)]
    return _kron_chain(ops)


def _rx_lifted(qubit_idx: int, theta: float, n_qubits: int) -> NDArray[np.complex128]:
    """``R_x(θ) = e^{-i θ X/2}`` on qubit ``qubit_idx``."""
    c = np.cos(theta / 2.0)
    s = np.sin(theta / 2.0)
    rx = np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)
    ops = [rx if q == qubit_idx else _I2 for q in range(n_qubits)]
    return _kron_chain(ops)


def cnot_lifted(
    control: int, target: int, n_qubits: int
) -> NDArray[np.complex128]:
    """``CNOT_{control, target}`` lifted to ``2ⁿ × 2ⁿ``.

    Convention: qubit ``0`` is the *most-significant* bit of the
    computational-basis index ``k`` (i.e. ``bit_q = (k >> (n − 1 − q)) & 1``).
    """
    if not 0 <= control < n_qubits:
        raise ValueError(f"control out of [0, {n_qubits}); got {control}")
    if not 0 <= target < n_qubits:
        raise ValueError(f"target out of [0, {n_qubits}); got {target}")
    if control == target:
        raise ValueError("control and target must differ")
    dim = 1 << n_qubits
    U = np.zeros((dim, dim), dtype=np.complex128)
    for k in range(dim):
        bits = [(k >> (n_qubits - 1 - q)) & 1 for q in range(n_qubits)]
        new_bits = list(bits)
        if bits[control] == 1:
            new_bits[target] = 1 - bits[target]
        new_k = 0
        for q, b in enumerate(new_bits):
            new_k |= b << (n_qubits - 1 - q)
        U[new_k, k] = 1.0
    return U


def hardware_efficient_ansatz(
    theta: NDArray[np.float64] | Sequence[float],
    n_qubits: int = 4,
    n_layers: int = 3,
    entangling_edges: Sequence[tuple[int, int]] | None = None,
) -> NDArray[np.complex128]:
    """Hardware-efficient ansatz: alternating ``R_z·R_x`` layers and CNOT rings.

    Per layer, for each qubit ``q``:
        ``state ← R_x(θ_{ℓ, q, 1}) · R_z(θ_{ℓ, q, 0}) · state``
    then for each ``(c, t)`` in ``entangling_edges``:
        ``state ← CNOT_{c, t} · state``.

    Parameters
    ----------
    theta : 1-D array, length ``2 · n_qubits · n_layers``
        Rotation angles (``R_z`` and ``R_x`` per qubit per layer).
    n_qubits : int, default 4
        Number of qubits.
    n_layers : int, default 3
        Number of (rotation + entangle) layers.
    entangling_edges : sequence of ``(c, t)`` pairs, optional
        Default ``[(0, 1), (1, 2), …, (n − 1, 0)]`` (a ring of CNOTs).

    Returns
    -------
    state : ndarray, shape ``(2ⁿ,)``, dtype complex128
        ``U(θ) |0…0⟩``.
    """
    if n_qubits < 2:
        raise ValueError(f"n_qubits must be >= 2; got {n_qubits}")
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1; got {n_layers}")
    expected_n_params = 2 * n_qubits * n_layers
    theta = np.asarray(theta, dtype=np.float64)
    if theta.size != expected_n_params:
        raise ValueError(
            f"theta has size {theta.size}; expected {expected_n_params}"
        )
    theta_grid = theta.reshape(n_layers, n_qubits, 2)

    if entangling_edges is None:
        entangling_edges = [(q, (q + 1) % n_qubits) for q in range(n_qubits)]

    dim = 1 << n_qubits
    state = np.zeros(dim, dtype=np.complex128)
    state[0] = 1.0  # |0…0⟩

    cnot_layer = np.eye(dim, dtype=np.complex128)
    for c, t in entangling_edges:
        cnot_layer = cnot_lifted(c, t, n_qubits) @ cnot_layer

    for L in range(n_layers):
        for q in range(n_qubits):
            state = _rz_lifted(q, float(theta_grid[L, q, 0]), n_qubits) @ state
            state = _rx_lifted(q, float(theta_grid[L, q, 1]), n_qubits) @ state
        state = cnot_layer @ state

    return state


# ----------------------------------------------------------------------------- #
# VQE loop                                                                       #
# ----------------------------------------------------------------------------- #


def energy_expectation(
    theta: NDArray[np.float64] | Sequence[float],
    H: NDArray[np.complex128],
    n_qubits: int = 4,
    n_layers: int = 3,
    entangling_edges: Sequence[tuple[int, int]] | None = None,
) -> float:
    """Cost function ``⟨ψ(θ) | H | ψ(θ)⟩`` (real part)."""
    psi = hardware_efficient_ansatz(theta, n_qubits, n_layers, entangling_edges)
    val = psi.conj() @ H @ psi
    return float(val.real)


def vqe(
    H: NDArray[np.complex128],
    *,
    n_qubits: int = 4,
    n_layers: int = 3,
    entangling_edges: Sequence[tuple[int, int]] | None = None,
    n_restarts: int = 8,
    method: str = "COBYLA",
    max_iter: int = 2000,
    rng: np.random.Generator | None = None,
) -> tuple[float, NDArray[np.float64]]:
    """Run VQE with multiple random restarts; return ``(E_min, θ_opt)``.

    Each restart draws ``θ ∼ Uniform[0, 2π)`` and runs
    :func:`scipy.optimize.minimize` on :func:`energy_expectation`.
    The best (lowest-``E``) result across restarts is returned.

    Parameters
    ----------
    H : ndarray, shape ``(2ⁿ, 2ⁿ)``, complex128
        Hamiltonian (Hermitian).
    n_qubits : int, default 4
    n_layers : int, default 3
    entangling_edges : sequence of ``(c, t)`` pairs, optional
        Default ring.
    n_restarts : int, default 8
    method : str, default ``"COBYLA"``
        Passed to ``scipy.optimize.minimize``.
    max_iter : int, default 2000
        Iteration cap per restart.
    rng : np.random.Generator, optional
        Default ``np.random.default_rng()``.

    Returns
    -------
    (E_min, θ_opt) : (float, ndarray)
    """
    if rng is None:
        rng = np.random.default_rng()
    if n_restarts < 1:
        raise ValueError(f"n_restarts must be >= 1; got {n_restarts}")
    n_params = 2 * n_qubits * n_layers
    best_E = float("inf")
    best_theta: NDArray[np.float64] | None = None
    for _ in range(n_restarts):
        theta0 = rng.uniform(0.0, 2.0 * np.pi, size=n_params)
        result = minimize(
            energy_expectation,
            theta0,
            args=(H, n_qubits, n_layers, entangling_edges),
            method=method,
            options={"maxiter": max_iter},
        )
        if result.fun < best_E:
            best_E = float(result.fun)
            best_theta = np.asarray(result.x, dtype=np.float64)
    assert best_theta is not None
    return best_E, best_theta


# ----------------------------------------------------------------------------- #
# Reference (exact diagonalisation)                                             #
# ----------------------------------------------------------------------------- #


def exact_eigenvalues(H: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Real eigenvalues of a Hermitian ``H`` in ascending order via ``eigh``."""
    eigvals = np.linalg.eigvalsh(H)
    return eigvals.real.astype(np.float64)


def exact_ground_state_energy(H: NDArray[np.complex128]) -> float:
    """Lowest eigenvalue of a Hermitian ``H``."""
    return float(exact_eigenvalues(H)[0])


def relative_energy_error(E_vqe: float, E_0: float, E_max: float) -> float:
    """``(E_vqe − E_0) / (E_max − E_0)`` — the spectrum-width-normalised error."""
    span = E_max - E_0
    if span == 0:
        raise ValueError("spectrum is degenerate: E_max == E_0")
    return float((E_vqe - E_0) / span)


__all__ = [
    "heisenberg_hamiltonian",
    "ring_edges",
    "frustrated_edges",
    "cnot_lifted",
    "hardware_efficient_ansatz",
    "energy_expectation",
    "vqe",
    "exact_eigenvalues",
    "exact_ground_state_energy",
    "relative_energy_error",
]
