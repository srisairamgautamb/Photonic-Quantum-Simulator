"""``hqp.algorithms`` — Phase 4–6 (KLM gates, BosonSampling, VQE Heisenberg).

Phase 4 ships ``klm.py`` with dual-rail single-qubit gates,
partial-measurement, and the KLM CZ/CNOT linear-optical construction.
Phase 5 ships ``boson_sampling.py`` with the Aaronson–Arkhipov
exact-distribution sampler (Haar unitary, output PMF, inverse-CDF sampler).
Phase 6 ships ``vqe_heisenberg.py`` with the four-site Heisenberg
Hamiltonian, hardware-efficient ansatz, and VQE loop.
"""

from __future__ import annotations

from hqp.algorithms.boson_sampling import (
    boson_sampling_distribution,
    boson_sampling_sample,
    haar_unitary,
    output_basis_size,
    output_probability,
)
from hqp.algorithms.klm import (
    HadamardGate,
    NS1_UNITARY,
    RXGate,
    RZGate,
    XGate,
    ZGate,
    decode_dual_rail,
    dual_rail_basis_state,
    klm_cnot,
    klm_cz,
    partial_measure,
)
from hqp.algorithms.vqe_heisenberg import (
    cnot_lifted,
    energy_expectation,
    exact_eigenvalues,
    exact_ground_state_energy,
    frustrated_edges,
    hardware_efficient_ansatz,
    heisenberg_hamiltonian,
    relative_energy_error,
    ring_edges,
    vqe,
)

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
    "haar_unitary",
    "output_probability",
    "output_basis_size",
    "boson_sampling_distribution",
    "boson_sampling_sample",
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
