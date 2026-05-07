"""Hippocampus Quantum Photonic (``hqp``).

A CPU-based Linear Optical Quantum Computing simulator whose
numerical core is implemented from the Singh 2018 framework
(FQT/FSAS/FDM/TFE) — see ``docs/equations.md`` and ``docs/bridge.md``.

The Singh paper is pure signal processing; the LOQC interpretation
lives strictly above ``hqp.singh`` in ``hqp.optics``,
``hqp.algorithms``, and ``hqp.analysis``.

Top-level convenience exports
-----------------------------
- :class:`hqp.PhotonicCircuit` — Qiskit-style circuit builder
  (``hqp.simulator.PhotonicCircuit``).
- :func:`hqp.haar_unitary`, :func:`hqp.boson_sampling_distribution`,
  :func:`hqp.boson_sampling_sample` — BosonSampling primitives.
- :func:`hqp.scaling_table` — photon-count → cost / Hilbert-dim
  scaling demo.

Example
-------
>>> import hqp
>>> qc = hqp.PhotonicCircuit(n_qubits=2)
>>> qc.h(0).cnot(0, 1)
>>> qc.run(shots=1000, seed=0xCAFE)
{(0, 0): ..., (1, 1): ...}
"""

from __future__ import annotations

from hqp.algorithms.boson_sampling import (
    boson_sampling_distribution,
    boson_sampling_sample,
    haar_unitary,
)
from hqp.benchmark import (
    equivalent_qubit_count,
    format_scaling_table,
    hilbert_dim,
    permanent_cost,
    scaling_table,
    total_simulation_cost,
)
from hqp.simulator import PhotonicCircuit

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "PhotonicCircuit",
    "haar_unitary",
    "boson_sampling_distribution",
    "boson_sampling_sample",
    "hilbert_dim",
    "permanent_cost",
    "equivalent_qubit_count",
    "total_simulation_cost",
    "scaling_table",
    "format_scaling_table",
]
