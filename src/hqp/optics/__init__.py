"""``hqp.optics`` — Phase 1–4 LOQC layer (modes, gates, Fock space, KLM).

Phase 1 ships ``modes.py`` with ``PhotonMode`` and ``MultiMode``.
Phase 2 ships ``gates.py`` with ``PhaseShifter``, ``BeamSplitter``, ``MZI``,
and the Reck triangular factorisation.
Phase 3 ships ``fock.py`` with ``FockState``, the Ryser ``permanent``,
``apply_unitary`` (passive-optical pushforward), and creation/annihilation
operators.
Phase 4 adds KLM gates.
"""

from __future__ import annotations

from hqp.optics.fock import (
    FockState,
    annihilation_op,
    apply_unitary,
    creation_op,
    fock_dim,
    permanent,
)
from hqp.optics.gates import (
    BeamSplitter,
    Gate,
    MZI,
    PhaseShifter,
    compose_gates,
    reck_decomposition,
)
from hqp.optics.modes import MultiMode, PhotonMode

__all__ = [
    "PhotonMode",
    "MultiMode",
    "Gate",
    "PhaseShifter",
    "BeamSplitter",
    "MZI",
    "compose_gates",
    "reck_decomposition",
    "FockState",
    "fock_dim",
    "permanent",
    "apply_unitary",
    "creation_op",
    "annihilation_op",
]
