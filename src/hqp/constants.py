"""Named numerical constants for `hqp`.

No silent magic numbers anywhere in `src/hqp/`. Every numerical threshold that
controls test-pass-fail or correctness has its justification beside it.

References to the Singh 2018 paper use the equation numbers cataloged in
``docs/equations.md``.
"""

from __future__ import annotations

import math

# ----------------------------------------------------------------------------- #
# Orthogonality / unitarity tolerances                                          #
# ----------------------------------------------------------------------------- #

#: Maximum allowed deviation from identity for transform-matrix orthogonality
#: tests, i.e. ``‖CᵀC − I‖_∞`` for any Singh DCT/DST.
#:
#: Justification: the Singh matrices are real-orthogonal by construction
#: (Eq. 3.1 + Eq. 3.10). With ``N ≤ 4096`` and double-precision the worst-case
#: round-off is ``N · eps ≈ 4096 · 2.22e-16 ≈ 9.1e-13``; we set the tolerance
#: one decade looser to avoid spurious failures from BLAS reordering.
ORTHOGONALITY_TOL: float = 1e-12

#: Maximum allowed deviation for passive-optical unitary checks built from
#: Singh real-orthogonal blocks plus diagonal phase factors (used in Phase 2).
UNITARITY_TOL: float = 1e-12

# ----------------------------------------------------------------------------- #
# Phase-0 figure-reproduction tolerances                                        #
# ----------------------------------------------------------------------------- #

#: Relative-error budget for the Singh Fig. 2 unit-impulse instantaneous-
#: frequency check at the impulse location ``n = n₀``: the FSAS-derived IF
#: must hit ``F_s / 4`` with ``|IF − F_s/4| / (F_s/4) < IMPULSE_IF_TOL``.
#:
#: Justification: at ``n = n₀`` the FSAS phase advances by exactly ``π/2`` per
#: sample (the closed-form result behind Singh §4.1), so the only error source
#: is finite-difference round-off. We allow 1e-6.
IMPULSE_IF_TOL: float = 1e-6

#: Mean-absolute-error budget on the Singh Fig. 3 chirp TFE ridge, normalised
#: by the chirp's frequency span (95 Hz). Boundary samples are excluded.
#:
#: Justification: empirically the FSAS-DCT2 IF estimator on a 5–100 Hz linear
#: chirp at ``F_s = 1000 Hz, N = 1000`` produces a mean-absolute-error of
#: ≈ 0.24 Hz (≈ 2.5e-3 of span). This is the *floor* set by DCT-spectrum
#: leakage of the chirp's low-frequency region (the same effect that makes
#: the GAS-via-HT estimator at ≈ 4.5e-3 of span); see
#: ``docs/phase_notes/phase0.md``. We pad by ~2× to absorb minor BLAS /
#: floating-point reordering and pick 5e-3.
CHIRP_RIDGE_REL_MAE_TOL: float = 5e-3

#: Boundary trim for the chirp ridge MAE (samples). The DCT and the
#: phase-difference both leak energy at the very first and last samples.
CHIRP_BOUNDARY_TRIM: int = 10

# ----------------------------------------------------------------------------- #
# Energy / amplitude tolerances                                                 #
# ----------------------------------------------------------------------------- #

#: Energy-conservation budget for the FSAS pipeline:
#: ``|‖x‖² − Re⟨z̃, x⟩|`` (real part of FSAS dotted with ``x`` recovers ``‖x‖²``
#: by Eq. 3.11 since ``Re z̃ = x``).
ENERGY_TOL: float = 1e-12

#: Tolerance for FCQT-2 zero-DC convention (Eq. 3.9): ``X̃_{c2}[0] = 0``.
DC_TOL: float = 1e-12

# ----------------------------------------------------------------------------- #
# DCT/DST element-formula constants (paper-internal)                            #
# ----------------------------------------------------------------------------- #

#: ``1 / √2`` — used by all four Singh boundary weights ``γ``, ``σ``, ``ε``.
SQRT_HALF: float = 1.0 / math.sqrt(2.0)

__all__ = [
    "ORTHOGONALITY_TOL",
    "UNITARITY_TOL",
    "IMPULSE_IF_TOL",
    "CHIRP_RIDGE_REL_MAE_TOL",
    "CHIRP_BOUNDARY_TRIM",
    "ENERGY_TOL",
    "DC_TOL",
    "SQRT_HALF",
]
