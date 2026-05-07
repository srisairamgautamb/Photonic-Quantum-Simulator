"""``hqp.analysis`` — Phase 7 (FDM-TFE pipeline, classical-sim bounds, SOQCS bench).

Phase 7 ships:
- ``tfe_pipeline.py`` — FDM + TFE end-to-end "decompose-and-spectrogram".
- ``classical_simulability.py`` — Rahimi-Keshari–Ralph–Caves 2016
  sufficient classical-simulability criterion.
- ``soqcs_crosscheck.py`` — agreement checks against canonical
  hand-computable LOQC references (HOM, 3-photon DFT).
"""

from __future__ import annotations

from hqp.analysis.classical_simulability import (
    is_classically_tractable,
    max_efficiency_for_classical_regime,
)
from hqp.analysis.soqcs_crosscheck import (
    crosscheck_canonical_distributions,
    dft_unitary,
    hong_ou_mandel_distribution,
    hong_ou_mandel_reference,
    three_photon_dft_distribution,
    three_photon_dft_reference,
)
from hqp.analysis.tfe_pipeline import (
    TFEPipelineResult,
    chirp_acceptance,
    chirp_ridge_relative_mae,
    chirp_signal,
    dominant_ridge,
    tfe_pipeline_fsas,
)

__all__ = [
    "TFEPipelineResult",
    "tfe_pipeline_fsas",
    "dominant_ridge",
    "chirp_ridge_relative_mae",
    "chirp_signal",
    "chirp_acceptance",
    "is_classically_tractable",
    "max_efficiency_for_classical_regime",
    "hong_ou_mandel_distribution",
    "hong_ou_mandel_reference",
    "dft_unitary",
    "three_photon_dft_distribution",
    "three_photon_dft_reference",
    "crosscheck_canonical_distributions",
]
