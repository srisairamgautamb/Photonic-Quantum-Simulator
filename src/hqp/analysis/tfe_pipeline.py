"""``hqp.analysis.tfe_pipeline`` — Phase-7 FDM + TFE pipeline.

End-to-end pipeline that combines

- Phase-0 :func:`hqp.singh.fdm.fdm_dct_fsas` (Singh 2018 Algorithm 1)
- Phase-0 :func:`hqp.singh.tfe.tfe_fsas_fdm` (Singh 2018 Eq. 3.18a)

into a single "decompose-and-spectrogram" call. The pipeline takes a
real 1-D signal, decomposes it into ``M`` Fourier-Singh analytic
intrinsic band functions (AFIBFs), and produces:

- Per-AFIBF instantaneous-frequency tracks ``f_i(t)``.
- Per-AFIBF instantaneous-amplitude envelopes ``a_i(t)``.
- The composite *TFE distribution* — a sparse `(t, f, energy)` triple
  list — which can be rasterised onto a regular ``(t, f)`` grid for
  display.

Acceptance gate (per ``docs/phase_notes/phase6.md`` §5)
-------------------------------------------------------
Reproduce the Singh Fig. 3 chirp ridge (5–100 Hz linear chirp at
``F_s = 1000 Hz``, ``N = 1000``) to ``CHIRP_RIDGE_REL_MAE_TOL = 5e-3``
relative to the chirp's frequency span (95 Hz). The dominant TFE
ridge is identified per time sample as the AFIBF with the largest
instantaneous amplitude; its instantaneous frequency is then
compared against the analytical chirp law
``f(t) = 5 + 95 · t / T``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from hqp.constants import CHIRP_BOUNDARY_TRIM, CHIRP_RIDGE_REL_MAE_TOL
from hqp.singh.fdm import Band, fdm_dct_fsas
from hqp.singh.tfe import (
    instantaneous_amplitude,
    instantaneous_frequency,
)


# ----------------------------------------------------------------------------- #
# Pipeline output container                                                     #
# ----------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TFEPipelineResult:
    """Output of :func:`tfe_pipeline_fsas`.

    Attributes
    ----------
    afibfs : list of complex128 arrays, length ``M``
        The per-band AFIBF ``z̃_{c2, i}[n]``.
    bands : list of ``(low, high)`` tuples, length ``M``
        DCT-bin band boundaries.
    fs : float
        Sampling frequency (Hz).
    t : ndarray, shape ``(N,)``, float64
        Time grid ``[0, dt, …, (N − 1) dt]``.
    f_per_band : ndarray, shape ``(M, N)``, float64
        Instantaneous frequency per band (Hz). Computed via CFD with
        unwrap.
    a_per_band : ndarray, shape ``(M, N)``, float64
        Instantaneous amplitude per band.
    """

    afibfs: list[NDArray[np.complex128]]
    bands: list[Band]
    fs: float
    t: NDArray[np.float64]
    f_per_band: NDArray[np.float64]
    a_per_band: NDArray[np.float64]

    @property
    def M(self) -> int:
        """Number of AFIBFs."""
        return len(self.afibfs)

    @property
    def N(self) -> int:
        """Number of samples per AFIBF."""
        return self.afibfs[0].size if self.afibfs else 0


def tfe_pipeline_fsas(
    x: NDArray[np.float64],
    fs: float,
    *,
    M: int = 8,
    mode: str = "dyadic",
) -> TFEPipelineResult:
    """Decompose ``x`` into ``M`` AFIBFs and compute per-band IF / IA tracks.

    Parameters
    ----------
    x : 1-D real array, length ``N``
    fs : float
        Sampling frequency (Hz).
    M : int, default 8
        Number of AFIBFs.
    mode : {"dyadic", "equal", "equal_energy"}, default "dyadic"
        Cut-off scheme passed through to
        :func:`hqp.singh.fdm.fdm_dct_fsas`.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1:
        raise ValueError(f"TFE pipeline expects 1-D input; got shape {x_arr.shape}")
    if fs <= 0.0:
        raise ValueError(f"fs must be > 0; got {fs}")

    afibfs, bands = fdm_dct_fsas(x_arr, M=M, mode=mode)  # type: ignore[arg-type]
    N = x_arr.size
    t = np.arange(N, dtype=np.float64) / fs
    f_per_band = np.empty((M, N), dtype=np.float64)
    a_per_band = np.empty((M, N), dtype=np.float64)
    for i, z in enumerate(afibfs):
        f_per_band[i] = instantaneous_frequency(z, fs=fs, mode="cfd", unwrap=True)
        a_per_band[i] = instantaneous_amplitude(z)
    return TFEPipelineResult(
        afibfs=afibfs,
        bands=bands,
        fs=float(fs),
        t=t,
        f_per_band=f_per_band,
        a_per_band=a_per_band,
    )


# ----------------------------------------------------------------------------- #
# Ridge extraction                                                              #
# ----------------------------------------------------------------------------- #


def dominant_ridge(result: TFEPipelineResult) -> NDArray[np.float64]:
    """Per-time-sample dominant-AFIBF instantaneous-frequency ridge.

    For each time sample ``n``, picks the AFIBF index ``i*`` with the
    largest ``a_per_band[i*, n]`` and returns ``f_per_band[i*, n]``.
    """
    idx = np.argmax(result.a_per_band, axis=0)
    return np.asarray(
        [result.f_per_band[idx[n], n] for n in range(result.N)],
        dtype=np.float64,
    )


def chirp_ridge_relative_mae(
    f_observed: NDArray[np.float64],
    f_target: NDArray[np.float64],
    span: float,
    *,
    boundary_trim: int = CHIRP_BOUNDARY_TRIM,
) -> float:
    """Relative MAE of an observed IF track vs an analytical target.

    Excludes ``boundary_trim`` samples from each end (the DCT-FDM
    boundary effects are independent of the underlying physics; see
    Phase 0 finding F0.4).
    """
    if f_observed.shape != f_target.shape:
        raise ValueError(
            f"shape mismatch: observed {f_observed.shape}, target {f_target.shape}"
        )
    if span <= 0.0:
        raise ValueError(f"span must be > 0; got {span}")
    sl = slice(boundary_trim, f_observed.size - boundary_trim)
    err = np.abs(f_observed[sl] - f_target[sl]).mean()
    return float(err / span)


# ----------------------------------------------------------------------------- #
# Phase-0 chirp acceptance gate                                                 #
# ----------------------------------------------------------------------------- #


def chirp_signal(
    *,
    f0: float = 5.0,
    f1: float = 100.0,
    fs: float = 1000.0,
    N: int = 1000,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Generate a linear-chirp test signal ``f0 → f1`` and its analytical IF law.

    Returns
    -------
    x : 1-D float64 array, length ``N``
        ``cos(2 π · phase(t))`` with ``phase(t) = f0 t + (f1 − f0) t² / (2 T)``.
    f_target : 1-D float64 array, length ``N``
        ``f0 + (f1 − f0) · t / T`` — the analytical instantaneous frequency.
    """
    T = N / fs
    t = np.arange(N, dtype=np.float64) / fs
    phase = 2.0 * np.pi * (f0 * t + 0.5 * (f1 - f0) * t * t / T)
    return np.cos(phase), f0 + (f1 - f0) * t / T


def chirp_acceptance(
    *,
    M: int = 1,
    f0: float = 5.0,
    f1: float = 100.0,
    fs: float = 1000.0,
    N: int = 1000,
) -> float:
    """Run the chirp through the TFE pipeline and report the relative-MAE.

    Returns the rel-MAE of the dominant ridge against the analytical
    chirp-IF law, normalised by the span ``|f1 − f0|``.

    The default ``M = 1`` is the single-band FSAS path (equivalent to
    Phase-0's :func:`hqp.singh.fsas.fsas_dct2` followed by
    :func:`hqp.singh.tfe.instantaneous_frequency`), which is the
    setting Singh's Fig. 3 reproduces and the
    :data:`hqp.constants.CHIRP_RIDGE_REL_MAE_TOL` tolerance was chosen
    for. Larger ``M`` adds FDM band-switching artefacts that push the
    rel-MAE up to ``~1e-2`` — informative for spectrograms but not
    suitable as a chirp-ridge acceptance gate (see Phase-7 finding
    F7.1 in ``docs/findings.md``).
    """
    x, f_target = chirp_signal(f0=f0, f1=f1, fs=fs, N=N)
    result = tfe_pipeline_fsas(x, fs=fs, M=M, mode="dyadic")
    f_ridge = dominant_ridge(result)
    return chirp_ridge_relative_mae(
        f_ridge, f_target, span=abs(f1 - f0)
    )


__all__ = [
    "TFEPipelineResult",
    "tfe_pipeline_fsas",
    "dominant_ridge",
    "chirp_ridge_relative_mae",
    "chirp_signal",
    "chirp_acceptance",
    "CHIRP_RIDGE_REL_MAE_TOL",
]
