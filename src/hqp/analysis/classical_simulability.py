"""``hqp.analysis.classical_simulability`` — Phase-7 Rahimi-Keshari boundary.

Implementation of the Rahimi-Keshari–Ralph–Caves (2016) sufficient
condition for *efficient classical simulability* of a Boson-Sampling
experiment with photon loss and dark counts. Their main theorem
(Phys. Rev. X **6**, 021039, Eq. 19) states roughly that a passive
linear-optical experiment with single-photon Fock-state inputs and
detection efficiency ``η`` per mode and dark-count rate ``ν`` per
mode is classically simulable when

.. math::

    \\eta \\leq \\frac{1}{1 + 2 \\nu / n},

with ``n`` the photon number per detection window.

This module:

- :func:`is_classically_tractable` — returns ``True`` when the
  Rahimi-Keshari Eq. 19 inequality holds for the supplied parameters.
- :func:`max_efficiency_for_classical_regime` — solves Eq. 19 for the
  detection-efficiency threshold.

The criterion is *sufficient* but not necessary: if it returns
``False`` the experiment may still be classically simulable, just
not by the specific protocol Rahimi-Keshari construct (a
positive-P-function sampler).

Honesty
-------
The Phase-5 BosonSampling implementation in
:mod:`hqp.algorithms.boson_sampling` is *noiseless*: it has unit
detection efficiency and zero dark counts. The Rahimi-Keshari
threshold therefore does not apply directly to that simulator —
it applies to *real* experiments. We expose the threshold here as a
research utility for predicting when a noisy implementation crosses
into the classical regime, *not* as a check on this codebase's own
output.

References
----------
- Rahimi-Keshari, S., Ralph, T. C., Caves, C. M. (2016).
  *Sufficient Conditions for Efficient Classical Simulation of
  Quantum Optics.* Phys. Rev. X **6**, 021039.
"""

from __future__ import annotations


def max_efficiency_for_classical_regime(
    n_photons: int,
    dark_count_rate: float,
) -> float:
    """Detection-efficiency threshold ``η_th`` from Rahimi-Keshari Eq. 19.

    For a Boson-Sampling experiment with ``n_photons`` and
    per-mode dark-count rate ``ν = dark_count_rate``, the experiment
    is classically simulable when

    .. math::

        \\eta \\leq \\eta_{\\text{th}} = \\frac{1}{1 + 2 \\nu / n}.

    Parameters
    ----------
    n_photons : int
        Total photon number ``n ≥ 1``.
    dark_count_rate : float
        Dark counts per mode per detection window ``ν ≥ 0``.

    Returns
    -------
    eta_th : float
        Threshold detection efficiency in ``[0, 1]``. As ``ν → 0``
        the threshold tends to ``1`` (any efficiency simulable —
        but only when there is no quantum signal); as ``ν → ∞`` it
        tends to ``0``.
    """
    if n_photons < 1:
        raise ValueError(f"n_photons must be >= 1; got {n_photons}")
    if dark_count_rate < 0.0:
        raise ValueError(f"dark_count_rate must be >= 0; got {dark_count_rate}")
    return 1.0 / (1.0 + 2.0 * dark_count_rate / n_photons)


def is_classically_tractable(
    n_photons: int,
    detection_efficiency: float,
    dark_count_rate: float,
) -> bool:
    """``True`` iff Rahimi-Keshari Eq. 19 holds for ``(η, ν, n)``.

    Parameters
    ----------
    n_photons : int
        Total photon number.
    detection_efficiency : float
        Per-mode detection efficiency ``η ∈ [0, 1]``.
    dark_count_rate : float
        Per-mode per-window dark-count rate ``ν ≥ 0``.
    """
    if not 0.0 <= detection_efficiency <= 1.0:
        raise ValueError(
            f"detection_efficiency must be in [0, 1]; got {detection_efficiency}"
        )
    eta_th = max_efficiency_for_classical_regime(n_photons, dark_count_rate)
    return detection_efficiency <= eta_th


__all__ = [
    "max_efficiency_for_classical_regime",
    "is_classically_tractable",
]
