"""``hqp.singh`` — pure Singh 2018 mathematical core.

This subpackage implements the entire signal-processing apparatus of:

    Singh, P. (2018). *Novel Fourier Quadrature Transforms and Analytic Signal
    Representations for Nonlinear and Non-stationary Time-series Analysis.*
    R. Soc. Open Sci. **5**: 181131.

Modules
-------
``dct_dst``  : the eight ``C_i`` and eight ``S_i`` transform matrices  --  Eq. (3.1)
``tilde``    : the eight ``S̃_i`` and eight ``C̃_i`` companion matrices  --  Eq. (3.2)
``fqt``      : the eight FCQTs and eight FSQTs                         --  Eq. (3.3), (3.7)
``fsas``     : the 16 Fourier–Singh Analytic Signal representations    --  Eq. (3.11)
``fdm``      : the DCT-FDM Algorithm 1 (zero-phase filter bank)        --  Algorithm 1, p. 9
``tfe``      : instantaneous amplitude / frequency / energy             --  Eq. (2.4), (2.5), (2.6), (3.18)

Honesty rule
------------
Nothing in this subpackage may import from ``hqp.optics`` or ``hqp.algorithms``.
The mapping from Singh's signal-processing language to Linear Optical Quantum
Computing terminology is strictly an upper-layer concern; see ``docs/bridge.md``.
"""

from __future__ import annotations

from hqp.singh import dct_dst, fdm, fqt, fsas, tfe, tilde

__all__ = ["dct_dst", "tilde", "fqt", "fsas", "fdm", "tfe"]
