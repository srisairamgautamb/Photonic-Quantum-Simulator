"""``hqp.singh.fsas`` — Fourier–Singh Analytic Signal representations.

Implements the 16 FSAS representations of Singh (2018) Eq. (3.3) and the
featured DCT-2 form Eq. (3.11), plus the classical Gabor Analytic Signal (GAS)
of Eq. (2.1)–(2.3) as a reference baseline.

References
----------
Singh, P. (2018). R. Soc. Open Sci. **5**: 181131.
    - Eq. (2.1):  GAS  ``z[n] = x[n] + j·x̃[n]``                          (page 3)
    - Eq. (2.2):  Hilbert-transform impulse response                      (page 3)
    - Eq. (2.3):  GAS via inverse-DFT  (the practical formula)            (page 4)
    - Eq. (3.3):  unifying definition  ``z̃_{ci} = x + j·x̃_{ci}`` (and DST dual)  (page 6)
    - Eq. (3.11): featured DCT-2 FSAS  ``z̃_{c2}[n] = x[n] + j·x̃_{c2}[n]`` (page 7)

The output dtype is **complex128** for every FSAS, matching the project
convention.

This module is *signal processing only*. The mapping to LOQC is in
``docs/bridge.md``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from hqp.singh.fqt import fcqt, fcqt2, fsqt

# ----------------------------------------------------------------------------- #
# Featured DCT-2 FSAS (Eq. 3.11)  --  the single most important call-site       #
# ----------------------------------------------------------------------------- #


def fsas_dct2(x: NDArray[np.float64]) -> NDArray[np.complex128]:
    """Featured DCT-2 Fourier–Singh Analytic Signal  --  Implements Singh 2018 Eq. (3.11).

    Returns

        z̃_{c2}[n] = x[n] + j · x̃_{c2}[n]

    where ``x̃_{c2}`` is the FCQT-2 from ``fqt.fcqt2``.

    This is the canonical "real signal → complex amplitude" rule used by
    every higher layer of ``hqp``: ``optics.modes.PhotonMode.from_real_signal``,
    the FDM AFIBF construction in ``fdm.py``, and the TFE pipeline in
    ``tfe.py`` all start here.

    Parameters
    ----------
    x : ndarray, shape ``(N,)``, dtype float64
        Real-valued input signal.

    Returns
    -------
    ndarray, shape ``(N,)``, dtype complex128
        The DCT-2 FSAS of ``x``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1:
        raise ValueError(f"fsas_dct2 expects 1-D input; got shape {x_arr.shape}")
    z = np.empty(x_arr.shape, dtype=np.complex128)
    z.real = x_arr
    z.imag = fcqt2(x_arr)
    return z


# ----------------------------------------------------------------------------- #
# Generic FSAS_ci, FSAS_si  --  Implements Singh 2018 Eq. (3.3) lines 3 and 7   #
# ----------------------------------------------------------------------------- #


def fsas_dct(i: int, x: NDArray[np.float64]) -> NDArray[np.complex128]:
    """``i``-th DCT-based FSAS  --  Singh 2018 Eq. (3.3) line 3.

        z̃_{ci}[n] = x[n] + j · x̃_{ci}[n]

    where ``x̃_{ci}`` is the FCQT-``i`` from ``fqt.fcqt``.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    z = np.empty(x_arr.shape, dtype=np.complex128)
    z.real = x_arr
    z.imag = fcqt(i, x_arr) if i != 2 else fcqt2(x_arr)
    return z


def fsas_dst(i: int, x: NDArray[np.float64]) -> NDArray[np.complex128]:
    """``i``-th DST-based FSAS  --  Singh 2018 Eq. (3.3) line 7.

        z̃_{si}[n] = x̃_{si}[n] + j · x[n]

    Note: by Singh's definition the DST-based FSAS has ``x̃_{si}`` as the
    real part and ``x`` as the imaginary part (mirror of the DCT case).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    z = np.empty(x_arr.shape, dtype=np.complex128)
    z.real = fsqt(i, x_arr)
    z.imag = x_arr
    return z


def fsas_all(x: NDArray[np.float64]) -> dict[str, NDArray[np.complex128]]:
    """All 16 FSAS representations as a dictionary.

    Keys ``"c1"..."c8"`` for the DCT-based FSAS (``z̃_{ci}``, Eq. 3.3 line 3),
    and ``"s1"..."s8"`` for the DST-based FSAS (``z̃_{si}``, Eq. 3.3 line 7).
    """
    out: dict[str, NDArray[np.complex128]] = {}
    for i in range(1, 9):
        out[f"c{i}"] = fsas_dct(i, x)
        out[f"s{i}"] = fsas_dst(i, x)
    return out


# ----------------------------------------------------------------------------- #
# Reference Gabor Analytic Signal (GAS) via Hilbert transform (Eq. 2.1–2.3)     #
# ----------------------------------------------------------------------------- #


def gas_via_idft(x: NDArray[np.float64]) -> NDArray[np.complex128]:
    """Gabor Analytic Signal via the practical IDFT formula  --  Singh 2018 Eq. (2.3).

    For a real signal of length ``N``:

      * even ``N``: ``z[n] = X[0] + Σ_{k=1}^{N/2−1} 2 X[k] e^{j 2π k n / N} + X[N/2] e^{jπn}``
      * odd  ``N``: ``z[n] = X[0] + Σ_{k=1}^{(N−1)/2} 2 X[k] e^{j 2π k n / N}``

    where ``X[k] = (1/N) Σ_n x[n] e^{−j 2π k n / N}`` is the DFT.

    Used as a reference baseline in tests; the FSAS in Eq. (3.11) is the
    primary representation used everywhere else.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    N = x_arr.size
    X = np.fft.fft(x_arr) / N  # the (1/N)·Σ form Singh uses
    z = np.zeros(N, dtype=np.complex128)
    if N % 2 == 0:
        # k = 0 (DC), k = 1..N/2-1 (positive frequencies, doubled), k = N/2 (Nyquist)
        z += X[0]
        for k in range(1, N // 2):
            z += 2.0 * X[k] * np.exp(1j * 2.0 * np.pi * k * np.arange(N) / N)
        z += X[N // 2] * np.exp(1j * np.pi * np.arange(N))  # exp(jπn) = (-1)^n
    else:
        z += X[0]
        for k in range(1, (N - 1) // 2 + 1):
            z += 2.0 * X[k] * np.exp(1j * 2.0 * np.pi * k * np.arange(N) / N)
    return z


def gas_via_ht(x: NDArray[np.float64]) -> NDArray[np.complex128]:
    """Gabor Analytic Signal via Hilbert transform  --  Singh 2018 Eq. (2.1) + scipy.

    ``z[n] = x[n] + j · HT{x}[n]``. Uses ``scipy.signal.hilbert`` as the
    closest practical realisation of Eq. (2.2) (the explicit kernel in
    Eq. (2.2) is non-causal and infinite-support, so we follow the paper's
    advice on p. 4 to use the IDFT form instead).
    """
    from scipy.signal import hilbert  # local import: optional dep

    return np.asarray(hilbert(np.asarray(x, dtype=np.float64)), dtype=np.complex128)


__all__ = [
    "fsas_dct2",
    "fsas_dct",
    "fsas_dst",
    "fsas_all",
    "gas_via_idft",
    "gas_via_ht",
]
