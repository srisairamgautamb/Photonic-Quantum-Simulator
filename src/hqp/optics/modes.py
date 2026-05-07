"""``hqp.optics.modes`` — Phase-1 photonic-mode wrappers built on Phase-0 FSAS.

A ``PhotonMode`` is, internally, a single Fourier–Singh Analytic Signal
``z̃_{c2}[n]`` (Singh 2018 Eq. 3.11) plus a small metadata header (sampling
frequency). A ``MultiMode`` is a container of ``M`` such modes sharing a
common time grid, stored compactly as an ``M × N`` ``complex128`` array.

The interpretive bridge from "FSAS signal" to "optical mode amplitude" is
documented in ``docs/bridge.md``. This file keeps that bridge thin: nothing
here invokes bosonic statistics or photon-number measurements — those belong
to ``hqp.optics.fock`` (Phase 3, NEW code) and ``hqp.algorithms`` (Phase 4–6).

References
----------
Singh, P. (2018) R. Soc. Open Sci. **5**: 181131  --  Eq. (3.11) (page 7) is the
canonical "real signal → complex mode amplitude" rule used here.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from hqp.constants import ENERGY_TOL
from hqp.singh.fsas import fsas_dct2
from hqp.singh.tfe import (
    instantaneous_amplitude,
    instantaneous_frequency,
    instantaneous_phase,
)

PhaseDiffMode = Literal["ffd", "bfd", "cfd"]


# ----------------------------------------------------------------------------- #
# PhotonMode — single mode                                                       #
# ----------------------------------------------------------------------------- #


@dataclass(eq=False)
class PhotonMode:
    """A single photonic mode wrapping one FSAS signal.

    Attributes
    ----------
    z : ndarray, shape ``(N,)``, dtype complex128
        The FSAS amplitude ``z̃_{c2}[n]`` of this mode (Singh Eq. 3.11). The
        real part is the wrapped real signal, the imaginary part is its
        FCQT-2 quadrature partner.
    fs : float
        Sampling frequency in Hz. Used to convert IF from rad/sample to Hz
        and to expose a time grid via :pyattr:`t`.

    Notes
    -----
    The ``PhotonMode`` is a thin value type: equality compares ``z`` and ``fs``
    bit-for-bit. For numerical-equivalence checks use :py:meth:`isclose`.
    """

    z: NDArray[np.complex128]
    fs: float = field(default=1.0)

    # Construction guards ----------------------------------------------------- #

    def __post_init__(self) -> None:
        z = np.asarray(self.z)
        if z.ndim != 1:
            raise ValueError(f"PhotonMode requires 1-D z; got shape {z.shape}")
        if z.size < 1:
            raise ValueError("PhotonMode requires non-empty z")
        if z.dtype != np.complex128:
            z = z.astype(np.complex128, copy=True)
        self.z = z
        if self.fs <= 0.0:
            raise ValueError(f"PhotonMode.fs must be > 0; got {self.fs}")

    # Factories ---------------------------------------------------------------- #

    @classmethod
    def vacuum(cls, N: int, fs: float = 1.0) -> "PhotonMode":
        """The vacuum mode: an ``N``-sample all-zero FSAS.

        Vacuum carries zero energy and has undefined IA/IF; its ``amplitude``
        is the zero array.
        """
        if N < 1:
            raise ValueError(f"vacuum requires N >= 1; got {N}")
        return cls(z=np.zeros(N, dtype=np.complex128), fs=float(fs))

    @classmethod
    def single_photon(cls, N: int, n0: int, fs: float = 1.0) -> "PhotonMode":
        """Single-photon injection: impulse ``δ[n − n₀]`` pushed through FSAS.

        The resulting FSAS satisfies (Singh §4.1):
            * ``Re(z) = δ[n − n₀]``  (the impulse itself).
            * ``Im(z) = x̃_{c2}``     (FCQT-2 of the impulse).
            * ``IA[n₀] = 1``          (peak at the injection time).
            * ``IF[n₀] = F_s / 4``    (the band-limited Hilbert pair).

        Parameters
        ----------
        N : int
            Number of time-domain samples.
        n0 : int
            Injection sample index, ``0 ≤ n₀ < N``.
        fs : float, default 1.0
            Sampling frequency in Hz.
        """
        if N < 1:
            raise ValueError(f"single_photon requires N >= 1; got {N}")
        if not 0 <= n0 < N:
            raise ValueError(f"single_photon requires 0 <= n0 < N; got n0={n0}, N={N}")
        x = np.zeros(N, dtype=np.float64)
        x[n0] = 1.0
        return cls(z=fsas_dct2(x), fs=float(fs))

    @classmethod
    def from_real_signal(
        cls,
        x: NDArray[np.float64] | Sequence[float],
        fs: float = 1.0,
    ) -> "PhotonMode":
        """Wrap an arbitrary real signal as a ``PhotonMode`` via Singh Eq. (3.11)."""
        x_arr = np.asarray(x, dtype=np.float64)
        return cls(z=fsas_dct2(x_arr), fs=float(fs))

    # Properties --------------------------------------------------------------- #

    @property
    def N(self) -> int:
        """Number of time-domain samples."""
        return int(self.z.size)

    @property
    def dt(self) -> float:
        """Sampling interval in seconds (``1 / fs``)."""
        return 1.0 / self.fs

    @property
    def t(self) -> NDArray[np.float64]:
        """Time grid ``[0, dt, 2 dt, …, (N−1) dt]``."""
        return np.arange(self.N, dtype=np.float64) / self.fs

    @property
    def amplitude(self) -> NDArray[np.float64]:
        """Instantaneous amplitude ``|z[n]|``  --  Singh Eq. (2.4b)."""
        return instantaneous_amplitude(self.z)

    @property
    def phase(self) -> NDArray[np.float64]:
        """Instantaneous phase ``arg(z[n])``  --  Singh Eq. (2.4c)."""
        return instantaneous_phase(self.z)

    @property
    def energy(self) -> float:
        """Energy  ``Σ |z[n]|² = ‖z‖²``."""
        return float(np.vdot(self.z, self.z).real)

    @property
    def is_vacuum(self) -> bool:
        """``True`` iff the FSAS is identically zero."""
        return bool(np.all(self.z == 0))

    def instantaneous_frequency(
        self,
        *,
        mode: PhaseDiffMode = "cfd",
        unwrap: bool = True,
    ) -> NDArray[np.float64]:
        """Instantaneous frequency in Hz  --  delegates to ``hqp.singh.tfe``."""
        return instantaneous_frequency(self.z, fs=self.fs, mode=mode, unwrap=unwrap)

    # Mutators returning new instances ---------------------------------------- #

    def apply_phase(self, phi: float) -> "PhotonMode":
        """Apply a global phase ``e^{j φ}`` to the FSAS, returning a new mode.

        Used in Phase 2 to implement the single-mode phase shifter ``PS(φ)``.
        """
        new_z = self.z * np.exp(1j * float(phi))
        return PhotonMode(z=new_z, fs=self.fs)

    def scale(self, alpha: complex) -> "PhotonMode":
        """Multiply the FSAS by a complex scalar ``α``, returning a new mode."""
        return PhotonMode(z=self.z * complex(alpha), fs=self.fs)

    # Comparison --------------------------------------------------------------- #

    def isclose(self, other: "PhotonMode", *, atol: float = ENERGY_TOL) -> bool:
        """Numerical equivalence: same ``fs`` and ``z`` close to ``atol``."""
        if not isinstance(other, PhotonMode):
            return NotImplemented  # type: ignore[return-value]
        return (
            self.N == other.N
            and self.fs == other.fs
            and bool(np.allclose(self.z, other.z, atol=atol, rtol=0))
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PhotonMode):
            return NotImplemented
        return (
            self.fs == other.fs
            and self.N == other.N
            and bool(np.array_equal(self.z, other.z))
        )

    # Algebra ------------------------------------------------------------------ #

    def __add__(self, other: "PhotonMode") -> "PhotonMode":
        """Coherent superposition ``z₁ + z₂`` of two modes (same ``N`` and ``fs``)."""
        self._check_compatible(other)
        return PhotonMode(z=self.z + other.z, fs=self.fs)

    def __sub__(self, other: "PhotonMode") -> "PhotonMode":
        self._check_compatible(other)
        return PhotonMode(z=self.z - other.z, fs=self.fs)

    def __mul__(self, alpha: complex | float | int) -> "PhotonMode":
        return self.scale(alpha)

    __rmul__ = __mul__

    def __neg__(self) -> "PhotonMode":
        return PhotonMode(z=-self.z, fs=self.fs)

    def __len__(self) -> int:
        return self.N

    def __repr__(self) -> str:
        tag = "vacuum" if self.is_vacuum else f"E={self.energy:.4f}"
        return f"PhotonMode(N={self.N}, fs={self.fs}, {tag})"

    # Internal ---------------------------------------------------------------- #

    def _check_compatible(self, other: "PhotonMode") -> None:
        if not isinstance(other, PhotonMode):
            raise TypeError(f"expected PhotonMode, got {type(other).__name__}")
        if self.N != other.N:
            raise ValueError(f"length mismatch: {self.N} vs {other.N}")
        if self.fs != other.fs:
            raise ValueError(f"sampling-frequency mismatch: {self.fs} vs {other.fs}")


# ----------------------------------------------------------------------------- #
# MultiMode — M-mode container                                                  #
# ----------------------------------------------------------------------------- #


@dataclass(eq=False)
class MultiMode:
    """``M`` photonic modes sharing a time grid, stored as an ``M × N`` array.

    Attributes
    ----------
    Z : ndarray, shape ``(M, N)``, dtype complex128
        Stacked FSAS amplitudes; row ``i`` is mode ``i``'s ``z̃_{c2}``.
    fs : float
        Common sampling frequency in Hz.
    """

    Z: NDArray[np.complex128]
    fs: float = field(default=1.0)

    # Construction ------------------------------------------------------------- #

    def __post_init__(self) -> None:
        Z = np.asarray(self.Z)
        if Z.ndim != 2:
            raise ValueError(f"MultiMode requires 2-D Z; got shape {Z.shape}")
        if Z.shape[0] < 1 or Z.shape[1] < 1:
            raise ValueError(f"MultiMode requires non-empty Z; got shape {Z.shape}")
        if Z.dtype != np.complex128:
            Z = Z.astype(np.complex128, copy=True)
        self.Z = Z
        if self.fs <= 0.0:
            raise ValueError(f"MultiMode.fs must be > 0; got {self.fs}")

    # Factories ---------------------------------------------------------------- #

    @classmethod
    def vacuum(cls, M: int, N: int, fs: float = 1.0) -> "MultiMode":
        """All-zero ``M × N`` MultiMode (the multi-mode vacuum)."""
        if M < 1:
            raise ValueError(f"vacuum requires M >= 1; got {M}")
        if N < 1:
            raise ValueError(f"vacuum requires N >= 1; got {N}")
        return cls(Z=np.zeros((M, N), dtype=np.complex128), fs=float(fs))

    @classmethod
    def from_modes(cls, modes: Iterable[PhotonMode]) -> "MultiMode":
        """Stack a list of ``PhotonMode`` instances into a single MultiMode.

        All modes must share the same ``N`` and ``fs``.
        """
        modes_list = list(modes)
        if not modes_list:
            raise ValueError("from_modes requires at least one PhotonMode")
        N = modes_list[0].N
        fs = modes_list[0].fs
        for k, m in enumerate(modes_list[1:], start=1):
            if m.N != N:
                raise ValueError(f"mode {k} has N={m.N}, expected {N}")
            if m.fs != fs:
                raise ValueError(f"mode {k} has fs={m.fs}, expected {fs}")
        Z = np.stack([m.z for m in modes_list], axis=0)
        return cls(Z=Z, fs=fs)

    @classmethod
    def with_single_photon(
        cls,
        M: int,
        N: int,
        mode_idx: int,
        n0: int,
        fs: float = 1.0,
    ) -> "MultiMode":
        """Multi-mode vacuum with one photon injected into mode ``mode_idx`` at ``n₀``."""
        if not 0 <= mode_idx < M:
            raise ValueError(f"mode_idx out of range [0, {M}); got {mode_idx}")
        out = cls.vacuum(M, N, fs)
        out.Z[mode_idx, :] = PhotonMode.single_photon(N, n0, fs).z
        return out

    # Properties --------------------------------------------------------------- #

    @property
    def M(self) -> int:
        """Number of modes."""
        return int(self.Z.shape[0])

    @property
    def N(self) -> int:
        """Number of time-domain samples."""
        return int(self.Z.shape[1])

    @property
    def total_energy(self) -> float:
        """Total energy summed over all modes."""
        return float(np.vdot(self.Z.ravel(), self.Z.ravel()).real)

    def mode(self, i: int) -> PhotonMode:
        """Return mode ``i`` as a ``PhotonMode`` (view, not copy)."""
        if not 0 <= i < self.M:
            raise IndexError(f"mode index out of range [0, {self.M}); got {i}")
        return PhotonMode(z=self.Z[i], fs=self.fs)

    def modes(self) -> list[PhotonMode]:
        """Return all modes as a list of ``PhotonMode``."""
        return [self.mode(i) for i in range(self.M)]

    # Container protocol ------------------------------------------------------- #

    def __len__(self) -> int:
        return self.M

    def __getitem__(self, i: int) -> PhotonMode:
        return self.mode(i)

    def __iter__(self):  # type: ignore[no-untyped-def]
        for i in range(self.M):
            yield self.mode(i)

    # Comparison --------------------------------------------------------------- #

    def isclose(self, other: "MultiMode", *, atol: float = ENERGY_TOL) -> bool:
        """Numerical equivalence to ``atol``."""
        if not isinstance(other, MultiMode):
            return NotImplemented  # type: ignore[return-value]
        return (
            self.M == other.M
            and self.N == other.N
            and self.fs == other.fs
            and bool(np.allclose(self.Z, other.Z, atol=atol, rtol=0))
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MultiMode):
            return NotImplemented
        return (
            self.fs == other.fs
            and self.Z.shape == other.Z.shape
            and bool(np.array_equal(self.Z, other.Z))
        )

    def __repr__(self) -> str:
        return f"MultiMode(M={self.M}, N={self.N}, fs={self.fs}, total_E={self.total_energy:.4f})"


__all__ = ["PhotonMode", "MultiMode"]
