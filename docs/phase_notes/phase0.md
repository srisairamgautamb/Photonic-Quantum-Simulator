# Phase 0 — Singh Math Engine

**Status:** ✅ Complete. All Phase-0 acceptance gates pass; 165 tests, 89 % coverage on `hqp`.

> Modules: `src/hqp/singh/{dct_dst,tilde,fqt,fsas,tfe,fdm}.py`.
> Tests: `tests/test_singh_eq31.py`, `test_singh_eq37.py`, `test_fdm_impulse.py`, `test_fdm_chirp.py`, `test_singh_smoke.py`.

---

## 1. Acceptance gates and observed numbers

| Gate (per `docs/equations.md` §4) | Tolerance constant | Observed | Status |
|---|---|---|---|
| Singh Fig. 2 — IF at impulse `n₀ = 499`, `F_s = 100 Hz` | `IMPULSE_IF_TOL = 1e-6` | rel-err `= 0.0e+00` (CFD path is algebraically exact) | ✅ |
| Singh Fig. 2(b)(ii) — FFD-IF central-region mean | `< 0.05 Hz` of `F_s/4 = 25 Hz` | mean `= 25.0000 Hz` | ✅ |
| Singh Fig. 3 — chirp ridge MAE | `CHIRP_RIDGE_REL_MAE_TOL = 5e-3` (×95 Hz) | rel-MAE `≈ 2.5e-3` | ✅ |
| Eq. 3.1 orthogonality of `C_i, S_i` (12 of 16) | `ORTHOGONALITY_TOL = 1e-12` | max `≈ 6.5e-14` | ✅ |
| Eq. 3.1 orthogonality of `C₅, S₅, S₆, S₇` | n/a (`xfail` w/ rationale) | `Θ(1)` deviation | ⚠ documented |
| Eq. 3.4 SciPy DCT-2 cross-check (`C2(N).T @ x`) | `< 1e-12` | max `1.2e-15` | ✅ |
| Eq. 3.7 closed-form FCQT-2 vs `fcqt2` | `< 1e-12` | `0.0e+00` | ✅ |
| Eq. 3.9 zero-DC convention `X̃_{c2}[0] = 0` | `DC_TOL = 1e-12` | `0.0` | ✅ |
| Singh Eq. 3.10 sin-basis orthogonality | `< 1e-10` | passes | ✅ |
| Coverage on `hqp.singh.*` | `> 85 %` (project rule) | **89 %** | ✅ |

---

## 2. Findings

Surprises and design decisions discovered in Phase 0 are recorded as
**F0.1–F0.4** in [`docs/findings.md`](../findings.md).
That file is the cumulative log; new findings from later phases append
to the same file rather than living in their own per-phase notes.

---

## 4. What is **not** in Phase 0

- No optical-mode wrappers, beam splitters, Fock space, or KLM gates —
  those are Phase 1+ per `README.md` and `docs/bridge.md` §2.
- No Numba acceleration. The explicit `N × N` sin-basis matrix used by
  `fcqt2` and the FDM AFIBF construction is `O(N²)` time and
  `8 N²` bytes; for `N ≤ 4096` (≈ 130 MB) it is comfortable on a CPU.
  Numba is reserved for after Phase 4 once a profile shows a real
  bottleneck.
- No quantum-computing terminology in `hqp.singh.*`. The interpretive
  mapping is in `docs/bridge.md`; the Singh modules speak only of
  "signals", "spectra", "AFIBFs", and "TFE".

---

## 5. Files added in Phase 0

```
src/hqp/__init__.py
src/hqp/constants.py                 # named tolerances
src/hqp/singh/__init__.py
src/hqp/singh/dct_dst.py             # Eq. 3.1 + scipy wrappers
src/hqp/singh/tilde.py               # Eq. 3.2
src/hqp/singh/fqt.py                 # Eq. 3.3, 3.7, 3.8, 3.9
src/hqp/singh/fsas.py                # Eq. 3.11 + 16 FSAS + GAS reference
src/hqp/singh/tfe.py                 # Eq. 2.4, 2.5, 2.6, 3.18
src/hqp/singh/fdm.py                 # Algorithm 1, Eq. 3.13–3.17
src/hqp/optics/__init__.py           # placeholder
src/hqp/algorithms/__init__.py       # placeholder
src/hqp/analysis/__init__.py        # placeholder
src/hqp/viz/__init__.py              # placeholder
tests/__init__.py
tests/conftest.py                    # path injection
tests/test_singh_eq31.py             # Eq. 3.1 orthogonality, scipy DCT-2
tests/test_singh_eq37.py             # Eq. 3.7 / 3.8 / 3.9 / 3.12
tests/test_fdm_impulse.py            # Singh Fig. 2 reproduction
tests/test_fdm_chirp.py              # Singh Fig. 3 reproduction
tests/test_singh_smoke.py            # coverage smoke tests
```

---

## 6. Hand-off to Phase 1

Phase 1 (`src/hqp/optics/modes.py`) builds `PhotonMode` on top of
`fsas_dct2`. The interface contract for `PhotonMode.from_real_signal(x, fs)`
is:

```python
def from_real_signal(x: NDArray[np.float64], fs: float) -> "PhotonMode":
    """Wrap an FSAS into a PhotonMode object.

    Internally stores ``z̃_{c2}[n] = fsas_dct2(x)`` (Eq. 3.11).
    The ``fs`` is the sampling frequency, used for IF/IA conversion.
    """
```

and the vacuum / single-photon factory methods will return
`PhotonMode` instances whose internal FSAS satisfies the well-defined
properties tested above. Phase 1 may not introduce new tolerance
constants — it must reuse `IMPULSE_IF_TOL`, `ORTHOGONALITY_TOL`, etc.
or add new ones with explicit justification (per the project coding
conventions).
