# Phase 1 — Photonic-mode wrappers (`hqp.optics.modes`)

**Status:** ✅ Complete. All Phase-1 acceptance gates pass; 37 tests on
`tests/test_modes.py`, 95 % coverage on `src/hqp/optics/modes.py`. Full
suite: 202 passed, 12 xfail (the four documented Singh Eq. (3.1) variants
from F0.2).

> Modules: `src/hqp/optics/modes.py`, `src/hqp/optics/__init__.py` (exports).
> Tests: `tests/test_modes.py`.

---

## 1. Acceptance gates and observed numbers

| Gate (per `docs/phase_notes/phase0.md` §6 hand-off) | Tolerance constant | Observed | Status |
|---|---|---|---|
| `PhotonMode.from_real_signal(x, fs)` returns `fsas_dct2(x)` bit-exact | `np.array_equal` | match (real-part round-trips to `x`) | ✅ |
| `PhotonMode.single_photon` peak: `argmax|z| == n₀` | exact | `argmax = 499` for `(N=1000, n₀=499)` | ✅ |
| `PhotonMode.single_photon` IF: `IF[n₀] = F_s/4` (CFD) | `IMPULSE_IF_TOL = 1e-6` | rel-err `= 0.0e+00` | ✅ |
| `PhotonMode.vacuum` is the `N`-sample zero FSAS, energy `= 0` | exact | `0.0` | ✅ |
| `PhotonMode` algebra: `a + b == fsas(x_a + x_b)` (FSAS linearity) | `ENERGY_TOL = 1e-12` | passes via `isclose` | ✅ |
| `PhotonMode.apply_phase(φ)` preserves `|z|`, rotates `arg(z)` by `φ` | `1e-12` | passes | ✅ |
| `MultiMode.from_modes` round-trip: `mm[i].isclose(modes[i])` | `ENERGY_TOL` | all `M = 5` modes pass | ✅ |
| `MultiMode.with_single_photon` injects exactly one non-vacuum row | exact | passes for `M = 4`, `mode_idx = 2` | ✅ |
| `MultiMode.total_energy == Σ mode.energy` | `rel = 1e-12` | passes | ✅ |
| Coverage on `hqp.optics.modes` | `> 85 %` (project rule) | **95 %** | ✅ |

The IF gate is the same physics as Singh Fig. 2 (impulse FSAS gives
`IF = F_s/4`) — Phase 1 just exposes it through the `PhotonMode`
interface. The CFD branch is bit-exact because
`(π/2 − (−π/2)) / 2 = π/2` algebraically (see F0.3 in
[`docs/findings.md`](../findings.md)).

---

## 2. Findings

Phase 1 introduced **no new findings**. The wrapper layer is a thin
value type over `fsas_dct2` and `instantaneous_frequency`; all numerical
behaviour is inherited from Phase 0 and the existing tolerance constants
(`IMPULSE_IF_TOL`, `ENERGY_TOL`) suffice. **No new constants were added
to `src/hqp/constants.py`** — this satisfies the Phase-0 hand-off rule
(§6: "Phase 1 may not introduce new tolerance constants … or add new
ones with explicit justification").

If a Phase-1 surprise is discovered later (e.g., during Phase 2 gate
composition), it will be appended to `docs/findings.md` as `F1.x`.

---

## 3. What is **not** in Phase 1

- **No beam splitters, phase-shifter networks, or Reck/Clements
  decompositions.** `PhotonMode.apply_phase(φ)` is a single-mode global
  phase rotation only — the `M × M` orthogonal-block construction lives
  in Phase 2 (`src/hqp/optics/gates.py`).
- **No bosonic statistics, no Fock states, no photon-number
  measurements.** `MultiMode.Z` stores complex *mode amplitudes*, not
  occupation numbers. The Fock layer (Phase 3, `src/hqp/optics/fock.py`)
  is original code that decorates these amplitudes with truncated Fock
  vectors and creation/annihilation operators.
- **No KLM gates, BosonSampling, or VQE.** Those are Phases 4–6.
- **No negative-index or slice support on `MultiMode.__getitem__`.**
  `mm[-1]` and `mm[a:b]` both raise; the container is intentionally
  rigid until a use-case forces broader semantics.
- **No coercion of `PhotonMode` instances with mismatched `fs` or
  `N`.** `__add__`, `__sub__`, and `MultiMode.from_modes` all raise
  rather than resample — resampling is a Phase-2+ concern and would
  hide a real modelling bug if introduced silently here.

---

## 4. Files added in Phase 1

```
src/hqp/optics/modes.py              # PhotonMode + MultiMode (this phase)
src/hqp/optics/__init__.py           # exports PhotonMode, MultiMode
tests/test_modes.py                  # 37 tests, 95 % coverage on modes.py
docs/phase_notes/phase1.md           # this file
```

No changes to `src/hqp/singh/*`, `src/hqp/constants.py`, or any other
Phase-0 file. The Phase-0 acceptance gates remain green.

---

## 5. Hand-off to Phase 2

Phase 2 (`src/hqp/optics/gates.py`) implements:

- `BeamSplitter(theta, phi)` — `2 × 2` unitary acting on a pair of
  `PhotonMode` rows of a `MultiMode`.
- `PhaseShifter(phi)` — single-mode `e^{i φ}` (already prototyped by
  `PhotonMode.apply_phase`; Phase 2 wraps it as a gate object).
- `MZI(theta, phi)` — Mach–Zehnder = `BS · PS · BS`.
- Reck and Clements decompositions of an arbitrary `M × M` unitary into
  a network of `BS`/`PS` gates.

The interface contract for the gate API is:

```python
class Gate(Protocol):
    @property
    def matrix(self) -> NDArray[np.complex128]: ...   # M × M unitary
    def apply(self, mm: MultiMode) -> MultiMode: ...
```

Acceptance gates for Phase 2:

1. **Unitarity to `1e-12`:** for any `(theta, phi)`,
   `‖U.conj().T @ U − I‖_∞ < 1e-12`.
2. **Reck decomposition reconstruction:** for a Haar-random `U`,
   composing the returned `BS`/`PS` sequence reproduces `U` to
   `1e-10`.
3. **Energy conservation:** `apply(mm).total_energy ==
   mm.total_energy` to `ENERGY_TOL`.
4. **No new tolerance constants** unless a numerical observation
   forces one, in which case it lands in `src/hqp/constants.py` with a
   prose justification and a new `F1.x` finding in
   `docs/findings.md`.

Phase 2 may not modify any file in `src/hqp/singh/*` and may not
relax any Phase-0 or Phase-1 test.
