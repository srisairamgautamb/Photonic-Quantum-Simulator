# Phase 2 — Optical gates and Reck factorisation (`hqp.optics.gates`)

**Status:** ✅ Complete. All Phase-2 acceptance gates pass; 39 tests on
`tests/test_gates.py`, **100 % coverage** on `src/hqp/optics/gates.py`.
Full suite: 241 passed, 12 xfail (the four documented Singh Eq. (3.1)
variants from F0.2). Project-wide coverage: 92 %.

> Modules: `src/hqp/optics/gates.py`, `src/hqp/optics/__init__.py` (exports).
> Tests: `tests/test_gates.py`.

---

## 1. Acceptance gates and observed numbers

| Gate (per `docs/phase_notes/phase1.md` §5 hand-off) | Tolerance constant | Observed | Status |
|---|---|---|---|
| `PhaseShifter`, `BeamSplitter`, `MZI` unitarity ‖U†U − I‖_∞ | `UNITARITY_TOL = 1e-12` | machine-eps (`< 1e-15`) for all three | ✅ |
| `BeamSplitter` matches Reck `T_{p,q}(θ, φ)` formula on the `(p, q)` sub-block | exact | sub-block entries equal `e^{iφ}cosθ`, `-e^{iφ}sinθ`, `sinθ`, `cosθ` | ✅ |
| `MZI` matches the closed-form `i e^{iθ} · [[e^{iφ}sinθ, cosθ], [e^{iφ}cosθ, -sinθ]]` | `< 1e-13` | max `≈ 3.6e-16` | ✅ |
| `PhaseShifter.apply` equals `PhotonMode.apply_phase` on the targeted mode | `ENERGY_TOL = 1e-12` | passes | ✅ |
| `BeamSplitter.apply` leaves untouched modes unchanged | `ENERGY_TOL` | rows other than `(p, q)` equal originals | ✅ |
| Energy conservation: `gate.apply(mm).total_energy == mm.total_energy` | `~1e-9` | `≤ 1e-13` for `M = 3, 4` cases | ✅ |
| Reck reconstruction `compose_gates(gates) @ diag(D) == U` for Haar-random `U` | `< 1e-10` | max `≈ 3.7e-16` for `M ∈ {2, 3, 5, 8, 16}` | ✅ |
| Reck gate count = `M(M − 1)/2` (one BS per below-diagonal entry) | exact | 1, 3, 10, 28, 120 for `M = 2, 3, 5, 8, 16` | ✅ |
| Reck phases unit-modulus `|D[i]| = 1` | `UNITARITY_TOL` | passes | ✅ |
| Reck rejects non-square / non-unitary inputs | exception | `ValueError` raised on shape mismatch and on `[[1, 0.5], [0.5, 1]]` | ✅ |
| `Gate` ABC cannot be instantiated directly | `TypeError` | passes | ✅ |
| Coverage on `hqp.optics.gates` | `> 85 %` (project rule) | **100 %** | ✅ |

The `< 1e-10` Reck reconstruction tolerance from the Phase-1 hand-off is
beaten by ~6 decades — the algorithm is essentially algebraically exact;
only BLAS reordering noise is present.

---

## 2. Findings

Two new entries (`F2.1`, `F2.2`) appended to
[`docs/findings.md`](../findings.md). Summary:

- **F2.1** — `MZI` (physical `BS·PS·BS·PS`) is *not* the Reck `T`
  element, even up to a global phase. They are two distinct
  two-parameter unitary families; the codebase exposes both, and
  `reck_decomposition` returns `BeamSplitter` (the `T` form) only.
- **F2.2** — `reck_decomposition` returns gates in *matrix order*. To
  apply the chain to a state, iterate `reversed(gates)` after
  multiplying by `diag(D)`.

No new tolerance constants. Phase 2 reuses `UNITARITY_TOL` (from
Phase 0/1) and `ENERGY_TOL`. The Reck input-validation tolerance
(`atol_unitary`, default `1e-10`) is a *function parameter*, not a
project-wide constant.

---

## 3. What is **not** in Phase 2

- **No Clements rectangular decomposition.** Phase 2 ships Reck
  triangular only. Clements compresses circuit *depth* but the gate
  count is identical (`M(M−1)/2`); the rectangular version belongs to
  Phase 2.5 if/when depth becomes a concern.
- **No bosonic Fock space.** `BeamSplitter.apply` operates on
  *amplitudes*, not occupation numbers. Two-photon Hong–Ou–Mandel
  interference, photon-number coincidence statistics, and KLM ancillae
  all live in Phase 3+ (`src/hqp/optics/fock.py`).
- **No optimisation / parametrisation utilities.** No
  `from_unitary(U) → MZI(θ, φ)` solver, no gradient API. Phase 6 (VQE)
  will introduce parametric circuit gradients separately.
- **No global-phase tracking on `MZI`.** The `i e^{iθ}` global phase is
  carried in the matrix but is not separately exposed; in any
  photon-number measurement (Phase 3+) it is unobservable.
- **No support for `apply` on `MultiMode` views or slices.** Each
  `gate.apply` allocates a fresh `MultiMode`; in-place application is a
  Phase 7 optimisation concern, not a Phase 2 correctness concern.

---

## 4. Files added in Phase 2

```
src/hqp/optics/gates.py              # Gate ABC, PhaseShifter, BeamSplitter, MZI,
                                     # compose_gates, reck_decomposition
src/hqp/optics/__init__.py           # exports updated to re-export gates
tests/test_gates.py                  # 39 tests, 100 % coverage on gates.py
docs/phase_notes/phase2.md           # this file
docs/findings.md                     # F2.1 and F2.2 appended
```

No changes to `src/hqp/singh/*`, `src/hqp/optics/modes.py`,
`src/hqp/constants.py`, or any other Phase-0/1 file. The Phase-0 and
Phase-1 acceptance gates remain green.

---

## 5. Hand-off to Phase 3

Phase 3 (`src/hqp/optics/fock.py`) implements the bosonic Fock space
that decorates the `MultiMode` amplitudes with photon-number statistics.
This is **NEW code**, not a wrapper around Singh — the Singh layer
provides mode amplitudes; Phase 3 provides

- `FockState` — truncated occupation-number vector
  `|n_1, …, n_M⟩` with `Σ n_i ≤ N_max`.
- Creation and annihilation operators `a†_i`, `a_i` with the canonical
  `[a_i, a†_j] = δ_{ij}` commutation relation.
- `apply_unitary(U: NDArray, state: FockState) → FockState` — pushes a
  passive-optical `M × M` unitary (e.g. one returned by
  `compose_gates(gates) @ diag(D)`) onto a Fock state. The amplitude on
  output state `|m_1, …, m_M⟩` involves the **permanent** of the
  appropriate `n × n` submatrix of `U` (Aaronson & Arkhipov 2011 §3).
  Permanent evaluation uses Ryser's `O(n · 2ⁿ)` algorithm; Phase 5
  cross-checks the implementation against published BosonSampling
  values.
- Two-photon Hong–Ou–Mandel test: input `|1, 1⟩` through a 50:50 BS
  should give output `(|2, 0⟩ − |0, 2⟩) / √2` (or the conjugate
  depending on BS convention). This is the canonical Phase-3
  acceptance gate.

Acceptance gates for Phase 3:

1. **HOM dip:** `|1, 1⟩` through `BS₅₀` produces zero amplitude on
   `|1, 1⟩` output to `< 1e-12`.
2. **Photon-number conservation:** `apply_unitary` preserves
   `Σ n_i` exactly.
3. **Permanent agreement:** for `M = 3`, `n = 2`, hand-computed
   amplitudes match the Ryser implementation to `< 1e-12`.
4. **No new tolerance constants** unless a numerical observation forces
   one (record under `F3.x` in `docs/findings.md`).

Phase 3 may not modify any file in `src/hqp/singh/*`,
`src/hqp/optics/modes.py`, or `src/hqp/optics/gates.py`, and may not
relax any Phase-0/1/2 test.
