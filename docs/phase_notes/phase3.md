# Phase 3 — Bosonic Fock space (`hqp.optics.fock`)

**Status:** ✅ Complete. All Phase-3 acceptance gates pass; 51 tests on
`tests/test_fock.py`, **96 % coverage** on `src/hqp/optics/fock.py`.
Full suite: 292 passed, 12 xfail (the four documented Singh Eq. (3.1)
variants from F0.2). Project-wide coverage: 93 %.

> Modules: `src/hqp/optics/fock.py`, `src/hqp/optics/__init__.py` (exports).
> Tests: `tests/test_fock.py`.

---

## 1. Acceptance gates and observed numbers

| Gate (per `docs/phase_notes/phase2.md` §5 hand-off) | Tolerance | Observed | Status |
|---|---|---|---|
| **HOM dip:** `\|1, 1⟩` through `BS₅₀` produces zero amplitude on `\|1, 1⟩` | `< 1e-12` | `\|⟨1,1\|U\|1,1⟩\| ≈ 2.2e-17` | ✅ |
| **HOM full output:** `(i/√2)(\|2, 0⟩ + \|0, 2⟩)` to `< 1e-12` | `< 1e-12` | both amplitudes `0.000 + 0.7071j`, error `< 1e-15` | ✅ |
| **Photon-number conservation:** `apply_unitary(U, state).N == state.N` | exact | passes (`N` is a typed attribute, not a soft check) | ✅ |
| **Norm preservation:** unitary evolution preserves `Σ \|c\|²` | `< 1e-12` | passes for `(M, N) ∈ {(2,1),(2,2),(3,2),(3,3),(4,2)}` on Haar-random `U` | ✅ |
| **Permanent vs brute-force:** Ryser matches `Σ_σ ∏ A[i, σ(i)]` | `< 1e-12` | passes for `n ∈ {1, 2, 3, 4, 5}` | ✅ |
| **Empty permanent = 1:** `perm(0 × 0) = 1.0 + 0.0j` | exact | `1.0 + 0.0j` | ✅ |
| **Hand-computed amplitudes match Ryser:** `M = 3`, `N = 2`, DFT unitary | `< 1e-12` | passes for all 6 output basis states | ✅ |
| **Reck integration:** `apply_unitary(U)` ≈ `apply_unitary(reck-recomposed U)` | `< 1e-10` | passes on `M = 4`, `N = 2` | ✅ |
| **Canonical commutator:** `[a_i, a†_j] = δ_{ij} · I` on each `F^N` | `ENERGY_TOL = 1e-12` | passes for `M = 3`, `N ∈ {0, 1, 2}`, all `(i, j)` pairs | ✅ |
| **Creation/annihilation `√n` factors:** `a†_0 \|1, 0⟩ = √2 \|2, 0⟩`, `a_0 \|2, 0⟩ = √2 \|1, 0⟩` | `< 1e-12` | passes | ✅ |
| **Vacuum invariance:** `U \|0, …, 0⟩ = \|0, …, 0⟩` for any passive-optical `U` | exact | passes for `M ∈ {2, 3, 5}` | ✅ |
| Coverage on `hqp.optics.fock` | `> 85 %` (project rule) | **96 %** | ✅ |

The HOM dip target was `< 1e-12`; we observe `~2e-17`. This is
algebraically exact: for a 50:50 BS,
`⟨1,1|U|1,1⟩ = U_{00}·U_{11} + U_{01}·U_{10} = 1/2 + (i)(i)/2 = 0`.
Only floating-point round-off in the Ryser sum is present.

---

## 2. Findings

Two new entries (`F3.1`, `F3.2`) appended to
[`docs/findings.md`](../findings.md). Summary:

- **F3.1** — `perm(0 × 0) = 1` (Aaronson–Arkhipov 2011 §3.1) is a
  load-bearing convention: it makes the vacuum-evolution path
  `apply_unitary(U, |0…0⟩) = |0…0⟩` fall out of the general code without
  a hard-coded branch.
- **F3.2** — `annihilation_op(M, 0, i)` raises `ValueError`. Although
  `a_i |0⟩ = 0` as a vector, the codomain `F^{-1}` is not a valid Fock
  space, so we force callers to handle vacuum annihilation explicitly
  rather than emit a dimensionally meaningless zero matrix.

No new tolerance constants. Phase 3 reuses `ENERGY_TOL` (commutator,
HOM amplitude, norm checks).

---

## 3. What is **not** in Phase 3

- **No KLM gates, no measurement-induced nonlinearity.** The
  Knill–Laflamme–Milburn CNOT, single-qubit rotations, and ancilla +
  feed-forward apparatus all live in Phase 4 (`src/hqp/algorithms/klm.py`).
  Phase 3 ships only the Fock space and passive-optical pushforward.
- **No BosonSampling sampling routine.** `apply_unitary` enumerates the
  full output basis (cost `O(D² · n · 2ⁿ)`); the `n`-photon, `M`-mode
  rejection sampler is a Phase-5 concern (`src/hqp/algorithms/boson_sampling.py`).
- **No multi-`N` superpositions.** A `FockState` lives at a single
  total photon number `N`. KLM's projective measurements (Phase 4) and
  any pre-measurement Hadamard-style superpositions over different `N`
  sectors require a "joint" Fock-space representation (a list of fixed-`N`
  components or a direct sum); that representation will be added when
  KLM forces it.
- **No coherent-state / squeezed-state factories.** Phase 3 supports
  number-basis Fock states only. Coherent and Gaussian states will be
  added in Phase 7's analysis layer if needed.
- **No optimised permanent algorithm.** Ryser's `O(n · 2ⁿ)` is the
  Phase-3 default; for `n ≥ 25` the BB/FG (Glynn) variant or a
  precision-aware formulation is wanted. This is a Phase-5 concern.
- **No support for `apply_unitary` on Numba JIT.** Pure NumPy for now;
  acceleration is reserved for Phase 5+ once a profile shows a real
  bottleneck.

---

## 4. Files added in Phase 3

```
src/hqp/optics/fock.py               # FockState, permanent, apply_unitary,
                                     # creation_op, annihilation_op
src/hqp/optics/__init__.py           # exports updated to re-export fock
tests/test_fock.py                   # 51 tests, 96 % coverage on fock.py
docs/phase_notes/phase3.md           # this file
docs/findings.md                     # F3.1 and F3.2 appended
```

No changes to `src/hqp/singh/*`, `src/hqp/optics/modes.py`,
`src/hqp/optics/gates.py`, or `src/hqp/constants.py`. The Phase-0
through Phase-2 acceptance gates remain green.

---

## 5. Hand-off to Phase 4

Phase 4 (`src/hqp/algorithms/klm.py`) implements KLM gates: a CNOT
realised by linear optics + ancilla photons + projective measurement
with feed-forward, plus single-qubit Hadamard and arbitrary-angle
rotations. KLM relies on:

- A **dual-rail qubit encoding**: a logical qubit is a 1-photon state
  in two physical modes, `|0⟩_L = |1, 0⟩` and `|1⟩_L = |0, 1⟩`. Two
  qubits therefore use four physical modes plus ancillae.
- **Conditional success**: KLM gates succeed with probability
  `< 1` per shot; on success the ancilla measurements project the
  output into the desired Fock subspace. The Phase-4 API exposes both
  the success probability and the post-selected (renormalised) output.
- **Projective measurement on a subset of modes**: this requires
  partial-trace / partial-measurement utilities on `FockState`,
  which Phase 4 will introduce.

Acceptance gates for Phase 4:

1. **Hadamard:** a 50:50 BS on the dual-rail qubit modes maps
   `|0⟩_L → (|0⟩_L + |1⟩_L)/√2`. Lock to `< 1e-12`.
2. **Z rotation:** a phase shifter on one rail enacts
   `R_z(2φ)` on the logical qubit. Lock to `< 1e-12`.
3. **KLM CNOT (`P = 1/16`)**: the canonical Knill–Laflamme–Milburn
   non-linear-sign + Hong–Ou–Mandel construction. The acceptance gate
   is the truth-table check on logical inputs `|00⟩_L, |01⟩_L, |10⟩_L,
   |11⟩_L` post-selected on the ancilla measurements.
4. **No new tolerance constants** unless a numerical observation forces
   one (record under `F4.x` in `docs/findings.md`).

Phase 4 may not modify any file in `src/hqp/singh/*`,
`src/hqp/optics/modes.py`, `src/hqp/optics/gates.py`, or
`src/hqp/optics/fock.py`, and may not relax any Phase-0/1/2/3 test.
