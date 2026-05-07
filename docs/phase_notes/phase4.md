# Phase 4 — KLM dual-rail gates and CZ/CNOT (`hqp.algorithms.klm`)

**Status:** ✅ Complete. All Phase-4 acceptance gates pass; 45 tests on
`tests/test_klm.py`, **99 % coverage** on `src/hqp/algorithms/klm.py`.
Full suite: 337 passed, 12 xfail (the four documented Singh Eq. (3.1)
variants from F0.2). Project-wide coverage: 99 %.

> Modules: `src/hqp/algorithms/klm.py`, `src/hqp/algorithms/__init__.py` (exports).
> Tests: `tests/test_klm.py`.

---

## 1. Acceptance gates and observed numbers

| Gate (per `docs/phase_notes/phase3.md` §5 hand-off) | Tolerance | Observed | Status |
|---|---|---|---|
| **Hadamard:** `H \|0⟩_L = (\|0⟩_L + \|1⟩_L) / √2` to `< 1e-12` | `< 1e-12` | both amplitudes `0.7071`, error `< 1e-15` | ✅ |
| **Hadamard squared:** `H · H = I` | `< 1e-13` | machine-eps | ✅ |
| **Z rotation:** `RZGate(q, n, θ)` enacts `diag(1, e^{i θ})` on logical qubit (corrected from "R_z(2 φ)" — see F4.1) | `< 1e-12` | passes for `θ = 0.7` | ✅ |
| **R_z(π) ≡ Z** | `< 1e-13` | passes | ✅ |
| **R_x(π) ≡ X** up to global phase | `< 1e-13` | passes | ✅ |
| **NS-1 unitarity:** `‖U U† − I‖_∞` | `UNITARITY_TOL = 1e-12` | passes | ✅ |
| **NS-1 post-selection amplitudes:** `(+1/2, +1/2, −1/2)` on `(\|0⟩, \|1⟩, \|2⟩)` | `< 1e-12` | exact within numerical eps | ✅ |
| **KLM CZ phase table:** `CZ \|c, t⟩_L = (−1)^{c·t} \|c, t⟩_L`, `P = 1/16` | `< 1e-12` | all 4 cases, `P` exact | ✅ |
| **KLM CNOT truth table:** `CNOT \|c, t⟩_L = \|c, c ⊕ t⟩_L`, `P = 1/16` | `< 1e-12` | all 4 cases, `P` exact | ✅ |
| **KLM CNOT with control > target index** | `< 1e-12` | passes | ✅ |
| **HOM partial-measurement:** `BS₅₀ \|1, 1⟩` post-selected on mode 0 = 0 → `\|2⟩` on mode 1, `P = 1/2` | `< 1e-12` | passes | ✅ |
| Coverage on `hqp.algorithms.klm` | `> 85 %` (project rule) | **99 %** | ✅ |

The CNOT truth-table acceptance was the central Phase-4 deliverable
and is met exactly on all four logical inputs at the textbook
``P = 1/16``.

---

## 2. Findings

Three new entries (`F4.1`–`F4.3`) appended to
[`docs/findings.md`](../findings.md). Summary:

- **F4.1** — The Phase-3 hand-off claim *"R_z(2φ) from a single-rail
  PhaseShifter at angle φ"* was off by a factor of 2. The physically
  correct relation is `PhaseShifter(rail-1, θ) ↔ R_z(θ)` up to global
  phase. `RZGate` follows the corrected convention.
- **F4.2** — `NS1_UNITARY` is **derived** by directly solving the
  three post-selection constraints, not transcribed from the
  literature. This avoids subtle sign errors in published forms and
  the test `test_NS1_post_selection_amplitudes` catches a wrong-sign
  ``|2⟩`` flip that unitarity alone would not.
- **F4.3** — KLM CZ uses 4 ancilla modes in pattern `(1, 0, 1, 0)`
  (two copies of NS-1's `(1, 0)` ancilla state). Success probability
  ``1/16 = (1/4) × (1/4)`` from the two NS-1 gates.

No new tolerance constants. Phase 4 reuses `UNITARITY_TOL` (NS-1
unitarity, decode_dual_rail tolerance) and tests use ad-hoc `1e-12`
for amplitude checks.

---

## 3. What is **not** in Phase 4

- **No teleportation-based gate gadgets.** The original KLM 2001
  paper proves that probabilistic gates can be made
  *near-deterministic* via teleportation gadgets at polynomial
  overhead in ancilla photon count. That construction is **not** in
  Phase 4. Naïve concatenation of `k` KLM CNOTs gives
  ``P_total = (1/16)^k``; for `k > 3` the probability is below 0.0002
  per shot.
- **No feed-forward classical control.** The `klm_cz` / `klm_cnot`
  routines accept the ``(1, 0, 1, 0)`` ancilla outcome as the success
  branch and *discard* failure branches. A real LOQC implementation
  would use the failure outcomes to apply correction gates; that
  feed-forward layer is a Phase 7 concern (closer to a hardware
  pipeline).
- **No multi-target single-qubit gates** like Toffoli or CCNOT. The
  three-qubit Toffoli requires further KLM machinery; constructible
  via two CNOTs and several single-qubit gates if the user composes
  manually, but no single-call API is shipped.
- **No GHZ-state factories or Bell-state preparation primitives.**
  Both are constructible with `H + CNOT`; no convenience function
  is shipped to keep the Phase-4 surface area small.
- **No optimisation of the apply_unitary inner loop.** Phase 4 calls
  `apply_unitary` on 8-mode `N = 4` Fock states (`D = 35` basis
  states); each CZ application costs ``O(D² · 2^N · N)``. Phase 5
  will introduce a sampling-based pipeline for larger systems.

---

## 4. Files added in Phase 4

```
src/hqp/algorithms/klm.py          # NS1_UNITARY, dual-rail gates,
                                   # partial_measure, klm_cz, klm_cnot
src/hqp/algorithms/__init__.py     # exports updated
tests/test_klm.py                  # 45 tests, 99 % coverage on klm.py
docs/phase_notes/phase4.md         # this file
docs/findings.md                   # F4.1, F4.2, F4.3 appended
```

No changes to `src/hqp/singh/*`, `src/hqp/optics/*`, or
`src/hqp/constants.py`. The Phase-0 through Phase-3 acceptance gates
remain green.

---

## 5. Hand-off to Phase 5

Phase 5 (`src/hqp/algorithms/boson_sampling.py`) implements the
Aaronson–Arkhipov BosonSampling primitive: scattering an `n`-photon
input through a Haar-random `M × M` passive-optical unitary and
sampling the photon-number output distribution.

Required pieces:

- A **Haar-random unitary sampler** (`scipy.stats.unitary_group.rvs`
  or equivalent).
- A **sampler** that draws output Fock states `\|m_1, …, m_M⟩` with
  probabilities `p(m \| n) = \|⟨m \| U \| n⟩\|² = \|perm(U_{m,n})\|² / (∏ m! ∏ n!)`.
  For ``n = 3``, ``M = 6`` the full output basis has size
  ``C(8, 3) = 56`` so direct enumeration is cheap; for the
  ``n = 6, M = 12`` sanity case Phase 5 will use the exact-evaluation
  + sampling-by-CDF approach (no Markov chain or BBFG needed at this
  scale).
- An **analytical match** at ``n = 3, M = 6``: pick a small
  fixed `U` for which the output distribution can be computed by hand
  (e.g. the discrete Fourier transform on 6 modes with 3 photons in
  modes 0, 2, 4) and check the BosonSampling output matches.
- A **classical-simulability cross-check** against
  Rahimi-Keshari et al. 2016 — the simulator only claims supremacy in
  the Aaronson–Arkhipov regime, and the boundary lies at specific
  occupation densities; Phase 5 ships an instance that lives *inside*
  the classical-tractable boundary and confirms the simulator
  reproduces the expected counts.

Acceptance gates for Phase 5:

1. **Permanent agreement at ``n = 3``:** Ryser-based
   `apply_unitary` reproduces every analytical amplitude in the
   ``n = 3, M = 6`` test case to ``< 1e-12``.
2. **Sampling consistency:** drawing ``10⁴`` shots from the output
   distribution and comparing the empirical histogram against the
   analytical PMF passes a chi-square test at ``p > 0.01``
   (with seeded RNG).
3. **No new tolerance constants** unless a numerical observation
   forces one (record under ``F5.x`` in ``docs/findings.md``).

Phase 5 may not modify any file in `src/hqp/singh/*`,
`src/hqp/optics/*`, or `src/hqp/algorithms/klm.py`, and may not
relax any Phase-0/1/2/3/4 test.
