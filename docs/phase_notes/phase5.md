# Phase 5 — BosonSampling primitive (`hqp.algorithms.boson_sampling`)

**Status:** ✅ Complete. All Phase-5 acceptance gates pass; 34 tests on
`tests/test_boson_sampling.py`, **97 % coverage** on
`src/hqp/algorithms/boson_sampling.py`. Full suite: 371 passed,
12 xfail (the four documented Singh Eq. (3.1) variants from F0.2).
Project-wide coverage: 97 %.

> Modules: `src/hqp/algorithms/boson_sampling.py`, `src/hqp/algorithms/__init__.py` (exports).
> Tests: `tests/test_boson_sampling.py`.

---

## 1. Acceptance gates and observed numbers

| Gate (per `docs/phase_notes/phase4.md` §5 hand-off) | Tolerance | Observed | Status |
|---|---|---|---|
| **n = 3, M = 6 analytical match (DFT):** Ryser-based amplitudes match brute-force `Σ_σ ∏ A[i, σ(i)]` for every output basis state | `< 1e-12` | passes for all 56 output states | ✅ |
| **Sampling consistency (chi-square at p > 0.01):** 10⁴ shots, M = 4, n = 2, Haar-random U, seeded RNG | `p > 0.01` | passes | ✅ |
| **Distribution sums to 1** (unitarity of `Σ p(m\|n) = 1`) | `< 1e-12` | passes for `(M, n) ∈ {(2,1), (3,2), (4,3), (6,3)}` | ✅ |
| **Cross-check vs `apply_unitary`:** boson-sampling probabilities equal `\|apply_unitary.amplitude\|²` | `< 1e-12` | passes for `M = 4, n = 3` | ✅ |
| **Photon-number conservation:** every drawn output sums to `n_in` | exact | passes for 1000 shots, M = 3, n = 2 | ✅ |
| **Brute-force agreement at small (M, n):** Ryser matches `Σ_σ` for `(M, n) ∈ {(2,1), (2,2), (3,2), (4,2), (4,3)}` | `< 1e-12` | passes | ✅ |
| **Vacuum invariance:** `\|⟨0\|U\|0⟩\|² = 1` for any unitary U | `< 1e-15` | passes | ✅ |
| **Reproducibility under seeded RNG:** identical seeds yield identical samples | exact | passes | ✅ |
| **Basis cardinality** matches `C(M + n − 1, n)` | exact | passes for `(M, n) ∈ {(2,1), (3,2), (4,3), (6,3), (8,4)}` | ✅ |
| Coverage on `hqp.algorithms.boson_sampling` | `> 85 %` (project rule) | **97 %** | ✅ |

The two starred Phase-4 hand-off gates ("Permanent agreement at n = 3"
and "Sampling consistency") are met exactly. The DFT `n = 3, M = 6`
test enumerates all 56 output basis states and compares Ryser against
the brute-force permutation-sum permanent — they agree to machine eps.

---

## 2. Findings

Phase 5 introduced **no new findings**. The implementation is a thin
wrapper around the Aaronson–Arkhipov permanent formula already used
by Phase 3's `apply_unitary`; the cross-check
`test_distribution_matches_apply_unitary` confirms that both code
paths agree to `< 1e-12`. The CDF construction in
`boson_sampling_sample` re-normalises the cumulative array at the
last bin so that floating-point drift in the unitarity sum (typically
`±1e-16`) does not produce an out-of-range index in
`np.searchsorted`; this is a standard sampler-construction pattern
and does not warrant an entry in `docs/findings.md`.

No new tolerance constants. Phase 5 reuses `UNITARITY_TOL` (Haar
unitary check) and ad-hoc `1e-12` for amplitude / probability
comparisons in tests.

---

## 3. What is **not** in Phase 5

- **No polynomial-time approximate sampler.** The original
  Aaronson–Arkhipov 2011 sampler runs in time polynomial in `M, n,
  1/ε` using Stockmeyer's algorithm; we ship the *exact-distribution*
  sampler that costs `O(D · n · 2ⁿ)` per shot, exponential in `n`.
  Practical for `n ≤ 8` or so. The polynomial-time approximate
  algorithm is an asymptotic theorem; we do not implement it.
- **No GBS (Gaussian Boson Sampling) primitive.** GBS replaces
  single-photon Fock-state inputs with squeezed-vacuum modes and the
  permanent with the Hafnian. Out of scope for this project.
- **No noise / loss model.** Real BosonSampling experiments suffer
  photon loss, dark counts, mode mismatch, etc. The Phase-5
  implementation is noiseless (perfect Fock states, unitary
  evolution, perfect detectors). The Rahimi-Keshari et al. 2016
  classical-simulability criterion gives a thermal-noise threshold
  below which the experiment is intractable; our simulator lives at
  zero noise so the threshold does not apply directly.
- **No Markov-chain Monte Carlo for sampling.** Direct CDF inversion
  is fine at the small basis sizes (`D ≤ 330`) used in Phase 5; any
  larger and a Metropolis–Hastings or balanced-binary-tree sampler
  becomes appropriate.
- **No optimised permanent algorithm.** Ryser's `O(n · 2ⁿ)`
  permanent is inherited from Phase 3. Glynn / BB&FG variants
  reduce constants; not yet warranted for Phase-5 sizes.

---

## 4. Files added in Phase 5

```
src/hqp/algorithms/boson_sampling.py   # haar_unitary, output_probability,
                                       # boson_sampling_distribution,
                                       # boson_sampling_sample
src/hqp/algorithms/__init__.py         # exports updated
tests/test_boson_sampling.py           # 34 tests, 97 % coverage on
                                       # boson_sampling.py
docs/phase_notes/phase5.md             # this file
```

No changes to `src/hqp/singh/*`, `src/hqp/optics/*`,
`src/hqp/algorithms/klm.py`, `src/hqp/constants.py`, or any earlier
file. The Phase-0 through Phase-4 acceptance gates remain green.

---

## 5. Hand-off to Phase 6

Phase 6 (`src/hqp/algorithms/vqe_heisenberg.py`) implements a
variational quantum eigensolver for the four-site frustrated
Heisenberg Hamiltonian (Ma, Dakić, Zeilinger et al., *Sci. Rep.* **4**,
3583 (2014); ``refs/ma_dakic_2014.pdf``).

Required pieces:

- **Hamiltonian construction:** `H = Σ_{<i,j>} J_{ij} (X_i X_j + Y_i Y_j + Z_i Z_j)`
  for the four-site frustrated geometry. The qubit Pauli operators
  must be lifted to the dual-rail Fock-space layer used in Phase 4.
  Concretely, ``Z_i`` is :class:`hqp.algorithms.klm.ZGate(i, 4)`'s
  matrix, and ``X_i`` is :class:`XGate(i, 4)`'s matrix.
- **Hardware-efficient ansatz:** alternating layers of single-qubit
  rotations (`R_z`, `R_x`) and entangling KLM CNOTs. The Phase-4
  ``klm_cnot`` is probabilistic, so the cost function will need to
  track success probability (or use a noiseless exact-evolution
  surrogate for VQE optimisation; the KLM CNOT can be replaced with a
  unitary CZ for the optimisation loop and reinstated as the KLM
  gate at the end for verification).
- **Energy estimator:** ``E(θ) = ⟨ψ(θ)\|H\|ψ(θ)⟩``. For the
  noiseless surrogate this is a deterministic matrix product on the
  dual-rail Fock state; for the KLM-based estimator each Pauli term
  expectation requires a measurement-basis change and shot-noise
  averaging (out of scope unless required).
- **Optimiser:** `scipy.optimize.minimize` with method `'COBYLA'` or
  `'SLSQP'`. Initial parameters drawn uniformly in `[0, 2π)`.

Acceptance gates for Phase 6:

1. **Exact diagonalisation reference:** assemble the 16-by-16
   four-qubit Heisenberg matrix in the dual-rail logical basis and
   diagonalise it with `numpy.linalg.eigh`. The smallest eigenvalue
   is `E_0`.
2. **VQE reaches `E_0` to `< 1e-3` of the spectrum width:** `(E_VQE
   − E_0) / (E_max − E_0) < 1e-3` for the deterministic-CZ surrogate
   ansatz with at least 3 layers.
3. **Ansatz expressivity check:** the variational subspace covers
   the ground state of the un-frustrated Heisenberg model
   (`J_{12} = J_{23} = J_{34} = J_{41} = 1`) and the frustrated
   case (`J_{13} = J_{24} = 1` added).
4. **No new tolerance constants** unless a numerical observation
   forces one (record under `F6.x` in `docs/findings.md`).

Phase 6 may not modify any file in `src/hqp/singh/*`,
`src/hqp/optics/*`, `src/hqp/algorithms/klm.py`, or
`src/hqp/algorithms/boson_sampling.py`, and may not relax any
Phase-0/1/2/3/4/5 test.
