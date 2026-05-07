# Phase 6 — Four-site Heisenberg VQE (`hqp.algorithms.vqe_heisenberg`)

**Status:** ✅ Complete. All Phase-6 acceptance gates pass; 25 tests on
`tests/test_vqe_heisenberg.py`, **98 % coverage** on
`src/hqp/algorithms/vqe_heisenberg.py`. Full suite: 396 passed,
12 xfail (the four documented Singh Eq. (3.1) variants from F0.2).
Project-wide coverage: 98 %.

> Modules: `src/hqp/algorithms/vqe_heisenberg.py`, `src/hqp/algorithms/__init__.py` (exports).
> Tests: `tests/test_vqe_heisenberg.py`.

---

## 1. Acceptance gates and observed numbers

| Gate (per `docs/phase_notes/phase5.md` §5 hand-off) | Tolerance | Observed | Status |
|---|---|---|---|
| **Exact diagonalisation reference (un-frustrated):** `E_0 = −8` for 4-site ring (J=1) | `< 1e-12` | exact within numerical eps | ✅ |
| **Exact diagonalisation reference (frustrated):** `E_0 = −6` for K_4 (J = J_diag = 1) | `< 1e-12` | exact within numerical eps | ✅ |
| **Two-qubit Heisenberg eigenvalues:** `{−3, +1, +1, +1}` | `< 1e-12` | passes | ✅ |
| **VQE convergence (un-frustrated):** `(E_VQE − E_0) / (E_max − E_0) < 1e-3` for ≥ 3 layers | `< 1e-3` | observed `≈ 4e-9` (8 decades better) | ✅ |
| **VQE convergence (frustrated K_4):** same tolerance | `< 1e-3` | observed `≈ 9e-10` | ✅ |
| **Hamiltonian Hermiticity** ‖H − H†‖ | exact | exact | ✅ |
| **CNOT lifted truth table** on 2 qubits | exact | passes | ✅ |
| **Ansatz at θ = 0 returns `\|0…0⟩`** | `< 1e-15` | exact | ✅ |
| **Ansatz state norm = 1** at random θ | `< 1e-12` | passes | ✅ |
| **Energy expectation real for Hermitian H** | imag `< 1e-12` | passes | ✅ |
| **Diagonal energy at θ = 0** for ring is `+4` (sum of `Z·Z` on `\|0000⟩`) | `< 1e-12` | exact | ✅ |
| **Logical→Fock cross-check:** every 4-bit logical state lifts to the correct 8-mode dual-rail Fock state | exact | passes for all 16 basis states | ✅ |
| Coverage on `hqp.algorithms.vqe_heisenberg` | `> 85 %` (project rule) | **98 %** | ✅ |

The two starred Phase-5 acceptance gates (un-frustrated and
frustrated convergence to `< 1e-3`) are met by `~6` decades on the
un-frustrated case and `~6` decades on the frustrated case. Each
VQE call uses `n_restarts = 8` with seeded RNG; total wall time per
acceptance test is ~10–15 s. Both VQE tests carry `@pytest.mark.slow`
so they can be deselected via `pytest -m "not slow"`.

---

## 2. Findings

Two new entries (`F6.1`, `F6.2`) appended to
[`docs/findings.md`](../findings.md):

- **F6.1** — VQE runs entirely in the 16-dim *logical* basis with
  dense Pauli matrices, not in the 330-dim dual-rail Fock space. The
  cross-check `test_logical_state_lifts_to_dual_rail_fock_state`
  locks the correspondence between this module's convention and the
  Phase-4 `dual_rail_basis_state` helper.
- **F6.2** — Hardware-efficient-ansatz cost surfaces are non-convex;
  reliably hitting `E_0` to `< 1e-3` requires multiple random
  restarts (default `n_restarts = 8`). Tests use seeded RNGs for
  reproducibility.

No new tolerance constants. Phase 6 reuses ad-hoc `1e-12` for
amplitude / energy comparisons in tests; the `< 1e-3` VQE convergence
tolerance is the *acceptance gate* itself.

---

## 3. What is **not** in Phase 6

- **No KLM-CNOT-based VQE.** The optimisation uses the
  *deterministic* `cnot_lifted` matrix (a `2ⁿ × 2ⁿ` permutation),
  not :func:`hqp.algorithms.klm.klm_cnot` (probabilistic, `P = 1/16`
  per gate). For an `n`-CNOT circuit the KLM success probability
  decays as `(1/16)^n`, so direct shot-based optimisation is
  impractical without the KLM teleportation gadget (out of scope —
  see Phase 4 §3). The optimal `θ` returned by `vqe` can be replayed
  through `klm_cnot` post-hoc; the post-selected output then matches
  the `cnot_lifted` result up to overall amplitude.
- **No barren-plateau diagnostics.** Larger ansätze are known to
  exhibit gradient variance vanishing exponentially in qubit count
  (McClean et al. 2018). At `n = 4`, `L = 3` we are well below the
  regime where this matters; no diagnostic is shipped.
- **No support for non-Hermitian operators.** :func:`vqe` accepts
  any 2D complex matrix but only ``H = H†`` makes physical sense; we
  do not validate Hermiticity (the energy expectation is real anyway
  by construction of the cost function).
- **No GPU / Numba acceleration.** Pure NumPy. The 16-dim ansatz
  evaluation is `~5 ms` per call; the slow VQE tests take ~15 s
  each because of `8 × ~250` ansatz calls per scipy run.
- **No analytical gradients.** SciPy's COBYLA is gradient-free,
  which is appropriate for the small parameter count and avoids
  having to differentiate the ansatz analytically.
- **No mixed-state / density-matrix support.** Pure-state ansatz
  only. Density-matrix support would be needed for noisy VQE; out of
  scope.

---

## 4. Files added in Phase 6

```
src/hqp/algorithms/vqe_heisenberg.py   # heisenberg_hamiltonian,
                                       # ring_edges, frustrated_edges,
                                       # cnot_lifted,
                                       # hardware_efficient_ansatz,
                                       # energy_expectation, vqe,
                                       # exact_eigenvalues,
                                       # exact_ground_state_energy,
                                       # relative_energy_error
src/hqp/algorithms/__init__.py         # exports updated
tests/test_vqe_heisenberg.py           # 25 tests, 98 % coverage on
                                       # vqe_heisenberg.py
docs/phase_notes/phase6.md             # this file
docs/findings.md                       # F6.1, F6.2 appended
```

No changes to `src/hqp/singh/*`, `src/hqp/optics/*`,
`src/hqp/algorithms/klm.py`, `src/hqp/algorithms/boson_sampling.py`,
or `src/hqp/constants.py`. The Phase-0 through Phase-5 acceptance
gates remain green.

---

## 5. Hand-off to Phase 7

Phase 7 (`src/hqp/analysis/*`) closes the loop on the Singh framework
that started this project. Three submodules:

- `analysis/tfe_pipeline.py` — combine FDM (Phase 0
  `singh.fdm.fdm_dct_fsas`) with the TFE distribution (Phase 0
  `singh.tfe.tfe_distribution`) into a single "decompose-and-plot"
  pipeline. Re-uses the Phase-0 chirp test signal as a smoke test.
- `analysis/classical_simulability.py` — implement the
  Rahimi-Keshari–Ralph–Caves 2016 sufficient-conditions criterion for
  classical simulability of LOQC: given a noise model
  (photon-loss parameter `ε`, dark-count rate `δ`, and mode-mismatch
  visibility `v`), report whether the BosonSampling experiment
  defined by a given `(M, n, U)` is in the classically tractable
  regime per their Eq. 19.
- `analysis/soqcs_crosscheck.py` — for a small set of canonical LOQC
  unitaries (BS50, MZI, the Phase-2 `BeamSplitter`), generate output
  Fock-state distributions in `hqp` and verify they agree with the
  values given in the SOQCS *SoftwareX* (2023) paper to `< 1e-10`.
  The SOQCS Python interface is *not* a runtime dependency; the
  cross-check uses literal arrays from the published paper.

Acceptance gates for Phase 7:

1. **TFE round-trip:** the 5–100 Hz chirp from Phase-0
   `test_fdm_chirp.py` decomposed by `fdm_dct_fsas` and
   re-spectrogrammed by `tfe_distribution` reproduces the
   instantaneous-frequency ridge to `CHIRP_RIDGE_REL_MAE_TOL = 5e-3`.
2. **Rahimi-Keshari classical-simulability boundary:** for at least
   one Phase-5 BosonSampling instance lying *inside* the classical
   regime, `classical_simulability.is_classically_tractable(...)`
   returns `True` and the criterion is reproduced to numerical
   eps relative to its published Eq. 19.
3. **SOQCS agreement:** at least one canonical (M, n, U) triple
   matches the SOQCS-cited output distribution to `< 1e-10`.
4. **No new tolerance constants** unless a numerical observation
   forces one (record under `F7.x` in `docs/findings.md`).

Phase 7 may not modify any file in `src/hqp/singh/*`,
`src/hqp/optics/*`, `src/hqp/algorithms/*`, or
`src/hqp/constants.py`, and may not relax any
Phase-0/1/2/3/4/5/6 test.
