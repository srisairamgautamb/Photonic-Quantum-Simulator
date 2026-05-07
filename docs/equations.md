# `docs/equations.md` — Catalog of Singh 2018 equations implemented in `hqp`

> Citation: **Singh, P. (2018).** *Novel Fourier Quadrature Transforms and
> Analytic Signal Representations for Nonlinear and Non-stationary Time-series
> Analysis.* R. Soc. Open Sci. **5**: 181131.
> Local copy: [`refs/singh2018.pdf`](../refs/singh2018.pdf).
>
> Page numbers below match the published Royal Society Open Science PDF
> (the `rsos.181131` printing). They are also marked in the right margin of the
> PDF (`R. Soc. open sci. 5: 181131`).

This file is the **single source of truth** for which equations `hqp`
implements. Every Singh-derived public function must cite the equation
listed here in its docstring with the exact pattern
`# Implements Singh 2018 Eq. (X.Y)`.

Tests `tests/test_singh_eq31.py` and `tests/test_singh_eq37.py` enforce the
docstring citation by string-searching the modules.

---

## §2 — GAS overview, IF/IA/IP, FDM model

| Eq.  | Page | Statement | Used by |
|------|------|-----------|---------|
| 2.1  | 3    | `z[n] = x[n] + j·x̃[n]` — Gabor analytic signal | `singh/fsas.py` (reference baseline) |
| 2.2  | 3    | Hilbert transform `x̃[n] = x[n] * h[n]` with kernel `h[n] = (1 − cos(πn))/(πn)` | `singh/fsas.py:gas_via_ht` |
| 2.3  | 4    | GAS via IDFT, even-`N` and odd-`N` cases (the practically realisable formula satisfying P1–P5) | `singh/fsas.py:gas_via_idft` |
| 2.4a | 4    | Polar form `z[n] = a[n] exp(j φ[n])` | `singh/tfe.py:polar` |
| 2.4b | 4    | IA `a[n] = √(x²[n] + x̃²[n])` | `singh/tfe.py:instantaneous_amplitude` |
| 2.4c | 4    | IP `φ[n] = arctan(x̃[n] / x[n])` (use `atan2`) | `singh/tfe.py:instantaneous_phase` |
| 2.4d | 4    | IF `f[n] = ω_d[n] / (2π)` | `singh/tfe.py:instantaneous_frequency` |
| 2.5a | 4    | Forward finite difference of phase: `φ_d[n] = φ[n+1] − φ[n]` | `singh/tfe.py:phase_diff` (mode `"ffd"`) |
| 2.5b | 4    | Backward finite difference: `φ_d[n] = φ[n] − φ[n−1]` | `singh/tfe.py:phase_diff` (mode `"bfd"`) |
| 2.5c | 4    | Central finite difference: `φ_d[n] = (φ[n+1] − φ[n−1]) / 2` | `singh/tfe.py:phase_diff` (mode `"cfd"`) |
| 2.6  | 4    | Positive-IF rule `ω[n] = φ_d[n]` if `φ_d ≥ 0`, else `φ_d[n] + π` | `singh/tfe.py:positive_if` |
| 2.7  | 4    | FDM model `z[n] = a₀ + Σᵢ aᵢ[n] exp(j φᵢ[n])` (AFIBF expansion) | `singh/fdm.py:reconstruct` |

---

## §3.1 — DCT and DST transform matrices (Eq. 3.1)

Equation **3.1** (page 5) lists eight DCTs `C₁ … C₈` and eight DSTs
`S₁ … S₈`, with element `(C_i)_{nk}` and `(S_i)_{nk}` formulas. The eight
DCTs differ in whether the boundary samples carry the
`γ_n, γ_k, σ_n, σ_k, ε_n, ε_k = 1/√2` half-sample weights, and in whether the
indices are shifted by `1/2`. Constants `a = √(2/(N−1))`, `b = √(2/N)`,
`c = 2/√(2N−1)`, `d = 2/√(2N+1)`.

| Sub-eq | Singh symbol | `hqp` symbol | Implemented by |
|--------|--------------|--------------|----------------|
| 3.1 (C₁)  | `(C₁)_{nk} = a γ_n γ_k cos(nkπ/(N−1))` | `dct_dst.C1(N)` | `singh/dct_dst.py` |
| 3.1 (C₂)  | `(C₂)_{nk} = b σ_k cos((n+½)·kπ/N)`     | `dct_dst.C2(N)` | `singh/dct_dst.py` |
| 3.1 (C₃)  | `(C₃)_{nk} = b σ_n cos((k+½)·nπ/N)`     | `dct_dst.C3(N)` | `singh/dct_dst.py` |
| 3.1 (C₄)  | `(C₄)_{nk} = b cos((n+½)(k+½)π/N)`      | `dct_dst.C4(N)` | `singh/dct_dst.py` |
| 3.1 (C₅)  | `(C₅)_{nk} = c σ_n σ_k cos(nk·2π/(2N−1))` | `dct_dst.C5(N)` | `singh/dct_dst.py` |
| 3.1 (C₆)  | `(C₆)_{nk} = c ε_n σ_k cos((n+½)·k·2π/(2N−1))` | `dct_dst.C6(N)` | `singh/dct_dst.py` |
| 3.1 (C₇)  | `(C₇)_{nk} = c ε_k σ_n cos((k+½)·n·2π/(2N−1))` | `dct_dst.C7(N)` | `singh/dct_dst.py` |
| 3.1 (C₈)  | `(C₈)_{nk} = d cos((n+½)(k+½)·2π/(2N+1))` | `dct_dst.C8(N)` | `singh/dct_dst.py` |
| 3.1 (S₁)  | `(S₁)_{nk} = b sin(nkπ/N)`              | `dct_dst.S1(N)` | `singh/dct_dst.py` |
| 3.1 (S₂)  | `(S₂)_{nk} = b ε_k sin((n+½)(k+1)π/N)`  | `dct_dst.S2(N)` | `singh/dct_dst.py` |
| 3.1 (S₃)  | `(S₃)_{nk} = b ε_n sin((k+½)(n+1)π/N)`  | `dct_dst.S3(N)` | `singh/dct_dst.py` |
| 3.1 (S₄)  | `(S₄)_{nk} = b sin((n+½)(k+½)π/N)`      | `dct_dst.S4(N)` | `singh/dct_dst.py` |
| 3.1 (S₅)  | `(S₅)_{nk} = c sin(nk·2π/(2N−1))`       | `dct_dst.S5(N)` | `singh/dct_dst.py` |
| 3.1 (S₆)  | `(S₆)_{nk} = c sin((n+½)·k·2π/(2N−1))`  | `dct_dst.S6(N)` | `singh/dct_dst.py` |
| 3.1 (S₇)  | `(S₇)_{nk} = c sin((k+½)·(n+1)·2π/(2N−1))` | `dct_dst.S7(N)` | `singh/dct_dst.py` |
| 3.1 (S₈)  | `(S₈)_{nk} = c ε_n ε_k sin((n+½)(k+½)·2π/(2N−1))` | `dct_dst.S8(N)` | `singh/dct_dst.py` |

**Inverses**: orthogonality (`Cᵢ⁻¹ = Cᵢᵀ`, `Sᵢ⁻¹ = Sᵢᵀ`) is asserted in
`tests/test_singh_eq31.py` to `1e-12`.

**Order note (Singh, page 5, last sentence of §3 first block):** matrices
`S̃₁, S̃₂, S̃₃, S̃₅, S̃₇, C̃₁, C̃₅` are of order `(N−1)`; the rest are of order
`N`. We implement that asymmetry exactly.

---

## §3.2 — Companion (tilde) matrices (Eq. 3.2)

Equation **3.2** (page 5) defines 8 `S̃_i` (sine-with-cosine-frequencies) and
8 `C̃_i` (cosine-with-sine-frequencies). They are the structural partners
needed to express the FCQT/FSQT as a real orthogonal matrix product.
Implementation: `singh/tilde.py` exposes `S_tilde(i, N)` and
`C_tilde(i, N)`. Tests in `tests/test_singh_eq31.py` confirm `S̃_iᵀ C_i` and
`C̃_iᵀ S_i` are real orthogonal to `1e-12`.

---

## §3.3 — FCQT/FSQT and 16 FSAS representations (Eq. 3.3)

Equation **3.3** (page 6) defines the entire transform machinery:

```
X_{ci}  = C_i · x                               (forward DCT)
x       = C_iᵀ · X_{ci}                         (inverse DCT)
x̃_{ci}  = S̃_iᵀ · X_{ci}  =  S̃_iᵀ C_i · x         (FCQT,        Eq. 3.3 line 2)
z̃_{ci}  = x + j · x̃_{ci}                        (DCT-based FSAS, Eq. 3.3 line 3)
X_{si}  = S_i · x                               (forward DST)
x       = S_iᵀ · X_{si}                         (inverse DST)
x̃_{si}  = C̃_iᵀ · X_{si}  =  C̃_iᵀ S_i · x         (FSQT,        Eq. 3.3 line 6)
z̃_{si}  = x̃_{si} + j · x                        (DST-based FSAS, Eq. 3.3 line 7)
```

This single equation produces **8 FCQTs**, **8 FSQTs**, **8 DCT-ASRs**,
**8 DST-ASRs** — 16 FSAS in total.

Implementations:

| Symbol | Module | Function |
|--------|--------|----------|
| `x̃_{ci}`           | `singh/fqt.py` | `fcqt(i, x)` |
| `z̃_{ci}`           | `singh/fsas.py` | `fsas_dct(i, x)` |
| `x̃_{si}`           | `singh/fqt.py` | `fsqt(i, x)` |
| `z̃_{si}`           | `singh/fsas.py` | `fsas_dst(i, x)` |
| All 16 collectively | `singh/fsas.py` | `fsas_all(x) -> dict[str, ndarray]` |

---

## §3.4–3.10 — DCT-2 worked example (Eq. 3.4–3.10)

The paper picks DCT-2 (the most common DCT) for the worked example.

| Eq.  | Page | Statement | Used by |
|------|------|-----------|---------|
| 3.4  | 6 | `X_{c2}[k] = √(2/N) σ_k Σₙ x[n] cos(πk(2n+1)/(2N))` | `singh/dct_dst.py:dct2_explicit` (sanity-check against `scipy.fft.dct(..., type=2, norm="ortho")`) |
| 3.5  | 6 | IDCT-2 | `singh/dct_dst.py:idct2_explicit` |
| 3.6  | 6 | Cosine-basis orthogonality | unit test `tests/test_singh_eq31.py::test_cos_basis_orthogonal` |
| 3.7  | 6 | **FCQT for DCT-2:** `x̃_{c2}[n] = √(2/N) Σₖ X_{c2}[k] sin(πk(2n+1)/(2N))` | `singh/fqt.py:fcqt2` |
| 3.8  | 6 | Inverse map `X̃_{c2}[k] = √(2/N) Σₙ x̃_{c2}[n] sin(πk(2n+1)/(2N))` | `singh/fqt.py:ifcqt2` |
| 3.9  | 6 | DC-zero convention `X̃_{c2}[0] = 0`, else `X_{c2}[k]` | `singh/fqt.py:_zero_dc` |
| 3.10 | 7 | Sine-basis orthogonality | `tests/test_singh_eq31.py::test_sin_basis_orthogonal` |

---

## §3.11–3.12 — Featured DCT-2 FSAS (Eq. 3.11)

Equation **3.11** (page 7) defines our *primary* FSAS representation:

```
z̃_{c2}[n] = √(2/N) Σₖ σ_k X_{c2}[k] exp( j π k (2n+1) / (2N) )
          = x[n] + j · x̃_{c2}[n]
```

This is the FSAS that wraps a `PhotonMode` in `src/hqp/optics/modes.py` —
equation **3.11** is the canonical "how do I turn a real signal into a
complex amplitude" rule for `hqp`.

| Eq.  | Page | Statement | Used by |
|------|------|-----------|---------|
| 3.11 | 7    | DCT-2 FSAS (primary) | `singh/fsas.py:fsas_dct2`, `optics/modes.py:PhotonMode.from_real_signal` |
| 3.12 | 7    | Non-orthogonality breakdown of `⟨x[n], x̃_{c2}[n]⟩`, including the closed form for `Σ_{m,k}` | `tests/test_singh_eq37.py::test_inner_product_breakdown` (numerical match within `1e-10`) |

---

## §3.13–3.17 — DCT-FDM and ZPF mask (Eq. 3.13–3.17, Algorithm 1)

| Eq.  | Page | Statement | Used by |
|------|------|-----------|---------|
| 3.13 | 7    | `z̃_{c2}[n] = Σᵢ z̃_{c2i}[n]` — FSAS decomposition into AFIBFs | `singh/fdm.py:fdm_dct_fsas` |
| 3.14 | 8    | AFIBF formula `z̃_{c2i}[n] = √(2/N) Σ_{k=N_{i−1}+1}^{N_i} X_{c2}[k] exp(jπk(2n+1)/(2N)) = xᵢ[n] + j·x̃_{c2i}[n]` | `singh/fdm.py:_afibf` |
| 3.15 | 8    | GAS-FDM `ẑ[n] = Σᵢ ẑᵢ[n]` | `singh/fdm.py:fdm_dct_gas` |
| 3.16 | 8    | `xᵢ[n] = √(2/N) Σ_{k=N_{i−1}+1}^{N_i} X_{c2}[k] cos(πk(2n+1)/(2N))` (the FIBF) | `singh/fdm.py:_fibf` |
| 3.17 | 8    | ZPF mask `Hᵢ[k] = 1` for `N_{i−1} ≤ k ≤ N_i`, else `0` | `singh/fdm.py:zpf_mask` |
| Algo 1 | 9 | DCT-FDM pipeline: pick cut-offs → DCT → mask → IDCT/FSAS each band → repeat | `singh/fdm.py:fdm` (driver), with helper steps `_step_*` |

**Cut-off conventions (Singh page 9, dyadic example):** `[0, F_s/2^M], …, [F_s/2², F_s/2]`
mapped to `Nᵢ = round(N / 2^{M+1−i})`. We expose `cutoffs="dyadic"`,
`cutoffs="equal"`, `cutoffs="equal_energy"`, and `cutoffs=Sequence[int]`.

---

## §3.18 — TFE distribution from FSAS-FDM and GAS-FDM (Eq. 3.18a, 3.18b)

| Eq.   | Page | Statement | Used by |
|-------|------|-----------|---------|
| 3.18a | 8    | `z̃_{c2i}[n] = âᵢ[n] e^{j φ̂ᵢ[n]}`, `φ̂ᵢ[n] = arctan(x̃_{c2i}[n]/xᵢ[n])`, `ω̂ᵢ[n] = φ̂_{di}[n]` | `singh/tfe.py:tfe_fsas_fdm` |
| 3.18b | 8    | `ẑᵢ[n] = âᵢ[n] e^{j φ̂ᵢ[n]}`, `φ̂ᵢ[n] = arctan(x̃ᵢ[n]/xᵢ[n])`, `ω̂ᵢ[n] = φ̂_{di}[n]` | `singh/tfe.py:tfe_gas_fdm` |
| 3.18 (3-D plot) | 8 | `{n, f̂ᵢ[n], âᵢ[n]}` and `{n, f̂ᵢ[n], âᵢ²[n]}` | `viz/tfe_plot.py:plot_3d_tfe` |

---

## §4 — Reproducible figure validation (paper §4)

These are not separate equations but **acceptance gates** for Phase 0.

| Test | Phase-0 acceptance | Singh ref |
|------|--------------------|-----------|
| `tests/test_fdm_impulse.py` | Unit impulse `δ[n − 499]`, `F_s = 100 Hz`, `N = 1000`. The FSAS IF must converge to `F_s/4 = 25 Hz` with `‖IF − 25‖_∞ / 25 < 1e-6` *at the impulse location* (Singh §4.1, Fig. 2). | §4.1, Fig. 2 |
| `tests/test_fdm_chirp.py`  | Chirp `5 → 100 Hz` over `t ∈ [0, 1] s`, `F_s = 1000 Hz`. The FSAS-TFE ridge must match the analytic instantaneous frequency `f(t) = 5 + 95·t` Hz with mean-absolute-error `< 1e-3 · 100 Hz` away from the boundaries (Singh §4.2, Fig. 3). | §4.2, Fig. 3 |

---

## 6. Citations from each implementation file

Each implementation module begins with a header like:

```python
"""singh/fsas.py — Fourier–Singh Analytic Signal representations.

References
----------
Singh, P. (2018). R. Soc. Open Sci. 5: 181131.
  - Eq. (2.1):  GAS  z[n] = x[n] + j·x̃[n]                      (page 3)
  - Eq. (3.3):  FQT/FSAS unifying definition                  (page 6)
  - Eq. (3.11): DCT-2 FSAS (primary representation)           (page 7)

This module is *signal processing only*. The mapping to LOQC is documented
in docs/bridge.md.
"""
```

The exact pattern `Eq. (X.Y)` is required — `tests/test_singh_eq31.py`
greps for it on import.
