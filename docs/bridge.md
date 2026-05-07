# `docs/bridge.md` — The honest interpretive mapping

> **This document defines the bridge between the Singh 2018 signal-processing
> framework and the Linear Optical Quantum Computing (LOQC) layer that `hqp`
> builds on top of it. Every claim in this file is constrained by the honesty
> rules in the project README and must be cited when invoked elsewhere in the
> code or documentation.**

---

## 0. Honesty preamble (read before anything else)

1. **Singh 2018 is a pure signal-processing paper.** It introduces the
   Fourier Cosine/Sine Quadrature Transforms (FCQT/FSQT, collectively FQT),
   16 Fourier–Singh Analytic Signal representations (FSAS), the
   Fourier Decomposition Method (FDM, Algorithm 1), and a discrete
   time–frequency–energy (TFE) representation (Eq. 3.18). It contains
   **zero quantum-computing content**. There is no claim — anywhere in the
   paper — that FSAS represents a photonic mode, that FQT is a unitary on a
   Fock space, or that FDM produces a beam-splitter network.

2. **The mapping FQT → optical unitary and FSAS → photonic mode amplitude is
   ours, and is interpretive.** It is mathematically *consistent* (the
   transforms are real-orthogonal so they preserve the L²-norm of a real
   signal vector, which is precisely what a passive-optical unitary does to
   the vector of complex mode amplitudes), but it is not derived from the
   physics of light. Every Singh-derived block in `hqp` therefore has a
   single, well-defined role: it provides the *numerical core* (DCT/DST
   matrices, real-orthogonal block structure, AM–FM decomposition,
   instantaneous frequency / amplitude estimation). The *physical
   interpretation* — that those numbers represent photon-mode amplitudes —
   is layered on top in `src/hqp/optics/` and `src/hqp/algorithms/` and is
   explicit, never silent.

3. **Quantum advantage in LOQC is permanent-bound.** A Fock-state input
   `|n_1,…,n_M⟩` of `n` photons in `M` modes scattered through an `M×M`
   unitary `U` produces output amplitudes whose magnitudes squared depend on
   the **permanent** of an `n×n` submatrix of `U`. The permanent is `#P`-hard
   (Valiant, 1979), and Aaronson & Arkhipov (2011) showed that approximate
   sampling from this distribution is classically intractable assuming
   standard complexity conjectures. **The Singh framework does not change
   this.** `hqp` evaluates permanents with Ryser's `O(n·2ⁿ)` algorithm in
   Phase 5; the FSAS representation only buys us a fast, structured CPU
   pipeline, not a complexity reduction. Comments in
   `src/hqp/algorithms/boson_sampling.py` repeat this disclaimer in line.

4. **The Fock layer (Phase 3) is original code, not Singh code.** The
   bosonic-statistics layer in `src/hqp/optics/fock.py` is built from
   first principles using truncated Fock-state vectors with the standard
   creation/annihilation operators. Singh's framework supplies the *mode
   amplitudes* that this layer decorates; it does not supply the bosonic
   commutation relations or the multi-photon coincidence statistics. This
   distinction is restated in the Phase 3 module docstring.

---

## 1. Notation table

| Singh 2018 symbol | Singh 2018 name | `hqp` interpretation |
|---|---|---|
| `x[n]`           | real input signal of length `N` | real part of a single-mode optical amplitude on the time grid |
| `x̃_{ci}[n]`     | FCQT of `x` (Eq. 3.3)            | quadrature partner of the real amplitude (the "imaginary channel") |
| `z̃_{ci}[n]`     | DCT-based FSAS (Eq. 3.3, 3.11)   | complex single-mode amplitude `a(t)` of an LOQC photon mode |
| `C_i, S_i`       | DCT/DST transform matrices (Eq. 3.1) | building blocks of the orthogonal block of an optical unitary |
| `S̃_iᵀ C_i, C̃_iᵀ S_i` | composite quadrature transform (Eq. 3.3) | the orthogonal `M×M` matrix factor of a passive-optical unitary; phase shifters multiply this by a diagonal `e^{iφ}` |
| `M`              | number of FIBFs in FDM (Eq. 2.7, 3.13) | number of optical modes in the multi-mode container |
| `H_i[k]`         | ZPF mask (Eq. 3.17)              | mode-selection (or beam-splitting) filter mask |
| `a_i[n], φ_i[n], ω_i[n]` | IA, IP, IF of `i`-th FIBF (Eq. 2.4, 3.18) | mode occupation envelope, phase, instantaneous frequency |
| `Algorithm 1`    | DCT-FDM pipeline                 | multi-mode unitary applied to a single input mode (M-output channels) |

---

## 2. Layer-by-layer mapping

### Layer 0 — Singh math engine (`src/hqp/singh/`)

This is *pure paper code*. Every public function has a docstring that names
the paper equation it implements (e.g. `# Implements Singh 2018 Eq. (3.7)`).
No quantum-computing terminology appears in this layer.

| Module | Implements | Singh ref |
|---|---|---|
| `dct_dst.py` | The 8 `C_i` and 8 `S_i` matrices and their inverses | Eq. (3.1) |
| `tilde.py`   | The 8 `S̃_i` and 8 `C̃_i` companion matrices         | Eq. (3.2) |
| `fqt.py`     | All 16 FCQT/FSQT linear maps as orthogonal products  | Eq. (3.3), Eq. (3.7), Eq. (3.10) |
| `fsas.py`    | All 16 FSAS complex representations                   | Eq. (3.3), Eq. (3.11) |
| `fdm.py`     | DCT-FDM Algorithm 1 with ZPF masks                    | Eq. (3.13)–(3.17), Algorithm 1 (p. 9) |
| `tfe.py`     | Instantaneous amplitude / frequency / energy plots    | Eq. (2.4), (2.6), (3.18) |

**Validation gate**: Phase 0 may not be marked complete until the impulse
test reproduces Singh Fig. 2 with relative error `< 1 × 10⁻⁶` and the
chirp test reproduces Singh Fig. 3 visually and within `< 1 × 10⁻³` on the
TFE ridge.

### Layer 1 — Optical modes (`src/hqp/optics/modes.py`)

A `PhotonMode` is, internally, a single FSAS signal `z̃_{c2}[n]` (Eq. 3.11)
plus a small metadata header (frequency grid, sampling rate, mode index).
The interpretation is:

- **Vacuum** = the all-zero signal of length `N`.
- **Single-photon injection** = a unit impulse `δ[n − n_0]` of total energy 1
  pushed through the FSAS pipeline, yielding a complex envelope localized
  around `n_0` with instantaneous frequency `F_s/4` (Singh §4.1).
- **Multi-photon container** = a list of `PhotonMode` objects sharing a
  common time grid; the `MultiMode` aggregator stores them as an `M×N`
  complex array.

This interpretation only uses paper-derived structure (energy preservation,
the IA/IF/IP decomposition); it does **not** invoke bosonic statistics. That
job belongs to Layer 3.

### Layer 2 — Beam splitters, phase shifters, MZIs (`src/hqp/optics/gates.py`)

A passive-optical unitary on `M` modes is built as

```
U = D₂(φ) · O · D₁(ψ)
```

where `O` is a real orthogonal `M×M` matrix and `D₁, D₂` are diagonal
unitaries holding mode-wise phase shifts. Singh Eq. (3.3) tells us that the
composite map `S̃_iᵀ C_i` (or `C̃_iᵀ S_i`) is real orthogonal — *any* real
orthogonal block is admissible — so we can build the `O` factor of `U` as a
product of such blocks. Two-mode beam splitters (`BS(θ, φ)`) and single-mode
phase shifters (`PS(φ)`) are the elementary blocks; Reck (1994) and
Clements (2016) decompositions then express *any* `M×M` unitary as a
sequence of these. **No quantum-computing semantics enters yet** — at this
stage we are still operating on amplitude vectors. Unitarity is asserted to
`1e-12` in tests (`test_beam_splitter_unitarity.py`).

### Layer 3 — Fock space (`src/hqp/optics/fock.py`) — *NEW code, not from Singh*

This layer introduces bosonic statistics. We work in the truncated Fock
space `F_M^{(n_max)}` of `M` modes with at most `n_max` photons per mode,
spanned by basis states `|n_1, …, n_M⟩` with `Σ n_i ≤ N_total`. Creation and
annihilation operators `a_i^†, a_i` act as standard:

```
a_i^† |…, n_i, …⟩ = √(n_i + 1) |…, n_i + 1, …⟩
a_i   |…, n_i, …⟩ = √n_i       |…, n_i − 1, …⟩
```

A passive-optical unitary `U` from Layer 2 lifts to the Fock space via the
Heisenberg map `a_j^† → Σ_k U_{jk} a_k^†`, and the resulting matrix
elements are what couple our Layer-1/2 amplitude vectors to physical
photon-counting measurements.

> **This layer is original to `hqp`.** Singh 2018 does not contain Fock
> spaces, second-quantized creation/annihilation operators, or
> permanent-based amplitudes. We document this prominently in the
> `fock.py` module docstring.

### Layer 4 — KLM gates (`src/hqp/algorithms/klm.py`)

Standard KLM (Knill–Laflamme–Milburn 2001; Kok et al. RMP 2007 §IV):
dual-rail qubit encoding, NS-1 nonlinear sign gate via two ancilla photons +
post-selection, KLM CS gate, KLM CNOT, single-qubit Hadamard and rotations.
Feed-forward is encoded as a `branch_on_measurement` callable on the
circuit. **None of this is in Singh 2018.** The module docstring cites
Kok et al. RMP **79**, 135 (2007), §IV.A and §IV.B.

### Layer 5 — BosonSampling (`src/hqp/algorithms/boson_sampling.py`)

Implements the Aaronson–Arkhipov problem: Haar-random `M×M` unitary,
Fock input `|1, 1, …, 1, 0, …, 0⟩` of `n` photons in the first `n` modes,
and output sampling with amplitudes given by `n×n` permanents of
sub-matrices of `U`. Uses Ryser's `O(n·2ⁿ)` algorithm; the inline comment
**explicitly states** that the Singh pipeline does not reduce this
complexity.

### Layer 6 — Heisenberg VQE (`src/hqp/algorithms/vqe_heisenberg.py`)

Variational ground-state search for the 4-site frustrated Heisenberg model
of Ma, Dakić, Zeilinger et al., *Sci. Rep.* **4**, 3583 (2014). The ansatz
is built from KLM gates from Layer 4; the cost function is the expectation
value of the Heisenberg Hamiltonian under the Layer-3 Fock representation.
Validated against exact diagonalization of the 16-dimensional spin-1/2
Hilbert space.

### Layer 7 — Analysis (`src/hqp/analysis/`)

Closes the loop back to Singh: the FDM-TFE pipeline (`tfe_pipeline.py`) is
applied to circuit outputs to give a time–frequency–energy plot of any LOQC
state evolution. `classical_sim_bounds.py` implements the
Rahimi-Keshari et al. (PRX **6**, 021039) classical-simulability test.
`benchmarks_vs_soqcs.py` runs shared circuits against SOQCS where
available.

---

## 3. What is *not* claimed

The following statements are **explicitly disclaimed** by this project:

- ❌ "FSAS gives quantum advantage." — No. Permanents are still `#P`-hard.
- ❌ "Singh 2018 contains a quantum algorithm." — No. It is a TFR paper.
- ❌ "FDM is a beam-splitter network in disguise." — No. FDM is an
  AM–FM decomposition; we *use* its orthogonal-block structure to build
  beam-splitter networks, but the physics is added by us.
- ❌ "Photon-number conservation is automatic from Singh." — No. It is
  enforced by the Fock layer in Phase 3, which is our code.
- ❌ "This simulator escapes the boson-sampling complexity barrier." — No.
  It is a CPU simulator of polynomial space and exponential time in `n`.

---

## 4. Where each claim is enforced in code

| Claim | Enforced by |
|-------|-------------|
| Singh equation citation in every Phase 0 docstring | `tests/test_singh_eq31.py`, `test_singh_eq37.py` (string-search the docstrings) |
| `#P`-hard disclaimer in BosonSampling module | `src/hqp/algorithms/boson_sampling.py` module docstring + `assert "permanent" in __doc__` style test |
| Fock layer is "NEW code" disclaimer | `src/hqp/optics/fock.py` module docstring |
| Unitarity to `1e-12` | `tests/test_beam_splitter_unitarity.py` |
| Singh Fig. 2 reproduction | `tests/test_fdm_impulse.py` (relative error < 1e-6) |
| Singh Fig. 3 reproduction | `tests/test_fdm_chirp.py` (TFE ridge MAE < 1e-3) |

---

## 5. Revision history

| Date | Change |
|------|--------|
| 2026-05-06 | Initial draft, written before Phase 0 implementation began. |
