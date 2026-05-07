# Hippocampus Quantum Photonic (`hqp`)

A CPU-based Python simulator for **Linear Optical Quantum Computing (LOQC)** whose
numerical core is implemented from the mathematical framework of:

> **Singh, P. (2018).** *Novel Fourier Quadrature Transforms and Analytic Signal
> Representations for Nonlinear and Non-stationary Time-series Analysis.*
> R. Soc. Open Sci. **5**: 181131.
> [DOI 10.1098/rsos.181131](https://doi.org/10.1098/rsos.181131)

The Singh paper provides:
- **8 Fourier Cosine Quadrature Transforms (FCQTs)** + **8 Fourier Sine Quadrature
  Transforms (FSQTs)** = 16 **FQTs**.
- **16 Fourier–Singh Analytic Signal (FSAS)** representations.
- The **Fourier Decomposition Method (FDM)** based on DCT zero-phase filtering.
- A **time–frequency–energy (TFE)** distribution.

`hqp` lifts that signal-processing core into an LOQC simulator:
photonic modes are wrapped FSAS signals; beam splitters and phase shifters are
orthogonal-matrix products built from Singh Eq. (3.1)/(3.3); Fock-space bosonic
statistics, KLM gates, BosonSampling and a 4-site Heisenberg VQE sit on top.

## ⚠️ Honesty rules (read first)

This project obeys the following non-negotiable honesty rules:

1. **Singh 2018 is a signal-processing paper.** It does not contain quantum
   computing content. The mapping `FQT → unitary` and `FSAS → mode amplitude`
   is **interpretive** and is documented in [`docs/bridge.md`](docs/bridge.md).
2. **Quantum advantage in LOQC reduces to computing matrix permanents**, which
   is `#P`-hard (Aaronson & Arkhipov, 2011). The Singh framework does **not**
   change that complexity. The simulator is asymptotically classical; we use
   Ryser's algorithm for the permanent.
3. **Every Singh-derived function cites its equation number** in its docstring,
   e.g. `# Implements Singh 2018 Eq. (3.7)`. The equation catalog lives at
   [`docs/equations.md`](docs/equations.md).

## Source-of-truth references

| # | Reference | Role |
|---|-----------|------|
| 1 | Singh 2018, R. Soc. Open Sci. 5: 181131 | Numerical core: FQT, FSAS, FDM, TFE |
| 2 | Kok, Munro, Nemoto, Ralph, Dowling, Milburn, *Rev. Mod. Phys.* **79**, 135 (2007) | Canonical LOQC theory, KLM gates |
| 3 | Aaronson & Arkhipov, *arXiv:1011.3245* | BosonSampling target, complexity |
| 4 | Rahimi-Keshari et al., *Phys. Rev. X* **6**, 021039 (2016) | Classical-simulability boundary |
| 5 | SOQCS, *SoftwareX* (2023) | Reference implementation, cross-checks |
| 6 | Lu et al., *Phys. Rev. A* **100**, 012320 (2019) | Quantum frequency processor |
| 7 | Ma, Dakić, Zeilinger et al., *Sci. Rep.* **4**, 3583 (2014) | 4-site frustrated Heisenberg target |

PDFs (or stable links) are stored in [`refs/`](refs/).

## Folder layout

```
hippocampus-quantum-photonic/
├── README.md
├── pyproject.toml
├── refs/                   # source PDFs (Singh + 7 supporting papers)
├── docs/
│   ├── bridge.md           # interpretive mapping (Singh ↔ LOQC)
│   ├── equations.md        # catalog of every implemented Singh equation
│   └── phase_notes/        # per-phase design notes
├── src/hqp/
│   ├── singh/              # Phase 0 — pure paper math (FQT/FSAS/FDM/TFE)
│   ├── optics/             # Phases 1–4 — modes, gates, Fock layer, circuits
│   ├── algorithms/         # Phases 5–6 — BosonSampling, KLM, VQE
│   ├── analysis/           # Phase 7 — TFE pipeline, classical-sim bounds
│   └── viz/                # plotting (matplotlib)
├── tests/                  # pytest, >85% coverage on src/hqp/singh/
└── notebooks/              # paper-figure reproductions and demos
```

## Phase order (one phase per session)

| Phase | Module(s) | Acceptance gate |
|-------|-----------|-----------------|
| **0** | `singh/{dct_dst,tilde,fqt,fsas,fdm,tfe}.py` | Reproduce Singh Fig. 2 (impulse, IF=Fs/4=25 Hz, rel-err < 1e-6) and Fig. 3 (5–100 Hz chirp) |
| **1** | `optics/modes.py` | Single-photon FSAS injection + multi-mode container |
| **2** | `optics/gates.py` | BS/PS/MZI + Reck/Clements decomposition; unitarity to 1e-12 |
| **3** | `optics/fock.py` | Bosonic Fock space (NEW code, layered above FSAS) |
| **4** | `algorithms/klm.py` | KLM CNOT, Hadamard, single-qubit rotations w/ ancillas + feed-forward |
| **5** | `algorithms/boson_sampling.py` | Haar unitary + Ryser permanent + n=3, M=6 analytical match |
| **6** | `algorithms/vqe_heisenberg.py` | 4-site Heisenberg ground state vs exact diagonalization |
| **7** | `analysis/*` | FDM TFE pipeline + Rahimi-Keshari test + SOQCS cross-check |

## Install

```bash
cd hippocampus-quantum-photonic
python -m pip install -e ".[dev,notebooks]"
```

## Test

```bash
pytest                          # full suite
pytest -m paper                 # only paper-figure reproductions
pytest -m "not slow"            # fast subset
pytest --cov=hqp --cov-report=term-missing
```

## Coding conventions

- Type hints on every public function.
- NumPy arrays everywhere; FSAS signals use `complex128`.
- Numba `@njit` only after correctness is established and the bottleneck is
  profiled.
- Numerical thresholds are **named constants** in `src/hqp/constants.py` with
  written justification — no silent tolerance hacks.
- Tests target ≥ 85 % coverage on `src/hqp/singh/`.

## Status

Pre-alpha. Phase 0 in preparation. See [`docs/phase_notes/`](docs/phase_notes/)
for the active phase plan.
