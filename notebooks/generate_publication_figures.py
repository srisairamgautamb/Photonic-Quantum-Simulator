"""Generate publication-quality figures for the hqp project.

Produces six PDF figures that demonstrate the full Phase 0 → Phase 7
pipeline:

1. ``fig01_singh_impulse.pdf``        — Singh Fig. 2 reproduction.
2. ``fig02_singh_chirp_tfe.pdf``      — Singh Fig. 3 reproduction.
3. ``fig03_hong_ou_mandel.pdf``       — HOM dip via the Phase-3 Fock
                                       layer.
4. ``fig04_klm_cnot_truth_table.pdf`` — KLM CNOT logical truth table.
5. ``fig05_boson_sampling_DFT6.pdf``  — BosonSampling output PMF for
                                       ``DFT_6``, ``n = 3``.
6. ``fig06_vqe_convergence.pdf``      — VQE energy vs. cost-function
                                       call for un-frustrated &
                                       frustrated 4-site Heisenberg.

Run from the repo root with the project on ``PYTHONPATH``::

    PYTHONPATH=src python notebooks/generate_publication_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

import hqp.algorithms.boson_sampling as bs
import hqp.algorithms.klm as klm
import hqp.algorithms.vqe_heisenberg as vqe_h
from hqp.analysis import dft_unitary, hong_ou_mandel_distribution
from hqp.analysis.tfe_pipeline import (
    chirp_signal,
    dominant_ridge,
    tfe_pipeline_fsas,
)
from hqp.optics.fock import FockState, apply_unitary
from hqp.singh.fsas import fsas_dct2
from hqp.singh.tfe import instantaneous_amplitude, instantaneous_frequency

# ----------------------------------------------------------------------------- #
# Paper-style matplotlib setup                                                  #
# ----------------------------------------------------------------------------- #

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.grid": True,
        "grid.linestyle": ":",
        "grid.alpha": 0.4,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

OUT_DIR = Path(__file__).resolve().parent.parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _save(fig: plt.Figure, name: str) -> None:
    out = OUT_DIR / name
    fig.savefig(out)
    plt.close(fig)
    print(f"  wrote {out}")


# ----------------------------------------------------------------------------- #
# Figure 1 — Singh Fig. 2 reproduction (impulse)                                #
# ----------------------------------------------------------------------------- #


def fig01_singh_impulse() -> None:
    print("Fig 1: Singh impulse FSAS + IF")
    N, n0, fs = 1000, 499, 100.0
    x = np.zeros(N, dtype=np.float64)
    x[n0] = 1.0
    z = fsas_dct2(x)
    ia = instantaneous_amplitude(z)
    # FFD is the scheme that reproduces Singh Fig. 2(b)(ii)'s
    # "constant 25 Hz" visual — see F0.3 in docs/findings.md.
    f_ffd = instantaneous_frequency(z, fs=fs, mode="ffd", unwrap=False)
    f_cfd = instantaneous_frequency(z, fs=fs, mode="cfd", unwrap=False)
    t = np.arange(N) / fs

    # Zoom on a window around the impulse where IA is appreciable.
    half_win = 200
    sl = slice(max(0, n0 - half_win), min(N, n0 + half_win))

    fig, axes = plt.subplots(2, 1, figsize=(6.0, 4.4), sharex=True)

    axes[0].plot(t[sl], ia[sl], color="C0", lw=1.0)
    axes[0].set_ylabel(r"$|\tilde z_{c2}[n]|$")
    axes[0].axvline(t[n0], color="black", lw=0.6, ls=":", alpha=0.6)
    axes[0].set_title("Singh Fig. 2: impulse FSAS amplitude and instantaneous frequency")

    axes[1].plot(t[sl], f_ffd[sl], color="C1", lw=0.6, alpha=0.7,
                 label="FFD-IF (alternates 0 / 50 Hz)")
    axes[1].plot(t[sl], f_cfd[sl], color="C3", lw=1.2,
                 label=r"CFD-IF: $25.0$ Hz at $n_0$")
    axes[1].axhline(fs / 4.0, color="black", lw=0.8, ls="--",
                    label=r"$F_s/4 = 25\,\mathrm{Hz}$")
    axes[1].axvline(t[n0], color="black", lw=0.6, ls=":", alpha=0.6)
    axes[1].set_ylim(-5.0, 60.0)
    axes[1].set_ylabel(r"$f_{\mathrm{IF}}(t)$ [Hz]")
    axes[1].set_xlabel("time [s]")
    axes[1].legend(loc="upper right", framealpha=0.9, fontsize=8)
    fig.tight_layout()
    _save(fig, "fig01_singh_impulse.pdf")


# ----------------------------------------------------------------------------- #
# Figure 2 — Singh Fig. 3 reproduction (chirp + TFE ridge)                      #
# ----------------------------------------------------------------------------- #


def fig02_singh_chirp_tfe() -> None:
    print("Fig 2: chirp + TFE ridge")
    fs = 1000.0
    N = 1000
    x, f_target = chirp_signal(f0=5.0, f1=100.0, fs=fs, N=N)
    result = tfe_pipeline_fsas(x, fs=fs, M=8, mode="dyadic")
    f_ridge_multi = dominant_ridge(result)

    z = fsas_dct2(x)
    f_single = instantaneous_frequency(z, fs=fs, mode="cfd", unwrap=True)

    t = result.t

    fig, axes = plt.subplots(2, 1, figsize=(6.0, 5.0), sharex=True)

    # Top: per-band IA spectrogram (energy on (t, f))
    M = result.M
    f_grid = np.linspace(0.0, 110.0, 220)
    spec = np.zeros((len(f_grid), N), dtype=np.float64)
    for i in range(M):
        for n in range(N):
            f_n = result.f_per_band[i, n]
            if 0 <= f_n < f_grid[-1]:
                k = int(np.searchsorted(f_grid, f_n))
                if 0 <= k < len(f_grid):
                    spec[k, n] += result.a_per_band[i, n] ** 2
    spec_log = np.log10(spec + 1e-9)
    axes[0].imshow(
        spec_log,
        aspect="auto",
        origin="lower",
        extent=(t[0], t[-1], f_grid[0], f_grid[-1]),
        cmap="magma",
    )
    axes[0].plot(t, f_target, color="white", lw=1.2, ls="--", label="analytic IF")
    axes[0].set_ylabel("frequency [Hz]")
    axes[0].set_title(
        "Singh Fig. 3: 5-100 Hz chirp TFE distribution (M=8 dyadic FDM)"
    )
    axes[0].legend(loc="lower right", framealpha=0.85)

    axes[1].plot(t, f_target, color="black", lw=1.0, ls="--", label="analytic IF")
    axes[1].plot(t, f_single, color="C0", lw=0.8, label="single-FSAS IF")
    axes[1].plot(t, f_ridge_multi, color="C3", lw=0.8, alpha=0.6, label="FDM dominant ridge")
    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel(r"$f_{\mathrm{IF}}(t)$ [Hz]")
    axes[1].set_ylim(0, 110)
    axes[1].legend(loc="upper left")
    fig.tight_layout()
    _save(fig, "fig02_singh_chirp_tfe.pdf")


# ----------------------------------------------------------------------------- #
# Figure 3 — Hong-Ou-Mandel dip                                                 #
# ----------------------------------------------------------------------------- #


def fig03_hong_ou_mandel() -> None:
    print("Fig 3: Hong-Ou-Mandel dip")
    # Sweep BS reflectivity and plot P(|1, 1⟩) output.
    thetas = np.linspace(0.0, np.pi / 2.0, 121)
    p_11 = np.zeros_like(thetas)
    state = FockState.basis_state(M=2, occupations=[1, 1])
    for k, theta in enumerate(thetas):
        BS = np.array(
            [[np.cos(theta), -1j * np.sin(theta)],
             [-1j * np.sin(theta), np.cos(theta)]],
            dtype=np.complex128,
        )
        out = apply_unitary(BS, state)
        p_11[k] = abs(out.amplitude((1, 1))) ** 2

    p_11_50_50 = p_11[(np.argmin(np.abs(thetas - np.pi / 4)))]

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(np.cos(thetas) ** 2, p_11, color="C0", lw=1.4)
    ax.axvline(0.5, color="black", lw=0.7, ls="--", alpha=0.6)
    ax.scatter([0.5], [p_11_50_50], color="C3", zorder=5,
               label=fr"50:50 BS: $P_{{|1,1\rangle}} = {p_11_50_50:.2e}$")
    ax.set_xlabel(r"BS transmittance $\cos^2\theta$")
    ax.set_ylabel(r"$P(|1,1\rangle\,\text{output})$")
    ax.set_title("Hong-Ou-Mandel dip via Phase-3 Fock layer")
    ax.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, "fig03_hong_ou_mandel.pdf")


# ----------------------------------------------------------------------------- #
# Figure 4 — KLM CNOT truth table                                               #
# ----------------------------------------------------------------------------- #


def fig04_klm_cnot_truth_table() -> None:
    print("Fig 4: KLM CNOT truth table")
    labels = ["|00⟩", "|01⟩", "|10⟩", "|11⟩"]
    data = np.zeros((4, 4), dtype=np.float64)
    probs = np.zeros(4, dtype=np.float64)
    for i, (c, t) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        psi = klm.dual_rail_basis_state([c, t])
        out, p = klm.klm_cnot(psi, control=0, target=1, n_qubits=2)
        probs[i] = p
        decoded = klm.decode_dual_rail(out)
        for j, (cc, tt) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
            data[i, j] = abs(decoded.get((cc, tt), 0.0)) ** 2

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    im = ax.imshow(data, cmap="Blues", vmin=0.0, vmax=1.0)
    for i in range(4):
        for j in range(4):
            ax.text(
                j,
                i,
                f"{data[i, j]:.2f}",
                ha="center",
                va="center",
                color=("white" if data[i, j] > 0.5 else "black"),
                fontsize=10,
            )
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("output (logical)")
    ax.set_ylabel("input (logical)")
    ax.set_title(
        f"KLM CNOT truth table  (per-branch P = {probs.mean():.4f}; theoretical 1/16)"
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=r"$|\langle m | \mathrm{CNOT} | n\rangle|^2$")
    ax.grid(False)
    fig.tight_layout()
    _save(fig, "fig04_klm_cnot_truth_table.pdf")


# ----------------------------------------------------------------------------- #
# Figure 5 — BosonSampling output PMF                                           #
# ----------------------------------------------------------------------------- #


def fig05_boson_sampling_DFT6() -> None:
    print("Fig 5: BosonSampling output PMF for DFT_6, n=3")
    U = dft_unitary(6)
    n_in = (1, 1, 1, 0, 0, 0)
    basis, probs = bs.boson_sampling_distribution(U, n_in)

    rng = np.random.default_rng(0xC0FFEE)
    samples = bs.boson_sampling_sample(U, n_in, n_shots=20_000, rng=rng)
    from collections import Counter
    counts = Counter(samples)
    obs = np.array([counts.get(b, 0) / 20_000 for b in basis])

    # Sort by analytical PMF descending for readability
    order = np.argsort(probs)[::-1]
    probs_sorted = probs[order]
    obs_sorted = obs[order]
    labels = ["".join(map(str, basis[i])) for i in order]

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    bar_w = 0.4
    xs = np.arange(len(basis))
    ax.bar(xs - bar_w / 2, probs_sorted, width=bar_w, color="C0", label="analytic PMF")
    ax.bar(xs + bar_w / 2, obs_sorted, width=bar_w, color="C3", alpha=0.8,
           label="empirical (20k shots)")
    ax.set_xticks(xs[::5])
    ax.set_xticklabels([labels[i] for i in range(0, len(labels), 5)],
                       rotation=70, fontsize=7)
    ax.set_ylabel("probability")
    ax.set_xlabel("output occupation pattern")
    ax.set_title(
        f"BosonSampling output distribution: $|1,1,1,0,0,0\\rangle$ through $\\mathrm{{DFT}}_6$  "
        f"({len(basis)} states, $\\Sigma p = {probs.sum():.6f}$)"
    )
    ax.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, "fig05_boson_sampling_DFT6.pdf")


# ----------------------------------------------------------------------------- #
# Figure 6 — VQE convergence                                                    #
# ----------------------------------------------------------------------------- #


def fig06_vqe_convergence() -> None:
    print("Fig 6: VQE convergence")

    def _run(label: str, edges, color: str, seed: int) -> tuple[list[float], float]:
        H = vqe_h.heisenberg_hamiltonian(edges)
        eigs = vqe_h.exact_eigenvalues(H)
        E_0, E_max = float(eigs[0]), float(eigs[-1])
        n_qubits, n_layers = 4, 3
        rng = np.random.default_rng(seed)
        n_params = 2 * n_qubits * n_layers
        history: list[float] = []

        def cost(theta):
            E = vqe_h.energy_expectation(theta, H, n_qubits, n_layers)
            history.append(E)
            return E

        # Multi-restart, but only record the best run's history
        best_E = float("inf")
        best_history: list[float] = []
        for _ in range(8):
            history = []
            theta0 = rng.uniform(0, 2 * np.pi, size=n_params)
            res = minimize(cost, theta0, method="COBYLA", options={"maxiter": 2000})
            if res.fun < best_E:
                best_E = float(res.fun)
                best_history = list(history)
        return best_history, E_0

    h_ring, E0_ring = _run(
        "ring", vqe_h.ring_edges(n_qubits=4, J=1.0), "C0", seed=0xCAFE
    )
    h_frust, E0_frust = _run(
        "K_4", vqe_h.frustrated_edges(J=1.0, J_diag=1.0), "C3", seed=0xBEEF
    )

    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.plot(h_ring, color="C0", lw=1.0, label=fr"ring 4-cycle  ($E_0 = {E0_ring:.2f}$)")
    ax.axhline(E0_ring, color="C0", ls=":", lw=0.8)
    ax.plot(h_frust, color="C3", lw=1.0, label=fr"frustrated $K_4$  ($E_0 = {E0_frust:.2f}$)")
    ax.axhline(E0_frust, color="C3", ls=":", lw=0.8)
    ax.set_xlabel("optimisation step (best-restart trajectory)")
    ax.set_ylabel(r"$\langle \psi(\theta) | H | \psi(\theta)\rangle$")
    ax.set_title("VQE convergence on 4-site Heisenberg models (3-layer ansatz, 8 restarts)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, "fig06_vqe_convergence.pdf")


# ----------------------------------------------------------------------------- #
# Driver                                                                        #
# ----------------------------------------------------------------------------- #


def main() -> int:
    print(f"Output directory: {OUT_DIR}")
    fig01_singh_impulse()
    fig02_singh_chirp_tfe()
    fig03_hong_ou_mandel()
    fig04_klm_cnot_truth_table()
    fig05_boson_sampling_DFT6()
    fig06_vqe_convergence()
    print(f"\nAll {6} figures written to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
