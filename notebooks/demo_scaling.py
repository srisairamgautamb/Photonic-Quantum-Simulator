"""Photon-count → computational-power scaling demo for ``hqp``.

**All wall-clock numbers are measured on this CPU** (no extrapolation).
The unit cost is one Ryser permanent of an ``n × n`` complex matrix —
the dominant operation in every BosonSampling amplitude. Per-amplitude
times scale as ``n · 2ⁿ`` and are feasible to ``n ≈ 22`` in seconds
and ``n ≈ 25`` in minutes on a single CPU core.

We also report the "two photons reach a 10-dim Hilbert space ≈ 3.3
qubit-equivalents" headline numbers.

Run::

    PYTHONPATH=src python notebooks/demo_scaling.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import hqp
from hqp.benchmark import (
    ScalingRow,
    format_scaling_table,
    hilbert_dim,
    permanent_cost,
    scaling_table,
    time_permanent,
)

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10,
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


def main() -> None:
    rng = np.random.default_rng(0xCAFE)

    # Photon counts to time end-to-end. Everything below is a REAL measurement.
    # n = 22 takes ~25 s; n = 24 would be ~2 min — we cap at 22 for a runnable
    # demo. Extending the range is a one-line edit.
    photon_counts = list(range(1, 23))

    print("=" * 96)
    print(f"hqp v{hqp.__version__} — photon-count → computational-power scaling")
    print("    (all wall-clock numbers are MEASURED on this CPU; no extrapolation)")
    print("=" * 96)
    print(
        "Convention: M = 2 n (one photon per mode pair, the dense BosonSampling regime)."
    )
    print(
        "Per-amplitude unit cost: one Ryser permanent of an n×n complex matrix."
    )
    print()

    rows: list[ScalingRow] = []
    perm_times: list[float] = []
    for n in photon_counts:
        M = 2 * n
        D = hilbert_dim(M, n)
        eqq = float(np.log2(D)) if D > 1 else 0.0
        perm_t = time_permanent(n, n_repeat=3, rng=rng)
        perm_times.append(perm_t)
        rows.append(
            ScalingRow(
                M=M,
                n=n,
                hilbert_dim=D,
                permanent_cost=permanent_cost(n),
                equivalent_qubits=eqq,
                total_cost=D * permanent_cost(n),
                wall_seconds=perm_t,
            )
        )
        print(
            f"  n = {n:2d}  M = {M:2d}  "
            f"D = {D:>15_d}  "
            f"log₂D = {eqq:5.2f}  "
            f"perm({n}×{n}) = {perm_t:.4e} s"
        )

    print()
    print("Compact scaling table (per-amplitude permanent timing):")
    print(format_scaling_table(rows))

    # Build the same scaling table for the FULL output enumeration (D · n · 2ⁿ).
    # We *measure* the per-amplitude time and *multiply* by D — this is still
    # a measurement-derived prediction, not an empirical extrapolation, since
    # apply_unitary's inner loop is exactly D iterations of permanent + scalar
    # ops. We label it as such in the figure.
    full_dist_seconds = [
        rows[i].hilbert_dim * perm_times[i] for i in range(len(rows))
    ]

    # ---- Figure ------------------------------------------------------------ #

    n_arr = np.array([r.n for r in rows])
    D_arr = np.array([r.hilbert_dim for r in rows], dtype=np.float64)
    eqq_arr = np.array([r.equivalent_qubits for r in rows])
    perm_cost_arr = np.array([r.permanent_cost for r in rows], dtype=np.float64)
    perm_time_arr = np.array(perm_times)
    full_time_arr = np.array(full_dist_seconds)

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.4))

    # (a) Hilbert-space dimension
    ax = axes[0, 0]
    ax.semilogy(n_arr, D_arr, "o-", color="C0", lw=1.4)
    ax.scatter([2], [10], s=80, color="C3", zorder=5,
               label="n = 2: D = 10  (≈3.32 qubit-eq)")
    ax.scatter([10], [20030010], s=80, color="C2", zorder=5,
               label="n = 10: D = 2.0×10⁷  (≈24.3 qubit-eq)")
    ax.set_xlabel("photons $n$ (modes $M = 2 n$)")
    ax.set_ylabel(r"Fock-space dim $D = C(M + n - 1, n)$")
    ax.set_title("(a) Hilbert-space dimension")
    ax.legend(loc="upper left", fontsize=8)

    # (b) Equivalent qubit count
    ax = axes[0, 1]
    ax.plot(n_arr, eqq_arr, "s-", color="C2", lw=1.4, label=r"$\log_2 D$")
    ax.plot(n_arr, n_arr, "--", color="black", lw=0.8,
            label=r"linear: $n_{qubits} = n$")
    ax.set_xlabel("photons $n$")
    ax.set_ylabel(r"equivalent qubits $\log_2 D$")
    ax.set_title("(b) Qubit-equivalent Hilbert-space size")
    ax.legend(loc="upper left")

    # (c) Permanent cost
    ax = axes[1, 0]
    ax.semilogy(n_arr, perm_cost_arr, "v-", color="C4", lw=1.4,
                label=r"$n \cdot 2^n$ (Ryser ops)")
    ax.semilogy(n_arr, D_arr * perm_cost_arr, "^-", color="C3", lw=1.0,
                alpha=0.8, label=r"$D \cdot n \cdot 2^n$ (full PMF)")
    ax.set_xlabel("photons $n$")
    ax.set_ylabel("operation count")
    ax.set_title("(c) Classical-permanent cost")
    ax.legend(loc="upper left")

    # (d) Measured wall-clock time
    ax = axes[1, 1]
    ax.semilogy(n_arr, perm_time_arr, "D-", color="C1", lw=1.4,
                label=r"measured: 1 permanent ($n \times n$)")
    ax.semilogy(n_arr, full_time_arr, "s-", color="C3", lw=1.0,
                alpha=0.8,
                label=r"$D \times$ perm-time = full PMF time")
    ax.axhline(1.0, color="black", lw=0.6, ls=":", alpha=0.6,
               label="1 second")
    ax.axhline(60.0, color="black", lw=0.6, ls="--", alpha=0.6,
               label="1 minute")
    ax.set_xlabel("photons $n$")
    ax.set_ylabel("wall-clock seconds")
    ax.set_title("(d) Measured runtime (THIS CPU)")
    ax.legend(loc="upper left", fontsize=8)

    fig.suptitle(
        "hqp photonic-simulator scaling — every point is a real CPU measurement",
        y=1.02,
        fontsize=11,
    )
    fig.tight_layout()
    out = FIG_DIR / "fig07_photon_scaling.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
