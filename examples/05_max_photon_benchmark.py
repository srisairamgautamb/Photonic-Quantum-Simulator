"""Example 5 — push hqp to the maximum photon count this CPU can sustain.

Sweeps ``n = 1, 2, …`` until either:

- A wall budget (configurable via ``--budget`` flag, default 600 s
  total) is exceeded, OR
- A single permanent evaluation exceeds ``--per-call`` (default 120 s).

For each ``n``, the script measures **on this CPU, in real time**:

- ``perm(U_{n×n})`` wall time (Ryser ``O(n · 2ⁿ)`` permanent of a Haar-
  random ``n × n`` complex matrix). This is the unit cost of one
  BosonSampling output amplitude.
- The Hilbert-space dimension ``D = C(2 n + n − 1, n)`` and its
  qubit-equivalent ``log₂ D``.
- The implied wall time for a *full* output PMF enumeration, ``D ×
  perm-time``.

A summary table is printed and a real-time scaling figure is written
to ``figures/fig08_max_photon_realtime.pdf``.

Run::

    PYTHONPATH=src python examples/05_max_photon_benchmark.py
    PYTHONPATH=src python examples/05_max_photon_benchmark.py --per-call 60 --budget 300

All numbers are produced from live measurements; no canned data,
extrapolation, or estimation is used in the figure.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import hqp
from hqp.benchmark import (
    ScalingRow,
    format_scaling_table,
    hilbert_dim,
    permanent_cost,
    time_permanent,
)

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 9,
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--per-call",
        type=float,
        default=120.0,
        help="stop sweeping when one permanent call exceeds this many seconds (default 120)",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=600.0,
        help="total wall-time budget in seconds (default 600)",
    )
    parser.add_argument(
        "--start", type=int, default=1, help="starting n (default 1)"
    )
    parser.add_argument(
        "--repeats", type=int, default=3,
        help="median over this many timed runs per n (default 3)"
    )
    args = parser.parse_args()

    print("=" * 80)
    print(f"hqp v{hqp.__version__} — push to maximum photon count this CPU can sustain")
    print("=" * 80)
    print(
        f"Stopping rules: per-call wall > {args.per_call:.1f} s  OR  total wall > {args.budget:.1f} s."
    )
    print("All measurements are live; nothing is extrapolated.\n")

    rng = np.random.default_rng(0xCAFE)
    rows: list[ScalingRow] = []
    n = args.start
    total_elapsed = 0.0
    print(
        f"{'n':>4} | {'M':>4} | {'D':>20} | {'log₂D':>7} | {'perm time':>12} | {'D · perm':>14}"
    )
    print("-" * 80)
    while True:
        M = 2 * n
        D = hilbert_dim(M, n)
        log2D = float(np.log2(D)) if D > 1 else 0.0
        t_per = time_permanent(n, n_repeat=max(1, args.repeats), rng=rng)
        total_elapsed += t_per * args.repeats
        full_pmf = D * t_per
        rows.append(
            ScalingRow(
                M=M, n=n, hilbert_dim=D,
                permanent_cost=permanent_cost(n),
                equivalent_qubits=log2D,
                total_cost=D * permanent_cost(n),
                wall_seconds=t_per,
            )
        )
        print(
            f"{n:>4d} | {M:>4d} | {D:>20_d} | {log2D:>7.2f} | "
            f"{t_per:>10.4e} s | {full_pmf:>10.4e} s"
        )

        if t_per > args.per_call:
            print(f"\nReached per-call cap ({t_per:.2f} s > {args.per_call:.2f} s) at n = {n}.")
            break
        if total_elapsed > args.budget:
            print(f"\nReached total-budget cap ({total_elapsed:.1f} s) at n = {n}.")
            break
        n += 1

    n_max = rows[-1].n
    print(f"\nMaximum photon count sustained on this CPU: n = {n_max}.")
    print(
        f"Hilbert-space dimension: {rows[-1].hilbert_dim:_d} states "
        f"(≈ {rows[-1].equivalent_qubits:.1f} qubit-equivalents)."
    )

    print("\nFinal scaling table:")
    print(format_scaling_table(rows))

    # ── Real-time figure ────────────────────────────────────────────────── #
    n_arr = np.array([r.n for r in rows])
    D_arr = np.array([r.hilbert_dim for r in rows], dtype=np.float64)
    eqq_arr = np.array([r.equivalent_qubits for r in rows])
    perm_t_arr = np.array([r.wall_seconds or 0.0 for r in rows])
    full_t_arr = D_arr * perm_t_arr

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))

    # Hilbert dim + qubit equivalent
    ax1 = axes[0]
    ax1.semilogy(n_arr, D_arr, "o-", color="C0", lw=1.4,
                 label="Fock dim $D$")
    ax1.set_xlabel("photons $n$")
    ax1.set_ylabel("Fock dim $D = C(M+n-1, n)$", color="C0")
    ax1.tick_params(axis="y", labelcolor="C0")

    ax1b = ax1.twinx()
    ax1b.plot(n_arr, eqq_arr, "s--", color="C2", lw=1.0,
              label=r"qubit-eq $\log_2 D$")
    ax1b.set_ylabel(r"qubit-eq $\log_2 D$", color="C2")
    ax1b.tick_params(axis="y", labelcolor="C2")
    ax1b.spines["top"].set_visible(False)
    ax1b.grid(False)
    ax1.set_title("(a) Hilbert-space size vs photons")

    # Real-time wall clock
    ax2 = axes[1]
    ax2.semilogy(n_arr, perm_t_arr, "D-", color="C1", lw=1.4,
                 label=r"$1 \times \mathrm{perm}(n \times n)$ — measured")
    ax2.semilogy(n_arr, full_t_arr, "^-", color="C3", lw=1.0,
                 label=r"full PMF $= D \times$ perm-time")
    ax2.axhline(1.0, color="black", lw=0.6, ls=":", alpha=0.5,
                label="1 second")
    ax2.axhline(60.0, color="black", lw=0.6, ls="--", alpha=0.5,
                label="1 minute")
    ax2.set_xlabel("photons $n$")
    ax2.set_ylabel("wall-clock time [s] (log scale)")
    ax2.set_title("(b) Real-time CPU cost (this run)")
    ax2.legend(loc="upper left", fontsize=8)

    fig.suptitle(
        f"hqp max-photon benchmark — n_max = {n_max}, "
        f"D = {rows[-1].hilbert_dim:,d} states "
        f"({rows[-1].equivalent_qubits:.1f} equivalent qubits)",
        y=1.02,
        fontsize=10,
    )
    fig.tight_layout()
    out = FIG_DIR / "fig08_max_photon_realtime.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
