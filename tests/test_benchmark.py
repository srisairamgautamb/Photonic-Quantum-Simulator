"""Tests for ``hqp.benchmark`` photon-count → cost scaling utilities."""

from __future__ import annotations

import numpy as np
import pytest

from hqp.benchmark import (
    ScalingRow,
    equivalent_qubit_count,
    format_scaling_table,
    hilbert_dim,
    permanent_cost,
    scaling_table,
    time_apply_unitary,
    total_simulation_cost,
)


@pytest.mark.parametrize(
    "M, n, expected",
    [(1, 0, 1), (2, 1, 2), (4, 2, 10), (6, 3, 56), (8, 4, 330), (10, 5, 2002)],
)
def test_hilbert_dim(M: int, n: int, expected: int) -> None:
    assert hilbert_dim(M, n) == expected


@pytest.mark.parametrize(
    "n, expected",
    [(0, 0), (1, 2), (2, 8), (3, 24), (4, 64), (5, 160), (10, 10240)],
)
def test_permanent_cost(n: int, expected: int) -> None:
    assert permanent_cost(n) == expected


def test_permanent_cost_validates_n() -> None:
    with pytest.raises(ValueError):
        permanent_cost(-1)


def test_equivalent_qubit_count_log_relation() -> None:
    M, n = 8, 4
    eqq = equivalent_qubit_count(M, n)
    assert eqq == pytest.approx(np.log2(330), abs=1e-12)


def test_equivalent_qubit_count_vacuum() -> None:
    """Vacuum (D=1) is 0 qubits."""
    assert equivalent_qubit_count(M=4, n=0) == 0.0


def test_total_simulation_cost() -> None:
    M, n = 6, 3
    assert total_simulation_cost(M, n) == 56 * 24


def test_scaling_table_no_runtime() -> None:
    rows = scaling_table([(2, 1), (4, 2), (6, 3)])
    assert len(rows) == 3
    assert rows[2].M == 6 and rows[2].n == 3
    assert rows[2].hilbert_dim == 56
    assert rows[2].wall_seconds is None


def test_scaling_table_with_runtime_runs_quickly_at_small_n() -> None:
    """``measure_runtime=True`` returns finite floats for small ``(M, n)``."""
    rows = scaling_table(
        [(2, 1), (4, 2)], measure_runtime=True, rng=np.random.default_rng(0)
    )
    for r in rows:
        assert r.wall_seconds is not None
        assert r.wall_seconds > 0.0


def test_format_scaling_table_renders_lines() -> None:
    rows = scaling_table([(4, 2), (6, 3)])
    s = format_scaling_table(rows)
    lines = s.splitlines()
    assert len(lines) >= 4
    assert "log₂ D" in lines[0]


def test_time_apply_unitary_validates_inputs() -> None:
    with pytest.raises(ValueError):
        time_apply_unitary(M=0, n=1)
    with pytest.raises(ValueError):
        time_apply_unitary(M=2, n=-1)


def test_scaling_row_as_dict() -> None:
    r = ScalingRow(M=4, n=2, hilbert_dim=10, permanent_cost=8,
                   equivalent_qubits=3.32, total_cost=80, wall_seconds=None)
    d = r.as_dict()
    assert d["M"] == 4 and d["n"] == 2 and d["hilbert_dim"] == 10
    assert d["wall_seconds"] is None


def test_total_cost_grows_exponentially_with_n() -> None:
    """For ``M = 2 n`` the total cost grows super-exponentially in ``n``."""
    cost1 = total_simulation_cost(M=4, n=2)
    cost2 = total_simulation_cost(M=8, n=4)
    cost3 = total_simulation_cost(M=12, n=6)
    assert cost1 < cost2 < cost3
    assert cost3 > 100 * cost2  # roughly exponential
