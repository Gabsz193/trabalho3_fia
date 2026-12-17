"""Testes unitários para o bônus Sudoku 9x9 (KB, LTN, LBM, MaxSAT e experimentos)."""

from pathlib import Path
import numpy as np
import pytest
from pysat.solvers import Minisat22

from sudoku_9x9.experiments import load_benchmark, run_one
from sudoku_9x9.kb import (
    block_cells,
    block_of,
    build_kb,
    build_kb_by_rule,
    is_valid_solution,
    var_index,
    write_cnf,
)
from sudoku_9x9.lbm_solver import LogicalBoltzmannMachine, board_to_state
from sudoku_9x9.ltn_solver import solve as solve_ltn
from sudoku_9x9.maxsat_repair import HEURISTICS, repair

VALID_9X9 = [
    [5, 3, 4, 6, 7, 8, 9, 1, 2],
    [6, 7, 2, 1, 9, 5, 3, 4, 8],
    [1, 9, 8, 3, 4, 2, 5, 6, 7],
    [8, 5, 9, 7, 6, 1, 4, 2, 3],
    [4, 2, 6, 8, 5, 3, 7, 9, 1],
    [7, 1, 3, 9, 2, 4, 8, 5, 6],
    [9, 6, 1, 5, 3, 7, 2, 8, 4],
    [2, 8, 7, 4, 1, 9, 6, 3, 5],
    [3, 4, 5, 2, 8, 6, 1, 7, 9],
]


def _make_easy_9x9(n_remove: int = 20, seed: int = 42):
    rng = np.random.default_rng(seed)
    b = [row[:] for row in VALID_9X9]
    for idx in rng.choice(81, size=n_remove, replace=False):
        b[int(idx) // 9][int(idx) % 9] = 0
    return b


def test_kb_9x9_exact_11988_clauses_and_minisat(tmp_path: Path):
    seen = {
        var_index(r, c, k)
        for r in range(1, 10)
        for c in range(1, 10)
        for k in range(1, 10)
    }
    assert len(seen) == 729 and min(seen) == 1 and max(seen) == 729

    for b in range(1, 10):
        cells = block_cells(b)
        assert len(cells) == 9
        for r, c in cells:
            assert block_of(r, c) == b

    easy = _make_easy_9x9(20)
    by_rule = build_kb_by_rule(easy)
    assert all(len(by_rule[r]) == 2997 for r in ("R1", "R2", "R3", "R4"))
    assert len(by_rule["R5"]) == 61
    kb = build_kb(easy)
    assert len(kb) == 11988 + 61

    cnf_path = tmp_path / "sudoku9x9.cnf"
    write_cnf(kb, str(cnf_path))
    lines = [
        line
        for line in cnf_path.read_text(encoding="utf-8").splitlines()
        if not line.startswith(("p", "c"))
    ]
    dimacs = [[int(x) for x in line.split()[:-1]] for line in lines]
    with Minisat22(bootstrap_with=dimacs) as solver:
        assert solver.solve() is True


def test_ltn_9x9_solves_easy_board():
    easy = _make_easy_9x9(22)
    res = solve_ltn(easy, max_iter=300, lr=0.08, seed=42)
    assert res["converged"] is True
    assert res["violations"] == 0
    assert is_valid_solution(res["board"], easy)


def test_lbm_9x9_energy_and_solves_easy_board():
    easy = _make_easy_9x9(22)
    kb = build_kb(easy)
    lbm = LogicalBoltzmannMachine(kb, lam=10.0)
    x_valid = board_to_state(VALID_9X9, noise=0.0)
    assert lbm.energy(x_valid) == 0.0
    assert lbm.n_violations(x_valid) == 0

    res = lbm.solve(easy, n_restarts=3, n_steps=120_000, seed=42)
    assert res["n_viol"] == 0
    assert res["energy"] == 0.0
    assert is_valid_solution(res["board"], easy)


@pytest.mark.parametrize("heuristic", ["degree", "random", "greedy"])
def test_maxsat_9x9_repairs_inconsistent_board(heuristic):
    assert set(HEURISTICS.keys()) == {"degree", "random", "greedy"}
    b_inc = _make_easy_9x9(20)
    b_inc[0][0] = 3  # Conflita com (0, 1) = 3

    calls = {"n": 0}

    def lbm_fn(b):
        calls["n"] += 1
        return LogicalBoltzmannMachine(build_kb(b), lam=10.0).solve(
            b, n_restarts=3, n_steps=120_000, seed=42 + calls["n"] * 97
        )

    res = repair(
        b_inc,
        solver_fn=lbm_fn,
        clauses=build_kb(b_inc),
        heuristic=heuristic,
        max_iter=5,
        seed=42,
        verbose=False,
    )
    assert res["solved"] is True
    assert res["n_repairs"] >= 1
    assert is_valid_solution(res["board"], res["relaxed_board"])


def test_experiments_9x9_csv_loading():
    csv_path = Path(__file__).resolve().parent.parent / "sudoku_9x9" / "sample_boards_9x9.csv"
    df = load_benchmark(csv_path)
    assert len(df) == 6
    r = run_one(df.iloc[0]["board"], "lbm", seed=42)
    assert r["solved"] is True and r["n_viol"] == 0
