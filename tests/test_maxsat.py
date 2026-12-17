"""Testes unitários para sudoku/maxsat_repair.py (API oficial do template)."""

import pytest

from sudoku.kb import build_kb, is_valid_solution
from sudoku.lbm_solver import LogicalBoltzmannMachine
from sudoku.ltn_solver import solve as solve_ltn
from sudoku.maxsat_repair import (
    HEURISTICS,
    count_violations,
    heuristic_degree,
    heuristic_greedy,
    heuristic_random,
    repair,
    violated_clauses,
)


INCONSISTENT_BOARD = [
    [1, 1, 3, 0],
    [0, 4, 0, 2],
    [2, 0, 0, 3],
    [0, 3, 2, 0],
]

CONSISTENT_BOARD = [
    [1, 0, 3, 0],
    [0, 4, 0, 2],
    [2, 0, 0, 3],
    [0, 3, 2, 0],
]


def test_heuristics_registered_and_return_valid_1based_cells():
    assert set(HEURISTICS.keys()) == {"degree", "random", "greedy"}
    kb = build_kb(INCONSISTENT_BOARD)
    viols = violated_clauses(INCONSISTENT_BOARD, kb)
    assert len(viols) > 0

    for name in ("degree", "random", "greedy"):
        if name == "random":
            cells = heuristic_random(INCONSISTENT_BOARD, kb, viols, k=1, rng=42)
        elif name == "degree":
            cells = heuristic_degree(INCONSISTENT_BOARD, kb, viols, k=1)
        else:
            cells = heuristic_greedy(INCONSISTENT_BOARD, kb, viols, k=1)
        assert len(cells) == 1
        r, c = cells[0]
        assert 1 <= r <= 4 and 1 <= c <= 4
        assert INCONSISTENT_BOARD[r - 1][c - 1] != 0


@pytest.mark.parametrize("heuristic", ["degree", "random", "greedy"])
def test_repair_inconsistent_board_with_lbm(heuristic):
    call_idx = {"n": 0}

    def lbm_fn(b):
        call_idx["n"] += 1
        lbm = LogicalBoltzmannMachine(build_kb(b), lam=10.0)
        return lbm.solve(b, n_restarts=3, n_steps=15_000, seed=42 + call_idx["n"] * 97)

    res = repair(
        INCONSISTENT_BOARD,
        solver_fn=lbm_fn,
        clauses=build_kb(INCONSISTENT_BOARD),
        heuristic=heuristic,
        max_iter=6,
        k_reset=1,
        seed=42,
        verbose=False,
    )
    assert set(["solved", "board", "n_repairs", "history"]).issubset(res.keys())
    assert res["solved"] is True
    assert res["n_repairs"] >= 1
    assert is_valid_solution(res["board"], res["relaxed_board"])
    for step in res["history"]:
        assert set(["iter", "n_viol", "reset_cells", "board"]).issubset(step.keys())


def test_repair_inconsistent_board_with_ltn():
    call_idx = {"n": 0}

    def ltn_fn(b):
        call_idx["n"] += 1
        return solve_ltn(b, max_iter=350, lr=0.05, seed=42 + call_idx["n"] * 97)

    res = repair(
        INCONSISTENT_BOARD,
        solver_fn=ltn_fn,
        clauses=build_kb(INCONSISTENT_BOARD),
        heuristic="degree",
        max_iter=4,
        k_reset=1,
        seed=42,
        verbose=False,
    )
    assert res["solved"] is True
    assert res["n_repairs"] >= 1
    assert is_valid_solution(res["board"], res["relaxed_board"])


def test_repair_zero_repairs_when_consistent_solved():
    def lbm_fn(b):
        lbm = LogicalBoltzmannMachine(build_kb(b), lam=10.0)
        return lbm.solve(b, n_restarts=3, n_steps=20_000, seed=42)

    res = repair(
        CONSISTENT_BOARD,
        solver_fn=lbm_fn,
        heuristic="greedy",
        max_iter=4,
        seed=42,
        verbose=False,
    )
    assert res["solved"] is True
    assert res["n_repairs"] == 0
    assert count_violations(res["board"], build_kb(CONSISTENT_BOARD)) == 0
