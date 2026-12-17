"""Testes unitários para sudoku/lbm_solver.py (API oficial do template)."""

import numpy as np

from sudoku.kb import build_kb, is_valid_solution
from sudoku.lbm_solver import (
    LogicalBoltzmannMachine,
    board_to_state,
    sample_lbm_solutions,
    state_to_board,
)


VALID_SOLUTION = [
    [1, 2, 3, 4],
    [3, 4, 1, 2],
    [2, 1, 4, 3],
    [4, 3, 2, 1],
]

MEDIUM_BOARD = [
    [1, 0, 3, 0],
    [0, 4, 0, 2],
    [2, 0, 0, 3],
    [0, 3, 2, 0],
]

EMPTY_BOARD = [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
]


def test_lbm_energy_and_violations_exact():
    kb = build_kb(MEDIUM_BOARD)
    lbm = LogicalBoltzmannMachine(kb, lam=10.0)
    x_valid = board_to_state(VALID_SOLUTION, noise=0.0)
    assert lbm.energy(x_valid) == 0.0
    assert lbm.n_violations(x_valid) == 0
    assert state_to_board(x_valid, MEDIUM_BOARD) == VALID_SOLUTION

    broken = [row[:] for row in VALID_SOLUTION]
    broken[0][0] = 2
    x_broken = board_to_state(broken, noise=0.0)
    assert lbm.n_violations(x_broken) > 0
    assert lbm.energy(x_broken) == 10.0 * lbm.n_violations(x_broken)


def test_lbm_solves_medium_board():
    kb = build_kb(MEDIUM_BOARD)
    lbm = LogicalBoltzmannMachine(kb, lam=10.0)
    res = lbm.solve(MEDIUM_BOARD, n_restarts=3, n_steps=20_000, seed=42)
    assert set(["x", "board", "energy", "n_viol", "trace"]).issubset(res.keys())
    assert res["n_viol"] == 0
    assert res["energy"] == 0.0
    assert is_valid_solution(res["board"], MEDIUM_BOARD)
    assert len(res["trace"]) >= 2
    assert len(res["trace"][0]) == 3


def test_lbm_generative_from_completely_empty_board():
    sols = sample_lbm_solutions(EMPTY_BOARD, n_samples=10, base_seed=100, n_steps=20_000)
    assert len(sols) >= 3, f"Esperava >=3 soluções distintas do tabuleiro vazio, obteve {len(sols)}"
    for sol in sols:
        assert is_valid_solution(sol, EMPTY_BOARD)
