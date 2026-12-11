"""Testes unitários para o solver LTN (Etapa 2)."""

import numpy as np

from src.kb import is_valid_solution
from src.ltn_solver import solve_ltn


EASY_BOARD = np.array(
    [
        [1, 2, 0, 4],
        [3, 0, 1, 2],
        [2, 1, 4, 0],
        [0, 3, 2, 1],
    ]
)

MEDIUM_BOARD = np.array(
    [
        [1, 0, 3, 0],
        [0, 4, 0, 2],
        [2, 0, 0, 3],
        [0, 3, 2, 0],
    ]
)


def test_ltn_solves_easy_board():
    res = solve_ltn(EASY_BOARD, seed=42, max_epochs=500)
    assert res.solved, f"LTN falhou no tabuleiro fácil: viols={res.violations_by_rule}"
    assert res.violations == 0
    assert is_valid_solution(res.board, EASY_BOARD)
    assert len(res.trace) >= 1


def test_ltn_solves_medium_board():
    res = solve_ltn(MEDIUM_BOARD, seed=42, max_epochs=800)
    assert res.solved, f"LTN falhou no tabuleiro médio: viols={res.violations_by_rule}"
    assert res.violations == 0
    assert is_valid_solution(res.board, MEDIUM_BOARD)


def test_ltn_reproducibility_with_same_seed():
    r1 = solve_ltn(EASY_BOARD, seed=7, max_epochs=200)
    r2 = solve_ltn(EASY_BOARD, seed=7, max_epochs=200)
    assert np.array_equal(r1.board, r2.board)
    assert r1.iterations == r2.iterations
