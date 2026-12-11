"""Testes unitários para o solver LBM (Etapa 3)."""

import numpy as np

from src.kb import board_to_assignment, build_kb, is_valid_solution
from src.lbm_solver import lbm_energy, sample_lbm_solutions, solve_lbm


VALID_SOLUTION = np.array(
    [
        [1, 2, 3, 4],
        [3, 4, 1, 2],
        [2, 1, 4, 3],
        [4, 3, 2, 1],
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

UNDERDETERMINED_BOARD = np.array(
    [
        [1, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ]
)


def test_lbm_energy_zero_for_valid_solution():
    kb = build_kb(MEDIUM_BOARD)
    x = board_to_assignment(VALID_SOLUTION)
    assert lbm_energy(kb, x) == 0.0


def test_lbm_energy_positive_for_invalid_solution():
    kb = build_kb(MEDIUM_BOARD)
    broken = VALID_SOLUTION.copy()
    broken[0, 0] = 2
    x = board_to_assignment(broken)
    assert lbm_energy(kb, x) > 0.0


def test_lbm_solves_medium_board():
    res = solve_lbm(MEDIUM_BOARD, seed=42, max_steps=10000)
    assert res.solved, f"LBM falhou no tabuleiro médio: viols={res.violations_by_rule}"
    assert res.violations == 0
    assert res.final_energy == 0.0
    assert is_valid_solution(res.board, MEDIUM_BOARD)


def test_lbm_generative_multiple_solutions():
    sols = sample_lbm_solutions(UNDERDETERMINED_BOARD, n_samples=12, base_seed=10, max_steps=10000)
    assert len(sols) >= 2, f"Esperava >=2 soluções distintas, obteve {len(sols)}"
    for s in sols:
        assert is_valid_solution(s, UNDERDETERMINED_BOARD)
