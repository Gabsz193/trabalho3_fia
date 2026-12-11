"""Testes unitários para o laço de reparo MaxSAT com as 3 heurísticas (Etapa 4)."""

import numpy as np
import pytest

from src.kb import is_valid_solution
from src.maxsat_repair import solve_with_maxsat


# Tabuleiro inconsistente: pista (0, 1) = 1 conflita com (0, 0) = 1 na mesma linha e bloco
INCONSISTENT_BOARD = np.array(
    [
        [1, 1, 3, 0],
        [0, 4, 0, 2],
        [2, 0, 0, 3],
        [0, 3, 2, 0],
    ]
)

CONSISTENT_BOARD = np.array(
    [
        [1, 0, 3, 0],
        [0, 4, 0, 2],
        [2, 0, 0, 3],
        [0, 3, 2, 0],
    ]
)


@pytest.mark.parametrize("heuristic", ["degree", "random", "greedy"])
def test_maxsat_repairs_inconsistent_board_with_lbm(heuristic):
    res = solve_with_maxsat(
        INCONSISTENT_BOARD,
        solver="lbm",
        heuristic=heuristic,
        seed=42,
        max_iter=6,
        solver_kwargs={"max_steps": 6000},
    )
    assert res.solved, f"MaxSAT ({heuristic}) falhou: viols={res.violations_by_rule}"
    assert res.num_repairs >= 1
    assert is_valid_solution(res.solution, res.relaxed_board)
    assert len(res.repair_trace) >= 2


def test_maxsat_repairs_inconsistent_board_with_ltn():
    res = solve_with_maxsat(
        INCONSISTENT_BOARD,
        solver="ltn",
        heuristic="degree",
        seed=42,
        max_iter=4,
        solver_kwargs={"max_epochs": 400},
    )
    assert res.solved
    assert res.num_repairs >= 1
    assert is_valid_solution(res.solution, res.relaxed_board)


def test_maxsat_zero_repairs_when_consistent_solved_first_try():
    res = solve_with_maxsat(
        CONSISTENT_BOARD,
        solver="lbm",
        heuristic="greedy",
        seed=42,
        max_iter=4,
        solver_kwargs={"max_steps": 8000},
    )
    assert res.solved
    assert res.num_repairs == 0
    assert is_valid_solution(res.solution, CONSISTENT_BOARD)
