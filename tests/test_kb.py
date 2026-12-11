"""Testes unitários para a Base de Conhecimento Proposicional (R1-R5)."""

import numpy as np
import pytest

from src.kb import (
    assignment_to_board,
    board_to_assignment,
    build_hard_clauses,
    build_kb,
    build_prefilled_clauses,
    count_violations_by_rule,
    decode_var,
    find_violated_clauses,
    is_valid_solution,
    var_id,
)


VALID_SOLUTION = np.array(
    [
        [1, 2, 3, 4],
        [3, 4, 1, 2],
        [2, 1, 4, 3],
        [4, 3, 2, 1],
    ]
)

PARTIAL_BOARD = np.array(
    [
        [1, 0, 3, 0],
        [0, 4, 0, 2],
        [2, 0, 0, 3],
        [0, 3, 2, 0],
    ]
)


def test_var_encoding_roundtrip():
    seen = set()
    for r in range(4):
        for c in range(4):
            for k in range(4):
                vid = var_id(r, c, k)
                assert 1 <= vid <= 64
                assert vid not in seen
                seen.add(vid)
                assert decode_var(vid) == (r, c, k)
    assert len(seen) == 64


def test_hard_clause_count_is_448():
    hard = build_hard_clauses()
    assert len(hard) == 448
    by_rule = {rule: sum(1 for cl in hard if cl.rule == rule) for rule in ("R1", "R2", "R3", "R4")}
    assert by_rule == {"R1": 112, "R2": 112, "R3": 112, "R4": 112}


def test_prefilled_clauses_r5():
    r5 = build_prefilled_clauses(PARTIAL_BOARD)
    assert len(r5) == 8
    assert all(cl.rule == "R5" and len(cl.literals) == 1 and not cl.is_hard for cl in r5)
    kb = build_kb(PARTIAL_BOARD)
    assert len(kb) == 448 + 8


def test_valid_solution_has_zero_violations():
    kb = build_kb(PARTIAL_BOARD)
    assert find_violated_clauses(kb, VALID_SOLUTION) == []
    assert is_valid_solution(VALID_SOLUTION, PARTIAL_BOARD)
    x = board_to_assignment(VALID_SOLUTION)
    assert np.array_equal(assignment_to_board(x), VALID_SOLUTION)


def test_violations_detected_by_rule():
    # Troca (0, 0) de 1 para 2: viola R2 (linha), R3 (coluna), R4 (bloco) e R5 (pista)
    broken = VALID_SOLUTION.copy()
    broken[0, 0] = 2
    kb = build_kb(PARTIAL_BOARD)
    counts = count_violations_by_rule(kb, broken)
    assert counts["R1"] == 0
    assert counts["R2"] > 0
    assert counts["R3"] > 0
    assert counts["R4"] > 0
    assert counts["R5"] == 1
    assert not is_valid_solution(broken, PARTIAL_BOARD)
