"""Testes unitários para sudoku/kb.py (R1-R5, DIMACS e validação cruzada com SAT solver)."""

from pathlib import Path
import pytest
from pysat.solvers import Minisat22

from sudoku.kb import (
    block_cells,
    block_of,
    build_kb,
    build_kb_by_rule,
    clause_block_has_value,
    clause_block_unique,
    clause_cell_has_value,
    clause_cell_unique,
    clause_col_has_value,
    clause_col_unique,
    clause_prefilled,
    clause_row_has_value,
    clause_row_unique,
    count_violations_by_rule,
    is_valid_solution,
    var_index,
    write_cnf,
)


VALID_SOLUTION = [
    [1, 2, 3, 4],
    [3, 4, 1, 2],
    [2, 1, 4, 3],
    [4, 3, 2, 1],
]

PARTIAL_BOARD = [
    [1, 0, 3, 0],
    [0, 4, 0, 2],
    [2, 0, 0, 3],
    [0, 3, 2, 0],
]

INCONSISTENT_BOARD = [
    [1, 1, 3, 0],
    [0, 4, 0, 2],
    [2, 0, 0, 3],
    [0, 3, 2, 0],
]


def test_var_index_bijection():
    seen = set()
    for r in range(1, 5):
        for c in range(1, 5):
            for k in range(1, 5):
                idx = var_index(r, c, k)
                assert 1 <= idx <= 64
                seen.add(idx)
    assert len(seen) == 64


def test_blocks_consistency():
    for b in range(1, 5):
        cells = block_cells(b)
        assert len(cells) == 4
        for r, c in cells:
            assert block_of(r, c) == b


def test_individual_rule_clause_builders():
    assert len(clause_cell_has_value(1, 1)) == 4
    assert len(clause_cell_unique(1, 1)) == 6
    assert len(clause_row_has_value(2, 3)) == 4
    assert len(clause_row_unique(2, 3)) == 6
    assert len(clause_col_has_value(4, 1)) == 4
    assert len(clause_col_unique(4, 1)) == 6
    assert len(clause_block_has_value(3, 2)) == 4
    assert len(clause_block_unique(3, 2)) == 6
    assert len(clause_prefilled(PARTIAL_BOARD)) == 8


def test_kb_counts_exactly_448_plus_p():
    by_rule = build_kb_by_rule(PARTIAL_BOARD)
    assert len(by_rule["R1"]) == 112
    assert len(by_rule["R2"]) == 112
    assert len(by_rule["R3"]) == 112
    assert len(by_rule["R4"]) == 112
    assert len(by_rule["R5"]) == 8
    assert len(build_kb(PARTIAL_BOARD)) == 448 + 8
    assert len(build_kb([[0] * 4 for _ in range(4)])) == 448


def test_valid_solution_and_violation_detection():
    assert is_valid_solution(VALID_SOLUTION, PARTIAL_BOARD)
    broken = [row[:] for row in VALID_SOLUTION]
    broken[0][0] = 2
    counts = count_violations_by_rule(broken, PARTIAL_BOARD)
    assert counts["R1"] == 0
    assert counts["R2"] > 0
    assert counts["R3"] > 0
    assert counts["R4"] > 0
    assert counts["R5"] == 1
    assert not is_valid_solution(broken, PARTIAL_BOARD)


def test_write_cnf_cross_validation_with_minisat(tmp_path: Path):
    cnf_sat = tmp_path / "sat.cnf"
    write_cnf(build_kb(PARTIAL_BOARD), str(cnf_sat))
    lines = [
        line
        for line in cnf_sat.read_text(encoding="utf-8").splitlines()
        if not line.startswith(("p", "c"))
    ]
    dimacs = [[int(x) for x in line.split()[:-1]] for line in lines]
    with Minisat22(bootstrap_with=dimacs) as solver:
        assert solver.solve() is True

    cnf_unsat = tmp_path / "unsat.cnf"
    write_cnf(build_kb(INCONSISTENT_BOARD), str(cnf_unsat))
    lines_u = [
        line
        for line in cnf_unsat.read_text(encoding="utf-8").splitlines()
        if not line.startswith(("p", "c"))
    ]
    dimacs_u = [[int(x) for x in line.split()[:-1]] for line in lines_u]
    with Minisat22(bootstrap_with=dimacs_u) as solver:
        assert solver.solve() is False
