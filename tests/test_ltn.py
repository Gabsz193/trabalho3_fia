"""Testes unitários para sudoku/ltn_solver.py (API oficial do template)."""

import torch

from sudoku.kb import is_valid_solution
from sudoku.ltn_solver import (
    LTNSudoku,
    compute_R1,
    compute_R2,
    compute_R3,
    compute_R4,
    extract_solution,
    ltn_loss,
    prefilled_loss,
    solve,
    _make_ltn_context,
)


EASY_BOARD = [
    [1, 2, 0, 4],
    [3, 0, 1, 2],
    [2, 1, 4, 0],
    [0, 3, 2, 1],
]

MEDIUM_BOARD = [
    [1, 0, 3, 0],
    [0, 4, 0, 2],
    [2, 0, 0, 3],
    [0, 3, 2, 0],
]


def test_rules_and_loss_differentiable():
    model = LTNSudoku()
    ctx = _make_ltn_context(model)
    r1 = compute_R1(ctx["x_fn"], ctx["r"], ctx["c"], ctx["k"], ctx["k1"], ctx["k2"])
    r2 = compute_R2(ctx["x_fn"], ctx["r"], ctx["c"], ctx["k"], ctx["c1"], ctx["c2"])
    r3 = compute_R3(ctx["x_fn"], ctx["r"], ctx["c"], ctx["k"], ctx["r1"], ctx["r2"])
    r4 = compute_R4(
        ctx["x_blk"],
        ctx["b"],
        ctx["k"],
        ctx["dr"],
        ctx["dc"],
        ctx["dr1"],
        ctx["dc1"],
        ctx["dr2"],
        ctx["dc2"],
    )
    for r in (r1, r2, r3, r4):
        assert 0.0 <= float(r.value.item()) <= 1.0

    pl = prefilled_loss(model.x_tensor, EASY_BOARD)
    assert float(pl.item()) > 0.0

    loss = ltn_loss(model, EASY_BOARD, lambda_prefilled=10.0)
    assert isinstance(loss, torch.Tensor)
    loss.backward()
    assert model.x_tensor.grad is not None
    assert float(model.x_tensor.grad.abs().sum().item()) > 0.0


def test_extract_solution_preserves_fixed_cells():
    model = LTNSudoku()
    sol = extract_solution(model, MEDIUM_BOARD)
    assert len(sol) == 4 and all(len(row) == 4 for row in sol)
    for r in range(4):
        for c in range(4):
            if MEDIUM_BOARD[r][c] != 0:
                assert sol[r][c] == MEDIUM_BOARD[r][c]


def test_ltn_solves_easy_and_medium_boards():
    res_easy = solve(EASY_BOARD, max_iter=500, lr=0.05, seed=42)
    assert res_easy["converged"] is True
    assert is_valid_solution(res_easy["board"], EASY_BOARD)
    assert set(["board", "sat", "iters", "converged", "trace"]).issubset(res_easy.keys())

    res_med = solve(MEDIUM_BOARD, max_iter=600, lr=0.05, seed=42)
    assert res_med["converged"] is True
    assert is_valid_solution(res_med["board"], MEDIUM_BOARD)


def test_ltn_reproducibility_with_seed():
    r1 = solve(EASY_BOARD, max_iter=200, lr=0.05, seed=7)
    r2 = solve(EASY_BOARD, max_iter=200, lr=0.05, seed=7)
    assert r1["board"] == r2["board"]
    assert r1["iters"] == r2["iters"]
