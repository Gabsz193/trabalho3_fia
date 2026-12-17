"""Solucionador LTN para Sudoku 4x4 (raciocínio por diferenciação com LTNtorch)."""
from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple
import numpy as np
import torch
import ltn

from .kb import N, count_violations_by_rule

# Conectivos e quantificadores fuzzy (Product Real Logic em LTNtorch)
Not = ltn.Connective(ltn.fuzzy_ops.NotStandard())
And = ltn.Connective(ltn.fuzzy_ops.AndProd())
Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach())
Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=4), quantifier="f")
Exists = ltn.Quantifier(ltn.fuzzy_ops.AggregPMean(p=2), quantifier="e")
SatAgg = ltn.fuzzy_ops.SatAgg()
eq = ltn.Predicate(func=lambda a, b: (a == b).float().squeeze(-1))


def _idx(t: torch.Tensor) -> torch.Tensor:
    """Normaliza tensores de índice vindos de ltn.Variable (B, 1) ou escalares."""
    t_long = t.long()
    return t_long.squeeze(-1) if t_long.ndim > 1 and t_long.shape[-1] == 1 else t_long


class LTNSudoku(torch.nn.Module):
    """Modelo diferenciável com 64 logits treináveis em R^{4x4x4}."""

    def __init__(self) -> None:
        super().__init__()
        self.x_tensor = torch.nn.Parameter(torch.zeros(N, N, N))

    def x(self, r: torch.Tensor, c: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.x_tensor[_idx(r), _idx(c), _idx(k)])

    def x_block(
        self,
        b: torch.Tensor,
        dr: torch.Tensor,
        dc: torch.Tensor,
        k: torch.Tensor,
    ) -> torch.Tensor:
        xb = (
            self.x_tensor.reshape(2, 2, 2, 2, N)
            .permute(0, 2, 1, 3, 4)
            .reshape(4, 2, 2, N)
        )
        return torch.sigmoid(xb[_idx(b), _idx(dr), _idx(dc), _idx(k)])


def compute_R1(x_fn, r, c, k, k1, k2):
    """R1: cada célula tem exatamente um número."""
    at_least = Exists(k, x_fn(r, c, k))
    neq = Not(eq(k1, k2))
    both = And(x_fn(r, c, k1), x_fn(r, c, k2))
    at_most = Forall([k1, k2], Implies(neq, Not(both)))
    return Forall([r, c], And(at_least, at_most))


def compute_R2(x_fn, r, c, k, c1, c2):
    """R2: cada número aparece exatamente 1x por linha."""
    at_least = Exists(c, x_fn(r, c, k))
    neq = Not(eq(c1, c2))
    both = And(x_fn(r, c1, k), x_fn(r, c2, k))
    at_most = Forall([c1, c2], Implies(neq, Not(both)))
    return Forall([r, k], And(at_least, at_most))


def compute_R3(x_fn, r, c, k, r1, r2):
    """R3: cada número aparece exatamente 1x por coluna."""
    at_least = Exists(r, x_fn(r, c, k))
    neq = Not(eq(r1, r2))
    both = And(x_fn(r1, c, k), x_fn(r2, c, k))
    at_most = Forall([r1, r2], Implies(neq, Not(both)))
    return Forall([c, k], And(at_least, at_most))


def compute_R4(x_fn_block, b, k, dr, dc, dr1, dc1, dr2, dc2):
    """R4: cada número aparece exatamente 1x por bloco 2x2."""
    at_least = Exists([dr, dc], x_fn_block(b, dr, dc, k))
    same_cell = And(eq(dr1, dr2), eq(dc1, dc2))
    neq = Not(same_cell)
    both = And(x_fn_block(b, dr1, dc1, k), x_fn_block(b, dr2, dc2, k))
    at_most = Forall([dr1, dc1, dr2, dc2], Implies(neq, Not(both)))
    return Forall([b, k], And(at_least, at_most))


def prefilled_loss(
    x_tensor: torch.Tensor, board: Sequence[Sequence[int]]
) -> torch.Tensor:
    """Penaliza desvios das pistas iniciais (R5)."""
    mask = torch.zeros(N, N, N, dtype=x_tensor.dtype, device=x_tensor.device)
    for r in range(N):
        for c in range(N):
            k = int(board[r][c])
            if k > 0:
                mask[r, c, k - 1] = 1.0
    probs = torch.sigmoid(x_tensor)
    return ((1.0 - probs) * mask).pow(2).sum()


def _make_ltn_context(model: LTNSudoku) -> Dict[str, object]:
    """Cria predicados e variáveis do domínio uma única vez por execução."""
    dom4 = torch.arange(N, dtype=torch.float32).unsqueeze(-1)
    dom2 = torch.arange(2, dtype=torch.float32).unsqueeze(-1)
    return {
        "x_fn": ltn.Predicate(func=lambda r, c, k: model.x(r, c, k)),
        "x_blk": ltn.Predicate(func=lambda b, dr, dc, k: model.x_block(b, dr, dc, k)),
        "r": ltn.Variable("r", dom4),
        "r1": ltn.Variable("r1", dom4),
        "r2": ltn.Variable("r2", dom4),
        "c": ltn.Variable("c", dom4),
        "c1": ltn.Variable("c1", dom4),
        "c2": ltn.Variable("c2", dom4),
        "k": ltn.Variable("k", dom4),
        "k1": ltn.Variable("k1", dom4),
        "k2": ltn.Variable("k2", dom4),
        "b": ltn.Variable("b", dom4),
        "dr": ltn.Variable("dr", dom2),
        "dc": ltn.Variable("dc", dom2),
        "dr1": ltn.Variable("dr1", dom2),
        "dc1": ltn.Variable("dc1", dom2),
        "dr2": ltn.Variable("dr2", dom2),
        "dc2": ltn.Variable("dc2", dom2),
    }


def _compute_sat_and_loss(
    model: LTNSudoku,
    board: Sequence[Sequence[int]],
    lambda_prefilled: float = 10.0,
    ctx: Dict[str, object] | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Calcula (sat, loss) de forma reutilizável."""
    if ctx is None:
        ctx = _make_ltn_context(model)
    R1 = compute_R1(ctx["x_fn"], ctx["r"], ctx["c"], ctx["k"], ctx["k1"], ctx["k2"])
    R2 = compute_R2(ctx["x_fn"], ctx["r"], ctx["c"], ctx["k"], ctx["c1"], ctx["c2"])
    R3 = compute_R3(ctx["x_fn"], ctx["r"], ctx["c"], ctx["k"], ctx["r1"], ctx["r2"])
    R4 = compute_R4(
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
    sat = SatAgg(R1, R2, R3, R4)
    loss = (1.0 - sat) + lambda_prefilled * prefilled_loss(model.x_tensor, board)
    return sat, loss


def ltn_loss(
    model: LTNSudoku,
    board: Sequence[Sequence[int]],
    lambda_prefilled: float = 10.0,
) -> torch.Tensor:
    """L = (1 - SatAgg(R1,R2,R3,R4)) + lambda * prefilled_loss."""
    _, loss = _compute_sat_and_loss(model, board, lambda_prefilled=lambda_prefilled)
    return loss


def extract_solution(
    model: LTNSudoku, board: Sequence[Sequence[int]]
) -> List[List[int]]:
    """argmax_k sigmoid(x_tensor[r,c,k]); preserva células fixas da entrada."""
    with torch.no_grad():
        probs = torch.sigmoid(model.x_tensor).detach().cpu().numpy()
    sol: List[List[int]] = []
    for r in range(N):
        row: List[int] = []
        for c in range(N):
            fixed = int(board[r][c])
            if fixed > 0:
                row.append(fixed)
            else:
                row.append(int(np.argmax(probs[r, c])) + 1)
        sol.append(row)
    return sol


def solve(
    board: Sequence[Sequence[int]],
    max_iter: int = 2000,
    lr: float = 1e-2,
    lambda_prefilled: float = 10.0,
    seed: int = 0,
    check_every: int = 10,
    log_every: int = 50,
) -> dict:
    """Loop de treino com Adam.

    Retorna dict com chaves obrigatórias do template:
    'board', 'sat', 'iters', 'converged', 'trace'
    (além de 'violations', 'violations_by_rule', 'loss' e 'elapsed_time').
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = LTNSudoku()
    with torch.no_grad():
        model.x_tensor.normal_(0.0, 0.5)

    ctx = _make_ltn_context(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_board = extract_solution(model, board)
    best_v_by_rule = count_violations_by_rule(best_board, board)
    best_viols = sum(best_v_by_rule.values())
    final_sat = 0.0
    final_loss = 1.0
    iters_run = 0
    trace: List[Dict[str, float]] = []

    for it in range(1, max_iter + 1):
        optimizer.zero_grad()
        sat, loss = _compute_sat_and_loss(
            model, board, lambda_prefilled=lambda_prefilled, ctx=ctx
        )
        loss.backward()
        optimizer.step()

        iters_run = it
        final_sat = float(sat.item())
        final_loss = float(loss.item())

        if it == 1 or it % check_every == 0 or it == max_iter:
            cand = extract_solution(model, board)
            v_by_rule = count_violations_by_rule(cand, board)
            viols = sum(v_by_rule.values())
            if viols < best_viols:
                best_viols = viols
                best_v_by_rule = v_by_rule
                best_board = cand

            if it == 1 or it % log_every == 0 or viols == 0 or it == max_iter:
                trace.append(
                    {
                        "iter": float(it),
                        "sat": round(final_sat, 5),
                        "loss": round(final_loss, 5),
                        "n_viol": float(viols),
                    }
                )

            if viols == 0:
                break

    elapsed = time.perf_counter() - t0
    return {
        "board": best_board,
        "sat": final_sat,
        "iters": iters_run,
        "converged": best_viols == 0,
        "trace": trace,
        "violations": best_viols,
        "violations_by_rule": best_v_by_rule,
        "loss": final_loss,
        "elapsed_time": elapsed,
    }
