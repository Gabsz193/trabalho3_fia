"""Solucionador LTN vetorizado para Sudoku 9x9 (raciocínio por diferenciação).

Implementa exatamente a mesma Product Real Logic do LTN 4x4 (NotStandard, AndProd,
ImpliesReichenbach, AggregPMean com p=2, AggregPMeanError com p=4 e SatAgg), mas
totalmente vetorizada em tensores PyTorch (9, 9, 9) para escalar de 64 para 729
variáveis em CPU com eficiência.
"""
from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple
import numpy as np
import torch

from .kb import BLOCK, N, count_violations_by_rule

_EPS = 1e-12


class LTNSudoku9x9(torch.nn.Module):
    """Modelo diferenciável com 729 logits treináveis em R^{9x9x9}."""

    def __init__(self) -> None:
        super().__init__()
        self.x_tensor = torch.nn.Parameter(torch.zeros(N, N, N))

    def probs(self) -> torch.Tensor:
        return torch.sigmoid(self.x_tensor)

    def probs_block(self) -> torch.Tensor:
        return (
            self.probs()
            .reshape(BLOCK, BLOCK, BLOCK, BLOCK, N)
            .permute(0, 2, 1, 3, 4)
            .reshape(N, N, N)
        )


def _pmean(v: torch.Tensor, dim: int, p: float = 2.0) -> torch.Tensor:
    return torch.pow(torch.clamp(torch.mean(torch.pow(v, p), dim=dim), min=_EPS), 1.0 / p)


def _pmean_error(v: torch.Tensor, dim: int, p: float = 4.0) -> torch.Tensor:
    return 1.0 - torch.pow(
        torch.clamp(torch.mean(torch.pow(1.0 - v, p), dim=dim), min=_EPS), 1.0 / p
    )


def _exactly_one_over_last(
    p_tensor: torch.Tensor,
    neq_mask: torch.Tensor,
    p_exists: float = 2.0,
    p_forall: float = 4.0,
) -> torch.Tensor:
    """Avalia Forall([a, b], And(Exists(m, P[a,b,m]), Forall([m1,m2], m1!=m2 -> !(P1&P2))))."""
    at_least = _pmean(p_tensor, dim=-1, p=p_exists)
    both = p_tensor.unsqueeze(-1) * p_tensor.unsqueeze(-2)
    not_both = 1.0 - both
    implies = 1.0 - neq_mask + neq_mask * not_both
    at_most = _pmean_error(implies.reshape(N, N, N * N), dim=-1, p=p_forall)
    return _pmean_error((at_least * at_most).reshape(-1), dim=0, p=p_forall)


def compute_R1(probs: torch.Tensor, neq_mask: torch.Tensor, p_forall: float = 4.0) -> torch.Tensor:
    """R1: cada célula (r,c) tem exatamente um dígito k."""
    return _exactly_one_over_last(probs, neq_mask, p_forall=p_forall)


def compute_R2(probs: torch.Tensor, neq_mask: torch.Tensor, p_forall: float = 4.0) -> torch.Tensor:
    """R2: cada dígito k aparece exatamente 1x por linha r."""
    return _exactly_one_over_last(probs.permute(0, 2, 1), neq_mask, p_forall=p_forall)


def compute_R3(probs: torch.Tensor, neq_mask: torch.Tensor, p_forall: float = 4.0) -> torch.Tensor:
    """R3: cada dígito k aparece exatamente 1x por coluna c."""
    return _exactly_one_over_last(probs.permute(1, 2, 0), neq_mask, p_forall=p_forall)


def compute_R4(probs_blk: torch.Tensor, neq_mask: torch.Tensor, p_forall: float = 4.0) -> torch.Tensor:
    """R4: cada dígito k aparece exatamente 1x por bloco 3x3 b."""
    return _exactly_one_over_last(probs_blk.permute(0, 2, 1), neq_mask, p_forall=p_forall)


def prefilled_loss(
    x_tensor: torch.Tensor, board: Sequence[Sequence[int]]
) -> torch.Tensor:
    """Penaliza desvios das pistas iniciais (R5) com alvo one-hot nas células fixas."""
    probs = torch.sigmoid(x_tensor)
    terms = []
    for r in range(N):
        for c in range(N):
            k = int(board[r][c])
            if k > 0:
                target = torch.zeros(N, dtype=probs.dtype, device=probs.device)
                target[k - 1] = 1.0
                terms.append(torch.mean((probs[r, c] - target) ** 2))
    if not terms:
        return torch.tensor(0.0, dtype=probs.dtype, device=probs.device)
    return torch.stack(terms).mean()


def _sat_and_loss(
    model: LTNSudoku9x9,
    board: Sequence[Sequence[int]],
    neq_mask: torch.Tensor,
    lambda_prefilled: float = 10.0,
    p_forall: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    probs = model.probs()
    probs_blk = model.probs_block()
    r1 = compute_R1(probs, neq_mask, p_forall=p_forall)
    r2 = compute_R2(probs, neq_mask, p_forall=p_forall)
    r3 = compute_R3(probs, neq_mask, p_forall=p_forall)
    r4 = compute_R4(probs_blk, neq_mask, p_forall=p_forall)
    sat = _pmean_error(torch.stack([r1, r2, r3, r4]), dim=0, p=2.0)
    loss = (1.0 - sat) + lambda_prefilled * prefilled_loss(model.x_tensor, board)
    return sat, loss


def ltn_loss(
    model: LTNSudoku9x9,
    board: Sequence[Sequence[int]],
    lambda_prefilled: float = 10.0,
    p_forall: float = 4.0,
) -> torch.Tensor:
    """L = (1 - SatAgg(R1,R2,R3,R4)) + lambda * prefilled_loss."""
    neq_mask = 1.0 - torch.eye(N, dtype=model.x_tensor.dtype, device=model.x_tensor.device)
    _, loss = _sat_and_loss(
        model, board, neq_mask, lambda_prefilled=lambda_prefilled, p_forall=p_forall
    )
    return loss


def extract_solution(
    model: LTNSudoku9x9, board: Sequence[Sequence[int]]
) -> List[List[int]]:
    """argmax_k sigmoid(x_tensor[r,c,k]); preserva células fixas da entrada."""
    with torch.no_grad():
        probs = model.probs().detach().cpu().numpy()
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


def _fast_board_violations(sol: Sequence[Sequence[int]], initial_board: Sequence[Sequence[int]]) -> int:
    """Contagem rápida de violações R2/R3/R4/R5 em tabuleiro completo 9x9 (R1=0 por argmax)."""
    arr = np.asarray(sol, dtype=int)
    viols = 0
    for r in range(N):
        counts = np.bincount(arr[r, :], minlength=N + 1)[1:]
        for cnt in counts:
            if cnt == 0:
                viols += 1
            elif cnt > 1:
                viols += int(cnt * (cnt - 1) // 2)
    for c in range(N):
        counts = np.bincount(arr[:, c], minlength=N + 1)[1:]
        for cnt in counts:
            if cnt == 0:
                viols += 1
            elif cnt > 1:
                viols += int(cnt * (cnt - 1) // 2)
    for br in range(0, N, BLOCK):
        for bc in range(0, N, BLOCK):
            blk = arr[br : br + BLOCK, bc : bc + BLOCK].ravel()
            counts = np.bincount(blk, minlength=N + 1)[1:]
            for cnt in counts:
                if cnt == 0:
                    viols += 1
                elif cnt > 1:
                    viols += int(cnt * (cnt - 1) // 2)
    for r in range(N):
        for c in range(N):
            val = int(initial_board[r][c])
            if val > 0 and int(arr[r, c]) != val:
                viols += 1
    return viols


def solve(
    board: Sequence[Sequence[int]],
    max_iter: int = 800,
    lr: float = 0.08,
    lambda_prefilled: float = 10.0,
    p_forall: float = 6.0,
    seed: int = 0,
    check_every: int = 20,
    log_every: int = 100,
) -> dict:
    """Otimiza LTN 9x9 via Adam. Retorna dict compatível com o template."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = LTNSudoku9x9()
    with torch.no_grad():
        model.x_tensor.normal_(0.0, 0.3)
        # Inicializa pistas fixas com viés positivo para acelerar propagação de gradiente
        for r in range(N):
            for c in range(N):
                k = int(board[r][c])
                if k > 0:
                    model.x_tensor[r, c, :] = -2.0
                    model.x_tensor[r, c, k - 1] = 3.0

    neq_mask = 1.0 - torch.eye(N, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_board = extract_solution(model, board)
    best_viols = _fast_board_violations(best_board, board)
    final_sat = 0.0
    final_loss = 1.0
    iters_run = 0
    trace: List[Dict[str, float]] = []

    for it in range(1, max_iter + 1):
        optimizer.zero_grad()
        sat, loss = _sat_and_loss(
            model,
            board,
            neq_mask,
            lambda_prefilled=lambda_prefilled,
            p_forall=p_forall,
        )
        loss.backward()
        optimizer.step()

        iters_run = it
        final_sat = float(sat.item())
        final_loss = float(loss.item())

        if it == 1 or it % check_every == 0 or it == max_iter:
            cand = extract_solution(model, board)
            viols = _fast_board_violations(cand, board)
            if viols < best_viols:
                best_viols = viols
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
    v_by_rule = count_violations_by_rule(best_board, board)
    total_v = sum(v_by_rule.values())
    return {
        "board": best_board,
        "sat": final_sat,
        "iters": iters_run,
        "converged": total_v == 0,
        "trace": trace,
        "violations": total_v,
        "violations_by_rule": v_by_rule,
        "loss": final_loss,
        "elapsed_time": elapsed,
    }
