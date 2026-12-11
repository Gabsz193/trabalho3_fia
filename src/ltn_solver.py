"""Solver de Sudoku 4x4 baseado em Logic Tensor Networks (LTNtorch).

Implementa o raciocínio por diferenciação (gradiente) sobre a KB do Sudoku 4x4:
- Predicado treinável x(r, c, k) com 64 logits em R^{4x4x4} -> sigmoid em [0, 1].
- Regras fuzzy R1, R2, R3 e R4 via conectivos e quantificadores do LTNtorch.
- Perda: L = 1 - SatAgg(R1, R2, R3, R4) + lambda * L_prefilled.
- Solução: k* = argmax_k sigmoid(x[r, c, k]).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Sequence
import numpy as np
import torch
import torch.nn as nn
import ltn

from src.kb import build_kb, count_violations_by_rule, find_violated_clauses


@dataclass
class LTNResult:
    """Resultado completo de uma execução do solver LTN."""

    board: np.ndarray
    solved: bool
    violations: int
    violations_by_rule: Dict[str, int]
    iterations: int
    elapsed_time: float
    final_loss: float
    final_sat: float
    trace: List[Dict[str, float]] = field(default_factory=list)


class SudokuGridModel(nn.Module):
    """Modelo neural com 64 parâmetros treináveis (logits) para x[r, c, k]."""

    def __init__(self, init_std: float = 0.5) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.randn(4, 4, 4) * init_std)

    def forward(self, r: torch.Tensor, c: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        r_idx = r.long().squeeze(-1)
        c_idx = c.long().squeeze(-1)
        k_idx = k.long().squeeze(-1)
        return torch.sigmoid(self.logits[r_idx, c_idx, k_idx])


class BlockPredicateModel(nn.Module):
    """Visão do mesmo tensor de logits indexada por bloco (b, pos, k)."""

    def __init__(self, grid_model: SudokuGridModel) -> None:
        super().__init__()
        self.grid_model = grid_model

    def forward(self, b: torch.Tensor, p: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        b_idx = b.long().squeeze(-1)
        p_idx = p.long().squeeze(-1)
        k_idx = k.long().squeeze(-1)
        r_idx = (b_idx // 2) * 2 + (p_idx // 2)
        c_idx = (b_idx % 2) * 2 + (p_idx % 2)
        return torch.sigmoid(self.grid_model.logits[r_idx, c_idx, k_idx])


def _set_seed(seed: Optional[int]) -> None:
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)


def solve_ltn(
    initial_board: Sequence[Sequence[int]],
    *,
    seed: Optional[int] = 42,
    max_epochs: int = 600,
    lr: float = 0.08,
    lambda_prefilled: float = 2.0,
    p_forall: int = 2,
    p_exists: int = 2,
    check_every: int = 10,
    log_every: int = 50,
    init_std: float = 0.5,
) -> LTNResult:
    """Resolve um tabuleiro 4x4 via otimização por gradiente em LTNtorch."""
    t0 = time.perf_counter()
    _set_seed(seed)

    board_arr = np.asarray(initial_board, dtype=int)
    kb = build_kb(board_arr)

    grid_model = SudokuGridModel(init_std=init_std)
    block_model = BlockPredicateModel(grid_model)

    # Predicados LTN
    x = ltn.Predicate(grid_model)
    x_blk = ltn.Predicate(block_model)
    eq = ltn.Predicate(func=lambda a, b: (a == b).float().squeeze(-1))

    # Conectivos e quantificadores fuzzy (Product Real Logic)
    Not = ltn.Connective(ltn.fuzzy_ops.NotStandard())
    And = ltn.Connective(ltn.fuzzy_ops.AndProd())
    Implies = ltn.Connective(ltn.fuzzy_ops.ImpliesReichenbach())
    Forall = ltn.Quantifier(ltn.fuzzy_ops.AggregPMeanError(p=p_forall), quantifier="f")
    Exists = ltn.Quantifier(ltn.fuzzy_ops.AggregPMean(p=p_exists), quantifier="e")
    SatAgg = ltn.fuzzy_ops.SatAgg()

    # Variáveis do domínio {0, 1, 2, 3}
    dom = torch.arange(4, dtype=torch.float32).unsqueeze(-1)
    r = ltn.Variable("r", dom)
    r1 = ltn.Variable("r1", dom)
    r2 = ltn.Variable("r2", dom)
    c = ltn.Variable("c", dom)
    c1 = ltn.Variable("c1", dom)
    c2 = ltn.Variable("c2", dom)
    k = ltn.Variable("k", dom)
    k1 = ltn.Variable("k1", dom)
    k2 = ltn.Variable("k2", dom)
    b = ltn.Variable("b", dom)
    p = ltn.Variable("p", dom)
    p1 = ltn.Variable("p1", dom)
    p2 = ltn.Variable("p2", dom)

    # Pré-computa máscara das pistas (R5)
    prefilled_coords = [
        (ri, ci, int(board_arr[ri, ci]) - 1)
        for ri in range(4)
        for ci in range(4)
        if board_arr[ri, ci] != 0
    ]

    optimizer = torch.optim.Adam(grid_model.parameters(), lr=lr)

    trace: List[Dict[str, float]] = []
    final_loss = 1.0
    final_sat = 0.0
    epochs_run = 0
    best_board = np.ones((4, 4), dtype=int)
    best_violations = 10**9

    for epoch in range(1, max_epochs + 1):
        optimizer.zero_grad()

        # R1: Cada célula tem exatamente um número
        r1_at_least = Exists(k, x(r, c, k))
        r1_at_most = Forall(
            [k1, k2],
            Implies(Not(eq(k1, k2)), Not(And(x(r, c, k1), x(r, c, k2)))),
        )
        R1 = Forall([r, c], And(r1_at_least, r1_at_most))

        # R2: Cada número aparece 1x por linha
        r2_at_least = Exists(c, x(r, c, k))
        r2_at_most = Forall(
            [c1, c2],
            Implies(Not(eq(c1, c2)), Not(And(x(r, c1, k), x(r, c2, k)))),
        )
        R2 = Forall([r, k], And(r2_at_least, r2_at_most))

        # R3: Cada número aparece 1x por coluna
        r3_at_least = Exists(r, x(r, c, k))
        r3_at_most = Forall(
            [r1, r2],
            Implies(Not(eq(r1, r2)), Not(And(x(r1, c, k), x(r2, c, k)))),
        )
        R3 = Forall([c, k], And(r3_at_least, r3_at_most))

        # R4: Cada número aparece 1x por bloco 2x2
        r4_at_least = Exists(p, x_blk(b, p, k))
        r4_at_most = Forall(
            [p1, p2],
            Implies(Not(eq(p1, p2)), Not(And(x_blk(b, p1, k), x_blk(b, p2, k)))),
        )
        R4 = Forall([b, k], And(r4_at_least, r4_at_most))

        sat = SatAgg(R1, R2, R3, R4)

        # R5: Perda para células pré-preenchidas
        if prefilled_coords:
            probs = torch.sigmoid(grid_model.logits)
            pref_terms = []
            for ri, ci, ki in prefilled_coords:
                target = torch.zeros(4, dtype=probs.dtype)
                target[ki] = 1.0
                pref_terms.append(torch.mean((probs[ri, ci] - target) ** 2))
            l_prefilled = torch.stack(pref_terms).mean()
        else:
            l_prefilled = torch.tensor(0.0)

        loss = (1.0 - sat) + lambda_prefilled * l_prefilled
        loss.backward()
        optimizer.step()

        epochs_run = epoch
        final_loss = float(loss.item())
        final_sat = float(sat.item())

        if epoch == 1 or epoch % check_every == 0 or epoch == max_epochs:
            with torch.no_grad():
                probs_np = torch.sigmoid(grid_model.logits).detach().cpu().numpy()
                cand_board = np.argmax(probs_np, axis=2) + 1
            viols = len(find_violated_clauses(kb, cand_board))

            if viols < best_violations:
                best_violations = viols
                best_board = cand_board.copy()

            if epoch == 1 or epoch % log_every == 0 or viols == 0 or epoch == max_epochs:
                trace.append(
                    {
                        "epoch": float(epoch),
                        "loss": round(final_loss, 5),
                        "sat": round(final_sat, 5),
                        "violations": float(viols),
                    }
                )

            if viols == 0:
                break

    elapsed = time.perf_counter() - t0
    viols_by_rule = count_violations_by_rule(kb, best_board)
    total_viols = sum(viols_by_rule.values())

    return LTNResult(
        board=best_board,
        solved=(total_viols == 0),
        violations=total_viols,
        violations_by_rule=viols_by_rule,
        iterations=epochs_run,
        elapsed_time=elapsed,
        final_loss=final_loss,
        final_sat=final_sat,
        trace=trace,
    )


# TODO: Integrar solve_ltn com o laço de reparo MaxSAT (Etapa 4).
# TODO: Comparar diretamente solve_ltn e solve_lbm com mesma semente (Etapa 5).
