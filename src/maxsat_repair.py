"""Laço de reparo MaxSAT sobre a KB do Sudoku 4x4 com 3 heurísticas obrigatórias.

Heurísticas implementadas:
- degree: reseta a célula presente no maior número de cláusulas violadas (Morris, 1993; Dechter, 2003).
- random: escolhe aleatoriamente uma célula entre as violadas (Selman et al., 1994).
- greedy: para cada célula candidata, testa resetar e conta violações restantes;
          escolhe a que mais reduz (Cai & Lei, 2020).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import time
from typing import Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np

from src.kb import (
    Clause,
    build_kb,
    count_violations_by_rule,
    find_violated_clauses,
)
from src.lbm_solver import solve_lbm
from src.ltn_solver import solve_ltn

HeuristicName = Literal["degree", "random", "greedy"]
SolverName = Literal["ltn", "lbm"]


@dataclass
class RepairStepLog:
    """Registro de uma iteração do laço MaxSAT."""

    iteration: int
    violations: int
    violations_by_rule: Dict[str, int]
    reset_cell: Optional[Tuple[int, int]]
    old_value: Optional[int]
    solver_iterations: int
    solver_time: float
    solver_trace: List[Dict[str, float]] = field(default_factory=list)


@dataclass
class MaxSATResult:
    """Resultado completo do laço de reparo MaxSAT."""

    initial_board: np.ndarray
    relaxed_board: np.ndarray
    solution: np.ndarray
    solved: bool
    violations: int
    violations_by_rule: Dict[str, int]
    num_repairs: int
    total_iterations: int
    elapsed_time: float
    heuristic: HeuristicName
    solver: SolverName
    reset_cells: List[Tuple[int, int]] = field(default_factory=list)
    repair_trace: List[RepairStepLog] = field(default_factory=list)


def _candidate_clues(
    current_board: np.ndarray,
    violated_clauses: Sequence[Clause],
) -> Tuple[List[Tuple[int, int]], Counter]:
    """Identifica pistas candidatas ao reset e a contagem de violações por célula."""
    cell_counts: Counter = Counter()
    for cl in violated_clauses:
        for cell in set(cl.cells):
            cell_counts[cell] += 1

    # Prioriza pistas (T'[r][c] != 0) diretamente presentes em cláusulas violadas
    clue_candidates = [
        cell for cell in cell_counts if current_board[cell[0], cell[1]] != 0
    ]

    if not clue_candidates:
        # Fallback: pistas na mesma linha, coluna ou bloco 2x2 das células violadas
        viol_cells = set(cell_counts.keys())
        related_clues = set()
        for vr, vc in viol_cells:
            for r in range(4):
                for c in range(4):
                    if current_board[r, c] != 0:
                        same_row = r == vr
                        same_col = c == vc
                        same_blk = (r // 2 == vr // 2) and (c // 2 == vc // 2)
                        if same_row or same_col or same_blk:
                            related_clues.add((r, c))
                            cell_counts[(r, c)] += 1
        clue_candidates = sorted(related_clues)

    if not clue_candidates:
        # Último recurso: qualquer pista ainda ativa no tabuleiro
        clue_candidates = [
            (r, c) for r in range(4) for c in range(4) if current_board[r, c] != 0
        ]
        for cell in clue_candidates:
            cell_counts[cell] += 1

    return sorted(set(clue_candidates)), cell_counts


def choose_cell_to_reset(
    current_board: np.ndarray,
    proposed_solution: np.ndarray,
    violated_clauses: Sequence[Clause],
    heuristic: HeuristicName,
    rng: np.random.Generator,
) -> Optional[Tuple[int, int]]:
    """Seleciona qual célula (pista) resetar usando a heurística especificada."""
    candidates, cell_counts = _candidate_clues(current_board, violated_clauses)
    if not candidates:
        return None

    if heuristic == "degree":
        max_deg = max(cell_counts[c] for c in candidates)
        best = [c for c in candidates if cell_counts[c] == max_deg]
        return best[0]

    if heuristic == "random":
        idx = int(rng.integers(0, len(candidates)))
        return candidates[idx]

    if heuristic == "greedy":
        # Para cada célula candidata, testa resetar T'[r][c] := 0 e avalia
        # o menor número de violações restantes na KB relaxada ao reatribuir essa célula.
        best_cell = candidates[0]
        best_remaining = 10**9
        for r, c in candidates:
            trial_board = current_board.copy()
            trial_board[r, c] = 0
            trial_kb = build_kb(trial_board)

            # Testa qual valor em 1..4 na célula liberada minimiza violações restantes
            min_v_for_cell = 10**9
            for k_val in range(1, 5):
                cand_sol = proposed_solution.copy()
                cand_sol[r, c] = k_val
                v_rem = len(find_violated_clauses(trial_kb, cand_sol))
                if v_rem < min_v_for_cell:
                    min_v_for_cell = v_rem

            if min_v_for_cell < best_remaining or (
                min_v_for_cell == best_remaining and cell_counts[(r, c)] > cell_counts[best_cell]
            ):
                best_remaining = min_v_for_cell
                best_cell = (r, c)
        return best_cell

    raise ValueError(f"Heurística desconhecida: {heuristic}")


def solve_with_maxsat(
    initial_board: Sequence[Sequence[int]],
    *,
    solver: SolverName = "lbm",
    heuristic: HeuristicName = "degree",
    seed: int = 42,
    max_iter: int = 8,
    solver_kwargs: Optional[Dict] = None,
) -> MaxSATResult:
    """Executa o laço de reparo MaxSAT (Figura 1) sobre LTN ou LBM."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    kwargs = dict(solver_kwargs or {})

    orig_board = np.asarray(initial_board, dtype=int).copy()
    current_board = orig_board.copy()

    repair_trace: List[RepairStepLog] = []
    reset_cells: List[Tuple[int, int]] = []
    total_solver_iters = 0

    last_solution = orig_board.copy()
    last_viols = 10**9
    last_viols_by_rule: Dict[str, int] = {"R1": 0, "R2": 0, "R3": 0, "R4": 0, "R5": 0}

    for it in range(1, max_iter + 1):
        iter_seed = seed + (it - 1) * 97
        if solver == "ltn":
            res = solve_ltn(current_board, seed=iter_seed, **kwargs)
        elif solver == "lbm":
            res = solve_lbm(current_board, seed=iter_seed, **kwargs)
        else:
            raise ValueError(f"Solver desconhecido: {solver}")

        total_solver_iters += res.iterations
        last_solution = res.board.copy()

        kb = build_kb(current_board)
        violated = find_violated_clauses(kb, last_solution)
        v_count = len(violated)
        v_by_rule = count_violations_by_rule(kb, last_solution)

        last_viols = v_count
        last_viols_by_rule = v_by_rule

        if v_count == 0:
            repair_trace.append(
                RepairStepLog(
                    iteration=it,
                    violations=0,
                    violations_by_rule=v_by_rule,
                    reset_cell=None,
                    old_value=None,
                    solver_iterations=res.iterations,
                    solver_time=res.elapsed_time,
                    solver_trace=res.trace,
                )
            )
            break

        # Escolhe pista para resetar (se ainda houver iterações de reparo)
        chosen = None
        old_val = None
        if it < max_iter:
            chosen = choose_cell_to_reset(
                current_board, last_solution, violated, heuristic, rng
            )
            if chosen is not None:
                old_val = int(current_board[chosen[0], chosen[1]])
                current_board[chosen[0], chosen[1]] = 0
                reset_cells.append(chosen)

        repair_trace.append(
            RepairStepLog(
                iteration=it,
                violations=v_count,
                violations_by_rule=v_by_rule,
                reset_cell=chosen,
                old_value=old_val,
                solver_iterations=res.iterations,
                solver_time=res.elapsed_time,
                solver_trace=res.trace,
            )
        )

    elapsed = time.perf_counter() - t0
    return MaxSATResult(
        initial_board=orig_board,
        relaxed_board=current_board,
        solution=last_solution,
        solved=(last_viols == 0),
        violations=last_viols,
        violations_by_rule=last_viols_by_rule,
        num_repairs=len(reset_cells),
        total_iterations=total_solver_iters,
        elapsed_time=elapsed,
        heuristic=heuristic,
        solver=solver,
        reset_cells=reset_cells,
        repair_trace=repair_trace,
    )


# TODO: Integrar solve_with_maxsat ao protocolo experimental e geração de rastros (Etapa 5).
