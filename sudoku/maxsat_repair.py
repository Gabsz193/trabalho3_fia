"""Laço de reparo inspirado em MaxSAT (raciocínio simbólico sobre a KB).

Uso:
    from .maxsat_repair import repair
    result = repair(
        board     = [[1,0,0,0],[0,0,4,0],[0,3,0,0],[0,0,0,2]],
        solver_fn = lambda b: ltn_solve(b, max_iter=500),
        clauses   = build_kb(board),
        heuristic = 'degree',    # 'degree' | 'random' | 'greedy'
        max_iter  = 10,
    )
"""
from __future__ import annotations

from collections import Counter
import copy
import random
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .kb import Clause, N, block_of, build_kb, count_violations_by_rule


def _eval_literal(board: Sequence[Sequence[int]], lit: Tuple[int, int, int, int]) -> int:
    r, c, k, sign = lit
    cell = int(board[r - 1][c - 1])
    if cell == 0:
        return 0
    is_true = cell == k
    return int(is_true) if sign == +1 else int(not is_true)


def clause_satisfied(board: Sequence[Sequence[int]], clause: Clause) -> bool:
    return any(_eval_literal(board, lit) for lit in clause)


def count_violations(board: Sequence[Sequence[int]], clauses: Sequence[Clause]) -> int:
    return sum(1 for cl in clauses if not clause_satisfied(board, cl))


def violated_clauses(
    board: Sequence[Sequence[int]], clauses: Sequence[Clause]
) -> List[int]:
    return [i for i, cl in enumerate(clauses) if not clause_satisfied(board, cl)]


def _cells_of_clause(clause: Clause) -> List[Tuple[int, int]]:
    seen = set()
    cells: List[Tuple[int, int]] = []
    for (r, c, _, _) in clause:
        if (r, c) not in seen:
            seen.add((r, c))
            cells.append((r, c))
    return cells


def _is_unit_clue_clause(clause: Clause, r: int, c: int) -> bool:
    return len(clause) == 1 and clause[0][0] == r and clause[0][1] == c and clause[0][3] == +1


def _candidate_cells(
    board: Sequence[Sequence[int]],
    clauses: Sequence[Clause],
    violadas: Sequence[int],
) -> Tuple[List[Tuple[int, int]], Counter]:
    """Identifica células candidatas (1-indexadas) e sua frequência em cláusulas violadas."""
    counts: Counter = Counter()
    for idx in violadas:
        for cell in _cells_of_clause(clauses[idx]):
            counts[cell] += 1

    # Prioriza células não vazias no tabuleiro informado presentes em cláusulas violadas
    candidates = [cell for cell in counts if int(board[cell[0] - 1][cell[1] - 1]) != 0]

    if not candidates and counts:
        # Fallback 1: pistas na mesma linha, coluna ou bloco das células violadas
        viol_cells = set(counts.keys())
        related = set()
        for vr, vc in viol_cells:
            vb = block_of(vr, vc)
            for r in range(1, N + 1):
                for c in range(1, N + 1):
                    if int(board[r - 1][c - 1]) != 0:
                        if r == vr or c == vc or block_of(r, c) == vb:
                            related.add((r, c))
                            counts[(r, c)] += 1
        candidates = sorted(related)

    if not candidates:
        # Fallback 2: qualquer célula preenchida restante
        candidates = [
            (r, c)
            for r in range(1, N + 1)
            for c in range(1, N + 1)
            if int(board[r - 1][c - 1]) != 0
        ]
        for cell in candidates:
            counts[cell] += 1

    return sorted(set(candidates)), counts


# Heurísticas obrigatórias
def heuristic_degree(
    board: Sequence[Sequence[int]],
    clauses: Sequence[Clause],
    violadas: Sequence[int],
    k: int = 1,
) -> List[Tuple[int, int]]:
    """Reseta as k células presentes em mais cláusulas violadas (Morris, 1993; Dechter, 2003)."""
    candidates, counts = _candidate_cells(board, clauses, violadas)
    if not candidates or k <= 0:
        return []
    ranked = sorted(candidates, key=lambda cell: (-counts[cell], cell[0], cell[1]))
    return ranked[:k]


def heuristic_random(
    board: Sequence[Sequence[int]],
    clauses: Sequence[Clause],
    violadas: Sequence[int],
    k: int = 1,
    rng=None,
) -> List[Tuple[int, int]]:
    """Escolhe k células aleatórias entre as candidatas violadas (Selman et al., 1994)."""
    candidates, _ = _candidate_cells(board, clauses, violadas)
    if not candidates or k <= 0:
        return []
    n_pick = min(k, len(candidates))
    if rng is None:
        return random.sample(candidates, n_pick)
    if isinstance(rng, random.Random):
        return rng.sample(candidates, n_pick)
    if hasattr(rng, "choice"):
        idxs = rng.choice(len(candidates), size=n_pick, replace=False)
        return [candidates[int(i)] for i in idxs]
    py_rng = random.Random(int(rng))
    return py_rng.sample(candidates, n_pick)


def heuristic_greedy(
    board: Sequence[Sequence[int]],
    clauses: Sequence[Clause],
    violadas: Sequence[int],
    k: int = 1,
    proposed_solution: Optional[Sequence[Sequence[int]]] = None,
) -> List[Tuple[int, int]]:
    """Para cada célula candidata, testa resetar e conta violações restantes;
    escolhe as k que mais reduzem (Cai & Lei, 2020).
    """
    candidates, counts = _candidate_cells(board, clauses, violadas)
    if not candidates or k <= 0:
        return []

    eval_base = (
        [list(row) for row in proposed_solution]
        if proposed_solution is not None
        else [list(row) for row in board]
    )

    scored: List[Tuple[int, int, Tuple[int, int]]] = []
    for (r, c) in candidates:
        relaxed_clauses = [cl for cl in clauses if not _is_unit_clue_clause(cl, r, c)]
        min_v = 10**9
        for val in range(1, N + 1):
            trial = [row[:] for row in eval_base]
            trial[r - 1][c - 1] = val
            v = count_violations(trial, relaxed_clauses)
            if v < min_v:
                min_v = v
        scored.append((min_v, -counts[(r, c)], (r, c)))

    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    return [cell for _, _, cell in scored[:k]]


HEURISTICS = {
    "degree": heuristic_degree,
    "random": heuristic_random,
    "greedy": heuristic_greedy,
}


# Laço principal MaxSAT
def repair(
    board: Sequence[Sequence[int]],
    solver_fn: Callable[[List[List[int]]], object],
    clauses: Optional[List[Clause]] = None,
    heuristic: str = "degree",
    max_iter: int = 10,
    k_reset: int = 1,
    seed: int = 0,
    verbose: bool = True,
) -> Dict:
    """Laço de reparo estilo MaxSAT (Figura 1 do enunciado).

    Retorna dict com chaves obrigatórias do template:
    'solved', 'board', 'n_repairs', 'history'
    (onde cada entrada de 'history' contém 'iter', 'n_viol', 'reset_cells', 'board').
    """
    if heuristic not in HEURISTICS:
        raise ValueError(f"Heurística desconhecida: {heuristic}. Use {list(HEURISTICS)}")

    t0 = time.perf_counter()
    py_rng = random.Random(seed)

    current_board = [[int(v) for v in row] for row in board]
    active_clauses = (
        list(clauses) if clauses is not None else build_kb(current_board)
    )

    history: List[Dict] = []
    n_repairs = 0
    total_solver_iters = 0
    last_sol = copy.deepcopy(current_board)
    last_n_viol = 10**9

    for it in range(1, max_iter + 1):
        t_solver = time.perf_counter()
        raw_res = solver_fn(copy.deepcopy(current_board))
        solver_time = time.perf_counter() - t_solver

        if isinstance(raw_res, dict):
            sol = [[int(v) for v in row] for row in raw_res["board"]]
            solver_iters = int(raw_res.get("iters", 0))
            solver_trace = list(raw_res.get("trace", []))
        else:
            sol = [[int(v) for v in row] for row in raw_res]
            solver_iters = 0
            solver_trace = []

        total_solver_iters += solver_iters
        last_sol = sol

        viol_idxs = violated_clauses(sol, active_clauses)
        n_viol = len(viol_idxs)
        last_n_viol = n_viol
        v_by_rule = count_violations_by_rule(sol, current_board)

        if n_viol == 0:
            history.append(
                {
                    "iter": it,
                    "n_viol": 0,
                    "violations_by_rule": v_by_rule,
                    "reset_cells": [],
                    "old_values": [],
                    "board": copy.deepcopy(sol),
                    "solver_iters": solver_iters,
                    "solver_time": round(solver_time, 5),
                    "solver_trace": solver_trace,
                }
            )
            if verbose:
                print(f"[MaxSAT:{heuristic}] iter={it} n_viol=0 -> CONVERGIU")
            break

        reset_cells: List[Tuple[int, int]] = []
        old_values: List[int] = []
        if it < max_iter:
            if heuristic == "random":
                reset_cells = heuristic_random(
                    current_board, active_clauses, viol_idxs, k=k_reset, rng=py_rng
                )
            elif heuristic == "greedy":
                reset_cells = heuristic_greedy(
                    current_board,
                    active_clauses,
                    viol_idxs,
                    k=k_reset,
                    proposed_solution=sol,
                )
            else:
                reset_cells = heuristic_degree(
                    current_board, active_clauses, viol_idxs, k=k_reset
                )

            for (r, c) in reset_cells:
                old_values.append(int(current_board[r - 1][c - 1]))
                current_board[r - 1][c - 1] = 0
                active_clauses = [
                    cl for cl in active_clauses if not _is_unit_clue_clause(cl, r, c)
                ]
            n_repairs += len(reset_cells)

        history.append(
            {
                "iter": it,
                "n_viol": n_viol,
                "violations_by_rule": v_by_rule,
                "reset_cells": list(reset_cells),
                "old_values": old_values,
                "board": copy.deepcopy(sol),
                "solver_iters": solver_iters,
                "solver_time": round(solver_time, 5),
                "solver_trace": solver_trace,
            }
        )
        if verbose:
            print(
                f"[MaxSAT:{heuristic}] iter={it} n_viol={n_viol} reset={reset_cells}"
            )

    elapsed = time.perf_counter() - t0
    return {
        "solved": last_n_viol == 0,
        "board": last_sol,
        "relaxed_board": current_board,
        "n_repairs": n_repairs,
        "n_viol": last_n_viol,
        "total_iters": total_solver_iters,
        "elapsed_time": elapsed,
        "history": history,
    }
