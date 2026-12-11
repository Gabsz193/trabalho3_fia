"""Solver de Sudoku 4x4 baseado em Logical Boltzmann Machines (LBM).

Implementa o raciocínio por amostragem via Simulated Annealing (Metropolis-Hastings)
sobre a energia estendida derivada da KB proposicional (R1-R5):

    phi_i(x) = prod_{l in C_i} (1 - val_x(l))
    E_LBM(x) = lambda * sum_i phi_i(x)
    p(x)     propto exp(-E_LBM(x) / T)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Dict, List, Optional, Sequence
import numpy as np

from src.kb import (
    Clause,
    assignment_to_board,
    board_to_assignment,
    build_kb,
    count_violations_by_rule,
    find_violated_clauses,
    var_id,
)


@dataclass
class LBMResult:
    """Resultado completo de uma execução do solver LBM."""

    board: np.ndarray
    assignment: np.ndarray
    solved: bool
    violations: int
    violations_by_rule: Dict[str, int]
    iterations: int
    elapsed_time: float
    final_energy: float
    trace: List[Dict[str, float]] = field(default_factory=list)


def literal_val(lit: int, x: Sequence[float]) -> float:
    """Retorna val_x(l): x_v se l > 0, ou (1 - x_v) se l < 0."""
    v = float(x[abs(lit) - 1])
    return v if lit > 0 else (1.0 - v)


def clause_energy(clause: Clause, x: Sequence[float]) -> float:
    """Calcula phi_i(x) = prod_{l in C_i} (1 - val_x(l))."""
    prod = 1.0
    for lit in clause.literals:
        prod *= 1.0 - literal_val(lit, x)
        if prod == 0.0:
            return 0.0
    return prod


def lbm_energy(clauses: Sequence[Clause], x: Sequence[float], lam: float = 1.0) -> float:
    """Calcula E_LBM(x) = lambda * sum_i phi_i(x)."""
    return lam * sum(clause_energy(cl, x) for cl in clauses)


def _clause_violated_bin(lits: Sequence[int], x: np.ndarray) -> int:
    """Avaliação binária rápida de phi_i(x) em {0, 1} para x em {0, 1}^64."""
    for lit in lits:
        if lit > 0:
            if x[lit - 1] == 1:
                return 0
        else:
            if x[-lit - 1] == 0:
                return 0
    return 1


def _build_var_to_clauses(clauses: Sequence[Clause]) -> List[List[int]]:
    """Mapeia cada índice de variável (0..63) para os índices das cláusulas incidentes."""
    incident: List[List[int]] = [[] for _ in range(64)]
    for idx, cl in enumerate(clauses):
        for lit in cl.literals:
            incident[abs(lit) - 1].append(idx)
    return incident


def solve_lbm(
    initial_board: Sequence[Sequence[int]],
    *,
    seed: Optional[int] = 42,
    max_steps: int = 8000,
    t_init: float = 3.0,
    t_min: float = 0.05,
    lam: float = 1.0,
    prefilled_weight: float = 2.0,
    log_every: int = 500,
) -> LBMResult:
    """Resolve um tabuleiro 4x4 por amostragem via Simulated Annealing (Metropolis-Hastings)."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    board_arr = np.asarray(initial_board, dtype=int)
    kb = build_kb(board_arr)
    lits_list = [cl.literals for cl in kb]
    weights = np.array(
        [lam if cl.is_hard else lam * prefilled_weight for cl in kb], dtype=float
    )
    incident = _build_var_to_clauses(kb)

    # Inicialização estocástica no espaço booleano {0, 1}^64 (1 bit aleatório por célula,
    # respeitando inicialmente pistas se presentes para acelerar a amostragem)
    x = np.zeros(64, dtype=np.int8)
    for r in range(4):
        for c in range(4):
            val = int(board_arr[r, c])
            if 1 <= val <= 4:
                x[var_id(r, c, val - 1) - 1] = 1
            else:
                k_rand = int(rng.integers(0, 4))
                x[var_id(r, c, k_rand) - 1] = 1

    clause_viols = np.array(
        [_clause_violated_bin(lits, x) for lits in lits_list], dtype=np.int8
    )
    current_energy = float(np.dot(clause_viols, weights))
    current_total_viols = int(clause_viols.sum())

    best_x = x.copy()
    best_energy = current_energy
    best_viols = current_total_viols

    cooling_rate = (t_min / t_init) ** (1.0 / max(1, max_steps))
    temp = t_init

    trace: List[Dict[str, float]] = [
        {
            "step": 0.0,
            "temp": round(temp, 4),
            "energy": round(current_energy, 4),
            "violations": float(current_total_viols),
        }
    ]

    steps_run = 0
    for step in range(1, max_steps + 1):
        steps_run = step
        if current_total_viols == 0:
            break

        # Propõe flip de uma variável booleana x_j em {0..63}
        var_idx = int(rng.integers(0, 64))
        x[var_idx] ^= 1

        delta_e = 0.0
        delta_v = 0
        affected = incident[var_idx]
        new_states = []
        for ci in affected:
            old_v = int(clause_viols[ci])
            new_v = _clause_violated_bin(lits_list[ci], x)
            if new_v != old_v:
                diff = new_v - old_v
                delta_v += diff
                delta_e += diff * weights[ci]
                new_states.append((ci, new_v))

        # Critério de aceitação Metropolis-Hastings
        if delta_e <= 0.0 or rng.random() < math.exp(-delta_e / max(temp, 1e-12)):
            for ci, new_v in new_states:
                clause_viols[ci] = new_v
            current_energy += delta_e
            current_total_viols += delta_v

            if current_total_viols < best_viols or (
                current_total_viols == best_viols and current_energy < best_energy
            ):
                best_viols = current_total_viols
                best_energy = current_energy
                best_x = x.copy()
        else:
            # Rejeita proposta
            x[var_idx] ^= 1

        temp = max(t_min, temp * cooling_rate)

        if step % log_every == 0 or current_total_viols == 0 or step == max_steps:
            trace.append(
                {
                    "step": float(step),
                    "temp": round(temp, 4),
                    "energy": round(current_energy, 4),
                    "violations": float(current_total_viols),
                }
            )

        if current_total_viols == 0:
            break

    elapsed = time.perf_counter() - t0
    best_board = assignment_to_board(best_x)
    # Avalia violações sobre o vetor booleano best_x (captura inclusive violações de R1!)
    viols_by_rule_x = count_violations_by_rule(kb, best_x)
    total_viols_x = sum(viols_by_rule_x.values())

    # Se best_x já satisfaz tudo (total_viols_x == 0), o tabuleiro decodificado também é válido
    if total_viols_x == 0:
        viols_by_rule = viols_by_rule_x
        total_viols = 0
    else:
        # Verifica também o tabuleiro decodificado por argmax caso best_x tenha violado R1
        viols_by_rule_b = count_violations_by_rule(kb, best_board)
        if sum(viols_by_rule_b.values()) == 0:
            viols_by_rule = viols_by_rule_b
            total_viols = 0
            best_x = board_to_assignment(best_board)
        else:
            viols_by_rule = viols_by_rule_x
            total_viols = total_viols_x

    return LBMResult(
        board=best_board,
        assignment=best_x,
        solved=(total_viols == 0),
        violations=total_viols,
        violations_by_rule=viols_by_rule,
        iterations=steps_run,
        elapsed_time=elapsed,
        final_energy=float(lbm_energy(kb, best_x, lam=lam)),
        trace=trace,
    )


def sample_lbm_solutions(
    initial_board: Sequence[Sequence[int]],
    n_samples: int = 10,
    base_seed: int = 100,
    max_steps: int = 8000,
) -> List[np.ndarray]:
    """Amostra múltiplas soluções válidas distintas, ilustrando o caráter generativo do LBM."""
    unique_solutions: List[np.ndarray] = []
    seen = set()
    for i in range(n_samples):
        res = solve_lbm(initial_board, seed=base_seed + i, max_steps=max_steps)
        if res.solved:
            key = tuple(res.board.flatten().tolist())
            if key not in seen:
                seen.add(key)
                unique_solutions.append(res.board)
    return unique_solutions


# TODO: Integrar solve_lbm com o laço de reparo MaxSAT (Etapa 4).
# TODO: Executar comparação direta par a par entre LTN e LBM (Etapa 5).
