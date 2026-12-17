"""Solucionador LBM escalável para Sudoku 9x9 (amostragem SA incremental O(1)).

Mantém a mesma energia estendida E_LBM(x) = lambda * SUM_i phi_i(x) sobre as
11.988 cláusulas rígidas (R1-R4) + |R5| unitárias, utilizando contagem incremental
de literais verdadeiros por cláusula (sat_count) para avaliar cada flip em O(1)
por cláusula incidente (~36 cláusulas por bit em 729 variáveis).
"""
from __future__ import annotations

import math
import time
from typing import List, Optional, Sequence, Tuple
import numpy as np

from .kb import Clause, N, build_kb, count_violations_by_rule, var_index

N_VARS = N * N * N  # 729


def _ensure_rng(rng) -> np.random.Generator:
    if rng is None:
        return np.random.default_rng()
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, (int, np.integer)):
        return np.random.default_rng(int(rng))
    return rng


def board_to_state(
    board: Sequence[Sequence[int]],
    noise: float = 0.02,
    rng=None,
) -> np.ndarray:
    """Converte tabuleiro 9x9 em vetor binário x (729,) com ruído Bernoulli opcional."""
    gen = _ensure_rng(rng)
    x = np.zeros(N_VARS, dtype=np.int8)
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            val = int(board[r - 1][c - 1])
            if 1 <= val <= N:
                x[var_index(r, c, val) - 1] = 1
            else:
                k_rand = int(gen.integers(1, N + 1))
                x[var_index(r, c, k_rand) - 1] = 1
    if noise > 0.0:
        flips = gen.random(N_VARS) < noise
        x[flips] ^= 1
    return x


def state_to_board(
    x: Sequence[float],
    original: Optional[Sequence[Sequence[int]]] = None,
) -> List[List[int]]:
    """Decodifica vetor x (729,) em tabuleiro 9x9 preservando células fixas."""
    arr = np.asarray(x, dtype=float).reshape(N, N, N)
    board: List[List[int]] = []
    for r in range(N):
        row: List[int] = []
        for c in range(N):
            if original is not None and int(original[r][c]) > 0:
                row.append(int(original[r][c]))
            else:
                row.append(int(np.argmax(arr[r, c])) + 1)
        board.append(row)
    return board


class LogicalBoltzmannMachine:
    """Logical Boltzmann Machine para Sudoku 9x9 (11.988+ cláusulas)."""

    def __init__(self, clauses: List[Clause], lam: float = 10.0) -> None:
        self.clauses = clauses
        self.lam = float(lam)
        self._clause_idx: List[List[Tuple[int, int]]] = self._precompute()
        self._var_to_clauses: List[List[Tuple[int, int]]] = [[] for _ in range(N_VARS)]
        for ci, lits in enumerate(self._clause_idx):
            for idx0, sign in lits:
                self._var_to_clauses[idx0].append((ci, sign))
        self._sa_weights = [
            5.0 if len(lits) == 1 else 1.0 for lits in self._clause_idx
        ]

    def _precompute(self) -> List[List[Tuple[int, int]]]:
        return [
            [(var_index(r, c, k) - 1, sign) for (r, c, k, sign) in cl]
            for cl in self.clauses
        ]

    def clause_violation(self, x: np.ndarray, i: int) -> float:
        """Calcula phi_i(x) = PROD_{l in C_i} (1 - val_x(l))."""
        prod = 1.0
        for idx0, sign in self._clause_idx[i]:
            v = float(x[idx0])
            val = v if sign == +1 else (1.0 - v)
            prod *= 1.0 - val
            if prod == 0.0:
                return 0.0
        return prod

    def energy(self, x: np.ndarray) -> float:
        """Calcula E_LBM(x) = lambda * SUM_i phi_i(x)."""
        return float(
            self.lam * sum(self.clause_violation(x, i) for i in range(len(self.clauses)))
        )

    def n_violations(self, x: np.ndarray) -> int:
        return sum(
            1 for i in range(len(self.clauses)) if self.clause_violation(x, i) > 0.5
        )

    def sample(
        self,
        x_init: np.ndarray,
        n_steps: int = 150_000,
        tau_init: float = 2.0,
        tau_final: float = 0.05,
        rng=None,
        log_every: int = 25_000,
    ) -> Tuple[np.ndarray, float, List[Tuple[int, float, int]]]:
        """Simulated Annealing com Metropolis-Hastings e atualização O(1) via sat_count."""
        gen = _ensure_rng(rng)
        x = (np.asarray(x_init) > 0.5).astype(np.int8).copy()

        clause_idx = self._clause_idx
        var_to_clauses = self._var_to_clauses
        sa_weights = self._sa_weights
        lam = self.lam

        # Pré-computa quantos literais verdadeiros cada cláusula tem
        sat_count = [0] * len(clause_idx)
        cur_viol = 0
        for ci, lits in enumerate(clause_idx):
            sc = 0
            for idx0, sign in lits:
                if (sign == 1 and x[idx0] == 1) or (sign == -1 and x[idx0] == 0):
                    sc += 1
            sat_count[ci] = sc
            if sc == 0:
                cur_viol += 1

        cur_energy = lam * cur_viol
        best_x = x.copy()
        best_viol = cur_viol
        best_energy = cur_energy

        tau = float(tau_init)
        rho = (tau_final / tau_init) ** (1.0 / max(1, n_steps))
        trace: List[Tuple[int, float, int]] = [(0, round(cur_energy, 4), cur_viol)]

        # Pré-gera índices e números aleatórios em lotes para alta velocidade em Python
        rand_vars = gen.integers(0, N_VARS, size=n_steps)
        rand_u = gen.random(n_steps)

        for step in range(1, n_steps + 1):
            if cur_viol == 0:
                break

            j = int(rand_vars[step - 1])
            new_bit = 1 - int(x[j])

            delta_v = 0
            delta_sa = 0.0
            inc = var_to_clauses[j]
            for ci, sign in inc:
                becomes_true = (sign == 1 and new_bit == 1) or (sign == -1 and new_bit == 0)
                sc = sat_count[ci]
                if becomes_true:
                    if sc == 0:
                        delta_v -= 1
                        delta_sa -= sa_weights[ci]
                else:
                    if sc == 1:
                        delta_v += 1
                        delta_sa += sa_weights[ci]

            if delta_sa <= 0.0 or float(rand_u[step - 1]) < math.exp(-delta_sa / max(tau, 1e-12)):
                x[j] = new_bit
                for ci, sign in inc:
                    if (sign == 1 and new_bit == 1) or (sign == -1 and new_bit == 0):
                        sat_count[ci] += 1
                    else:
                        sat_count[ci] -= 1
                cur_viol += delta_v
                cur_energy = lam * cur_viol
                if cur_viol < best_viol:
                    best_viol = cur_viol
                    best_energy = cur_energy
                    best_x = x.copy()

            tau = max(tau_final, tau * rho)

            if step % log_every == 0 or cur_viol == 0 or step == n_steps:
                trace.append((step, round(cur_energy, 4), cur_viol))

            if cur_viol == 0:
                break

        return best_x, float(best_energy), trace

    def solve(
        self,
        board: Sequence[Sequence[int]],
        n_restarts: int = 3,
        n_steps: int = 150_000,
        seed: int = 0,
        tau_init: float = 2.0,
        tau_final: float = 0.05,
        noise: float = 0.02,
    ) -> dict:
        """Executa SA com múltiplos restarts para Sudoku 9x9."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)

        best_x = None
        best_energy = float("inf")
        best_n_viol = 10**9
        best_trace: List[Tuple[int, float, int]] = []
        total_steps = 0

        for _ in range(max(1, n_restarts)):
            x0 = board_to_state(board, noise=noise, rng=rng)
            cand_x, cand_energy, cand_trace = self.sample(
                x0,
                n_steps=n_steps,
                tau_init=tau_init,
                tau_final=tau_final,
                rng=rng,
            )
            steps_this = cand_trace[-1][0] if cand_trace else 0
            total_steps += steps_this
            cand_viol = int(round(cand_energy / self.lam))

            if cand_viol < best_n_viol or (
                cand_viol == best_n_viol and cand_energy < best_energy
            ):
                best_x = cand_x
                best_energy = cand_energy
                best_n_viol = cand_viol
                best_trace = cand_trace

            if best_n_viol == 0:
                break

        assert best_x is not None
        elapsed = time.perf_counter() - t0
        best_board = state_to_board(best_x, board)
        v_by_rule_x = count_violations_by_rule(best_board, board, x=best_x)
        v_by_rule_b = count_violations_by_rule(best_board, board)

        if best_n_viol == 0:
            v_by_rule = v_by_rule_x
        elif sum(v_by_rule_b.values()) == 0:
            best_n_viol = 0
            best_energy = 0.0
            best_x = board_to_state(best_board, noise=0.0, rng=rng)
            v_by_rule = v_by_rule_b
        else:
            v_by_rule = v_by_rule_x

        return {
            "x": best_x,
            "board": best_board,
            "energy": float(best_energy),
            "n_viol": int(best_n_viol),
            "trace": best_trace,
            "iters": int(total_steps),
            "solved": best_n_viol == 0,
            "violations_by_rule": v_by_rule,
            "elapsed_time": elapsed,
        }
