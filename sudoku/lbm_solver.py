"""Solucionador LBM para Sudoku 4x4 (raciocínio generativo por amostragem)."""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .kb import Clause, N, build_kb, count_violations_by_rule, var_index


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
    noise: float = 0.1,
    rng=None,
) -> np.ndarray:
    """Converte tabuleiro 4x4 em vetor binário x (64,) com ruído Bernoulli."""
    gen = _ensure_rng(rng)
    x = np.zeros(N * N * N, dtype=np.int8)
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            val = int(board[r - 1][c - 1])
            if 1 <= val <= N:
                x[var_index(r, c, val) - 1] = 1
            else:
                k_rand = int(gen.integers(1, N + 1)) if hasattr(gen, "integers") else int(gen.randint(1, N + 1))
                x[var_index(r, c, k_rand) - 1] = 1

    if noise > 0.0:
        rand_vals = gen.random(N * N * N) if hasattr(gen, "random") else gen.rand(N * N * N)
        flips = rand_vals < noise
        x[flips] ^= 1
    return x


def state_to_board(
    x: Sequence[float],
    original: Optional[Sequence[Sequence[int]]] = None,
) -> List[List[int]]:
    """Decodifica vetor x (64,) em tabuleiro 4x4 preservando células fixas."""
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
    """Logical Boltzmann Machine sobre uma KB proposicional em CNF."""

    def __init__(self, clauses: List[Clause], lam: float = 10.0) -> None:
        self.clauses = clauses
        self.lam = float(lam)
        self._clause_idx: List[List[Tuple[int, int]]] = self._precompute()
        self._var_to_clauses: List[List[int]] = [[] for _ in range(N * N * N)]
        for ci, lits in enumerate(self._clause_idx):
            for idx0, _ in lits:
                self._var_to_clauses[idx0].append(ci)

    def _precompute(self) -> List[List[Tuple[int, int]]]:
        """Para cada cláusula, pré-computa lista de (idx0, sign)."""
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
        """Retorna o número de cláusulas violadas por x."""
        return sum(
            1 for i in range(len(self.clauses)) if self.clause_violation(x, i) > 0.5
        )

    def _clause_violated_bin(self, i: int, x: np.ndarray) -> int:
        for idx0, sign in self._clause_idx[i]:
            if (sign == +1 and x[idx0] == 1) or (sign == -1 and x[idx0] == 0):
                return 0
        return 1

    def sample(
        self,
        x_init: np.ndarray,
        n_steps: int = 20_000,
        tau_init: float = 5.0,
        tau_final: float = 0.05,
        rng=None,
        log_every: int = 2000,
    ) -> Tuple[np.ndarray, float, List[Tuple[int, float, int]]]:
        """Simulated Annealing com Metropolis-Hastings.

        Retorna (best_x, best_energy, trace), onde trace é lista de (step, energy, n_viol).
        """
        gen = _ensure_rng(rng)
        x = (np.asarray(x_init) > 0.5).astype(np.int8).copy()

        n_clauses = len(self._clause_idx)
        # Peso relativo maior para cláusulas unitárias (R5) no annealing para evitar
        # que o amostrador troque pistas por outro Sudoku válido distante.
        sa_weights = np.array(
            [5.0 if len(lits) == 1 else 1.0 for lits in self._clause_idx],
            dtype=float,
        )
        clause_viols = np.array(
            [self._clause_violated_bin(i, x) for i in range(n_clauses)],
            dtype=np.int8,
        )
        cur_viol = int(clause_viols.sum())
        cur_energy = self.lam * cur_viol

        best_x = x.copy()
        best_viol = cur_viol
        best_energy = cur_energy

        tau = float(tau_init)
        rho = (tau_final / tau_init) ** (1.0 / max(1, n_steps))
        trace: List[Tuple[int, float, int]] = [(0, round(cur_energy, 4), cur_viol)]

        var_to_clauses = self._var_to_clauses
        clause_idx = self._clause_idx
        lam = self.lam
        use_integers = hasattr(gen, "integers")

        for step in range(1, n_steps + 1):
            if cur_viol == 0:
                break

            j = int(gen.integers(0, 64)) if use_integers else int(gen.randint(0, 64))
            x[j] ^= 1

            delta_v = 0
            delta_sa = 0.0
            updates: List[Tuple[int, int]] = []
            for ci in var_to_clauses[j]:
                old_v = int(clause_viols[ci])
                # Avaliação inline para desempenho
                new_v = 1
                for idx0, sign in clause_idx[ci]:
                    if (sign == 1 and x[idx0] == 1) or (sign == -1 and x[idx0] == 0):
                        new_v = 0
                        break
                if new_v != old_v:
                    diff = new_v - old_v
                    delta_v += diff
                    delta_sa += diff * float(sa_weights[ci])
                    updates.append((ci, new_v))

            u = float(gen.random()) if use_integers else float(gen.rand())
            if delta_sa <= 0.0 or u < math.exp(-delta_sa / max(tau, 1e-12)):
                for ci, new_v in updates:
                    clause_viols[ci] = new_v
                cur_viol += delta_v
                cur_energy = lam * cur_viol
                if cur_viol < best_viol:
                    best_viol = cur_viol
                    best_energy = cur_energy
                    best_x = x.copy()
            else:
                x[j] ^= 1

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
        n_steps: int = 20_000,
        seed: int = 0,
        tau_init: float = 5.0,
        tau_final: float = 0.05,
        noise: float = 0.1,
    ) -> dict:
        """Executa SA com múltiplos restarts.

        Retorna dict com chaves obrigatórias do template:
        'x', 'board', 'energy', 'n_viol', 'trace'
        (além de 'iters', 'solved', 'violations_by_rule' e 'elapsed_time').
        """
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
            cand_viol = self.n_violations(cand_x)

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

        # Se o vetor bruto já tem 0 violações, ótimo; se não, checa projeção final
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


def sample_lbm_solutions(
    initial_board: Sequence[Sequence[int]],
    n_samples: int = 15,
    base_seed: int = 200,
    n_restarts: int = 3,
    n_steps: int = 20_000,
) -> List[List[List[int]]]:
    """Amostra múltiplas soluções válidas distintas, demonstrando o caráter generativo do LBM."""
    kb = build_kb(initial_board)
    lbm = LogicalBoltzmannMachine(kb, lam=10.0)
    unique_solutions: List[List[List[int]]] = []
    seen = set()
    for i in range(n_samples):
        res = lbm.solve(
            initial_board,
            n_restarts=n_restarts,
            n_steps=n_steps,
            seed=base_seed + i,
        )
        if res["n_viol"] == 0:
            key = tuple(v for row in res["board"] for v in row)
            if key not in seen:
                seen.add(key)
                unique_solutions.append(res["board"])
    return unique_solutions
