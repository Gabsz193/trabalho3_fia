"""Gerador determinístico de benchmarks de Sudoku 4x4 no formato CSV do template.

Gera:
- data/benchmark_30.csv: 10 easy (10 pistas), 10 medium (7 pistas), 10 hard (4 pistas).
- data/inconsistent_10.csv: 10 instâncias inconsistentes (conflito explícito em R5).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class BenchmarkInstance:
    """Uma instância do benchmark de Sudoku 4x4."""

    instance_id: str
    difficulty: str  # "easy", "medium", "hard" ou "inconsistent"
    board: List[List[int]]
    reference_solution: List[List[int]]
    num_clues: int
    unique_solution: bool


def _all_valid_4x4_solutions() -> List[np.ndarray]:
    """Enumera todas as 288 soluções válidas do Sudoku 4x4 via backtracking."""
    solutions: List[np.ndarray] = []
    grid = np.zeros((4, 4), dtype=int)

    def can_place(r: int, c: int, val: int) -> bool:
        if val in grid[r, :] or val in grid[:, c]:
            return False
        br, bc = (r // 2) * 2, (c // 2) * 2
        return val not in grid[br : br + 2, bc : bc + 2]

    def backtrack(pos: int) -> None:
        if pos == 16:
            solutions.append(grid.copy())
            return
        r, c = divmod(pos, 4)
        for val in range(1, 5):
            if can_place(r, c, val):
                grid[r, c] = val
                backtrack(pos + 1)
                grid[r, c] = 0

    backtrack(0)
    return solutions


def _is_partial_consistent(grid: np.ndarray) -> bool:
    for r in range(4):
        vals = [int(v) for v in grid[r, :] if v != 0]
        if len(vals) != len(set(vals)):
            return False
    for c in range(4):
        vals = [int(v) for v in grid[:, c] if v != 0]
        if len(vals) != len(set(vals)):
            return False
    for br in (0, 2):
        for bc in (0, 2):
            vals = [int(v) for v in grid[br : br + 2, bc : bc + 2].flatten() if v != 0]
            if len(vals) != len(set(vals)):
                return False
    return True


def count_solutions(board: Sequence[Sequence[int]], limit: int = 2) -> int:
    """Conta quantas soluções válidas um tabuleiro 4x4 possui (até `limit`)."""
    grid = np.asarray(board, dtype=int).copy()
    if not _is_partial_consistent(grid):
        return 0
    found = 0

    def can_place(r: int, c: int, val: int) -> bool:
        if val in grid[r, :] or val in grid[:, c]:
            return False
        br, bc = (r // 2) * 2, (c // 2) * 2
        return val not in grid[br : br + 2, bc : bc + 2]

    def backtrack(pos: int) -> None:
        nonlocal found
        if found >= limit:
            return
        while pos < 16 and grid[pos // 4, pos % 4] != 0:
            pos += 1
        if pos == 16:
            found += 1
            return
        r, c = divmod(pos, 4)
        for val in range(1, 5):
            if can_place(r, c, val):
                grid[r, c] = val
                backtrack(pos + 1)
                grid[r, c] = 0

    backtrack(0)
    return found


def _make_puzzle(
    solution: np.ndarray,
    target_clues: int,
    rng: np.random.Generator,
    require_unique: bool,
) -> Tuple[np.ndarray, bool]:
    for _ in range(200):
        indices = rng.permutation(16)
        board = solution.copy()
        for idx in indices[target_clues:]:
            r, c = divmod(int(idx), 4)
            board[r, c] = 0
        n_sol = count_solutions(board, limit=2)
        if not require_unique or n_sol == 1:
            return board, (n_sol == 1)
    board = solution.copy()
    for idx in range(16 - target_clues):
        board[idx // 4, idx % 4] = 0
    return board, (count_solutions(board, limit=2) == 1)


def generate_benchmark(seed: int = 2026) -> List[BenchmarkInstance]:
    """Gera o benchmark de 30 instâncias (10 easy, 10 medium, 10 hard)."""
    rng = np.random.default_rng(seed)
    all_sols = _all_valid_4x4_solutions()
    chosen_idx = rng.choice(len(all_sols), size=30, replace=False)

    specs = [
        ("easy", "facil", 10, True, 0),
        ("medium", "medio", 7, True, 10),
        ("hard", "dificil", 4, False, 20),
    ]
    instances: List[BenchmarkInstance] = []
    for diff_en, diff_pt, n_clues, req_unique, offset in specs:
        for i in range(10):
            sol = all_sols[int(chosen_idx[offset + i])]
            board, is_unique = _make_puzzle(sol, n_clues, rng, require_unique=req_unique)
            instances.append(
                BenchmarkInstance(
                    instance_id=f"{diff_pt}_{i + 1:02d}",
                    difficulty=diff_en,
                    board=board.tolist(),
                    reference_solution=sol.tolist(),
                    num_clues=int(np.count_nonzero(board)),
                    unique_solution=is_unique,
                )
            )
    return instances


def generate_inconsistent_benchmark(seed: int = 2027) -> List[BenchmarkInstance]:
    """Gera 10 tabuleiros inconsistentes (com 1 pista conflitante em R5)."""
    base = [inst for inst in generate_benchmark(seed=2026) if inst.difficulty == "medium"]
    inconsistent: List[BenchmarkInstance] = []
    for i, inst in enumerate(base):
        board = np.asarray(inst.board, dtype=int).copy()
        filled = [(r, c) for r in range(4) for c in range(4) if board[r, c] != 0]
        corrupted = False
        for r, c in filled:
            other_vals = [
                int(board[r, cc]) for cc in range(4) if cc != c and board[r, cc] != 0
            ] + [
                int(board[rr, c]) for rr in range(4) if rr != r and board[rr, c] != 0
            ]
            other_vals = [v for v in other_vals if v != int(board[r, c])]
            if other_vals:
                board[r, c] = other_vals[0]
                corrupted = True
                break
        if not corrupted:
            r0, c0 = filled[0]
            val = int(board[r0, c0])
            for cc in range(4):
                if cc != c0 and board[r0, cc] == 0:
                    board[r0, cc] = val
                    break
        inconsistent.append(
            BenchmarkInstance(
                instance_id=f"inconsistente_{i + 1:02d}",
                difficulty="inconsistent",
                board=board.tolist(),
                reference_solution=inst.reference_solution,
                num_clues=int(np.count_nonzero(board)),
                unique_solution=False,
            )
        )
    return inconsistent


def export_benchmark_csv(instances: Sequence[BenchmarkInstance], path: Path) -> None:
    """Exporta instâncias no formato CSV oficial (16 inteiros + rótulo de dificuldade)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for inst in instances:
            flat = [int(v) for row in inst.board for v in row]
            writer.writerow(flat + [inst.difficulty])


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    bench = generate_benchmark(seed=2026)
    inc = generate_inconsistent_benchmark(seed=2027)
    export_benchmark_csv(bench, root / "data" / "benchmark_30.csv")
    export_benchmark_csv(inc, root / "data" / "inconsistent_10.csv")
    print(f"Exportados {len(bench)} tabuleiros em data/benchmark_30.csv e {len(inc)} em data/inconsistent_10.csv.")
