"""Experimentos do bônus Sudoku 9x9 (CLI compatível com o template principal).

Uso:
    python -m sudoku_9x9.experiments \
        --benchmark sudoku_9x9/sample_boards_9x9.csv \
        --out results/results_9x9.csv \
        --methods ltn lbm ltn+maxsat lbm+maxsat \
        --timeout 120
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence
import numpy as np
import pandas as pd

from .kb import N, build_kb
from .lbm_solver import LogicalBoltzmannMachine
from .ltn_solver import solve as solve_ltn
from .maxsat_repair import repair

LTN_9X9_CFG = {
    "max_iter": 500,
    "lr": 0.08,
    "lambda_prefilled": 10.0,
    "p_forall": 6.0,
    "check_every": 20,
    "log_every": 100,
}

LBM_9X9_CFG = {
    "n_restarts": 3,
    "n_steps": 150_000,
    "tau_init": 2.0,
    "tau_final": 0.05,
    "noise": 0.02,
}


def generate_sample_boards_csv(path: Path, seed: int = 2026) -> None:
    """Gera 6 tabuleiros 9x9 reprodutíveis (2 easy, 2 medium, 1 hard, 1 inconsistent)."""
    base_sols = [
        [
            [5, 3, 4, 6, 7, 8, 9, 1, 2],
            [6, 7, 2, 1, 9, 5, 3, 4, 8],
            [1, 9, 8, 3, 4, 2, 5, 6, 7],
            [8, 5, 9, 7, 6, 1, 4, 2, 3],
            [4, 2, 6, 8, 5, 3, 7, 9, 1],
            [7, 1, 3, 9, 2, 4, 8, 5, 6],
            [9, 6, 1, 5, 3, 7, 2, 8, 4],
            [2, 8, 7, 4, 1, 9, 6, 3, 5],
            [3, 4, 5, 2, 8, 6, 1, 7, 9],
        ],
        [
            [4, 3, 5, 2, 6, 9, 7, 8, 1],
            [6, 8, 2, 5, 7, 1, 4, 9, 3],
            [1, 9, 7, 8, 3, 4, 5, 6, 2],
            [8, 2, 6, 1, 9, 5, 3, 4, 7],
            [3, 7, 4, 6, 8, 2, 9, 1, 5],
            [9, 5, 1, 7, 4, 3, 6, 2, 8],
            [5, 1, 9, 3, 2, 6, 8, 7, 4],
            [2, 4, 8, 9, 5, 7, 1, 3, 6],
            [7, 6, 3, 4, 1, 8, 2, 5, 9],
        ],
    ]
    rng = np.random.default_rng(seed)
    specs = [
        (base_sols[0], 23, "easy", False),        # 58 clues
        (base_sols[1], 23, "easy", False),        # 58 clues
        (base_sols[0], 33, "medium", False),      # 48 clues
        (base_sols[1], 33, "medium", False),      # 48 clues
        (base_sols[0], 43, "hard", False),        # 38 clues
        (base_sols[0], 20, "inconsistent", True), # 61 clues + 1 conflito explícito
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for sol, n_remove, diff, corrupt in specs:
            board = [row[:] for row in sol]
            for idx in rng.choice(81, size=n_remove, replace=False):
                board[int(idx) // N][int(idx) % N] = 0
            if corrupt:
                # Garante conflito explícito na linha 0 entre duas pistas
                filled_r0 = [c for c in range(N) if board[0][c] != 0]
                if len(filled_r0) >= 2:
                    board[0][filled_r0[0]] = board[0][filled_r0[1]]
                else:
                    board[0][0] = 3
                    board[0][1] = 3
            flat = [int(v) for row in board for v in row]
            writer.writerow(flat + [diff])


def load_benchmark(path: Path) -> pd.DataFrame:
    """Carrega CSV com 81 inteiros + rótulo de dificuldade."""
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in csv.reader(f):
            if not raw or not raw[0].strip().lstrip("-").isdigit():
                continue
            nums = [int(v.strip()) for v in raw[:81]]
            board = [nums[i * N : (i + 1) * N] for i in range(N)]
            diff = raw[81].strip() if len(raw) > 81 else "unknown"
            rows.append({"board": board, "difficulty": diff})
    return pd.DataFrame(rows)


def _make_ltn_fn(seed: int):
    state = {"call": 0}

    def _fn(b):
        s = seed + state["call"] * 97
        state["call"] += 1
        return solve_ltn(b, seed=s, **LTN_9X9_CFG)

    return _fn


def _make_lbm_fn(seed: int):
    state = {"call": 0}

    def _fn(b):
        s = seed + state["call"] * 97
        state["call"] += 1
        lbm = LogicalBoltzmannMachine(build_kb(b), lam=10.0)
        return lbm.solve(b, seed=s, **LBM_9X9_CFG)

    return _fn


def run_one(
    board: Sequence[Sequence[int]],
    method: str,
    timeout: float = 120.0,
    seed: int = 42,
) -> dict:
    """Executa um método sobre um tabuleiro 9x9."""
    del timeout
    t0 = time.perf_counter()

    if method == "ltn":
        res = solve_ltn(board, seed=seed, **LTN_9X9_CFG)
        return {
            "method": method,
            "solved": bool(res["converged"]),
            "time": round(time.perf_counter() - t0, 4),
            "n_viol": int(res["violations"]),
            "iters": int(res["iters"]),
            "n_repairs": 0,
        }

    if method == "lbm":
        lbm = LogicalBoltzmannMachine(build_kb(board), lam=10.0)
        res = lbm.solve(board, seed=seed, **LBM_9X9_CFG)
        return {
            "method": method,
            "solved": bool(res["n_viol"] == 0),
            "time": round(time.perf_counter() - t0, 4),
            "n_viol": int(res["n_viol"]),
            "iters": int(res["iters"]),
            "n_repairs": 0,
        }

    if method.startswith("ltn+maxsat"):
        heur = method.split(":", 1)[1] if ":" in method else "degree"
        res = repair(
            board,
            solver_fn=_make_ltn_fn(seed),
            clauses=build_kb(board),
            heuristic=heur,
            max_iter=4,
            k_reset=1,
            seed=seed,
            verbose=False,
        )
        return {
            "method": method,
            "solved": bool(res["solved"]),
            "time": round(time.perf_counter() - t0, 4),
            "n_viol": int(res["n_viol"]),
            "iters": int(res["total_iters"]),
            "n_repairs": int(res["n_repairs"]),
        }

    if method.startswith("lbm+maxsat"):
        heur = method.split(":", 1)[1] if ":" in method else "degree"
        res = repair(
            board,
            solver_fn=_make_lbm_fn(seed),
            clauses=build_kb(board),
            heuristic=heur,
            max_iter=4,
            k_reset=1,
            seed=seed,
            verbose=False,
        )
        return {
            "method": method,
            "solved": bool(res["solved"]),
            "time": round(time.perf_counter() - t0, 4),
            "n_viol": int(res["n_viol"]),
            "iters": int(res["total_iters"]),
            "n_repairs": int(res["n_repairs"]),
        }

    raise ValueError(f"Método desconhecido: {method}")


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    agg_cols = {
        col: "mean"
        for col in ("solved", "time", "n_viol", "iters", "n_repairs")
        if col in df.columns
    }
    return df.groupby(["method", "difficulty"], sort=True).agg(agg_cols).reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description="Experimentos Bônus — Sudoku 9x9")
    ap.add_argument(
        "--benchmark",
        type=Path,
        default=Path(__file__).resolve().parent / "sample_boards_9x9.csv",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "results_9x9.csv",
    )
    ap.add_argument(
        "--methods",
        nargs="+",
        default=["ltn", "lbm", "ltn+maxsat", "lbm+maxsat"],
    )
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.benchmark.exists():
        generate_sample_boards_csv(args.benchmark)

    bench = load_benchmark(args.benchmark)
    rows = []
    for i, row in bench.iterrows():
        for m in args.methods:
            r = run_one(row["board"], m, timeout=args.timeout, seed=args.seed)
            r["difficulty"] = row["difficulty"]
            r["board_idx"] = int(i)
            rows.append(r)

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print("\n=== Resumo 9x9 ===")
    print(summarize(df).to_string(index=False))


if __name__ == "__main__":
    main()
