"""Experimentos do Trabalho 3 (CLI oficial do template + protocolo completo).

Uso oficial (template):
    python -m sudoku.experiments \
        --benchmark data/sample_boards.csv \
        --out results.csv \
        --methods ltn lbm ltn+maxsat lbm+maxsat \
        --timeout 120

Protocolo completo (30 instâncias + 10 inconsistentes + estabilidade 3 sementes + traces):
    python -m sudoku.experiments --full-protocol
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Sequence
import numpy as np
import pandas as pd

from .benchmarks import (
    export_benchmark_csv,
    generate_benchmark,
    generate_inconsistent_benchmark,
)
from .kb import build_kb, is_valid_solution
from .lbm_solver import LogicalBoltzmannMachine, sample_lbm_solutions
from .ltn_solver import solve as solve_ltn
from .maxsat_repair import repair

PRIMARY_SEED = 42
SEEDS_STABILITY = [42, 123, 999]

LTN_CFG = {
    "max_iter": 250,
    "lr": 0.05,
    "lambda_prefilled": 10.0,
    "check_every": 10,
    "log_every": 50,
}

LBM_CFG = {
    "n_restarts": 2,
    "n_steps": 12_000,
    "tau_init": 5.0,
    "tau_final": 0.05,
    "noise": 0.1,
}


def load_benchmark(path: Path) -> pd.DataFrame:
    """Carrega CSV com 16 inteiros + rótulo de dificuldade em um DataFrame."""
    path = Path(path)
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in csv.reader(f):
            if not raw:
                continue
            # Pula eventual linha de cabeçalho
            if not raw[0].strip().lstrip("-").isdigit():
                continue
            nums = [int(v.strip()) for v in raw[:16]]
            board = [nums[i * 4 : (i + 1) * 4] for i in range(4)]
            diff = raw[16].strip() if len(raw) > 16 else "unknown"
            rows.append({"board": board, "difficulty": diff})
    return pd.DataFrame(rows)


def _make_ltn_solver_fn(seed: int, ltn_cfg: Dict[str, Any]):
    state = {"call": 0}

    def _fn(b):
        s = seed + state["call"] * 97
        state["call"] += 1
        return solve_ltn(b, seed=s, **ltn_cfg)

    return _fn


def _make_lbm_solver_fn(seed: int, lbm_cfg: Dict[str, Any]):
    state = {"call": 0}

    def _fn(b):
        s = seed + state["call"] * 97
        state["call"] += 1
        lbm = LogicalBoltzmannMachine(build_kb(b), lam=10.0)
        return lbm.solve(b, seed=s, **lbm_cfg)

    return _fn


def run_one(
    board: Sequence[Sequence[int]],
    method: str,
    timeout: float = 120.0,
    seed: int = 0,
) -> dict:
    """Roda um método ('ltn'|'lbm'|'ltn+maxsat'|'lbm+maxsat', com heurística opcional).

    Retorna dict com chaves obrigatórias: method, solved, time, n_viol
    (além de iters e n_repairs).
    """
    del timeout  # Reservado para compatibilidade com CLI oficial
    t0 = time.perf_counter()

    if method == "ltn":
        res = solve_ltn(board, seed=seed, **LTN_CFG)
        return {
            "method": method,
            "solved": bool(res["converged"]),
            "time": round(time.perf_counter() - t0, 5),
            "n_viol": int(res["violations"]),
            "iters": int(res["iters"]),
            "n_repairs": 0,
        }

    if method == "lbm":
        lbm = LogicalBoltzmannMachine(build_kb(board), lam=10.0)
        res = lbm.solve(board, seed=seed, **LBM_CFG)
        return {
            "method": method,
            "solved": bool(res["n_viol"] == 0),
            "time": round(time.perf_counter() - t0, 5),
            "n_viol": int(res["n_viol"]),
            "iters": int(res["iters"]),
            "n_repairs": 0,
        }

    if method.startswith("ltn+maxsat"):
        heur = method.split(":", 1)[1] if ":" in method else "degree"
        res = repair(
            board,
            solver_fn=_make_ltn_solver_fn(seed, LTN_CFG),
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
            "time": round(time.perf_counter() - t0, 5),
            "n_viol": int(res["n_viol"]),
            "iters": int(res["total_iters"]),
            "n_repairs": int(res["n_repairs"]),
        }

    if method.startswith("lbm+maxsat"):
        heur = method.split(":", 1)[1] if ":" in method else "degree"
        res = repair(
            board,
            solver_fn=_make_lbm_solver_fn(seed, LBM_CFG),
            clauses=build_kb(board),
            heuristic=heur,
            max_iter=6,
            k_reset=1,
            seed=seed,
            verbose=False,
        )
        return {
            "method": method,
            "solved": bool(res["solved"]),
            "time": round(time.perf_counter() - t0, 5),
            "n_viol": int(res["n_viol"]),
            "iters": int(res["total_iters"]),
            "n_repairs": int(res["n_repairs"]),
        }

    raise ValueError(f"Método desconhecido: {method}")


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Agrupa por (method, difficulty) e calcula médias das métricas."""
    agg_cols = {col: "mean" for col in ("solved", "time", "n_viol", "iters", "n_repairs") if col in df.columns}
    summary = df.groupby(["method", "difficulty"], sort=True).agg(agg_cols).reset_index()
    return summary


def run_full_protocol(root: Path) -> Dict[str, Any]:
    """Executa o protocolo experimental completo exigido pelo enunciado e salva JSON + CSV."""
    benchmark = generate_benchmark(seed=2026)
    inconsistent = generate_inconsistent_benchmark(seed=2027)

    export_benchmark_csv(benchmark, root / "data" / "benchmark_30.csv")
    export_benchmark_csv(inconsistent, root / "data" / "inconsistent_10.csv")

    pairwise_records: List[Dict[str, Any]] = []
    stability_records: Dict[str, List[Dict[str, Any]]] = {"ltn": [], "lbm": []}
    ltn_error_rules = {"R1": 0, "R2": 0, "R3": 0, "R4": 0, "R5": 0}
    lbm_error_rules = {"R1": 0, "R2": 0, "R3": 0, "R4": 0, "R5": 0}
    concordance = {
        "both_solved": 0,
        "only_ltn": 0,
        "only_lbm": 0,
        "both_failed": 0,
        "both_valid_when_both_solved": 0,
    }

    csv_rows: List[Dict[str, Any]] = []

    for idx, inst in enumerate(benchmark):
        ltn_runs = []
        lbm_runs = []
        for s in SEEDS_STABILITY:
            r_ltn = solve_ltn(inst.board, seed=s, **LTN_CFG)
            lbm = LogicalBoltzmannMachine(build_kb(inst.board), lam=10.0)
            r_lbm = lbm.solve(inst.board, seed=s, **LBM_CFG)
            ltn_runs.append(r_ltn)
            lbm_runs.append(r_lbm)

            if not r_ltn["converged"]:
                for rule, cnt in r_ltn["violations_by_rule"].items():
                    ltn_error_rules[rule] += cnt
            if not r_lbm["solved"]:
                for rule, cnt in r_lbm["violations_by_rule"].items():
                    lbm_error_rules[rule] += cnt

        r_ltn0 = ltn_runs[0]
        r_lbm0 = lbm_runs[0]

        diff_cells = int(np.sum(np.asarray(r_ltn0["board"]) != np.asarray(r_lbm0["board"])))
        same_board = diff_cells == 0

        if r_ltn0["converged"] and r_lbm0["solved"]:
            concordance["both_solved"] += 1
            if is_valid_solution(r_ltn0["board"], inst.board) and is_valid_solution(
                r_lbm0["board"], inst.board
            ):
                concordance["both_valid_when_both_solved"] += 1
        elif r_ltn0["converged"] and not r_lbm0["solved"]:
            concordance["only_ltn"] += 1
        elif not r_ltn0["converged"] and r_lbm0["solved"]:
            concordance["only_lbm"] += 1
        else:
            concordance["both_failed"] += 1

        pairwise_records.append(
            {
                "instance_id": inst.instance_id,
                "difficulty": inst.difficulty,
                "num_clues": inst.num_clues,
                "unique_solution": inst.unique_solution,
                "same_board": same_board,
                "diff_cells": diff_cells,
                "ltn": {
                    "solved": r_ltn0["converged"],
                    "violations": r_ltn0["violations"],
                    "violations_by_rule": r_ltn0["violations_by_rule"],
                    "iterations": r_ltn0["iters"],
                    "elapsed_time": round(r_ltn0["elapsed_time"], 5),
                    "final_loss": round(r_ltn0["loss"], 5),
                    "final_sat": round(r_ltn0["sat"], 5),
                },
                "lbm": {
                    "solved": r_lbm0["solved"],
                    "violations": r_lbm0["n_viol"],
                    "violations_by_rule": r_lbm0["violations_by_rule"],
                    "iterations": r_lbm0["iters"],
                    "elapsed_time": round(r_lbm0["elapsed_time"], 5),
                    "final_energy": round(r_lbm0["energy"], 5),
                },
            }
        )

        csv_rows.append(
            {
                "board_idx": idx,
                "instance_id": inst.instance_id,
                "difficulty": inst.difficulty,
                "method": "ltn",
                "solved": r_ltn0["converged"],
                "time": round(r_ltn0["elapsed_time"], 5),
                "n_viol": r_ltn0["violations"],
                "iters": r_ltn0["iters"],
                "n_repairs": 0,
            }
        )
        csv_rows.append(
            {
                "board_idx": idx,
                "instance_id": inst.instance_id,
                "difficulty": inst.difficulty,
                "method": "lbm",
                "solved": r_lbm0["solved"],
                "time": round(r_lbm0["elapsed_time"], 5),
                "n_viol": r_lbm0["n_viol"],
                "iters": r_lbm0["iters"],
                "n_repairs": 0,
            }
        )

        for name, runs in (("ltn", ltn_runs), ("lbm", lbm_runs)):
            unique_boards = len(
                {tuple(v for row in r["board"] for v in row) for r in runs}
            )
            times = [r["elapsed_time"] for r in runs]
            viols = [r["violations"] if name == "ltn" else r["n_viol"] for r in runs]
            solved_flags = [r["converged"] if name == "ltn" else r["solved"] for r in runs]
            stability_records[name].append(
                {
                    "instance_id": inst.instance_id,
                    "difficulty": inst.difficulty,
                    "unique_boards": unique_boards,
                    "varied": unique_boards > 1,
                    "times": [round(t, 5) for t in times],
                    "violations": viols,
                    "time_var": float(np.var(times)),
                    "viol_var": float(np.var(viols)),
                    "solve_rate": float(np.mean([1.0 if f else 0.0 for f in solved_flags])),
                }
            )

    # MaxSAT com as 3 heurísticas no benchmark principal (30) e inconsistentes (10)
    maxsat_benchmark: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "lbm": {"degree": [], "random": [], "greedy": []},
        "ltn": {"degree": [], "random": [], "greedy": []},
    }
    maxsat_inconsistent: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "lbm": {"degree": [], "random": [], "greedy": []},
        "ltn": {"degree": [], "random": [], "greedy": []},
    }

    for heuristic in ("degree", "random", "greedy"):
        for idx, inst in enumerate(benchmark):
            # LBM + MaxSAT (reaproveita 1ª tentativa se já resolveu com seed 42)
            if pairwise_records[idx]["lbm"]["solved"]:
                r0 = pairwise_records[idx]["lbm"]
                rec_lbm = {
                    "instance_id": inst.instance_id,
                    "difficulty": inst.difficulty,
                    "solved": True,
                    "violations": 0,
                    "num_repairs": 0,
                    "total_iterations": r0["iterations"],
                    "elapsed_time": r0["elapsed_time"],
                }
            else:
                res_lbm = repair(
                    inst.board,
                    solver_fn=_make_lbm_solver_fn(PRIMARY_SEED, LBM_CFG),
                    clauses=build_kb(inst.board),
                    heuristic=heuristic,
                    max_iter=6,
                    k_reset=1,
                    seed=PRIMARY_SEED,
                    verbose=False,
                )
                rec_lbm = {
                    "instance_id": inst.instance_id,
                    "difficulty": inst.difficulty,
                    "solved": res_lbm["solved"],
                    "violations": res_lbm["n_viol"],
                    "num_repairs": res_lbm["n_repairs"],
                    "total_iterations": res_lbm["total_iters"],
                    "elapsed_time": round(res_lbm["elapsed_time"], 5),
                }
            maxsat_benchmark["lbm"][heuristic].append(rec_lbm)

            # LTN + MaxSAT (reaproveita 1ª tentativa se já resolveu com seed 42)
            if pairwise_records[idx]["ltn"]["solved"]:
                r0 = pairwise_records[idx]["ltn"]
                rec_ltn = {
                    "instance_id": inst.instance_id,
                    "difficulty": inst.difficulty,
                    "solved": True,
                    "violations": 0,
                    "num_repairs": 0,
                    "total_iterations": r0["iterations"],
                    "elapsed_time": r0["elapsed_time"],
                }
            else:
                res_ltn = repair(
                    inst.board,
                    solver_fn=_make_ltn_solver_fn(PRIMARY_SEED, LTN_CFG),
                    clauses=build_kb(inst.board),
                    heuristic=heuristic,
                    max_iter=4,
                    k_reset=1,
                    seed=PRIMARY_SEED,
                    verbose=False,
                )
                rec_ltn = {
                    "instance_id": inst.instance_id,
                    "difficulty": inst.difficulty,
                    "solved": res_ltn["solved"],
                    "violations": res_ltn["n_viol"],
                    "num_repairs": res_ltn["n_repairs"],
                    "total_iterations": res_ltn["total_iters"],
                    "elapsed_time": round(res_ltn["elapsed_time"], 5),
                }
            maxsat_benchmark["ltn"][heuristic].append(rec_ltn)

            if heuristic == "degree":
                csv_rows.append(
                    {
                        "board_idx": idx,
                        "instance_id": inst.instance_id,
                        "difficulty": inst.difficulty,
                        "method": "lbm+maxsat",
                        "solved": rec_lbm["solved"],
                        "time": rec_lbm["elapsed_time"],
                        "n_viol": rec_lbm["violations"],
                        "iters": rec_lbm["total_iterations"],
                        "n_repairs": rec_lbm["num_repairs"],
                    }
                )
                csv_rows.append(
                    {
                        "board_idx": idx,
                        "instance_id": inst.instance_id,
                        "difficulty": inst.difficulty,
                        "method": "ltn+maxsat",
                        "solved": rec_ltn["solved"],
                        "time": rec_ltn["elapsed_time"],
                        "n_viol": rec_ltn["violations"],
                        "iters": rec_ltn["total_iterations"],
                        "n_repairs": rec_ltn["num_repairs"],
                    }
                )

        # 10 instâncias inconsistentes
        for inst in inconsistent:
            res_lbm = repair(
                inst.board,
                solver_fn=_make_lbm_solver_fn(PRIMARY_SEED, LBM_CFG),
                clauses=build_kb(inst.board),
                heuristic=heuristic,
                max_iter=6,
                k_reset=1,
                seed=PRIMARY_SEED,
                verbose=False,
            )
            maxsat_inconsistent["lbm"][heuristic].append(
                {
                    "instance_id": inst.instance_id,
                    "solved": res_lbm["solved"],
                    "violations": res_lbm["n_viol"],
                    "num_repairs": res_lbm["n_repairs"],
                    "total_iterations": res_lbm["total_iters"],
                    "elapsed_time": round(res_lbm["elapsed_time"], 5),
                }
            )

            res_ltn = repair(
                inst.board,
                solver_fn=_make_ltn_solver_fn(PRIMARY_SEED, LTN_CFG),
                clauses=build_kb(inst.board),
                heuristic=heuristic,
                max_iter=4,
                k_reset=1,
                seed=PRIMARY_SEED,
                verbose=False,
            )
            maxsat_inconsistent["ltn"][heuristic].append(
                {
                    "instance_id": inst.instance_id,
                    "solved": res_ltn["solved"],
                    "violations": res_ltn["n_viol"],
                    "num_repairs": res_ltn["n_repairs"],
                    "total_iterations": res_ltn["total_iters"],
                    "elapsed_time": round(res_ltn["elapsed_time"], 5),
                }
            )

    # Demonstração generativa do LBM a partir de tabuleiro 100% VAZIO (Q10 do ANALISE.md)
    empty_board = [[0, 0, 0, 0] for _ in range(4)]
    gen_empty = sample_lbm_solutions(
        empty_board, n_samples=15, base_seed=200, n_restarts=2, n_steps=15_000
    )

    # Captura de 3 traces completos para docs/ANALISE.md (Seção 4)
    case1 = repair(
        inconsistent[0].board,
        solver_fn=_make_lbm_solver_fn(PRIMARY_SEED, LBM_CFG),
        clauses=build_kb(inconsistent[0].board),
        heuristic="degree",
        max_iter=6,
        k_reset=1,
        seed=PRIMARY_SEED,
        verbose=False,
    )
    case2 = repair(
        inconsistent[1].board,
        solver_fn=_make_ltn_solver_fn(PRIMARY_SEED, LTN_CFG),
        clauses=build_kb(inconsistent[1].board),
        heuristic="greedy",
        max_iter=4,
        k_reset=1,
        seed=PRIMARY_SEED,
        verbose=False,
    )
    hard_failed_idx = next(
        (
            i
            for i, r in enumerate(pairwise_records)
            if r["difficulty"] == "hard" and not r["ltn"]["solved"]
        ),
        None,
    )
    if hard_failed_idx is not None:
        c3_label = f"Tabuleiro difícil ({benchmark[hard_failed_idx].instance_id}) com LTN + MaxSAT (degree)"
        c3_board = benchmark[hard_failed_idx].board
        c3_solver = "ltn"
        c3_heur = "degree"
        case3 = repair(
            c3_board,
            solver_fn=_make_ltn_solver_fn(PRIMARY_SEED, LTN_CFG),
            clauses=build_kb(c3_board),
            heuristic="degree",
            max_iter=4,
            k_reset=1,
            seed=PRIMARY_SEED,
            verbose=False,
        )
    else:
        c3_label = f"Tabuleiro inconsistente ({inconsistent[2].instance_id}) com LBM + MaxSAT (random)"
        c3_board = inconsistent[2].board
        c3_solver = "lbm"
        c3_heur = "random"
        case3 = repair(
            c3_board,
            solver_fn=_make_lbm_solver_fn(PRIMARY_SEED, LBM_CFG),
            clauses=build_kb(c3_board),
            heuristic="random",
            max_iter=6,
            k_reset=1,
            seed=PRIMARY_SEED,
            verbose=False,
        )

    def _serialize_case(label: str, solver_name: str, heur_name: str, init_board, res):
        return {
            "label": label,
            "solver": solver_name,
            "heuristic": heur_name,
            "initial_board": init_board,
            "relaxed_board": res["relaxed_board"],
            "solution": res["board"],
            "solved": res["solved"],
            "num_repairs": res["n_repairs"],
            "elapsed_time": round(res["elapsed_time"], 5),
            "history": [
                {
                    "iter": step["iter"],
                    "n_viol": step["n_viol"],
                    "violations_by_rule": step["violations_by_rule"],
                    "reset_cells": [list(c) for c in step["reset_cells"]],
                    "old_values": step["old_values"],
                    "solver_iters": step["solver_iters"],
                    "solver_time": step["solver_time"],
                    "solver_trace": [
                        list(pt) if isinstance(pt, tuple) else pt
                        for pt in step["solver_trace"]
                    ],
                }
                for step in res["history"]
            ],
        }

    summary = _build_summary(
        pairwise_records,
        stability_records,
        concordance,
        ltn_error_rules,
        lbm_error_rules,
        maxsat_benchmark,
        maxsat_inconsistent,
    )

    payload = {
        "config": {
            "primary_seed": PRIMARY_SEED,
            "stability_seeds": SEEDS_STABILITY,
            "ltn": LTN_CFG,
            "lbm": LBM_CFG,
        },
        "summary": summary,
        "pairwise": pairwise_records,
        "stability": stability_records,
        "maxsat_benchmark": maxsat_benchmark,
        "maxsat_inconsistent": maxsat_inconsistent,
        "generative_demo": {
            "initial_board": empty_board,
            "n_samples_drawn": 15,
            "unique_valid_solutions": len(gen_empty),
            "sample_solutions": gen_empty[:4],
        },
        "traces": [
            _serialize_case(
                f"Tabuleiro inconsistente ({inconsistent[0].instance_id}) com LBM + MaxSAT (degree)",
                "lbm",
                "degree",
                inconsistent[0].board,
                case1,
            ),
            _serialize_case(
                f"Tabuleiro inconsistente ({inconsistent[1].instance_id}) com LTN + MaxSAT (greedy)",
                "ltn",
                "greedy",
                inconsistent[1].board,
                case2,
            ),
            _serialize_case(c3_label, c3_solver, c3_heur, c3_board, case3),
        ],
    }

    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "experiment_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame(csv_rows).to_csv(results_dir / "results.csv", index=False)
    return payload


def _build_summary(
    pairwise: List[Dict[str, Any]],
    stability: Dict[str, List[Dict[str, Any]]],
    concordance: Dict[str, int],
    ltn_error_rules: Dict[str, int],
    lbm_error_rules: Dict[str, int],
    maxsat_bench: Dict[str, Dict[str, List[Dict[str, Any]]]],
    maxsat_inc: Dict[str, Dict[str, List[Dict[str, Any]]]],
) -> Dict[str, Any]:
    by_diff: Dict[str, Dict[str, Any]] = {}
    for diff in ("easy", "medium", "hard"):
        rows = [r for r in pairwise if r["difficulty"] == diff]
        by_diff[diff] = {}
        for solver in ("ltn", "lbm"):
            by_diff[diff][solver] = {
                "solve_rate": round(float(np.mean([r[solver]["solved"] for r in rows])), 4),
                "solved_count": int(sum(1 for r in rows if r[solver]["solved"])),
                "avg_time": round(float(np.mean([r[solver]["elapsed_time"] for r in rows])), 5),
                "avg_iterations": round(float(np.mean([r[solver]["iterations"] for r in rows])), 2),
                "avg_violations": round(float(np.mean([r[solver]["violations"] for r in rows])), 3),
            }
            # Também agrega MaxSAT (degree) por dificuldade para Tabelas 2.1-2.3 do ANALISE.md
            ms_rows = [r for r in maxsat_bench[solver]["degree"] if r["difficulty"] == diff]
            by_diff[diff][f"{solver}_maxsat_degree"] = {
                "solve_rate": round(float(np.mean([r["solved"] for r in ms_rows])), 4),
                "solved_count": int(sum(1 for r in ms_rows if r["solved"])),
                "avg_time": round(float(np.mean([r["elapsed_time"] for r in ms_rows])), 5),
                "avg_iterations": round(float(np.mean([r["total_iterations"] for r in ms_rows])), 2),
                "avg_violations": round(float(np.mean([r["violations"] for r in ms_rows])), 3),
                "avg_repairs": round(float(np.mean([r["num_repairs"] for r in ms_rows])), 3),
            }
        by_diff[diff]["exact_match_count"] = sum(1 for r in rows if r["same_board"])
        by_diff[diff]["avg_diff_cells"] = round(float(np.mean([r["diff_cells"] for r in rows])), 2)

    overall: Dict[str, Any] = {}
    for solver in ("ltn", "lbm"):
        all_times_stab = [t for rec in stability[solver] for t in rec["times"]]
        all_viols_stab = [v for rec in stability[solver] for v in rec["violations"]]
        overall[solver] = {
            "solve_rate": round(float(np.mean([r[solver]["solved"] for r in pairwise])), 4),
            "avg_time": round(float(np.mean([r[solver]["elapsed_time"] for r in pairwise])), 5),
            "avg_iterations": round(float(np.mean([r[solver]["iterations"] for r in pairwise])), 2),
            "avg_violations": round(float(np.mean([r[solver]["violations"] for r in pairwise])), 3),
            "stability_varied_instances": sum(1 for rec in stability[solver] if rec["varied"]),
            "stability_mean_time_var": round(float(np.mean([rec["time_var"] for rec in stability[solver]])), 6),
            "stability_global_time_var": round(float(np.var(all_times_stab)), 6),
            "stability_mean_viol_var": round(float(np.mean([rec["viol_var"] for rec in stability[solver]])), 4),
            "stability_global_viol_var": round(float(np.var(all_viols_stab)), 4),
        }

    def _agg_maxsat(store: Dict[str, Dict[str, List[Dict[str, Any]]]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for solver in ("lbm", "ltn"):
            out[solver] = {}
            for h in ("degree", "random", "greedy"):
                rows = store[solver][h]
                out[solver][h] = {
                    "solve_rate": round(float(np.mean([r["solved"] for r in rows])), 4),
                    "avg_time": round(float(np.mean([r["elapsed_time"] for r in rows])), 5),
                    "avg_iterations": round(float(np.mean([r["total_iterations"] for r in rows])), 2),
                    "avg_violations": round(float(np.mean([r["violations"] for r in rows])), 3),
                    "avg_repairs": round(float(np.mean([r["num_repairs"] for r in rows])), 3),
                }
        return out

    return {
        "by_difficulty": by_diff,
        "overall": overall,
        "concordance": concordance,
        "error_rules": {"ltn": ltn_error_rules, "lbm": lbm_error_rules},
        "maxsat_benchmark": _agg_maxsat(maxsat_bench),
        "maxsat_inconsistent": _agg_maxsat(maxsat_inc),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Experimentos do Trabalho 3 — Sudoku 4x4")
    ap.add_argument("--benchmark", type=Path, help="Caminho para o CSV de tabuleiros")
    ap.add_argument("--out", type=Path, help="Caminho para salvar o CSV de resultados")
    ap.add_argument(
        "--methods",
        nargs="+",
        default=["ltn", "lbm", "ltn+maxsat", "lbm+maxsat"],
    )
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--full-protocol",
        action="store_true",
        help="Executa o protocolo completo (30 instâncias + 10 inconsistentes + estabilidade + traces)",
    )
    args = ap.parse_args()

    if args.full_protocol:
        root = Path(__file__).resolve().parent.parent
        data = run_full_protocol(root)
        print("Protocolo completo salvo em results/experiment_results.json e results/results.csv")
        print(json.dumps(data["summary"], indent=2, ensure_ascii=False))
        return

    if args.benchmark is None or args.out is None:
        ap.error("--benchmark e --out são obrigatórios (ou use --full-protocol).")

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
    print("\n=== Resumo ===")
    print(summarize(df).to_string(index=False))


if __name__ == "__main__":
    main()
