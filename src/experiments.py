"""Executor completo do protocolo experimental (Etapa 5).

Executa:
1. Comparação direta LTN x LBM com mesma semente (seed=42) nas 30 instâncias.
2. Análise de estabilidade com 3 sementes distintas ([42, 123, 999]).
3. Comparação das 3 heurísticas MaxSAT (degree, random, greedy) sobre
   o benchmark principal (LBM e LTN) e sobre as 10 instâncias inconsistentes.
4. Demonstração do caráter generativo do LBM em tabuleiro subdeterminado.
5. Captura de 3 casos completos de rastro de resolução (trace) para docs/ANALISE.md.

Salva todos os resultados em results/experiment_results.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

from src.benchmarks import generate_benchmark, generate_inconsistent_benchmark
from src.kb import is_valid_solution
from src.lbm_solver import sample_lbm_solutions, solve_lbm
from src.ltn_solver import solve_ltn
from src.maxsat_repair import solve_with_maxsat


SEEDS_STABILITY = [42, 123, 999]
PRIMARY_SEED = 42

LTN_CFG = {
    "max_epochs": 250,
    "lr": 0.05,
    "lambda_prefilled": 5.0,
    "p_forall": 4,
    "check_every": 10,
    "log_every": 50,
}

LBM_CFG = {
    "max_steps": 6000,
    "t_init": 2.5,
    "t_min": 0.08,
    "lam": 1.0,
    "prefilled_weight": 5.0,
    "reheat_every": 2000,
    "log_every": 1000,
}


def run_all_experiments(output_path: Path) -> Dict[str, Any]:
    """Executa todo o protocolo experimental e persiste em JSON."""
    benchmark = generate_benchmark(seed=2026)
    inconsistent = generate_inconsistent_benchmark(seed=2027)

    # 1. Comparação direta LTN x LBM (seed=42) + Estabilidade (3 sementes)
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

    for inst in benchmark:
        ltn_runs = []
        lbm_runs = []
        for s in SEEDS_STABILITY:
            r_ltn = solve_ltn(inst.board, seed=s, **LTN_CFG)
            r_lbm = solve_lbm(inst.board, seed=s, **LBM_CFG)
            ltn_runs.append(r_ltn)
            lbm_runs.append(r_lbm)

            if not r_ltn.solved:
                for rule, cnt in r_ltn.violations_by_rule.items():
                    ltn_error_rules[rule] += cnt
            if not r_lbm.solved:
                for rule, cnt in r_lbm.violations_by_rule.items():
                    lbm_error_rules[rule] += cnt

        # Registro principal (PRIMARY_SEED = 42, índice 0)
        r_ltn0 = ltn_runs[0]
        r_lbm0 = lbm_runs[0]

        diff_cells = int(np.sum(r_ltn0.board != r_lbm0.board))
        same_board = diff_cells == 0

        if r_ltn0.solved and r_lbm0.solved:
            concordance["both_solved"] += 1
            if is_valid_solution(r_ltn0.board, inst.board) and is_valid_solution(
                r_lbm0.board, inst.board
            ):
                concordance["both_valid_when_both_solved"] += 1
        elif r_ltn0.solved and not r_lbm0.solved:
            concordance["only_ltn"] += 1
        elif not r_ltn0.solved and r_lbm0.solved:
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
                    "solved": r_ltn0.solved,
                    "violations": r_ltn0.violations,
                    "violations_by_rule": r_ltn0.violations_by_rule,
                    "iterations": r_ltn0.iterations,
                    "elapsed_time": round(r_ltn0.elapsed_time, 5),
                    "final_loss": round(r_ltn0.final_loss, 5),
                    "final_sat": round(r_ltn0.final_sat, 5),
                },
                "lbm": {
                    "solved": r_lbm0.solved,
                    "violations": r_lbm0.violations,
                    "violations_by_rule": r_lbm0.violations_by_rule,
                    "iterations": r_lbm0.iterations,
                    "elapsed_time": round(r_lbm0.elapsed_time, 5),
                    "final_energy": round(r_lbm0.final_energy, 5),
                },
            }
        )

        # Estabilidade por instância (3 sementes)
        for name, runs in (("ltn", ltn_runs), ("lbm", lbm_runs)):
            unique_boards = len({tuple(r.board.flatten().tolist()) for r in runs})
            times = [r.elapsed_time for r in runs]
            viols = [r.violations for r in runs]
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
                    "solve_rate": float(np.mean([1.0 if r.solved else 0.0 for r in runs])),
                }
            )

    # 2. MaxSAT com as 3 heurísticas no benchmark principal (LBM + LTN) e inconsistentes
    maxsat_benchmark: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "lbm": {"degree": [], "random": [], "greedy": []},
        "ltn": {"degree": [], "random": [], "greedy": []},
    }
    maxsat_inconsistent: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "lbm": {"degree": [], "random": [], "greedy": []},
        "ltn": {"degree": [], "random": [], "greedy": []},
    }

    for heuristic in ("degree", "random", "greedy"):
        # Benchmark principal com LBM
        for inst in benchmark:
            res = solve_with_maxsat(
                inst.board,
                solver="lbm",
                heuristic=heuristic,
                seed=PRIMARY_SEED,
                max_iter=6,
                solver_kwargs=LBM_CFG,
            )
            maxsat_benchmark["lbm"][heuristic].append(
                {
                    "instance_id": inst.instance_id,
                    "difficulty": inst.difficulty,
                    "solved": res.solved,
                    "violations": res.violations,
                    "num_repairs": res.num_repairs,
                    "total_iterations": res.total_iterations,
                    "elapsed_time": round(res.elapsed_time, 5),
                }
            )

        # Benchmark principal com LTN (reaproveita resultado sem reparo se já resolveu na 1ª)
        for idx, inst in enumerate(benchmark):
            if pairwise_records[idx]["ltn"]["solved"]:
                r0 = pairwise_records[idx]["ltn"]
                maxsat_benchmark["ltn"][heuristic].append(
                    {
                        "instance_id": inst.instance_id,
                        "difficulty": inst.difficulty,
                        "solved": True,
                        "violations": 0,
                        "num_repairs": 0,
                        "total_iterations": r0["iterations"],
                        "elapsed_time": r0["elapsed_time"],
                    }
                )
            else:
                res = solve_with_maxsat(
                    inst.board,
                    solver="ltn",
                    heuristic=heuristic,
                    seed=PRIMARY_SEED,
                    max_iter=4,
                    solver_kwargs=LTN_CFG,
                )
                maxsat_benchmark["ltn"][heuristic].append(
                    {
                        "instance_id": inst.instance_id,
                        "difficulty": inst.difficulty,
                        "solved": res.solved,
                        "violations": res.violations,
                        "num_repairs": res.num_repairs,
                        "total_iterations": res.total_iterations,
                        "elapsed_time": round(res.elapsed_time, 5),
                    }
                )

        # Benchmark inconsistente (10 instâncias com conflito explícito em R5)
        for inst in inconsistent:
            res_lbm = solve_with_maxsat(
                inst.board,
                solver="lbm",
                heuristic=heuristic,
                seed=PRIMARY_SEED,
                max_iter=6,
                solver_kwargs=LBM_CFG,
            )
            maxsat_inconsistent["lbm"][heuristic].append(
                {
                    "instance_id": inst.instance_id,
                    "solved": res_lbm.solved,
                    "violations": res_lbm.violations,
                    "num_repairs": res_lbm.num_repairs,
                    "total_iterations": res_lbm.total_iterations,
                    "elapsed_time": round(res_lbm.elapsed_time, 5),
                }
            )

            res_ltn = solve_with_maxsat(
                inst.board,
                solver="ltn",
                heuristic=heuristic,
                seed=PRIMARY_SEED,
                max_iter=4,
                solver_kwargs=LTN_CFG,
            )
            maxsat_inconsistent["ltn"][heuristic].append(
                {
                    "instance_id": inst.instance_id,
                    "solved": res_ltn.solved,
                    "violations": res_ltn.violations,
                    "num_repairs": res_ltn.num_repairs,
                    "total_iterations": res_ltn.total_iterations,
                    "elapsed_time": round(res_ltn.elapsed_time, 5),
                }
            )

    # 3. Demonstração generativa do LBM (múltiplas soluções válidas para tabuleiro subdeterminado)
    gen_board = np.array(
        [
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]
    )
    gen_solutions = sample_lbm_solutions(gen_board, n_samples=15, base_seed=200, max_steps=6000)

    # 4. Captura de 3 casos completos de rastro de resolução para ANALISE.md
    # Caso 1: Tabuleiro inconsistente reparado com LBM + MaxSAT (degree)
    case1 = solve_with_maxsat(
        inconsistent[0].board,
        solver="lbm",
        heuristic="degree",
        seed=42,
        max_iter=6,
        solver_kwargs=LBM_CFG,
    )
    # Caso 2: Tabuleiro inconsistente reparado com LTN + MaxSAT (greedy)
    case2 = solve_with_maxsat(
        inconsistent[1].board,
        solver="ltn",
        heuristic="greedy",
        seed=42,
        max_iter=4,
        solver_kwargs=LTN_CFG,
    )
    # Caso 3: Tabuleiro difícil com LTN + MaxSAT (degree) ou inconsistente com random
    hard_failed_idx = next(
        (i for i, r in enumerate(pairwise_records) if r["difficulty"] == "dificil" and not r["ltn"]["solved"]),
        None,
    )
    if hard_failed_idx is not None:
        case3_label = f"Tabuleiro difícil ({benchmark[hard_failed_idx].instance_id}) com LTN + MaxSAT (degree)"
        case3_board = benchmark[hard_failed_idx].board
        case3 = solve_with_maxsat(
            case3_board,
            solver="ltn",
            heuristic="degree",
            seed=42,
            max_iter=4,
            solver_kwargs=LTN_CFG,
        )
    else:
        case3_label = f"Tabuleiro inconsistente ({inconsistent[2].instance_id}) com LBM + MaxSAT (random)"
        case3_board = inconsistent[2].board
        case3 = solve_with_maxsat(
            case3_board,
            solver="lbm",
            heuristic="random",
            seed=42,
            max_iter=6,
            solver_kwargs=LBM_CFG,
        )

    def _serialize_case(label: str, res) -> Dict[str, Any]:
        return {
            "label": label,
            "solver": res.solver,
            "heuristic": res.heuristic,
            "initial_board": res.initial_board.tolist(),
            "relaxed_board": res.relaxed_board.tolist(),
            "solution": res.solution.tolist(),
            "solved": res.solved,
            "num_repairs": res.num_repairs,
            "reset_cells": [list(c) for c in res.reset_cells],
            "elapsed_time": round(res.elapsed_time, 5),
            "repair_trace": [
                {
                    "iteration": step.iteration,
                    "violations": step.violations,
                    "violations_by_rule": step.violations_by_rule,
                    "reset_cell": list(step.reset_cell) if step.reset_cell else None,
                    "old_value": step.old_value,
                    "solver_iterations": step.solver_iterations,
                    "solver_time": round(step.solver_time, 5),
                    "solver_trace": step.solver_trace,
                }
                for step in res.repair_trace
            ],
        }

    # Resumos agregados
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
            "initial_board": gen_board.tolist(),
            "n_samples_drawn": 15,
            "unique_valid_solutions": len(gen_solutions),
            "sample_solutions": [s.tolist() for s in gen_solutions[:4]],
        },
        "traces": [
            _serialize_case(
                f"Tabuleiro inconsistente ({inconsistent[0].instance_id}) com LBM + MaxSAT (degree)",
                case1,
            ),
            _serialize_case(
                f"Tabuleiro inconsistente ({inconsistent[1].instance_id}) com LTN + MaxSAT (greedy)",
                case2,
            ),
            _serialize_case(case3_label, case3),
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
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
    for diff in ("facil", "medio", "dificil"):
        rows = [r for r in pairwise if r["difficulty"] == diff]
        by_diff[diff] = {}
        for solver in ("ltn", "lbm"):
            by_diff[diff][solver] = {
                "solve_rate": round(float(np.mean([r[solver]["solved"] for r in rows])), 4),
                "avg_time": round(float(np.mean([r[solver]["elapsed_time"] for r in rows])), 5),
                "avg_iterations": round(float(np.mean([r[solver]["iterations"] for r in rows])), 2),
                "avg_violations": round(float(np.mean([r[solver]["violations"] for r in rows])), 3),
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


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "results" / "experiment_results.json"
    data = run_all_experiments(out)
    print("Experimentos concluídos e salvos em:", out)
    print(json.dumps(data["summary"], indent=2, ensure_ascii=False))
