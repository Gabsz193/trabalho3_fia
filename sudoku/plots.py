"""Gera os gráficos para o relatório SBC a partir de results/experiment_results.json."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_plots(results_path: Path, out_dir: Path) -> None:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    color_ltn = "#1f5a99"
    color_lbm = "#d95f02"

    # Figura 1: Taxa de solução (%) e Tempo médio (s) por dificuldade (LTN vs. LBM)
    diffs = ["easy", "medium", "hard"]
    diff_labels = ["Fácil", "Médio", "Difícil"]
    by_diff = data["summary"]["by_difficulty"]

    ltn_rates = [by_diff[d]["ltn"]["solve_rate"] * 100.0 for d in diffs]
    lbm_rates = [by_diff[d]["lbm"]["solve_rate"] * 100.0 for d in diffs]
    ltn_times = [by_diff[d]["ltn"]["avg_time"] for d in diffs]
    lbm_times = [by_diff[d]["lbm"]["avg_time"] for d in diffs]

    x = np.arange(len(diffs))
    w = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax1.bar(x - w / 2, ltn_rates, w, label="LTN", color=color_ltn)
    ax1.bar(x + w / 2, lbm_rates, w, label="LBM", color=color_lbm)
    ax1.set_title("Taxa de Solução por Dificuldade")
    ax1.set_xlabel("Dificuldade")
    ax1.set_ylabel("Taxa de solução (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(diff_labels)
    ax1.set_ylim(0, 112)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, loc="upper right")

    ax2.bar(x - w / 2, ltn_times, w, label="LTN", color=color_ltn)
    ax2.bar(x + w / 2, lbm_times, w, label="LBM", color=color_lbm)
    ax2.set_title("Tempo Médio por Dificuldade")
    ax2.set_xlabel("Dificuldade")
    ax2.set_ylabel("Tempo médio (s)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(diff_labels)
    ax2.set_yscale("log")
    ax2.set_ylim(0.01, 4.0)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, loc="upper right", ncol=2)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_desempenho_dificuldade.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_desempenho_dificuldade.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figura 2: Padrão de erro por regra (R1-R5) nas falhas de LTN vs. LBM
    rules = ["R1", "R2", "R3", "R4", "R5"]
    err = data["summary"]["error_rules"]
    ltn_err = [err["ltn"][r] for r in rules]
    lbm_err = [err["lbm"][r] for r in rules]
    xr = np.arange(len(rules))

    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    ax.bar(xr - w / 2, ltn_err, w, label="LTN", color=color_ltn)
    ax.bar(xr + w / 2, lbm_err, w, label="LBM", color=color_lbm)
    ax.set_title("Violações por Regra nas Execuções sem Convergência")
    ax.set_xlabel("Regra da Base de Conhecimento")
    ax.set_ylabel("Total de cláusulas violadas")
    ax.set_xticks(xr)
    ax.set_xticklabels(rules)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "fig_padrao_erros.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_padrao_erros.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figura 3: Comparação das 3 heurísticas MaxSAT (reparos médios)
    heuristics = ["degree", "random", "greedy"]
    h_labels = ["Degree", "Random", "Greedy"]
    ms_bench = data["summary"]["maxsat_benchmark"]
    ms_inc = data["summary"]["maxsat_inconsistent"]

    xh = np.arange(len(heuristics))
    w3 = 0.26

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax1.bar(
        xh - w3 / 2,
        [ms_bench["ltn"][h]["avg_repairs"] for h in heuristics],
        w3,
        label="LTN + MaxSAT",
        color=color_ltn,
    )
    ax1.bar(
        xh + w3 / 2,
        [ms_bench["lbm"][h]["avg_repairs"] for h in heuristics],
        w3,
        label="LBM + MaxSAT",
        color=color_lbm,
    )
    ax1.set_title("Reparos Médios — Benchmark (30)")
    ax1.set_xlabel("Heurística MaxSAT")
    ax1.set_ylabel("Número médio de reparos")
    ax1.set_xticks(xh)
    ax1.set_xticklabels(h_labels)
    ax1.set_ylim(0, max(1.0, max(ms_bench["ltn"][h]["avg_repairs"] for h in heuristics) + 0.35))
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, loc="upper right")

    ax2.bar(
        xh - w3 / 2,
        [ms_inc["ltn"][h]["avg_repairs"] for h in heuristics],
        w3,
        label="LTN + MaxSAT",
        color=color_ltn,
    )
    ax2.bar(
        xh + w3 / 2,
        [ms_inc["lbm"][h]["avg_repairs"] for h in heuristics],
        w3,
        label="LBM + MaxSAT",
        color=color_lbm,
    )
    ax2.set_title("Reparos Médios — Inconsistentes (10)")
    ax2.set_xlabel("Heurística MaxSAT")
    ax2.set_ylabel("Número médio de reparos")
    ax2.set_xticks(xh)
    ax2.set_xticklabels(h_labels)
    ax2.set_ylim(0, max(2.2, max(ms_inc["lbm"][h]["avg_repairs"] for h in heuristics) + 0.5))
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "fig_maxsat_reparos.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_maxsat_reparos.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    generate_plots(
        root / "results" / "experiment_results.json",
        root / "relatorio" / "figs",
    )
    print("Gráficos gerados em:", root / "relatorio" / "figs")
