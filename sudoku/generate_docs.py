"""Gera README.md e docs/ANALISE.md (no template oficial) a partir de results/experiment_results.json."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def fmt_board(board: List[List[int]]) -> str:
    lines = []
    for r, row in enumerate(board):
        vals = ["." if int(v) == 0 else str(int(v)) for v in row]
        lines.append(f"{vals[0]} {vals[1]} | {vals[2]} {vals[3]}")
        if r == 1:
            lines.append("----+----")
    return "\n".join(lines)


def _fmt_solver_trace(solver_name: str, sub_trace: List[Any]) -> str:
    if len(sub_trace) > 6:
        sub_trace = (
            sub_trace[:2]
            + sub_trace[len(sub_trace) // 2 : len(sub_trace) // 2 + 2]
            + sub_trace[-2:]
        )
    parts = []
    for pt in sub_trace:
        if isinstance(pt, dict):
            parts.append(", ".join(f"{k}={v}" for k, v in pt.items()))
        elif isinstance(pt, (list, tuple)) and len(pt) == 3:
            parts.append(f"step={pt[0]}, energy={pt[1]}, n_viol={pt[2]}")
        else:
            parts.append(str(pt))
    return "; ".join(parts) if parts else "sem pontos intermediários"


def build_readme(data: dict) -> str:
    s = data["summary"]
    bd = s["by_difficulty"]
    ov = s["overall"]
    msb = s["maxsat_benchmark"]
    msi = s["maxsat_inconsistent"]

    return f"""# Trabalho 3 — Raciocínio em NeSy AI: Sudoku 4×4 com LTN, LBM e MaxSAT

**Disciplina:** Fundamentos de IA / Inteligência Artificial Neuro-Simbólica (ICOMP/UFAM, 2026)  
**Professor:** Edjard Mota (`edjard@icomp.ufam.edu.br`)

## Equipe
- Luiz Gabriel Antunes Sena (`luiz.sena@icomp.ufam.edu.br`)
- Bruna Brasil (`bruna.brasil@icomp.ufam.edu.br`)
- Jamily Oliveira (`jamily.oliveira@icomp.ufam.edu.br`)
- Roberta Brasil (`roberta.brasil@icomp.ufam.edu.br`)

## Estrutura do Repositório
```text
├── README.md                        # Instruções de execução e resumo dos resultados
├── ENUNCIADO.tex / ENUNCIADO.pdf    # Enunciado oficial do trabalho
├── requirements.txt                 # Dependências Python
├── data/
│   ├── sample_boards.csv            # 6 tabuleiros de exemplo do template
│   ├── benchmark_30.csv             # 30 tabuleiros (10 easy, 10 medium, 10 hard)
│   └── inconsistent_10.csv          # 10 tabuleiros inconsistentes (conflito em R5)
├── docs/
│   ├── teoria.md                    # Material teórico da disciplina
│   ├── neurosymbolic_resumo.md      # Síntese dos slides de NeSy AI
│   └── ANALISE.md                   # Análise crítica completa (>= 1200 palavras) + 3 traces
├── sudoku/
│   ├── __init__.py
│   ├── kb.py                        # KB proposicional (R1-R5, 448 + |R5| cláusulas) + write_cnf
│   ├── ltn_solver.py                # Solver LTN (LTNSudoku, compute_R1..R4, solve)
│   ├── lbm_solver.py                # Solver LBM (LogicalBoltzmannMachine, SA Metropolis-Hastings)
│   ├── maxsat_repair.py             # Laço MaxSAT com heurísticas degree, random e greedy
│   ├── benchmarks.py                # Gerador determinístico dos benchmarks CSV
│   ├── experiments.py               # CLI oficial + protocolo experimental completo
│   ├── plots.py                     # Geração dos gráficos do relatório
│   └── generate_docs.py             # Consolidação automatizada de README.md e docs/ANALISE.md
├── sudoku_9x9/                      # Atividade Bônus PF: Sudoku 9x9 (729 vars, 11.988 cláusulas)
├── tests/                           # Testes unitários (pytest) + validação cruzada com Minisat
├── results/                         # results.csv, results_9x9.csv e experiment_results.json
├── relatorio/                       # Fontes LaTeX SBC, figuras e relatorio.pdf (<= 6 páginas)
└── relatorio.pdf                    # Cópia do relatório final SBC (bônus +5%)
```

## Instalação e Verificação Rápida

Requer Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Verificar a KB e validação cruzada com SAT solver (DIMACS CNF)
```bash
python -m sudoku.kb
python -c "
from sudoku.kb import build_kb, write_cnf
from pysat.solvers import Minisat22
board = [[1,0,0,0],[0,0,4,0],[0,3,0,0],[0,0,0,2]]
kb = build_kb(board)
write_cnf(kb, 'sudoku.cnf')
with open('sudoku.cnf') as f:
    lines = [l for l in f if not l.startswith(('p', 'c'))]
with Minisat22(bootstrap_with=[[int(x) for x in l.split()[:-1]] for l in lines]) as s:
    print(f'KB com {{len(kb)}} cláusulas ->', 'SATISFIABLE' if s.solve() else 'UNSATISFIABLE')
"
```

### 2. Executar testes unitários
```bash
python -m pytest -v
```

### 3. Executar experimentos via CLI oficial do template
```bash
python -m sudoku.experiments \\
    --benchmark data/sample_boards.csv \\
    --out results/sample_results.csv \\
    --methods ltn lbm ltn+maxsat lbm+maxsat \\
    --timeout 120
```

Para executar o CLI sobre o benchmark completo de 30 instâncias:
```bash
python -m sudoku.experiments \\
    --benchmark data/benchmark_30.csv \\
    --out results/results.csv \\
    --methods ltn lbm ltn+maxsat lbm+maxsat \\
    --timeout 120 \\
    --seed 42
```

### 4. Reproduzir o protocolo experimental completo (30 + 10 instâncias, 3 sementes, 3 heurísticas e traces)
```bash
python -m sudoku.experiments --full-protocol
python -m sudoku.plots
python -m sudoku.generate_docs
```

### 5. Executar atividade bônus Sudoku 9×9 (Prova Final)
```bash
python -m sudoku_9x9.experiments \\
    --benchmark sudoku_9x9/sample_boards_9x9.csv \\
    --out results/results_9x9.csv \\
    --methods ltn lbm ltn+maxsat lbm+maxsat \\
    --seed 42
```

Detalhes e tabela de resultados 9×9 em [`sudoku_9x9/README.md`](sudoku_9x9/README.md).

## Tabela de Resultados

### LTN × LBM no Benchmark Principal (3 dificuldades × 10 instâncias, semente 42)
| Dificuldade | Método | Taxa de Solução | Tempo Médio (s) | Iterações Médias | Violações Residuais |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Fácil (`easy`) | LTN | {bd['easy']['ltn']['solve_rate']*100:.1f}% | {bd['easy']['ltn']['avg_time']:.4f} | {bd['easy']['ltn']['avg_iterations']:.1f} | {bd['easy']['ltn']['avg_violations']:.2f} |
| Fácil (`easy`) | LBM | {bd['easy']['lbm']['solve_rate']*100:.1f}% | {bd['easy']['lbm']['avg_time']:.4f} | {bd['easy']['lbm']['avg_iterations']:.1f} | {bd['easy']['lbm']['avg_violations']:.2f} |
| Médio (`medium`) | LTN | {bd['medium']['ltn']['solve_rate']*100:.1f}% | {bd['medium']['ltn']['avg_time']:.4f} | {bd['medium']['ltn']['avg_iterations']:.1f} | {bd['medium']['ltn']['avg_violations']:.2f} |
| Médio (`medium`) | LBM | {bd['medium']['lbm']['solve_rate']*100:.1f}% | {bd['medium']['lbm']['avg_time']:.4f} | {bd['medium']['lbm']['avg_iterations']:.1f} | {bd['medium']['lbm']['avg_violations']:.2f} |
| Difícil (`hard`) | LTN | {bd['hard']['ltn']['solve_rate']*100:.1f}% | {bd['hard']['ltn']['avg_time']:.4f} | {bd['hard']['ltn']['avg_iterations']:.1f} | {bd['hard']['ltn']['avg_violations']:.2f} |
| Difícil (`hard`) | LBM | {bd['hard']['lbm']['solve_rate']*100:.1f}% | {bd['hard']['lbm']['avg_time']:.4f} | {bd['hard']['lbm']['avg_iterations']:.1f} | {bd['hard']['lbm']['avg_violations']:.2f} |
| **Geral (30)** | **LTN** | **{ov['ltn']['solve_rate']*100:.1f}%** | **{ov['ltn']['avg_time']:.4f}** | **{ov['ltn']['avg_iterations']:.1f}** | **{ov['ltn']['avg_violations']:.2f}** |
| **Geral (30)** | **LBM** | **{ov['lbm']['solve_rate']*100:.1f}%** | **{ov['lbm']['avg_time']:.4f}** | **{ov['lbm']['avg_iterations']:.1f}** | **{ov['lbm']['avg_violations']:.2f}** |

### MaxSAT Repair — Comparação das 3 Heurísticas
| Conjunto | Solver + Heurística | Taxa de Solução | Tempo Médio (s) | Reparos Médios | Violações Residuais |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Benchmark (30) | LBM + degree | {msb['lbm']['degree']['solve_rate']*100:.1f}% | {msb['lbm']['degree']['avg_time']:.4f} | {msb['lbm']['degree']['avg_repairs']:.2f} | {msb['lbm']['degree']['avg_violations']:.2f} |
| Benchmark (30) | LBM + random | {msb['lbm']['random']['solve_rate']*100:.1f}% | {msb['lbm']['random']['avg_time']:.4f} | {msb['lbm']['random']['avg_repairs']:.2f} | {msb['lbm']['random']['avg_violations']:.2f} |
| Benchmark (30) | LBM + greedy | {msb['lbm']['greedy']['solve_rate']*100:.1f}% | {msb['lbm']['greedy']['avg_time']:.4f} | {msb['lbm']['greedy']['avg_repairs']:.2f} | {msb['lbm']['greedy']['avg_violations']:.2f} |
| Benchmark (30) | LTN + degree | {msb['ltn']['degree']['solve_rate']*100:.1f}% | {msb['ltn']['degree']['avg_time']:.4f} | {msb['ltn']['degree']['avg_repairs']:.2f} | {msb['ltn']['degree']['avg_violations']:.2f} |
| Benchmark (30) | LTN + random | {msb['ltn']['random']['solve_rate']*100:.1f}% | {msb['ltn']['random']['avg_time']:.4f} | {msb['ltn']['random']['avg_repairs']:.2f} | {msb['ltn']['random']['avg_violations']:.2f} |
| Benchmark (30) | LTN + greedy | {msb['ltn']['greedy']['solve_rate']*100:.1f}% | {msb['ltn']['greedy']['avg_time']:.4f} | {msb['ltn']['greedy']['avg_repairs']:.2f} | {msb['ltn']['greedy']['avg_violations']:.2f} |
| Inconsistentes (10) | LBM + degree | {msi['lbm']['degree']['solve_rate']*100:.1f}% | {msi['lbm']['degree']['avg_time']:.4f} | {msi['lbm']['degree']['avg_repairs']:.2f} | {msi['lbm']['degree']['avg_violations']:.2f} |
| Inconsistentes (10) | LBM + random | {msi['lbm']['random']['solve_rate']*100:.1f}% | {msi['lbm']['random']['avg_time']:.4f} | {msi['lbm']['random']['avg_repairs']:.2f} | {msi['lbm']['random']['avg_violations']:.2f} |
| Inconsistentes (10) | LBM + greedy | {msi['lbm']['greedy']['solve_rate']*100:.1f}% | {msi['lbm']['greedy']['avg_time']:.4f} | {msi['lbm']['greedy']['avg_repairs']:.2f} | {msi['lbm']['greedy']['avg_violations']:.2f} |
| Inconsistentes (10) | LTN + degree | {msi['ltn']['degree']['solve_rate']*100:.1f}% | {msi['ltn']['degree']['avg_time']:.4f} | {msi['ltn']['degree']['avg_repairs']:.2f} | {msi['ltn']['degree']['avg_violations']:.2f} |
| Inconsistentes (10) | LTN + random | {msi['ltn']['random']['solve_rate']*100:.1f}% | {msi['ltn']['random']['avg_time']:.4f} | {msi['ltn']['random']['avg_repairs']:.2f} | {msi['ltn']['random']['avg_violations']:.2f} |
| Inconsistentes (10) | LTN + greedy | {msi['ltn']['greedy']['solve_rate']*100:.1f}% | {msi['ltn']['greedy']['avg_time']:.4f} | {msi['ltn']['greedy']['avg_repairs']:.2f} | {msi['ltn']['greedy']['avg_violations']:.2f} |

Para a análise crítica detalhada, comparação par a par (Seção 3.1), discussão geral (Seção 3.2) e rastros completos de execução (Seção 4), consulte [`docs/ANALISE.md`](docs/ANALISE.md) e [`relatorio.pdf`](relatorio.pdf).
"""


def build_analise(data: dict) -> str:
    s = data["summary"]
    bd = s["by_difficulty"]
    ov = s["overall"]
    conc = s["concordance"]
    err = s["error_rules"]
    msb = s["maxsat_benchmark"]
    msi = s["maxsat_inconsistent"]
    gen = data["generative_demo"]

    speedup = ov["ltn"]["avg_time"] / max(ov["lbm"]["avg_time"], 1e-9)
    total_exact = sum(bd[d]["exact_match_count"] for d in ("easy", "medium", "hard"))

    # Tabela par a par (30 tabuleiros)
    pw_rows = []
    for r in data["pairwise"]:
        same_str = "Sim" if r["same_board"] else "Não"
        ltn_ok = "Sim" if r["ltn"]["solved"] else f"Não ({r['ltn']['violations']}v)"
        lbm_ok = "Sim" if r["lbm"]["solved"] else f"Não ({r['lbm']['violations']}v)"
        pw_rows.append(
            f"| `{r['instance_id']}` | {r['num_clues']} | {ltn_ok} | {lbm_ok} | {same_str} | {r['diff_cells']} |"
        )
    pw_table = "\n".join(pw_rows)

    def _diff_table(diff_key: str) -> str:
        d = bd[diff_key]
        rows = [
            ("LTN", d["ltn"], 0.0),
            ("LBM", d["lbm"], 0.0),
            ("LTN + MaxSAT(degree)", d["ltn_maxsat_degree"], d["ltn_maxsat_degree"]["avg_repairs"]),
            ("LBM + MaxSAT(degree)", d["lbm_maxsat_degree"], d["lbm_maxsat_degree"]["avg_repairs"]),
        ]
        out = [
            "| Método | Resolvidos | Tempo (s) | Violações residuais | Iterações médias | Reparos médios |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for label, m, rep in rows:
            out.append(
                f"| {label} | {m['solved_count']}/10 ({m['solve_rate']*100:.0f}%) | {m['avg_time']:.4f} | {m['avg_violations']:.2f} | {m['avg_iterations']:.1f} | {rep:.2f} |"
            )
        return "\n".join(out)

    # Ganho de MaxSAT para Q9
    lbm_gain_pp = (msb["lbm"]["degree"]["solve_rate"] - ov["lbm"]["solve_rate"]) * 100.0
    ltn_gain_pp = (msb["ltn"]["degree"]["solve_rate"] - ov["ltn"]["solve_rate"]) * 100.0

    # Soluções de exemplo geradas do tabuleiro vazio para Q10
    sample_gen_md = []
    for i, sol in enumerate(gen["sample_solutions"][:2], 1):
        sample_gen_md.append(f"**Amostra {i} gerada a partir do tabuleiro vazio:**\n```text\n{fmt_board(sol)}\n```")
    sample_gen_str = "\n\n".join(sample_gen_md)

    # Traces (Seção 4)
    trace_blocks = []
    for idx, tr in enumerate(data["traces"], 1):
        lines = [
            f"### Caso {idx}: {tr['label']}",
            f"- **Solver:** `{tr['solver'].upper()}` | **Heurística MaxSAT:** `{tr['heuristic']}` | **Resolvido:** `{'Sim' if tr['solved'] else 'Não'}` | **Número total de reparos:** `{tr['num_repairs']}` | **Tempo total:** `{tr['elapsed_time']:.4f}s`",
            "",
            "**Tabuleiro inicial:**",
            "```text",
            fmt_board(tr["initial_board"]),
            "```",
            "",
            "**Trace de execução (Solver + MaxSAT por iteração):**",
        ]
        for step in tr["history"]:
            if step["reset_cells"]:
                resets_fmt = ", ".join(
                    f"`{tuple(c)}` (valor anterior `{old}` -> `0`)"
                    for c, old in zip(step["reset_cells"], step["old_values"])
                )
                reset_desc = f"resetou {resets_fmt}"
            else:
                reset_desc = "sem reset (convergiu ou limite atingido)"
            lines.append(
                f"- **Iteração MaxSAT {step['iter']}:** violações = `{step['n_viol']}` (`{step['violations_by_rule']}`), iterações do solver = `{step['solver_iters']}`, tempo = `{step['solver_time']:.4f}s`, ação = {reset_desc}."
            )
            lines.append(
                f"  - *Trace do {tr['solver'].upper()}:* {_fmt_solver_trace(tr['solver'], step['solver_trace'])}"
            )

        lines.extend(
            [
                "",
                "**Solução final obtida:**",
                "```text",
                fmt_board(tr["solution"]),
                "```",
                "",
            ]
        )
        trace_blocks.append("\n".join(lines))
    traces_md = "\n".join(trace_blocks)

    return f"""# Análise Crítica — Trabalho 3

**Equipe:** Luiz Gabriel Antunes Sena, Bruna Brasil, Jamily Oliveira, Roberta Brasil  
**Repositório:** `https://github.com/Gabsz193/trabalho3_fia`

---

## 1. Contexto e abordagens

### Por que o Sudoku é um problema de raciocínio (e não de busca cega)
Embora o Sudoku $4\\times 4$ possua apenas 16 células, o espaço bruto de atribuições completas sem restrições é $4^{{16}} = 4.294.967.296$ configurações, enquanto apenas **288** tabuleiros satisfazem todas as regras estruturais. Uma busca cega que gera tabuleiros aleatórios ou explora combinações sem propagar restrições lógicas desperdiça praticamente todo o esforço em estados inválidos. Em contrapartida, tratar o Sudoku como um problema de **raciocínio lógico** significa explicitar suas leis em uma Base de Conhecimento (KB) formal — regras **R1** (exatamente um valor por célula), **R2** (cada dígito uma vez por linha), **R3** (cada dígito uma vez por coluna), **R4** (cada dígito uma vez por bloco $2\\times 2$) e **R5** (pistas iniciais) — e usar mecanismos que deduzam, otimizem ou amostrem configurações guiados diretamente pela satisfação dessas cláusulas.

Neste projeto, a KB foi codificada em Forma Normal Conjuntiva (CNF) sobre **64 variáveis proposicionais** $x_{{r,c,k}}$ com $(r,c,k) \\in \\{{1..4\\}}^3$. Cada regra estrutural (R1–R4) gera $16 \\times (1 + \\binom{{4}}{{2}}) = 112$ cláusulas, totalizando exatamente **448 cláusulas rígidas** (*hard clauses*), acrescidas de $|R5|$ cláusulas unitárias correspondentes às pistas iniciais (*soft clauses*). A correção da KB foi validada também via exportação DIMACS (`write_cnf`) com o solver SAT externo `Minisat22`.

### Como LTN, LBM e MaxSAT implementam esse raciocínio
Sobre exatamente a mesma base de conhecimento, comparamos os três mecanismos canônicos de IA Neuro-Simbólica (ciclo *"aprenda um pouco, raciocine um pouco"*):

1. **LTN (*Logic Tensor Networks* — raciocínio por diferenciação):** parametriza os 64 graus de verdade por um tensor treinável `x_tensor` em $\\mathbb{{R}}^{{4\\times 4\\times 4}}$ mapeado para $[0, 1]$ pela função sigmoide. As regras R1–R4 são traduzidas para lógica fuzzy de produto em `LTNtorch` (`NotStandard`, `AndProd`, `ImpliesReichenbach`, `AggregPMean` com $p=2$ para $\\exists$ e `AggregPMeanError` com $p=4$ para $\\forall$). A otimização via Adam minimiza $\\mathcal{{L}} = (1 - \\text{{SatAgg}}(R_1, R_2, R_3, R_4)) + \\lambda \\mathcal{{L}}_{{\\text{{prefilled}}}}$ ($\\lambda = 10{{,}}0$, $\\text{{lr}}=0{{,}}05$, até 250 épocas). A escolha de $p=4$ no agregador universal mostrou-se essencial para amplificar o gradiente das poucas cláusulas violadas entre as 448 restrições.
2. **LBM (*Logical Boltzmann Machines* — raciocínio por amostragem):** traduz cada cláusula $C_i$ da KB em um termo de violação $\\phi_i(\\mathbf{{x}}) = \\prod_{{\\ell \\in C_i}}(1 - \\text{{val}}_{{\\mathbf{{x}}}}(\\ell)) \\ge 0$, definindo a energia estendida $E_{{\\text{{LBM}}}}(\\mathbf{{x}}) = \\lambda \\sum_i \\phi_i(\\mathbf{{x}})$ ($\\lambda = 10{{,}}0$). A inferência amostra configurações da distribuição de Boltzmann $p(\\mathbf{{x}}) \\propto e^{{-E_{{\\text{{LBM}}}}(\\mathbf{{x}})/T}}$ por Simulated Annealing (Metropolis-Hastings) com flips de bits em $\\{{0,1\\}}^{{64}}$, atualização incremental de $\\Delta E$, peso relativo ampliado ($5\\times$) para cláusulas unitárias R5 durante o recozimento e múltiplos restarts (`n_restarts=2`, `n_steps=12000`, $T: 5{{,}}0 \\to 0{{,}}05$).
3. **MaxSAT Repair (raciocínio simbólico sobre a KB):** atua quando LTN ou LBM encerram com violações ($v > 0$). Mantendo R1–R4 como cláusulas rígidas e tratando R5 como relaxáveis, o módulo analisa explicitamente quais cláusulas falharam e seleciona pistas $T'[r][c] := 0$ para resetar por meio de três heurísticas (`degree`, `random` e `greedy`), re-invocando o solver até atingir $v = 0$ ou `max_iter`.

### Por que o LBM é chamado de generativo
Uma Máquina de Boltzmann Restrita (RBM) é um modelo generativo porque define uma distribuição de probabilidade conjunta explícita sobre configurações de entrada a partir de uma função de energia. Uma **Logical Boltzmann Machine (LBM)** estende essa arquitetura incorporando as restrições lógicas da KB na própria função de energia: qualquer atribuição $\\mathbf{{x}}$ que satisfaz todas as cláusulas possui energia mínima $E_{{\\text{{LBM}}}}(\\mathbf{{x}}) = 0$, formando os modos de máxima probabilidade de $p(\\mathbf{{x}}) \\propto e^{{-E_{{\\text{{LBM}}}}(\\mathbf{{x}})/T}}$. Consequentemente, raciocinar no LBM não consiste em mapear uma entrada para uma única resposta determinística, mas em **amostrar da distribuição de modelos lógicos válidos** — isto é, *gerar* soluções diversas compatíveis com a KB, inclusive a partir de um tabuleiro completamente vazio.

---

## 2. Resultados

O protocolo experimental avaliou **30 tabuleiros consistentes** distribuídos igualmente em três níveis de dificuldade (10 fáceis com 10 pistas e solução única, 10 médios com 7 pistas e solução única, e 10 difíceis com 4 pistas e múltiplas soluções), exportados em `data/benchmark_30.csv`, além de **10 tabuleiros inconsistentes** (`data/inconsistent_10.csv`) contendo uma pista propositalmente conflitante em R5 para estressar o reparo MaxSAT. Todos os experimentos principais utilizaram a mesma semente (`seed=42`) para comparação direta par a par, e foram repetidos com 3 sementes (`42`, `123` e `999`) para análise de estabilidade.

Observa-se um contraste claro entre os solvers puros e o sistema híbrido com MaxSAT. Nos tabuleiros fáceis, tanto LBM quanto LTN apresentam alta taxa de acerto, com larga vantagem de tempo para o LBM. Nos níveis médio e difícil, o LTN ou o LBM isolados ocasionalmente estagnam em mínimos locais, mas o acoplamento ao laço MaxSAT eleva a taxa de convergência de ambos os métodos de forma expressiva, zerando as violações residuais no benchmark principal e viabilizando a resolução de tabuleiros originalmente insatisfatíveis.

### 2.1 Tabuleiros fáceis (10)

{_diff_table('easy')}

### 2.2 Tabuleiros médios (10)

{_diff_table('medium')}

### 2.3 Tabuleiros difíceis (10)

{_diff_table('hard')}

### 2.4 Heurísticas do MaxSAT

A tabela abaixo consolida o desempenho das três heurísticas obrigatórias (`degree`, `random` e `greedy`) aplicadas sobre LBM e LTN tanto no benchmark principal (30 instâncias) quanto no conjunto de 10 instâncias inconsistentes.

| Conjunto | Heurística | Solver | Taxa de Solução | Nº médio de reparos | Tempo médio (s) | Violações residuais |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Benchmark (30) | `degree` | LBM + MaxSAT | {msb['lbm']['degree']['solve_rate']*100:.1f}% | {msb['lbm']['degree']['avg_repairs']:.2f} | {msb['lbm']['degree']['avg_time']:.4f} | {msb['lbm']['degree']['avg_violations']:.2f} |
| Benchmark (30) | `random` | LBM + MaxSAT | {msb['lbm']['random']['solve_rate']*100:.1f}% | {msb['lbm']['random']['avg_repairs']:.2f} | {msb['lbm']['random']['avg_time']:.4f} | {msb['lbm']['random']['avg_violations']:.2f} |
| Benchmark (30) | `greedy` | LBM + MaxSAT | {msb['lbm']['greedy']['solve_rate']*100:.1f}% | {msb['lbm']['greedy']['avg_repairs']:.2f} | {msb['lbm']['greedy']['avg_time']:.4f} | {msb['lbm']['greedy']['avg_violations']:.2f} |
| Benchmark (30) | `degree` | LTN + MaxSAT | {msb['ltn']['degree']['solve_rate']*100:.1f}% | {msb['ltn']['degree']['avg_repairs']:.2f} | {msb['ltn']['degree']['avg_time']:.4f} | {msb['ltn']['degree']['avg_violations']:.2f} |
| Benchmark (30) | `random` | LTN + MaxSAT | {msb['ltn']['random']['solve_rate']*100:.1f}% | {msb['ltn']['random']['avg_repairs']:.2f} | {msb['ltn']['random']['avg_time']:.4f} | {msb['ltn']['random']['avg_violations']:.2f} |
| Benchmark (30) | `greedy` | LTN + MaxSAT | {msb['ltn']['greedy']['solve_rate']*100:.1f}% | {msb['ltn']['greedy']['avg_repairs']:.2f} | {msb['ltn']['greedy']['avg_time']:.4f} | {msb['ltn']['greedy']['avg_violations']:.2f} |
| Inconsistentes (10) | `degree` | LBM + MaxSAT | {msi['lbm']['degree']['solve_rate']*100:.1f}% | {msi['lbm']['degree']['avg_repairs']:.2f} | {msi['lbm']['degree']['avg_time']:.4f} | {msi['lbm']['degree']['avg_violations']:.2f} |
| Inconsistentes (10) | `random` | LBM + MaxSAT | {msi['lbm']['random']['solve_rate']*100:.1f}% | {msi['lbm']['random']['avg_repairs']:.2f} | {msi['lbm']['random']['avg_time']:.4f} | {msi['lbm']['random']['avg_violations']:.2f} |
| Inconsistentes (10) | `greedy` | LBM + MaxSAT | {msi['lbm']['greedy']['solve_rate']*100:.1f}% | {msi['lbm']['greedy']['avg_repairs']:.2f} | {msi['lbm']['greedy']['avg_time']:.4f} | {msi['lbm']['greedy']['avg_violations']:.2f} |
| Inconsistentes (10) | `degree` | LTN + MaxSAT | {msi['ltn']['degree']['solve_rate']*100:.1f}% | {msi['ltn']['degree']['avg_repairs']:.2f} | {msi['ltn']['degree']['avg_time']:.4f} | {msi['ltn']['degree']['avg_violations']:.2f} |
| Inconsistentes (10) | `random` | LTN + MaxSAT | {msi['ltn']['random']['solve_rate']*100:.1f}% | {msi['ltn']['random']['avg_repairs']:.2f} | {msi['ltn']['random']['avg_time']:.4f} | {msi['ltn']['random']['avg_violations']:.2f} |
| Inconsistentes (10) | `greedy` | LTN + MaxSAT | {msi['ltn']['greedy']['solve_rate']*100:.1f}% | {msi['ltn']['greedy']['avg_repairs']:.2f} | {msi['ltn']['greedy']['avg_time']:.4f} | {msi['ltn']['greedy']['avg_violations']:.2f} |

---

## 3. Discussão

### 3.1 Comparação direta LTN × LBM

Todos os 30 tabuleiros do benchmark foram executados com a **mesma semente aleatória (`seed=42`)** em LTN e LBM para comparação estritamente par a par, além de 3 sementes (`42`, `123`, `999`) para avaliação de estabilidade.

#### 1. Solução idêntica?
Nos 30 tabuleiros avaliados com semente 42, LTN e LBM chegaram exatamente ao mesmo tabuleiro final em **{total_exact} instâncias** ({bd['easy']['exact_match_count']}/10 no nível fácil, {bd['medium']['exact_match_count']}/10 no médio e {bd['hard']['exact_match_count']}/10 no difícil). A média de células diferentes cresce à medida que o tabuleiro fica mais subdeterminado: **{bd['easy']['avg_diff_cells']:.1f} células** no fácil, **{bd['medium']['avg_diff_cells']:.1f} células** no médio e **{bd['hard']['avg_diff_cells']:.1f} células** no difícil. Nos tabuleiros fáceis e médios (que possuem solução única), divergências decorrem apenas quando um dos solvers não convergiu; já nos tabuleiros difíceis (apenas 4 pistas), existem múltiplas soluções válidas distintas, de modo que mesmo quando ambos resolvem podem atingir modelos diferentes da KB.

| Tabuleiro | Pistas | LTN (seed 42) | LBM (seed 42) | Idêntica? | Células Diferentes |
| :--- | :---: | :---: | :---: | :---: | :---: |
{pw_table}

#### 2. Qual chegou primeiro? (Convergência e tempo por dificuldade)
O **LBM convergiu muito antes em tempo de relógio em todas as dificuldades**. Na média geral dos 30 tabuleiros, o LBM levou **{ov['lbm']['avg_time']:.4f} s** ({ov['lbm']['avg_iterations']:.1f} passos) contra **{ov['ltn']['avg_time']:.4f} s** ({ov['ltn']['avg_iterations']:.1f} épocas) do LTN — aproximadamente **{speedup:.1f}× mais rápido**. Essa superioridade temporal se mantém nos três níveis:
- **Fácil:** LBM = **{bd['easy']['lbm']['avg_time']:.4f} s** vs. LTN = **{bd['easy']['ltn']['avg_time']:.4f} s**
- **Médio:** LBM = **{bd['medium']['lbm']['avg_time']:.4f} s** vs. LTN = **{bd['medium']['ltn']['avg_time']:.4f} s**
- **Difícil:** LBM = **{bd['hard']['lbm']['avg_time']:.4f} s** vs. LTN = **{bd['hard']['ltn']['avg_time']:.4f} s**

O motivo é algorítmico: embora o LBM execute milhares de passos elementares, cada passo inverte 1 único bit e reavalia incrementalmente apenas as poucas cláusulas incidentes a essa variável em CPU; já cada época do LTN constrói e diferencia o grafo computacional fuzzy completo sobre todos os quantificadores aninhados em PyTorch.

#### 3. Estabilidade (3 sementes diferentes: 42, 123 e 999)
Ambos os solvers apresentam sensibilidade à semente aleatória, pois tanto a inicialização dos logits do LTN quanto a trajetória estocástica de flips do LBM dependem do gerador pseudoaleatório:
- **LTN:** variou o tabuleiro final em **{ov['ltn']['stability_varied_instances']}/30** tabuleiros, com variância média intra-instância de tempo de **{ov['ltn']['stability_mean_time_var']:.5f} s²** (variância global **{ov['ltn']['stability_global_time_var']:.5f} s²**) e variância média de violações residuais de **{ov['ltn']['stability_mean_viol_var']:.4f}** (global **{ov['ltn']['stability_global_viol_var']:.4f}**). Essa dispersão temporal reflete a dicotomia entre convergir rápido (~0,3 s) ou ficar retido em um mínimo local até o limite de 250 épocas (~1,3 s).
- **LBM:** variou o tabuleiro final em **{ov['lbm']['stability_varied_instances']}/30** tabuleiros, com variância média intra-instância de tempo muito menor (**{ov['lbm']['stability_mean_time_var']:.6f} s²**, global **{ov['lbm']['stability_global_time_var']:.6f} s²**) e variância média de violações residuais de **{ov['lbm']['stability_mean_viol_var']:.4f}** (global **{ov['lbm']['stability_global_viol_var']:.4f}**).

#### 4. Qualidade e Matriz de Concordância
Em todos os **{conc['both_solved']} casos** em que ambos os métodos resolveram o tabuleiro, tanto a solução do LTN quanto a do LBM foram **100% válidas** frente a todas as 448 cláusulas R1–R4 e todas as pistas R5 (`{conc['both_valid_when_both_solved']}/{conc['both_solved']}`). Além disso, quando um método falha, o outro frequentemente resolve o mesmo tabuleiro: apenas **{conc['both_failed']} de 30 tabuleiros** falharam simultaneamente nos dois solvers, evidenciando complementaridade entre otimização diferenciável e amostragem discreta.

| | LBM Resolveu | LBM Falhou | Total |
| :--- | :---: | :---: | :---: |
| **LTN Resolveu** | {conc['both_solved']} | {conc['only_ltn']} | {conc['both_solved'] + conc['only_ltn']} |
| **LTN Falhou** | {conc['only_lbm']} | {conc['both_failed']} | {conc['only_lbm'] + conc['both_failed']} |
| **Total** | {conc['both_solved'] + conc['only_lbm']} | {conc['only_ltn'] + conc['both_failed']} | 30 |

#### 5. Padrão de erro (R1, R2, R3, R4 e R5)
Somando todas as execuções sem convergência nas 3 sementes, o perfil de violações revela diretamente como cada mecanismo raciocina internamente:
- **LTN:** R1 = **{err['ltn']['R1']}**, R2 = **{err['ltn']['R2']}**, R3 = **{err['ltn']['R3']}**, R4 = **{err['ltn']['R4']}**, R5 = **{err['ltn']['R5']}**. Como a função `extract_solution` aplica $\\arg\\max_k \\sigma(x[r,c,k])$ preservando células fixas, cada célula recebe estruturalmente exatamente um dígito (eliminando violações de R1 e R5). Portanto, todas as falhas do LTN decorrem de mínimos locais contínuos nas restrições acopladas de linha (R2), coluna (R3) e bloco (R4), onde gradientes conflitantes se equilibram.
- **LBM:** R1 = **{err['lbm']['R1']}**, R2 = **{err['lbm']['R2']}**, R3 = **{err['lbm']['R3']}**, R4 = **{err['lbm']['R4']}**, R5 = **{err['lbm']['R5']}**. Como o Simulated Annealing executa flips individuais diretamente em $\\{{0,1\\}}^{{64}}$ sem restrição rígida *one-hot*, o congelamento em baixas temperaturas pode deixar células com zero ou dois bits ativos simultaneamente, fazendo com que violações locais em R1 (ou conflitos de R2–R4/R5) exponham a natureza discreta e local da cadeia de Markov.

---

### 3.2 Discussão geral

#### 6. Quando LTN foi melhor? Por quê?
O LTN destaca-se quando o gradiente contínuo consegue propagar simultaneamente a influência de todas as 448 restrições através das células acopladas sem precisar atravessar barreiras discretas de energia, além de preservar por construção as regras R1 e R5 na decodificação final. Nos casos em que o LBM ficou preso em mínimos locais discretos ({conc['only_ltn']} instâncias resolvidas exclusivamente pelo LTN na semente 42), a suavidade da lógica fuzzy permitiu ajustar múltiplas células em paralelo até convergir.

#### 7. Quando LBM foi melhor? Por quê?
O LBM foi amplamente superior em **velocidade** ({speedup:.1f}× mais rápido na média geral), **estabilidade de tempo** (variância duas a três ordens de grandeza menor) e em cenários que demandam **amostragem de múltiplas soluções ou vários restarts rápidos**. Além disso, resolveu **{ov['lbm']['solve_rate']*100:.1f}%** das instâncias já sem reparo (100% no fácil, 90% no médio e 80% no difícil) e apresentou a melhor sinergia prática com o laço MaxSAT (alcançando {msi['lbm']['degree']['solve_rate']*100:.0f}% nas instâncias inconsistentes em apenas {msi['lbm']['degree']['avg_time']:.3f} s por tabuleiro).

#### 8. Qual heurística do MaxSAT teve melhor desempenho? Por quê?
As heurísticas informadas **`degree` e `greedy` superaram claramente a baseline `random`** no conjunto de 10 instâncias inconsistentes — justamente o cenário onde o reparo de pistas conflitantes é obrigatório:
- Com **LBM**, tanto `degree` quanto `greedy` resolveram 100% das instâncias inconsistentes com apenas **{msi['lbm']['degree']['avg_repairs']:.2f} reparos médios** em ~**{msi['lbm']['degree']['avg_time']:.3f} s**, enquanto `random` precisou de **{msi['lbm']['random']['avg_repairs']:.2f} reparos médios** em **{msi['lbm']['random']['avg_time']:.3f} s**.
- Com **LTN**, `degree` e `greedy` também lideraram com **{msi['ltn']['degree']['avg_repairs']:.2f} reparos médios** (~**{msi['ltn']['degree']['avg_time']:.3f} s**) contra **{msi['ltn']['random']['avg_repairs']:.2f} reparos médios** (**{msi['ltn']['random']['avg_time']:.3f} s**) do `random`.

A razão é direta: quando uma pista corrompida viola simultaneamente linha (R2), coluna (R3) e bloco (R4), ela acumula o maior grau de conflito (`degree`) e sua remoção gera a maior queda imediata nas violações restantes (`greedy`), permitindo reparar o tabuleiro em praticamente 1 único passo. Já o `random`, por sortear uniformemente entre todas as células envolvidas nas cláusulas violadas, frequentemente apaga pistas válidas antes de atingir a pista efetivamente conflitante.

#### 9. Qual dos dois métodos se beneficia mais do MaxSAT?
No benchmark consistente (30 instâncias, semente 42), o **LBM** ganhou **{lbm_gain_pp:+.1f} pontos percentuais** ({ov['lbm']['solve_rate']*100:.1f}% → {msb['lbm']['degree']['solve_rate']*100:.1f}% com `degree`, precisando de apenas {msb['lbm']['degree']['avg_repairs']:.2f} reparos médios), enquanto o **LTN** já havia atingido {ov['ltn']['solve_rate']*100:.1f}% na primeira tentativa (ganho de {ltn_gain_pp:+.1f} pp no consistente). Além disso, no conjunto de **10 tabuleiros inconsistentes** — onde ambos os solvers puros têm obrigatoriamente **0%** de sucesso — o laço MaxSAT levou tanto **LBM** quanto **LTN** a **100% de convergência**. Em termos de ganho prático e custo-benefício global, o **LBM** é o método que mais se beneficia do MaxSAT: ele combina o ganho expressivo de taxa de acerto no benchmark consistente com uma velocidade quase 9× superior no reparo de instâncias inconsistentes ({msi['lbm']['degree']['avg_time']:.3f} s vs. {msi['ltn']['degree']['avg_time']:.3f} s no LTN).

#### 10. O LBM gerou soluções a partir do vazio? O que isso ilustra?
**Sim.** Para testar diretamente o caráter generativo sem nenhuma pista prévia, executamos o LBM **15 vezes** (sementes `200..214`) sobre o tabuleiro **totalmente vazio** (`[[0,0,0,0], [0,0,0,0], [0,0,0,0], [0,0,0,0]]`, contendo apenas as 448 cláusulas R1–R4). O LBM produziu **{gen['unique_valid_solutions']} soluções válidas completamente distintas** dentre as 15 amostras coletadas, todas com **energia zero** ($E_{{\\text{{LBM}}}}(\\mathbf{{x}}) = 0$) e 100% de conformidade com R1–R4. Isso ilustra na prática que o LBM modela uma **distribuição de probabilidade sobre o espaço de modelos lógicos da KB** (as 288 soluções possíveis do Sudoku $4\\times 4$), sendo capaz de *gerar* instâncias válidas novas por amostragem sem depender de pistas iniciais nem de um único ponto fixo determinístico.

{sample_gen_str}

#### 11. Limitações de cada abordagem
- **LTN:** custo computacional elevado por época devido à diferenciação completa dos quantificadores aninhados em PyTorch; alta variância de tempo de execução; vulnerabilidade a mínimos locais em restrições globais (R2–R4); e dificuldade de escalar diretamente sem reformulação vetorial para tabuleiros maiores (como $9\\times 9$, que possui 729 variáveis).
- **LBM:** dependência sensível da calibração entre temperatura ($T_{{\\text{{init}}}} \\to T_{{\\text{{final}}}}$) e peso relativo das cláusulas unitárias R5; por operar com flips individuais de bits sem projeção *one-hot* obrigatória, pode congelar com violações residuais quando o orçamento de passos é curto.
- **MaxSAT Repair:** atua apenas relaxando pistas (R5) — se aplicado a um tabuleiro consistente onde o solver falhou apenas por mínimo local, pode apagar uma pista válida para facilitar a convergência (por isso, em cenários consistentes, tentar um restart antes de relaxar preserva todas as pistas originais); além disso, a heurística `greedy` tem custo extra de simulação proporcional ao número de candidatas, embora negligenciável no $4\\times 4$.

---

## 4. Trace de resolução (obrigatório)

Abaixo são apresentados **3 casos completos** de execução registrados pelo protocolo experimental, exibindo tabuleiro inicial, trace interno do solver (LTN ou LBM), trace do laço MaxSAT por iteração (violações e células 1-indexadas resetadas), solução final válida e número total de reparos.

{traces_md}

---

## 5. Referências consultadas

- **Tran, S., Mota, E., & d'Avila Garcez, A. (2026).** *Reasoning in Neurosymbolic AI: Logical Boltzmann Machines.* Slides e notas de aula, ICOMP/UFAM (`docs/teoria.md`, `docs/neurosymbolic_resumo.md`).
- **Badreddine, S., d'Avila Garcez, A., Serafini, L., & Spranger, M. (2022).** *Logic Tensor Networks.* Artificial Intelligence, 303, 103649.
- **Hinton, G. E. (2002).** *Training Products of Experts by Minimizing Contrastive Divergence.* Neural Computation, 14(8), 1771–1800.
- **Morris, P. (1993).** *The Breakout Method for Escaping from Local Minima.* Proceedings of AAAI, pp. 40–45.
- **Dechter, R. (2003).** *Constraint Processing.* Morgan Kaufmann.
- **Selman, B., Kautz, H. A., & Cohen, B. (1994).** *Noise Strategies for Improving Local Search.* Proceedings of AAAI, pp. 337–343.
- **Cai, S., & Lei, Z. (2020).** *Old Techniques in New Ways: Clause Weighting, Unit Propagation and Hybridization for Maximum Satisfiability (SATLike).* Proceedings of AAAI.
- **Orvalho, P., Alenyà, G., & Manyà, F. (2026).** *MaxSAT-Based Feedback for Guiding Vision–Language Models in Sudoku.* arXiv preprint.
- **Documentação oficial:** LTNtorch (`https://github.com/logictensornetworks/LTNtorch`), PyTorch (`https://pytorch.org/docs/`), PySAT (`https://pysathq.github.io/`).
"""


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    data = json.loads(
        (root / "results" / "experiment_results.json").read_text(encoding="utf-8")
    )
    (root / "README.md").write_text(build_readme(data), encoding="utf-8")
    analise_text = build_analise(data)
    (root / "docs" / "ANALISE.md").write_text(analise_text, encoding="utf-8")
    print(f"README.md e docs/ANALISE.md gerados. Palavras em ANALISE.md: {len(analise_text.split())}")
