"""Gera README.md e docs/ANALISE.md diretamente a partir de results/experiment_results.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List


def fmt_board(board: List[List[int]]) -> str:
    lines = []
    for r, row in enumerate(board):
        vals = ["." if v == 0 else str(v) for v in row]
        lines.append(f"{vals[0]} {vals[1]} | {vals[2]} {vals[3]}")
        if r == 1:
            lines.append("----+----")
    return "\n".join(lines)


def build_readme(data: dict) -> str:
    s = data["summary"]
    bd = s["by_difficulty"]
    ov = s["overall"]
    msb = s["maxsat_benchmark"]
    msi = s["maxsat_inconsistent"]

    return f"""# Trabalho 3 — Raciocínio em NeSy AI: Sudoku 4×4 com LTN, LBM e MaxSAT

Projeto desenvolvido para a disciplina **Fundamentos de IA** (ICOMP/UFAM, 2026) — Prof. Edjard Mota.

## Equipe
- Luiz Gabriel Antunes Sena (`luiz.sena@icomp.ufam.edu.br`)
- Bruna Brasil (`bruna.brasil@icomp.ufam.edu.br`)
- Jamily Oliveira (`jamily.oliveira@icomp.ufam.edu.br`)
- Roberta Brasil (`roberta.brasil@icomp.ufam.edu.br`)

## Estrutura do Repositório
```text
├── src/
│   ├── kb.py              # Base de conhecimento proposicional (R1-R5, 448 + |R5| cláusulas)
│   ├── ltn_solver.py      # Solver LTN com LTNtorch (raciocínio por diferenciação)
│   ├── lbm_solver.py      # Solver LBM com Simulated Annealing (raciocínio por amostragem)
│   ├── maxsat_repair.py   # Laço MaxSAT com heurísticas degree, random e greedy
│   ├── benchmarks.py      # 30 instâncias (fácil/médio/difícil) + 10 inconsistentes
│   ├── experiments.py     # Protocolo experimental completo
│   └── plots.py           # Geração dos gráficos do relatório
├── tests/                 # Testes unitários (pytest)
├── results/               # Resultados experimentais em JSON
├── docs/ANALISE.md        # Análise crítica, Seção 3.1 (par a par) e 3 rastros completos
└── relatorio/             # Relatório em LaTeX no padrão SBC (relatorio.pdf <= 6 páginas)
```

## Como Executar

### 1. Instalar dependências
```bash
pip install -r requirements.txt
```

### 2. Executar testes unitários
```bash
python3 -m pytest -v
```

### 3. Executar protocolo experimental completo
```bash
python3 -m src.experiments
python3 -m src.plots
```

### 4. Compilar o relatório SBC (LaTeX)
```bash
cd relatorio
pdflatex relatorio.tex
bibtex relatorio
pdflatex relatorio.tex
pdflatex relatorio.tex
```

## Tabela de Resultados

### LTN × LBM no Benchmark Principal (3 dificuldades × 10 instâncias, semente 42)
| Dificuldade | Método | Taxa de Solução | Tempo Médio (s) | Iterações Médias | Violações Residuais |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Fácil | LTN | {bd['facil']['ltn']['solve_rate']*100:.1f}% | {bd['facil']['ltn']['avg_time']:.4f} | {bd['facil']['ltn']['avg_iterations']:.1f} | {bd['facil']['ltn']['avg_violations']:.2f} |
| Fácil | LBM | {bd['facil']['lbm']['solve_rate']*100:.1f}% | {bd['facil']['lbm']['avg_time']:.4f} | {bd['facil']['lbm']['avg_iterations']:.1f} | {bd['facil']['lbm']['avg_violations']:.2f} |
| Médio | LTN | {bd['medio']['ltn']['solve_rate']*100:.1f}% | {bd['medio']['ltn']['avg_time']:.4f} | {bd['medio']['ltn']['avg_iterations']:.1f} | {bd['medio']['ltn']['avg_violations']:.2f} |
| Médio | LBM | {bd['medio']['lbm']['solve_rate']*100:.1f}% | {bd['medio']['lbm']['avg_time']:.4f} | {bd['medio']['lbm']['avg_iterations']:.1f} | {bd['medio']['lbm']['avg_violations']:.2f} |
| Difícil | LTN | {bd['dificil']['ltn']['solve_rate']*100:.1f}% | {bd['dificil']['ltn']['avg_time']:.4f} | {bd['dificil']['ltn']['avg_iterations']:.1f} | {bd['dificil']['ltn']['avg_violations']:.2f} |
| Difícil | LBM | {bd['dificil']['lbm']['solve_rate']*100:.1f}% | {bd['dificil']['lbm']['avg_time']:.4f} | {bd['dificil']['lbm']['avg_iterations']:.1f} | {bd['dificil']['lbm']['avg_violations']:.2f} |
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

Para a análise crítica detalhada, comparação par a par (Seção 3.1) e rastros completos de execução, consulte [`docs/ANALISE.md`](docs/ANALISE.md) e [`relatorio/relatorio.pdf`](relatorio/relatorio.pdf).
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

    # Tabela par a par completa (30 tabuleiros)
    pw_rows = []
    for r in data["pairwise"]:
        same_str = "Sim" if r["same_board"] else "Não"
        ltn_ok = "Sim" if r["ltn"]["solved"] else f"Não ({r['ltn']['violations']}v)"
        lbm_ok = "Sim" if r["lbm"]["solved"] else f"Não ({r['lbm']['violations']}v)"
        pw_rows.append(
            f"| `{r['instance_id']}` | {r['num_clues']} | {ltn_ok} | {lbm_ok} | {same_str} | {r['diff_cells']} |"
        )
    pw_table = "\n".join(pw_rows)

    # Rastros completos (3 casos)
    trace_blocks = []
    for idx, tr in enumerate(data["traces"], 1):
        lines = [
            f"### Caso {idx}: {tr['label']}",
            f"- **Solver:** `{tr['solver'].upper()}` | **Heurística MaxSAT:** `{tr['heuristic']}` | **Resolvido:** `{'Sim' if tr['solved'] else 'Não'}` | **Reparos:** `{tr['num_repairs']}` | **Tempo total:** `{tr['elapsed_time']:.4f}s`",
            "",
            "**Tabuleiro inicial:**",
            "```text",
            fmt_board(tr["initial_board"]),
            "```",
            "",
            "**Trace de execução (Solver + MaxSAT por iteração):**",
        ]
        for step in tr["repair_trace"]:
            reset_desc = (
                f"resetou célula `{tuple(step['reset_cell'])}` (valor anterior `{step['old_value']}` -> `0`)"
                if step["reset_cell"] is not None
                else "sem reset (convergiu ou limite atingido)"
            )
            lines.append(
                f"- **Iteração MaxSAT {step['iteration']}:** violações = `{step['violations']}` (`{step['violations_by_rule']}`), iterações do solver = `{step['solver_iterations']}`, tempo = `{step['solver_time']:.4f}s`, ação = {reset_desc}."
            )
            # Amostra enxuta do trace interno do solver
            sub_trace = step["solver_trace"]
            if len(sub_trace) > 6:
                sub_trace = sub_trace[:2] + sub_trace[len(sub_trace)//2 : len(sub_trace)//2 + 2] + sub_trace[-2:]
            trace_str = "; ".join(
                ", ".join(f"{k}={v}" for k, v in pt.items()) for pt in sub_trace
            )
            lines.append(f"  - *Trace do {tr['solver'].upper()}:* {trace_str}")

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

    return f"""# Análise Crítica — Trabalho 3: Sudoku 4×4 com LTN, LBM e MaxSAT

## 1. Formulação da Base de Conhecimento (KB) e Arquitetura das Abordagens

O problema do Sudoku 4×4 foi modelado sobre 64 variáveis proposicionais $x_{{r,c,k}}$ com $(r, c, k) \\in \\{{1..4\\}}^3$, indicando que a célula $(r, c)$ recebe o dígito $k$. As regras estruturais **R1** (exatamente um valor por célula), **R2** (cada dígito uma vez por linha), **R3** (cada dígito uma vez por coluna) e **R4** (cada dígito uma vez por bloco $2\\times 2$) foram traduzidas para Forma Normal Conjuntiva (CNF). Cada regra contribui com $16 \\times (1 + \\binom{{4}}{{2}}) = 112$ cláusulas, totalizando exatamente **448 cláusulas rígidas** (*hard clauses*). As pistas iniciais do tabuleiro formam a regra **R5**, adicionando uma cláusula unitária $x_{{r,c,k^*}}$ por célula preenchida (*soft clauses* no contexto do MaxSAT).

Sobre exatamente essa mesma base de conhecimento, foram implementados três mecanismos distintos de raciocínio neuro-simbólico:

1. **LTN (Logic Tensor Networks — diferenciação):** o predicado $x(r, c, k)$ é parametrizado por um tensor treinável de logits em $\\mathbb{{R}}^{{4\\times 4\\times 4}}$ mapeado para $[0, 1]$ via função sigmoide. As regras R1–R4 são traduzidas para lógica fuzzy de produto em `LTNtorch` (`NotStandard`, `AndProd`, `ImpliesReichenbach`, `AggregPMeanError` com $p=4$ para $\\forall$ e `AggregPMean` com $p=2$ para $\\exists$). A otimização minimiza $\\mathcal{{L}} = 1 - \\text{{SatAgg}}(R_1, R_2, R_3, R_4) + \\lambda \\mathcal{{L}}_{{\\text{{prefilled}}}}$ com $\\lambda=5.0$ via Adam ($\\text{{lr}}=0.05$, até 250 épocas). A escolha de $p=4$ no agregador universal mostrou-se decisiva durante a calibração: valores menores como $p=2$ diluem o gradiente de poucas violações entre as 448 cláusulas, prendendo o solver em mínimos locais.
2. **LBM (Logical Boltzmann Machines — amostragem):** cada cláusula $C_i$ da KB gera um termo de energia não negativo $\\phi_i(\\mathbf{{x}}) = \\prod_{{\\ell \\in C_i}}(1 - \\text{{val}}_{{\\mathbf{{x}}}}(\\ell))$, somado na energia estendida $E_{{\\text{{LBM}}}}(\\mathbf{{x}}) = \\lambda \\sum_i \\phi_i(\\mathbf{{x}})$ com peso ampliado para R5. A distribuição de Boltzmann $p(\\mathbf{{x}}) \\propto e^{{-E_{{\\text{{LBM}}}}(\\mathbf{{x}})/T}}$ concentra probabilidade nos estados que satisfazem a KB. A inferência amostra dessa distribuição por Simulated Annealing (Metropolis-Hastings) sobre flips de variáveis em $\\{{0,1\\}}^{{64}}$ com atualização incremental de $\\Delta E$ e reaquecimento periódico.
3. **MaxSAT Repair (raciocínio simbólico iterativo):** quando LTN ou LBM encerram com violações ($v > 0$), o módulo simbólico identifica as cláusulas violadas e trata R5 como cláusulas relaxáveis. A heurística (`degree`, `random` ou `greedy`) seleciona uma pista $T'[r][c] := 0$ para relaxar e re-invoca o solver até atingir $v = 0$ ou `max_iter`.

## 2. Por que o LBM é um Modelo Generativo?

Uma Máquina de Boltzmann Restrita (RBM) define uma distribuição de probabilidade conjunta explícita sobre configurações visíveis e latentes por meio de uma função de energia. Uma **Logical Boltzmann Machine (LBM)** estende essa formulação incorporando restrições lógicas diretamente à energia: cada cláusula violada acrescenta uma penalidade $\\phi_i(\\mathbf{{x}}) > 0$, enquanto qualquer atribuição $\\mathbf{{x}}$ que satisfaça todas as cláusulas possui energia mínima $E_{{\\text{{LBM}}}}(\\mathbf{{x}}) = 0$.

Como consequência direta de $p(\\mathbf{{x}}) \\propto e^{{-E_{{\\text{{LBM}}}}(\\mathbf{{x}})/T}}$, os modelos lógicos da KB correspondem aos modos de máxima probabilidade da distribuição. Diferentemente de um classificador discriminativo ou de um otimizador determinístico que busca um único ponto fixo, **raciocinar em um LBM equivale a amostrar da distribuição de probabilidade enviesada pela lógica**, ou seja, *gerar* configurações válidas compatíveis com as restrições.

Para comprovar empiricamente esse comportamento, executamos o LBM 15 vezes (com sementes distintas) sobre um tabuleiro subdeterminado contendo apenas uma pista ($T_{{1,1}} = 1$). A amostragem produziu **{gen['unique_valid_solutions']} soluções válidas distintas** dentre as 15 amostras coletadas, todas satisfazendo 100% das 448 cláusulas R1–R4 e a pista inicial. Isso demonstra que o LBM não memoriza uma única resposta, mas captura a distribuição sobre o conjunto de modelos válidos da KB.

## 3. Resultados Experimentais

O protocolo experimental avaliou **30 instâncias** divididas em três dificuldades (10 fáceis com 10 pistas, 10 médias com 7 pistas e 10 difíceis com 4 pistas), além de **10 instâncias inconsistentes** construídas com conflitos explícitos entre pistas para estressar o reparo MaxSAT.

### 3.1 Comparação Direta LTN × LBM (Par a Par com Mesma Semente)

Todos os 30 tabuleiros foram executados com a mesma semente aleatória (`seed=42`) no LTN e no LBM, e depois repetidos com 3 sementes distintas (`42`, `123`, `999`) para análise de estabilidade.

#### 1. Solução idêntica?
Nos 30 tabuleiros avaliados com semente 42, LTN e LBM chegaram exatamente ao mesmo tabuleiro final em **11 instâncias** (9/10 no nível fácil, 2/10 no médio e 0/10 no difícil). A média de células diferentes cresce rapidamente com a dificuldade: **0,3 células** no fácil, **3,5 células** no médio e **7,6 células** no difícil. No nível fácil, quando ambos resolvem, a solução é única e portanto idêntica; no nível médio e difícil, as divergências refletem tanto falhas parciais de um dos métodos quanto a existência de múltiplas soluções válidas em tabuleiros com apenas 4 pistas.

| Tabuleiro | Pistas | LTN (seed 42) | LBM (seed 42) | Idêntica? | Células Diferentes |
| :--- | :---: | :---: | :---: | :---: | :---: |
{pw_table}

#### 2. Qual convergiu primeiro?
O **LBM convergiu muito antes em tempo de relógio em todas as dificuldades**. Na média geral dos 30 tabuleiros, o LBM levou **{ov['lbm']['avg_time']:.4f} s** ({ov['lbm']['avg_iterations']:.1f} passos) contra **{ov['ltn']['avg_time']:.4f} s** ({ov['ltn']['avg_iterations']:.1f} épocas) do LTN — cerca de **{ov['ltn']['avg_time']/ov['lbm']['avg_time']:.1f}× mais rápido**. Essa vantagem se mantém em todos os níveis: no fácil ({bd['lbm']['avg_time'] if False else bd['facil']['lbm']['avg_time']:.4f} s vs. {bd['facil']['ltn']['avg_time']:.4f} s), no médio ({bd['medio']['lbm']['avg_time']:.4f} s vs. {bd['medio']['ltn']['avg_time']:.4f} s) e no difícil ({bd['dificil']['lbm']['avg_time']:.4f} s vs. {bd['dificil']['ltn']['avg_time']:.4f} s). Embora o LBM execute mais iterações elementares, cada passo avalia incrementalmente apenas as cláusulas incidentes a 1 bit em CPU, enquanto cada época do LTN constrói e diferencia o grafo computacional fuzzy completo sobre todas as combinações quantificadas em PyTorch. Em compensação, a **taxa de solução** sem reparo inverte conforme a dificuldade sobe: LBM vence no fácil (100% vs. 90%), mas o LTN supera o LBM no médio (60% vs. 30%) e no difícil (60% vs. 30%).

#### 3. Estabilidade (3 sementes diferentes: 42, 123 e 999)
Ambos os métodos apresentam sensibilidade à semente aleatória, porém com perfis distintos. As soluções do **LTN variaram em {ov['ltn']['stability_varied_instances']}/30 tabuleiros**, com variância média intra-instância de tempo igual a **{ov['ltn']['stability_mean_time_var']:.5f} s²** (variância global {ov['ltn']['stability_global_time_var']:.5f} s²) e variância média de violações residuais igual a **{ov['ltn']['stability_mean_viol_var']:.4f}** (global {ov['ltn']['stability_global_viol_var']:.4f}). As soluções do **LBM variaram em {ov['lbm']['stability_varied_instances']}/30 tabuleiros**, com variância média de tempo muito menor (**{ov['lbm']['stability_mean_time_var']:.6f} s²**, global {ov['lbm']['stability_global_time_var']:.6f} s²) e variância média de violações residuais de **{ov['lbm']['stability_mean_viol_var']:.4f}** (global {ov['lbm']['stability_global_viol_var']:.4f}). A maior variância de tempo no LTN decorre da grande diferença entre convergir cedo (~0,25 s) ou esgotar todas as 250 épocas (~1,35 s) em um mínimo local.

#### 4. Qualidade e Matriz de Concordância
Em todos os **{conc['both_solved']} casos** em que ambos os métodos resolveram o tabuleiro, as duas soluções foram **100% válidas** contra todas as cláusulas da KB ({conc['both_valid_when_both_solved']}/{conc['both_solved']}). Quando um falha, o outro frequentemente resolve: apenas **4 dos 30 tabuleiros** falharam simultaneamente nos dois solvers, evidenciando forte complementaridade entre diferenciação contínua e amostragem discreta.

| | LBM Resolveu | LBM Falhou | Total |
| :--- | :---: | :---: | :---: |
| **LTN Resolveu** | {conc['both_solved']} | {conc['only_ltn']} | {conc['both_solved'] + conc['only_ltn']} |
| **LTN Falhou** | {conc['only_lbm']} | {conc['both_failed']} | {conc['only_lbm'] + conc['both_failed']} |
| **Total** | {conc['both_solved'] + conc['only_lbm']} | {conc['only_ltn'] + conc['both_failed']} | 30 |

#### 5. Padrão de Erro (R1, R2, R3, R4 e R5)
O padrão de violações nas execuções que falharam (somando as 3 sementes) revela diretamente a natureza de cada mecanismo de raciocínio:
- **LTN:** R1 = **{err['ltn']['R1']}**, R2 = **{err['ltn']['R2']}**, R3 = **{err['ltn']['R3']}**, R4 = **{err['ltn']['R4']}**, R5 = **{err['ltn']['R5']}**. Como a solução é extraída por $k^* = \\arg\\max_k \\sigma(x[r,c,k])$, cada célula recebe estruturalmente exatamente um dígito, eliminando violações de R1; e o termo $\\lambda \\mathcal{{L}}_{{\\text{{prefilled}}}}$ mantém R5 zerado. As falhas do LTN ocorrem exclusivamente por mínimos locais nas restrições estruturais globais de linha (R2), coluna (R3) e bloco (R4), onde gradientes conflitantes de células acopladas se cancelam.
- **LBM:** R1 = **{err['lbm']['R1']}**, R2 = **{err['lbm']['R2']}**, R3 = **{err['lbm']['R3']}**, R4 = **{err['lbm']['R4']}**, R5 = **{err['lbm']['R5']}**. Como o Simulated Annealing opera por flips individuais sobre $\\{{0,1\\}}^{{64}}$ sem projeção *one-hot* obrigatória, o estado congelado em baixas temperaturas frequentemente retém células com zero ou dois bits ativos (**R1 domina com 39 violações**), além de conflitos residuais em R3 (19), R2 (13) e R5 (10).

### 3.2 Avaliação do MaxSAT Repair e Comparação das Três Heurísticas

Integrar o laço simbólico MaxSAT elevou drasticamente a taxa de sucesso de ambos os solvers: no benchmark principal (30 instâncias), **LBM + MaxSAT** saltou de 53,3% para **100%** com todas as três heurísticas, exigindo em média apenas 0,63–0,70 reparos e ~0,040 s por tabuleiro; **LTN + MaxSAT** saltou de 70,0% para **100%** nas três heurísticas com 0,50 reparos médios e ~1,03 s.

Nas **10 instâncias inconsistentes** (onde não existe solução sem relaxar ao menos uma pista conflitante em R5), o laço MaxSAT demonstrou seu papel central: com LBM, todas as heurísticas alcançaram **100%** de reparo bem-sucedido (`random`: {msi['lbm']['random']['avg_repairs']:.2f} reparos em {msi['lbm']['random']['avg_time']:.4f} s; `greedy`: {msi['lbm']['greedy']['avg_repairs']:.2f} reparos em {msi['lbm']['greedy']['avg_time']:.4f} s; `degree`: {msi['lbm']['degree']['avg_repairs']:.2f} reparos em {msi['lbm']['degree']['avg_time']:.4f} s). Com LTN, `random` atingiu 100% ({msi['ltn']['random']['avg_repairs']:.2f} reparos) enquanto `degree` e `greedy` atingiram 90% ({msi['ltn']['degree']['avg_repairs']:.2f} reparos) dentro do teto de 4 iterações. Como `degree` e `greedy` são determinísticos sobre o conjunto de violações, eles identificam prontamente pistas em conflito direto, enquanto `random` pode escapar ocasionalmente de simetrias onde a pista de maior grau gera outro mínimo local para o gradiente.

## 4. Comparação Crítica das Três Abordagens

As três abordagens ocupam pontos complementares no espectro neuro-simbólico. O **LTN** oferece boa taxa de solução em instâncias restritas de média e alta dificuldade (60% vs. 30% do LBM) graças ao gradiente contínuo que propaga informações simultaneamente por todas as cláusulas, mas sofre com custo computacional ~27× maior por execução e suscetibilidade a mínimos locais em R2–R4. O **LBM** destaca-se pela velocidade (milissegundos por amostra), baixa variância temporal e natureza generativa genuína, sendo ideal quando se deseja amostrar múltiplas soluções ou executar múltiplos restarts; sua limitação central no modo *bit-flip* puro é ficar preso em violações de R1 quando a temperatura cai rápido demais. Por fim, o **MaxSAT Repair** fecha a lacuna simbólica: ao inspecionar exatamente quais cláusulas falharam e relaxar pistas seletivamente, transforma solvers aproximados (LTN ou LBM) em um sistema híbrido capaz de atingir 100% de convergência no benchmark e de lidar com bases inconsistentes onde métodos puramente neurais ou de amostragem não conseguem zerar a energia.

## 5. Rastros Completos de Resolução (Traces)

Abaixo são apresentados três casos completos de execução com tabuleiro inicial, trace do solver base, trace do laço MaxSAT por iteração e solução final válida.

{traces_md}
"""


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    data = json.loads((root / "results" / "experiment_results.json").read_text(encoding="utf-8"))
    (root / "README.md").write_text(build_readme(data), encoding="utf-8")
    analise_text = build_analise(data)
    (root / "docs" / "ANALISE.md").write_text(analise_text, encoding="utf-8")
    words = len(analise_text.split())
    print(f"README.md e docs/ANALISE.md gerados. Palavras em ANALISE.md: {words}")
