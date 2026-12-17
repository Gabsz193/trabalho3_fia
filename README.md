# Trabalho 3 — Raciocínio em NeSy AI: Sudoku 4×4 com LTN, LBM e MaxSAT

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
    print(f'KB com {len(kb)} cláusulas ->', 'SATISFIABLE' if s.solve() else 'UNSATISFIABLE')
"
```

### 2. Executar testes unitários
```bash
python -m pytest -v
```

### 3. Executar experimentos via CLI oficial do template
```bash
python -m sudoku.experiments \
    --benchmark data/sample_boards.csv \
    --out results/sample_results.csv \
    --methods ltn lbm ltn+maxsat lbm+maxsat \
    --timeout 120
```

Para executar o CLI sobre o benchmark completo de 30 instâncias:
```bash
python -m sudoku.experiments \
    --benchmark data/benchmark_30.csv \
    --out results/results.csv \
    --methods ltn lbm ltn+maxsat lbm+maxsat \
    --timeout 120 \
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
python -m sudoku_9x9.experiments \
    --benchmark sudoku_9x9/sample_boards_9x9.csv \
    --out results/results_9x9.csv \
    --methods ltn lbm ltn+maxsat lbm+maxsat \
    --seed 42
```

Detalhes e tabela de resultados 9×9 em [`sudoku_9x9/README.md`](sudoku_9x9/README.md).

## Tabela de Resultados

### LTN × LBM no Benchmark Principal (3 dificuldades × 10 instâncias, semente 42)
| Dificuldade | Método | Taxa de Solução | Tempo Médio (s) | Iterações Médias | Violações Residuais |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Fácil (`easy`) | LTN | 100.0% | 0.2742 | 55.0 | 0.00 |
| Fácil (`easy`) | LBM | 100.0% | 0.0243 | 4484.7 | 0.00 |
| Médio (`medium`) | LTN | 100.0% | 0.2590 | 64.0 | 0.00 |
| Médio (`medium`) | LBM | 90.0% | 0.0499 | 9260.0 | 0.40 |
| Difícil (`hard`) | LTN | 100.0% | 0.5175 | 126.0 | 0.00 |
| Difícil (`hard`) | LBM | 80.0% | 0.0665 | 12265.2 | 0.20 |
| **Geral (30)** | **LTN** | **100.0%** | **0.3503** | **81.7** | **0.00** |
| **Geral (30)** | **LBM** | **90.0%** | **0.0469** | **8670.0** | **0.20** |

### MaxSAT Repair — Comparação das 3 Heurísticas
| Conjunto | Solver + Heurística | Taxa de Solução | Tempo Médio (s) | Reparos Médios | Violações Residuais |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Benchmark (30) | LBM + degree | 100.0% | 0.0566 | 0.13 | 0.00 |
| Benchmark (30) | LBM + random | 100.0% | 0.0524 | 0.10 | 0.00 |
| Benchmark (30) | LBM + greedy | 100.0% | 0.0566 | 0.13 | 0.00 |
| Benchmark (30) | LTN + degree | 100.0% | 0.3503 | 0.00 | 0.00 |
| Benchmark (30) | LTN + random | 100.0% | 0.3503 | 0.00 | 0.00 |
| Benchmark (30) | LTN + greedy | 100.0% | 0.3503 | 0.00 | 0.00 |
| Inconsistentes (10) | LBM + degree | 100.0% | 0.1887 | 1.10 | 0.00 |
| Inconsistentes (10) | LBM + random | 100.0% | 0.2422 | 1.60 | 0.00 |
| Inconsistentes (10) | LBM + greedy | 100.0% | 0.1902 | 1.10 | 0.00 |
| Inconsistentes (10) | LTN + degree | 100.0% | 1.6140 | 1.30 | 0.00 |
| Inconsistentes (10) | LTN + random | 100.0% | 1.8805 | 1.50 | 0.00 |
| Inconsistentes (10) | LTN + greedy | 100.0% | 1.6282 | 1.30 | 0.00 |

Para a análise crítica detalhada, comparação par a par (Seção 3.1), discussão geral (Seção 3.2) e rastros completos de execução (Seção 4), consulte [`docs/ANALISE.md`](docs/ANALISE.md) e [`relatorio.pdf`](relatorio.pdf).
