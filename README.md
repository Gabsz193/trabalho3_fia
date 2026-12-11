# Trabalho 3 — Raciocínio em NeSy AI: Sudoku 4×4 com LTN, LBM e MaxSAT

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
| Fácil | LTN | 90.0% | 0.5316 | 75.0 | 0.60 |
| Fácil | LBM | 100.0% | 0.0093 | 1366.5 | 0.00 |
| Médio | LTN | 60.0% | 0.7234 | 132.0 | 2.00 |
| Médio | LBM | 30.0% | 0.0293 | 4606.1 | 1.40 |
| Difícil | LTN | 60.0% | 0.7354 | 144.0 | 2.40 |
| Difícil | LBM | 30.0% | 0.0340 | 5263.6 | 2.50 |
| **Geral (30)** | **LTN** | **70.0%** | **0.6635** | **117.0** | **1.67** |
| **Geral (30)** | **LBM** | **53.3%** | **0.0242** | **3745.4** | **1.30** |

### MaxSAT Repair — Comparação das 3 Heurísticas
| Conjunto | Solver + Heurística | Taxa de Solução | Tempo Médio (s) | Reparos Médios | Violações Residuais |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Benchmark (30) | LBM + degree | 100.0% | 0.0402 | 0.70 | 0.00 |
| Benchmark (30) | LBM + random | 100.0% | 0.0393 | 0.63 | 0.00 |
| Benchmark (30) | LBM + greedy | 100.0% | 0.0444 | 0.70 | 0.00 |
| Benchmark (30) | LTN + degree | 100.0% | 1.0305 | 0.50 | 0.00 |
| Benchmark (30) | LTN + random | 100.0% | 1.0373 | 0.50 | 0.00 |
| Benchmark (30) | LTN + greedy | 100.0% | 1.0362 | 0.50 | 0.00 |
| Inconsistentes (10) | LBM + degree | 100.0% | 0.0804 | 1.70 | 0.00 |
| Inconsistentes (10) | LBM + random | 100.0% | 0.0725 | 1.50 | 0.00 |
| Inconsistentes (10) | LBM + greedy | 100.0% | 0.0792 | 1.60 | 0.00 |
| Inconsistentes (10) | LTN + degree | 90.0% | 2.4167 | 1.50 | 0.40 |
| Inconsistentes (10) | LTN + random | 100.0% | 2.4032 | 1.60 | 0.00 |
| Inconsistentes (10) | LTN + greedy | 90.0% | 2.3998 | 1.50 | 0.40 |

Para a análise crítica detalhada, comparação par a par (Seção 3.1) e rastros completos de execução, consulte [`docs/ANALISE.md`](docs/ANALISE.md) e [`relatorio/relatorio.pdf`](relatorio/relatorio.pdf).
