# Atividade Bônus (Prova Final) — Sudoku 9×9 com LTN, LBM e MaxSAT

Implementação completa em pasta separada (`sudoku_9x9/`), conforme especificado no enunciado do Trabalho 3 (ICOMP/UFAM — Prof. Edjard Mota).

## Salto de Escalabilidade: 4×4 vs. 9×9

| Dimensão | Sudoku 4×4 (`sudoku/`) | Sudoku 9×9 (`sudoku_9x9/`) | Fator de Crescimento |
| :--- | :---: | :---: | :---: |
| Células | 16 | 81 | 5,1× |
| Variáveis booleanas ($N^3$) | 64 | **729** | 11,4× |
| Cláusulas por regra (R1–R4) | 112 | **2.997** | 26,8× |
| Total de cláusulas rígidas (R1–R4) | 448 | **11.988** | **26,8×** |

Para viabilizar a execução em CPU sem perda de fidelidade lógica:
- **`sudoku_9x9/kb.py`:** gera exatamente 11.988 cláusulas rígidas + $|R5|$ unitárias sobre 729 variáveis, com exportação DIMACS (`write_cnf`) validada no solver SAT `Minisat22`.
- **`sudoku_9x9/ltn_solver.py`:** implementa a mesma *Product Real Logic* do 4×4 (`NotStandard`, `AndProd`, `ImpliesReichenbach`, `AggregPMean`, `AggregPMeanError`, `SatAgg`) totalmente vetorizada em tensores PyTorch `(9, 9, 9)`, avaliando os quantificadores em milissegundos por época.
- **`sudoku_9x9/lbm_solver.py`:** utiliza contagem incremental de literais satisfeitos por cláusula (`sat_count`), atualizando cada bit-flip em $O(1)$ por cláusula incidente (~36 cláusulas por bit em 729 variáveis) e atingindo ~300.000 passos/segundo em Python.
- **`sudoku_9x9/maxsat_repair.py`:** mantém as 3 heurísticas obrigatórias (`degree`, `random`, `greedy`) indexando cláusulas incidentes na avaliação da `greedy` para evitar reavaliação completa das 11.988+ cláusulas a cada candidata.

## Como Executar

```bash
# 1. Validar a KB 9x9 (11.988 cláusulas)
python -m sudoku_9x9.kb

# 2. Executar o benchmark 9x9 via CLI
python -m sudoku_9x9.experiments \
    --benchmark sudoku_9x9/sample_boards_9x9.csv \
    --out results/results_9x9.csv \
    --methods ltn lbm ltn+maxsat lbm+maxsat \
    --seed 42

# 3. Executar a suíte de testes unitários do 9x9
python -m pytest tests/test_sudoku_9x9.py -v
```

## Resultados Experimentais (`sample_boards_9x9.csv`, semente 42)

Conjunto composto por 6 instâncias 9×9: 2 `easy` (58 pistas), 2 `medium` (48 pistas), 1 `hard` (38 pistas) e 1 `inconsistent` (61 pistas com 1 conflito explícito em R5).

| Método | Dificuldade | Taxa de Solução | Tempo Médio (s) | Violações Residuais | Iterações Médias | Reparos Médios |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `ltn` | `easy` | **100%** | 0.3356 | 0.0 | 30.0 | 0.0 |
| `ltn` | `medium` | **100%** | 0.3439 | 0.0 | 130.0 | 0.0 |
| `ltn` | `hard` | 0% | 1.2746 | 53.0 | 500.0 | 0.0 |
| `ltn` | `inconsistent` | 0% | 1.4813 | 6.0 | 500.0 | 0.0 |
| `ltn+maxsat` (`degree`) | `easy` | **100%** | 0.1352 | 0.0 | 30.0 | 0.0 |
| `ltn+maxsat` (`degree`) | `medium` | **100%** | 0.4214 | 0.0 | 130.0 | 0.0 |
| `ltn+maxsat` (`degree`) | `inconsistent` | **100%** | 1.6802 | 0.0 | 540.0 | **1.0** |
| `lbm` | `easy` | **100%** | 0.2222 | 0.0 | 57.937,5 | 0.0 |
| `lbm` | `medium` | 0% | 1.3169 | 5.0 | 450.000,0 | 0.0 |
| `lbm` | `hard` | 0% | 1.4129 | 11.0 | 450.000,0 | 0.0 |
| `lbm` | `inconsistent` | 0% | 1.3010 | 1.0 | 450.000,0 | 0.0 |
| `lbm+maxsat` (`degree`) | `easy` | **100%** | 0.2385 | 0.0 | 57.937,5 | 0.0 |
| `lbm+maxsat` (`degree`) | `inconsistent` | **100%** | 1.5346 | 0.0 | 495.408,0 | **1.0** |

### Principais Observações sobre Escalabilidade
1. **LTN vetorizado** superou o LBM no nível `medium` (100% em 0,34 s), pois o gradiente propaga simultaneamente todas as 11.988 restrições através das 81 células.
2. **LBM incremental** atingiu 100% no `easy` em 0,22 s e reduziu a energia para apenas 5 a 11 violações (mais de **99,9% das 12.000+ cláusulas satisfeitas**) nos níveis `medium` e `hard`, evidenciando o aumento das barreiras de energia em 729 dimensões sob flips individuais de bits.
3. **MaxSAT Repair** localizou e reparou a pista conflitante na instância `inconsistent` 9×9 em **exatamente 1 reparo** tanto com LTN quanto com LBM (`degree` e `greedy`: 1 reparo; `random`: 2 reparos), provando que o diagnóstico simbólico sobre a KB escala diretamente para o problema 9×9.
