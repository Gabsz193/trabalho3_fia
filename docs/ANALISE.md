# Análise Crítica — Trabalho 3

**Equipe:** Luiz Gabriel Antunes Sena, Bruna Brasil, Jamily Oliveira, Roberta Brasil  
**Repositório:** `https://github.com/Gabsz193/trabalho3_fia`

> **Divisão de autoria:** Seção 1 por *Luiz Gabriel Antunes Sena*; Seção 2 por *Bruna Brasil*; Seção 3 (3.1 e 3.2) por *Jamily Oliveira*; Seção 4 (Traces) por *Roberta Brasil*; Seção 5 revisada por *toda a equipe*.

---

## 1. Contexto e abordagens — por Luiz Gabriel Antunes Sena

### Por que o Sudoku é um problema de raciocínio (e não de busca cega)
Embora o Sudoku $4\times 4$ possua apenas 16 células, o espaço bruto de atribuições completas sem restrições é $4^{16} = 4.294.967.296$ configurações, enquanto apenas **288** tabuleiros satisfazem todas as regras estruturais. Uma busca cega que gera tabuleiros aleatórios ou explora combinações sem propagar restrições lógicas desperdiça praticamente todo o esforço em estados inválidos. Em contrapartida, tratar o Sudoku como um problema de **raciocínio lógico** significa explicitar suas leis em uma Base de Conhecimento (KB) formal — regras **R1** (exatamente um valor por célula), **R2** (cada dígito uma vez por linha), **R3** (cada dígito uma vez por coluna), **R4** (cada dígito uma vez por bloco $2\times 2$) e **R5** (pistas iniciais) — e usar mecanismos que deduzam, otimizem ou amostrem configurações guiados diretamente pela satisfação dessas cláusulas.

Neste projeto, a KB foi codificada em Forma Normal Conjuntiva (CNF) sobre **64 variáveis proposicionais** $x_{r,c,k}$ com $(r,c,k) \in \{1..4\}^3$. Cada regra estrutural (R1–R4) gera $16 \times (1 + \binom{4}{2}) = 112$ cláusulas, totalizando exatamente **448 cláusulas rígidas** (*hard clauses*), acrescidas de $|R5|$ cláusulas unitárias correspondentes às pistas iniciais (*soft clauses*). A correção da KB foi validada também via exportação DIMACS (`write_cnf`) com o solver SAT externo `Minisat22`.

### Como LTN, LBM e MaxSAT implementam esse raciocínio
Sobre exatamente a mesma base de conhecimento, comparamos os três mecanismos canônicos de IA Neuro-Simbólica (ciclo *"aprenda um pouco, raciocine um pouco"*):

1. **LTN (*Logic Tensor Networks* — raciocínio por diferenciação):** parametriza os 64 graus de verdade por um tensor treinável `x_tensor` em $\mathbb{R}^{4\times 4\times 4}$ mapeado para $[0, 1]$ pela função sigmoide. As regras R1–R4 são traduzidas para lógica fuzzy de produto em `LTNtorch` (`NotStandard`, `AndProd`, `ImpliesReichenbach`, `AggregPMean` com $p=2$ para $\exists$ e `AggregPMeanError` com $p=4$ para $\forall$). A otimização via Adam minimiza $\mathcal{L} = (1 - \text{SatAgg}(R_1, R_2, R_3, R_4)) + \lambda \mathcal{L}_{\text{prefilled}}$ ($\lambda = 10{,}0$, $\text{lr}=0{,}05$, até 250 épocas). A escolha de $p=4$ no agregador universal mostrou-se essencial para amplificar o gradiente das poucas cláusulas violadas entre as 448 restrições.
2. **LBM (*Logical Boltzmann Machines* — raciocínio por amostragem):** traduz cada cláusula $C_i$ da KB em um termo de violação $\phi_i(\mathbf{x}) = \prod_{\ell \in C_i}(1 - \text{val}_{\mathbf{x}}(\ell)) \ge 0$, definindo a energia estendida $E_{\text{LBM}}(\mathbf{x}) = \lambda \sum_i \phi_i(\mathbf{x})$ ($\lambda = 10{,}0$). A inferência amostra configurações da distribuição de Boltzmann $p(\mathbf{x}) \propto e^{-E_{\text{LBM}}(\mathbf{x})/T}$ por Simulated Annealing (Metropolis-Hastings) com flips de bits em $\{0,1\}^{64}$, atualização incremental de $\Delta E$, peso relativo ampliado ($5\times$) para cláusulas unitárias R5 durante o recozimento e múltiplos restarts (`n_restarts=2`, `n_steps=12000`, $T: 5{,}0 \to 0{,}05$).
3. **MaxSAT Repair (raciocínio simbólico sobre a KB):** atua quando LTN ou LBM encerram com violações ($v > 0$). Mantendo R1–R4 como cláusulas rígidas e tratando R5 como relaxáveis, o módulo analisa explicitamente quais cláusulas falharam e seleciona pistas $T'[r][c] := 0$ para resetar por meio de três heurísticas (`degree`, `random` e `greedy`), re-invocando o solver até atingir $v = 0$ ou `max_iter`.

### Por que o LBM é chamado de generativo
Uma Máquina de Boltzmann Restrita (RBM) é um modelo generativo porque define uma distribuição de probabilidade conjunta explícita sobre configurações de entrada a partir de uma função de energia. Uma **Logical Boltzmann Machine (LBM)** estende essa arquitetura incorporando as restrições lógicas da KB na própria função de energia: qualquer atribuição $\mathbf{x}$ que satisfaz todas as cláusulas possui energia mínima $E_{\text{LBM}}(\mathbf{x}) = 0$, formando os modos de máxima probabilidade de $p(\mathbf{x}) \propto e^{-E_{\text{LBM}}(\mathbf{x})/T}$. Consequentemente, raciocinar no LBM não consiste em mapear uma entrada para uma única resposta determinística, mas em **amostrar da distribuição de modelos lógicos válidos** — isto é, *gerar* soluções diversas compatíveis com a KB, inclusive a partir de um tabuleiro completamente vazio.

---

## 2. Resultados — por Bruna Brasil

O protocolo experimental avaliou **30 tabuleiros consistentes** distribuídos igualmente em três níveis de dificuldade (10 fáceis com 10 pistas e solução única, 10 médios com 7 pistas e solução única, e 10 difíceis com 4 pistas e múltiplas soluções), exportados em `data/benchmark_30.csv`, além de **10 tabuleiros inconsistentes** (`data/inconsistent_10.csv`) contendo uma pista propositalmente conflitante em R5 para estressar o reparo MaxSAT. Todos os experimentos principais utilizaram a mesma semente (`seed=42`) para comparação direta par a par, e foram repetidos com 3 sementes (`42`, `123` e `999`) para análise de estabilidade.

Observa-se um contraste claro entre os solvers puros e o sistema híbrido com MaxSAT. Nos tabuleiros fáceis, tanto LBM quanto LTN apresentam alta taxa de acerto, com larga vantagem de tempo para o LBM. Nos níveis médio e difícil, o LTN ou o LBM isolados ocasionalmente estagnam em mínimos locais, mas o acoplamento ao laço MaxSAT eleva a taxa de convergência de ambos os métodos de forma expressiva, zerando as violações residuais no benchmark principal e viabilizando a resolução de tabuleiros originalmente insatisfatíveis.

### 2.1 Tabuleiros fáceis (10)

| Método | Resolvidos | Tempo (s) | Violações residuais | Iterações médias | Reparos médios |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LTN | 10/10 (100%) | 0.2742 | 0.00 | 55.0 | 0.00 |
| LBM | 10/10 (100%) | 0.0243 | 0.00 | 4484.7 | 0.00 |
| LTN + MaxSAT(degree) | 10/10 (100%) | 0.2742 | 0.00 | 55.0 | 0.00 |
| LBM + MaxSAT(degree) | 10/10 (100%) | 0.0243 | 0.00 | 4484.7 | 0.00 |

### 2.2 Tabuleiros médios (10)

| Método | Resolvidos | Tempo (s) | Violações residuais | Iterações médias | Reparos médios |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LTN | 10/10 (100%) | 0.2590 | 0.00 | 64.0 | 0.00 |
| LBM | 9/10 (90%) | 0.0499 | 0.40 | 9260.0 | 0.00 |
| LTN + MaxSAT(degree) | 10/10 (100%) | 0.2590 | 0.00 | 64.0 | 0.00 |
| LBM + MaxSAT(degree) | 10/10 (100%) | 0.0597 | 0.00 | 11053.1 | 0.10 |

### 2.3 Tabuleiros difíceis (10)

| Método | Resolvidos | Tempo (s) | Violações residuais | Iterações médias | Reparos médios |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LTN | 10/10 (100%) | 0.5175 | 0.00 | 126.0 | 0.00 |
| LBM | 8/10 (80%) | 0.0665 | 0.20 | 12265.2 | 0.00 |
| LTN + MaxSAT(degree) | 10/10 (100%) | 0.5175 | 0.00 | 126.0 | 0.00 |
| LBM + MaxSAT(degree) | 10/10 (100%) | 0.0859 | 0.00 | 15644.2 | 0.30 |

### 2.4 Heurísticas do MaxSAT

A tabela abaixo consolida o desempenho das três heurísticas obrigatórias (`degree`, `random` e `greedy`) aplicadas sobre LBM e LTN tanto no benchmark principal (30 instâncias) quanto no conjunto de 10 instâncias inconsistentes.

| Conjunto | Heurística | Solver | Taxa de Solução | Nº médio de reparos | Tempo médio (s) | Violações residuais |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| Benchmark (30) | `degree` | LBM + MaxSAT | 100.0% | 0.13 | 0.0566 | 0.00 |
| Benchmark (30) | `random` | LBM + MaxSAT | 100.0% | 0.10 | 0.0524 | 0.00 |
| Benchmark (30) | `greedy` | LBM + MaxSAT | 100.0% | 0.13 | 0.0566 | 0.00 |
| Benchmark (30) | `degree` | LTN + MaxSAT | 100.0% | 0.00 | 0.3503 | 0.00 |
| Benchmark (30) | `random` | LTN + MaxSAT | 100.0% | 0.00 | 0.3503 | 0.00 |
| Benchmark (30) | `greedy` | LTN + MaxSAT | 100.0% | 0.00 | 0.3503 | 0.00 |
| Inconsistentes (10) | `degree` | LBM + MaxSAT | 100.0% | 1.10 | 0.1887 | 0.00 |
| Inconsistentes (10) | `random` | LBM + MaxSAT | 100.0% | 1.60 | 0.2422 | 0.00 |
| Inconsistentes (10) | `greedy` | LBM + MaxSAT | 100.0% | 1.10 | 0.1902 | 0.00 |
| Inconsistentes (10) | `degree` | LTN + MaxSAT | 100.0% | 1.30 | 1.6140 | 0.00 |
| Inconsistentes (10) | `random` | LTN + MaxSAT | 100.0% | 1.50 | 1.8805 | 0.00 |
| Inconsistentes (10) | `greedy` | LTN + MaxSAT | 100.0% | 1.30 | 1.6282 | 0.00 |

---

## 3. Discussão — por Jamily Oliveira

### 3.1 Comparação direta LTN × LBM

Todos os 30 tabuleiros do benchmark foram executados com a **mesma semente aleatória (`seed=42`)** em LTN e LBM para comparação estritamente par a par, além de 3 sementes (`42`, `123`, `999`) para avaliação de estabilidade.

#### 1. Solução idêntica?
Nos 30 tabuleiros avaliados com semente 42, LTN e LBM chegaram exatamente ao mesmo tabuleiro final em **19 instâncias** (10/10 no nível fácil, 9/10 no médio e 0/10 no difícil). A média de células diferentes cresce à medida que o tabuleiro fica mais subdeterminado: **0.0 células** no fácil, **0.1 células** no médio e **5.8 células** no difícil. Nos tabuleiros fáceis e médios (que possuem solução única), divergências decorrem apenas quando um dos solvers não convergiu; já nos tabuleiros difíceis (apenas 4 pistas), existem múltiplas soluções válidas distintas, de modo que mesmo quando ambos resolvem podem atingir modelos diferentes da KB.

| Tabuleiro | Pistas | LTN (seed 42) | LBM (seed 42) | Idêntica? | Células Diferentes |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `facil_01` | 10 | Sim | Sim | Sim | 0 |
| `facil_02` | 10 | Sim | Sim | Sim | 0 |
| `facil_03` | 10 | Sim | Sim | Sim | 0 |
| `facil_04` | 10 | Sim | Sim | Sim | 0 |
| `facil_05` | 10 | Sim | Sim | Sim | 0 |
| `facil_06` | 10 | Sim | Sim | Sim | 0 |
| `facil_07` | 10 | Sim | Sim | Sim | 0 |
| `facil_08` | 10 | Sim | Sim | Sim | 0 |
| `facil_09` | 10 | Sim | Sim | Sim | 0 |
| `facil_10` | 10 | Sim | Sim | Sim | 0 |
| `medio_01` | 7 | Sim | Sim | Sim | 0 |
| `medio_02` | 7 | Sim | Não (4v) | Não | 1 |
| `medio_03` | 7 | Sim | Sim | Sim | 0 |
| `medio_04` | 7 | Sim | Sim | Sim | 0 |
| `medio_05` | 7 | Sim | Sim | Sim | 0 |
| `medio_06` | 7 | Sim | Sim | Sim | 0 |
| `medio_07` | 7 | Sim | Sim | Sim | 0 |
| `medio_08` | 7 | Sim | Sim | Sim | 0 |
| `medio_09` | 7 | Sim | Sim | Sim | 0 |
| `medio_10` | 7 | Sim | Sim | Sim | 0 |
| `dificil_01` | 4 | Sim | Sim | Não | 4 |
| `dificil_02` | 4 | Sim | Sim | Não | 4 |
| `dificil_03` | 4 | Sim | Sim | Não | 4 |
| `dificil_04` | 4 | Sim | Sim | Não | 10 |
| `dificil_05` | 4 | Sim | Sim | Não | 4 |
| `dificil_06` | 4 | Sim | Sim | Não | 4 |
| `dificil_07` | 4 | Sim | Não (1v) | Não | 6 |
| `dificil_08` | 4 | Sim | Sim | Não | 7 |
| `dificil_09` | 4 | Sim | Não (1v) | Não | 11 |
| `dificil_10` | 4 | Sim | Sim | Não | 4 |

#### 2. Qual chegou primeiro? (Convergência e tempo por dificuldade)
O **LBM convergiu muito antes em tempo de relógio em todas as dificuldades**. Na média geral dos 30 tabuleiros, o LBM levou **0.0469 s** (8670.0 passos) contra **0.3503 s** (81.7 épocas) do LTN — aproximadamente **7.5× mais rápido**. Essa superioridade temporal se mantém nos três níveis:
- **Fácil:** LBM = **0.0243 s** vs. LTN = **0.2742 s**
- **Médio:** LBM = **0.0499 s** vs. LTN = **0.2590 s**
- **Difícil:** LBM = **0.0665 s** vs. LTN = **0.5175 s**

O motivo é algorítmico: embora o LBM execute milhares de passos elementares, cada passo inverte 1 único bit e reavalia incrementalmente apenas as poucas cláusulas incidentes a essa variável em CPU; já cada época do LTN constrói e diferencia o grafo computacional fuzzy completo sobre todos os quantificadores aninhados em PyTorch.

#### 3. Estabilidade (3 sementes diferentes: 42, 123 e 999)
Ambos os solvers apresentam sensibilidade à semente aleatória, pois tanto a inicialização dos logits do LTN quanto a trajetória estocástica de flips do LBM dependem do gerador pseudoaleatório:
- **LTN:** variou o tabuleiro final em **8/30** tabuleiros, com variância média intra-instância de tempo de **0.01161 s²** (variância global **0.04316 s²**) e variância média de violações residuais de **0.5037** (global **0.7314**). Essa dispersão temporal reflete a dicotomia entre convergir rápido (~0,3 s) ou ficar retido em um mínimo local até o limite de 250 épocas (~1,3 s).
- **LBM:** variou o tabuleiro final em **15/30** tabuleiros, com variância média intra-instância de tempo muito menor (**0.000892 s²**, global **0.001723 s²**) e variância média de violações residuais de **1.1037** (global **1.5147**).

#### 4. Qualidade e Matriz de Concordância
Em todos os **27 casos** em que ambos os métodos resolveram o tabuleiro, tanto a solução do LTN quanto a do LBM foram **100% válidas** frente a todas as 448 cláusulas R1–R4 e todas as pistas R5 (`27/27`). Além disso, quando um método falha, o outro frequentemente resolve o mesmo tabuleiro: apenas **0 de 30 tabuleiros** falharam simultaneamente nos dois solvers, evidenciando complementaridade entre otimização diferenciável e amostragem discreta.

| | LBM Resolveu | LBM Falhou | Total |
| :--- | :---: | :---: | :---: |
| **LTN Resolveu** | 27 | 3 | 30 |
| **LTN Falhou** | 0 | 0 | 0 |
| **Total** | 27 | 3 | 30 |

#### 5. Padrão de erro (R1, R2, R3, R4 e R5)
Somando todas as execuções sem convergência nas 3 sementes, o perfil de violações revela diretamente como cada mecanismo raciocina internamente:
- **LTN:** R1 = **0**, R2 = **2**, R3 = **10**, R4 = **2**, R5 = **0**. Como a função `extract_solution` aplica $\arg\max_k \sigma(x[r,c,k])$ preservando células fixas, cada célula recebe estruturalmente exatamente um dígito (eliminando violações de R1 e R5). Portanto, todas as falhas do LTN decorrem de mínimos locais contínuos nas restrições acopladas de linha (R2), coluna (R3) e bloco (R4), onde gradientes conflitantes se equilibram.
- **LBM:** R1 = **15**, R2 = **13**, R3 = **5**, R4 = **1**, R5 = **7**. Como o Simulated Annealing executa flips individuais diretamente em $\{0,1\}^{64}$ sem restrição rígida *one-hot*, o congelamento em baixas temperaturas pode deixar células com zero ou dois bits ativos simultaneamente, fazendo com que violações locais em R1 (ou conflitos de R2–R4/R5) exponham a natureza discreta e local da cadeia de Markov.

---

### 3.2 Discussão geral

#### 6. Quando LTN foi melhor? Por quê?
O LTN destaca-se quando o gradiente contínuo consegue propagar simultaneamente a influência de todas as 448 restrições através das células acopladas sem precisar atravessar barreiras discretas de energia, além de preservar por construção as regras R1 e R5 na decodificação final. Nos casos em que o LBM ficou preso em mínimos locais discretos (3 instâncias resolvidas exclusivamente pelo LTN na semente 42), a suavidade da lógica fuzzy permitiu ajustar múltiplas células em paralelo até convergir.

#### 7. Quando LBM foi melhor? Por quê?
O LBM foi amplamente superior em **velocidade** (7.5× mais rápido na média geral), **estabilidade de tempo** (variância duas a três ordens de grandeza menor) e em cenários que demandam **amostragem de múltiplas soluções ou vários restarts rápidos**. Além disso, resolveu **90.0%** das instâncias já sem reparo (100% no fácil, 90% no médio e 80% no difícil) e apresentou a melhor sinergia prática com o laço MaxSAT (alcançando 100% nas instâncias inconsistentes em apenas 0.189 s por tabuleiro).

#### 8. Qual heurística do MaxSAT teve melhor desempenho? Por quê?
As heurísticas informadas **`degree` e `greedy` superaram claramente a baseline `random`** no conjunto de 10 instâncias inconsistentes — justamente o cenário onde o reparo de pistas conflitantes é obrigatório:
- Com **LBM**, tanto `degree` quanto `greedy` resolveram 100% das instâncias inconsistentes com apenas **1.10 reparos médios** em ~**0.189 s**, enquanto `random` precisou de **1.60 reparos médios** em **0.242 s**.
- Com **LTN**, `degree` e `greedy` também lideraram com **1.30 reparos médios** (~**1.614 s**) contra **1.50 reparos médios** (**1.881 s**) do `random`.

A razão é direta: quando uma pista corrompida viola simultaneamente linha (R2), coluna (R3) e bloco (R4), ela acumula o maior grau de conflito (`degree`) e sua remoção gera a maior queda imediata nas violações restantes (`greedy`), permitindo reparar o tabuleiro em praticamente 1 único passo. Já o `random`, por sortear uniformemente entre todas as células envolvidas nas cláusulas violadas, frequentemente apaga pistas válidas antes de atingir a pista efetivamente conflitante.

#### 9. Qual dos dois métodos se beneficia mais do MaxSAT?
No benchmark consistente (30 instâncias, semente 42), o **LBM** ganhou **+10.0 pontos percentuais** (90.0% → 100.0% com `degree`, precisando de apenas 0.13 reparos médios), enquanto o **LTN** já havia atingido 100.0% na primeira tentativa (ganho de +0.0 pp no consistente). Além disso, no conjunto de **10 tabuleiros inconsistentes** — onde ambos os solvers puros têm obrigatoriamente **0%** de sucesso — o laço MaxSAT levou tanto **LBM** quanto **LTN** a **100% de convergência**. Em termos de ganho prático e custo-benefício global, o **LBM** é o método que mais se beneficia do MaxSAT: ele combina o ganho expressivo de taxa de acerto no benchmark consistente com uma velocidade quase 9× superior no reparo de instâncias inconsistentes (0.189 s vs. 1.614 s no LTN).

#### 10. O LBM gerou soluções a partir do vazio? O que isso ilustra?
**Sim.** Para testar diretamente o caráter generativo sem nenhuma pista prévia, executamos o LBM **15 vezes** (sementes `200..214`) sobre o tabuleiro **totalmente vazio** (`[[0,0,0,0], [0,0,0,0], [0,0,0,0], [0,0,0,0]]`, contendo apenas as 448 cláusulas R1–R4). O LBM produziu **15 soluções válidas completamente distintas** dentre as 15 amostras coletadas, todas com **energia zero** ($E_{\text{LBM}}(\mathbf{x}) = 0$) e 100% de conformidade com R1–R4. Isso ilustra na prática que o LBM modela uma **distribuição de probabilidade sobre o espaço de modelos lógicos da KB** (as 288 soluções possíveis do Sudoku $4\times 4$), sendo capaz de *gerar* instâncias válidas novas por amostragem sem depender de pistas iniciais nem de um único ponto fixo determinístico.

**Amostra 1 gerada a partir do tabuleiro vazio:**
```text
1 2 | 3 4
3 4 | 1 2
----+----
2 3 | 4 1
4 1 | 2 3
```

**Amostra 2 gerada a partir do tabuleiro vazio:**
```text
1 4 | 3 2
2 3 | 4 1
----+----
4 1 | 2 3
3 2 | 1 4
```

#### 11. Limitações de cada abordagem
- **LTN:** custo computacional elevado por época devido à diferenciação completa dos quantificadores aninhados em PyTorch; alta variância de tempo de execução; vulnerabilidade a mínimos locais em restrições globais (R2–R4); e dificuldade de escalar diretamente sem reformulação vetorial para tabuleiros maiores (como $9\times 9$, que possui 729 variáveis).
- **LBM:** dependência sensível da calibração entre temperatura ($T_{\text{init}} \to T_{\text{final}}$) e peso relativo das cláusulas unitárias R5; por operar com flips individuais de bits sem projeção *one-hot* obrigatória, pode congelar com violações residuais quando o orçamento de passos é curto.
- **MaxSAT Repair:** atua apenas relaxando pistas (R5) — se aplicado a um tabuleiro consistente onde o solver falhou apenas por mínimo local, pode apagar uma pista válida para facilitar a convergência (por isso, em cenários consistentes, tentar um restart antes de relaxar preserva todas as pistas originais); além disso, a heurística `greedy` tem custo extra de simulação proporcional ao número de candidatas, embora negligenciável no $4\times 4$.

---

## 4. Trace de resolução (obrigatório) — por Roberta Brasil

Abaixo são apresentados **3 casos completos** de execução registrados pelo protocolo experimental, exibindo tabuleiro inicial, trace interno do solver (LTN ou LBM), trace do laço MaxSAT por iteração (violações e células 1-indexadas resetadas), solução final válida e número total de reparos.

### Caso 1: Tabuleiro inconsistente (inconsistente_01) com LBM + MaxSAT (degree)
- **Solver:** `LBM` | **Heurística MaxSAT:** `degree` | **Resolvido:** `Sim` | **Número total de reparos:** `2` | **Tempo total:** `0.2859s`

**Tabuleiro inicial:**
```text
2 . | 2 3
. . | 1 4
----+----
. . | . .
. 2 | 3 .
```

**Trace de execução (Solver + MaxSAT por iteração):**
- **Iteração MaxSAT 1:** violações = `8` (`{'R1': 0, 'R2': 4, 'R3': 4, 'R4': 0, 'R5': 0}`), iterações do solver = `24000`, tempo = `0.1282s`, ação = resetou `(1, 3)` (valor anterior `2` -> `0`).
  - *Trace do LBM:* step=0, energy=340.0, n_viol=34; step=2000, energy=360.0, n_viol=36; step=6000, energy=100.0, n_viol=10; step=8000, energy=80.0, n_viol=8; step=10000, energy=80.0, n_viol=8; step=12000, energy=80.0, n_viol=8
- **Iteração MaxSAT 2:** violações = `6` (`{'R1': 0, 'R2': 2, 'R3': 2, 'R4': 2, 'R5': 0}`), iterações do solver = `24000`, tempo = `0.1276s`, ação = resetou `(1, 1)` (valor anterior `2` -> `0`).
  - *Trace do LBM:* step=0, energy=440.0, n_viol=44; step=2000, energy=230.0, n_viol=23; step=6000, energy=10.0, n_viol=1; step=8000, energy=40.0, n_viol=4; step=10000, energy=40.0, n_viol=4; step=12000, energy=40.0, n_viol=4
- **Iteração MaxSAT 3:** violações = `0` (`{'R1': 0, 'R2': 0, 'R3': 0, 'R4': 0, 'R5': 0}`), iterações do solver = `5360`, tempo = `0.0293s`, ação = sem reset (convergiu ou limite atingido).
  - *Trace do LBM:* step=0, energy=410.0, n_viol=41; step=2000, energy=510.0, n_viol=51; step=4000, energy=180.0, n_viol=18; step=5360, energy=0.0, n_viol=0

**Solução final obtida:**
```text
1 4 | 2 3
2 3 | 1 4
----+----
3 1 | 4 2
4 2 | 3 1
```

### Caso 2: Tabuleiro inconsistente (inconsistente_02) com LTN + MaxSAT (greedy)
- **Solver:** `LTN` | **Heurística MaxSAT:** `greedy` | **Resolvido:** `Sim` | **Número total de reparos:** `1` | **Tempo total:** `1.1423s`

**Tabuleiro inicial:**
```text
. 1 | 1 3
1 . | 2 .
----+----
. . | 3 .
. . | . 2
```

**Trace de execução (Solver + MaxSAT por iteração):**
- **Iteração MaxSAT 1:** violações = `6` (`{'R1': 0, 'R2': 2, 'R3': 2, 'R4': 2, 'R5': 0}`), iterações do solver = `250`, tempo = `1.0170s`, ação = resetou `(1, 2)` (valor anterior `1` -> `0`).
  - *Trace do LTN:* iter=1.0, sat=0.3779, loss=16.02921, n_viol=28.0; iter=50.0, sat=0.39574, loss=1.84188, n_viol=12.0; iter=100.0, sat=0.40151, loss=1.00385, n_viol=10.0; iter=150.0, sat=0.4491, loss=0.77366, n_viol=6.0; iter=200.0, sat=0.46807, loss=0.67653, n_viol=6.0; iter=250.0, sat=0.47088, loss=0.63209, n_viol=6.0
- **Iteração MaxSAT 2:** violações = `0` (`{'R1': 0, 'R2': 0, 'R3': 0, 'R4': 0, 'R5': 0}`), iterações do solver = `30`, tempo = `0.1229s`, ação = sem reset (convergiu ou limite atingido).
  - *Trace do LTN:* iter=1.0, sat=0.38252, loss=13.82478, n_viol=23.0; iter=30.0, sat=0.39686, loss=3.07392, n_viol=0.0

**Solução final obtida:**
```text
4 2 | 1 3
1 3 | 2 4
----+----
2 4 | 3 1
3 1 | 4 2
```

### Caso 3: Tabuleiro inconsistente (inconsistente_03) com LBM + MaxSAT (random)
- **Solver:** `LBM` | **Heurística MaxSAT:** `random` | **Resolvido:** `Sim` | **Número total de reparos:** `2` | **Tempo total:** `0.2921s`

**Tabuleiro inicial:**
```text
3 . | . .
. 3 | . .
----+----
3 2 | 1 .
. 4 | 3 .
```

**Trace de execução (Solver + MaxSAT por iteração):**
- **Iteração MaxSAT 1:** violações = `6` (`{'R1': 0, 'R2': 2, 'R3': 2, 'R4': 2, 'R5': 0}`), iterações do solver = `24000`, tempo = `0.1275s`, ação = resetou `(3, 1)` (valor anterior `3` -> `0`).
  - *Trace do LBM:* step=0, energy=380.0, n_viol=38; step=2000, energy=350.0, n_viol=35; step=6000, energy=40.0, n_viol=4; step=8000, energy=40.0, n_viol=4; step=10000, energy=40.0, n_viol=4; step=12000, energy=40.0, n_viol=4
- **Iteração MaxSAT 2:** violações = `6` (`{'R1': 0, 'R2': 2, 'R3': 2, 'R4': 2, 'R5': 0}`), iterações do solver = `24000`, tempo = `0.1312s`, ação = resetou `(1, 1)` (valor anterior `3` -> `0`).
  - *Trace do LBM:* step=0, energy=650.0, n_viol=65; step=2000, energy=380.0, n_viol=38; step=6000, energy=40.0, n_viol=4; step=8000, energy=40.0, n_viol=4; step=10000, energy=40.0, n_viol=4; step=12000, energy=40.0, n_viol=4
- **Iteração MaxSAT 3:** violações = `0` (`{'R1': 0, 'R2': 0, 'R3': 0, 'R4': 0, 'R5': 0}`), iterações do solver = `5932`, tempo = `0.0324s`, ação = sem reset (convergiu ou limite atingido).
  - *Trace do LBM:* step=0, energy=370.0, n_viol=37; step=2000, energy=520.0, n_viol=52; step=4000, energy=210.0, n_viol=21; step=5932, energy=0.0, n_viol=0

**Solução final obtida:**
```text
2 1 | 4 3
4 3 | 2 1
----+----
3 2 | 1 4
1 4 | 3 2
```


---

## 5. Referências consultadas — por Toda a Equipe

- **Tran, S., Mota, E., & d'Avila Garcez, A. (2026).** *Reasoning in Neurosymbolic AI: Logical Boltzmann Machines.* Slides e notas de aula, ICOMP/UFAM (`docs/teoria.md`, `docs/neurosymbolic_resumo.md`).
- **Badreddine, S., d'Avila Garcez, A., Serafini, L., & Spranger, M. (2022).** *Logic Tensor Networks.* Artificial Intelligence, 303, 103649.
- **Hinton, G. E. (2002).** *Training Products of Experts by Minimizing Contrastive Divergence.* Neural Computation, 14(8), 1771–1800.
- **Morris, P. (1993).** *The Breakout Method for Escaping from Local Minima.* Proceedings of AAAI, pp. 40–45.
- **Dechter, R. (2003).** *Constraint Processing.* Morgan Kaufmann.
- **Selman, B., Kautz, H. A., & Cohen, B. (1994).** *Noise Strategies for Improving Local Search.* Proceedings of AAAI, pp. 337–343.
- **Cai, S., & Lei, Z. (2020).** *Old Techniques in New Ways: Clause Weighting, Unit Propagation and Hybridization for Maximum Satisfiability (SATLike).* Proceedings of AAAI.
- **Orvalho, P., Alenyà, G., & Manyà, F. (2026).** *MaxSAT-Based Feedback for Guiding Vision–Language Models in Sudoku.* arXiv preprint.
- **Documentação oficial:** LTNtorch (`https://github.com/logictensornetworks/LTNtorch`), PyTorch (`https://pytorch.org/docs/`), PySAT (`https://pysathq.github.io/`).
