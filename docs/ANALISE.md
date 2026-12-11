# Análise Crítica — Trabalho 3: Sudoku 4×4 com LTN, LBM e MaxSAT

## 1. Formulação da Base de Conhecimento (KB) e Arquitetura das Abordagens

O problema do Sudoku 4×4 foi modelado sobre 64 variáveis proposicionais $x_{r,c,k}$ com $(r, c, k) \in \{1..4\}^3$, indicando que a célula $(r, c)$ recebe o dígito $k$. As regras estruturais **R1** (exatamente um valor por célula), **R2** (cada dígito uma vez por linha), **R3** (cada dígito uma vez por coluna) e **R4** (cada dígito uma vez por bloco $2\times 2$) foram traduzidas para Forma Normal Conjuntiva (CNF). Cada regra contribui com $16 \times (1 + \binom{4}{2}) = 112$ cláusulas, totalizando exatamente **448 cláusulas rígidas** (*hard clauses*). As pistas iniciais do tabuleiro formam a regra **R5**, adicionando uma cláusula unitária $x_{r,c,k^*}$ por célula preenchida (*soft clauses* no contexto do MaxSAT).

Sobre exatamente essa mesma base de conhecimento, foram implementados três mecanismos distintos de raciocínio neuro-simbólico:

1. **LTN (Logic Tensor Networks — diferenciação):** o predicado $x(r, c, k)$ é parametrizado por um tensor treinável de logits em $\mathbb{R}^{4\times 4\times 4}$ mapeado para $[0, 1]$ via função sigmoide. As regras R1–R4 são traduzidas para lógica fuzzy de produto em `LTNtorch` (`NotStandard`, `AndProd`, `ImpliesReichenbach`, `AggregPMeanError` com $p=4$ para $\forall$ e `AggregPMean` com $p=2$ para $\exists$). A otimização minimiza $\mathcal{L} = 1 - \text{SatAgg}(R_1, R_2, R_3, R_4) + \lambda \mathcal{L}_{\text{prefilled}}$ com $\lambda=5.0$ via Adam ($\text{lr}=0.05$, até 250 épocas). A escolha de $p=4$ no agregador universal mostrou-se decisiva durante a calibração: valores menores como $p=2$ diluem o gradiente de poucas violações entre as 448 cláusulas, prendendo o solver em mínimos locais.
2. **LBM (Logical Boltzmann Machines — amostragem):** cada cláusula $C_i$ da KB gera um termo de energia não negativo $\phi_i(\mathbf{x}) = \prod_{\ell \in C_i}(1 - \text{val}_{\mathbf{x}}(\ell))$, somado na energia estendida $E_{\text{LBM}}(\mathbf{x}) = \lambda \sum_i \phi_i(\mathbf{x})$ com peso ampliado para R5. A distribuição de Boltzmann $p(\mathbf{x}) \propto e^{-E_{\text{LBM}}(\mathbf{x})/T}$ concentra probabilidade nos estados que satisfazem a KB. A inferência amostra dessa distribuição por Simulated Annealing (Metropolis-Hastings) sobre flips de variáveis em $\{0,1\}^{64}$ com atualização incremental de $\Delta E$ e reaquecimento periódico.
3. **MaxSAT Repair (raciocínio simbólico iterativo):** quando LTN ou LBM encerram com violações ($v > 0$), o módulo simbólico identifica as cláusulas violadas e trata R5 como cláusulas relaxáveis. A heurística (`degree`, `random` ou `greedy`) seleciona uma pista $T'[r][c] := 0$ para relaxar e re-invoca o solver até atingir $v = 0$ ou `max_iter`.

## 2. Por que o LBM é um Modelo Generativo?

Uma Máquina de Boltzmann Restrita (RBM) define uma distribuição de probabilidade conjunta explícita sobre configurações visíveis e latentes por meio de uma função de energia. Uma **Logical Boltzmann Machine (LBM)** estende essa formulação incorporando restrições lógicas diretamente à energia: cada cláusula violada acrescenta uma penalidade $\phi_i(\mathbf{x}) > 0$, enquanto qualquer atribuição $\mathbf{x}$ que satisfaça todas as cláusulas possui energia mínima $E_{\text{LBM}}(\mathbf{x}) = 0$.

Como consequência direta de $p(\mathbf{x}) \propto e^{-E_{\text{LBM}}(\mathbf{x})/T}$, os modelos lógicos da KB correspondem aos modos de máxima probabilidade da distribuição. Diferentemente de um classificador discriminativo ou de um otimizador determinístico que busca um único ponto fixo, **raciocinar em um LBM equivale a amostrar da distribuição de probabilidade enviesada pela lógica**, ou seja, *gerar* configurações válidas compatíveis com as restrições.

Para comprovar empiricamente esse comportamento, executamos o LBM 15 vezes (com sementes distintas) sobre um tabuleiro subdeterminado contendo apenas uma pista ($T_{1,1} = 1$). A amostragem produziu **10 soluções válidas distintas** dentre as 15 amostras coletadas, todas satisfazendo 100% das 448 cláusulas R1–R4 e a pista inicial. Isso demonstra que o LBM não memoriza uma única resposta, mas captura a distribuição sobre o conjunto de modelos válidos da KB.

## 3. Resultados Experimentais

O protocolo experimental avaliou **30 instâncias** divididas em três dificuldades (10 fáceis com 10 pistas, 10 médias com 7 pistas e 10 difíceis com 4 pistas), além de **10 instâncias inconsistentes** construídas com conflitos explícitos entre pistas para estressar o reparo MaxSAT.

### 3.1 Comparação Direta LTN × LBM (Par a Par com Mesma Semente)

Todos os 30 tabuleiros foram executados com a mesma semente aleatória (`seed=42`) no LTN e no LBM, e depois repetidos com 3 sementes distintas (`42`, `123`, `999`) para análise de estabilidade.

#### 1. Solução idêntica?
Nos 30 tabuleiros avaliados com semente 42, LTN e LBM chegaram exatamente ao mesmo tabuleiro final em **11 instâncias** (9/10 no nível fácil, 2/10 no médio e 0/10 no difícil). A média de células diferentes cresce rapidamente com a dificuldade: **0,3 células** no fácil, **3,5 células** no médio e **7,6 células** no difícil. No nível fácil, quando ambos resolvem, a solução é única e portanto idêntica; no nível médio e difícil, as divergências refletem tanto falhas parciais de um dos métodos quanto a existência de múltiplas soluções válidas em tabuleiros com apenas 4 pistas.

| Tabuleiro | Pistas | LTN (seed 42) | LBM (seed 42) | Idêntica? | Células Diferentes |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `facil_01` | 10 | Sim | Sim | Sim | 0 |
| `facil_02` | 10 | Sim | Sim | Sim | 0 |
| `facil_03` | 10 | Sim | Sim | Sim | 0 |
| `facil_04` | 10 | Não (6v) | Sim | Não | 3 |
| `facil_05` | 10 | Sim | Sim | Sim | 0 |
| `facil_06` | 10 | Sim | Sim | Sim | 0 |
| `facil_07` | 10 | Sim | Sim | Sim | 0 |
| `facil_08` | 10 | Sim | Sim | Sim | 0 |
| `facil_09` | 10 | Sim | Sim | Sim | 0 |
| `facil_10` | 10 | Sim | Sim | Sim | 0 |
| `medio_01` | 7 | Sim | Sim | Sim | 0 |
| `medio_02` | 7 | Sim | Não (4v) | Não | 2 |
| `medio_03` | 7 | Sim | Não (1v) | Não | 4 |
| `medio_04` | 7 | Não (4v) | Não (1v) | Não | 8 |
| `medio_05` | 7 | Sim | Não (4v) | Não | 3 |
| `medio_06` | 7 | Sim | Sim | Sim | 0 |
| `medio_07` | 7 | Sim | Não (2v) | Não | 4 |
| `medio_08` | 7 | Não (6v) | Sim | Não | 5 |
| `medio_09` | 7 | Não (6v) | Não (1v) | Não | 4 |
| `medio_10` | 7 | Não (4v) | Não (1v) | Não | 5 |
| `dificil_01` | 4 | Sim | Não (1v) | Não | 10 |
| `dificil_02` | 4 | Sim | Não (4v) | Não | 5 |
| `dificil_03` | 4 | Não (6v) | Não (4v) | Não | 12 |
| `dificil_04` | 4 | Sim | Não (4v) | Não | 8 |
| `dificil_05` | 4 | Não (6v) | Sim | Não | 10 |
| `dificil_06` | 4 | Sim | Não (4v) | Não | 4 |
| `dificil_07` | 4 | Sim | Não (4v) | Não | 7 |
| `dificil_08` | 4 | Sim | Não (4v) | Não | 9 |
| `dificil_09` | 4 | Não (6v) | Sim | Não | 4 |
| `dificil_10` | 4 | Não (6v) | Sim | Não | 7 |

#### 2. Qual convergiu primeiro?
O **LBM convergiu muito antes em tempo de relógio em todas as dificuldades**. Na média geral dos 30 tabuleiros, o LBM levou **0.0242 s** (3745.4 passos) contra **0.6635 s** (117.0 épocas) do LTN — cerca de **27.4× mais rápido**. Essa vantagem se mantém em todos os níveis: no fácil (0.0093 s vs. 0.5316 s), no médio (0.0293 s vs. 0.7234 s) e no difícil (0.0340 s vs. 0.7354 s). Embora o LBM execute mais iterações elementares, cada passo avalia incrementalmente apenas as cláusulas incidentes a 1 bit em CPU, enquanto cada época do LTN constrói e diferencia o grafo computacional fuzzy completo sobre todas as combinações quantificadas em PyTorch. Em compensação, a **taxa de solução** sem reparo inverte conforme a dificuldade sobe: LBM vence no fácil (100% vs. 90%), mas o LTN supera o LBM no médio (60% vs. 30%) e no difícil (60% vs. 30%).

#### 3. Estabilidade (3 sementes diferentes: 42, 123 e 999)
Ambos os métodos apresentam sensibilidade à semente aleatória, porém com perfis distintos. As soluções do **LTN variaram em 20/30 tabuleiros**, com variância média intra-instância de tempo igual a **0.14599 s²** (variância global 0.24331 s²) e variância média de violações residuais igual a **4.6519** (global 7.6943). As soluções do **LBM variaram em 18/30 tabuleiros**, com variância média de tempo muito menor (**0.000103 s²**, global 0.000186 s²) e variância média de violações residuais de **1.3926** (global 2.5032). A maior variância de tempo no LTN decorre da grande diferença entre convergir cedo (~0,25 s) ou esgotar todas as 250 épocas (~1,35 s) em um mínimo local.

#### 4. Qualidade e Matriz de Concordância
Em todos os **11 casos** em que ambos os métodos resolveram o tabuleiro, as duas soluções foram **100% válidas** contra todas as cláusulas da KB (11/11). Quando um falha, o outro frequentemente resolve: apenas **4 dos 30 tabuleiros** falharam simultaneamente nos dois solvers, evidenciando forte complementaridade entre diferenciação contínua e amostragem discreta.

| | LBM Resolveu | LBM Falhou | Total |
| :--- | :---: | :---: | :---: |
| **LTN Resolveu** | 11 | 10 | 21 |
| **LTN Falhou** | 5 | 4 | 9 |
| **Total** | 16 | 14 | 30 |

#### 5. Padrão de Erro (R1, R2, R3, R4 e R5)
O padrão de violações nas execuções que falharam (somando as 3 sementes) revela diretamente a natureza de cada mecanismo de raciocínio:
- **LTN:** R1 = **0**, R2 = **62**, R3 = **56**, R4 = **36**, R5 = **0**. Como a solução é extraída por $k^* = \arg\max_k \sigma(x[r,c,k])$, cada célula recebe estruturalmente exatamente um dígito, eliminando violações de R1; e o termo $\lambda \mathcal{L}_{\text{prefilled}}$ mantém R5 zerado. As falhas do LTN ocorrem exclusivamente por mínimos locais nas restrições estruturais globais de linha (R2), coluna (R3) e bloco (R4), onde gradientes conflitantes de células acopladas se cancelam.
- **LBM:** R1 = **39**, R2 = **13**, R3 = **19**, R4 = **1**, R5 = **10**. Como o Simulated Annealing opera por flips individuais sobre $\{0,1\}^{64}$ sem projeção *one-hot* obrigatória, o estado congelado em baixas temperaturas frequentemente retém células com zero ou dois bits ativos (**R1 domina com 39 violações**), além de conflitos residuais em R3 (19), R2 (13) e R5 (10).

### 3.2 Avaliação do MaxSAT Repair e Comparação das Três Heurísticas

Integrar o laço simbólico MaxSAT elevou drasticamente a taxa de sucesso de ambos os solvers: no benchmark principal (30 instâncias), **LBM + MaxSAT** saltou de 53,3% para **100%** com todas as três heurísticas, exigindo em média apenas 0,63–0,70 reparos e ~0,040 s por tabuleiro; **LTN + MaxSAT** saltou de 70,0% para **100%** nas três heurísticas com 0,50 reparos médios e ~1,03 s.

Nas **10 instâncias inconsistentes** (onde não existe solução sem relaxar ao menos uma pista conflitante em R5), o laço MaxSAT demonstrou seu papel central: com LBM, todas as heurísticas alcançaram **100%** de reparo bem-sucedido (`random`: 1.50 reparos em 0.0725 s; `greedy`: 1.60 reparos em 0.0792 s; `degree`: 1.70 reparos em 0.0804 s). Com LTN, `random` atingiu 100% (1.60 reparos) enquanto `degree` e `greedy` atingiram 90% (1.50 reparos) dentro do teto de 4 iterações. Como `degree` e `greedy` são determinísticos sobre o conjunto de violações, eles identificam prontamente pistas em conflito direto, enquanto `random` pode escapar ocasionalmente de simetrias onde a pista de maior grau gera outro mínimo local para o gradiente.

## 4. Comparação Crítica das Três Abordagens

As três abordagens ocupam pontos complementares no espectro neuro-simbólico. O **LTN** oferece boa taxa de solução em instâncias restritas de média e alta dificuldade (60% vs. 30% do LBM) graças ao gradiente contínuo que propaga informações simultaneamente por todas as cláusulas, mas sofre com custo computacional ~27× maior por execução e suscetibilidade a mínimos locais em R2–R4. O **LBM** destaca-se pela velocidade (milissegundos por amostra), baixa variância temporal e natureza generativa genuína, sendo ideal quando se deseja amostrar múltiplas soluções ou executar múltiplos restarts; sua limitação central no modo *bit-flip* puro é ficar preso em violações de R1 quando a temperatura cai rápido demais. Por fim, o **MaxSAT Repair** fecha a lacuna simbólica: ao inspecionar exatamente quais cláusulas falharam e relaxar pistas seletivamente, transforma solvers aproximados (LTN ou LBM) em um sistema híbrido capaz de atingir 100% de convergência no benchmark e de lidar com bases inconsistentes onde métodos puramente neurais ou de amostragem não conseguem zerar a energia.

## 5. Rastros Completos de Resolução (Traces)

Abaixo são apresentados três casos completos de execução com tabuleiro inicial, trace do solver base, trace do laço MaxSAT por iteração e solução final válida.

### Caso 1: Tabuleiro inconsistente (inconsistente_01) com LBM + MaxSAT (degree)
- **Solver:** `LBM` | **Heurística MaxSAT:** `degree` | **Resolvido:** `Sim` | **Reparos:** `1` | **Tempo total:** `0.0474s`

**Tabuleiro inicial:**
```text
2 . | 2 3
. . | 1 4
----+----
. . | . .
. 2 | 3 .
```

**Trace de execução (Solver + MaxSAT por iteração):**
- **Iteração MaxSAT 1:** violações = `1` (`{'R1': 0, 'R2': 0, 'R3': 0, 'R4': 0, 'R5': 1}`), iterações do solver = `6000`, tempo = `0.0384s`, ação = resetou célula `(0, 0)` (valor anterior `2` -> `0`).
  - *Trace do LBM:* step=0.0, temp=2.5, energy=21.0, violations=21.0; step=1000.0, temp=0.4472, energy=6.0, violations=6.0; step=3000.0, temp=0.3354, energy=8.0, violations=8.0; step=4000.0, temp=1.875, energy=8.0, violations=8.0; step=5000.0, temp=0.3354, energy=8.0, violations=8.0; step=6000.0, temp=1.875, energy=8.0, violations=8.0
- **Iteração MaxSAT 2:** violações = `0` (`{'R1': 0, 'R2': 0, 'R3': 0, 'R4': 0, 'R5': 0}`), iterações do solver = `1041`, tempo = `0.0073s`, ação = sem reset (convergiu ou limite atingido).
  - *Trace do LBM:* step=0.0, temp=2.5, energy=21.0, violations=21.0; step=1000.0, temp=0.4472, energy=8.0, violations=8.0; step=1041.0, temp=0.4167, energy=0.0, violations=0.0

**Solução final obtida:**
```text
1 4 | 2 3
2 3 | 1 4
----+----
3 1 | 4 2
4 2 | 3 1
```

### Caso 2: Tabuleiro inconsistente (inconsistente_02) com LTN + MaxSAT (greedy)
- **Solver:** `LTN` | **Heurística MaxSAT:** `greedy` | **Resolvido:** `Sim` | **Reparos:** `1` | **Tempo total:** `1.5035s`

**Tabuleiro inicial:**
```text
. 1 | 1 3
1 . | 2 .
----+----
. . | 3 .
. . | . 2
```

**Trace de execução (Solver + MaxSAT por iteração):**
- **Iteração MaxSAT 1:** violações = `6` (`{'R1': 0, 'R2': 2, 'R3': 2, 'R4': 2, 'R5': 0}`), iterações do solver = `250`, tempo = `1.2764s`, ação = resetou célula `(0, 1)` (valor anterior `1` -> `0`).
  - *Trace do LTN:* epoch=1.0, loss=1.85595, sat=0.37789, violations=44.0; epoch=50.0, loss=0.71402, sat=0.38718, violations=10.0; epoch=100.0, loss=0.60744, sat=0.42317, violations=6.0; epoch=150.0, loss=0.57392, sat=0.44138, violations=6.0; epoch=200.0, loss=0.56064, sat=0.44849, violations=6.0; epoch=250.0, loss=0.55473, sat=0.45136, violations=6.0
- **Iteração MaxSAT 2:** violações = `0` (`{'R1': 0, 'R2': 0, 'R3': 0, 'R4': 0, 'R5': 0}`), iterações do solver = `40`, tempo = `0.2217s`, ação = sem reset (convergiu ou limite atingido).
  - *Trace do LTN:* epoch=1.0, loss=1.92937, sat=0.38251, violations=39.0; epoch=40.0, loss=0.77866, sat=0.39022, violations=0.0

**Solução final obtida:**
```text
4 2 | 1 3
1 3 | 2 4
----+----
2 4 | 3 1
3 1 | 4 2
```

### Caso 3: Tabuleiro difícil (dificil_03) com LTN + MaxSAT (degree)
- **Solver:** `LTN` | **Heurística MaxSAT:** `degree` | **Resolvido:** `Sim` | **Reparos:** `1` | **Tempo total:** `1.5330s`

**Tabuleiro inicial:**
```text
. . | 4 3
. . | . .
----+----
. 4 | . .
2 . | . .
```

**Trace de execução (Solver + MaxSAT por iteração):**
- **Iteração MaxSAT 1:** violações = `6` (`{'R1': 0, 'R2': 2, 'R3': 2, 'R4': 2, 'R5': 0}`), iterações do solver = `250`, tempo = `1.2734s`, ação = resetou célula `(3, 0)` (valor anterior `2` -> `0`).
  - *Trace do LTN:* epoch=1.0, loss=2.04821, sat=0.37789, violations=48.0; epoch=50.0, loss=0.73153, sat=0.38693, violations=8.0; epoch=100.0, loss=0.62839, sat=0.40828, violations=8.0; epoch=150.0, loss=0.57416, sat=0.44476, violations=6.0; epoch=200.0, loss=0.56094, sat=0.45049, violations=6.0; epoch=250.0, loss=0.55482, sat=0.4529, violations=6.0
- **Iteração MaxSAT 2:** violações = `0` (`{'R1': 0, 'R2': 0, 'R3': 0, 'R4': 0, 'R5': 0}`), iterações do solver = `50`, tempo = `0.2573s`, ação = sem reset (convergiu ou limite atingido).
  - *Trace do LTN:* epoch=1.0, loss=1.96473, sat=0.38251, violations=37.0; epoch=50.0, loss=0.72682, sat=0.39133, violations=0.0

**Solução final obtida:**
```text
1 2 | 4 3
4 3 | 2 1
----+----
3 4 | 1 2
2 1 | 3 4
```

