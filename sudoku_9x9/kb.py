"""Geração programática da KB proposicional do Sudoku 9x9 (regras R1-R5).

Escala 9x9:
- 729 variáveis booleanas x_{r,c,k} com (r, c, k) em {1..9}^3.
- Cada regra estrutural (R1-R4) gera 81 * (1 + C(9,2)) = 81 * 37 = 2.997 cláusulas.
- Total de cláusulas rígidas (R1-R4): 4 * 2.997 = 11.988 cláusulas + |R5| unitárias.
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

N = 9
BLOCK = 3
N_BLOCKS = 9
Literal = Tuple[int, int, int, int]  # (r, c, k, sign) com r, c, k em 1..9 e sign em {+1, -1}
Clause = List[Literal]


def block_cells(b: int) -> List[Tuple[int, int]]:
    """Retorna as 9 células (1-indexadas) do bloco 3x3 b (1..9)."""
    if not (1 <= b <= N_BLOCKS):
        raise ValueError(f"Bloco fora do intervalo 1..{N_BLOCKS}: {b}")
    r0 = ((b - 1) // BLOCK) * BLOCK
    c0 = ((b - 1) % BLOCK) * BLOCK
    return [
        (r0 + dr, c0 + dc)
        for dr in range(1, BLOCK + 1)
        for dc in range(1, BLOCK + 1)
    ]


def block_of(r: int, c: int) -> int:
    """Retorna o bloco b (1..9) que contém a célula (r, c) (1-indexada)."""
    if not (1 <= r <= N and 1 <= c <= N):
        raise ValueError(f"Célula fora do intervalo 1..{N}: {(r, c)}")
    return ((r - 1) // BLOCK) * BLOCK + ((c - 1) // BLOCK) + 1


# R1: Cada célula tem exatamente um número
def clause_cell_has_value(r: int, c: int) -> Clause:
    """R1a: OR_{k=1..9} x_{r,c,k}."""
    return [(r, c, k, +1) for k in range(1, N + 1)]


def clause_cell_unique(r: int, c: int) -> List[Clause]:
    """R1b: C(9,2) = 36 cláusulas binárias NOT(x_{r,c,k1} AND x_{r,c,k2})."""
    return [
        [(r, c, k1, -1), (r, c, k2, -1)]
        for k1, k2 in combinations(range(1, N + 1), 2)
    ]


# R2: Cada número aparece exatamente 1x por linha
def clause_row_has_value(r: int, k: int) -> Clause:
    """R2a: OR_{c=1..9} x_{r,c,k}."""
    return [(r, c, k, +1) for c in range(1, N + 1)]


def clause_row_unique(r: int, k: int) -> List[Clause]:
    """R2b: 36 cláusulas binárias sobre pares de colunas."""
    return [
        [(r, c1, k, -1), (r, c2, k, -1)]
        for c1, c2 in combinations(range(1, N + 1), 2)
    ]


# R3: Cada número aparece exatamente 1x por coluna
def clause_col_has_value(c: int, k: int) -> Clause:
    """R3a: OR_{r=1..9} x_{r,c,k}."""
    return [(r, c, k, +1) for r in range(1, N + 1)]


def clause_col_unique(c: int, k: int) -> List[Clause]:
    """R3b: 36 cláusulas binárias sobre pares de linhas."""
    return [
        [(r1, c, k, -1), (r2, c, k, -1)]
        for r1, r2 in combinations(range(1, N + 1), 2)
    ]


# R4: Cada número aparece exatamente 1x por bloco 3x3
def clause_block_has_value(b: int, k: int) -> Clause:
    """R4a: OR_{(r,c) em block(b)} x_{r,c,k}."""
    return [(r, c, k, +1) for (r, c) in block_cells(b)]


def clause_block_unique(b: int, k: int) -> List[Clause]:
    """R4b: 36 cláusulas binárias para pares distintos do bloco 3x3."""
    return [
        [(r1, c1, k, -1), (r2, c2, k, -1)]
        for (r1, c1), (r2, c2) in combinations(block_cells(b), 2)
    ]


# R5: Células pré-preenchidas
def clause_prefilled(board: Sequence[Sequence[int]]) -> List[Clause]:
    """R5: para cada (r,c) com board[r-1][c-1] = k != 0, emite [(r,c,k,+1)]."""
    clauses: List[Clause] = []
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            val = int(board[r - 1][c - 1])
            if 1 <= val <= N:
                clauses.append([(r, c, val, +1)])
            elif val != 0:
                raise ValueError(f"Valor inválido {val} na célula {(r, c)}")
    return clauses


def build_kb_by_rule(
    board: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, List[Clause]]:
    """Retorna as cláusulas agrupadas por regra R1..R5."""
    r1: List[Clause] = []
    for r in range(1, N + 1):
        for c in range(1, N + 1):
            r1.append(clause_cell_has_value(r, c))
            r1.extend(clause_cell_unique(r, c))

    r2: List[Clause] = []
    for r in range(1, N + 1):
        for k in range(1, N + 1):
            r2.append(clause_row_has_value(r, k))
            r2.extend(clause_row_unique(r, k))

    r3: List[Clause] = []
    for c in range(1, N + 1):
        for k in range(1, N + 1):
            r3.append(clause_col_has_value(c, k))
            r3.extend(clause_col_unique(c, k))

    r4: List[Clause] = []
    for b in range(1, N_BLOCKS + 1):
        for k in range(1, N + 1):
            r4.append(clause_block_has_value(b, k))
            r4.extend(clause_block_unique(b, k))

    r5: List[Clause] = clause_prefilled(board) if board is not None else []
    return {"R1": r1, "R2": r2, "R3": r3, "R4": r4, "R5": r5}


def build_kb(board: Optional[Sequence[Sequence[int]]] = None) -> List[Clause]:
    """KB = R1 U R2 U R3 U R4 U R5. Contagem esperada: 11.988 + p."""
    by_rule = build_kb_by_rule(board)
    return by_rule["R1"] + by_rule["R2"] + by_rule["R3"] + by_rule["R4"] + by_rule["R5"]


def var_index(r: int, c: int, k: int) -> int:
    """(r,c,k) 1-indexado -> inteiro 1..729 para DIMACS."""
    return (r - 1) * (N * N) + (c - 1) * N + k


def write_cnf(clauses: List[Clause], path: str) -> None:
    """Exporta a KB 9x9 para o formato DIMACS CNF (compatível com Minisat/PySAT)."""
    n_vars = N * N * N
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"p cnf {n_vars} {len(clauses)}\n")
        for cl in clauses:
            lits = [
                var_index(r, c, k) if sign == +1 else -var_index(r, c, k)
                for (r, c, k, sign) in cl
            ]
            f.write(" ".join(map(str, lits)) + " 0\n")


def _clause_satisfied_board(board: Sequence[Sequence[int]], clause: Clause) -> bool:
    for (r, c, k, sign) in clause:
        cell = int(board[r - 1][c - 1])
        if cell == 0:
            val = 0
        else:
            is_true = cell == k
            val = int(is_true) if sign == +1 else int(not is_true)
        if val == 1:
            return True
    return False


def _clause_satisfied_vec(x: Sequence[int], clause: Clause) -> bool:
    for (r, c, k, sign) in clause:
        v = int(x[var_index(r, c, k) - 1])
        if (sign == +1 and v == 1) or (sign == -1 and v == 0):
            return True
    return False


def count_violations_by_rule(
    solution_board: Sequence[Sequence[int]],
    initial_board: Optional[Sequence[Sequence[int]]] = None,
    *,
    x: Optional[Sequence[int]] = None,
) -> Dict[str, int]:
    """Conta cláusulas violadas agrupadas por regra R1..R5."""
    by_rule = build_kb_by_rule(initial_board)
    counts: Dict[str, int] = {}
    for rule, cls in by_rule.items():
        if x is not None:
            counts[rule] = sum(1 for cl in cls if not _clause_satisfied_vec(x, cl))
        else:
            counts[rule] = sum(
                1 for cl in cls if not _clause_satisfied_board(solution_board, cl)
            )
    return counts


def is_valid_solution(
    solution_board: Sequence[Sequence[int]],
    initial_board: Optional[Sequence[Sequence[int]]] = None,
) -> bool:
    """Retorna True se o tabuleiro 9x9 satisfaz 100% das cláusulas R1..R5."""
    return sum(count_violations_by_rule(solution_board, initial_board).values()) == 0


if __name__ == "__main__":
    empty = [[0] * N for _ in range(N)]
    kb = build_kb(empty)
    print(f"KB 9x9 gerada com sucesso: {len(kb)} cláusulas rígidas sobre {N**3} variáveis.")
