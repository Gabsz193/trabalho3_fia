"""Base de Conhecimento Proposicional (KB) para Sudoku 4x4 (regras R1-R5).

Convenção de variáveis:
- Índices 0-based internamente: r, c, k em {0, 1, 2, 3} correspondendo a
  linha (1..4), coluna (1..4) e valor (1..4).
- Identificador DIMACS 1-based: var_id(r, c, k) = 16*r + 4*c + k + 1 em {1..64}.
- Literal positivo: +var_id; literal negativo: -var_id.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class Clause:
    """Representa uma cláusula CNF associada a uma regra da KB."""

    rule: str  # "R1", "R2", "R3", "R4" ou "R5"
    literals: Tuple[int, ...]
    cells: Tuple[Tuple[int, int], ...]  # células (r, c) envolvidas na cláusula
    is_hard: bool = True


def var_id(r: int, c: int, k: int) -> int:
    """Retorna o ID booleano 1-based (1..64) para (r, c, k) 0-based."""
    if not (0 <= r < 4 and 0 <= c < 4 and 0 <= k < 4):
        raise ValueError(f"Índices fora do intervalo 0..3: {(r, c, k)}")
    return 16 * r + 4 * c + k + 1


def decode_var(vid: int) -> Tuple[int, int, int]:
    """Inverte var_id: retorna (r, c, k) 0-based a partir de vid em 1..64."""
    idx = abs(vid) - 1
    if not (0 <= idx < 64):
        raise ValueError(f"ID de variável inválido: {vid}")
    r = idx // 16
    c = (idx % 16) // 4
    k = idx % 4
    return r, c, k


def board_to_assignment(board: Sequence[Sequence[int]]) -> np.ndarray:
    """Converte um tabuleiro 4x4 (0=vazio, 1..4=valor) em vetor binário (64,)."""
    arr = np.asarray(board, dtype=int)
    if arr.shape != (4, 4):
        raise ValueError(f"Tabuleiro deve ter formato (4, 4), recebido {arr.shape}")
    x = np.zeros(64, dtype=np.int8)
    for r in range(4):
        for c in range(4):
            val = int(arr[r, c])
            if 1 <= val <= 4:
                x[var_id(r, c, val - 1) - 1] = 1
    return x


def assignment_to_board(x: Sequence[float]) -> np.ndarray:
    """Decodifica vetor de 64 variáveis (binário ou contínuo) em tabuleiro 4x4."""
    vec = np.asarray(x, dtype=float).reshape(4, 4, 4)
    board = np.zeros((4, 4), dtype=int)
    for r in range(4):
        for c in range(4):
            board[r, c] = int(np.argmax(vec[r, c])) + 1
    return board


def build_hard_clauses() -> List[Clause]:
    """Constrói exatamente as 448 cláusulas CNF das regras R1-R4."""
    clauses: List[Clause] = []

    # R1: Cada célula tem exatamente um número (16 * (1 + 6) = 112 cláusulas)
    for r in range(4):
        for c in range(4):
            lits_at_least = tuple(var_id(r, c, k) for k in range(4))
            clauses.append(Clause("R1", lits_at_least, ((r, c),), True))
            for k1 in range(4):
                for k2 in range(k1 + 1, 4):
                    clauses.append(
                        Clause(
                            "R1",
                            (-var_id(r, c, k1), -var_id(r, c, k2)),
                            ((r, c),),
                            True,
                        )
                    )

    # R2: Cada número aparece exatamente 1x por linha (16 * 7 = 112 cláusulas)
    for r in range(4):
        for k in range(4):
            lits_at_least = tuple(var_id(r, c, k) for c in range(4))
            cells_row = tuple((r, c) for c in range(4))
            clauses.append(Clause("R2", lits_at_least, cells_row, True))
            for c1 in range(4):
                for c2 in range(c1 + 1, 4):
                    clauses.append(
                        Clause(
                            "R2",
                            (-var_id(r, c1, k), -var_id(r, c2, k)),
                            ((r, c1), (r, c2)),
                            True,
                        )
                    )

    # R3: Cada número aparece exatamente 1x por coluna (16 * 7 = 112 cláusulas)
    for c in range(4):
        for k in range(4):
            lits_at_least = tuple(var_id(r, c, k) for r in range(4))
            cells_col = tuple((r, c) for r in range(4))
            clauses.append(Clause("R3", lits_at_least, cells_col, True))
            for r1 in range(4):
                for r2 in range(r1 + 1, 4):
                    clauses.append(
                        Clause(
                            "R3",
                            (-var_id(r1, c, k), -var_id(r2, c, k)),
                            ((r1, c), (r2, c)),
                            True,
                        )
                    )

    # R4: Cada número aparece exatamente 1x por bloco 2x2 (16 * 7 = 112 cláusulas)
    for br in (0, 2):
        for bc in (0, 2):
            block_cells = tuple((br + dr, bc + dc) for dr in (0, 1) for dc in (0, 1))
            for k in range(4):
                lits_at_least = tuple(var_id(r, c, k) for (r, c) in block_cells)
                clauses.append(Clause("R4", lits_at_least, block_cells, True))
                for i in range(4):
                    for j in range(i + 1, 4):
                        r1, c1 = block_cells[i]
                        r2, c2 = block_cells[j]
                        clauses.append(
                            Clause(
                                "R4",
                                (-var_id(r1, c1, k), -var_id(r2, c2, k)),
                                ((r1, c1), (r2, c2)),
                                True,
                            )
                        )

    return clauses


def build_prefilled_clauses(board: Sequence[Sequence[int]]) -> List[Clause]:
    """Constrói cláusulas unitárias R5 para cada célula pré-preenchida."""
    arr = np.asarray(board, dtype=int)
    if arr.shape != (4, 4):
        raise ValueError(f"Tabuleiro deve ter formato (4, 4), recebido {arr.shape}")
    clauses: List[Clause] = []
    for r in range(4):
        for c in range(4):
            val = int(arr[r, c])
            if 1 <= val <= 4:
                clauses.append(
                    Clause("R5", (var_id(r, c, val - 1),), ((r, c),), is_hard=False)
                )
            elif val != 0:
                raise ValueError(f"Valor inválido {val} na célula {(r, c)}")
    return clauses


def build_kb(board: Optional[Sequence[Sequence[int]]] = None) -> List[Clause]:
    """Retorna a KB completa (R1-R4 e, se fornecido o tabuleiro, R5)."""
    clauses = build_hard_clauses()
    if board is not None:
        clauses.extend(build_prefilled_clauses(board))
    return clauses


def is_clause_satisfied(clause: Clause, x: Sequence[int]) -> bool:
    """Verifica se uma cláusula CNF é satisfeita pela atribuição binária x."""
    for lit in clause.literals:
        val = int(x[abs(lit) - 1])
        if (lit > 0 and val == 1) or (lit < 0 and val == 0):
            return True
    return False


def find_violated_clauses(
    clauses: Sequence[Clause],
    board_or_x: Sequence,
) -> List[Clause]:
    """Retorna a lista de cláusulas violadas por um tabuleiro 4x4 ou vetor (64,)."""
    arr = np.asarray(board_or_x)
    x = board_to_assignment(arr) if arr.shape == (4, 4) else arr.astype(int)
    return [cl for cl in clauses if not is_clause_satisfied(cl, x)]


def count_violations_by_rule(
    clauses: Sequence[Clause],
    board_or_x: Sequence,
) -> Dict[str, int]:
    """Conta o número de cláusulas violadas agrupadas por regra (R1..R5)."""
    counts = {"R1": 0, "R2": 0, "R3": 0, "R4": 0, "R5": 0}
    for cl in find_violated_clauses(clauses, board_or_x):
        counts[cl.rule] = counts.get(cl.rule, 0) + 1
    return counts


def is_valid_solution(
    solution: Sequence[Sequence[int]],
    initial_board: Optional[Sequence[Sequence[int]]] = None,
) -> bool:
    """Retorna True se o tabuleiro satisfaz todas as cláusulas da KB."""
    kb = build_kb(initial_board)
    return len(find_violated_clauses(kb, solution)) == 0


# TODO: Integrar esta KB diretamente na função de perda fuzzy do solver LTN (Etapa 2).
# TODO: Reutilizar as cláusulas CNF na função de energia estendida do LBM (Etapa 3).
# TODO: Utilizar find_violated_clauses e mapeamento de células no laço MaxSAT (Etapa 4).
