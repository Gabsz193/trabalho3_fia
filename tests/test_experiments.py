"""Testes unitários para sudoku/experiments.py e sudoku/benchmarks.py."""

from pathlib import Path
import pandas as pd

from sudoku.benchmarks import (
    count_solutions,
    generate_benchmark,
    generate_inconsistent_benchmark,
)
from sudoku.experiments import load_benchmark, run_one, summarize


def test_benchmark_30_and_inconsistent_10():
    bench = generate_benchmark(seed=2026)
    assert len(bench) == 30
    diffs = [b.difficulty for b in bench]
    assert diffs.count("easy") == 10
    assert diffs.count("medium") == 10
    assert diffs.count("hard") == 10

    inc = generate_inconsistent_benchmark(seed=2027)
    assert len(inc) == 10
    for inst in inc:
        assert count_solutions(inst.board, limit=1) == 0


def test_load_benchmark_sample_csv():
    root = Path(__file__).resolve().parent.parent
    df = load_benchmark(root / "data" / "sample_boards.csv")
    assert len(df) == 6
    assert list(df.columns) == ["board", "difficulty"]
    assert len(df.iloc[0]["board"]) == 4


def test_run_one_and_summarize():
    board = [[1, 0, 0, 0], [0, 0, 4, 0], [0, 3, 0, 0], [0, 0, 0, 2]]
    rows = []
    for method in ("lbm", "lbm+maxsat"):
        r = run_one(board, method, seed=42)
        assert set(["method", "solved", "time", "n_viol"]).issubset(r.keys())
        r["difficulty"] = "easy"
        rows.append(r)
    summary = summarize(pd.DataFrame(rows))
    assert "method" in summary.columns and "difficulty" in summary.columns
    assert len(summary) == 2
