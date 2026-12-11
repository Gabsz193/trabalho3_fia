"""Testes unitários para o gerador de benchmarks (Etapa 5)."""

from src.benchmarks import count_solutions, generate_benchmark, generate_inconsistent_benchmark


def test_benchmark_has_30_instances_across_3_difficulties():
    bench = generate_benchmark(seed=2026)
    assert len(bench) == 30
    diffs = [b.difficulty for b in bench]
    assert diffs.count("facil") == 10
    assert diffs.count("medio") == 10
    assert diffs.count("dificil") == 10


def test_inconsistent_benchmark_has_zero_valid_solutions():
    inc = generate_inconsistent_benchmark(seed=2027)
    assert len(inc) == 10
    for inst in inc:
        assert count_solutions(inst.board, limit=1) == 0
