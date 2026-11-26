import math
import random
import time

import networkx as nx
import pytest
from cycle1 import has_cycle1, WeightedDiGraph
from testcases import parse_testcases

testcases = parse_testcases("testcases.txt")

def run_testcase(input:str):
    graph = WeightedDiGraph(*input)
    return has_cycle1(graph)
    

@pytest.mark.parametrize("testcase", testcases, ids=[testcase["name"] for testcase in testcases])
def test_cases(testcase):
    actual_output = run_testcase(testcase["input"])
    assert actual_output == testcase["output"], f"Expected {testcase['output']}, got {actual_output}"


# ---------------------------------------------------------------------------
# Reference implementations
# ---------------------------------------------------------------------------

def brute_force_has_cycle1(graph: nx.DiGraph) -> bool:
    """Enumerate all simple cycles (small graphs only)."""
    for cycle in nx.simple_cycles(graph):
        edges = zip(cycle, cycle[1:] + cycle[:1])
        if math.prod(graph.edges[u, v]["weight"] for u, v in edges) < 1 - 1e-12:
            return True
    return False


def networkx_has_cycle1(graph: nx.DiGraph) -> bool:
    """Independent check: negative cycle on log-weights via networkx."""
    g = nx.DiGraph()
    g.add_nodes_from(graph)
    for u, v, w in graph.edges(data="weight"):
        g.add_edge(u, v, weight=math.log(w))
    return nx.negative_edge_cycle(g, weight="weight")


def random_graph(n, m, rng, low=0.5, high=2.0):
    edges = [(rng.randrange(n), rng.randrange(n), rng.uniform(low, high)) for _ in range(m)]
    return WeightedDiGraph(*edges)


# ---------------------------------------------------------------------------
# Hand-made cases
# ---------------------------------------------------------------------------

def test_empty_and_trivial():
    assert has_cycle1(WeightedDiGraph()) is False
    g = nx.DiGraph(); g.add_node(0)
    assert has_cycle1(g) is False
    assert has_cycle1(WeightedDiGraph([0, 1, 0.1])) is False          # no cycle at all


def test_dag_with_small_weights():
    """A DAG never has a cycle, however small the weights."""
    g = WeightedDiGraph(*[(i, j, 0.01) for i in range(30) for j in range(i + 1, 30)])
    assert has_cycle1(g) is False


def test_self_loops():
    assert has_cycle1(WeightedDiGraph([0, 0, 0.99])) is True
    assert has_cycle1(WeightedDiGraph([0, 0, 1.0])) is False
    assert has_cycle1(WeightedDiGraph([0, 0, 5.0], [0, 1, 0.1], [1, 0, 20])) is False


def test_two_cycle():
    assert has_cycle1(WeightedDiGraph([0, 1, 0.5], [1, 0, 1.9])) is True
    assert has_cycle1(WeightedDiGraph([0, 1, 0.5], [1, 0, 2.1])) is False


def test_product_exactly_one():
    """Product exactly 1 is NOT smaller than 1 (also checks float tolerance)."""
    assert has_cycle1(WeightedDiGraph([0, 1, 2], [1, 0, 0.5])) is False
    assert has_cycle1(WeightedDiGraph([0, 1, 0.1], [1, 2, 0.1], [2, 0, 100])) is False
    assert has_cycle1(WeightedDiGraph(*[(i, (i + 1) % 10, 1.0) for i in range(10)])) is False
    # 3 * (1/3) * ... rounding-prone values
    assert has_cycle1(WeightedDiGraph([0, 1, 3], [1, 2, 1 / 3], [2, 0, 1])) is False


def test_barely_below_one():
    assert has_cycle1(WeightedDiGraph([0, 1, 2], [1, 0, 0.4999999])) is True


def test_zero_weight():
    assert has_cycle1(WeightedDiGraph([0, 1, 0], [1, 0, 1000])) is True
    assert has_cycle1(WeightedDiGraph([0, 1, 0], [1, 2, 1000])) is False   # not on a cycle


def test_cycle_hidden_among_big_weights():
    """Only one long cycle has product < 1; all other edges are heavy."""
    n = 50
    edges = [(i, (i + 1) % n, 0.99) for i in range(n)]
    edges += [(i, j, 10.0) for i in range(n) for j in range(n) if i != j and j != (i + 1) % n]
    assert has_cycle1(WeightedDiGraph(*edges)) is True


def test_long_cycle_slightly_above_one():
    """Many small weights compensated by one big weight: product just above 1."""
    n = 200
    edges = [(i, i + 1, 0.9) for i in range(n - 1)]
    edges.append((n - 1, 0, 1.0001 / 0.9 ** (n - 1)))
    assert has_cycle1(WeightedDiGraph(*edges)) is False
    edges[-1] = (n - 1, 0, 0.9999 / 0.9 ** (n - 1))
    assert has_cycle1(WeightedDiGraph(*edges)) is True


def test_disconnected_components():
    good = [(0, 1, 2), (1, 0, 3)]
    bad = [(10, 11, 0.5), (11, 12, 0.5), (12, 10, 0.5)]
    assert has_cycle1(WeightedDiGraph(*good)) is False
    assert has_cycle1(WeightedDiGraph(*good, *bad)) is True


def test_string_node_labels():
    assert has_cycle1(WeightedDiGraph(["a", "b", 0.5], ["b", "a", 1.5])) is True


def test_negative_weight_rejected():
    with pytest.raises(ValueError):
        has_cycle1(WeightedDiGraph([0, 1, -1], [1, 0, 1]))


# ---------------------------------------------------------------------------
# Random graphs vs. reference implementations
# ---------------------------------------------------------------------------

def test_random_small_vs_brute_force():
    rng = random.Random(1)
    results = set()
    for _ in range(300):
        n = rng.randint(2, 8)
        m = rng.randint(1, 14)
        g = random_graph(n, m, rng, 0.3, 3.0)
        expected = brute_force_has_cycle1(g)
        results.add(expected)
        assert has_cycle1(g) == expected, list(g.edges(data="weight"))
    assert results == {True, False}      # both outcomes were exercised


def test_random_medium_vs_networkx():
    rng = random.Random(2)
    results = set()
    for _ in range(60):
        n = rng.randint(20, 150)
        m = rng.randint(n, 4 * n)
        g = random_graph(n, m, rng, 0.8, 2.5)
        expected = networkx_has_cycle1(g)
        results.add(expected)
        assert has_cycle1(g) == expected
    assert results == {True, False}


# ---------------------------------------------------------------------------
# Large graphs: <= 1000 vertices, <= 100000 edges, must finish in < 1 second
# ---------------------------------------------------------------------------

def timed(graph):
    start = time.perf_counter()
    result = has_cycle1(graph)
    return result, time.perf_counter() - start


def test_large_random_with_cycle():
    rng = random.Random(3)
    g = random_graph(1000, 100_000, rng, 0.5, 2.0)
    result, elapsed = timed(g)
    assert result is True
    assert elapsed < 1.0, f"took {elapsed:.2f}s"


def test_large_random_all_weights_at_least_one():
    rng = random.Random(4)
    g = random_graph(1000, 100_000, rng, 1.0, 5.0)
    result, elapsed = timed(g)
    assert result is False
    assert elapsed < 1.0, f"took {elapsed:.2f}s"


def test_large_random_no_cycle_vs_networkx():
    """Weights mostly >= 1 with some < 1, but no cycle below 1 (potential-based)."""
    rng = random.Random(5)
    n, m = 1000, 100_000
    pot = [rng.uniform(0, 5) for _ in range(n)]
    edges = []
    for _ in range(m):
        u, v = rng.randrange(n), rng.randrange(n)
        # weight = exp(pot[v]-pot[u]) * (>=1): every cycle's product is >= 1,
        # yet many individual weights are far below 1.
        edges.append((u, v, math.exp(pot[v] - pot[u]) * rng.uniform(1.0, 1.5)))
    g = WeightedDiGraph(*edges)
    result, elapsed = timed(g)
    assert result is False
    assert elapsed < 1.0, f"took {elapsed:.2f}s"


def test_large_worst_case_long_chain():
    """
    Hamiltonian cycle whose product is just above / below 1, plus 99000 heavy
    edges. Forces Bellman-Ford to run ~n rounds.
    """
    rng = random.Random(6)
    n, m = 1000, 100_000
    perm = list(range(n)); rng.shuffle(perm)
    for target, expected in [(1.000001, False), (0.999999, True)]:
        edges = [(perm[i], perm[i + 1], 0.99) for i in range(n - 1)]
        edges.append((perm[-1], perm[0], target / 0.99 ** (n - 1)))
        cycle_edges = {(u, v) for u, v, _ in edges}
        while len(edges) < m:
            u, v = rng.randrange(n), rng.randrange(n)
            if (u, v) not in cycle_edges:
                edges.append((u, v, 1e6))
        g = WeightedDiGraph(*edges)
        result, elapsed = timed(g)
        assert result is expected
        assert elapsed < 1.0, f"took {elapsed:.2f}s"
