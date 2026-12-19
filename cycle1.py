# import subprocess, sys
# subprocess.check_call([sys.executable, "-m", "pip", "install", "networkx>=3.4"], stdout=subprocess.DEVNULL)

import networkx as nx, numpy as np

def WeightedDiGraph(*edges: list[tuple[int,int,float]])->nx.DiGraph:
    """
    A shorthand function for quickly generating a directed graph with weights on the edges

    >>> G = WeightedDiGraph([0,1,55],[1,2,66],[2,0,77])
    >>> G.edges[0,1]
    {'weight': 55}
    """
    return nx.DiGraph( [(u,v,{"weight":w}) for u,v,w in edges])
    

def has_cycle1(graph: nx.DiGraph)->bool:
    """
    return True iff the given graph has a directed cycle in which the product of weights is smaller than 1.

    >>> has_cycle1(WeightedDiGraph())    # empty graph
    False
    >>> has_cycle1(WeightedDiGraph([0,1,55],[1,2,66],[2,0,77]))
    False
    >>> has_cycle1(WeightedDiGraph([0,1,0.55],[1,2,0.66],[2,0,0.77]))
    True
    >>> has_cycle1(WeightedDiGraph([0,1,2],[1,0,0.5]))    # product exactly 1
    False
    >>> has_cycle1(WeightedDiGraph([0,0,0.9]))           # self-loop
    True
    """
    # A cycle has product < 1  <=>  the sum of log(weights) on it is negative,
    # so the problem reduces to negative-cycle detection on log-weights.
    if graph.number_of_edges() == 0:
        return False
    nodes = list(graph.nodes)
    n = len(nodes)
    index = {v: i for i, v in enumerate(nodes)}

    # Only edges inside a strongly connected component can lie on a cycle.
    comp = np.empty(n, dtype=np.int64)
    for c, scc in enumerate(nx.strongly_connected_components(graph)):
        for v in scc:
            comp[index[v]] = c

    edges = np.array([(index[u], index[v], w)
                      for u, v, w in graph.edges(data="weight", default=1)], dtype=float)
    src = edges[:, 0].astype(np.int64)
    dst = edges[:, 1].astype(np.int64)
    w = edges[:, 2]
    if (w < 0).any():
        raise ValueError("edge weights must be non-negative")

    inside = comp[src] == comp[dst]
    src, dst, w = src[inside], dst[inside], w[inside]
    if w.size == 0 or w.min() >= 1:
        return False                     # no cycle, or every cycle has product >= 1
    if (w == 0).any():
        return True                      # a zero-weight edge that lies on a cycle
    loops = src == dst
    if (w[loops] < 1).any():
        return True                      # self-loop with weight < 1
    src, dst, w = src[~loops], dst[~loops], w[~loops]

    # EPS is added to every log-weight to absorb floating-point rounding: a
    # cycle whose product is exactly 1 (e.g. 3 * (1/3)) must not be reported.
    EPS = 1e-12
    logw = np.log(w) + EPS

    # An edge so heavy that even all the negative edges together cannot
    # compensate for it (logw >= -(sum of negative logw)) can never lie on a
    # negative cycle, so it can be dropped. In product terms: weight times the
    # product of all weights < 1 is still >= 1.
    keep = logw < -logw[logw < 0].sum()
    return _has_negative_cycle(n, src[keep], dst[keep], logw[keep])


def _has_negative_cycle(n: int, src: np.ndarray, dst: np.ndarray, w: np.ndarray) -> bool:
    """
    Bellman-Ford negative-cycle detection, vectorized with numpy, with early stop.

    Starts from a virtual source that has a 0-weight edge to every vertex,
    so all distances start at 0 and every cycle is reachable.
    Each round relaxes all edges at once: for every vertex, take the minimum of
    dist[u] + w over all its incoming edges (u, v).
    - If a round improves nothing, the distances are final: no negative cycle.
    - Shortest paths have at most n-1 edges, so if distances still improve
      after n rounds, there is a negative cycle.

    >>> _has_negative_cycle(2, np.array([0, 1]), np.array([1, 0]), np.array([-1.0, 0.5]))
    True
    >>> _has_negative_cycle(2, np.array([0, 1]), np.array([1, 0]), np.array([-1.0, 1.5]))
    False
    """
    if w.size == 0:
        return False
    # Group the edges by their target vertex, so reduceat can take the
    # minimum over all incoming edges of each vertex in one call.
    order = np.argsort(dst, kind="stable")
    src, dst, w = src[order], dst[order], w[order]
    targets, starts = np.unique(dst, return_index=True)
    dist = np.zeros(n)
    for _ in range(n):
        best = np.minimum.reduceat(dist[src] + w, starts)
        improved = best < dist[targets]
        if not improved.any():
            return False
        dist[targets[improved]] = best[improved]
    return True

if __name__ == '__main__':
    # edges = eval(input())
    # graph = WeightedDiGraph(*edges)
    # print(has_cycle1(graph))
    import doctest
    print (doctest.testmod())
