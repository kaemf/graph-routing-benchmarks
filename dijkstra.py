"""
dijkstra.py
Reference implementations:
  1. Classic Unidirectional Dijkstra with binary min-heap.
  2. Bidirectional Dijkstra with meet-in-the-middle stopping criterion.
"""

import heapq
from typing import Dict, List, Tuple, Optional, Union
try:
    from .models import Graph
except ImportError:
    from models import Graph



def dijkstra(
    graph: Graph,
    source: int,
    target: Optional[int] = None
) -> Tuple[Union[float, Dict[int, float]], Union[List[int], Dict[int, int]], int]:
    """
    Standard unidirectional Dijkstra shortest-path algorithm.

    Parameters:
        graph: Graph instance
        source: start node ID
        target: destination node ID (optional)

    Returns:
        If target is provided:
            (shortest_distance, path_node_ids, settled_count)
        If target is None:
            (dist_dict, pred_dict, settled_count)
    """
    dist: Dict[int, float] = {source: 0.0}
    pred: Dict[int, int] = {}
    settled_nodes = 0

    # Min-heap elements: (current_dist, u)
    pq = [(0.0, source)]

    while pq:
        d, u = heapq.heappop(pq)

        if d > dist.get(u, float('inf')):
            continue

        settled_nodes += 1

        if target is not None and u == target:
            break

        for v, weight, _ in graph.get_neighbors(u):
            new_dist = d + weight
            if new_dist < dist.get(v, float('inf')):
                dist[v] = new_dist
                pred[v] = u
                heapq.heappush(pq, (new_dist, v))

    if target is not None:
        if target not in dist:
            return float('inf'), [], settled_nodes

        # Reconstruct path
        path = []
        curr = target
        while curr != source:
            path.append(curr)
            curr = pred[curr]
        path.append(source)
        path.reverse()
        return dist[target], path, settled_nodes

    return dist, pred, settled_nodes


def bidirectional_dijkstra(
    graph: Graph,
    source: int,
    target: int
) -> Tuple[float, List[int], int]:
    """
    Bidirectional Dijkstra shortest-path algorithm.
    Alternates forward search from source and backward search from target.
    
    Guarantees exact shortest path using standard stopping condition:
    Stop when min(pq_forward) + min(pq_backward) >= mu, where mu is the best
    distance discovered so far via any explored node.

    Returns:
        (shortest_distance, path_node_ids, settled_count)
    """
    if source == target:
        return 0.0, [source], 1

    dist_f: Dict[int, float] = {source: 0.0}
    dist_b: Dict[int, float] = {target: 0.0}

    pred_f: Dict[int, int] = {}
    pred_b: Dict[int, int] = {}

    settled_f = set()
    settled_b = set()

    pq_f = [(0.0, source)]
    pq_b = [(0.0, target)]

    mu = float('inf')
    best_meet_node: Optional[int] = None
    settled_count = 0

    while pq_f and pq_b:
        # Check standard bidirectional stopping criterion
        min_key_f = pq_f[0][0]
        min_key_b = pq_b[0][0]
        if min_key_f + min_key_b >= mu:
            break

        # Balance searches by expanding from the side with smaller minimum key
        if min_key_f <= min_key_b:
            d_u, u = heapq.heappop(pq_f)
            if d_u > dist_f.get(u, float('inf')):
                continue
            settled_f.add(u)
            settled_count += 1

            # Update best meeting point candidate
            if u in dist_b:
                candidate = d_u + dist_b[u]
                if candidate < mu:
                    mu = candidate
                    best_meet_node = u

            # Relax forward edges
            for v, weight, _ in graph.get_neighbors(u):
                alt = d_u + weight
                if alt < dist_f.get(v, float('inf')):
                    dist_f[v] = alt
                    pred_f[v] = u
                    heapq.heappush(pq_f, (alt, v))
                    if v in dist_b:
                        candidate = alt + dist_b[v]
                        if candidate < mu:
                            mu = candidate
                            best_meet_node = v

        else:
            d_v, v = heapq.heappop(pq_b)
            if d_v > dist_b.get(v, float('inf')):
                continue
            settled_b.add(v)
            settled_count += 1

            # Update best meeting point candidate
            if v in dist_f:
                candidate = d_v + dist_f[v]
                if candidate < mu:
                    mu = candidate
                    best_meet_node = v

            # Relax backward edges (incoming into v)
            for u, weight, _ in graph.get_in_neighbors(v):
                alt = d_v + weight
                if alt < dist_b.get(u, float('inf')):
                    dist_b[u] = alt
                    pred_b[u] = v
                    heapq.heappush(pq_b, (alt, u))
                    if u in dist_f:
                        candidate = alt + dist_f[u]
                        if candidate < mu:
                            mu = candidate
                            best_meet_node = u

    if mu == float('inf') or best_meet_node is None:
        return float('inf'), [], settled_count

    # Reconstruct path: source -> ... -> best_meet_node -> ... -> target
    path_forward = []
    curr = best_meet_node
    while curr != source:
        path_forward.append(curr)
        curr = pred_f[curr]
    path_forward.append(source)
    path_forward.reverse()

    path_backward = []
    curr = best_meet_node
    while curr != target:
        curr = pred_b[curr]
        path_backward.append(curr)

    full_path = path_forward + path_backward
    return mu, full_path, settled_count
