"""
alt.py
ALT Algorithm: A* Search with Landmarks and Triangle Inequality.
Supports Random and Farthest/Boundary landmark selection strategies.
"""

import time
import heapq
import numpy as np
from typing import Dict, List, Tuple, Optional
try:
    from .models import Graph
    from .dijkstra import dijkstra
except ImportError:
    from models import Graph
    from dijkstra import dijkstra



class ALT:
    """
    ALT (A*, Landmarks, Triangle Inequality) Router.
    Precomputes distances to and from a chosen set of landmarks.
    At query time, computes a consistent lower-bound heuristic:
        h(u, t) = max_{L} max( d(L, t) - d(L, u), d(u, L) - d(t, L) )
    """

    def __init__(self, graph: Graph, num_landmarks: int = 16, strategy: str = "farthest", seed: int = 42):
        self.graph = graph
        self.num_landmarks = min(num_landmarks, graph.num_nodes)
        self.strategy = strategy
        self.seed = seed

        # Node ID <-> Continuous index mapping for vectorized distance tables
        self.node_ids = list(graph.nodes.keys())
        self.node_to_idx = {nid: i for i, nid in enumerate(self.node_ids)}
        self.idx_to_node = {i: nid for i, nid in enumerate(self.node_ids)}
        self.N = len(self.node_ids)

        self.landmarks: List[int] = []
        # Precomputed tables: shape (num_landmarks, N)
        self.dist_from_landmark: np.ndarray = np.empty((0, self.N), dtype=np.float64)
        self.dist_to_landmark: np.ndarray = np.empty((0, self.N), dtype=np.float64)

        self.preprocessing_time: float = 0.0

    def select_landmarks(self) -> List[int]:
        """
        Selects landmark nodes using 'random' or 'farthest' (boundary max-min) strategy.
        """
        rng = np.random.default_rng(self.seed)

        if self.strategy == "random":
            chosen = rng.choice(self.node_ids, size=self.num_landmarks, replace=False)
            return list(chosen)

        # 'farthest' strategy (Planar boundary heuristic)
        # 1. Start from node furthest from coordinate center
        xs = [self.graph.nodes[nid].x for nid in self.node_ids]
        ys = [self.graph.nodes[nid].y for nid in self.node_ids]
        cx, cy = np.mean(xs), np.mean(ys)

        dists_to_center = [( (self.graph.nodes[nid].x - cx)**2 + (self.graph.nodes[nid].y - cy)**2, nid ) for nid in self.node_ids]
        dists_to_center.sort(reverse=True)
        first_landmark = dists_to_center[0][1]

        landmarks = [first_landmark]
        # Keep track of minimum distance from any already-selected landmark to every node
        dists_dict, _, _ = dijkstra(self.graph, first_landmark)
        min_dist_to_lm = np.array([dists_dict.get(nid, float('inf')) for nid in self.node_ids], dtype=np.float64)

        for _ in range(1, self.num_landmarks):
            # Select node that maximizes the minimum distance to already chosen landmarks
            # Filter out infinite distance unreachable nodes if any
            finite_mask = np.isfinite(min_dist_to_lm)
            if not np.any(finite_mask):
                remaining = [nid for nid in self.node_ids if nid not in landmarks]
                landmarks.append(rng.choice(remaining))
                continue

            masked_dists = np.where(finite_mask, min_dist_to_lm, -1.0)
            best_idx = int(np.argmax(masked_dists))
            next_lm = self.idx_to_node[best_idx]
            landmarks.append(next_lm)

            # Update minimum distances with distances from the new landmark
            new_dists, _, _ = dijkstra(self.graph, next_lm)
            new_dists_arr = np.array([new_dists.get(nid, float('inf')) for nid in self.node_ids], dtype=np.float64)
            min_dist_to_lm = np.minimum(min_dist_to_lm, new_dists_arr)

        return landmarks

    def preprocess(self) -> float:
        """
        Executes ALT preprocessing: selects landmarks and computes all-pairs distances
        from and to landmarks.
        """
        t0 = time.perf_counter()
        self.landmarks = self.select_landmarks()
        k = len(self.landmarks)

        self.dist_from_landmark = np.full((k, self.N), np.inf, dtype=np.float64)
        self.dist_to_landmark = np.full((k, self.N), np.inf, dtype=np.float64)

        for i, lm in enumerate(self.landmarks):
            # Distances from landmark: d(L, v) using standard forward Dijkstra
            d_from, _, _ = dijkstra(self.graph, lm)
            for nid, d in d_from.items():
                self.dist_from_landmark[i, self.node_to_idx[nid]] = d

            # Distances to landmark: d(v, L) using backward Dijkstra
            # Run Dijkstra on reverse adjacency
            d_to = {lm: 0.0}
            pq = [(0.0, lm)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > d_to[u]:
                    continue
                for p, weight, _ in self.graph.get_in_neighbors(u):
                    if d + weight < d_to.get(p, float('inf')):
                        d_to[p] = d + weight
                        heapq.heappush(pq, (d + weight, p))

            for nid, d in d_to.items():
                self.dist_to_landmark[i, self.node_to_idx[nid]] = d

        self.preprocessing_time = time.perf_counter() - t0
        return self.preprocessing_time

    def query(self, source: int, target: int) -> Tuple[float, List[int], int]:
        """
        Executes A* search with precomputed landmark heuristics.
        
        Returns:
            (shortest_distance, path, settled_count)
        """
        if source == target:
            return 0.0, [source], 1

        t_idx = self.node_to_idx[target]
        # Cache landmark distance slices for the target node
        # d(L, t)
        d_L_t = self.dist_from_landmark[:, t_idx]
        # d(t, L)
        d_t_L = self.dist_to_landmark[:, t_idx]

        # Heuristic function computation
        def heuristic(u_id: int) -> float:
            u_i = self.node_to_idx[u_id]
            # Lower bound 1: d(L, t) - d(L, u)
            diff1 = d_L_t - self.dist_from_landmark[:, u_i]
            # Lower bound 2: d(u, L) - d(t, L)
            diff2 = self.dist_to_landmark[:, u_i] - d_t_L
            max_val = max(diff1.max(), diff2.max())
            return max_val if max_val > 0.0 else 0.0

        dist: Dict[int, float] = {source: 0.0}
        pred: Dict[int, int] = {}
        settled_nodes = 0

        # Min-heap stores: (f_score, g_score, u)
        # Using g_score as tie-breaker (prefer larger g_score / closer to target)
        h_source = heuristic(source)
        pq = [(h_source, -0.0, source)]
        closed_set = set()

        while pq:
            f, neg_g, u = heapq.heappop(pq)
            g = -neg_g

            if u in closed_set:
                continue

            closed_set.add(u)
            settled_nodes += 1

            if u == target:
                break

            for v, weight, _ in self.graph.get_neighbors(u):
                if v in closed_set:
                    continue
                tentative_g = g + weight
                if tentative_g < dist.get(v, float('inf')):
                    dist[v] = tentative_g
                    pred[v] = u
                    h_v = heuristic(v)
                    f_v = tentative_g + h_v
                    heapq.heappush(pq, (f_v, -tentative_g, v))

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
