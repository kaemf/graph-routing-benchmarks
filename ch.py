"""
ch.py
Contraction Hierarchies (CH) implementation:
  1. Node ordering heuristic: Edge difference + Deleted neighbors with lazy priority updates.
  2. Hop/cost-limited Witness Search to prune redundant shortcuts.
  3. Bidirectional Upward Search Query.
  4. Exact recursive shortcut unpacking for full path reconstruction.
"""

import time
import heapq
from typing import Dict, List, Tuple, Optional, Set
try:
    from .models import Graph
except ImportError:
    from models import Graph



class ContractionHierarchies:
    """
    Contraction Hierarchies engine with witness search and upward graph routing.
    """

    def __init__(self, graph: Graph, witness_settled_limit: int = 40):
        self.graph = graph
        self.witness_settled_limit = witness_settled_limit

        self.ranks: Dict[int, int] = {}
        # Upward forward graph: up_forward[u] = [(v, weight, mid_node), ...] where rank[v] > rank[u]
        self.up_forward: Dict[int, List[Tuple[int, float, Optional[int]]]] = {nid: [] for nid in graph.nodes}
        # Upward backward graph: up_backward[v] = [(u, weight, mid_node), ...] where rank[u] > rank[v]
        self.up_backward: Dict[int, List[Tuple[int, float, Optional[int]]]] = {nid: [] for nid in graph.nodes}

        self.shortcuts_count = 0
        self.preprocessing_time: float = 0.0

    def preprocess(self) -> float:
        """
        Computes contraction order and contracts nodes one by one, adding necessary shortcuts.
        """
        t0 = time.perf_counter()

        # Build mutable active adjacency for contraction
        # active_out[u][v] = (weight, mid_node)
        active_out: Dict[int, Dict[int, Tuple[float, Optional[int]]]] = {nid: {} for nid in self.graph.nodes}
        active_in: Dict[int, Dict[int, Tuple[float, Optional[int]]]] = {nid: {} for nid in self.graph.nodes}

        for u in self.graph.nodes:
            for v, weight, _ in self.graph.get_neighbors(u):
                if u == v:
                    continue
                if v not in active_out[u] or weight < active_out[u][v][0]:
                    active_out[u][v] = (weight, None)
                    active_in[v][u] = (weight, None)

        # Track contracted status and deleted neighbors
        contracted: Set[int] = set()
        deleted_neighbors: Dict[int, int] = {nid: 0 for nid in self.graph.nodes}

        def witness_search(source: int, target: int, max_weight: float, exclude_node: int) -> bool:
            """
            Checks if a path from source to target exists with cost <= max_weight
            without visiting exclude_node, among remaining active nodes.
            """
            pq = [(0.0, source)]
            dists = {source: 0.0}
            settled = 0

            while pq and settled < self.witness_settled_limit:
                d, u = heapq.heappop(pq)
                if d > dists.get(u, float('inf')):
                    continue
                if d > max_weight:
                    break

                settled += 1
                if u == target:
                    return True

                for nxt, (w, _) in active_out[u].items():
                    if nxt == exclude_node or nxt in contracted:
                        continue
                    new_d = d + w
                    if new_d <= max_weight and new_d < dists.get(nxt, float('inf')):
                        dists[nxt] = new_d
                        heapq.heappush(pq, (new_d, nxt))

            return dists.get(target, float('inf')) <= max_weight

        def compute_shortcuts_to_add(v: int) -> List[Tuple[int, int, float]]:
            """
            Computes shortcuts needed if node v were to be contracted.
            """
            shortcuts = []
            in_nodes = list(active_in[v].items())
            out_nodes = list(active_out[v].items())

            for u, (w_uv, _) in in_nodes:
                for w, (w_vw, _) in out_nodes:
                    if u == w:
                        continue
                    shortcut_weight = w_uv + w_vw
                    # Witness search to see if alternate path exists without v
                    if not witness_search(u, w, shortcut_weight, exclude_node=v):
                        shortcuts.append((u, w, shortcut_weight))
            return shortcuts

        def evaluate_priority(v: int) -> Tuple[int, List[Tuple[int, int, float]]]:
            shortcuts = compute_shortcuts_to_add(v)
            edge_diff = len(shortcuts) - (len(active_in[v]) + len(active_out[v]))
            priority = edge_diff + deleted_neighbors[v]
            return priority, shortcuts

        # Initialize priority queue with fast O(1) degree-based estimation
        # Exact witness search is performed during lazy popping in the while loop
        pq = []
        for nid in self.graph.nodes:
            approx_pri = len(active_in[nid]) * len(active_out[nid]) - (len(active_in[nid]) + len(active_out[nid]))
            heapq.heappush(pq, (approx_pri, nid))

        current_rank = 0
        total_nodes = len(self.graph.nodes)

        # Store all added edges/shortcuts with their mid_nodes
        # all_edges: list of (u, v, weight, mid_node)
        all_edges: List[Tuple[int, int, float, Optional[int]]] = []

        # First add all original edges to all_edges
        for u in self.graph.nodes:
            for v, (weight, mid) in active_out[u].items():
                all_edges.append((u, v, weight, mid))

        while pq:
            pri, v = heapq.heappop(pq)
            if v in contracted:
                continue

            # Lazy evaluation: recompute priority and verify if it's still minimum
            new_pri, shortcuts = evaluate_priority(v)
            if pq and new_pri > pq[0][0]:
                heapq.heappush(pq, (new_pri, v))
                continue

            # Contract node v
            contracted.add(v)
            self.ranks[v] = current_rank
            current_rank += 1

            # Insert discovered necessary shortcuts
            for u, w, weight in shortcuts:
                # Update active graphs
                if w not in active_out[u] or weight < active_out[u][w][0]:
                    active_out[u][w] = (weight, v)
                    active_in[w][u] = (weight, v)
                    all_edges.append((u, w, weight, v))
                    self.shortcuts_count += 1

            # Update deleted_neighbors counter for all current neighbors
            for u in active_in[v]:
                deleted_neighbors[u] += 1
            for w in active_out[v]:
                deleted_neighbors[w] += 1

            # Remove incident edges of v from active graphs
            for u in list(active_in[v].keys()):
                del active_out[u][v]
            for w in list(active_out[v].keys()):
                del active_in[w][v]
            del active_in[v]
            del active_out[v]

        # Build Upward Forward and Upward Backward graphs (keep minimal weight per directed edge)
        best_edges: Dict[Tuple[int, int], Tuple[float, Optional[int]]] = {}
        for u, v, weight, mid in all_edges:
            if (u, v) not in best_edges or weight < best_edges[(u, v)][0]:
                best_edges[(u, v)] = (weight, mid)

        for (u, v), (weight, mid) in best_edges.items():
            rank_u = self.ranks[u]
            rank_v = self.ranks[v]
            if rank_u < rank_v:
                self.up_forward[u].append((v, weight, mid))
            elif rank_u > rank_v:
                # Edge u -> v has rank_u > rank_v, meaning from target side (v) searching backwards
                # we go to u where rank_u > rank_v
                self.up_backward[v].append((u, weight, mid))

        self.preprocessing_time = time.perf_counter() - t0
        return self.preprocessing_time

    def query(self, source: int, target: int) -> Tuple[float, List[int], int]:
        """
        Bidirectional Upward Search on Contraction Hierarchies.
        
        Returns:
            (shortest_distance, unpacked_path, settled_count)
        """
        if source == target:
            return 0.0, [source], 1

        dist_f: Dict[int, float] = {source: 0.0}
        dist_b: Dict[int, float] = {target: 0.0}

        # Parent pointers store: (pred_node, mid_node)
        pred_f: Dict[int, Tuple[int, Optional[int]]] = {}
        succ_b: Dict[int, Tuple[int, Optional[int]]] = {}

        pq_f = [(0.0, source)]
        pq_b = [(0.0, target)]

        mu = float('inf')
        meet_node: Optional[int] = None
        settled_count = 0

        while pq_f or pq_b:
            # Check stopping condition: if min keys exceed mu, we can terminate
            min_f = pq_f[0][0] if pq_f else float('inf')
            min_b = pq_b[0][0] if pq_b else float('inf')

            if min_f >= mu and min_b >= mu:
                break

            # Forward step
            if pq_f and (not pq_b or min_f <= min_b):
                d_u, u = heapq.heappop(pq_f)
                if d_u > dist_f.get(u, float('inf')):
                    continue
                settled_count += 1

                # Check meeting candidate
                if u in dist_b:
                    cand = d_u + dist_b[u]
                    if cand < mu:
                        mu = cand
                        meet_node = u

                for v, weight, mid in self.up_forward.get(u, []):
                    new_d = d_u + weight
                    if new_d < dist_f.get(v, float('inf')):
                        dist_f[v] = new_d
                        pred_f[v] = (u, mid)
                        heapq.heappush(pq_f, (new_d, v))
                        if v in dist_b:
                            cand = new_d + dist_b[v]
                            if cand < mu:
                                mu = cand
                                meet_node = v

            # Backward step
            elif pq_b:
                d_v, v = heapq.heappop(pq_b)
                if d_v > dist_b.get(v, float('inf')):
                    continue
                settled_count += 1

                # Check meeting candidate
                if v in dist_f:
                    cand = d_v + dist_f[v]
                    if cand < mu:
                        mu = cand
                        meet_node = v

                for u, weight, mid in self.up_backward.get(v, []):
                    new_d = d_v + weight
                    if new_d < dist_b.get(u, float('inf')):
                        dist_b[u] = new_d
                        succ_b[u] = (v, mid)
                        heapq.heappush(pq_b, (new_d, u))
                        if u in dist_f:
                            cand = new_d + dist_f[u]
                            if cand < mu:
                                mu = cand
                                meet_node = u

        if mu == float('inf') or meet_node is None:
            return float('inf'), [], settled_count

        # Path unpacking
        def unpack(u: int, v: int, mid: Optional[int]) -> List[int]:
            if mid is None:
                return [u, v]
            left = unpack(u, mid, self._find_shortcut_mid(u, mid))
            right = unpack(mid, v, self._find_shortcut_mid(mid, v))
            return left[:-1] + right

        # Reconstruct forward segment from source to meet_node
        f_nodes = []
        curr = meet_node
        while curr != source:
            prev_node, mid = pred_f[curr]
            seg = unpack(prev_node, curr, mid)
            f_nodes = seg[1:] + f_nodes
            curr = prev_node
        f_nodes = [source] + f_nodes

        # Reconstruct backward segment from meet_node to target
        b_nodes = []
        curr = meet_node
        while curr != target:
            next_node, mid = succ_b[curr]
            seg = unpack(curr, next_node, mid)
            b_nodes = b_nodes + seg[1:]
            curr = next_node

        full_path = f_nodes + b_nodes
        return mu, full_path, settled_count

    def _find_shortcut_mid(self, u: int, v: int) -> Optional[int]:
        """
        Helper to locate shortcut mid_node in precomputed structures if needed during unpacking.
        """
        # Look in up_forward
        for w, _, mid in self.up_forward.get(u, []):
            if w == v:
                return mid
        # Look in up_backward
        for w, _, mid in self.up_backward.get(v, []):
            if w == u:
                return mid
        return None
