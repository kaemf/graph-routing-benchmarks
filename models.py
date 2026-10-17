"""
models.py
Domain models for quarry transport road network and haul truck physical movement.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import math


@dataclass
class Node:
    """
    Quarry network node representing a bench intersection, face loading point,
    ramp entrance/exit, crusher, or waste dump.
    """
    node_id: int
    x: float
    y: float
    z: float  # Elevation in meters (bench / horizon height)
    horizon: int = 0  # Horizon index (0 = surface, 1 = -15m, 2 = -30m, etc.)
    node_type: str = "ramp"  # 'surface_crusher', 'dump', 'trunk_ramp', 'spiral_ramp', 'bench_face'


@dataclass
class Edge:
    """
    Directed edge in the quarry road network with grade and haulage physics attributes.
    """
    edge_id: int
    u: int
    v: int
    length: float  # 3D Euclidean length in meters
    grade: float   # Longitudinal slope (grade) = dz / horizontal_dist (positive = uphill)
    is_trunk: bool = False
    speed_loaded: float = 25.0  # km/h
    speed_empty: float = 35.0   # km/h
    weight: float = 1.0         # Travel time in seconds (cost metric)


class Graph:
    """
    High-performance directed weighted graph optimized for shortest-path routing,
    ALT precomputation, and Contraction Hierarchies.
    """

    def __init__(self):
        self.nodes: Dict[int, Node] = {}
        # Outgoing adjacency list: adj[u] = [(v, weight, edge_id), ...]
        self.adj: Dict[int, List[Tuple[int, float, int]]] = {}
        # Incoming adjacency list: rev_adj[v] = [(u, weight, edge_id), ...]
        self.rev_adj: Dict[int, List[Tuple[int, float, int]]] = {}
        self.edges: Dict[int, Edge] = {}
        self._next_edge_id = 0

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    def add_node(self, node_id: int, x: float, y: float, z: float, horizon: int = 0, node_type: str = "ramp") -> Node:
        node = Node(node_id=node_id, x=x, y=y, z=z, horizon=horizon, node_type=node_type)
        self.nodes[node_id] = node
        if node_id not in self.adj:
            self.adj[node_id] = []
        if node_id not in self.rev_adj:
            self.rev_adj[node_id] = []
        return node

    def add_edge(
        self,
        u: int,
        v: int,
        is_trunk: bool = False,
        custom_weight: Optional[float] = None,
        loaded_haul: bool = True
    ) -> Edge:
        """
        Adds directed edge u -> v with realistic mining haul truck kinematics.
        
        Grade resistance model:
          - Rolling resistance coefficient: w0 ~ 0.02 (2% for high-grade trunk, 0.035 for bench)
          - Grade slope: i = (z_v - z_u) / horiz_dist
          - Total resistance: W_res = w0 + i
          - Speed profile:
              If uphill (i > 0): speed is power-limited by diesel/electric transmission:
                  v_loaded = max(8.0, 32.0 / (1.0 + 10.0 * i)) km/h
                  v_empty  = max(15.0, 48.0 / (1.0 + 4.0 * i)) km/h
              If downhill (i < 0): speed is retarder/brake limited for safety:
                  v_loaded = max(18.0, 30.0 + 10.0 * i) km/h (safe retarding on 8% slope ~ 22 km/h)
                  v_empty  = max(25.0, 40.0 + 15.0 * i) km/h
              If flat:
                  v_loaded = 35.0 km/h (trunk: 42 km/h)
                  v_empty  = 45.0 km/h (trunk: 52 km/h)
          - Edge weight: travel time in seconds: t = (length / (speed_kmh / 3.6))
        """
        if u not in self.nodes or v not in self.nodes:
            raise ValueError(f"Nodes {u} and {v} must be added to graph before adding edge.")

        node_u = self.nodes[u]
        node_v = self.nodes[v]

        dx = node_v.x - node_u.x
        dy = node_v.y - node_u.y
        dz = node_v.z - node_u.z
        horiz_dist = math.hypot(dx, dy)
        length_3d = math.sqrt(horiz_dist ** 2 + dz ** 2)
        if length_3d < 1e-4:
            length_3d = 1e-4

        grade = dz / max(horiz_dist, 1.0)

        # Trunk roads have superior paved surface (lower rolling resistance, higher speeds)
        trunk_bonus = 1.25 if is_trunk else 1.0

        if grade > 0.005:
            # Uphill haulage (typically loaded hauling out of pit)
            v_loaded = max(8.0, (28.0 * trunk_bonus) / (1.0 + 9.5 * grade))
            v_empty = max(14.0, (42.0 * trunk_bonus) / (1.0 + 4.0 * grade))
        elif grade < -0.005:
            # Downhill haulage (speed limited by hydraulic retarder)
            v_loaded = max(18.0, (28.0 + 12.0 * grade) * trunk_bonus)
            v_empty = max(24.0, (38.0 + 16.0 * grade) * trunk_bonus)
        else:
            # Flat haulage
            v_loaded = 32.0 * trunk_bonus
            v_empty = 44.0 * trunk_bonus

        chosen_speed = v_loaded if loaded_haul else v_empty

        if custom_weight is not None:
            weight = float(custom_weight)
        else:
            speed_ms = chosen_speed / 3.6
            weight = length_3d / speed_ms

        edge_id = self._next_edge_id
        self._next_edge_id += 1

        edge = Edge(
            edge_id=edge_id,
            u=u,
            v=v,
            length=length_3d,
            grade=grade,
            is_trunk=is_trunk,
            speed_loaded=v_loaded,
            speed_empty=v_empty,
            weight=weight
        )

        self.edges[edge_id] = edge
        self.adj[u].append((v, weight, edge_id))
        self.rev_adj[v].append((u, weight, edge_id))
        return edge

    def get_neighbors(self, u: int) -> List[Tuple[int, float, int]]:
        return self.adj.get(u, [])

    def get_in_neighbors(self, v: int) -> List[Tuple[int, float, int]]:
        return self.rev_adj.get(v, [])
