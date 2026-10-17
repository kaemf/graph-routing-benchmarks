"""
generators.py
Network generators for testing and benchmarking shortest-path algorithms:
  1. Open-pit Quarry haul road network (spiral ramps, switchbacks, trunk corridors, bench faces).
  2. Adversarial 2D grid graph (homogeneous non-hierarchical network demonstrating CH fill-in limits).
  3. Clustered hierarchical road network.
"""

import math
import numpy as np
from typing import Tuple
try:
    from .models import Graph
except ImportError:
    from models import Graph



def generate_quarry_network(
    num_horizons: int = 8,
    points_per_horizon: int = 100,
    trunk_ratio: float = 0.15,
    bench_height: float = 15.0,
    seed: int = 42
) -> Graph:
    """
    Generates a realistic 3D open-pit quarry road network.
    
    Structure:
      - Benches (horizons) from surface (h=0) down to pit bottom (h=num_horizons-1).
      - Bowl-shaped geometry: radius R(h) = R_max * (1 - 0.5 * h / num_horizons).
      - Horizontal bench roads (drifts/faces) around the perimeter and cross-cuts.
      - Spiral ramps connecting consecutive horizons with 6-8% longitudinal grade.
      - High-capacity capital trunk ramps linking deep horizons directly to surface crushers/dumps.
    """
    rng = np.random.default_rng(seed)
    graph = Graph()

    r_max = 800.0  # Pit surface radius in meters
    node_id = 0

    # 1. Surface facilities (Crusher station and Waste rock dump)
    crusher_id = node_id
    graph.add_node(crusher_id, x=r_max * 1.25, y=0.0, z=0.0, horizon=0, node_type="surface_crusher")
    node_id += 1

    dump_id = node_id
    graph.add_node(dump_id, x=-r_max * 1.25, y=0.0, z=0.0, horizon=0, node_type="dump")
    node_id += 1

    # Horizon nodes storage: horizon_nodes[h] = [node_ids]
    horizon_nodes = []

    for h in range(num_horizons):
        h_nodes = []
        depth_z = -h * bench_height
        r_current = r_max * (1.0 - 0.45 * (h / max(1, num_horizons)))

        # Points distributed around the perimeter of the horizon
        angles = np.linspace(0, 2 * np.pi, points_per_horizon, endpoint=False)
        # Add slight realistic irregularities to pit shape
        r_jitter = rng.uniform(0.95, 1.05, size=points_per_horizon)

        for i, angle in enumerate(angles):
            px = r_current * r_jitter[i] * math.cos(angle)
            py = r_current * r_jitter[i] * math.sin(angle)
            nid = node_id
            node_id += 1

            n_type = "bench_face" if (i % 5 != 0) else "ramp_junction"
            graph.add_node(nid, x=px, y=py, z=depth_z, horizon=h, node_type=n_type)
            h_nodes.append(nid)

        horizon_nodes.append(h_nodes)

    # 2. Add bench ring roads (horizontal roads around each horizon)
    for h in range(num_horizons):
        nodes = horizon_nodes[h]
        m = len(nodes)
        for i in range(m):
            u = nodes[i]
            v = nodes[(i + 1) % m]
            # Bidirectional perimeter roads
            graph.add_edge(u, v, is_trunk=False)
            graph.add_edge(v, u, is_trunk=False)

            # Cross-cut connectors across the bench interior (for large benches)
            if m >= 20 and i % 10 == 0:
                opp = nodes[(i + m // 2) % m]
                graph.add_edge(u, opp, is_trunk=False)
                graph.add_edge(opp, u, is_trunk=False)

    # 3. Add spiral ramps between consecutive horizons (h -> h+1)
    # Pitch of the spiral is chosen to ensure realistic ramp slope (6-8%)
    for h in range(num_horizons - 1):
        upper_nodes = horizon_nodes[h]
        lower_nodes = horizon_nodes[h + 1]
        m = len(upper_nodes)

        # Number of ramp connections between these horizons
        num_ramps = max(3, int(m * 0.15))
        ramp_step = m // num_ramps

        for r_idx in range(num_ramps):
            u_idx = (r_idx * ramp_step) % m
            # Shift in angle gives realistic spiral ramp run length
            # Ramp length L = bench_height / 0.07 ~ 214 meters
            # Angular lead on perimeter
            angular_lead = max(2, int(m * 0.08))
            v_idx = (u_idx + angular_lead) % len(lower_nodes)

            u = upper_nodes[u_idx]
            v = lower_nodes[v_idx]

            # Ramps are bidirectional (loaded uphill, empty downhill)
            graph.add_edge(u, v, is_trunk=False)
            graph.add_edge(v, u, is_trunk=False)

    # 4. Add high-speed trunk corridors (capital haul roads directly to surface)
    num_trunks = max(2, int(num_horizons * points_per_horizon * trunk_ratio * 0.02))
    for t in range(num_trunks):
        # Pick anchor points on surface
        surf_anchor = horizon_nodes[0][t * (len(horizon_nodes[0]) // num_trunks)]
        # Connect to crusher and dump
        graph.add_edge(surf_anchor, crusher_id, is_trunk=True)
        graph.add_edge(crusher_id, surf_anchor, is_trunk=True)
        graph.add_edge(surf_anchor, dump_id, is_trunk=True)
        graph.add_edge(dump_id, surf_anchor, is_trunk=True)

        # Capital trunk ramp down along an engineered straight-line / switchback trench
        for h in range(num_horizons - 1):
            u = horizon_nodes[h][(t * 17) % len(horizon_nodes[h])]
            v = horizon_nodes[h + 1][(t * 17 + 2) % len(horizon_nodes[h + 1])]
            graph.add_edge(u, v, is_trunk=True)
            graph.add_edge(v, u, is_trunk=True)

    return graph


def generate_adversarial_grid(size: int = 30, seed: int = 42) -> Graph:
    """
    Generates a regular 2D grid graph of dimensions size x size.
    Serves as an adversarial benchmark for Contraction Hierarchies:
    Since all nodes have uniform local degree and no hierarchical highway corridors exist,
    node contraction results in high shortcut fill-in (dense clique formation).
    """
    rng = np.random.default_rng(seed)
    graph = Graph()

    def get_id(r: int, c: int) -> int:
        return r * size + c

    for r in range(size):
        for c in range(size):
            nid = get_id(r, c)
            graph.add_node(nid, x=float(c * 20.0), y=float(r * 20.0), z=0.0, horizon=0, node_type="grid_node")

    for r in range(size):
        for c in range(size):
            u = get_id(r, c)
            # Horizontal neighbor
            if c + 1 < size:
                v = get_id(r, c + 1)
                w1 = rng.uniform(2.0, 6.0)
                w2 = rng.uniform(2.0, 6.0)
                graph.add_edge(u, v, custom_weight=w1)
                graph.add_edge(v, u, custom_weight=w2)
            # Vertical neighbor
            if r + 1 < size:
                v = get_id(r + 1, c)
                w1 = rng.uniform(2.0, 6.0)
                w2 = rng.uniform(2.0, 6.0)
                graph.add_edge(u, v, custom_weight=w1)
                graph.add_edge(v, u, custom_weight=w2)

    return graph


def generate_hierarchical_road_network(
    num_clusters: int = 6,
    nodes_per_cluster: int = 150,
    seed: int = 42
) -> Graph:
    """
    Generates a clustered road network with multi-tier hierarchy:
    dense local streets within clusters and high-speed arterial highways between cluster hubs.
    """
    rng = np.random.default_rng(seed)
    graph = Graph()

    cluster_centers = []
    node_id = 0
    cluster_nodes = []
    cluster_hubs = []

    # 1. Generate cluster hubs
    for c in range(num_clusters):
        angle = 2 * np.pi * c / num_clusters
        cx = 1200.0 * math.cos(angle)
        cy = 1200.0 * math.sin(angle)
        cluster_centers.append((cx, cy))

        c_nodes = []
        # Hub node
        hub_id = node_id
        node_id += 1
        graph.add_node(hub_id, x=cx, y=cy, z=0.0, horizon=0, node_type="cluster_hub")
        c_nodes.append(hub_id)
        cluster_hubs.append(hub_id)

        # Local nodes around cluster center
        for _ in range(nodes_per_cluster - 1):
            px = cx + rng.normal(0, 150.0)
            py = cy + rng.normal(0, 150.0)
            nid = node_id
            node_id += 1
            graph.add_node(nid, x=px, y=py, z=0.0, horizon=0, node_type="local_street")
            c_nodes.append(nid)

        cluster_nodes.append(c_nodes)

    # 2. Local connections within each cluster (Delaunay-like nearest neighbors)
    for c in range(num_clusters):
        c_nodes = cluster_nodes[c]
        coords = np.array([[graph.nodes[nid].x, graph.nodes[nid].y] for nid in c_nodes])

        for i, u in enumerate(c_nodes):
            # Connect to 4 nearest neighbors
            dists = np.sum((coords - coords[i]) ** 2, axis=1)
            nearest_indices = np.argsort(dists)[1:5]
            for idx in nearest_indices:
                v = c_nodes[idx]
                graph.add_edge(u, v, is_trunk=False)

    # 3. Inter-cluster highway arteries connecting hubs
    for c1 in range(num_clusters):
        for c2 in range(c1 + 1, num_clusters):
            h1 = cluster_hubs[c1]
            h2 = cluster_hubs[c2]
            # Connect adjacent clusters and central cross-cutting highways
            if (c2 - c1 == 1) or (c1 == 0 and c2 == num_clusters - 1) or (c2 - c1 == num_clusters // 2):
                graph.add_edge(h1, h2, is_trunk=True)
                graph.add_edge(h2, h1, is_trunk=True)

    return graph
