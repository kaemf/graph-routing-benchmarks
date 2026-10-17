"""
test_routing.py
Comprehensive unit tests for Quarry haulage domain models, Dijkstra, ALT, and Contraction Hierarchies.
"""

import unittest
import math
import sys
import os

try:
    from QuarryRoutingKP01.models import Graph, Node, Edge
    from QuarryRoutingKP01.dijkstra import dijkstra, bidirectional_dijkstra
    from QuarryRoutingKP01.alt import ALT
    from QuarryRoutingKP01.ch import ContractionHierarchies
    from QuarryRoutingKP01.generators import (
        generate_quarry_network,
        generate_adversarial_grid
    )
except ImportError:
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from models import Graph, Node, Edge
    from dijkstra import dijkstra, bidirectional_dijkstra
    from alt import ALT
    from ch import ContractionHierarchies
    from generators import (
        generate_quarry_network,
        generate_adversarial_grid
    )


class TestQuarryRouting(unittest.TestCase):

    def setUp(self):
        # Small controlled test graph (5 nodes, known topology)
        self.toy_graph = Graph()
        self.toy_graph.add_node(0, x=0.0, y=0.0, z=0.0)
        self.toy_graph.add_node(1, x=100.0, y=0.0, z=10.0)
        self.toy_graph.add_node(2, x=0.0, y=100.0, z=-5.0)
        self.toy_graph.add_node(3, x=100.0, y=100.0, z=5.0)
        self.toy_graph.add_node(4, x=200.0, y=50.0, z=0.0)

        # Edges with explicit custom weights
        self.toy_graph.add_edge(0, 1, custom_weight=10.0)
        self.toy_graph.add_edge(0, 2, custom_weight=5.0)
        self.toy_graph.add_edge(1, 3, custom_weight=1.0)
        self.toy_graph.add_edge(2, 1, custom_weight=3.0)
        self.toy_graph.add_edge(2, 3, custom_weight=9.0)
        self.toy_graph.add_edge(3, 4, custom_weight=4.0)
        self.toy_graph.add_edge(1, 4, custom_weight=7.0)

    def test_grade_resistance_physics(self):
        """Test grade resistance and speed variations with road slope."""
        g = Graph()
        g.add_node(0, x=0.0, y=0.0, z=0.0)
        g.add_node(1, x=100.0, y=0.0, z=15.0)  # Uphill (15% slope)
        g.add_node(2, x=0.0, y=100.0, z=-15.0) # Downhill (-15% slope)
        g.add_node(3, x=100.0, y=100.0, z=0.0) # Flat

        e_up = g.add_edge(0, 1, loaded_haul=True)
        e_down = g.add_edge(0, 2, loaded_haul=True)
        e_flat = g.add_edge(0, 3, loaded_haul=True)

        self.assertGreater(e_up.grade, 0.10)
        self.assertLess(e_down.grade, -0.10)
        self.assertAlmostEqual(e_flat.grade, 0.0, delta=1e-3)

        # Loaded truck climbs uphill slower than flat
        self.assertLess(e_up.speed_loaded, e_flat.speed_loaded)
        # Downhill speed is restricted by retarding limit
        self.assertLessEqual(e_down.speed_loaded, 30.0)

    def test_dijkstra_and_bidirectional_toy_graph(self):
        """Test Dijkstra and Bidirectional Dijkstra on toy graph."""
        # Shortest path from 0 to 4:
        # 0 -> 2 (5) -> 1 (3) -> 3 (1) -> 4 (4) = 13.0
        d_uni, path_uni, _ = dijkstra(self.toy_graph, 0, 4)
        d_bi, path_bi, _ = bidirectional_dijkstra(self.toy_graph, 0, 4)

        self.assertAlmostEqual(d_uni, 13.0, places=5)
        self.assertAlmostEqual(d_bi, 13.0, places=5)
        self.assertEqual(path_uni, [0, 2, 1, 3, 4])
        self.assertEqual(path_bi, [0, 2, 1, 3, 4])

    def test_alt_and_ch_on_quarry_network(self):
        """Verify 100% path cost equality between Dijkstra, ALT, and CH on quarry network."""
        # Generate small quarry network
        quarry = generate_quarry_network(num_horizons=4, points_per_horizon=25, seed=123)
        self.assertGreater(quarry.num_nodes, 80)
        self.assertGreater(quarry.num_edges, 200)

        # Initialize and preprocess ALT
        alt_router = ALT(quarry, num_landmarks=6, strategy="farthest", seed=123)
        alt_router.preprocess()

        # Initialize and preprocess CH
        ch_engine = ContractionHierarchies(quarry, witness_settled_limit=30)
        ch_engine.preprocess()

        # Test 20 diverse queries (s, t) across different benches
        nodes = list(quarry.nodes.keys())
        for i in range(20):
            s = nodes[i * 4 % len(nodes)]
            t = nodes[(i * 7 + 13) % len(nodes)]
            if s == t:
                continue

            dist_dijk, path_dijk, _ = dijkstra(quarry, s, t)
            dist_bi, path_bi, _ = bidirectional_dijkstra(quarry, s, t)
            dist_alt, path_alt, _ = alt_router.query(s, t)
            dist_ch, path_ch, _ = ch_engine.query(s, t)

            if math.isinf(dist_dijk):
                self.assertTrue(math.isinf(dist_alt))
                self.assertTrue(math.isinf(dist_ch))
                continue

            # Verify exact costs match
            self.assertAlmostEqual(dist_bi, dist_dijk, places=4, msg=f"Bi-Dijkstra mismatch for {s}->{t}")
            self.assertAlmostEqual(dist_alt, dist_dijk, places=4, msg=f"ALT mismatch for {s}->{t}")
            self.assertAlmostEqual(dist_ch, dist_dijk, places=4, msg=f"CH mismatch for {s}->{t}")

            # Verify path validity for CH
            self.assertEqual(path_ch[0], s)
            self.assertEqual(path_ch[-1], t)

            # Check path continuity and total weight
            path_weight = 0.0
            for u_node, v_node in zip(path_ch[:-1], path_ch[1:]):
                # Ensure edge exists in original quarry graph
                found = False
                min_w = float('inf')
                for w_nxt, w_cost, _ in quarry.get_neighbors(u_node):
                    if w_nxt == v_node:
                        found = True
                        min_w = min(min_w, w_cost)
                self.assertTrue(found, f"Edge ({u_node}->{v_node}) not in original graph!")
                path_weight += min_w

            self.assertAlmostEqual(path_weight, dist_dijk, places=4)


if __name__ == '__main__':
    unittest.main()
