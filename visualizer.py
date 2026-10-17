"""
visualizer.py
Scientific visualization module generating high-resolution publication-grade figures (300 DPI).
Figures:
  1. fig1_quarry_network_topology.png: 3D/2D quarry bench layout, spiral ramps & trunk corridors.
  2. fig2_alt_landmarks_potential.png: ALT landmark distribution and heuristic potential field.
  3. fig3_ch_hierarchy_shortcuts.png: Contraction Hierarchies level distribution & shortcut densities.
  4. fig4_query_time_scaling.png: Query time scaling vs graph size (log-log scale).
  5. fig5_settled_nodes_reduction.png: Settled nodes search space reduction across Dijkstra rank.
  6. fig6_grid_adversarial_breakdown.png: CH performance breakdown on adversarial grid vs quarry.
  7. fig7_break_even_analysis.png: Cumulative time curves and break-even point Q*.
  8. fig8_vargha_delaney_bootstrap.png: Vargha-Delaney A12 effect size with 95% Bootstrap CIs.
"""

import os
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import Dict, List, Any
try:
    from .models import Graph
    from .alt import ALT
    from .ch import ContractionHierarchies
except ImportError:
    from models import Graph
    from alt import ALT
    from ch import ContractionHierarchies



def plot_quarry_network_topology(graph: Graph, output_path: str):
    """
    Fig 1: 3D perspective and 2D projection of quarry benches, spiral ramps, and trunk corridors.
    """
    fig = plt.figure(figsize=(14, 6), dpi=300)

    # 3D Plot
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    # 2D Plan View
    ax2 = fig.add_subplot(1, 2, 2)

    xs = [n.x for n in graph.nodes.values()]
    ys = [n.y for n in graph.nodes.values()]
    zs = [n.z for n in graph.nodes.values()]
    horizons = [n.horizon for n in graph.nodes.values()]

    # Draw edges in 3D (sample subset for clarity)
    edge_sample = list(graph.edges.values())
    if len(edge_sample) > 3000:
        edge_sample = edge_sample[:3000]

    for edge in edge_sample:
        u_node = graph.nodes[edge.u]
        v_node = graph.nodes[edge.v]
        color = '#d95f02' if edge.is_trunk else '#7570b3'
        lw = 1.8 if edge.is_trunk else 0.4
        alpha = 0.9 if edge.is_trunk else 0.35
        ax1.plot([u_node.x, v_node.x], [u_node.y, v_node.y], [u_node.z, v_node.z],
                 color=color, linewidth=lw, alpha=alpha)

    scatter1 = ax1.scatter(xs, ys, zs, c=zs, cmap='viridis', s=8, alpha=0.8, edgecolors='none')
    ax1.set_title("3D Quarry Pit & Spiral Haulage Ramps", fontsize=12, fontweight='bold', pad=12)
    ax1.set_xlabel("X (m)", fontsize=10)
    ax1.set_ylabel("Y (m)", fontsize=10)
    ax1.set_zlabel("Elevation Z (m)", fontsize=10)
    cbar1 = plt.colorbar(scatter1, ax=ax1, shrink=0.6, pad=0.1)
    cbar1.set_label("Horizon Elevation (m)", fontsize=9)

    # 2D Plan view
    for edge in edge_sample:
        u_node = graph.nodes[edge.u]
        v_node = graph.nodes[edge.v]
        color = '#d95f02' if edge.is_trunk else '#8da0cb'
        lw = 1.5 if edge.is_trunk else 0.3
        alpha = 0.9 if edge.is_trunk else 0.3
        ax2.plot([u_node.x, v_node.x], [u_node.y, v_node.y], color=color, linewidth=lw, alpha=alpha)

    scatter2 = ax2.scatter(xs, ys, c=zs, cmap='viridis', s=12, alpha=0.85, edgecolors='none')
    ax2.set_title("2D Plan View: Concentric Benches & Trunk Corridors", fontsize=12, fontweight='bold')
    ax2.set_xlabel("X (m)", fontsize=10)
    ax2.set_ylabel("Y (m)", fontsize=10)
    ax2.set_aspect('equal')
    ax2.grid(True, linestyle='--', alpha=0.4)

    # Legend for edge types
    from matplotlib.lines import Line2D
    custom_lines = [
        Line2D([0], [0], color='#d95f02', lw=2, label='Capital Trunk Corridor'),
        Line2D([0], [0], color='#7570b3', lw=1, label='Bench Road / Spiral Ramp')
    ]
    ax2.legend(handles=custom_lines, loc='upper right', frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_alt_landmarks_potential(graph: Graph, alt_router: ALT, target_node: int, output_path: str):
    """
    Fig 2: ALT landmarks layout and heuristic potential isolines towards target node.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

    xs = np.array([graph.nodes[nid].x for nid in alt_router.node_ids])
    ys = np.array([graph.nodes[nid].y for nid in alt_router.node_ids])

    # Plot graph nodes
    ax1.scatter(xs, ys, color='#cccccc', s=10, alpha=0.5, label='Network Nodes')

    # Highlight landmarks
    lm_xs = [graph.nodes[lm].x for lm in alt_router.landmarks]
    lm_ys = [graph.nodes[lm].y for lm in alt_router.landmarks]
    ax1.scatter(lm_xs, lm_ys, color='#e41a1c', s=120, marker='^', edgecolors='black',
                linewidths=1.5, zorder=5, label=f'ALT Landmarks (k={len(alt_router.landmarks)})')

    # Highlight target node
    t_node = graph.nodes[target_node]
    ax1.scatter([t_node.x], [t_node.y], color='#4daf4a', s=160, marker='*', edgecolors='black',
                linewidths=1.5, zorder=6, label=f'Target Node ({target_node})')

    ax1.set_title("ALT Landmark Placement (Planar Farthest)", fontsize=12, fontweight='bold')
    ax1.set_xlabel("X (m)", fontsize=10)
    ax1.set_ylabel("Y (m)", fontsize=10)
    ax1.set_aspect('equal')
    ax1.grid(True, linestyle='--', alpha=0.3)
    ax1.legend(loc='lower left', frameon=True, fontsize=9)

    # Compute heuristic potential field towards target for all nodes
    t_idx = alt_router.node_to_idx[target_node]
    d_L_t = alt_router.dist_from_landmark[:, t_idx]
    d_t_L = alt_router.dist_to_landmark[:, t_idx]

    potentials = []
    for nid in alt_router.node_ids:
        u_idx = alt_router.node_to_idx[nid]
        diff1 = d_L_t - alt_router.dist_from_landmark[:, u_idx]
        diff2 = alt_router.dist_to_landmark[:, u_idx] - d_t_L
        h_val = max(diff1.max(), diff2.max(), 0.0)
        potentials.append(h_val)

    potentials = np.array(potentials)

    sc2 = ax2.scatter(xs, ys, c=potentials, cmap='magma_r', s=18, alpha=0.85, edgecolors='none')
    ax2.scatter(lm_xs, lm_ys, color='cyan', s=90, marker='^', edgecolors='black', linewidths=1.2, zorder=5)
    ax2.scatter([t_node.x], [t_node.y], color='lime', s=180, marker='*', edgecolors='black', linewidths=1.5, zorder=6)

    cbar = plt.colorbar(sc2, ax=ax2, pad=0.03)
    cbar.set_label("Triangle Inequality Lower Bound h(u, t) [s]", fontsize=9)

    ax2.set_title("Heuristic Potential Gradient Toward Target", fontsize=12, fontweight='bold')
    ax2.set_xlabel("X (m)", fontsize=10)
    ax2.set_ylabel("Y (m)", fontsize=10)
    ax2.set_aspect('equal')
    ax2.grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_ch_hierarchy_shortcuts(ch_engine: ContractionHierarchies, output_path: str):
    """
    Fig 3: Contraction Hierarchies level structure, ranks, and shortcut density distribution.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    ranks = list(ch_engine.ranks.values())
    ranks.sort()

    # 1. Shortcut distribution across contracted rank deciles
    num_deciles = 10
    total_nodes = len(ranks)
    decile_bounds = np.linspace(0, total_nodes, num_deciles + 1, dtype=int)

    shortcuts_per_decile = np.zeros(num_deciles)
    for u in ch_engine.graph.nodes:
        r_u = ch_engine.ranks[u]
        decile_idx = min(num_deciles - 1, int(r_u / (total_nodes / num_deciles)))
        for _, _, mid in ch_engine.up_forward.get(u, []):
            if mid is not None:
                shortcuts_per_decile[decile_idx] += 1

    decile_labels = [f"D{i+1}" for i in range(num_deciles)]
    ax1.bar(decile_labels, shortcuts_per_decile, color='#1f78b4', edgecolor='black', alpha=0.85)
    ax1.set_title("Shortcuts Generated Across Contraction Deciles", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Contraction Order Decile (Bottom-to-Top Hierarchy)", fontsize=10)
    ax1.set_ylabel("Shortcut Edges Added", fontsize=10)
    ax1.grid(axis='y', linestyle='--', alpha=0.4)

    # 2. Cumulative node ranks vs degree
    degrees = [len(ch_engine.up_forward[nid]) + len(ch_engine.up_backward[nid]) for nid in ch_engine.graph.nodes]
    ax2.scatter(ranks, degrees, color='#33a02c', alpha=0.5, s=15, edgecolors='none')
    ax2.set_title("Upward Search Degree vs Node Rank", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Node Rank in Contraction Hierarchy", fontsize=10)
    ax2.set_ylabel("Upward Degree (Forward + Backward)", fontsize=10)
    ax2.grid(True, linestyle='--', alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_query_time_scaling(scaling_data: Dict[str, Any], output_path: str):
    """
    Fig 4: Query time scaling vs graph edge count (log-log scale).
    """
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)

    edge_counts = scaling_data["edge_counts"]
    algorithms = ["Dijkstra", "Bidirectional_Dijkstra", "ALT", "CH"]
    colors = {"Dijkstra": "#e41a1c", "Bidirectional_Dijkstra": "#377eb8", "ALT": "#4daf4a", "CH": "#984ea3"}
    markers = {"Dijkstra": "o", "Bidirectional_Dijkstra": "s", "ALT": "^", "CH": "D"}
    labels = {
        "Dijkstra": "Unidirectional Dijkstra",
        "Bidirectional_Dijkstra": "Bidirectional Dijkstra",
        "ALT": "ALT (16 Landmarks)",
        "CH": "Contraction Hierarchies (CH)"
    }

    for algo in algorithms:
        times_ms = scaling_data[algo]["median_times_ms"]
        ax.plot(edge_counts, times_ms, marker=markers[algo], color=colors[algo],
                linewidth=2.2, markersize=8, label=labels[algo])

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_title("Query Time Scaling vs Road Network Size (|E|)", fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel("Number of Graph Edges |E| (log scale)", fontsize=11)
    ax.set_ylabel("Median Query Time [ms] (log scale)", fontsize=11)
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_settled_nodes_reduction(rank_data: Dict[str, Any], output_path: str):
    """
    Fig 5: Settled nodes search space reduction across Dijkstra rank.
    """
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)

    dijkstra_ranks = rank_data["dijkstra_ranks"]  # e.g., 2^4, 2^6, 2^8, 2^10...
    rank_labels = [f"$2^{{{int(math.log2(r))}}}$" for r in dijkstra_ranks]

    algorithms = ["Dijkstra", "Bidirectional_Dijkstra", "ALT", "CH"]
    colors = {"Dijkstra": "#e41a1c", "Bidirectional_Dijkstra": "#377eb8", "ALT": "#4daf4a", "CH": "#984ea3"}
    markers = {"Dijkstra": "o", "Bidirectional_Dijkstra": "s", "ALT": "^", "CH": "D"}
    labels = {
        "Dijkstra": "Unidirectional Dijkstra",
        "Bidirectional_Dijkstra": "Bidirectional Dijkstra",
        "ALT": "ALT (A* Landmarks)",
        "CH": "Contraction Hierarchies"
    }

    for algo in algorithms:
        settled_vals = rank_data[algo]["median_settled"]
        ax.plot(dijkstra_ranks, settled_vals, marker=markers[algo], color=colors[algo],
                linewidth=2.2, markersize=8, label=labels[algo])

    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_title("Search Space Reduction (Settled Nodes) by Dijkstra Rank", fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel("Dijkstra Rank (Trip Distance Scope)", fontsize=11)
    ax.set_ylabel("Median Number of Settled Nodes (log scale)", fontsize=11)
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_grid_adversarial_breakdown(comparison_data: Dict[str, Any], output_path: str):
    """
    Fig 6: Breakdown of CH preprocessing time and shortcut ratio on Adversarial Grid vs Quarry Network.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

    categories = ["Quarry Network\n(Hierarchical)", "Adversarial 2D Grid\n(Homogeneous)"]
    preproc_times = [comparison_data["quarry"]["preproc_time_s"], comparison_data["grid"]["preproc_time_s"]]
    shortcut_ratios = [comparison_data["quarry"]["shortcut_ratio"], comparison_data["grid"]["shortcut_ratio"]]

    colors = ['#2ca02c', '#d62728']

    ax1.bar(categories, preproc_times, color=colors, edgecolor='black', width=0.55, alpha=0.85)
    ax1.set_title("CH Preprocessing Time Overhead", fontsize=12, fontweight='bold')
    ax1.set_ylabel("Preprocessing Time [s]", fontsize=10)
    ax1.grid(axis='y', linestyle='--', alpha=0.4)
    for i, v in enumerate(preproc_times):
        ax1.text(i, v * 1.03, f"{v:.2f} s", ha='center', fontweight='bold', fontsize=10)

    ax2.bar(categories, shortcut_ratios, color=colors, edgecolor='black', width=0.55, alpha=0.85)
    ax2.set_title("Shortcut Density (|Shortcuts| / |Original Edges|)", fontsize=12, fontweight='bold')
    ax2.set_ylabel("Shortcut Ratio", fontsize=10)
    ax2.grid(axis='y', linestyle='--', alpha=0.4)
    for i, v in enumerate(shortcut_ratios):
        ax2.text(i, v * 1.03, f"{v:.2f}x", ha='center', fontweight='bold', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_break_even_analysis(break_even_data: Dict[str, Any], output_path: str):
    """
    Fig 7: Cumulative runtime curves: T_total(Q) = T_preproc + Q * T_query, identifying break-even point Q*.
    """
    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)

    max_q = break_even_data["max_queries"]
    q_range = np.linspace(0, max_q, 500)

    # Times in seconds
    t_dijkstra_query = break_even_data["dijkstra_query_s"]
    t_bidir_query = break_even_data["bidir_query_s"]
    t_alt_preproc = break_even_data["alt_preproc_s"]
    t_alt_query = break_even_data["alt_query_s"]
    t_ch_preproc = break_even_data["ch_preproc_s"]
    t_ch_query = break_even_data["ch_query_s"]

    # Cumulative times
    cum_dijkstra = q_range * t_dijkstra_query
    cum_bidir = q_range * t_bidir_query
    cum_alt = t_alt_preproc + q_range * t_alt_query
    cum_ch = t_ch_preproc + q_range * t_ch_query

    ax.plot(q_range, cum_dijkstra, color='#e41a1c', lw=2.2, label='Unidirectional Dijkstra (No preproc)')
    ax.plot(q_range, cum_bidir, color='#377eb8', lw=2.0, linestyle='--', label='Bidirectional Dijkstra (No preproc)')
    ax.plot(q_range, cum_alt, color='#4daf4a', lw=2.2, label=f'ALT (Preproc: {t_alt_preproc:.2f}s)')
    ax.plot(q_range, cum_ch, color='#984ea3', lw=2.2, label=f'CH (Preproc: {t_ch_preproc:.2f}s)')

    # Break-even point for CH vs Dijkstra
    q_star_ch = t_ch_preproc / max(1e-9, (t_dijkstra_query - t_ch_query))
    if q_star_ch <= max_q:
        y_star = t_ch_preproc + q_star_ch * t_ch_query
        ax.scatter([q_star_ch], [y_star], color='black', s=80, zorder=5)
        ax.annotate(f"CH Break-Even $Q^* = {int(q_star_ch)}$ queries",
                    xy=(q_star_ch, y_star), xytext=(q_star_ch * 1.15, y_star * 0.75),
                    arrowprops=dict(facecolor='black', arrowstyle='->', lw=1.2),
                    fontweight='bold', fontsize=9)

    ax.set_title("Break-Even Analysis: Cumulative CPU Time vs Query Volume", fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel("Query Volume Q (Number of Dispatch Requests)", fontsize=11)
    ax.set_ylabel("Total Computational Time [s]", fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(frameon=True, fontsize=10, loc='upper left')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_vargha_delaney_bootstrap(effect_data: Dict[str, Any], output_path: str):
    """
    Fig 8: Vargha-Delaney A12 effect size with 95% Bootstrap Confidence Intervals.
    """
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

    pairs = effect_data["pairs"]  # e.g., ["Bi-Dijkstra vs Dijkstra", "ALT vs Dijkstra", "CH vs Dijkstra"]
    a12_values = effect_data["a12_values"]
    ci_lowers = effect_data["ci_lowers"]
    ci_uppers = effect_data["ci_uppers"]

    y_pos = np.arange(len(pairs))
    y_err = [np.array(a12_values) - np.array(ci_lowers), np.array(ci_uppers) - np.array(a12_values)]

    ax.errorbar(a12_values, y_pos, xerr=y_err, fmt='o', color='#1f77b4', ecolor='#1f77b4',
                elinewidth=2.5, capsize=6, markersize=8, label='A12 Estimate & 95% Bootstrap CI')

    # Reference lines for effect size interpretation
    ax.axvline(0.5, color='gray', linestyle='--', linewidth=1.5, label='No effect (A12 = 0.5)')
    ax.axvline(0.64, color='orange', linestyle=':', linewidth=1.2, label='Medium effect (0.64)')
    ax.axvline(0.71, color='red', linestyle=':', linewidth=1.2, label='Large effect (0.71)')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(pairs, fontsize=10)
    ax.set_xlabel("Vargha-Delaney Effect Size $A_{12}$ (Query Speedup / Settled Nodes)", fontsize=11)
    ax.set_title("Non-Parametric Effect Size with 95% Bootstrap CI", fontsize=13, fontweight='bold', pad=12)
    ax.set_xlim(0.35, 1.05)
    ax.grid(axis='x', linestyle='--', alpha=0.4)
    ax.legend(frameon=True, fontsize=9, loc='lower right')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
