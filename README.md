**English** | [Українська](README.uk.md) | [Русский](README.ru.md)

# Graph Routing Benchmarks: ALT & Contraction Hierarchies vs. Bidirectional Dijkstra

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Origin:** Master's Coursework — *"Accelerated Shortest-Path Routing Algorithms for Open-Pit Quarry Haulage Networks"*  
> **Original repository name:** `Volkivskyi_KNm-25-1_CW`  
> **Author:** Yaroslav Volkivskyi (Group KNm-25-1, M.Sc. Computer Science, Zhytomyr Polytechnic State University, 2026) · **Advisor:** Oleksandr Prazdnikov

Benchmarking and correctness verification suite comparing four shortest-path routing algorithms on synthetic open-pit quarry haulage networks (asymmetric uphill/downhill travel-time physics, spiral ramps, working benches) and an adversarial uniform grid.

<p align="center">
  <img src="figures/fig1_quarry_network_topology.png" width="49%" alt="Synthetic quarry haulage network topology">
  <img src="figures/fig4_query_time_scaling.png" width="49%" alt="Query latency scaling across network sizes">
</p>

---

## Problem Domain

In deep iron-ore and granite open-pit quarries, heavy haul trucks (45–240 t payload) account for 40–60% of extraction cost. Quarry road graphs have distinct properties compared to standard road maps:

- Spiral haulage ramps with continuous 80–100‰ longitudinal gradients
- Semi-permanent working benches linked to surface arteries, crushers, and waste dumps
- Strong directional edge-weight asymmetry: loaded uphill climbs drop to 12–15 km/h due to grade resistance, while unloaded downhill runs are braking-limited to 25–30 km/h

This repository models these directed weighted graphs (`models.py`, `generators.py`) and benchmarks online shortest-path query acceleration for dispatch systems.

## Implemented Algorithms

All four implementations live in pure Python 3.12 and are verified for 100% distance optimality against classic Dijkstra on every query:

1. **Classic Dijkstra (`dijkstra.py`)** — unidirectional binary-heap (`heapq`) search; baseline reference ($\mathcal{O}(|E| + |V|\log|V|)$).
2. **Bidirectional Dijkstra (`dijkstra.py`)** — simultaneous forward/backward search from $s$ and $t$ with valid stopping criterion on directed asymmetric graphs.
3. **ALT — A\*, Landmarks, Triangle Inequality (`alt.py`)** — preprocessing selects $k=16$ landmarks via farthest/extreme-point strategy and precomputes $d(L, v)$ and $d(v, L)$ for admissible lower-bound potentials $h(v) = \max_L \{ d(v, L) - d(t, L),\; d(L, t) - d(L, v) \}$.
4. **Contraction Hierarchies (`ch.py`)** — node contraction ordered by combined priority (edge difference, contracted neighbors, deleted shortcuts) with local witness-path search to avoid redundant shortcuts; online phase runs upward-only bidirectional search.

## Benchmark Results

Measured outputs from [`results/summary_table.json`](results/summary_table.json) (reproducible via `python3 experiment.py`).

### Preprocessing Scaling (Quarry Networks `N1`–`N5`)

| Scale | Nodes $\|V\|$ | Edges $\|E\|$ | ALT Preproc (s) | ALT Memory (KB) | CH Preproc (s) | CH Shortcuts | Shortcut Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **N1_1k** | 252 | 630 | 0.0087 | 63.0 | 0.050 | 875 | 1.39× |
| **N2_3.5k** | 702 | 1,752 | 0.0245 | 175.5 | 0.339 | 2,648 | 1.51× |
| **N3_8k** | 1,622 | 4,056 | 0.0585 | 405.5 | 2.337 | 7,362 | 1.82× |
| **N4_15k** | 3,082 | 7,784 | 0.1241 | 770.5 | 8.990 | 16,152 | 2.08× |
| **N5_25k** | 5,462 | 13,888 | 0.2734 | 1,365.5 | 63.249 | 43,082 | 3.10× |

### Query Latency & Search Space (`N2_3.5k`, 1,000 random $s$–$t$ pairs, 100% exact match)

| Algorithm | Median Latency (µs) | IQR (µs) | p95 (µs) | Median Settled Nodes | Vargha–Delaney $A_{12}$ (Latency) | Wilcoxon adj. $p$ |
|---|---:|---:|---:|---:|---:|---:|
| **Dijkstra** | 244.2 | 249.1 | 482.9 | 344.5 | baseline | — |
| **Bi-Dijkstra** | 146.3 | 158.2 | 390.7 | 175.5 | 0.334 (medium) | $3.5 \times 10^{-154}$ |
| **ALT (16 landmarks)** | 105.0 | 87.3 | 259.8 | **27.0** | 0.240 (large) | $1.8 \times 10^{-142}$ |
| **Contraction Hierarchies** | **84.5** | **57.4** | **163.4** | 44.0 | **0.179 (large)** | $1.9 \times 10^{-158}$ |

<p align="center">
  <img src="figures/fig5_settled_nodes_reduction.png" width="49%" alt="Settled nodes reduction">
  <img src="figures/fig7_break_even_analysis.png" width="49%" alt="Preprocessing break-even query count">
</p>

### Key Takeaways

- **Correctness:** 100% distance parity verified across all algorithms against Dijkstra (`correctness_verified: true`).
- **Break-even point on `N2`:** ALT pays back preprocessing after **$Q^* \approx 176$** queries; CH pays back after **$Q^* \approx 2,123$** queries (well within a single haulage dispatch shift).
- **ALT vs. CH tradeoff:** ALT shrinks the explored node set aggressively (`27` vs `344.5` median settled nodes) with sub-300 ms preprocessing even at `N5`, making it well-suited when road closures force frequent graph rebuilds; CH achieves the lowest query latency (`84.5 µs` median, `163.4 µs` p95) on static topologies.
- **Adversarial grid breakdown:** On uniform grids lacking highway hierarchy (`figures/fig6_grid_adversarial_breakdown.png`), CH query advantage narrows significantly as shortcut density increases.

## Repository Layout

```text
graph-routing-benchmarks/     # Originally Volkivskyi_KNm-25-1_CW
├── models.py                 # Directed weighted graph & quarry grade-resistance physics
├── dijkstra.py               # Unidirectional and bidirectional Dijkstra
├── alt.py                    # ALT landmark selection, potentials, heuristic search
├── ch.py                     # Contraction Hierarchies (contraction, witness search, query)
├── generators.py             # Quarry topology (spiral ramps, benches) & adversarial grid
├── experiment.py             # End-to-end benchmark runner
├── statistics.py             # Wilcoxon signed-rank, Vargha-Delaney A12, bootstrap CIs
├── visualizer.py             # 300 DPI Matplotlib plots
├── tests/test_routing.py     # Unit and optimality verification tests
├── results/                  # Raw CSV metrics & summary_table.json
└── figures/                  # Generated 300 DPI benchmark & architecture charts
```

## Running Locally

Requirements: Python 3.12+ and `pip`.

```bash
git clone https://github.com/kaemf/graph-routing-benchmarks.git
cd graph-routing-benchmarks
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run verification tests:

```bash
python3 -m unittest discover -s tests
```

Reproduce the full experiment (regenerates `results/` and `figures/`):

```bash
python3 experiment.py
```

## License

Released under the [MIT License](LICENSE). Original Master's coursework by Yaroslav Volkivskyi (`Volkivskyi_KNm-25-1_CW`, Zhytomyr Polytechnic State University, 2026).
