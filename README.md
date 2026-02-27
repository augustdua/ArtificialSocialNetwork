# Artificial Social Network — Generative Models & Mathematical Analysis

Synthetic social network generation and analysis using stochastic block models, Barabási-Albert preferential attachment, and multiplicative attribute graphs (MAG) with multi-dimensional homophily. Built to study the mathematical properties that emerge in real social networks.

## Overview

This project explores how structural properties of social networks — degree distributions, clustering, homophily, assortativity, community structure — arise from simple generative mechanisms. Multiple models are implemented and compared:

1. **Stochastic Block Model (SBM)** with hierarchical attribute blocks
2. **Barabási-Albert (BA)** preferential attachment for scale-free networks
3. **BA + Homophily growth model** combining preferential attachment with multi-attribute affinity matrices
4. **Multiplicative Attribute Graph (MAG)** edge generation with triadic closure and degree-preserving rewiring

## Models

### Stochastic Block Model (`artificialSocialNetwork.py`)

Generates a network where connection probabilities depend on shared block membership across multiple attributes (semester, concentration, ethnicity):

- **Hierarchical probability structure**: `p_in` (same block) > `p_sc` (same semester+concentration, different ethnicity) > `p_s` (same semester only) > `p_out` (different semester)
- **Post-generation augmentation**: club-based edge addition (Jaccard similarity), ethnicity homophily boost, triadic closure (multi-round with decay), and preferential popularity boost
- **Metrics**: global/within-semester assortativity, clustering coefficient, average shortest path length (LCC), connectivity analysis, degree distribution

### Barabási-Albert Network (`BANetwork.py`)

Classic BA model for generating scale-free networks with power-law degree distributions. Includes diagnostics for density, clustering, connected components, and degree statistics.

### BA + Homophily Growth Model (`BAHomphyllyNetwork.py`)

A growth model where each new node attaches to `m` existing nodes with probability proportional to:

```
P(connect to j) ∝ [homophily_score(i,j)] × [degree(j) + δ]^α
```

where `homophily_score` is the product of attribute-specific affinity matrices (MAG model) across concentration, ethnicity, hobby, and career goal dimensions. This separates the effect of preferential attachment (`α`) from attribute-based homophily.

**Analysis includes**: degree/betweenness/eigenvector/closeness centrality, community detection (greedy modularity), rich-club coefficients, and top-central-node profiling.

### MAG Edge Generation (`generateEdges.py`)

Standalone edge generation using multiplicative attribute affinity matrices with:
- Triadic closure (probability per common neighbor path)
- Degree-preserving rewiring with hub-biased sampling

## Network Analysis (`analyzeNetwork.py`)

Comprehensive analysis pipeline computing:
- Degree distribution (linear and log-log scale)
- Clustering coefficients (global transitivity + local average)
- Path-based measures (average shortest path, diameter on LCC)
- Assortativity (degree + per-attribute homophily measurement)
- Centrality summaries (betweenness, closeness, eigenvector)

## Key Files

```
artificialSocialNetwork.py    # SBM generation + augmentation + full metrics
BANetwork.py                  # Barabási-Albert model with diagnostics
BAHomphyllyNetwork.py         # Growth model: preferential attachment × homophily
createNodes.py                # Synthetic student node generation
generateEdges.py              # MAG edge generation + triadic closure + rewiring
analyzeNetwork.py             # Network analysis and degree distribution plots
visualizeNetwrok.py           # Network visualization utilities
```

## Tech Stack

Python, NetworkX, NumPy, Pandas, Matplotlib, Plotly, PyVis

## License

MIT
