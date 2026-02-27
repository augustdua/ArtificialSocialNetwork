import numpy as np
import pandas as pd
import itertools
import random
from collections import defaultdict

# === Configuration Variables ===
NODES_FILE = "nodes.csv"       # Path to nodes CSV
OUTPUT_FILE = "edges.csv"      # Path to save edges

# Attribute categories
CONCENTRATIONS = [
    "Algebra & Number Theory",
    "Analysis & Topology",
    "Statistics & Stochastic Processes",
    "Applied & Computational Math",
]
ETHNICITIES = ["German", "European (non-German)", "Asian", "Other International"]
HOBBIES = ["Sports", "Music", "Programming", "Reading & Books"]
CAREER_GOALS = ["Industry", "Academic Research", "Teaching", "Startups"]

# Homophily probabilities (MAG model)
P_SAME_CONC, P_DIFF_CONC = 0.9, 0.1
P_SAME_ETH,  P_DIFF_ETH  = 0.8, 0.1
P_SAME_HOB,  P_DIFF_HOB  = 0.7, 0.1
P_SAME_CARE, P_DIFF_CARE = 0.6, 0.1
MAG_GLOBAL_DENSITY_SCALER = 1.0

# Triadic Closure
ENABLE_TRIADIC_CLOSURE = True
P_PER_COMMON_NEIGHBOR_PATH = 0.1

# Degree-Preserving Rewiring
ENABLE_REWIRING = True
NUM_REWIRES = 5000          # Target number of rewires
PA_DELTA_DEGREE = 100         # Offset for hub sampling (increase to favor hubs)
HUB_SAMPLING_EXPONENT = 4  # Exponent for preferential hub bias (>1 accentuates hubs)
REMOVAL_WEIGHT_EXPONENT = 1.0 # Exponent for removal weight (>=1 to focus on lowest-degree)

# --- Build attribute affinity matrices ---
thetas_list = []
for categories, (p_same, p_diff) in zip(
    [CONCENTRATIONS, ETHNICITIES, HOBBIES, CAREER_GOALS],
    [(P_SAME_CONC, P_DIFF_CONC), (P_SAME_ETH, P_DIFF_ETH),
     (P_SAME_HOB, P_DIFF_HOB), (P_SAME_CARE, P_DIFF_CARE)]
):
    size = len(categories)
    mat = np.full((size, size), p_diff)
    np.fill_diagonal(mat, p_same)
    thetas_list.append(mat)

# --- Main function ---
def main():
    # Load nodes and attributes
    df_nodes = pd.read_csv(NODES_FILE)
    node_ids = df_nodes['node_id'].values
    n = len(node_ids)

    # Encode attributes
    attr_maps = [
        {cat: i for i, cat in enumerate(CONCENTRATIONS)},
        {cat: i for i, cat in enumerate(ETHNICITIES)},
        {cat: i for i, cat in enumerate(HOBBIES)},
        {cat: i for i, cat in enumerate(CAREER_GOALS)}
    ]
    cols = ['concentration_area', 'ethnicity', 'hobby', 'career_goal']
    attrs = np.zeros((n, len(cols)), dtype=int)
    for i, nid in enumerate(node_ids):
        row = df_nodes[df_nodes['node_id'] == nid].iloc[0]
        for d, col in enumerate(cols):
            attrs[i, d] = attr_maps[d][row[col]]

    # Step 1: MAG model edge generation
    edges = set()
    for i, j in itertools.combinations(range(n), 2):
        prob = 1.0
        for dim, theta in enumerate(thetas_list):
            prob *= theta[attrs[i, dim], attrs[j, dim]]
        if np.random.rand() < prob * MAG_GLOBAL_DENSITY_SCALER:
            edges.add(tuple(sorted((node_ids[i], node_ids[j]))))
    print(f"MAG edges: {len(edges)} (avg deg {2*len(edges)/n:.2f})")

    # Step 2: Triadic closure
    if ENABLE_TRIADIC_CLOSURE:
        adj = defaultdict(set)
        for u, v in edges:
            adj[u].add(v); adj[v].add(u)
        new_tc = set()
        for i, j in itertools.combinations(range(n), 2):
            u, w = node_ids[i], node_ids[j]
            if (u, w) in edges:
                continue
            common = adj[u] & adj[w]
            if not common:
                continue
            prob_tc = 1 - (1 - P_PER_COMMON_NEIGHBOR_PATH) ** len(common)
            if np.random.rand() < prob_tc:
                new_tc.add(tuple(sorted((u, w))))
        edges |= new_tc
        print(f"Triadic added: {len(new_tc)} -> total {len(edges)} edges")

    # Step 3: Degree-preserving rewiring
    if ENABLE_REWIRING and NUM_REWIRES > 0:
        # Build adjacency and degree dicts
        adj = defaultdict(set)
        for u, v in edges:
            adj[u].add(v); adj[v].add(u)
        deg = {u: len(adj[u]) for u in node_ids}

        rewired = 0
        all_edges = list(edges)
        while rewired < NUM_REWIRES and all_edges:
            # 3.1: Sample an edge to remove (inversely weighted by degree)
            weights_removal = []
            for u, v in all_edges:
                avg_d = (deg[u] + deg[v]) / 2
                weights_removal.append((1.0 / (avg_d + 1e-6)) ** REMOVAL_WEIGHT_EXPONENT)
            remove_edge = random.choices(all_edges, weights=weights_removal, k=1)[0]

            # 3.2: Sample hub node by (deg + delta)^exponent
            hub_weights = [(deg[x] + PA_DELTA_DEGREE) ** HUB_SAMPLING_EXPONENT for x in node_ids]
            hub = random.choices(node_ids, weights=hub_weights, k=1)[0]

            # 3.3: Choose which endpoint to preserve
            u_rm, v_rm = remove_edge
            if hub != u_rm and v_rm not in adj[hub]:
                new_edge = tuple(sorted((hub, v_rm)))
            elif hub != v_rm and u_rm not in adj[hub]:
                new_edge = tuple(sorted((u_rm, hub)))
            else:
                # cannot rewire this edge; skip
                all_edges.remove(remove_edge)
                continue

            # 3.4: Execute rewire
            edges.remove(remove_edge)
            edges.add(new_edge)

            # Update adjacency & degrees
            adj[u_rm].discard(v_rm); adj[v_rm].discard(u_rm)
            adj[new_edge[0]].add(new_edge[1]); adj[new_edge[1]].add(new_edge[0])
            deg = {u: len(adj[u]) for u in node_ids}

            rewired += 1
            all_edges = list(edges)

        print(f"Rewired {rewired}/{NUM_REWIRES} edges")

    # Final save
    df_out = pd.DataFrame([list(e) for e in edges], columns=['source', 'target'])
    df_out.to_csv(OUTPUT_FILE, index=False)
    print(f"Final edges: {len(edges)} (avg deg {2*len(edges)/n:.2f}) saved to {OUTPUT_FILE}")

if __name__ == '__main__':
    main()
