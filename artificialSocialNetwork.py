import networkx as nx
import random
from itertools import combinations, product # Added product
import matplotlib.pyplot as plt
import pandas as pd
import math
import numpy as np
import plotly.graph_objects as go
import plotly.express as px # For color palettes
import collections # Add near the top with other imports
import pickle

# --- Function to Generate SBM Graph (Sem, Con, Eth blocks) ---
def generate_sbm_graph_multi(N, semesters, concentrations, ethnicities,
                             p_in, p_sc, p_s, p_out, seed=None):
    """
    Generates an SBM graph based on (Semester, Concentration, Ethnicity) blocks.
    p_in: Prob within Same Sem, Con, Eth
    p_sc: Prob within Same Sem, Con, Diff Eth
    p_s:  Prob within Same Sem, Diff Con (any Eth)
    p_out: Prob across Different Sem (any Con, Eth)
    """
    print("  Defining SBM blocks (Sem, Con, Eth)...")
    all_labels = list(product(semesters, concentrations, ethnicities))
    B_potential = len(all_labels)
    print(f"  Potential blocks: {B_potential}")

    if N < B_potential:
        print(f"Warning: N={N} is smaller than the number of potential blocks ({B_potential}). Node assignment might be sparse.")

    base_size = N // B_potential
    remainder = N % B_potential
    block_sizes_potential = [base_size + 1 if i < remainder else base_size for i in range(B_potential)]

    active_blocks_info = [(size, label) for size, label in zip(block_sizes_potential, all_labels) if size > 0]
    if not active_blocks_info:
         print("Error: No non-empty blocks could be formed with the given N.")
         return nx.Graph(), {}, {}, {}

    final_block_sizes = [size for size, label in active_blocks_info]
    final_block_labels = [label for size, label in active_blocks_info] # label is tuple (sem, con, eth)
    B_actual = len(final_block_sizes)
    N_actual = sum(final_block_sizes)
    # Ensure N_actual is not zero if blocks exist but all have size 0 somehow
    if B_actual > 0 and N_actual == 0:
        print("Error: Blocks defined but total size is zero.")
        return nx.Graph(), {}, {}, {}
    # Handle case where N is so small no blocks form
    if B_actual == 0 :
        print("Error: No non-empty blocks formed.")
        return nx.Graph(), {}, {}, {}

    print(f"  Actual blocks used: {B_actual} (avg size: {N_actual / B_actual:.2f})")
    print(f"  Actual nodes in graph: {N_actual}")


    # --- Build the Probability Matrix P based on final_block_labels ---
    print("  Building SBM probability matrix P...")
    P = [[0.0] * B_actual for _ in range(B_actual)]
    for i in range(B_actual):
        for j in range(i, B_actual): # Optimize by filling only half + diagonal
            label_i = final_block_labels[i] # (sem_i, con_i, eth_i)
            label_j = final_block_labels[j] # (sem_j, con_j, eth_j)

            prob = 0.0
            if label_i[0] != label_j[0]: # Different Semester
                prob = p_out
            elif label_i[1] != label_j[1]: # Same Semester, Different Concentration
                prob = p_s
            elif label_i[2] != label_j[2]: # Same Semester, Same Concentration, Different Ethnicity
                prob = p_sc
            else: # Same Semester, Same Concentration, Same Ethnicity
                prob = p_in # Handles i == j case as well

            P[i][j] = prob
            if i != j:
                P[j][i] = prob # Symmetric matrix

    # --- Generate Graph ---
    print("  Generating graph using nx.stochastic_block_model...")
    try:
        # Need to ensure nodelist covers all potential nodes even if some blocks are empty after filtering?
        # No, nodelist should match N_actual. SBM handles the mapping.
        G = nx.stochastic_block_model(final_block_sizes, P, seed=seed, nodelist=range(N_actual))
    except ValueError as e:
        print(f"Error creating SBM: {e}")
        print(f"Block sizes ({len(final_block_sizes)}): {final_block_sizes}")
        print(f"P matrix shape: {len(P)}x{len(P[0]) if P else 0}")
        return nx.Graph(), {}, {}, {}

    # --- Map attributes back to nodes ---
    print("  Mapping attributes to nodes...")
    sem_map = {}
    con_map = {}
    eth_map = {}
    node_block_indices = nx.get_node_attributes(G, 'block')

    nodes_in_graph = list(G.nodes())
    # Check if the number of nodes matches N_actual
    if len(nodes_in_graph) != N_actual:
         print(f"Warning: Generated graph has {len(nodes_in_graph)} nodes, expected {N_actual}.")

    # Check if all nodes got a block attribute
    if len(node_block_indices) != len(nodes_in_graph):
         print(f"Warning: Mismatch between nodes with block attribute ({len(node_block_indices)}) and nodes in graph ({len(nodes_in_graph)}). Some nodes might be missing attributes.")


    for n in nodes_in_graph:
        if n in node_block_indices:
            block_idx = node_block_indices[n]
            if 0 <= block_idx < len(final_block_labels):
                 label = final_block_labels[block_idx]
                 sem_map[n] = label[0]
                 con_map[n] = label[1]
                 eth_map[n] = label[2]
            else:
                 print(f"Warning: Node {n} has invalid block index {block_idx}.")
                 sem_map[n], con_map[n], eth_map[n] = None, None, None
        else:
             # This case might happen if SBM creates isolated nodes not assigned to a block? Unlikely.
             print(f"Warning: Node {n} present in graph but missing 'block' attribute.")
             sem_map[n], con_map[n], eth_map[n] = None, None, None

    print("  SBM generation complete.")
    return G, sem_map, con_map, eth_map

# --- Function to Assign Attributes ---
def assign_attributes(G, sem_map, con_map, eth_map, clubs):
    """
    Assigns semester, concentration, ethnicity (from SBM maps), and random club attributes.
    """
    nodes_in_graph = list(G.nodes())
    valid_sem_map = {n: sem_map[n] for n in nodes_in_graph if n in sem_map and sem_map[n] is not None}
    valid_con_map = {n: con_map[n] for n in nodes_in_graph if n in con_map and con_map[n] is not None}
    valid_eth_map = {n: eth_map[n] for n in nodes_in_graph if n in eth_map and eth_map[n] is not None}

    nx.set_node_attributes(G, valid_sem_map, 'semester')
    nx.set_node_attributes(G, valid_con_map, 'concentration')
    nx.set_node_attributes(G, valid_eth_map, 'ethnicity')

    max_clubs = min(len(clubs), 2)
    club_map = {n: random.sample(clubs, k=random.randint(0, max_clubs)) for n in nodes_in_graph}
    nx.set_node_attributes(G, club_map, 'clubs')

# --- Function to Add Edges Based on Shared Clubs ---
def augment_club_edges(G, alpha=0.2, candidate_size=30):
    """Adds edges between nodes with a probability proportional to their club similarity."""
    nodes = list(G.nodes())
    if len(nodes) < 2 : return
    edges_to_add = set()
    for i in nodes:
        effective_candidate_size = min(candidate_size, len(nodes) - 1)
        if effective_candidate_size <= 0: continue
        possible_neighbors = [n for n in nodes if n != i]
        sample_nodes = random.sample(possible_neighbors, min(len(possible_neighbors), effective_candidate_size))

        clubs_i_data = G.nodes[i].get('clubs')
        if not clubs_i_data: continue
        clubs_i = set(clubs_i_data)
        if not clubs_i: continue

        for j in sample_nodes:
            # Check edge existence using the set for efficiency during loop
            edge = tuple(sorted((i, j)))
            if G.has_edge(i, j) or edge in edges_to_add: continue

            clubs_j_data = G.nodes[j].get('clubs')
            if not clubs_j_data: continue
            clubs_j = set(clubs_j_data)
            if not clubs_j: continue

            intersection_size = len(clubs_i & clubs_j)
            max_len = max(len(clubs_i), len(clubs_j))
            if max_len == 0: continue
            sim = intersection_size / max_len
            if random.random() < alpha * sim:
                edges_to_add.add(edge) # Add sorted tuple to set

    G.add_edges_from(edges_to_add) # Add all unique edges from set
    print(f"    Added {len(edges_to_add)} edges based on clubs.")

def augment_ethnicity_edges(G, beta=0.1, candidate_size=30):
    """Adds edges between nodes of the same ethnicity with probability beta."""
    print(f"    Augmenting edges based on ethnicity (beta={beta})...")
    nodes = list(G.nodes())
    if len(nodes) < 2 : return
    edges_to_add = set()
    count_added = 0

    for i in nodes:
        node_i_ethnicity = G.nodes[i].get('ethnicity')
        if node_i_ethnicity is None: continue # Skip nodes without ethnicity

        effective_candidate_size = min(candidate_size, len(nodes) - 1)
        if effective_candidate_size <= 0: continue
        possible_neighbors = [n for n in nodes if n != i]
        sample_nodes = random.sample(possible_neighbors, min(len(possible_neighbors), effective_candidate_size))

        for j in sample_nodes:
            node_j_ethnicity = G.nodes[j].get('ethnicity')
            if node_j_ethnicity is None: continue

            # Check if ethnicities match
            if node_i_ethnicity == node_j_ethnicity:
                edge = tuple(sorted((i, j)))
                # Add edge with probability beta if it doesn't exist
                if not G.has_edge(*edge) and edge not in edges_to_add:
                    if random.random() < beta:
                        edges_to_add.add(edge)
                        count_added += 1

    G.add_edges_from(edges_to_add)
    print(f"    Added {count_added} edges based on ethnicity homophily.")

# --- Function for Triadic Closure ---
def triadic_closure(G, p0=0.06, decay=0.5, rounds=2):
    """Adds edges between neighbors of neighbors (closes triangles) with decreasing probability."""
    p = p0
    total_added = 0
    for r in range(rounds):
        edges_to_add = set()
        nodes_list = list(G.nodes()) # Snapshot of nodes for this round
        for i in nodes_list:
            # Check if node still exists (might be removed in dynamic graphs, not here though)
            if i not in G: continue
            # Neighbors at this point
            nbrs = list(G.neighbors(i))
            # Iterate through unique pairs of neighbors
            for u, v in combinations(nbrs, 2):
                 # Ensure u,v still exist and edge doesn't already exist (check G and edges_to_add)
                 if u in G and v in G and u != v and not G.has_edge(u, v) and tuple(sorted((u,v))) not in edges_to_add:
                    if random.random() < p:
                        edges_to_add.add(tuple(sorted((u, v))))

        G.add_edges_from(edges_to_add)
        total_added += len(edges_to_add)
        print(f"    Triadic closure round {r+1} (p={p:.3f}): Added {len(edges_to_add)} edges.")
        p *= decay
    # print(f"    Total edges added by triadic closure: {total_added}")

# --- Function for Popularity Boost ---
def popularity_boost(G, extra=1, restrict=None):
    """Adds edges preferentially to high-degree nodes, possibly restricted by an attribute."""
    nodes = list(G.nodes())
    if len(nodes) <= 1: return
    degrees = {n: G.degree(n) for n in nodes}
    node_weights = {n: degrees[n] + 1 for n in nodes}
    edges_to_add = set()
    total_boost_added = 0
    for i in nodes:
        possible_targets = [n for n in nodes if n != i]
        if not possible_targets: continue
        targets, weights = [], []
        node_i_restrict_attr = G.nodes[i].get(restrict)
        if restrict and node_i_restrict_attr is not None:
            for t in possible_targets:
                if G.nodes[t].get(restrict) == node_i_restrict_attr:
                    targets.append(t)
                    weights.append(node_weights[t])
        else:
            targets = possible_targets
            weights = [node_weights[t] for t in targets]
        if not targets or sum(weights) == 0: continue
        count, attempts, max_attempts = 0, 0, len(targets) * 2 + extra
        while count < extra and attempts < max_attempts:
            attempts += 1
            chosen_j = random.choices(targets, weights=weights, k=1)[0]
            edge = tuple(sorted((i, chosen_j)))
            # Check if edge exists in G *or* has already been added in this step
            if not G.has_edge(*edge) and edge not in edges_to_add:
                edges_to_add.add(edge)
                count += 1
                total_boost_added += 1
    G.add_edges_from(edges_to_add)
    print(f"    Added {total_boost_added} edges via popularity boost (restricted by: {restrict}).")

# --- Function to Compute Network Metrics (Includes Within-Semester) ---
def compute_metrics(G):
    """
    Computes global network metrics and per-semester assortativity for Concentration and Ethnicity.
    Assumes G.graph['semesters'] contains the list of semesters.
    """
    if not G or G.number_of_nodes() == 0: return pd.DataFrame({'metric': [], 'value': []})

    print("Calculating Global Metrics...")
    metrics_dict = {}
    metrics_dict['avg_clustering_GLOBAL'] = nx.average_clustering(G)

    if G.number_of_edges() > 0:
        try: metrics_dict['deg_assort_GLOBAL'] = nx.degree_assortativity_coefficient(G)
        except Exception as e: print(f"    Could not compute global degree assortativity: {e}"); metrics_dict['deg_assort_GLOBAL'] = float('nan')
        for attr in ['semester', 'concentration', 'ethnicity']:
             if nx.get_node_attributes(G, attr):
                 try:
                     # Check for multiple distinct non-None values before calculating
                     attr_values = set(v for v in nx.get_node_attributes(G, attr).values() if v is not None)
                     if len(attr_values) > 1: metrics_dict[f'{attr}_assort_GLOBAL'] = nx.attribute_assortativity_coefficient(G, attr)
                     else: metrics_dict[f'{attr}_assort_GLOBAL'] = float('nan') # Assign NaN if only one value present
                 except Exception as e: print(f"    Could not compute global {attr} assortativity: {e}"); metrics_dict[f'{attr}_assort_GLOBAL'] = float('nan')
             else: metrics_dict[f'{attr}_assort_GLOBAL'] = float('nan') # Assign NaN if attribute missing
    else:
        metrics_dict.update({f'{a}_assort_GLOBAL': float('nan') for a in ['deg', 'semester', 'concentration', 'ethnicity']})

    print("\nCalculating Within-Semester Metrics...")
    if 'semesters' not in G.graph: print("Warning: List of semesters not found in G.graph.")
    else:
        semesters = G.graph['semesters']
        for sem in semesters:
            print(f"  Processing Semester: {sem}")
            # Initialize metrics for the semester
            metrics_dict[f'concentration_assort_{sem}'] = float('nan')
            metrics_dict[f'ethnicity_assort_{sem}'] = float('nan')

            nodes_in_sem = [n for n, data in G.nodes(data=True) if data.get('semester') == sem]
            if not nodes_in_sem: print(f"    No nodes found."); continue
            G_sem = G.subgraph(nodes_in_sem)
            if G_sem.number_of_edges() == 0: print(f"    No edges found."); continue

            for attr in ['concentration', 'ethnicity']:
                if nx.get_node_attributes(G_sem, attr):
                    try:
                        attr_values = set(v for v in nx.get_node_attributes(G_sem, attr).values() if v is not None)
                        if len(attr_values) > 1: metrics_dict[f'{attr}_assort_{sem}'] = nx.attribute_assortativity_coefficient(G_sem, attr)
                        # else: print(f"    Skipping {attr} for {sem}: Only one value present.") # Less verbose
                    except Exception as e: print(f"    Could not compute {attr} assortativity for {sem}: {e}")

    return pd.DataFrame(metrics_dict.items(), columns=['metric', 'value'])

# --- Function to Visualize Metrics ---
def visualize_metrics(df):
    """Creates a bar chart of the computed network metrics."""
    if df.empty: print("Metrics DataFrame is empty, skipping visualization."); return
    try:
         # --- FIX: Select only numeric columns for plotting ---
        df_numeric = df.select_dtypes(include=np.number)
        if df_numeric.empty:
            print("No numeric metrics found to plot.")
            return
        # --- END FIX ---
        # Ensure values are numeric for plotting, replace NaN temporarily
        df_plot = df.fillna(0)
        df_sorted = df_plot.sort_values('metric').set_index('metric')
        ax = df_sorted.plot.bar(legend=False, figsize=(12, 7)) # Wider figure
        ax.set_ylabel('Value'); ax.set_xlabel('Metric'); ax.set_title('Network Metrics')
        ax.tick_params(axis='x', rotation=70) # Rotate more
        plt.tight_layout(); plt.show()
    except Exception as e: print(f"Error visualizing metrics: {e}")
# --- Function to Visualize Metrics (More Robust) ---
def visualize_metrics(df):
    """Creates a bar chart of the computed network metrics."""
    if df.empty: print("Metrics DataFrame is empty, skipping visualization."); return
    try:
        # --- FIX 2: Ensure 'value' column is numeric, handle errors ---
        # Make a copy to avoid modifying the original DataFrame
        df_plot = df.copy()
        # Attempt conversion, setting errors='coerce' turns non-numeric into NaN
        df_plot['value'] = pd.to_numeric(df_plot['value'], errors='coerce')
        # Drop rows where conversion failed (like 'is_connected' which was boolean)
        df_plot = df_plot.dropna(subset=['value'])
        # --- END FIX 2 ---

        if df_plot.empty:
            print("No numeric metrics found to plot after conversion.")
            return

        # Fill any remaining NaN (e.g., from failed calculations) with 0 for plotting
        df_plot = df_plot.fillna(0)
        df_sorted = df_plot.sort_values('metric').set_index('metric')

        ax = df_sorted.plot.bar(legend=False, figsize=(12, 7)) # Wider figure
        ax.set_ylabel('Value'); ax.set_xlabel('Metric'); ax.set_title('Network Metrics')
        ax.tick_params(axis='x', rotation=70) # Rotate more
        plt.tight_layout(); plt.show()
    except Exception as e: print(f"Error visualizing metrics: {e}")

# --- Function to Visualize Graph (F-R Layout, Colored by Ethnicity) ---
def visualize_graph_plotly(G, semesters, concentrations, ethnicities):
    """
    Visualizes graph using Plotly with Fruchterman-Reingold layout
    weighted by combined similarity. Nodes are COLORED BY ETHNICITY.
    """
    if not G or G.number_of_nodes() == 0: print("Graph is empty, skipping visualization."); return

    print("Calculating combined similarity weights for layout...")
    w_sem, w_con, w_eth, w_club = 1.5, 2.0, 2.0, 1.0 # Tune these
    num_edges = G.number_of_edges(); count = 0
    for u, v in G.edges():
        count += 1;
        if count % 5000 == 0: print(f"  Similarity edge {count}/{num_edges}...")
        data_u, data_v = G.nodes[u], G.nodes[v]; similarity = 0.0
        if data_u.get('semester') is not None and data_u.get('semester') == data_v.get('semester'): similarity += w_sem
        if data_u.get('concentration') is not None and data_u.get('concentration') == data_v.get('concentration'): similarity += w_con
        if data_u.get('ethnicity') is not None and data_u.get('ethnicity') == data_v.get('ethnicity'): similarity += w_eth
        clubs_u, clubs_v = set(data_u.get('clubs', [])), set(data_v.get('clubs', []))
        union = len(clubs_u.union(clubs_v))
        if union > 0: similarity += w_club * (len(clubs_u.intersection(clubs_v)) / union)
        G[u][v]['similarity'] = max(similarity, 0.01)

    print("Calculating Fruchterman-Reingold layout (nx.spring_layout)...")
    try: pos = nx.spring_layout(G, k=0.5, weight='similarity', seed=42, iterations=100)
    except Exception as e: print(f"Error during spring layout: {e}. Falling back."); pos = nx.spring_layout(G, seed=42)
    print("Layout calculation complete.")

    print("Preparing plot data...")
    edge_x, edge_y = [], []
    nodes_with_pos = list(pos.keys())
    for u, v in G.edges():
        if u in pos and v in pos: x0,y0=pos[u]; x1,y1=pos[v]; edge_x.extend([x0,x1,None]); edge_y.extend([y0,y1,None])

    node_x, node_y, node_text, node_colors = [], [], [], []
    min_x, max_x = float('inf'), float('-inf'); min_y, max_y = float('inf'), float('-inf')

    # Define ethnicity colors
    eth_colors = px.colors.qualitative.Plotly
    unique_ethnicities = sorted(list(set(ethnicities)))
    eth_color_map = {eth: eth_colors[i % len(eth_colors)] for i, eth in enumerate(unique_ethnicities)}
    default_color = '#808080'

    for node in nodes_with_pos:
        if node not in G: continue
        x, y = pos[node]; node_x.append(x); node_y.append(y)
        min_x, max_x = min(min_x, x), max(max_x, x); min_y, max_y = min(min_y, y), max(max_y, y)
        data = G.nodes[node]; sem = data.get('semester', 'N/A'); con = data.get('concentration', 'N/A')
        eth = data.get('ethnicity', 'N/A'); clubs = ", ".join(data.get('clubs', [])) or "None"
        hover_info = f"Node: {node}<br>Sem: {sem}<br>Con: {con}<br>Eth: {eth}<br>Clubs: {clubs}<br>Deg: {G.degree(node)}"
        node_text.append(hover_info)
        # Assign Color based on Ethnicity
        node_colors.append(eth_color_map.get(eth, default_color))

    edge_trace = go.Scatter(x=edge_x, y=edge_y, line=dict(width=0.5, color='#888'), hoverinfo='none', mode='lines')
    node_trace = go.Scatter(x=node_x, y=node_y, mode='markers', hoverinfo='text', text=node_text,
                           marker=dict(showscale=False, color=node_colors, size=10, line_width=1, line_color='black'))

    fig = go.Figure(data=[edge_trace, node_trace],
                 layout=go.Layout(
                    title=dict(text="Social Network (Layout Weighted by Similarity - Colored by Ethnicity)", font=dict(size=16)),
                    showlegend=False, hovermode='closest', margin=dict(b=20,l=5,r=5,t=40), width=800, height=800,
                    annotations=[ dict(text="Layout uses F-R weighted by similarity. SBM Blocks: (Sem, Con, Eth). Colored by Ethnicity.",
                                     showarrow=False, xref="paper", yref="paper", x=0.005, y=-0.002 ) ],
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[min_x - abs(min_x*0.1) if min_x != float('inf') else -1, max_x + abs(max_x*0.1) if max_x != float('-inf') else 1]),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[min_y - abs(min_y*0.1) if min_y != float('inf') else -1, max_y + abs(max_y*0.1) if max_y != float('-inf') else 1]))
                    )

    print("Generating plot legend (Ethnicity)...")
    # Use the defined eth_color_map for the legend
    for eth, color in eth_color_map.items():
         fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers',
                            marker=dict(size=10, color=color),
                            legendgroup=eth, showlegend=True, name=eth))

    print("Displaying plot...")
    fig.show()


# --- Function to Plot Degree Distribution ---
def plot_degree_distribution(G, log_log=True):
    """
    Plots the degree distribution of the graph G.
    Uses log-log scale by default to check for power-law behavior.
    """
    if not G or G.number_of_nodes() == 0:
        print("Cannot plot degree distribution for empty graph.")
        return

    print("  Generating Degree Distribution Plot...")
    degrees = [G.degree(n) for n in G.nodes()]
    degree_counts = collections.Counter(degrees)
    deg, cnt = zip(*degree_counts.items())

    plt.figure(figsize=(8, 6))
    plt.scatter(deg, cnt, marker='o', s=20, alpha=0.7) # Use scatter for clarity on log scale
    plt.ylabel("Frequency (Count)")
    plt.xlabel("Degree (k)")
    plt.title("Degree Distribution")

    if log_log:
        plt.xscale('log')
        plt.yscale('log')
        plt.ylabel("Frequency (Count) [Log Scale]")
        plt.xlabel("Degree (k) [Log Scale]")
        plt.title("Degree Distribution (Log-Log Scale)")

    plt.grid(True, which="both", ls="--", linewidth=0.5)
    plt.tight_layout()
    plt.show()


# --- MODIFIED Function to Compute Network Metrics (Adds Connectivity & Path Length) ---
def compute_metrics(G):
    """
    Computes global network metrics, connectivity info, avg path length (on LCC),
    and per-semester assortativity for Concentration and Ethnicity.
    Assumes G.graph['semesters'] contains the list of semesters.
    """
    if not G or G.number_of_nodes() == 0:
        metrics_dict = {'is_connected': False, 'num_components': 0, 'lcc_size_ratio': 0.0}
        # Initialize others to NaN
        for m in ['avg_clustering_GLOBAL', 'deg_assort_GLOBAL', 'semester_assort_GLOBAL',
                  'concentration_assort_GLOBAL', 'ethnicity_assort_GLOBAL', 'avg_shortest_path_LCC']:
             metrics_dict[m] = float('nan')
        # Add NaN for within-semester if possible
        if 'semesters' in G.graph:
             for sem in G.graph['semesters']:
                  metrics_dict[f'concentration_assort_{sem}'] = float('nan')
                  metrics_dict[f'ethnicity_assort_{sem}'] = float('nan')
        return pd.DataFrame(metrics_dict.items(), columns=['metric', 'value'])


    print("Calculating Global Metrics & Connectivity...")
    metrics_dict = {}

    # --- Connectivity ---
    is_connected = nx.is_connected(G)
    metrics_dict['is_connected'] = is_connected
    if is_connected:
        print("  Graph is connected.")
        metrics_dict['num_components'] = 1
        metrics_dict['lcc_size_ratio'] = 1.0
        G_cc = G # Largest component is the graph itself
    else:
        print("  Graph is NOT connected.")
        components = list(nx.connected_components(G))
        metrics_dict['num_components'] = len(components)
        if components:
            largest_component_nodes = max(components, key=len)
            lcc_size = len(largest_component_nodes)
            metrics_dict['lcc_size_ratio'] = lcc_size / G.number_of_nodes()
            G_cc = G.subgraph(largest_component_nodes) # Get subgraph of largest component
            print(f"  Number of connected components: {len(components)}")
            print(f"  Largest component size: {lcc_size} nodes ({metrics_dict['lcc_size_ratio']:.2%})")
        else:
             metrics_dict['lcc_size_ratio'] = 0.0
             G_cc = None # No components found (should not happen if graph not empty)

    # --- Clustering ---
    print("  Calculating average clustering...")
    metrics_dict['avg_clustering_GLOBAL'] = nx.average_clustering(G) # Calculate on original G

    # --- Assortativity & Path Length (calculate on LCC if not connected) ---
    target_graph = G_cc if not is_connected and G_cc is not None else G
    if target_graph is not None and target_graph.number_of_edges() > 0:
         # --- Average Shortest Path Length (on LCC) ---
        print("  Calculating average shortest path length (on LCC)...")
        try:
            # Ensure target_graph is actually connected (it should be if G_cc was derived correctly)
            if nx.is_connected(target_graph):
                 metrics_dict['avg_shortest_path_LCC'] = nx.average_shortest_path_length(target_graph)
            else:
                 print("    Warning: Largest component subgraph is not connected?") # Should not happen
                 metrics_dict['avg_shortest_path_LCC'] = float('nan')
        except Exception as e:
            print(f"    Could not compute avg shortest path length: {e}")
            metrics_dict['avg_shortest_path_LCC'] = float('nan')

        # --- Degree Assortativity (on original G) ---
        print("  Calculating degree assortativity...")
        try: metrics_dict['deg_assort_GLOBAL'] = nx.degree_assortativity_coefficient(G)
        except Exception as e: print(f"    Could not compute global degree assortativity: {e}"); metrics_dict['deg_assort_GLOBAL'] = float('nan')

        # --- Global Attribute Assortativity (on original G) ---
        print("  Calculating global attribute assortativity...")
        for attr in ['semester', 'concentration', 'ethnicity']:
             if nx.get_node_attributes(G, attr):
                 try:
                     attr_values = set(v for v in nx.get_node_attributes(G, attr).values() if v is not None)
                     if len(attr_values) > 1: metrics_dict[f'{attr}_assort_GLOBAL'] = nx.attribute_assortativity_coefficient(G, attr)
                     else: metrics_dict[f'{attr}_assort_GLOBAL'] = float('nan')
                 except Exception as e: print(f"    Could not compute global {attr} assortativity: {e}"); metrics_dict[f'{attr}_assort_GLOBAL'] = float('nan')
             else: metrics_dict[f'{attr}_assort_GLOBAL'] = float('nan')
    else:
        # If no edges, set all these metrics to NaN
        metrics_dict['avg_shortest_path_LCC'] = float('nan')
        metrics_dict.update({f'{a}_assort_GLOBAL': float('nan') for a in ['deg', 'semester', 'concentration', 'ethnicity']})


    # --- Within-Semester Metrics ---
    print("\nCalculating Within-Semester Metrics...")
    if 'semesters' not in G.graph: print("Warning: List of semesters not found in G.graph.")
    else:
        semesters = G.graph['semesters']
        for sem in semesters:
            print(f"  Processing Semester: {sem}")
            metrics_dict[f'concentration_assort_{sem}'] = float('nan')
            metrics_dict[f'ethnicity_assort_{sem}'] = float('nan')
            nodes_in_sem = [n for n, data in G.nodes(data=True) if data.get('semester') == sem]
            if not nodes_in_sem: print(f"    No nodes found."); continue
            G_sem = G.subgraph(nodes_in_sem)
            if G_sem.number_of_edges() == 0: print(f"    No edges found."); continue

            for attr in ['concentration', 'ethnicity']:
                if nx.get_node_attributes(G_sem, attr):
                    try:
                        attr_values = set(v for v in nx.get_node_attributes(G_sem, attr).values() if v is not None)
                        if len(attr_values) > 1: metrics_dict[f'{attr}_assort_{sem}'] = nx.attribute_assortativity_coefficient(G_sem, attr)
                    except Exception as e: print(f"    Could not compute {attr} assortativity for {sem}: {e}")

    # Return combined metrics
    return pd.DataFrame(metrics_dict.items(), columns=['metric', 'value'])

# --- Main Execution Block ---
def main():
    """
    Main function to generate, augment, analyze, and visualize the network.
    Uses SBM based on (Semester, Concentration, Ethnicity).
    Visualizes using F-R layout colored by Ethnicity.
    Calculates within-semester assortativity.
    """
    # --- Parameters ---
    N = 500
    sems = ['Spring2025','Fall2025','Spring2026']
    cons = ['A1','A2','A3','A4','A5','A6']
    ethnicities = ['Indian','German','Italian','Turkish','Chinese','French']
    clubs = ['Chess','Coding','Alcohol']

    # SBM Probabilities (for Sem, Con, Eth blocks)
    p_in = 0.99   # Within Same Sem, Con, Eth
    p_sc = 0.01   # Same Sem, Con; Diff Eth
    p_s  = 0.04   # Same Sem, Diff Con
    p_out = 0.01 # Diff Sem

    # Augmentation parameters
    club_alpha = 0.1
    ethnicity_beta = 0.25
    triadic_p0 = 0.01
    triadic_rounds = 2
    boost_extra = 5

    # Seed
    seed_val = 42
    random.seed(seed_val)
    np.random.seed(seed_val)

    # --- Workflow ---
    print("-" * 30); print("Starting Network Generation (SBM: Sem, Con, Eth)..."); print("-" * 30)

    print("1. Generating SBM graph..."); G, sem_map, con_map, eth_map = generate_sbm_graph_multi(N, sems, cons, ethnicities, p_in, p_sc, p_s, p_out, seed=seed_val)
    if G.number_of_nodes() == 0: print("Failed. Exiting."); return
    print(f"   Base graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
    G.graph['semesters'] = sems # Store semester list for metric calculation

    print("2. Assigning attributes..."); assign_attributes(G, sem_map, con_map, eth_map, clubs)

    print("3. Augmenting club edges..."); augment_club_edges(G, alpha=club_alpha)
    print("3. Augmenting ethnicity edges..."); augment_ethnicity_edges(G, beta=ethnicity_beta)
    print("4. Performing triadic closure..."); triadic_closure(G, p0=triadic_p0, decay=0.5, rounds=triadic_rounds)
    print("5. Boosting popularity (within semester)..."); popularity_boost(G, extra=boost_extra, restrict='semester')
    print(f"   Final graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges."); print("-" * 30)
    print("Calculating Network Metrics...");
    df_metrics = compute_metrics(G) # Calls the modified version
    print("--- METRICS ---")
    with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 1000):
        print(df_metrics.to_string(index=False))
    print("---------------")
    visualize_metrics(df_metrics)

    # *** ADD DEGREE DISTRIBUTION PLOT ***
    plot_degree_distribution(G)
    # *** ---------------------------- ***

    print("Calculating Network Metrics..."); df_metrics = compute_metrics(G)
    print("--- METRICS ---")
    # Format DataFrame for better readability
    with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 1000):
        print(df_metrics.to_string(index=False))
    print("---------------")
    visualize_metrics(df_metrics); print("-" * 30)

    print("Generating Network Visualization (Colored by Ethnicity)...")
    visualize_graph_plotly(G, sems, cons, ethnicities); print("-" * 30) # Pass lists needed for viz
    # --- SAVE THE GRAPH using pickle ---
    graph_filename = "generated_network.pkl" # Changed extension to .pkl
    print(f"Saving final graph to {graph_filename}...")
    try:
        with open(graph_filename, 'wb') as f: # Open in binary write mode
            pickle.dump(G, f, pickle.HIGHEST_PROTOCOL)
        print("Graph saved successfully.")
    except Exception as e:
        print(f"Error saving graph: {e}")
    # --- END SAVE modification ---
    print("Script finished."); print("-" * 30)

if __name__ == '__main__':
    main()