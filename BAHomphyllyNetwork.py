import numpy as np
import pandas as pd
# import itertools # Not directly used in the growth model, but was in original user script
import random
from collections import defaultdict, Counter # Added Counter
import sys
import os
import webbrowser
from pyvis.network import Network
import pyvis
import networkx as nx # For network statistics
# import collections # Already imported via from collections import ...

# === Configuration Variables ===
NODES_FILE = "nodes.csv"
EDGES_OUTPUT_FILE = "edges_growth_model.csv"
PYVIS_OUTPUT_HTML = "interactive_network_growth_model.html"

# Attribute categories (ensure these match your nodes.csv headers and content)
CONCENTRATIONS = [
    "Algebra & Number Theory", "Analysis & Topology",
    "Statistics & Stochastic Processes", "Applied & Computational Math",
    "Mathematics of Data Science", "Scientific Computing",
    "Financial & Actuarial Mathematics"
]
ETHNICITIES = [
    "German", "European (non-German)", "Asian", "Other International",
    "North American", "South American", "African", "Middle Eastern"
]
HOBBIES = [
    "Sports", "Music", "Programming", "Reading & Books",
    "Gaming", "Tech", "Art", "Traveling", "Cooking", "Volunteering"
]
CAREER_GOALS = [
    "Industry", "Academic Research", "Teaching", "Startups",
    "Data Science", "Consulting", "Finance", "Government"
]

# Homophily probabilities (for theta matrices) - User had alpha=2.0, stronger P_SAME values
P_SAME_CONC, P_DIFF_CONC = 0.9, 0.05
P_SAME_ETH,  P_DIFF_ETH  = 0.8, 0.08
P_SAME_HOB,  P_DIFF_HOB  = 0.7, 0.1
P_SAME_CARE, P_DIFF_CARE = 0.6, 0.12
# P_SAME_CONC, P_DIFF_CONC = 1, 0
# P_SAME_ETH,  P_DIFF_ETH  = 0, 1
# P_SAME_HOB,  P_DIFF_HOB  = 0, 1
# P_SAME_CARE, P_DIFF_CARE = 0, 1

# === Parameters for the Growth Model ===
M_CONNECTIONS_PER_NEW_NODE = 3
INITIAL_NODES_M0 = max(5, M_CONNECTIONS_PER_NEW_NODE)
PREFERENTIAL_ATTACHMENT_ALPHA = 2.0 # User's value from the script
# PREFERENTIAL_ATTACHMENT_ALPHA = 0 # User's value from the script
DEGREE_SMOOTHING_DELTA = 1.0

# --- Build attribute affinity matrices (thetas_list) ---
thetas_list = []
attribute_definitions = [
    {'name': 'concentration_area', 'categories': CONCENTRATIONS, 'probs': (P_SAME_CONC, P_DIFF_CONC)},
    {'name': 'ethnicity', 'categories': ETHNICITIES, 'probs': (P_SAME_ETH, P_DIFF_ETH)},
    {'name': 'hobby', 'categories': HOBBIES, 'probs': (P_SAME_HOB, P_DIFF_HOB)},
    {'name': 'career_goal', 'categories': CAREER_GOALS, 'probs': (P_SAME_CARE, P_DIFF_CARE)}
]

for attr_def in attribute_definitions:
    categories = attr_def['categories']
    p_same, p_diff = attr_def['probs']
    size = len(categories)
    mat = np.full((size, size), p_diff)
    np.fill_diagonal(mat, p_same)
    thetas_list.append(mat)

# --- Main Generation Function (Growth Model) ---
def generate_growing_network_with_homophily_and_pa(df_nodes, node_ids_original_order, encoded_attrs_original_order):
    num_total_nodes = len(df_nodes)
    current_m0 = INITIAL_NODES_M0
    if current_m0 < M_CONNECTIONS_PER_NEW_NODE:
        print(f"Warning: INITIAL_NODES_M0 ({INITIAL_NODES_M0}) is less than M_CONNECTIONS_PER_NEW_NODE ({M_CONNECTIONS_PER_NEW_NODE}). Adjusting M0 to {M_CONNECTIONS_PER_NEW_NODE}.")
        current_m0 = M_CONNECTIONS_PER_NEW_NODE
    if num_total_nodes < current_m0:
        print(f"Error: Total nodes ({num_total_nodes}) < initial seed size ({current_m0}). Cannot proceed.")
        return set()

    internal_graph_adj = defaultdict(set)
    degrees = defaultdict(int)
    edges = set()

    print(f"Initializing seed network with the first {current_m0} nodes...")
    if current_m0 > 0:
        for i in range(current_m0):
            if current_m0 > 1:
                for j in range(i + 1, current_m0): # Complete graph for seed
                    u_original_id = node_ids_original_order[i]
                    v_original_id = node_ids_original_order[j]
                    edge = tuple(sorted((u_original_id, v_original_id)))
                    if edge not in edges:
                        edges.add(edge)
                        internal_graph_adj[i].add(j); internal_graph_adj[j].add(i)
                        degrees[i] += 1; degrees[j] += 1
    print(f"Seed network has {len(edges)} edges and {len(degrees)} nodes with degree info.")

    for new_node_internal_idx in range(current_m0, num_total_nodes):
        new_node_original_id = node_ids_original_order[new_node_internal_idx]
        new_node_attr_vector = encoded_attrs_original_order[new_node_internal_idx]
        existing_nodes_internal_indices = list(range(new_node_internal_idx))

        if not existing_nodes_internal_indices:
            degrees[new_node_internal_idx] = 0; continue
        num_edges_to_add = M_CONNECTIONS_PER_NEW_NODE
        if len(existing_nodes_internal_indices) < M_CONNECTIONS_PER_NEW_NODE:
            num_edges_to_add = len(existing_nodes_internal_indices)
        if num_edges_to_add == 0:
            degrees[new_node_internal_idx] = 0; continue

        attachment_scores = []
        potential_target_internal_indices = []
        for existing_internal_idx in existing_nodes_internal_indices:
            existing_node_attr_vector = encoded_attrs_original_order[existing_internal_idx]
            homophily_score = 1.0
            for dim_idx, theta_matrix in enumerate(thetas_list):
                attr_val_new = new_node_attr_vector[dim_idx]
                attr_val_existing = existing_node_attr_vector[dim_idx]
                homophily_score *= theta_matrix[attr_val_new, attr_val_existing]
            degree_existing = degrees.get(existing_internal_idx, 0)
            pa_score = (degree_existing + DEGREE_SMOOTHING_DELTA) ** PREFERENTIAL_ATTACHMENT_ALPHA
            # print(f"Node {new_node_original_id} -> Existing Node {node_ids_original_order[existing_internal_idx]}: Homophily Score: {homophily_score:.4f}, PA Score: {pa_score:.4f}")
            combined_score = homophily_score * pa_score
            attachment_scores.append(combined_score)
            potential_target_internal_indices.append(existing_internal_idx)
        
        selected_targets_internal_indices = []
        sum_scores = sum(attachment_scores)
        if not potential_target_internal_indices or sum_scores < 1e-9:
            if existing_nodes_internal_indices:
                selected_targets_internal_indices = random.sample(
                    existing_nodes_internal_indices,
                    min(num_edges_to_add, len(existing_nodes_internal_indices))
                )
        else:
            current_potential_targets = list(potential_target_internal_indices)
            current_attachment_scores = list(attachment_scores)
            for _ in range(num_edges_to_add):
                if not current_potential_targets or sum(current_attachment_scores) < 1e-9: break
                chosen_internal_idx = random.choices(current_potential_targets, weights=current_attachment_scores, k=1)[0]
                selected_targets_internal_indices.append(chosen_internal_idx)
                idx_to_remove = current_potential_targets.index(chosen_internal_idx)
                current_potential_targets.pop(idx_to_remove); current_attachment_scores.pop(idx_to_remove)
        
        degrees[new_node_internal_idx] = 0
        for target_internal_idx in selected_targets_internal_indices:
            target_original_id = node_ids_original_order[target_internal_idx]
            if new_node_original_id == target_original_id: continue
            edge = tuple(sorted((new_node_original_id, target_original_id)))
            if edge not in edges:
                edges.add(edge)
                internal_graph_adj[new_node_internal_idx].add(target_internal_idx)
                internal_graph_adj[target_internal_idx].add(new_node_internal_idx)
                degrees[new_node_internal_idx] += 1; degrees[target_internal_idx] += 1
        
        if (new_node_internal_idx + 1) % 100 == 0 or new_node_internal_idx == num_total_nodes - 1:
            print(f"Processed node {new_node_internal_idx + 1}/{num_total_nodes}. Current edges: {len(edges)}")
    return edges

# --- Statistics Function ---
def calculate_and_print_network_stats(node_ids_list, edges_set, model_params, G_nx=None):
    if G_nx is None: 
        if not node_ids_list:
            print("No nodes to calculate statistics for.")
            return None
        G_nx = nx.Graph()
        G_nx.add_nodes_from(node_ids_list)
        G_nx.add_edges_from(list(edges_set))
    
    num_nodes = G_nx.number_of_nodes()
    num_edges = G_nx.number_of_edges()
    print("\n--- Comprehensive Network Statistics (using NetworkX) ---")
    current_date = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"Statistics calculated on: {current_date}")
    print(f"Model Parameters Used: {model_params}")
    print(f"  Number of Nodes: {num_nodes}"); print(f"  Number of Edges: {num_edges}")
    if num_nodes == 0: print("  Cannot calculate further stats for an empty graph."); return G_nx
    avg_degree = (2 * num_edges / num_nodes) if num_nodes > 0 else 0
    print(f"  Average Degree: {avg_degree:.2f}")
    degrees_list = [d for n, d in G_nx.degree()]
    if not degrees_list: print("  No degrees to calculate further statistics.")
    else:
        min_degree = min(degrees_list); max_degree = max(degrees_list)
        degrees_sorted = sorted(degrees_list)
        if len(degrees_sorted) % 2 == 1: median_degree = degrees_sorted[len(degrees_sorted) // 2]
        else: median_degree = (degrees_sorted[len(degrees_sorted)//2 -1] + degrees_sorted[len(degrees_sorted)//2])/2
        print(f"  Minimum Degree: {min_degree}"); print(f"  Maximum Degree: {max_degree}"); print(f"  Median Degree: {median_degree}")
    density = nx.density(G_nx); print(f"  Network Density: {density:.4f}")
    if num_nodes > 2:
        try: avg_clustering = nx.average_clustering(G_nx); print(f"  Average Local Clustering Coefficient: {avg_clustering:.4f}")
        except Exception as e: print(f"  Could not calculate average clustering: {e}")
    else: print(f"  Average Local Clustering Coefficient: N/A (requires > 2 nodes)")
    if num_nodes > 0:
        if nx.is_connected(G_nx):
            print(f"  Is the graph connected? Yes")
            try: avg_path_len = nx.average_shortest_path_length(G_nx); print(f"  Average Shortest Path Length: {avg_path_len:.2f}")
            except nx.NetworkXError as e: print(f"  Could not calculate average shortest path length: {e}")
            try: diameter = nx.diameter(G_nx); print(f"  Network Diameter: {diameter}")
            except nx.NetworkXError as e: print(f"  Could not calculate diameter: {e}")
        else:
            print(f"  Is the graph connected? No")
            num_components = nx.number_connected_components(G_nx); print(f"  Number of Connected Components: {num_components}")
            if num_components > 0:
                largest_cc_nodes = max(nx.connected_components(G_nx), key=len)
                print(f"  Size of Largest Connected Component: {len(largest_cc_nodes)} nodes ({len(largest_cc_nodes)/num_nodes*100:.2f}%)")
                LCC_G = G_nx.subgraph(largest_cc_nodes).copy()
                if LCC_G.number_of_nodes() > 1:
                    try: avg_path_len_lcc = nx.average_shortest_path_length(LCC_G); print(f"  Average Shortest Path Length (LCC): {avg_path_len_lcc:.2f}")
                    except Exception as e: print(f"  Could not calculate average shortest path length for LCC: {e}")
                    try: diameter_lcc = nx.diameter(LCC_G); print(f"  Network Diameter (LCC): {diameter_lcc}")
                    except Exception as e: print(f"  Could not calculate diameter for LCC: {e}")
    try: assortativity = nx.degree_assortativity_coefficient(G_nx); print(f"  Degree Assortativity Coefficient: {assortativity:.4f}")
    except Exception as e: print(f"  Could not calculate degree assortativity: {e}")
    print("  Community Detection (Greedy Modularity Maximization):")
    if num_edges > 0 :
        try:
            communities_greedy = list(nx.community.greedy_modularity_communities(G_nx))
            num_communities = len(communities_greedy); print(f"    Number of communities found: {num_communities}")
            if num_communities > 0 and num_communities < num_nodes : 
                modularity_score = nx.community.modularity(G_nx, communities_greedy); print(f"    Modularity Score: {modularity_score:.4f}")
            else: print("    Modularity Score: N/A (trivial partition or no communities found)")
        except Exception as e: print(f"    Could not perform community detection or calculate modularity: {e}")
    else: print("    Skipping community detection (no edges).")
    def print_centrality_summary(name, centrality_dict):
        if not centrality_dict: print(f"  {name}: N/A"); return
        values = list(centrality_dict.values())
        print(f"  {name} (Min/Max/Mean/Median): "); print(f"    Min: {min(values):.4f}, Max: {max(values):.4f}, Mean: {np.mean(values):.4f}, Median: {np.median(values):.4f}")
    print("  Calculating Centralities (this might take a moment for Betweenness)...")
    try: closeness_cents = nx.closeness_centrality(G_nx); print_centrality_summary("Closeness Centrality", closeness_cents)
    except Exception as e: print(f"  Could not calculate Closeness Centrality: {e}")
    try:
        eigenvector_cents = nx.eigenvector_centrality_numpy(G_nx); print_centrality_summary("Eigenvector Centrality", eigenvector_cents)
    except Exception as e: 
        print(f"  Could not calculate Eigenvector Centrality with numpy: {e}")
        print("    (Trying with increased max_iter for Eigenvector Centrality as fallback...)")
        try: eigenvector_cents_fallback = nx.eigenvector_centrality(G_nx, max_iter=1000, tol=1e-03); print_centrality_summary("Eigenvector Centrality (fallback)", eigenvector_cents_fallback) # Increased max_iter
        except Exception as e2: print(f"    Fallback Eigenvector Centrality also failed: {e2}")
    k_betweenness = min(num_nodes, max(100, int(num_nodes * 0.05))) # Reduced sample to 5% for N=10k, min 100
    print(f"  Calculating Betweenness Centrality (using k={k_betweenness} sampled nodes for approximation)...")
    try:
        betweenness_cents = nx.betweenness_centrality(G_nx, k=k_betweenness, normalized=True, endpoints=False)
        print_centrality_summary("Betweenness Centrality (approx.)", betweenness_cents)
    except Exception as e: print(f"  Could not calculate Betweenness Centrality: {e}")
    print("  Rich-Club Coefficient (phi(k)):")
    if num_edges > 0 and len(degrees_list) > 0:
        try:
            unique_sorted_degrees = sorted(list(set(degrees_list)))
            if unique_sorted_degrees:
                rc_coefficient = nx.rich_club_coefficient(G_nx, normalized=False)
                thresholds_to_print = []
                if max_degree > 1:
                    percentiles = [0.50, 0.75, 0.90, 0.95] # Degree percentiles to check for RC
                    for p in percentiles:
                        deg_threshold = np.percentile(unique_sorted_degrees, p*100)
                        # Find the closest actual degree in rc_coefficient keys for meaningful output
                        actual_k_to_print = min(rc_coefficient.keys(), key=lambda k_val:abs(k_val-int(deg_threshold)), default=None)
                        if actual_k_to_print is not None and actual_k_to_print < max_degree and actual_k_to_print > 0 :
                             thresholds_to_print.append(actual_k_to_print)
                thresholds_to_print = sorted(list(set(thresholds_to_print)))
                if not thresholds_to_print and max_degree > M_CONNECTIONS_PER_NEW_NODE:
                     thresholds_to_print = [d for d in [max_degree//3, max_degree//2, int(max_degree*0.75)] if d > 0 and d in rc_coefficient]
                if rc_coefficient and thresholds_to_print:
                    for k_rc in thresholds_to_print: print(f"    For k >= {k_rc}: phi = {rc_coefficient.get(k_rc, 'N/A'):.4f}") # Use .get for safety
                elif rc_coefficient: print(f"    (Showing first few available) e.g., for k >= {next(iter(rc_coefficient))}: phi = {rc_coefficient[next(iter(rc_coefficient))]:.4f}")
                else: print("    N/A or not enough distinct high degrees to report.")
        except Exception as e: print(f"    Could not calculate Rich-Club Coefficient: {e}")
    else: print("    N/A (no edges or degrees).")
    print("-------------------------------------------")
    return G_nx

# +++ NEW FUNCTION to get top central nodes +++
def get_top_central_nodes(G_nx, df_nodes_attributes, centrality_type='degree', top_n=10, k_betweenness_sample=None):
    """
    Identifies top N central nodes for a given centrality type and returns them with their attributes.

    Args:
        G_nx (nx.Graph): The NetworkX graph object.
        df_nodes_attributes (pd.DataFrame): DataFrame containing node attributes, indexed by 'node_id'.
        centrality_type (str): Type of centrality ('degree', 'betweenness', 'eigenvector', 'closeness').
        top_n (int): Number of top central nodes to return.
        k_betweenness_sample (int, optional): Number of nodes to sample for betweenness centrality approximation.
                                            If None, uses default for betweenness in calculate_and_print_network_stats
                                            or full calculation if not specified there.

    Returns:
        list: A list of dictionaries, where each dictionary contains:
              'node_id', 'centrality_score', and 'attributes' (a dict of node attributes).
              Returns an empty list if centrality cannot be computed or graph is empty.
    """
    if not G_nx or G_nx.number_of_nodes() == 0:
        print(f"Graph is empty or not provided for get_top_central_nodes.")
        return []

    centrality_scores = {}
    print(f"\nCalculating Top {top_n} nodes for '{centrality_type}' centrality...")

    if centrality_type == 'degree':
        centrality_scores = dict(G_nx.degree())
    elif centrality_type == 'betweenness':
        if k_betweenness_sample is None: # Use a default if not provided
            k_betweenness_sample = min(G_nx.number_of_nodes(), max(100, int(G_nx.number_of_nodes() * 0.05)))
        print(f"  (Using k={k_betweenness_sample} for betweenness approximation)")
        try:
            centrality_scores = nx.betweenness_centrality(G_nx, k=k_betweenness_sample, normalized=True, endpoints=False)
        except Exception as e:
            print(f"  Error calculating betweenness centrality: {e}"); return []
    elif centrality_type == 'eigenvector':
        try:
            centrality_scores = nx.eigenvector_centrality_numpy(G_nx)
        except Exception as e:
            print(f"  Error calculating eigenvector centrality with numpy: {e}. Trying fallback...")
            try:
                centrality_scores = nx.eigenvector_centrality(G_nx, max_iter=1000, tol=1e-03)
            except Exception as e2:
                print(f"  Fallback eigenvector centrality also failed: {e2}"); return []
    elif centrality_type == 'closeness':
        # Closeness centrality is typically calculated on connected components.
        # If graph is not connected, calculate for nodes in the largest connected component.
        if nx.is_connected(G_nx):
            try:
                centrality_scores = nx.closeness_centrality(G_nx)
            except Exception as e:
                print(f"  Error calculating closeness centrality: {e}"); return []
        else:
            print("  Graph is not connected. Calculating closeness for Largest Connected Component (LCC).")
            if G_nx.number_of_nodes() > 0 and nx.number_connected_components(G_nx) > 0:
                largest_cc_nodes = max(nx.connected_components(G_nx), key=len)
                LCC_G = G_nx.subgraph(largest_cc_nodes)
                if LCC_G.number_of_nodes() > 0:
                    try:
                        centrality_scores_lcc = nx.closeness_centrality(LCC_G)
                        # Initialize all nodes' closeness to 0, then update for LCC nodes
                        centrality_scores = {node: 0 for node in G_nx.nodes()}
                        centrality_scores.update(centrality_scores_lcc)
                    except Exception as e:
                        print(f"  Error calculating closeness centrality for LCC: {e}"); return []
                else:
                    print("  LCC is empty or too small for closeness centrality."); return []
            else:
                 print("  No components to calculate closeness centrality."); return []
    else:
        print(f"Error: Unknown centrality type '{centrality_type}'. Choose from 'degree', 'betweenness', 'eigenvector', 'closeness'.")
        return []

    if not centrality_scores:
        print(f"  No centrality scores were computed for '{centrality_type}'.")
        return []

    # Sort nodes by centrality score
    sorted_nodes = sorted(centrality_scores.items(), key=lambda item: item[1], reverse=True)
    
    top_nodes_info = []
    # Ensure df_nodes_attributes has 'node_id' as index for easy lookup
    df_nodes_indexed = df_nodes_attributes.set_index('node_id', drop=False) # drop=False to keep node_id column

    for i in range(min(top_n, len(sorted_nodes))):
        node_id, score = sorted_nodes[i]
        try:
            # Attributes are already loaded in df_nodes_attributes, indexed by original node_id
            attributes = df_nodes_indexed.loc[node_id].to_dict()
        except KeyError:
            attributes = {"error": "Attributes not found for this node_id"}
        
        top_nodes_info.append({
            'node_id': node_id,
            'centrality_type': centrality_type,
            'score': score,
            'attributes': attributes
        })
        
    return top_nodes_info


# --- PyVis Visualization Function ---
def visualize_with_pyvis_simplified(df_nodes_vis, df_edges_vis):
    print(f"\n--- PyVis Diagnostics ---") # ... (rest of PyVis function as before)
    print(f"Python Executable: {sys.executable}"); print(f"Python Version: {sys.version}")
    try: print(f"PyVis Version: {pyvis.__version__}")
    except Exception as e: print(f"Error getting PyVis details: {e}")
    print("-------------------------")
    net = Network(height="800px", width="100%", notebook=False, directed=False, bgcolor="#ffffff", font_color="black", cdn_resources="remote")
    ethnicity_to_size_map = {"German": 25, "European (non-German)": 20, "Asian": 15, "Other International": 10, "North American":18, "South American":12, "African":14, "Middle Eastern":16}
    DEFAULT_NODE_SIZE = 8
    SUB_COMMUNITY_ATTRIBUTE = 'hobby'
    attribute_to_shape_map = {"Sports": "triangle", "Music": "star", "Programming": "square", "Reading & Books": "ellipse", "Gaming": "diamond", "Tech": "hexagon", "Art": "triangleDown", "Traveling":"circle", "Cooking":"dot", "Volunteering":"box"}
    DEFAULT_NODE_SHAPE = "dot"
    print("Adding nodes to PyVis...")
    for _, row in df_nodes_vis.iterrows():
        node_id = int(row['node_id'])
        ethnicity = row.get('ethnicity', 'N/A'); size = ethnicity_to_size_map.get(ethnicity, DEFAULT_NODE_SIZE)
        sub_comm_attr_val = row.get(SUB_COMMUNITY_ATTRIBUTE, 'N/A'); shape = attribute_to_shape_map.get(sub_comm_attr_val, DEFAULT_NODE_SHAPE)
        title = f"<b>ID:</b> {node_id}<br>"
        for attr_def in attribute_definitions: title += f"<b>{attr_def['name'].replace('_',' ').capitalize()}:</b> {str(row.get(attr_def['name'], 'N/A'))}<br>"
        net.add_node(node_id, label=str(node_id), title=title, group=str(row.get('concentration_area')), size=size, shape=shape)
    print("Adding edges to PyVis...")
    for _, row in df_edges_vis.iterrows():
        source_node = int(row['source']); target_node = int(row['target'])
        net.add_edge(source_node, target_node, width=0.5, color="rgba(128,128,128,0.3)")
    net.set_options("""
    {"nodes": {"font": {"size": 10}}, "edges": {"smooth": {"type": "continuous", "roundness": 0.2}},
     "physics": {"enabled": true, "barnesHut": {"gravitationalConstant": -15000, "centralGravity": 0.1, "springLength": 150, "springConstant": 0.02, "damping":0.09, "avoidOverlap": 0.1},
                 "minVelocity": 0.75, "solver": "barnesHut", "stabilization": {"iterations": 500, "updateInterval": 50, "fit": true}},
     "interaction": {"hover": true, "navigationButtons": true, "keyboard": true}}""")
    try:
        net.show(PYVIS_OUTPUT_HTML, notebook=False); print(f"Interactive network saved to {PYVIS_OUTPUT_HTML}")
    except Exception as e: print(f"Error generating PyVis HTML: {e}")


# --- Main Execution ---
def main():
    try:
        df_nodes = pd.read_csv(NODES_FILE, encoding='utf-8')
    except FileNotFoundError:
        print(f"Error: Nodes file '{NODES_FILE}' not found. This script requires it to run.")
        return

    node_ids_original_order = df_nodes['node_id'].tolist()
    n = len(node_ids_original_order)
    encoded_attrs_original_order = np.zeros((n, len(attribute_definitions)), dtype=int)
    attr_maps_list = []

    for col_idx, attr_def in enumerate(attribute_definitions):
        col_name = attr_def['name']; categories = attr_def['categories']
        current_map = {cat: i for i, cat in enumerate(categories)}; attr_maps_list.append(current_map)
        default_encoded_value = 0
        if col_name not in df_nodes.columns:
            print(f"Warning: Attribute column '{col_name}' missing. Using default for all nodes."); encoded_attrs_original_order[:, col_idx] = default_encoded_value; continue
        for node_row_idx in range(n):
            actual_attr_value = df_nodes.iloc[node_row_idx][col_name]
            if pd.isna(actual_attr_value) or actual_attr_value not in current_map:
                encoded_attrs_original_order[node_row_idx, col_idx] = default_encoded_value
            else: encoded_attrs_original_order[node_row_idx, col_idx] = current_map[actual_attr_value]
    print(f"Nodes loaded and attributes encoded for {n} nodes.")

    generated_edges = generate_growing_network_with_homophily_and_pa(df_nodes, node_ids_original_order, encoded_attrs_original_order)
    
    df_out = pd.DataFrame(list(generated_edges), columns=['source', 'target'])
    df_out.to_csv(EDGES_OUTPUT_FILE, index=False)
    print(f"Edge list saved to {EDGES_OUTPUT_FILE} with {len(generated_edges)} edges.")

    model_params_for_stats = {
        "Target M connections per node": M_CONNECTIONS_PER_NEW_NODE, "Initial seed nodes (m0)": INITIAL_NODES_M0,
        "PA alpha": PREFERENTIAL_ATTACHMENT_ALPHA, "Degree smoothing (delta)": DEGREE_SMOOTHING_DELTA
    }
    
    G_networkx = calculate_and_print_network_stats(node_ids_original_order, generated_edges, model_params_for_stats)
    
    # +++ DEMONSTRATE get_top_central_nodes +++
    if G_networkx: # Check if graph object was successfully created and returned
        top_n_to_show = 5
        for centrality_measure_type in ['degree', 'betweenness', 'eigenvector', 'closeness']:
            top_nodes = get_top_central_nodes(G_networkx, df_nodes, 
                                              centrality_type=centrality_measure_type, 
                                              top_n=top_n_to_show)
            if top_nodes:
                print(f"\n--- Top {top_n_to_show} Central Nodes by '{centrality_measure_type}' ---")
                for node_info in top_nodes:
                    print(f"  Node ID: {node_info['node_id']}, Score: {node_info['score']:.4f}")
                    # Print a few key attributes for brevity, or all of them
                    attrs_to_print = {k: node_info['attributes'].get(k, 'N/A') for k in ['concentration_area', 'hobby', 'ethnicity']}
                    print(f"    Attributes: {attrs_to_print}")
                print("----------------------------------------------------")
            else:
                print(f"Could not retrieve top nodes for {centrality_measure_type} or no scores available.")
    
    if input("Do you want to generate PyVis interactive HTML? (yes/no): ").strip().lower() == 'yes':
        visualize_with_pyvis_simplified(df_nodes, df_out)

if __name__ == '__main__':
    if not os.path.exists(NODES_FILE):
        print(f"Warning: Nodes file '{NODES_FILE}' not found.")
        try:
            num_dummy_nodes = int(input(f"Enter number of dummy nodes to create for '{NODES_FILE}' (e.g., 100, or 0 to exit): ") or 100)
            if num_dummy_nodes <= 0: print("Exiting."); sys.exit()
        except ValueError: print("Invalid number. Exiting."); sys.exit()
            
        dummy_data = {'node_id': range(num_dummy_nodes)}
        for attr_def_outer in attribute_definitions:
            dummy_data[attr_def_outer['name']] = [random.choice(attr_def_outer['categories']) for _ in range(num_dummy_nodes)]
        df_nodes_dummy = pd.DataFrame(dummy_data)
        df_nodes_dummy.to_csv(NODES_FILE, index=False, encoding='utf-8')
        print(f"Dummy '{NODES_FILE}' created with {num_dummy_nodes} nodes. Please re-run or replace it with your actual data.")
        print("Exiting script now. Please prepare your nodes.csv and re-run.")
    else:
        main()