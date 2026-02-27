# analyzeNetwork.py
"""
Analyzes the generated synthetic social network from nodes.csv and edges.csv.
Calculates and prints various network statistics and plots the degree distribution.
"""
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter

# === Configuration ===
NODES_FILE = "nodes.csv"
EDGES_FILE = "edges.csv"
# =====================

def plot_degree_distribution(graph, title="Degree Distribution"):
    """Helper function to plot degree distribution."""
    degrees_counter = Counter(dict(graph.degree()).values())
    deg, cnt = zip(*sorted(degrees_counter.items()))

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(deg, cnt, width=0.80, color="b")

    ax.set_title(title)
    ax.set_ylabel("Frequency")
    ax.set_xlabel("Degree")
    ax.set_xticks([d for d in deg if d % (max(deg)//10 if max(deg) > 10 else 1) == 0 or d == 1]) # Adjust ticks
    ax.set_xticklabels([str(d) for d in deg if d % (max(deg)//10 if max(deg) > 10 else 1) == 0 or d == 1])


    plt.tight_layout()
    plt.show()

    # Log-log plot (optional, often useful for social networks)
    # Filter out degree 0 for log-log plot if it exists and causes issues
    deg_nz = [d for d in deg if d > 0]
    cnt_nz = [degrees_counter[d] for d in deg_nz]

    if deg_nz:
        fig_log, ax_log = plt.subplots(figsize=(12, 6))
        ax_log.scatter(deg_nz, cnt_nz, color="b", marker='o')
        ax_log.set_xscale('log')
        ax_log.set_yscale('log')
        ax_log.set_title(f"{title} (Log-Log Scale)")
        ax_log.set_ylabel("Frequency (log)")
        ax_log.set_xlabel("Degree (log)")
        plt.tight_layout()
        plt.show()
    else:
        print("No nodes with degree > 0 for log-log plot.")


def main():
    print("--- Loading Network Data ---")
    try:
        df_nodes = pd.read_csv(NODES_FILE)
        df_edges = pd.read_csv(EDGES_FILE)
    except FileNotFoundError as e:
        print(f"Error: {e}. Please ensure '{NODES_FILE}' and '{EDGES_FILE}' are present.")
        return

    G = nx.Graph()

    # Add nodes with attributes
    node_attributes = ['concentration_area', 'ethnicity', 'hobby', 'career_goal']
    for index, row in df_nodes.iterrows():
        attrs = {attr: row[attr] for attr in node_attributes if attr in row}
        G.add_node(row['node_id'], **attrs)

    # Add edges
    for index, row in df_edges.iterrows():
        G.add_edge(row['source'], row['target'])

    print(f"\n--- Basic Network Properties ---")
    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()
    print(f"Number of nodes: {num_nodes}")
    print(f"Number of edges: {num_edges}")

    if num_nodes == 0:
        print("Graph is empty. Cannot compute further statistics.")
        return

    density = nx.density(G)
    print(f"Density: {density:.6f}")

    degrees = dict(G.degree()).values()
    if not degrees: # handles graph with nodes but no edges, or no nodes
        avg_degree = 0
        max_degree = 0
        min_degree = 0
    else:
        avg_degree = sum(degrees) / num_nodes if num_nodes > 0 else 0
        max_degree = max(degrees) if degrees else 0
        min_degree = min(degrees) if degrees else 0

    print(f"Average degree: {avg_degree:.4f}")
    print(f"Maximum degree: {max_degree}")
    print(f"Minimum degree: {min_degree}")

    # Plot degree distribution for the whole graph
    plot_degree_distribution(G, "Degree Distribution (Full Graph)")

    print(f"\n--- Connectivity ---")
    is_connected_full = nx.is_connected(G)
    print(f"Is the graph connected? {is_connected_full}")

    num_components = nx.number_connected_components(G)
    print(f"Number of connected components: {num_components}")

    LCC = None # Largest Connected Component
    if not is_connected_full and num_components > 0:
        largest_cc_nodes = max(nx.connected_components(G), key=len)
        LCC = G.subgraph(largest_cc_nodes).copy() # Use .copy() for a mutable subgraph
        print(f"Largest Connected Component (LCC) has {LCC.number_of_nodes()} nodes ({LCC.number_of_nodes()/num_nodes*100:.2f}%) and {LCC.number_of_edges()} edges.")
        # Plot degree distribution for LCC
        plot_degree_distribution(LCC, "Degree Distribution (Largest Connected Component)")
    elif is_connected_full:
        LCC = G
        print("Graph is connected, LCC is the graph itself.")
    else:
        print("Graph has no components (e.g. no nodes or no edges leading to components).")


    print(f"\n--- Clustering ---")
    # Global clustering coefficient (transitivity)
    # Transitivity is defined for G, not necessarily just LCC, but more meaningful for dense parts
    try:
        transitivity = nx.transitivity(G)
        print(f"Global Clustering Coefficient (Transitivity): {transitivity:.4f}")
    except Exception as e:
        print(f"Could not calculate transitivity: {e}")

    # Average local clustering coefficient
    # This can be calculated for G as well; nodes in different components will have clustering of 0 if isolated.
    try:
        avg_local_clustering = nx.average_clustering(G)
        print(f"Average Local Clustering Coefficient: {avg_local_clustering:.4f}")
    except Exception as e:
        print(f"Could not calculate average_clustering: {e}")


    if LCC and LCC.number_of_nodes() > 1: # Path measures require at least 2 nodes in the component
        print(f"\n--- Path-based Measures (on LCC) ---")
        try:
            avg_shortest_path = nx.average_shortest_path_length(LCC)
            print(f"Average Shortest Path Length (LCC): {avg_shortest_path:.4f}")
        except nx.NetworkXError as e:
            print(f"Could not calculate Average Shortest Path Length (LCC): {e} (LCC might be too small or disconnected unexpectedly)")

        try:
            # Diameter can be computationally expensive
            diameter = nx.diameter(LCC)
            print(f"Diameter (LCC): {diameter}")
        except nx.NetworkXError as e:
            print(f"Could not calculate Diameter (LCC): {e} (LCC might be too small or disconnected unexpectedly)")
        except Exception as e_gen: # Catching broader exceptions if it's computationally stuck for too long (though NetworkX usually throws specific errors)
            print(f"Could not calculate Diameter (LCC) due to an unexpected issue (possibly timeout or very large graph): {e_gen}")
    else:
        print("\n--- Path-based Measures (on LCC) ---")
        print("Skipping path-based measures as LCC is too small or non-existent.")


    print(f"\n--- Assortativity / Homophily ---")
    try:
        degree_assortativity = nx.degree_assortativity_coefficient(G)
        print(f"Degree Assortativity: {degree_assortativity:.4f}")
    except Exception as e: # Can fail on very small or specific graph structures
        print(f"Could not calculate Degree Assortativity: {e}")

    # Ensure attributes exist on nodes before calculating assortativity
    for attr in node_attributes:
        # Check if the attribute is actually present on any node
        if any(attr in G.nodes[n] for n in G.nodes()):
            try:
                attr_assortativity = nx.attribute_assortativity_coefficient(G, attr)
                print(f"Attribute Assortativity ('{attr}'): {attr_assortativity:.4f}")
            except Exception as e: # May fail if attribute values are not suitable (e.g., all same)
                print(f"Could not calculate Attribute Assortativity for '{attr}': {e}")
        else:
            print(f"Attribute '{attr}' not found on nodes for assortativity calculation.")

    if LCC and LCC.number_of_nodes() > 0:
        print(f"\n--- Centrality Measures (Summary for LCC) ---")
        # Degree centrality is implicitly covered by degree distribution.
        # We'll summarize other centralities.
        
        # Filter nodes with attributes for centrality calculations if needed,
        # but NetworkX centrality functions generally handle this.
        
        try:
            betweenness = list(nx.betweenness_centrality(LCC).values())
            if betweenness:
                print(f"  Betweenness Centrality (LCC): Min={min(betweenness):.4f}, Max={max(betweenness):.4f}, Mean={np.mean(betweenness):.4f}, Median={np.median(betweenness):.4f}")
        except Exception as e:
            print(f"  Could not calculate Betweenness Centrality: {e}")

        try:
            closeness = list(nx.closeness_centrality(LCC).values())
            if closeness:
                print(f"  Closeness Centrality (LCC): Min={min(closeness):.4f}, Max={max(closeness):.4f}, Mean={np.mean(closeness):.4f}, Median={np.median(closeness):.4f}")
        except Exception as e:
            print(f"  Could not calculate Closeness Centrality: {e}")
            
        try:
            # Eigenvector centrality can be sensitive and may not converge on some graphs
            # It also requires the graph to be connected (so run on LCC)
            eigenvector = list(nx.eigenvector_centrality_numpy(LCC).values())
            if eigenvector:
                 print(f"  Eigenvector Centrality (LCC): Min={min(eigenvector):.4f}, Max={max(eigenvector):.4f}, Mean={np.mean(eigenvector):.4f}, Median={np.median(eigenvector):.4f}")
        except Exception as e:
            print(f"  Could not calculate Eigenvector Centrality: {e}")
    else:
        print("\n--- Centrality Measures (Summary for LCC) ---")
        print("Skipping centrality measures as LCC is too small or non-existent.")


if __name__ == "__main__":
    main()
    print("\n--- Analysis Complete ---")