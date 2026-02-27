import networkx as nx
import matplotlib.pyplot as plt
import datetime # Correctly import the datetime module
import collections

def generate_and_visualize_ba_network(num_nodes, m=2):
    """
    Generates a Barabási-Albert (BA) network, prints diagnostics,
    and visualizes it along with its degree distribution.

    Args:
        num_nodes (int): The total number of nodes for the network.
        m (int): The number of edges to attach from a new node to
                 existing nodes during the BA generation process.
                 Default is 2. 'm' must be >= 1.
    """
    if num_nodes <= 0:
        print("Error: Number of nodes must be positive.")
        return
    if m <= 0:
        print("Error: 'm' (number of edges to attach) must be positive.")
        return
    if m > num_nodes:
        print(f"Warning: 'm' ({m}) is typically less than or equal to the number of initial nodes. "
              f"Adjusting 'm' to be min(m, num_nodes_for_initial_seed) if issues arise, "
              f"but networkx.barabasi_albert_graph usually handles this by starting with m0=m nodes.")
        if num_nodes < m:
            print(f"Error: 'm' ({m}) cannot be greater than the total number of nodes ({num_nodes}).")
            return

    try:
        ba_graph = nx.barabasi_albert_graph(n=num_nodes, m=m)
    except nx.NetworkXError as e:
        print(f"Error generating Barabasi-Albert graph: {e}")
        print("This can happen if 'm' is too large for the number of nodes or if num_nodes < m.")
        return

    # --- Network Diagnostics ---
    print("-" * 30)
    print("Network Diagnostics:")
    print("-" * 30)
    print(f"  Generated Barabási-Albert Network with:")
    print(f"    Number of nodes (N): {ba_graph.number_of_nodes()}")
    print(f"    Number of edges (E): {ba_graph.number_of_edges()}")
    print(f"    Parameter m: {m}")

    # Degree statistics
    degrees = [d for n, d in ba_graph.degree()]
    if not degrees:
        print("  Network has no nodes or edges to calculate degree stats.")
    else:
        min_degree = min(degrees)
        max_degree = max(degrees)
        avg_degree = sum(degrees) / len(degrees)
        # For median, we need to sort the degrees
        degrees_sorted = sorted(degrees)
        if len(degrees_sorted) % 2 == 1:
            median_degree = degrees_sorted[len(degrees_sorted) // 2]
        else:
            mid1 = degrees_sorted[len(degrees_sorted) // 2 - 1]
            mid2 = degrees_sorted[len(degrees_sorted) // 2]
            median_degree = (mid1 + mid2) / 2

        print(f"\n  Degree Statistics:")
        print(f"    Min Degree: {min_degree}")
        print(f"    Max Degree: {max_degree}")
        print(f"    Average Degree: {avg_degree:.2f}")
        print(f"    Median Degree: {median_degree}")

    # Density
    density = nx.density(ba_graph)
    print(f"\n  Network Density: {density:.4f}")

    # Average Local Clustering Coefficient
    # Transitivity (global clustering coefficient) is another option: nx.transitivity(ba_graph)
    if num_nodes > 0: # Clustering is meaningful for graphs with nodes
        try:
            avg_local_clustering = nx.average_clustering(ba_graph)
            print(f"  Average Local Clustering Coefficient: {avg_local_clustering:.4f}")
        except nx.NetworkXError as e:
            print(f"  Could not calculate average clustering: {e}") # Happens for graphs with no triangles etc.
    else:
        print("  Average Local Clustering Coefficient: N/A (no nodes)")

    # Check for connected components (for larger networks, this might be just one)
    if num_nodes > 0:
        num_connected_components = nx.number_connected_components(ba_graph)
        print(f"  Number of Connected Components: {num_connected_components}")
        if num_connected_components > 1:
            largest_cc = max(nx.connected_components(ba_graph), key=len)
            print(f"    Size of Largest Connected Component: {len(largest_cc)} nodes")
    print("-" * 30)


    # --- Visualization ---
    # Create a figure with two subplots (one for network, one for degree distribution)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7)) # 1 row, 2 columns

    # Subplot 1: Network Visualization
    ax_network = axes[0]
    # Using a spring layout for better visualization of network structure
    # For very large networks (like 2000 nodes), spring_layout can be slow.
    # Consider kamada_kawai_layout or a simpler one if performance is an issue.
    if num_nodes < 500: # Adjust threshold as needed
        pos = nx.spring_layout(ba_graph, k=0.15, iterations=20, seed=42)
    else: # For larger graphs, Kamada-Kawai can be faster or give a different aesthetic
        print("\nUsing Kamada-Kawai layout for large graph visualization (may take a moment)...")
        try:
            pos = nx.kamada_kawai_layout(ba_graph)
        except nx.NetworkXError as e:
            print(f"Kamada-Kawai layout failed ({e}), falling back to random layout.")
            pos = nx.random_layout(ba_graph, seed=42) # Fallback for very large/problematic graphs
        except Exception as e: # Catch other potential layout errors
            print(f"An unexpected error occurred during layout calculation ({e}), falling back to random layout.")
            pos = nx.random_layout(ba_graph, seed=42)


    nx.draw_networkx_nodes(ba_graph, pos, ax=ax_network, node_size=20 if num_nodes > 200 else 50, alpha=0.7)
    nx.draw_networkx_edges(ba_graph, pos, ax=ax_network, alpha=0.2, width=0.5)
    ax_network.set_title(f"Barabási-Albert Network ({num_nodes} nodes, m={m})")
    ax_network.axis('off')

    # Subplot 2: Degree Distribution
    ax_degree_dist = axes[1]
    if degrees:
        degree_counts = collections.Counter(degrees)
        deg, cnt = zip(*sorted(degree_counts.items())) # unpack degree and corresponding counts

        ax_degree_dist.bar(deg, cnt, width=0.80, color='skyblue')
        ax_degree_dist.set_title("Degree Distribution")
        ax_degree_dist.set_ylabel("Count (Frequency)")
        ax_degree_dist.set_xlabel("Degree")
        # Optional: Log-log scale for BA networks to see power-law behavior
        # ax_degree_dist.set_xscale('log')
        # ax_degree_dist.set_yscale('log')
    else:
        ax_degree_dist.text(0.5, 0.5, "No degrees to plot", horizontalalignment='center', verticalalignment='center')
        ax_degree_dist.set_title("Degree Distribution")


    # General figure settings
    fig.suptitle(f"Network Analysis - Current Date: {datetime.date.today().strftime('%Y-%m-%d')}", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96]) # Adjust layout to make space for suptitle
    plt.show()

if __name__ == '__main__':
    while True:
        try:
            nodes_input = int(input("Enter the number of nodes for the BA network (e.g., 50, 200): "))
            if nodes_input > 0:
                break
            else:
                print("Please enter a positive integer for the number of nodes.")
        except ValueError:
            print("Invalid input. Please enter an integer.")

    m_parameter = 2 # Default m value
    # You might want to ask for m if num_nodes is large enough, e.g. m < num_nodes
    if nodes_input > 1: # m must be less than n for BA; networkx starts with m0=m nodes
        while True:
            try:
                m_input_str = input(f"Enter 'm' (edges per new node, default is {m_parameter}, must be < {nodes_input}): ")
                if not m_input_str: # User pressed Enter for default
                    break
                m_input = int(m_input_str)
                if 0 < m_input < nodes_input :
                    m_parameter = m_input
                    break
                elif m_input >= nodes_input:
                     print(f"'m' must be strictly less than the number of nodes ({nodes_input}) for the BA model as implemented by networkx (starts with m nodes).")
                else:
                    print("Please enter a positive integer for 'm'.")
            except ValueError:
                print("Invalid input. Please enter an integer for 'm' or press Enter for default.")
    elif nodes_input == 1 and m_parameter > 1:
        print(f"Adjusting m to 1 as number of nodes is 1.") # BA needs n > m usually. nx handles n=m by creating m nodes.
        m_parameter = 1 # Or handle as error, but nx.barabasi_albert_graph(1,1) works.


    generate_and_visualize_ba_network(nodes_input, m=m_parameter)