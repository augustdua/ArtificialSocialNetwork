# visualizeNetwrok.py
"""
Interactive visualization of the synthetic TUM Math network using PyVis.
Nodes will have sizes based on ethnicity and shapes based on another attribute (e.g., hobby)
to help identify sub-communities.
"""

import pandas as pd
from pyvis.network import Network
import pyvis
import sys
import os
import webbrowser

# === Configuration ===
NODES_FILE   = "nodes.csv"
EDGES_FILE   = "edges.csv"
OUTPUT_HTML  = "interactive_network.html"
# =====================

def main():
    # --- DIAGNOSTIC PRINTS ---
    print("--- DIAGNOSTICS ---")
    print(f"Python Executable: {sys.executable}")
    print(f"Python Version: {sys.version}")
    try:
        print(f"PyVis Version: {pyvis.__version__}")
        print(f"PyVis Path: {pyvis.__file__}")
    except Exception as e:
        print(f"Error getting PyVis details: {e}")
    print("--------------------")

    # === Ethnicity to Node Size Configuration ===
    # User-provided example values:
    ethnicity_to_size_map = {
        "German": 50,
        "European (non-German)": 40,
        "Asian": 30,
        "Other International": 20,
    }
    DEFAULT_NODE_SIZE = 16
    # ==========================================

    # === Hobby to Node Shape Configuration (NEW) ===
    # !!! USER ACTION REQUIRED:
    # 1. Choose which attribute (e.g., 'hobby', 'career_goal') best defines your sub-communities.
    # 2. Customize this mapping with your actual attribute values from nodes.csv.
    # Supported shapes include: ellipse, circle, database, box, text,
    # dot, star, triangle, triangleDown, hexagon, square, icon, etc.
    # (See Vis.js documentation for a full list under "Nodes -> Shape")
    SUB_COMMUNITY_ATTRIBUTE = 'hobby' # Change this to 'career_goal' or other relevant column name
    
    attribute_to_shape_map = {
        "Reading": "square",       # Example: Replace 'Reading' with an actual value for your chosen attribute
        "Sports": "triangle",      # Example
        "Music": "star",           # Example
        "Gaming": "diamond",       # Example
        "Tech": "hexagon",         # Example
        # Add more entries as needed: "actual_attribute_value": "desired_shape"
    }
    DEFAULT_NODE_SHAPE = "dot"  # Default shape for values not in the map or if data is missing/N/A
                                # This is also the global default shape set in net.set_options.
    # =================================================

    # 1. Load data
    try:
        df_nodes = pd.read_csv(NODES_FILE, encoding='utf-8')
        df_edges = pd.read_csv(EDGES_FILE, encoding='utf-8')
    except FileNotFoundError as e:
        print(f"Error: {e}. Please ensure '{NODES_FILE}' and '{EDGES_FILE}' exist in the same directory as the script.")
        return
    except Exception as e:
        print(f"Error reading CSV files: {e}")
        return

    # 2. Initialize PyVis network
    net = Network(
        height="750px",
        width="100%",
        notebook=False,
        directed=False,
        bgcolor="#ffffff",
        font_color="black",
        cdn_resources="in_line"
    )

    # 3. Add nodes (with size based on ethnicity and shape based on sub-community attribute)
    print(f"Adding nodes: size by ethnicity, shape by '{SUB_COMMUNITY_ATTRIBUTE}'...")
    for _, row in df_nodes.iterrows():
        ethnicity_value = row.get('ethnicity', 'N/A')
        node_size = ethnicity_to_size_map.get(ethnicity_value, DEFAULT_NODE_SIZE)
        
        sub_community_attr_value = row.get(SUB_COMMUNITY_ATTRIBUTE, 'N/A')
        node_shape = attribute_to_shape_map.get(sub_community_attr_value, DEFAULT_NODE_SHAPE)

        net.add_node(
            row['node_id'],
            label=str(row['node_id']),
            title=(
                f"<b>Node ID:</b> {row['node_id']}<br>"
                f"<b>Concentration:</b> {row.get('concentration_area', 'N/A')}<br>"
                f"<b>Ethnicity:</b> {ethnicity_value}<br>"
                f"<b>{SUB_COMMUNITY_ATTRIBUTE.capitalize()}:</b> {sub_community_attr_value}<br>"
                f"<b>Hobby:</b> {row.get('hobby', 'N/A')}<br>" # Kept original hobby if SUB_COMMUNITY_ATTRIBUTE is different
                f"<b>Career:</b> {row.get('career_goal', 'N/A')}"
            ),
            group=row.get('concentration_area'), # Color by concentration_area
            size=node_size,                      # Size by ethnicity
            shape=node_shape                     # Shape by the chosen sub-community attribute
        )

    # 4. Add edges
    for _, row in df_edges.iterrows():
        net.add_edge(int(row['source']), int(row['target']))

    # 5. Enable physics
    net.toggle_physics(True)

    # 6. Set custom options
    # The individual node `size` and `shape` set in `add_node` will override the global settings below.
    net.set_options("""
    {
      "nodes": {
        "shape": "dot", 
        "size": 16, 
        "font": {"size": 12, "face": "arial"},
        "borderWidth": 2
      },
      "edges": {
        "smooth": {"type": "continuous", "roundness": 0.5},
        "color": {"inherit": true},
        "width": 0.5
      },
      "physics": {
        "enabled": true,
        "barnesHut": {
          "gravitationalConstant": -8000,
          "centralGravity": 0.3,
          "springLength": 250,
          "springConstant": 0.04,
          "damping": 0.09,
          "avoidOverlap": 0.1 
        },
        "maxVelocity": 50,
        "minVelocity": 0.75,
        "solver": "barnesHut",
        "stabilization": {
          "enabled": true,
          "iterations": 1000,
          "updateInterval": 100,
          "onlyDynamicEdges": false,
          "fit": true
        }
      },
      "interaction": {
        "hover": true,
        "tooltipDelay": 300,
        "navigationButtons": true,
        "keyboard": {"enabled": true}
      },
      "layout": {
        "hierarchical": false
      }
    }
    """)

    # 7. Generate HTML content and save manually with UTF-8 encoding
    print("Attempting to generate HTML content...")
    try:
        html_content = net.generate_html()
        
        print(f"HTML content generated. Attempting to write to {OUTPUT_HTML} with UTF-8 encoding...")
        with open(OUTPUT_HTML, "w", encoding="utf-8") as f:
            f.write(html_content)
        print(f"Interactive network successfully saved to {OUTPUT_HTML}")

        # Optional: If you want to automatically open it in a browser
        # print(f"Attempting to open {OUTPUT_HTML} in the default web browser...")
        # try:
        #     file_uri = f"file://{os.path.realpath(OUTPUT_HTML)}"
        #     webbrowser.open(file_uri)
        # except Exception as e_browser:
        #     print(f"Could not open in browser: {e_browser}")

    except UnicodeEncodeError as e:
        print(f"A UnicodeEncodeError occurred: {e}")
        print("If this happened during 'generate_html()', check your input CSV data for problematic characters.")
        print("If this happened during 'f.write()', it's a very unusual encoding issue.")
    except Exception as e:
        print(f"An error occurred during HTML generation or custom saving: {e}")

if __name__ == "__main__":
    main()