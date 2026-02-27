"""
createNodes.py

Generates `NUM_NODES` TUM Mathematics student nodes with attributes:
concentration_area, ethnicity, hobby, career_goal.
Saves to CSV with columns: node_id, concentration_area, ethnicity, hobby, career_goal.
"""
import numpy as np
import pandas as pd

# === Configuration Variables ===
NUM_NODES = 1000               # Number of student nodes to generate
OUTPUT_FILE = "nodes.csv"     # CSV to save nodes

# Attribute categories (concise)
CONCENTRATIONS = [
    "Algebra & Number Theory",
    "Analysis & Topology",
    "Statistics & Stochastic Processes",
    "Applied & Computational Math",
]
ETHNICITIES = ["German", "European (non-German)", "Asian", "Other International"]
HOBBIES = ["Sports", "Music", "Programming", "Reading & Books"]
CAREER_GOALS = ["Industry", "Academic Research", "Teaching", "Startups"]
# ===============================

def main():
    np.random.seed(42)

    df = pd.DataFrame({
        "node_id": np.arange(NUM_NODES),
        "concentration_area": np.random.choice(CONCENTRATIONS, NUM_NODES),
        "ethnicity":         np.random.choice(ETHNICITIES, NUM_NODES),
        "hobby":             np.random.choice(HOBBIES, NUM_NODES),
        "career_goal":       np.random.choice(CAREER_GOALS, NUM_NODES),
    })

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {NUM_NODES} TUM math student nodes to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()