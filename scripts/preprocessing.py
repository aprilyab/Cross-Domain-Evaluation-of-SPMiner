import os
import pickle
import networkx as nx

DATA_PATH = "data/raw/facebook_combined.txt"
OUTPUT_PATH = "data/processed/processed_facebook_nx.pkl"

# Load the graph
G = nx.read_edgelist(DATA_PATH, nodetype=int)
print(f"Loaded graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# Add dummy features if needed
degrees = dict(G.degree())
nx.set_node_attributes(G, degrees, "x")
for n in G.nodes():
    G.nodes[n]["x"] = [G.nodes[n]["x"]]

# Save as a list of NetworkX graphs
with open(OUTPUT_PATH, "wb") as f:
    pickle.dump([G], f)   # <-- note the brackets

print("Saved NetworkX dataset for SPMiner:", OUTPUT_PATH)
