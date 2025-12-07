import os
import pickle
import networkx as nx
from deepsnap.graph import Graph as DSGraph

# -----------------------------------------------------
# STEP 1: Load Facebook combined edges
# -----------------------------------------------------
DATA_PATH = "../data/raw/facebook_combined.txt"
OUTPUT_PATH = "../data/processed/processed_facebook.pkl"

print("Loading facebook_combined.txt...")

# Facebook combined file: each line "u v"
G=nx.read_edgelsit(DATA_PATH,nodetype=int)



print(f"Loaded graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")


# STEP 2: Add dummy node features (SPMiner requires x)
# I use a simple structural feature: degree.

degrees = dict(G.degree())
nx.set_node_attributes(G, degrees, "x")     # store a single scalar feature

# SPMiner expects features to be vectors -- convert scalar → list
for n in G.nodes():
    G.nodes[n]["x"] = [G.nodes[n]["x"]]


# STEP 3: Convert to DeepSnap graph

print("Converting to DeepSnap format...")
ds_graph = DSGraph(G)


# STEP 4: Save as .pkl for SPMiner

print(f"Saving to {OUTPUT_PATH} ...")
with open(OUTPUT_PATH, "wb") as f:
    pickle.dump(ds_graph, f)

print("Done! facebook.pkl is ready for SPMiner.")
