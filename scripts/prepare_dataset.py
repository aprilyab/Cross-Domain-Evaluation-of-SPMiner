# Step 1: Load edge list
edges=[]
with open ("data/raw/facebook_combined.txt","r") as f:
    for line in f:
        u,v=map(int,line.strip().split())
        edges.append((u,v))
print(len(edges))

adj=dict()
for u,v in edges:
    if u not in adj:
        adj[u]=[]
    if v not in adj:
        adj[v]=[]
    adj[u].append(v)
    adj[v].append(u)
print(len(adj))

node_features = {node: [] for node in adj.keys()}
print(len(node_features))


import pickle

# Create a dictionary for SPMiner
spminer_input = {
    "adj": adj,
    "features": node_features  # optional
}

# Save to .pkl
with open("data/processed/facebook_spminer.pkl", "wb") as f:
    pickle.dump(spminer_input, f)

print("Dataset saved as data/processed/facebook_spminer.pkl")