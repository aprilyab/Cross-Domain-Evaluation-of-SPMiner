# Load pickle to check
import pickle

with open("data/processed/facebook_spminer.pkl", "rb") as f:
    data = pickle.load(f)

print("Nodes:", len(data["adj"]))
print("Sample adjacency:", list(data["adj"].items())[:5])
print("Sample features:", list(data["features"].items())[:5])

print("Number of nodes with empty features:", sum(1 for _, f in data["features"].items() if len(f) == 0))