#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import pickle
import json

# Paths
motifs_path = "results/out-patterns.p"
output_json = "results/motif_summary.json"

# Load motifs
with open(motifs_path, "rb") as f:
    motifs = pickle.load(f)

# Prepare JSON data
motif_data = []
for idx, g in enumerate(motifs, start=1):
    num_nodes = g.number_of_nodes()
    num_edges = g.number_of_edges()
    degrees = [d for _, d in g.degree()]
    motif_data.append({
        "motif_id": idx,
        "nodes": num_nodes,
        "edges": num_edges,
        "degrees": degrees
    })

# Save JSON (overwrite if exists)
with open(output_json, "w") as f:
    json.dump(motif_data, f, indent=4)

print(f"Saved motif summary for {len(motifs)} motifs to {output_json}")
