#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import pickle
import time
import random
import json
import shutil
from collections import defaultdict

import torch
import networkx as nx
from tqdm import tqdm
import matplotlib.pyplot as plt
import psutil

from common import utils
from common import models
from subgraph_mining.config import parse_decoder
from subgraph_matching.config import parse_encoder
from subgraph_mining.search_agents import GreedySearchAgent, MCTSSearchAgent
import torch.multiprocessing as mp


# -----------------------------
# Dataset loader
# -----------------------------
def load_custom_dataset(path):
    print(f"Loading dataset from: {path}")
    if os.path.isfile(path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, list):
            print(f"Loaded single file containing {len(data)} graphs")
            return data
        else:
            raise ValueError("Dataset must be a list of NetworkX graphs.")
    elif os.path.isdir(path):
        graphs = []
        for fn in os.listdir(path):
            if fn.endswith(".pkl"):
                with open(os.path.join(path, fn), "rb") as f:
                    graphs.append(pickle.load(f))
        print(f"Loaded {len(graphs)} .pkl files from folder")
        return graphs
    else:
        raise ValueError("Invalid dataset_path: must be .pkl or a directory.")


# -----------------------------
# Motif visualization
# -----------------------------
def visualize_patterns(patterns, out_dir="results/figures", node_anchored=True):
    # Remove old figures to replace them
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    count_by_size = defaultdict(int)
    for idx, pattern in enumerate(patterns):
        plt.figure(figsize=(4, 4))
        if node_anchored:
            colors = ["red"] + ["blue"] * (len(pattern) - 1)
            nx.draw(pattern, node_color=colors, with_labels=True)
        else:
            nx.draw(pattern, with_labels=True)

        size = len(pattern)
        motif_idx = count_by_size[size]
        png_path = os.path.join(out_dir, f"{size}-{motif_idx}.png")
        pdf_path = os.path.join(out_dir, f"{size}-{motif_idx}.pdf")
        plt.savefig(png_path)
        plt.savefig(pdf_path)
        plt.close()
        count_by_size[size] += 1
        if idx % 10 == 0:
            print(f"Saved {idx + 1}/{len(patterns)} motif figures...")


# -----------------------------
# Main pattern growth
# -----------------------------
def pattern_growth(dataset, args):
    # ---- LOAD PRETRAINED MODEL ----
    if args.method_type == "end2end":
        model = models.End2EndOrder(1, args.hidden_dim, args)
    elif args.method_type == "mlp":
        model = models.BaselineMLP(1, args.hidden_dim, args)
    else:
        model = models.OrderEmbedder(1, args.hidden_dim, args)

    model.to(utils.get_device())
    model.eval()

    print("Loading pretrained checkpoint:", args.model_path)
    model.load_state_dict(torch.load(args.model_path, map_location=utils.get_device()))

    # Convert graphs to undirected NetworkX objects
    graphs = [nx.convert_node_labels_to_integers(g) for g in dataset]
    print("Total graphs loaded:", len(graphs))

    # ---- NEIGHBORHOOD SAMPLING ----
    neighs = []
    anchors = []
    print("Sampling neighborhoods...")
    for _ in tqdm(range(args.n_neighborhoods), desc="Neighborhoods"):
        graph, neigh = utils.sample_neigh(
            graphs,
            random.randint(args.min_neighborhood_size, args.max_neighborhood_size),
            args.graph_type
        )
        neigh = graph.subgraph(neigh)
        neigh = nx.convert_node_labels_to_integers(neigh)
        neigh.add_edge(0, 0)  # anchor node
        neighs.append(neigh)
        anchors.append(0)

    # ---- EMBEDDINGS ----
    print("Generating embeddings...")
    embs = []
    for i in tqdm(range(0, len(neighs), args.batch_size), desc="Embedding batches"):
        batch_graphs = neighs[i:i + args.batch_size]
        if not batch_graphs:
            break
        batch = utils.batch_nx_graphs(batch_graphs, anchors=anchors)
        emb = model.emb_model(batch).to("cpu")
        embs.append(emb)
        print(f"Processed batch {i // args.batch_size + 1}/{(len(neighs) + args.batch_size - 1) // args.batch_size}")

    # ---- SEARCH STRATEGY ----
    print("Initializing motif search agent...")
    if args.search_strategy == "mcts":
        agent = MCTSSearchAgent(
            min_pattern_size=args.min_pattern_size,
            max_pattern_size=args.max_pattern_size,
            model=model,
            dataset=graphs,
            embs=embs,
            node_anchored=args.node_anchored,
            out_batch_size=args.out_batch_size,
            n_workers=args.n_workers if hasattr(args, "n_workers") else 4
        )
    else:
        agent = GreedySearchAgent(
            min_pattern_size=args.min_pattern_size,
            max_pattern_size=args.max_pattern_size,
            model=model,
            dataset=graphs,
            embs=embs,
            node_anchored=args.node_anchored,
            model_type=args.method_type,
            out_batch_size=args.out_batch_size,
            n_workers=args.n_workers if hasattr(args, "n_workers") else 4
        )

    # ---- MOTIF SEARCH WITH METRICS ----
    print("Running motif search...")
    start_time = time.time()
    process = psutil.Process(os.getpid())

    out_graphs = agent.run_search(args.n_trials)

    duration = time.time() - start_time
    memory_used_mb = process.memory_info().rss / (1024 ** 2)  # MB
    num_motifs = len(out_graphs)

    # ---- TASK 3 ADDITIONAL INFO ----
    motif_size_counts = defaultdict(int)
    motif_degree_info = []
    for g in out_graphs:
        size = len(g)
        motif_size_counts[size] += 1
        degrees = [d for _, d in g.degree()]
        motif_degree_info.append({
            "size": size,
            "avg_degree": sum(degrees)/len(degrees),
            "max_degree": max(degrees),
            "min_degree": min(degrees)
        })

    metrics = {
        "runtime_sec": duration,
        "memory_mb": memory_used_mb,
        "num_motifs": num_motifs,
        "motif_size_counts": dict(motif_size_counts),
        "motif_degree_info": motif_degree_info,
        "n_trials": args.n_trials,
        "search_strategy": args.search_strategy,
        "dataset": args.dataset_path
    }

    # ---- SAVE METRICS ----
    metrics_path = "results/metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    # ---- SAVE MOTIFS ----
    os.makedirs("results", exist_ok=True)
    with open(args.out_path, "wb") as f:
        pickle.dump(out_graphs, f)
    print("Saved motifs to:", args.out_path)
    print("Total motifs found:", len(out_graphs))
    print(f"Peak memory used: {memory_used_mb:.2f} MB")
    print(f"Motif search completed in {duration // 60:.0f} mins {duration % 60:.0f} secs")

    # ---- VISUALIZE MOTIFS ----
    print("Saving motif figures...")
    visualize_patterns(out_graphs, node_anchored=args.node_anchored)
    print(f"Motif figures saved in results/figures")


# -----------------------------
# MAIN
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="SPMiner Cross-Domain Evaluation")
    parse_encoder(parser)
    parse_decoder(parser)
    args = parser.parse_args()

    if not hasattr(args, "dataset_path") or not args.dataset_path:
        raise ValueError("Please provide --dataset_path pointing to your .pkl dataset")

    dataset = load_custom_dataset(args.dataset_path)

    os.makedirs("results", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)

    pattern_growth(dataset, args)


if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()
