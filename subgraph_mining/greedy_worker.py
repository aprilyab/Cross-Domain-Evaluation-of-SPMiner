import os
import time
import random
import torch
import networkx as nx
import numpy as np
from collections import defaultdict
from scipy import stats

from common import utils
from common import models  # Make sure your models are importable here

# -----------------------------
# Global worker state
# -----------------------------
worker_model = None
worker_graphs = None
worker_embs = None
worker_agent_args = None

# -----------------------------
# Device helper
# -----------------------------
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Worker initializer
# -----------------------------
def init_greedy_worker(model, graphs, embs, agent_args):
    global worker_model, worker_graphs, worker_embs, worker_agent_args

    print(f"[{time.strftime('%H:%M:%S')}] Worker PID {os.getpid()} initializing...", flush=True)

    worker_model = model          # already safe (detached)
    worker_graphs = graphs
    worker_embs = embs
    worker_agent_args = agent_args
    worker_model.eval()

    print(f"[{time.strftime('%H:%M:%S')}] Worker PID {os.getpid()} initialization complete.", flush=True)


# -----------------------------
# WL hash helper
# -----------------------------
def wl_hash(graph, node_anchored=False):
    node_labels = [str(graph.nodes[n].get("anchor", 0)) for n in graph.nodes] if node_anchored else [str(n) for n in graph.nodes]
    return hash("".join(node_labels) + str(len(graph.edges)))

# -----------------------------
# Single greedy trial
# -----------------------------
def run_greedy_trial(trial_idx):
    global worker_model, worker_graphs, worker_embs, worker_agent_args

    random.seed(int.from_bytes(os.urandom(4), 'little') + trial_idx)
    np.random.seed(int.from_bytes(os.urandom(4), 'little') + trial_idx)

    ps = np.array([len(g) for g in worker_graphs], dtype=np.float32)
    ps /= np.sum(ps)
    graph_dist = stats.rv_discrete(values=(np.arange(len(worker_graphs)), ps))

    graph_idx = graph_dist.rvs()
    graph = worker_graphs[graph_idx]
    start_node = random.choice(list(graph.nodes))

    neigh = [start_node]
    frontier = list(set(graph.neighbors(start_node)) - set(neigh))
    visited = {start_node}

    trial_patterns = defaultdict(list)
    trial_counts = defaultdict(lambda: defaultdict(list))

    while len(neigh) < worker_agent_args.max_pattern_size and frontier:
        cand_neighs = [graph.subgraph(neigh + [n]) for n in frontier]
        anchors = [neigh[0]] * len(cand_neighs) if worker_agent_args.node_anchored else None

        with torch.no_grad():
            batch = utils.batch_nx_graphs(cand_neighs, anchors=anchors).to(get_device())
            cand_embs = worker_model.emb_model(batch)

        best_score = float("inf")
        best_node = None

        for cand_node, cand_emb in zip(frontier, cand_embs):
            score = 0
            for emb_batch in worker_embs:
                emb_batch = emb_batch.to(get_device())
                pred = worker_model.predict((emb_batch, cand_emb))
                score += torch.sum(pred).item()
            if score < best_score:
                best_score = score
                best_node = cand_node

        if best_node is None:
            break

        # Update frontier and visited
        frontier = list(((set(frontier) | set(graph.neighbors(best_node))) - visited) - {best_node})
        visited.add(best_node)
        neigh.append(best_node)

        if len(neigh) >= worker_agent_args.min_pattern_size:
            neigh_g = graph.subgraph(neigh).copy()
            neigh_g.remove_edges_from(nx.selfloop_edges(neigh_g))
            for v in neigh_g.nodes:
                neigh_g.nodes[v]["anchor"] = 1 if worker_agent_args.node_anchored and v == neigh[0] else 0

            trial_patterns[len(neigh_g)].append((best_score, neigh_g))
            trial_counts[len(neigh_g)][wl_hash(neigh_g, node_anchored=worker_agent_args.node_anchored)].append(neigh_g)

    return trial_patterns, trial_counts
