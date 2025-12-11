"""
Count 3-node motifs (triangles and 2-edge paths) on the processed SPMiner pickle.
Records runtime and peak memory and saves results to `results/motifs/motifs_output.csv`.

Usage:
    python scripts/count_motifs.py --input data/processed/facebook_spminer.pkl
"""

import argparse
import os
import pickle
import time
import threading
import psutil
from math import comb

import networkx as nx


def memory_sampler(stop_event, interval, max_mem_holder):
    proc = psutil.Process()
    max_rss = 0
    while not stop_event.is_set():
        try:
            rss = proc.memory_info().rss
            if rss > max_rss:
                max_rss = rss
        except Exception:
            pass
        time.sleep(interval)
    # final read
    try:
        rss = proc.memory_info().rss
        if rss > max_rss:
            max_rss = rss
    except Exception:
        pass
    max_mem_holder.append(max_rss)


def count_motifs(graph):
    # triangles per node
    tri_dict = nx.triangles(graph)
    total_triangles = sum(tri_dict.values()) // 3

    # connected triples = sum C(deg,2) over nodes
    connected_triples = sum(comb(d, 2) for _, d in graph.degree())

    # open triples (3-node paths) = connected_triples - 3 * triangles
    open_triples = connected_triples - 3 * total_triangles

    return {
        "triangles": int(total_triangles),
        "3-node_paths": int(open_triples),
        "connected_triples": int(connected_triples),
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges()
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=os.path.join("data", "processed", "facebook_spminer.pkl"))
    p.add_argument("--output", default=os.path.join("results", "motifs", "motifs_output.csv"))
    args = p.parse_args()

    if not os.path.exists(args.input):
        print(f"Input file not found: {args.input}")
        return

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    with open(args.input, "rb") as f:
        data = pickle.load(f)

    # reconstruct graph if data is dict with adj or nodes/edges
    if isinstance(data, dict):
        if "adj" in data:
            G = nx.Graph()
            for u, nbrs in data["adj"].items():
                for v in nbrs:
                    G.add_edge(int(u), int(v))
        elif "nodes" in data and "edges" in data:
            if isinstance(data["nodes"], (list, tuple)):
                G = nx.Graph()
                G.add_nodes_from(data["nodes"])
                G.add_edges_from(data["edges"])
            else:
                raise ValueError("Unrecognized node list format in input dict")
    elif isinstance(data, (nx.Graph, nx.DiGraph)):
        G = data
    else:
        raise ValueError("Unsupported input format for motif counting")

    stop_event = threading.Event()
    max_mem_holder = []
    sampler_thread = threading.Thread(target=memory_sampler, args=(stop_event, 0.1, max_mem_holder))
    sampler_thread.start()

    start_time = time.perf_counter()
    results = count_motifs(G)
    elapsed = time.perf_counter() - start_time

    stop_event.set()
    sampler_thread.join(timeout=2)

    peak_rss = max_mem_holder[0] if max_mem_holder else psutil.Process().memory_info().rss

    # Save results
    with open(args.output, "w") as out:
        out.write("metric,value\n")
        out.write(f"nodes,{results['nodes']}\n")
        out.write(f"edges,{results['edges']}\n")
        out.write(f"triangles,{results['triangles']}\n")
        out.write(f"3-node_paths,{results['3-node_paths']}\n")
        out.write(f"connected_triples,{results['connected_triples']}\n")
        out.write(f"runtime_seconds,{elapsed:.6f}\n")
        out.write(f"peak_memory_bytes,{peak_rss}\n")

    print("Motif counting complete:")
    print(f" Nodes: {results['nodes']}")
    print(f" Edges: {results['edges']}")
    print(f" Triangles: {results['triangles']}")
    print(f" 3-node paths: {results['3-node_paths']}")
    print(f" Connected triples: {results['connected_triples']}")
    print(f" Runtime (s): {elapsed:.6f}")
    print(f" Peak memory (bytes): {peak_rss}")


if __name__ == '__main__':
    main()
