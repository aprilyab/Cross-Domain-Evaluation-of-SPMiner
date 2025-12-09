import argparse
import os
import pickle
import random
import time
import logging
from pathlib import Path
from collections import defaultdict

import networkx as nx
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from deepsnap.batch import Batch
import torch.multiprocessing as mp

from common import data, models, utils, combined_syn
from subgraph_mining.config import parse_decoder
from subgraph_matching.config import parse_encoder
from subgraph_mining.search_agents import (
    GreedySearchAgent, MCTSSearchAgent, 
    MemoryEfficientMCTSAgent, MemoryEfficientGreedyAgent, 
    BeamSearchAgent
)

# Visualizer
try:
    from visualizer.visualizer import visualize_pattern_graph_ext, visualize_all_pattern_instances
    VISUALIZER_AVAILABLE = True
except ImportError:
    print("WARNING: Visualizer not available; skipping visualization")
    VISUALIZER_AVAILABLE = False
    visualize_pattern_graph_ext = None
    visualize_all_pattern_instances = None

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def ensure_directories():
    """Create required directories."""
    for d in ["plots", "plots/cluster", "results"]:
        Path(d).mkdir(parents=True, exist_ok=True)
        logger.debug(f"Ensured directory exists: {d}")


def bfs_chunk(graph, start_node, max_size):
    """BFS traversal to generate subgraph chunks."""
    visited = set([start_node])
    queue = [start_node]
    while queue and len(visited) < max_size:
        node = queue.pop(0)
        for neighbor in graph.neighbors(node):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
                if len(visited) >= max_size:
                    break
    return graph.subgraph(visited).copy()


def process_large_graph_in_chunks(graph, chunk_size=10000):
    """Split a large graph into smaller chunks for processing."""
    all_nodes = set(graph.nodes())
    chunks = []
    while all_nodes:
        start_node = next(iter(all_nodes))
        chunk = bfs_chunk(graph, start_node, chunk_size)
        chunks.append(chunk)
        all_nodes -= set(chunk.nodes())
    return chunks


def make_plant_dataset(size):
    """Generate synthetic plant graph dataset."""
    generator = combined_syn.get_generator([size])
    random.seed(3001)
    np.random.seed(14853)
    
    pattern = generator.generate(size=10)
    nx.draw(pattern, with_labels=True)
    plt.savefig("plots/cluster/plant-pattern.png")
    plt.close()
    
    graphs = []
    for _ in range(1000):
        graph = generator.generate()
        n_old = len(graph)
        graph = nx.disjoint_union(graph, pattern)
        for _ in range(2):
            u = random.randint(0, n_old - 1)
            v = random.randint(n_old, len(graph) - 1)
            graph.add_edge(u, v)
        graphs.append(graph)
    return graphs


def _process_chunk(args_tuple):
    """Helper function for multiprocessing."""
    chunk_dataset, task, args, chunk_index, total_chunks = args_tuple
    start_time = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] Worker {os.getpid()} started chunk {chunk_index+1}/{total_chunks}", flush=True)
    
    try:
        result = None
        while result is None:
            result = pattern_growth([chunk_dataset], task, args)
        print(f"[{time.strftime('%H:%M:%S')}] Finished chunk {chunk_index+1}/{total_chunks} in {int(time.time()-start_time)}s", flush=True)
        return result
    except Exception as e:
        print(f"Error in chunk {chunk_index}: {e}", flush=True)
        return []


def pattern_growth_streaming(dataset, task, args):
    """Process large datasets in chunks using multiprocessing."""
    graph = dataset[0]
    chunks = process_large_graph_in_chunks(graph, chunk_size=args.chunk_size)
    
    all_patterns = []
    total_chunks = len(chunks)
    chunk_args = [(chunk, task, args, idx, total_chunks) for idx, chunk in enumerate(chunks)]
    
    with mp.Pool(processes=args.n_workers or 4) as pool:
        results = pool.map(_process_chunk, chunk_args)
    
    for r in results:
        if r:
            all_patterns.extend(r)
    return all_patterns


def main():
    ensure_directories()
    
    parser = argparse.ArgumentParser(description="Neural Subgraph Mining Decoder")
    parse_encoder(parser)
    parse_decoder(parser)
    args = parser.parse_args()
    
    logger.info(f"Dataset: {args.dataset}, Graph type: {args.graph_type}")

    # Load dataset
    if args.dataset.endswith('.pkl'):
        with open(args.dataset, 'rb') as f:
            data = pickle.load(f)
        if isinstance(data, (nx.Graph, nx.DiGraph)):
            graph = data
        elif isinstance(data, dict):
            graph = nx.DiGraph() if args.graph_type == 'directed' else nx.Graph()
            graph.add_nodes_from(data['nodes'])
            graph.add_edges_from(data['edges'])
        else:
            raise ValueError("Unsupported dataset format")
        dataset = [graph]
        task = 'graph'
    elif args.dataset.startswith('plant-'):
        size = int(args.dataset.split("-")[-1])
        dataset = make_plant_dataset(size)
        task = 'graph'
    else:
        raise NotImplementedError(f"Dataset {args.dataset} not yet implemented")
    
    logger.info("Starting pattern mining...")
    pattern_growth(dataset, task, args)
    logger.info("Pattern mining complete!")


if __name__ == "__main__":
    main()
