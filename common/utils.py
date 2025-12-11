import warnings
import random
import torch
import networkx as nx
import numpy as np
from collections import defaultdict, Counter
from scipy import stats
from tqdm import tqdm
from deepsnap.graph import Graph as DSGraph
from deepsnap.batch import Batch
from common import feature_preprocess

def sample_neigh(graphs, size, graph_type="undirected"):
    """
    Sample a neighborhood of a given size from a list of NetworkX graphs.
    
    Args:
        graphs: list of NetworkX graphs
        size: number of nodes in the neighborhood
        graph_type: 'undirected' or 'directed'
    
    Returns:
        (graph, neigh_nodes): NetworkX graph and list of sampled node IDs
    """
    ps = np.array([len(g) for g in graphs], dtype=float)
    ps /= np.sum(ps)
    dist = stats.rv_discrete(values=(np.arange(len(graphs)), ps))
    
    while True:
        idx = dist.rvs()
        graph = graphs[idx]
        start_node = random.choice(list(graph.nodes))
        neigh = [start_node]
        visited = set([start_node])
        if graph_type == "undirected":
            frontier = list(set(graph.neighbors(start_node)) - set(neigh))
        else:  # directed
            frontier = list(set(graph.successors(start_node)) - set(neigh))
        
        while len(neigh) < size and frontier:
            new_node = random.choice(frontier)
            neigh.append(new_node)
            visited.add(new_node)
            if graph_type == "undirected":
                frontier += list(graph.neighbors(new_node))
            else:
                frontier += list(graph.successors(new_node))
            frontier = [x for x in frontier if x not in visited]
        
        if len(neigh) == size:
            return graph, neigh
# -----------------------------
# Device utilities
# -----------------------------
_device_cache = None
def get_device():
    global _device_cache
    if _device_cache is None:
        _device_cache = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    return _device_cache

def clear_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
def get_memory_usage():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**2
    return 0


# -----------------------------
# Graph standardization
# -----------------------------
def standardize_graph(graph: nx.Graph, anchor: int = None) -> nx.Graph:
    """Ensure NetworkX graph has proper node and edge attributes for DeepSnap."""
    g = nx.Graph() if not isinstance(graph, nx.DiGraph) else nx.DiGraph()
    g.add_nodes_from(graph.nodes())
    g.add_edges_from(graph.edges())

    # Edge attributes
    for u, v in g.edges():
        edge_data = g.edges[u, v]
        bad_keys = [k for k in list(edge_data.keys()) if not isinstance(k, str) or k.strip() == "" or isinstance(edge_data[k], dict)]
        for k in bad_keys:
            del edge_data[k]
        edge_data['weight'] = float(edge_data.get('weight', 1.0))
        if 'type' in edge_data:
            edge_data['type_str'] = str(edge_data['type'])
            edge_data['type'] = float(hash(str(edge_data['type'])) % 1000)

    # Node attributes
    for node in g.nodes():
        node_data = g.nodes[node]
        node_data['node_feature'] = torch.tensor([float(node == anchor)]) if anchor is not None else node_data.get('node_feature', torch.tensor([1.0]))
        node_data['label'] = node_data.get('label', str(node))
        node_data['id'] = node_data.get('id', str(node))

    return g


# -----------------------------
# Batch NetworkX graphs
# -----------------------------
def batch_nx_graphs(graphs, anchors=None):
    """
    Convert a list of NetworkX graphs to a DeepSnap Batch with proper node features.
    Anchors are used if node_anchored patterns are needed.
    """
    augmenter = feature_preprocess.FeatureAugment()
    processed_graphs = []

    for i, graph in enumerate(graphs):
        anchor = anchors[i] if anchors else None
        try:
            std_graph = standardize_graph(graph, anchor)
            ds_graph = DSGraph(std_graph)
            processed_graphs.append(ds_graph)
        except Exception as e:
            print(f"[Warning] Graph {i} conversion failed: {e}")
            minimal_graph = nx.Graph()
            minimal_graph.add_nodes_from(graph.nodes())
            minimal_graph.add_edges_from(graph.edges())
            for n in minimal_graph.nodes():
                minimal_graph.nodes[n]['node_feature'] = torch.tensor([1.0])
            processed_graphs.append(DSGraph(minimal_graph))

    batch = Batch.from_data_list(processed_graphs)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unknown type of key*')
        batch = augmenter.augment(batch)
    return batch.to(get_device())


# -----------------------------
# WL hash for patterns
# -----------------------------
_cached_masks = None
def vec_hash(v):
    global _cached_masks
    if _cached_masks is None:
        random.seed(2019)
        _cached_masks = [random.getrandbits(32) for _ in range(len(v))]
    return [hash(v[i]) ^ _cached_masks[i] for i in range(len(v))]

def wl_hash(g, dim=64, node_anchored=False):
    g = nx.convert_node_labels_to_integers(g)
    vecs = np.zeros((len(g), dim), dtype=int)
    if node_anchored:
        for v in g.nodes:
            if g.nodes[v].get("anchor", 0) == 1:
                vecs[v] = 1
                break
    for i in range(len(g)):
        newvecs = np.zeros((len(g), dim), dtype=int)
        for n in g.nodes:
            newvecs[n] = vec_hash(np.sum(vecs[list(g.neighbors(n)) + [n]], axis=0))
        vecs = newvecs
    return tuple(np.sum(vecs, axis=0))
