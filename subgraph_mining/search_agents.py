import os
import time
import random
import copy
import torch
import torch.multiprocessing as mp
import networkx as nx
from collections import defaultdict
from tqdm import tqdm

from common import utils
from subgraph_mining.greedy_worker import run_greedy_trial, init_greedy_worker


# ============================================================
# Base Search Agent
# ============================================================
class SearchAgent:
    def __init__(self, min_pattern_size, max_pattern_size, model, dataset,
                 embs, node_anchored=False, analyze=False, model_type="order",
                 out_batch_size=20):
        self.min_pattern_size = min_pattern_size
        self.max_pattern_size = max_pattern_size
        self.model = model
        self.dataset = dataset
        self.embs = embs
        self.node_anchored = node_anchored
        self.analyze = analyze
        self.model_type = model_type
        self.out_batch_size = out_batch_size

    def run_search(self, n_trials=100):
        raise NotImplementedError


# ============================================================
# Greedy Pattern-Growth Search Agent
# ============================================================
class GreedySearchAgent(SearchAgent):
    def __init__(self, min_pattern_size, max_pattern_size, model, dataset,
                 embs, node_anchored=False, analyze=False, rank_method="counts",
                 model_type="order", out_batch_size=20, n_workers=4):
        super().__init__(min_pattern_size, max_pattern_size, model, dataset,
                         embs, node_anchored=node_anchored, analyze=analyze,
                         model_type=model_type, out_batch_size=out_batch_size)

        self.rank_method = rank_method
        self.n_workers = n_workers
        self.cand_patterns = defaultdict(list)
        self.counts = defaultdict(lambda: defaultdict(list))


    # --------------------------------------------------------
    # Correct worker-safe run_search
    # --------------------------------------------------------
    def run_search(self, n_trials=100):
        """
        Multiprocessing-safe run_search for GreedySearchAgent.

        Strategy:
        - Prefer mp.get_context("fork") so children inherit loaded model/tensors without pickling.
        - If "fork" is unavailable, create a CPU-detached copy of the model (requires pickling)
            and pass detached CPU embeddings to workers.
        - If multiprocessing fails or n_workers == 1, run single-process loop (debug mode).
        """

        # --- clamp n_workers ---
        try:
            max_cpus = mp.cpu_count()
        except Exception:
            max_cpus = 1
        n_workers = max(1, min(self.n_workers, max_cpus))

        # --- prepare safe embeddings (detached CPU tensors) ---
        safe_embs = []
        for emb in self.embs:
            try:
                # if it's a tensor, detach & cpu
                safe_embs.append(emb.detach().cpu())
            except Exception:
                # not a tensor or already safe
                safe_embs.append(emb)

        # --- attempt to get a 'fork' context ---
        use_fork = False
        try:
            ctx = mp.get_context("fork")
            use_fork = True
        except Exception:
            # fork not available (e.g., macOS default Python build or Windows)
            ctx = mp.get_context()  # default context (spawn on many platforms)
            use_fork = False

        # If fork is not available we need to ensure the model is pickle-safe:
        model_for_workers = None
        if not use_fork:
            # create a CPU copy with grads disabled so it can be pickled safely
            try:
                import copy
                model_for_workers = copy.deepcopy(self.model)
                model_for_workers.cpu()
                model_for_workers.eval()
                for p in model_for_workers.parameters():
                    p.requires_grad_(False)
            except Exception as e:
                # fallback: try to move original model to cpu and disable grads (may still cause pickling issues)
                model_for_workers = self.model
                try:
                    model_for_workers.cpu()
                    model_for_workers.eval()
                    for p in model_for_workers.parameters():
                        p.requires_grad_(False)
                except Exception:
                    pass

        # When using fork we can pass the original model (children inherit it), otherwise use the CPU copy.
        model_arg = self.model if use_fork else model_for_workers

        init_args = (model_arg, self.dataset, safe_embs, self)

        results = []
        try:
            if n_workers > 1 and use_fork:
                # use fork Pool (copy-on-write; model/embs already loaded in parent)
                print(f"Using fork-based multiprocessing with {n_workers} workers")
                with ctx.Pool(processes=n_workers, initializer=init_greedy_worker, initargs=init_args) as pool:
                    results = list(tqdm(pool.imap_unordered(run_greedy_trial, range(n_trials)),
                                        total=n_trials, desc="Greedy Trials"))
            elif n_workers > 1 and not use_fork:
                # spawn-based multiprocessing; we must pickle safe model & safe emb tensors
                print(f"Using spawn-based multiprocessing with {n_workers} workers (model pickled to workers)")
                with ctx.Pool(processes=n_workers, initializer=init_greedy_worker, initargs=init_args) as pool:
                    results = list(tqdm(pool.imap_unordered(run_greedy_trial, range(n_trials)),
                                        total=n_trials, desc="Greedy Trials"))
            else:
                # Single-process fallback (debug)
                print("Running greedy trials in single-process mode (n_workers <= 1)")
                init_greedy_worker(*init_args)
                results = [run_greedy_trial(i) for i in tqdm(range(n_trials), desc="Greedy Trials (single)")]
        except KeyboardInterrupt:
            print("Interrupted by user, terminating workers...")
            try:
                pool.terminate()
            except Exception:
                pass
            raise
        except Exception as e:
            # Try a safe single-process fallback if multiprocessing fails
            print(f"Multiprocessing failed with error: {e!r}")
            print("Falling back to single-process execution.")
            init_greedy_worker(*init_args)
            results = [run_greedy_trial(i) for i in tqdm(range(n_trials), desc="Greedy Trials (fallback single)")]

        # --- aggregate results ---
        for trial_patterns, trial_counts in results:
            for size, scored_patterns in trial_patterns.items():
                self.cand_patterns[size].extend(scored_patterns)
            for size, hashed_patterns in trial_counts.items():
                for h, graphs in hashed_patterns.items():
                    self.counts[size][h].extend(graphs)

        return self.finish_search()




    # --------------------------------------------------------
    def finish_search(self):
        cand_patterns_uniq = []

        for size in range(self.min_pattern_size, self.max_pattern_size + 1):

            sorted_counts = sorted(
                self.counts[size].items(),
                key=lambda x: len(x[1]),
                reverse=True
            )

            for _, neighs in sorted_counts[:self.out_batch_size]:
                cand_patterns_uniq.append(random.choice(neighs))

        return cand_patterns_uniq


# ============================================================
# MCTS Agent (unchanged)
# ============================================================
class MCTSSearchAgent(SearchAgent):
    def __init__(self, min_pattern_size, max_pattern_size, model, dataset,
                 embs, node_anchored=False, analyze=False, model_type="order",
                 out_batch_size=20, n_simulations=50, c_param=1.4):

        super().__init__(min_pattern_size, max_pattern_size, model, dataset,
                         embs, node_anchored=node_anchored, analyze=analyze,
                         model_type=model_type, out_batch_size=out_batch_size)

        self.n_simulations = n_simulations
        self.c_param = c_param
        self.cand_patterns = defaultdict(list)

    def run_search(self, n_trials=100):

        for _ in tqdm(range(n_trials), desc="MCTS Trials"):
            g = random.choice(self.dataset)
            start = random.choice(list(g.nodes))
            sg = self._mcts_single_trial(g, start)

            if sg is not None:
                self.cand_patterns[len(sg)].append(sg)

        return self.finish_search()

    def _mcts_single_trial(self, graph, start_node):

        pattern = [start_node]
        visited = {start_node}
        frontier = list(set(graph.neighbors(start_node)) - visited)

        while len(pattern) < self.max_pattern_size and frontier:

            scores = []
            for node in frontier:
                nodeset = pattern + [node]
                sg = graph.subgraph(nodeset)

                with torch.no_grad():
                    emb = self.model.emb_model(utils.batch_nx_graphs([sg]))
                    score = sum(
                        torch.sum(self.model.predict((emb, e.to(utils.get_device())))).item()
                        for e in self.embs
                    )
                scores.append(score)

            best_idx = scores.index(min(scores))
            next_node = frontier[best_idx]

            pattern.append(next_node)
            visited.add(next_node)
            frontier = list((set(frontier) | set(graph.neighbors(next_node))) - visited)

        if len(pattern) >= self.min_pattern_size:
            sg = graph.subgraph(pattern).copy()
            sg.remove_edges_from(nx.selfloop_edges(sg))
            return sg

        return None
