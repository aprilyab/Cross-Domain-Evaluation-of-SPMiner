import argparse
import os

def get_config():
    parser = argparse.ArgumentParser(description="SPMiner Configuration")

    
    # ==== BASIC PATHS ====

    parser.add_argument("--dataset_path", type=str, default="data/processed/processed_facebook.pkl",
                        help="Path to my graph dataset .pkl file.")

    parser.add_argument("--model_checkpoint", type=str, default="pre-trained_models/spminer_social_model.pt",
                        help="Path to pretrained order-embedding model.")

    parser.add_argument("--output_dir", type=str, default="results/",
                        help="Directory for storing output motifs, stats, and logs.")

    # ==== DECODER OPTIONS ====

    dec_parser = parser.add_argument_group("Decoder Settings")

    dec_parser.add_argument('--sample_method', type=str,
                            help='"tree" or "radial"')

    dec_parser.add_argument('--motif_dataset', type=str,
                            help='Motif dataset name (for loading pretrained motif VAE)')

    dec_parser.add_argument('--radius', type=int,
                            help='Radius of node neighborhoods')

    dec_parser.add_argument('--subgraph_sample_size', type=int,
                            help='Number of nodes taken from each neighborhood')

    dec_parser.add_argument('--out_path', type=str,
                            help='Output candidate motifs path')

    dec_parser.add_argument('--n_clusters', type=int)
    dec_parser.add_argument('--min_pattern_size', type=int)
    dec_parser.add_argument('--max_pattern_size', type=int)
    dec_parser.add_argument('--min_neighborhood_size', type=int)
    dec_parser.add_argument('--max_neighborhood_size', type=int)

    dec_parser.add_argument('--n_neighborhoods', type=int)
    dec_parser.add_argument('--n_trials', type=int,
                            help='Number of motif search trials')

    dec_parser.add_argument('--out_batch_size', type=int,
                            help='Number of motifs to output per graph size')

    dec_parser.add_argument('--analyze', action="store_true")

    dec_parser.add_argument('--search_strategy', type=str,
                            help='"greedy" or "mcts"')

    dec_parser.add_argument('--use_whole_graphs', action="store_true",
                            help="Cluster whole graphs instead of neighborhoods")

    
    # ==== DEFAULT VALUES  ====
    dec_parser.set_defaults(
        out_path="results/out-patterns.pkl",
        n_neighborhoods=10000,
        n_trials=1000,
        decode_thresh=0.5,
        radius=3,
        subgraph_sample_size=0,
        sample_method="tree",
        skip="learnable",
        min_pattern_size=5,
        max_pattern_size=20,
        min_neighborhood_size=20,
        max_neighborhood_size=29,
        search_strategy="greedy",
        out_batch_size=10,
        node_anchored=True,
    )

    # ==== DATA LOADING DEFAULTS ====
    parser.set_defaults(
        dataset="custom",
        batch_size=1000
    )

    config = parser.parse_args()

    # ==== ENSURE OUTPUT DIRECTORY EXISTS ====
    os.makedirs(config.output_dir, exist_ok=True)

    return config
