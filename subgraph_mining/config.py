import argparse

def parse_decoder(parser):
    dec_parser = parser.add_argument_group("Decoder Options")
    
    # Sampling parameters
    dec_parser.add_argument('--chunk_size', type=int, default=10000,
                            help='Chunk size for processing large graphs')
    dec_parser.add_argument('--sample_method', type=str, default="tree",
                            help='"tree" or "radial" sampling method')
    dec_parser.add_argument('--radius', type=int, default=3,
                            help='radius of node neighborhoods')
    dec_parser.add_argument('--subgraph_sample_size', type=int, default=0,
                            help='number of nodes to take from each neighborhood')
    dec_parser.add_argument('--use_whole_graphs', action="store_true",
                            help="whether to cluster whole graphs or sampled node neighborhoods")
        
    # Pattern search parameters
    dec_parser.add_argument('--min_pattern_size', type=int, default=5,
                            help='minimum size of patterns to find')
    dec_parser.add_argument('--max_pattern_size', type=int, default=10,
                            help='maximum size of patterns to find')
    dec_parser.add_argument('--min_neighborhood_size', type=int, default=5,
                            help='minimum neighborhood size to consider')
    dec_parser.add_argument('--max_neighborhood_size', type=int, default=15,
                            help='maximum neighborhood size to consider')
    dec_parser.add_argument('--n_neighborhoods', type=int, default=500,
                            help='number of neighborhoods to sample')
    
    # Search strategy parameters
    dec_parser.add_argument('--search_strategy', type=str, default="greedy",
                            help='"greedy" or "mcts" search strategy')
    dec_parser.add_argument('--n_trials', type=int, default=100,
                            help='number of search trials to run')
    dec_parser.add_argument('--out_batch_size', type=int, default=10,
                            help='number of motifs to output per graph size')
    
    # Memory efficiency parameters
    dec_parser.add_argument('--memory_efficient', action='store_true',
                            help='Use memory efficient search for large graphs')
    parser.add_argument('--beam_width', type=int, default=5,
                        help='Width of beam for beam search')

    # Output and analysis
    dec_parser.add_argument('--out_path', type=str, default="results/out-patterns.p",
                            help='path to output candidate motifs')
    dec_parser.add_argument('--analyze', action="store_true",
                            help='enable analysis mode')
    dec_parser.add_argument('--motif_dataset', type=str, default="facebook",
                            help='Motif dataset to use')
    dec_parser.add_argument('--n_clusters', type=int, default=5,
                            help='number of clusters for analysis')

    # Graph type selection
    dec_parser.add_argument('--graph_type', type=str, default="undirected",
                            help='"directed" or "undirected" graph type')

    # Visualization options
    dec_parser.add_argument('--visualize_instances', action='store_true',
                            help='Generate visualizations for all pattern instances')

    # Set default values for the whole parser
    parser.set_defaults(
        dataset_path="data/processed/processed_facebook.pkl",
        model_path="pre-trained_models/spminer_social_model.pt",
        batch_size=32,
        node_anchored=True
    )
