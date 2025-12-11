import argparse
from common import utils

def parse_encoder(parser, arg_str=None):
    enc_parser = parser.add_argument_group("Encoder Options")
    
    # Model and training parameters
    enc_parser.add_argument('--conv_type', type=str, default='SAGE',
                            help='type of graph convolution')
    enc_parser.add_argument('--method_type', type=str, default='order',
                            help='type of embedding method')
    enc_parser.add_argument('--batch_size', type=int, default=32,
                            help='Training batch size')
    enc_parser.add_argument('--n_layers', type=int, default=8,
                            help='Number of graph conv layers')
    enc_parser.add_argument('--hidden_dim', type=int, default=64,
                            help='Training hidden size')
    enc_parser.add_argument('--skip', type=str, default='learnable',
                            help='"all" or "last" skip connections')
    enc_parser.add_argument('--dropout', type=float, default=0.0,
                            help='Dropout rate')
    enc_parser.add_argument('--n_batches', type=int, default=10000,
                            help='Number of training minibatches')
    enc_parser.add_argument('--margin', type=float, default=0.1,
                            help='margin for loss')
    
    # Dataset
    enc_parser.add_argument('--dataset', type=str, default='facebook',
                            help='Dataset name')
    enc_parser.add_argument('--dataset_path', type=str,
                            default="data/processed/processed_facebook.pkl",
                            help='Path to dataset .pkl file')
    enc_parser.add_argument('--test_set', type=str, default='',
                            help='test set filename')
    enc_parser.add_argument('--val_size', type=int, default=128,
                            help='validation set size')
    
    # Model checkpoint
    enc_parser.add_argument('--model_path', type=str,
                            default="pre-trained_models/spminer_social_model.pt",
                            help='path to save/load model')
    
    # Optimization
    enc_parser.add_argument('--opt_scheduler', type=str, default='none',
                            help='scheduler name')
    enc_parser.add_argument('--node_anchored', action="store_true",
                            help='whether to use node anchoring in training')
    enc_parser.add_argument('--n_workers', type=int, default=4)
    enc_parser.add_argument('--tag', type=str, default='',
                            help='tag to identify the run')
    enc_parser.add_argument("--graph_pkl_path", type=str, default=None,
                            help="Path to the .pkl file containing the graph for training")

    # Testing flag
    enc_parser.add_argument('--test', action="store_true",
                            help='run in test mode')

    # Set parser defaults
    enc_parser.set_defaults(
        conv_type='SAGE',
        method_type='order',
        n_layers=8,
        batch_size=32,
        hidden_dim=64,
        skip='learnable',
        dropout=0.0,
        n_batches=10000,
        opt='adam',
        opt_scheduler='none',
        opt_restart=100,
        weight_decay=0.0,
        lr=1e-4,
        margin=0.1,
        test_set='',
        eval_interval=1000,
        n_workers=4,
        model_path="pre-trained_models/spminer_social_model.pt",
        tag='facebook_run',
        val_size=128,
        node_anchored=True
    )
