# Cross-Domain Evaluation of SPMiner

## Project Overview
This project evaluates the **SPMiner motif mining pipeline** on a cross-domain social network dataset from the Stanford SNAP collection. The goal is to identify structurally and socially meaningful motifs, analyze their characteristics, and provide actionable insights for future improvements of SPMiner.

**Objective:**
1. Prepare a dataset compatible with SPMiner (.pkl format).  
2. Run SPMiner with a pre-trained model to discover motifs.  
3. Analyze and interpret motifs in social terms.  
4. Evaluate SPMiner’s performance and propose enhancements.

---

## Dataset Information
**Selected Dataset:** Facebook Social Circles  
**Category:** Collaboration / Social Networks  
**Source:** [Stanford SNAP Social Networks](https://snap.stanford.edu/data/#socnets)  

**Dataset Preprocessing:**
- Converted to `.pkl` format compatible with SPMiner.  
- Node labels relabeled consecutively.  
- Graph is undirected and unweighted.  

**Basic Dataset Statistics:**
- Number of nodes: *4039*  
- Number of edges: *234*  
- Graph type: Undirected  
- Number of graphs processed: 1  

---

## Setup Instructions
**Environment:** Python 3.10+ recommended.

```bash
# Create and activate virtual environment
python -m venv env
source env/bin/activate  # Linux/Mac
env\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

project/
.
├── common
│   ├── combined_syn.py
│   ├── data.py
│   ├── feature_preprocess.py
│   ├── models.py
│   └── utils.py
├── data
│   ├── metadata/
│   ├── processed/
│   └── raw
├── environment.yml
├── pre-trained_models
│   └── spminer_social_model.pt
├── README.md
├── reports
│   ├── insights.md
├── requirements.txt
├── results
│   ├── figures
│   ├── metrics.json
│   ├── motifs/
│   ├── motif_summary.json
│   └── out-patterns.p
├── run_spminer.py
├── scripts
│   ├── count_motifs.py
│   ├── get_pretrained_model.py
│   ├── preprocessing.py
│   └── utils.py
├── subgraph_matching
│   ├── alignment.py
│   ├── config.py
│   ├── hyp_search.py
├── subgraph_mining
│   ├── config.py
│   ├── decoder.py
│   ├── greedy_worker.py
│   └── search_agents.py
├── venv
└── view_motifs.py


Running SPMiner

Run the motif mining pipeline using:

python src/main.py \
    --dataset_path data/processed/processed_facebook_nx.pkl \
    --model_path pretrained_model/spminer_model.pt \
    --search_strategy greedy \
    --n_trials 100 \
    --min_pattern_size 5 \
    --max_pattern_size 10 \
    --node_anchored True \
    --hidden_dim 128 \
    --out_path results/out-patterns.p


Outputs:

        results/out-patterns.p – Pickle file containing discovered motifs

        results/metrics.json – Performance metrics (runtime, memory, motif statistics)

        results/figures/ – Visualizations of motifs

        Results Summary

        Performance Metrics:

        Metric	Value
        Runtime (seconds)	502.35
        Peak memory usage (MB)	1259.62
        Number of motifs found	57
        Motif size distribution	5→7, 6→10, 7→10, 8→10, 9→10, 10→10

Motif Figures:
All motif figures are saved in results/figures/. Include these in your report:

        Figure 1: Example motif (size 5 – tight-knit friend circle)

        Figure 2: Example motif (size 8 – community hub)

        Figure 3: Example motif (size 10 – dense influencer network)

Motif Analysis & Social Interpretation

        Key Insights:

        Small motifs (5–6 nodes): Represent close friend circles, dense micro-communities.

        Medium motifs (7–8 nodes): Represent active subgroups connecting multiple friend circles.

        Large motifs (9–10 nodes): Represent central hubs or influential users bridging communities.

Observations:

        SPMiner accurately captures micro (tight-knit) and macro (hub) social structures.

        Dense motifs often correspond to influential or highly connected individuals.

        Sparse motifs indicate peripheral nodes or less active participants.

        Social Meaningfulness of Motifs:

        Motifs with higher average degree or more edges often correspond to strong community cores.

        Smaller, dense motifs capture interpersonal circles, which are socially meaningful for understanding social cohesion.

        Larger motifs identify cross-community bridges or hubs, highlighting key influencers in social networks.

Actionable Insights & Recommendations

Strengths of SPMiner:

        Efficient detection of both small and large motifs.

        Captures both local and global structural patterns.

        Acceptable runtime and memory usage for medium-sized networks.

Limitations:

        Sparse motifs may be underrepresented.

        Purely structural; ignores node attributes or textual interactions.

        Limited ability to interpret semantic social relationships.

Proposed Enhancements for Social Networks:

        Incorporate Node Metadata and Text Features: Combine graph structure with user attributes or textual interactions to detect more socially relevant motifs.

        Weighted Graph Analysis: Include edge weights for interaction intensity.

        Community-aware Motif Mining: Preprocess with community detection to focus motif search on meaningful communities.

        Cross-network Comparisons: Identify motifs that are significant across multiple social networks.

References

Stanford SNAP Datasets: https://snap.stanford.edu/data/#socnets

SPMiner: Subgraph Pattern Mining for Networks (pre-trained model)

Prepared by: [Your Henok Yoseph]
Project: Cross-Domain Evaluation of SPMiner