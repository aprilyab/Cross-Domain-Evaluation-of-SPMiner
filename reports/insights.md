# Task-3: Cross-Domain Evaluation of SPMiner – Insights & Summary
**Author:** Henok Yoseph  

---

## 1. Project Overview

- **Dataset:** Facebook Social Circles (from SNAP)  
- **Source:** Stanford SNAP Social Networks  
- **Type:** Social Network  
- **Preprocessing:** Converted to SPMiner-compatible `.pkl` containing a single NetworkX graph with consecutive node labels.  

**Dataset Statistics:**

| Metric                | Value  |
|-----------------------|-------|
| Number of nodes       | 4039  |
| Number of edges       | 88234 |
| Graph type            | Undirected, unweighted |
| Number of graphs processed | 1 |

---

## 2. SPMiner Run Summary

**Parameters:**

| Parameter            | Value                              |
|---------------------|------------------------------------|
| Pretrained model    | pretrained_model/spminer_model.pt  |
| Search strategy     | Greedy                             |
| Number of trials    | 100                                |
| Min motif size      | 5                                  |
| Max motif size      | 10                                 |
| Node-anchored       | True                               |
| Hidden dimension    | 128                                |

**Performance Metrics:**

| Metric               | Value         |
|----------------------|---------------|
| Runtime (seconds)    | 502.35        |
| Peak memory usage (MB)| 1259.62      |
| Number of motifs found| 57           |

**Motif Size Distribution:**

| Motif Size | Count |
|------------|-------|
| 5          | 7     |
| 6          | 10    |
| 7          | 10    |
| 8          | 10    |
| 9          | 10    |
| 10         | 10    |

**Observation:** Most motifs fall in medium-to-large sizes (6–10), highlighting well-connected social groups.

---

## 3. Motif Insights & Social Interpretation

**Top Motifs Summary:**

| Motif ID | Nodes | Edges | Degrees | Social Interpretation |
|----------|-------|-------|---------|---------------------|
| 1–5      | 5     | 5     | [1–4]   | Small friend circles; tightly knit micro-groups |
| 6–10     | 5–6   | 4–7   | [1–4]   | Groups with hub nodes; minor community influencers |
| 28–37    | 8     | 9–11  | [1–7]   | Larger social clusters; active sub-communities |
| 38–46    | 9     | 12–15 | [1–8]   | Core community hubs; nodes connecting multiple circles |
| 47–57    | 10    | 10–17 | [1–9]   | Influencer networks; structurally important nodes |

**Key Insights:**

- **Most Socially Meaningful Motifs:**  
  - Size 5–7: friendship cliques, frequent small groups.  
  - Size 8–10: hub nodes and community bridges, critical for influence propagation.  

- **Motif Density & Centrality:**  
  - High degrees → central nodes/influencers.  
  - Sparse motifs → peripheral nodes, underrepresented.  

- **Community Alignment:**  
  Many motifs correspond to sub-communities, validating SPMiner’s detection of social structures.

---

## 4. Visualization & Interpretation

**Motif Figures:**

- **Figure 1 (Size 5):** Tight-knit friend circle.  
- **Figure 2 (Size 8):** Community hub.  
- **Figure 3 (Size 10):** Dense influencer network.  

**Graph Elements & Social Interpretation:**

| Element        | Interpretation                                   | Color Notes                                      |
|----------------|-------------------------------------------------|------------------------------------------------|
| Node (Circle)  | User, Page, or Community                        | Blue: Contextual actors                         |
| Edge (Line)    | Relationship (Friendship/Interaction)           | Red: Key influencer/target node                 |
| Red Node (64)  | Target, Key Bridge, or Anomaly                 | Critical for motif function/explanation        |

---

## 5. Actionable Insights & Recommendations

**Strengths:**

- Captures dense, connected clusters accurately.  
- Detects micro- (small cliques) and macro- (large hubs) motifs.  
- Efficient runtime (~8 min) and memory (~1.26 GB).  

**Limitations:**

- Sparse/peripheral motifs underrepresented.  
- Only structural analysis; no node attributes or semantics.  
- Cannot capture textual or behavioral features.  

**Recommendations:**

- Integrate user attributes, messages, or interaction frequency.  
- Apply community-aware motif mining.  
- Use weighted edges to reflect interaction strength.  
- Compare motifs across multiple social networks.  

**Social Motif Insights:**

- Small motifs (5–6): Friend groups; useful for recommendations or micro-community analysis.  
- Medium motifs (7–8): Active subgroups; essential for network cohesion understanding.  
- Large motifs (9–10): Central hubs/influencers; critical for identifying key information spreaders.

---

## 6. Summary

- **Motifs Identified:** 57 motifs across sizes 5–10.  
- **Network Insights:** Captured core social hubs and smaller friend groups.  
- **Future Enhancements:**  
  - Include semantic/textual features to improve social relevance.  
  - Focus on community-aware and weighted motif mining for peripheral yet important nodes.  
