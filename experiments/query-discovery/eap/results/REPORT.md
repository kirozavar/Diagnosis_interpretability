# Same-note query-swap EAP

128 A/C notes in English and Bulgarian; 256 reciprocal directions. Independent frame split: templates 0–3 discovery; 4–7 holdout. The Torch FP32 margins match archived ONNX; maximum clean/corrupt margin errors are 2.1e-05 and 2.1e-05.

The score is gradient at the opposite-query endpoint times clean-minus-corrupt activation. Positive predicts recovery of the original requested digit’s target-minus-rival margin. Absolute ranking uses mean absolute within-arm, within-role attributed score; signed ordering does not hide opposing effects.

## Finite baseline contrast

| Language | Condition | Directions | Clean mean margin | Corrupt mean (clean target sign) | True change to restore |
|---|---|---:|---:|---:|---:|
| en | A | 64 | +0.526 | -0.526 | +1.052 |
| en | C | 64 | +0.162 | -0.162 | +0.323 |
| bg | A | 64 | +0.403 | -0.403 | +0.805 |
| bg | C | 64 | +0.214 | -0.214 | +0.429 |

## Top answer-space head outputs

| Split | Rank by signed rescue | Head | Signed mean | Mean absolute |
|---|---:|---|---:|---:|
| discovery | 1 | L11H2 | +0.435 | 0.474 |
| discovery | 2 | L9H2 | +0.192 | 0.208 |
| discovery | 3 | L10H0 | +0.157 | 0.168 |
| discovery | 4 | L12H1 | +0.118 | 0.135 |
| discovery | 5 | L10H3 | +0.110 | 0.166 |
| discovery | 6 | L15H2 | +0.101 | 0.109 |
| holdout | 1 | L11H2 | +0.542 | 0.543 |
| holdout | 2 | L9H2 | +0.254 | 0.254 |
| holdout | 3 | L10H0 | +0.236 | 0.236 |
| holdout | 4 | L12H1 | +0.187 | 0.187 |
| holdout | 5 | L15H2 | +0.132 | 0.134 |
| holdout | 6 | L10H3 | +0.117 | 0.167 |

## Top answer-space internal edges

| Split | Rank by signed rescue | Sender → receiver | Signed mean | Mean absolute |
|---|---:|---|---:|---:|
| discovery | 1 | L10H3 → L11H2.q | +0.197 | 0.249 |
| discovery | 2 | L15H1 → L16.mlp | +0.127 | 0.134 |
| discovery | 3 | L13H3 → L17.mlp | +0.113 | 0.120 |
| discovery | 4 | L15H1 → L17.mlp | +0.110 | 0.121 |
| discovery | 5 | L11H2 → L15H2.v | +0.100 | 0.106 |
| discovery | 6 | L13H3 → L16.mlp | +0.096 | 0.102 |
| holdout | 1 | L10H3 → L11H2.q | +0.198 | 0.256 |
| holdout | 2 | L15H1 → L16.mlp | +0.159 | 0.159 |
| holdout | 3 | L15H1 → L17.mlp | +0.141 | 0.141 |
| holdout | 4 | L10MLP → L12H1.q | +0.131 | 0.131 |
| holdout | 5 | L13H3 → L17.mlp | +0.126 | 0.126 |
| holdout | 6 | L13H3 → L16.mlp | +0.124 | 0.124 |

See head_ranks.csv and edge_ranks.csv for signed negative and absolute rankings, per-group comparisons, and other aligned positions. The binary frame archive retains all tested legal edges rather than only the top ranks.

## Structural scope

Gradient at opposite-query corrupted endpoint; direction is clean minus corrupt sender write, objective fixed to clean requested digit minus rival. Each A/C bilingual frame contributes a counterbalanced paired note. GQA receiver paths have shared K/V weights but gradients separated after head use by explicit equal copies. Writer vectors are native whole-branch-RMS normalized head projections; edge scoring does not make these edge labels literal independently existing wires. Before earliest changed query token, the causal prefix cannot contain any sender differences. A zero attribution there is not evidence that the note-token route is unnecessary.

All Q, K, and V receiver lanes are head-specific, including separate paths through shared GQA K/V weights. MLP inputs and final readout are separate receivers. A residual-stream edge is evaluated at one aligned token; cross-token attention is part of the receiver derivative. Attributions are local linear approximations; independent finite patches are needed to verify magnitude or sufficiency.
