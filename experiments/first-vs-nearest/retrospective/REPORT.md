# Retrospective per-note comparison

Primary x: L10H3 mass on the first duration's owner minus mass on the distractor, summed over drug-name subwords. In A the distractor is future-masked; its zero mass does not measure discrimination. In C both names are visible and the distractor is closer.
Primary y: donorward L11H2 fixed-query score change from swapping only the focal first digit key, averaging the two fixed-question arms of each note. Secondary y swaps both digit keys. A separate sensitivity uses only the first-owner query.

## Within-condition correlations

Raw notes are descriptive. Reciprocal name-swap notes share a key contrast; pair means use one point per swap pair. Pair adjusted correlations partial out frame and digit order. The interval resamples all pair observations in a frame; leave-one-frame-out ranges assess sensitivity. Eight frames are too few for claims of a general relationship.

| Condition / language | Key measure | Note Pearson / Spearman | Pair Pearson / Spearman | Pair adjusted Pearson | Pair frame-bootstrap 95% | Leave-one-frame-out pair Pearson |
|---|---|---:|---:|---:|---:|---:|
| A_en | first_key | -0.09 / -0.12 | +0.28 / +0.36 | +0.88 | -0.38 to +0.81 | -0.02 to +0.47 |
| A_en | both_keys | -0.34 / -0.39 | -0.23 / -0.24 | +0.53 | -0.91 to +0.71 | -0.78 to +0.17 |
| A_en | first_key_focal_query | -0.21 / -0.22 | +0.51 / +0.63 | +0.88 | +0.22 to +0.92 | +0.39 to +0.73 |
| A_bg | first_key | +0.72 / +0.69 | +0.76 / +0.82 | +0.90 | +0.48 to +0.92 | +0.71 to +0.85 |
| A_bg | both_keys | +0.60 / +0.66 | +0.66 / +0.76 | +0.63 | +0.33 to +0.87 | +0.62 to +0.73 |
| A_bg | first_key_focal_query | +0.19 / +0.09 | +0.81 / +0.84 | +0.91 | +0.58 to +0.93 | +0.77 to +0.87 |
| C_en | first_key | +0.94 / +0.89 | +0.97 / +0.98 | +0.85 | +0.92 to +1.00 | +0.94 to +0.99 |
| C_en | both_keys | +0.79 / +0.66 | +0.83 / +0.77 | +0.60 | +0.20 to +0.97 | +0.66 to +0.91 |
| C_en | first_key_focal_query | +0.70 / +0.59 | +0.98 / +0.98 | +0.88 | +0.92 to +1.00 | +0.94 to +0.98 |
| C_bg | first_key | +0.94 / +0.91 | +0.95 / +0.94 | +0.82 | +0.63 to +0.99 | +0.92 to +0.96 |
| C_bg | both_keys | +0.83 / +0.75 | +0.84 / +0.80 | +0.79 | +0.18 to +0.97 | +0.68 to +0.89 |
| C_bg | first_key_focal_query | +0.78 / +0.71 | +0.94 / +0.87 | +0.83 | +0.53 to +0.99 | +0.90 to +0.95 |

Pooling languages only after centering and rescaling each language gives pair r +0.52 in A and +0.96 in C for the first key, and +0.21 / +0.84 for the secondary two-key contrast. Frame-, digit- and order-adjusted note values and adjusted leave-one-frame checks are in summary.json. Association here is not a causal mediation estimate and can be high while the mean signal and task accuracy are near zero.

## Chance benchmark for unrestricted greedy behavior

Two independent fair draws of 4/7 per note would give 1/4 chance of getting both queries right, or 8/32 expected. The actual model outputs are deterministic, can be correlated within note and across frame variants, and require the right unit too: these exact binomial p-values are **descriptive reference values**, not calibrated inference. A fixed-first-slot predictor gets 0/32 both correct for every cell. In C the observed well-formed outputs always chose the first duration.

| Condition | Language | Both correct | Fair 8/32 | Lower tail p | Upper tail p | Exact two-sided p |
|---|---|---:|---:|---:|---:|---:|
| A | bg | 11/32 | 8/32 | 0.9196 | 0.1536 | 0.2234 |
| A | en | 5/32 | 8/32 | 0.153 | 0.9302 | 0.3066 |
| B | bg | 5/32 | 8/32 | 0.153 | 0.9302 | 0.3066 |
| B | en | 0/32 | 8/32 | 0.0001005 | 1 | 0.0001385 |
| C | bg | 0/32 | 8/32 | 0.0001005 | 1 | 0.0001385 |
| C | en | 0/32 | 8/32 | 0.0001005 | 1 | 0.0001385 |
| D | bg | 2/32 | 8/32 | 0.006708 | 0.9988 | 0.01267 |
| D | en | 4/32 | 8/32 | 0.06976 | 0.9748 | 0.1502 |

No model was rerun for this retrospective analysis.
