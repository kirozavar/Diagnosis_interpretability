# Activation analysis

256 training notes and 128 held-out notes.
Template groups are disjoint between splits. Models and normalizers do not learn from holdout rows.

## Linear probes: presence, not exact extraction

| Representation | Target | AUROC | AP | F1 | Sensitivity | Specificity | TP / FN / FP / TN |
|---|---|---:|---:|---:|---:|---:|---:|
| text_char_tfidf | dose | 0.994 | 0.994 | 0.960 | 0.938 | 0.984 | 60 / 4 / 1 / 63 |
| text_char_tfidf | duration | 1.000 | 1.000 | 0.962 | 1.000 | 0.922 | 64 / 0 / 5 / 59 |
| raw | dose | 0.684 | 0.663 | 0.706 | 0.750 | 0.625 | 48 / 16 / 24 / 40 |
| raw | duration | 0.625 | 0.641 | 0.639 | 0.844 | 0.203 | 54 / 10 / 51 / 13 |
| sparse | dose | 0.625 | 0.585 | 0.634 | 0.703 | 0.484 | 45 / 19 / 33 / 31 |
| sparse | duration | 0.618 | 0.647 | 0.659 | 0.875 | 0.219 | 56 / 8 / 50 / 14 |

Matched-case ordering compares variants of the same case that differ only in the target field's presence (ties count as half).

| Representation | Target | Matched pairs | Correct order | Mean probability change |
|---|---|---:|---:|---:|
| text_char_tfidf | dose | 64 | 1.000 | +0.153 |
| text_char_tfidf | duration | 64 | 1.000 | +0.191 |
| raw | dose | 64 | 0.984 | +0.000 |
| raw | duration | 64 | 0.844 | +0.000 |
| sparse | dose | 64 | 0.859 | +0.008 |
| sparse | duration | 64 | 0.766 | +0.004 |

## Train-only clustering, evaluated on held-out notes

| Representation | Condition ARI | Condition AMI | Drug AMI | Template AMI | Silhouette | Occupied |
|---|---:|---:|---:|---:|---:|---:|
| raw | -0.017 | -0.023 | 0.266 | 0.379 | 0.145 | 4/4 |
| sparse | -0.016 | -0.026 | 0.232 | 0.305 | 0.160 | 4/4 |

K-means uses Euclidean distance on L2-normalized note vectors. AMI is adjusted for chance. Sparse-feature enrichment is descriptive and is measured on training data only. The probes are correlational, and results on synthetic notes do not establish clinical validity.

## Holdout cluster composition

**raw**

- Cluster 0: 25 holdout notes (both: 7, dose: 6, duration: 7, none: 5).
- Cluster 1: 47 holdout notes (both: 11, dose: 13, duration: 10, none: 13).
- Cluster 2: 44 holdout notes (both: 12, dose: 10, duration: 11, none: 11).
- Cluster 3: 12 holdout notes (both: 2, dose: 3, duration: 4, none: 3).

**sparse**

- Cluster 0: 43 holdout notes (both: 13, dose: 10, duration: 10, none: 10); enriched SAE feature IDs: 289, 2177, 4561, 5248, 600.
- Cluster 1: 22 holdout notes (both: 4, dose: 6, duration: 6, none: 6); enriched SAE feature IDs: 15047, 0, 884, 1774, 1443.
- Cluster 2: 8 holdout notes (both: 2, dose: 2, duration: 2, none: 2); enriched SAE feature IDs: 0, 269, 308, 274, 8141.
- Cluster 3: 55 holdout notes (both: 13, dose: 14, duration: 14, none: 14); enriched SAE feature IDs: 509, 315, 4002, 3083, 9.
