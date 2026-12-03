# Activation analysis

256 training notes and 128 held-out notes.
Template groups are disjoint between splits. Models and normalizers do not learn from holdout rows.

## Linear probes: presence, not exact extraction

| Representation | Target | AUROC | AP | F1 | Sensitivity | Specificity | TP / FN / FP / TN |
|---|---|---:|---:|---:|---:|---:|---:|
| text_char_tfidf | dose | 0.994 | 0.994 | 0.960 | 0.938 | 0.984 | 60 / 4 / 1 / 63 |
| text_char_tfidf | duration | 1.000 | 1.000 | 0.962 | 1.000 | 0.922 | 64 / 0 / 5 / 59 |
| raw | dose | 0.798 | 0.812 | 0.715 | 0.688 | 0.766 | 44 / 20 / 15 / 49 |
| raw | duration | 0.878 | 0.880 | 0.598 | 0.453 | 0.938 | 29 / 35 / 4 / 60 |
| sparse | dose | 0.882 | 0.899 | 0.809 | 0.859 | 0.734 | 55 / 9 / 17 / 47 |
| sparse | duration | 0.880 | 0.883 | 0.795 | 0.938 | 0.578 | 60 / 4 / 27 / 37 |

Matched-case ordering compares variants of the same case that differ only in the target field's presence (ties count as half).

| Representation | Target | Matched pairs | Correct order | Mean probability change |
|---|---|---:|---:|---:|
| text_char_tfidf | dose | 64 | 1.000 | +0.153 |
| text_char_tfidf | duration | 64 | 1.000 | +0.191 |
| raw | dose | 64 | 1.000 | +0.001 |
| raw | duration | 64 | 1.000 | +0.000 |
| sparse | dose | 64 | 1.000 | +0.080 |
| sparse | duration | 64 | 1.000 | +0.063 |

## Train-only clustering, evaluated on held-out notes

| Representation | Condition ARI | Condition AMI | Drug AMI | Template AMI | Silhouette | Occupied |
|---|---:|---:|---:|---:|---:|---:|
| raw | -0.008 | -0.011 | 0.128 | 0.470 | 0.092 | 4/4 |
| sparse | -0.012 | -0.021 | 0.193 | 0.440 | 0.099 | 4/4 |

K-means uses Euclidean distance on L2-normalized note vectors. AMI is adjusted for chance. Sparse-feature enrichment is descriptive and is measured on training data only. The probes are correlational, and results on synthetic notes do not establish clinical validity.

## Holdout cluster composition

**raw**

- Cluster 0: 14 holdout notes (both: 2, dose: 5, duration: 2, none: 5).
- Cluster 1: 42 holdout notes (both: 9, dose: 9, duration: 13, none: 11).
- Cluster 2: 53 holdout notes (both: 16, dose: 12, duration: 14, none: 11).
- Cluster 3: 19 holdout notes (both: 5, dose: 6, duration: 3, none: 5).

**sparse**

- Cluster 0: 44 holdout notes (both: 13, dose: 10, duration: 12, none: 9); enriched SAE feature IDs: 714, 168, 220, 146, 429.
- Cluster 1: 33 holdout notes (both: 8, dose: 8, duration: 9, none: 8); enriched SAE feature IDs: 682, 87, 215, 474, 584.
- Cluster 2: 45 holdout notes (both: 9, dose: 12, duration: 10, none: 14); enriched SAE feature IDs: 682, 0, 769, 232, 213.
- Cluster 3: 6 holdout notes (both: 2, dose: 2, duration: 1, none: 1); enriched SAE feature IDs: 340, 227, 139, 18, 242.
