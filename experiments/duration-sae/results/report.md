# Bilingual duration-deletion activation analysis

20 matched translation pairs; 12 discovery / 8 held out.

## Original duration spans

| Summary | Shared top features | Top-set Jaccard | Matched cosine | Unmatched cosine | Shuffle p |
|---|---:|---:|---:|---:|---:|
| phrase_mean | 5 | 0.333 | 0.589 | 0.439 | 0.0002 |
| phrase_max | 7 | 0.538 | 0.587 | 0.384 | 0.0002 |

**phrase_mean, top duration-span feature IDs (fraction firing)**
- BG: 599 (100%), 483 (75%), 130 (100%), 487 (100%), 77 (100%), 2624 (100%), 379 (90%), 352 (95%), 606 (100%), 431 (60%)
- EN: 483 (85%), 599 (100%), 369 (85%), 130 (100%), 1152 (65%), 265 (70%), 606 (100%), 146 (35%), 2624 (100%), 11575 (90%)

**phrase_max, top duration-span feature IDs (fraction firing)**
- BG: 483 (75%), 130 (100%), 431 (60%), 487 (100%), 81 (55%), 146 (40%), 79 (55%), 352 (95%), 599 (100%), 77 (100%)
- EN: 483 (85%), 369 (85%), 130 (100%), 81 (55%), 431 (55%), 146 (35%), 599 (100%), 79 (55%), 939 (95%), 565 (45%)

## Signed downstream deltas: original minus deletion

| Region / contrast | Matched cosine | Unmatched cosine | Difference | Shuffle p | Pairs |
|---|---:|---:|---:|---:|---:|
| suffix / all | 0.085 | 0.046 | 0.039 | 0.0002 | 20 |
| suffix / centered | 0.045 | -0.002 | 0.047 | 0.0002 | 20 |
| suffix / holdout | 0.069 | 0.040 | 0.029 | 0.0084 | 8 |
| last / all | 0.114 | 0.024 | 0.091 | 0.0002 | 20 |
| last / centered | 0.096 | -0.005 | 0.101 | 0.0002 | 20 |
| last / holdout | 0.159 | 0.066 | 0.094 | 0.0020 | 8 |

## Number form subsets (descriptive)

| Region | Form | Pairs | Matched cosine | Unmatched within form |
|---|---|---:|---:|---:|
| phrase_mean | digit | 11 | 0.638 | 0.497 |
| phrase_mean | word | 9 | 0.530 | 0.458 |
| phrase_max | digit | 11 | 0.642 | 0.464 |
| phrase_max | word | 9 | 0.519 | 0.427 |
| suffix | digit | 11 | 0.072 | 0.050 |
| suffix | word | 9 | 0.101 | 0.045 |
| last | digit | 11 | 0.121 | 0.030 |
| last | word | 9 | 0.106 | 0.020 |

## Discovery features tested on held-out cases

Each entry below is a training-ranked shared feature. Signed means are original minus deletion. Both support fractions are the share of held-out cases changing in the discovery direction.

| Region | Sign | Feature | BG / EN holdout means | BG / EN holdout support |
|---|---|---:|---:|---:|
| suffix | increase | 1249 | -1.814 / -3.951 | 12% / 12% |
| suffix | decrease | 599 | -8.971 / -19.768 | 100% / 100% |
| suffix | decrease | 642 | -4.153 / -8.232 | 62% / 88% |
| suffix | decrease | 183 | +0.197 / -2.878 | 12% / 38% |
| last | decrease | 599 | -17.520 / -25.268 | 88% / 100% |

See selected_features.csv for all shared and language-enriched discovery ranks and both splits' firing/support.

## Interpretation

- The duration phrase exists only in originals; phrase overlap is descriptive, not an original-versus-deletion comparison.
- Deletion is a causal edit of the input, not a feature-level causal intervention. Downstream deltas can also reflect position, tokenization, or grammar.
- Centered cosine subtracts each language’s average feature delta. It is an exploratory comparison, not a predictive holdout result.
- Permutation tests compare translation indexing against random case mappings. P-values are exploratory and uncorrected; features are not claimed to be monosemantic.
- Discovery is separate from held-out feature sign checks. Twenty synthetic pairs do not establish clinical generalization.
