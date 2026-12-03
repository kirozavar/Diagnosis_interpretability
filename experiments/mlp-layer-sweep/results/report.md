# Layerwise bilingual duration-deletion scan

Gemma 3 270M, Gemma Scope 2 MLP-output SAEs; 18/18 layers available.
The 12 discovery cases rank layers and features; the same eight predefined translation pairs are held out for every layer.
Held out: case-07, case-08, case-10, case-11, case-13, case-15, case-16, case-20.

## Discovery-ranked layers

Rank within each region by the discovery matched-minus-unmatched cosine among comparisons restricted to the same annotated duration unit.
Holdout columns read out the rank without reordering. The same-unit holdout uses only strata with ≥2 cases.

| Readout | Rank | Layer | Discovery same-unit gap | Holdout same-unit gap (pairs) | Holdout all-pair gap | BG→EN / EN→BG wins |
|---|---:|---:|---:|---:|---:|---|
| phrase_mean | 1 | 03 | +0.297 | +0.272 (8) | +0.242 | – |
| phrase_mean | 2 | 00 | +0.290 | +0.250 (8) | +0.213 | – |
| phrase_mean | 3 | 10 | +0.263 | +0.230 (8) | +0.190 | – |
| phrase_mean | 4 | 01 | +0.235 | +0.189 (8) | +0.168 | – |
| phrase_mean | 5 | 05 | +0.231 | +0.179 (8) | +0.165 | – |
| phrase_max | 1 | 03 | +0.308 | +0.292 (8) | +0.257 | – |
| phrase_max | 2 | 10 | +0.306 | +0.247 (8) | +0.210 | – |
| phrase_max | 3 | 00 | +0.291 | +0.250 (8) | +0.214 | – |
| phrase_max | 4 | 01 | +0.241 | +0.196 (8) | +0.175 | – |
| phrase_max | 5 | 05 | +0.240 | +0.193 (8) | +0.173 | – |
| suffix | 1 | 08 | +0.126 | +0.097 (8) | +0.094 | 7/8 · 8/8 |
| suffix | 2 | 04 | +0.118 | +0.067 (8) | +0.052 | 8/8 · 6/8 |
| suffix | 3 | 06 | +0.104 | +0.026 (8) | +0.020 | 8/8 · 7/8 |
| suffix | 4 | 07 | +0.046 | -0.000 (8) | +0.002 | 4/8 · 2/8 |
| suffix | 5 | 11 | +0.042 | +0.027 (8) | +0.026 | 5/8 · 8/8 |
| last | 1 | 02 | +0.145 | +0.062 (8) | +0.063 | 4/8 · 3/8 |
| last | 2 | 07 | +0.135 | +0.083 (8) | +0.097 | 4/8 · 7/8 |
| last | 3 | 05 | +0.132 | +0.162 (8) | +0.127 | 4/8 · 3/8 |
| last | 4 | 08 | +0.126 | -0.007 (8) | +0.021 | 4/8 · 7/8 |
| last | 5 | 09 | +0.117 | +0.078 (8) | +0.102 | 8/8 · 8/8 |
| symptom_max | 1 | 14 | +0.108 | n/a (0) | +0.183 | 1/2 · 2/2 |
| symptom_max | 2 | 05 | +0.059 | n/a (0) | +0.261 | 2/2 · 2/2 |
| symptom_max | 3 | 03 | +0.051 | n/a (0) | -0.062 | 2/2 · 1/2 |
| symptom_max | 4 | 10 | +0.049 | n/a (0) | +0.037 | 2/2 · 2/2 |
| symptom_max | 5 | 06 | +0.047 | n/a (0) | -0.038 | 2/2 · 2/2 |

## Top discovery layer per readout: held-out cosine components

| Readout | Layer | Same-unit matched | Same-unit unmatched | Exact/Monte Carlo p |
|---|---:|---:|---:|---:|
| phrase_mean | 03 | +0.672 | +0.400 | 0.0139 |
| phrase_max | 03 | +0.683 | +0.391 | 0.0139 |
| suffix | 08 | +0.114 | +0.018 | 0.0278 |
| last | 02 | +0.046 | -0.015 | 0.1389 |
| symptom_max | 14 | n/a | n/a | n/a |

## Feature screen

The tabular output identifies features by (layer, SAE feature ID). IDs are not comparable across SAEs.
Shared span features are ranked by the weaker language’s activation mean; signed edit features by the weaker language’s desired-direction discovery mean. At least half the discovery pairs in each language must fire or change in that direction.
Held-out confirmation means majority support in each language and direction-consistent means for deltas. It is not a multiple-testing-corrected significance claim.

| Readout | Selected layer | Feature | Direction | BG / EN holdout mean | BG / EN holdout support | Confirmed |
|---|---:|---:|---|---:|---:|---|
| phrase_mean | 03 | 600 | firing | +54.860 / +84.828 | 100% / 100% | yes |
| phrase_mean | 03 | 355 | firing | +33.247 / +110.760 | 38% / 75% | no |

- phrase_mean: 78 discovery-selected feature/direction entries across layers; 62 repeated the criterion on holdout.

- phrase_max: 78 discovery-selected feature/direction entries across layers; 58 repeated the criterion on holdout.

- suffix: 5 discovery-selected feature/direction entries across layers; 0 repeated the criterion on holdout.

- last: 0 discovery-selected feature/direction entries across layers; 0 repeated the criterion on holdout.

- symptom_max: 82 discovery-selected feature/direction entries across layers; 17 repeated the criterion on holdout.

## Interpretation

- Phrase summaries describe the original note only; the deleted phrase has no counterpart to compare.
- The downstream score uses original minus edited activations, not a feature-level causal intervention. Positions, tokenization, lexical overlap, grammar, and broader context can drive the effects.
- Same-unit comparison controls for annotated hour/day/week/month units, not number, drug, token shape, or symptom. Shuffle p-values are one-sided, exploratory, and uncorrected. Small permutation spaces are enumerated exactly; small same-unit strata limit resolution.
- Cross-language probe: a fixed logistic paired ranker learns from one language’s unit-L2 normalized original-minus-edited vectors on 12 source cases, then orders original versus edited over the other language’s eight independent cases. It does not measure note-level extraction, and 8/8 alone is weak after searching so many readouts.
- Different SAE bases can change measured separability across layers. The ranking does not localize a causal circuit or establish performance on real clinical text.
