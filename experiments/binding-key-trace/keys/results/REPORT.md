# Stage 2: drug-to-digit key-side tracing

Eight aligned templates per language, with fixed positions, fixed digits and fixed requested-drug tokens across each note swap. English and Bulgarian use aspirin and metformin; translated Cyrillic names each occupy three matched tokens. Both digit orders, both drug orders and both queries are included. These are 64 prompt arms in each language, not 64 independent templates.

At L11H2, donorward change means signed first-minus-second pre-softmax score shift toward the same requested drug's **new** slot in the swapped note. For K-only tests, the recipient query is directly held fixed at its original Q and only the candidate key or keys are substituted. The tapped Q·K matches the graph's direct score to within 6.68e-06.

## Matched note swap and Q/K factorization

| Condition | English mean / positive arms | Bulgarian mean / positive arms |
|---|---:|---:|
| First key only | +0.515 (64/64) | +0.266 (60/64) |
| Second key only | +0.574 (64/64) | +0.264 (64/64) |
| Both keys, recipient Q fixed | +1.089 (64/64) | +0.530 (64/64) |
| Note swap Q only, recipient keys fixed | +0.724 (64/64) | +0.486 (64/64) |
| Whole note swap, Q and K both endogenous | +1.813 | +1.016 |

## Both digit input residuals transplanted

Each row swaps the two recipient digit-position vectors with same-position donor vectors at that layer, then scores the resulting candidate keys with the original recipient Q. The clean L11 digit self-swap was exact.

| Zero-based layer | English mean | Bulgarian mean |
|---:|---:|---:|
| 0 | +0.000 (0/64) | +0.000 (0/64) |
| 1 | -0.002 (32/64) | -0.000 (30/64) |
| 2 | -0.002 (32/64) | -0.000 (27/64) |
| 3 | -0.003 (30/64) | -0.001 (29/64) |
| 4 | -0.002 (31/64) | -0.001 (31/64) |
| 5 | -0.014 (30/64) | -0.013 (33/64) |
| 6 | -0.001 (31/64) | +0.001 (32/64) |
| 7 | +0.001 (34/64) | -0.000 (32/64) |
| 8 | +0.002 (35/64) | -0.001 (30/64) |
| 9 | +0.007 (32/64) | -0.001 (32/64) |
| 10 | +0.019 (33/64) | -0.001 (34/64) |
| 11 | +1.089 (64/64) | +0.530 (64/64) |

## Upstream head-output screen and held-out replication

One head at both digit positions was transplanted at a time, before the head-combining projection. Heads are ranked separately in each language using templates 0–3, then evaluated in both languages on templates 4–7.

| Selected in | Head | Discovery mean | English holdout | Bulgarian holdout |
|---|---|---:|---:|---:|
| EN | L10H3 | +0.944 (32/32) | +0.971 (32/32) | +0.461 (32/32) |
| EN | L10H1 | +0.130 (26/32) | +0.135 (27/32) | +0.072 (24/32) |
| EN | L10H0 | +0.043 (24/32) | +0.040 (20/32) | +0.008 (17/32) |
| BG | L10H3 | +0.500 (32/32) | +0.971 (32/32) | +0.461 (32/32) |
| BG | L10H1 | +0.078 (18/32) | +0.135 (27/32) | +0.072 (24/32) |
| BG | L10H0 | +0.009 (20/32) | +0.040 (20/32) | +0.008 (17/32) |

## Source-edge test on the selected heads

Below: fixed-Q matched key-swap signal with both candidate keys recorded **after** masking the named source edges. Each comparison subtracts the blocked recipient key score from the blocked donor key score (same Q, same mask condition). Zeroed scores are checked at softmax; alternate source tokens renormalize. Prefix controls match edge count, not distance.

| Head | Language | Clean K swap | Mask own-drug→digit | Prefix control |
|---|---|---:|---:|---:|
| L10H0 | EN | +1.101 | +1.070 | +1.102 |
| L10H0 | BG | +0.508 | +0.505 | +0.508 |
| L10H1 | EN | +1.101 | +1.001 | +1.101 |
| L10H1 | BG | +0.508 | +0.459 | +0.508 |
| L10H3 | EN | +1.101 | -0.014 | +1.130 |
| L10H3 | BG | +0.508 | -0.019 | +0.530 |

These interventions probe an attention-score preference on two synthetic drug identities and repeated templates, not full-text extraction. Transplanting a head output does not by itself identify a unique source edge; blocking an edge can disrupt or reroute other information. Exact digit-token alignment does not make English and Bulgarian tokenization identical.
