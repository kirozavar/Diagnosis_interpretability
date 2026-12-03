# The 1B clause error comparison

Frozen panel: archived original zero-shot C clause notes, queried for the second
duration only, 16 per language. The first-duration query is NOT part of the panel.
Correct is archived unrestricted greedy exact amount + unit. No current
forward/intervention label can change this panel. EN and BG are separate tables;
parallel frame variants are not new independent clinical notes.

`extract.py` reproduces the archived name-order counterfactual for all four
balanced variants in each of four frames. The recipient is always a second-slot
query; its exact drug string remains the requested drug in the name-order-swapped
donor, so the donor's correct slot is the first. The primary metric is the
recipient minus patched target-minus-rival raw L17H2 pre-softmax key score.
The original L17H2 answer Q is held fixed and the candidate keys are captured at
their actual rotary positions. The only patch is the pre-output-projection
L16H3 vector at both duration digit positions. Replacing with clean vectors
must reproduce the original key and query bit-for-bit. This scalar does not
estimate patched generation accuracy or isolate how individual name tokens
contribute to the writer. Different drug order changes both name mentions in the
donor. Writer name-span attention mass and weighted value-write cosine/norm are
descriptive case features at the focal first digit, not feature identities.
The restricted digit margin scores only the two observed 4/7 candidates at
the answer-space prefix and does not count as an unrestricted prediction.

`compare.py` reports raw group means, single-metric rank AUC, and only mixed
within-frame strata (also stratified by digit or drug name order separately).
For the primary metric it enumerates all within-stratum frozen label exchanges
as a descriptive sensitivity index, not a random-assignment test. No classifier
is trained. Core limitation: EN has only one mixed frame and BG has two.
Leverage and direction of the mixed strata matter more than small-sample p values.

To reproduce from the archived 1B experiment source and model:

```bash
python -B name-role/errors/extract.py --threads 2
python -B name-role/errors/compare.py --joined name-role/errors/results/case_features.csv \
  --metrics fixed_q_h3_shift name_swap_key_shift native_key_margin restricted_digit_margin \
  first_key_h3_shift second_key_h3_shift owner_mass rival_mass owner_minus_rival_mass \
  owner_write_norm rival_write_norm owner_rival_write_cos \
  --out name-role/errors/results/comparison.json
```

Frozen paired labels (both correct / first only / second only / neither):
EN 10 / 3 / 0 / 3; BG 10 / 6 / 0 / 0. Thus the split is also the
note-level both-correct partition in these exact notes. EN emitted `10 days`
instead of either 4/7 duration on all four frame-1 errors; the two other EN
errors and all six BG errors emitted the other in-note 4/7 duration.
An independent token audit confirmed 32/32 same-length recipient/name-swapped
donor pairs change tokens only inside the two note name spans, not the queried
drug, number, or wording tokens.
