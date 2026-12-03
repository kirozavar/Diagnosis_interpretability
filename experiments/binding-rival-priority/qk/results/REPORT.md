# L10H3: true owner, first rival, and nearby unqueried name

Replayed 384 query prompts for 192 notes, with one result per source phase. Opposite-query Q/K and raw scores before the answer query were exactly equal, so counts below do not duplicate them.
C′ (P) has an earlier rival and later true owner before the focal digit; the unqueried name is still in the future. C″ (Q) moves the unqueried name to the nearest visible mention. A first digit has a future-masked rival, while its factual second digit sees both names.

The exact attention-mass contrast is the difference of the two names’ log-sum-exp (LSE) subword logits when both are visible. All name spans within a language have identical token counts here; per-token mean and log-mean-exp are also retained. Equal lag preserves subword spacing and changes only final RoPE phase of the observed contextual Q/K, not the underlying tokens or places where these vectors were computed.

## C′ and C″ focal digit

| Condition | Language | Readout | Owner−first rival LSE | Owner−unqueried LSE | Winners (owner / first / unqueried) |
|---|---|---|---:|---:|---:|
| C′ | English | Native causal scores | +0.706 | n/a | 32 / 0 / masked |
| C′ | English | Native raw before masking (hypothetical third) | +0.706 | +0.263 | 31 / 0 / 1 |
| C′ | English | Equal at owner's native lag (hypothetical third) | +0.114 | +0.047 | 16 / 8 / 8 |
| C′ | English | Equal at first rival's lag (hypothetical third) | -0.051 | +0.052 | 12 / 13 / 7 |
| C′ | English | Equal at visible-name midpoint (hypothetical third) | +0.048 | +0.025 | 16 / 8 / 8 |
| C′ | English | Equal at common lag 12 (hypothetical third) | -0.111 | +0.065 | 11 / 15 / 6 |
| C′ | English | Equal at common lag 20 (hypothetical third) | -0.334 | +0.314 | 6 / 26 / 0 |
| C′ | Bulgarian | Native causal scores | +0.727 | n/a | 30 / 2 / masked |
| C′ | Bulgarian | Native raw before masking (hypothetical third) | +0.727 | -0.187 | 9 / 0 / 23 |
| C′ | Bulgarian | Equal at owner's native lag (hypothetical third) | +0.045 | +0.142 | 21 / 7 / 4 |
| C′ | Bulgarian | Equal at first rival's lag (hypothetical third) | -0.184 | +0.077 | 4 / 22 / 6 |
| C′ | Bulgarian | Equal at visible-name midpoint (hypothetical third) | -0.086 | +0.066 | 12 / 13 / 7 |
| C′ | Bulgarian | Equal at common lag 12 (hypothetical third) | -0.134 | +0.015 | 10 / 16 / 6 |
| C′ | Bulgarian | Equal at common lag 20 (hypothetical third) | -0.298 | +0.117 | 2 / 28 / 2 |
| C″ | English | Native causal scores | +0.199 | -0.239 | 10 / 2 / 20 |
| C″ | English | Native raw before masking | +0.199 | -0.239 | 10 / 2 / 20 |
| C″ | English | Equal at owner's native lag | -0.185 | +0.682 | 10 / 22 / 0 |
| C″ | English | Equal at first rival's lag | -0.316 | +0.753 | 8 / 24 / 0 |
| C″ | English | Equal at closest unqueried's lag | +0.064 | +0.546 | 24 / 8 / 0 |
| C″ | English | Equal at visible-name midpoint | -0.168 | +0.670 | 11 / 21 / 0 |
| C″ | English | Equal at common lag 12 | -0.066 | +0.635 | 18 / 14 / 0 |
| C″ | English | Equal at common lag 20 | -0.258 | +0.751 | 8 / 24 / 0 |
| C″ | Bulgarian | Native causal scores | -0.062 | -0.272 | 12 / 1 / 19 |
| C″ | Bulgarian | Native raw before masking | -0.062 | -0.272 | 12 / 1 / 19 |
| C″ | Bulgarian | Equal at owner's native lag | -0.320 | +0.772 | 0 / 32 / 0 |
| C″ | Bulgarian | Equal at first rival's lag | -0.475 | +0.790 | 0 / 32 / 0 |
| C″ | Bulgarian | Equal at closest unqueried's lag | -0.040 | +0.621 | 20 / 12 / 0 |
| C″ | Bulgarian | Equal at visible-name midpoint | -0.287 | +0.776 | 0 / 32 / 0 |
| C″ | Bulgarian | Equal at common lag 12 | -0.117 | +0.623 | 10 / 22 / 0 |
| C″ | Bulgarian | Equal at common lag 20 | -0.244 | +0.726 | 4 / 28 / 0 |

### C″ counterfactual movement of one name at a time

The native and equal-lag pair contrasts identify anchor-specific changes, not a unique additive content/proximity percentage.

| Language | Move only owner to nearest unqueried lag: Δ owner−unqueried | Move only unqueried to owner lag: Δ owner−unqueried |
|---|---:|---:|
| English | +0.785 | +0.921 |
| Bulgarian | +0.893 | +1.044 |

C″'s nearest unqueried mention often wins natively, but loses to the owner on average and never ranks first at the owner lag, first-rival lag, nearest lag, or midpoint after all three share that anchor. Matching at the nearest lag can still let the **owner**, not the earlier rival, win often. Owners and earlier rivals therefore should not be folded into one comparison.

## A control: factual second digit versus the first drug

| Language | Readout | Owner−earlier-rival signed LSE | Owner wins |
|---|---|---:|---:|
| English | Native causal scores | +1.664 | 32/32 |
| English | Equal at owner's native lag | +0.537 | 32/32 |
| English | Equal at first rival's lag | +0.246 | 25/32 |
| English | Equal at visible-name midpoint | +0.489 | 31/32 |
| Bulgarian | Native causal scores | +1.597 | 32/32 |
| Bulgarian | Equal at owner's native lag | +0.407 | 32/32 |
| Bulgarian | Equal at first rival's lag | +0.091 | 24/32 |
| Bulgarian | Equal at visible-name midpoint | +0.335 | 28/32 |

At A's first digit, the rival receives zero native attention. Its hypothetical common-offset contrast does not measure native selection. At A's second digit, the owner (second drug) and earlier rival are visible in every note, so the positive equal-lag contrast is a legitimate factual-role control, with the move still an offline phase calculation.

## Numerical audit and interpretation

Manual relative scores reproduce ONNX raw scores to 2.86e-06 max absolute error. Rotary and score scaling reconstruct bitwise. RMS normalization and independent trigonometric phase checks are within 4e−5.
Native replay matches 640 archived name attention masses with max absolute error 0.

This factors the **final rotary geometry** out of the selected head’s scoring, not all positional/contextual information from the preceding model. A positive or winning attention score is not downstream value transport or successful duration extraction.
