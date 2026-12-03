# Step 1: L10H3 name readout, content and final rotary phase

Frozen A and C notes in English and Bulgarian, both source digits and both output queries. Numbers below use one record per source digit per note; both queries produced the exact same pre-RoPE Q/K vectors at these earlier positions.

## Focal phase of C: the true owner is earlier/farther, the rival is closer

| Scoring rule | English mean owner–rival LSE / owner wins | Bulgarian |
|---|---:|---:|
| Native real competition | +0.289 / 23/32 | +0.213 / 24/32 |
| Same relative phase 0, all subwords collapsed | +0.374 / 28/32 | +0.421 / 32/32 |
| Equal aligned lags at owner end | +0.810 / 32/32 | +0.976 / 32/32 |
| Equal aligned lags at rival end | +0.625 / 32/32 | +0.742 / 32/32 |
| Equal aligned lags at their integer midpoint | +0.745 / 32/32 | +0.898 / 32/32 |

Name score is log-sum-exp across subword scores; with both names visible, subtracting name LSEs is exactly the log attention-mass ratio. Mean-subword alternatives are in summaries.csv. EN names are one token and BG names are three; the equalized aligned-lag arms preserve the within-name offsets. The phase-zero arm in BG instead puts all subwords at relative phase 0.

### Alternate positions for the same fixed contextual vectors

Two alternative baselines show how native final rotary geometry compresses the focal owner advantage. These are **not additive** pieces: each keeps the other name at a different reference offset.

| Language | Owner's own farther position minus hypothetical closer position | Rival's actual closer position minus hypothetical farther position |
|---|---:|---:|
| English | -0.336 | +0.520 |
| Bulgarian | -0.529 | +0.763 |

Each row contrasts the same normalized vectors, changing only the final RoPE angle. Aligning offsets restores owner preference at the two native anchor choices and their midpoint, but does not restore 32/32 at every arbitrarily close common anchor. The lag-response kernel is not a monotone rule; full curve and common-offset counts are in lag_kernel.csv.

## Native layout and ordered phases

| Condition | Source slot | Language | Mean owner end lag / rival end lag | Mass owner / rival | Native owner wins (both visible only) |
|---|---:|---|---:|---:|---:|
| A | 0 | English | 3.25 / -3.75 | 0.225 / 0.000 | n/a, rival invisible |
| A | 0 | Bulgarian | 3.00 / -7.75 | 0.218 / 0.000 | n/a, rival invisible |
| A | 1 | English | 3.25 / 10.25 | 0.291 / 0.056 | 32/32 |
| A | 1 | Bulgarian | 3.00 / 13.75 | 0.223 / 0.046 | 32/32 |
| C | 0 | English | 15.12 / 9.00 | 0.122 / 0.090 | 23/32 |
| C | 0 | Bulgarian | 23.38 / 11.12 | 0.099 / 0.077 | 24/32 |
| C | 1 | English | 18.00 / 24.12 | 0.057 / 0.055 | 17/32 |
| C | 1 | Bulgarian | 21.25 / 33.50 | 0.034 / 0.041 | 13/32 |

A focal rival is later than the digit and masked to zero probability. Its raw dot product and any hypothetical common-position scores are counterfactual, **not** a native owner-versus-rival competition.

### C phase 1 is the ownership-role reversal

The first mention is the owner in C slot 0, but it is the rival in C slot 1. Matching positions therefore does not demonstrate a phase-general owner representation:

| Language | Native owner–rival LSE / wins | Equal at owner end | Equal at rival end | Equal at midpoint |
|---|---:|---:|---:|---:|
| English | +0.022 / 17/32 | -0.425 / 4/32 | -0.516 / 1/32 | -0.484 / 1/32 |
| Bulgarian | -0.189 / 13/32 | -0.568 / 0/32 | -0.638 / 0/32 | -0.615 / 0/32 |

At equal lags, C favors the first-mentioned drug in both phases in aggregate, not always the true owner. This is compatible with a first-mention or contextual trace; the present templates do not isolate that heuristic from other earlier-mention features.

## Scope and audits

The native run exactly reproduced archived L10H3 attention masses. Recomputed rotary output and scaling were bitwise exact; independent relative-phase dot products matched real raw scores to 2.86e-06 max error. RMSNorm reconstruction and analytic trig were within 2e−5.

These are readout-level counterfactuals, not token relocations in a rerun of the model. The fixed normalized Q/K vectors remain contextual, including any positional information already encoded by previous layers. Thus equalization isolates the effect of this final RoPE phase, not a pure lexical or grammatical representation. Neither the attention score nor winner count is a behavioral extraction metric.
