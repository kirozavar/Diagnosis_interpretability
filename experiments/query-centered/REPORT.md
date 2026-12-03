# Query-centered L9H2 steering in Gemma 3 270M

**Result:** Centering rescued a subset of competitor cases that explicitly label the courses by order. It did not rescue a single new clause-based competitor case, even at 8×. Matched uniform gains did not rescue C. This is a causal improvement in use of a query signal, not a general drug–duration binding fix.

## Intervention

For a fixed note, query each distinct drug name visible in the note, compute its unmodified L9H2 answer-space vector, and average the vectors. On the actual query replace the head output with **mean + gain × (actual − mean)**. Gains 1×, 1.5×, 2× and 3× match the prior sweep; 5× and 8× are stress tests. Gain 1× is unmodified. L12H1 is unmodified throughout. The only patch is added to the 256-dimensional head result just before the attention output projection, at the naturally emitted standalone answer space. Native downstream normalization is retained.

The name list is obtained by matching a fixed medication lexicon against the visible note text, not from duration labels or which drugs have durations. The factorial prompt includes the unqueried heparin mention, also included in this center. The no-suffix prompts have two names; the single-drug ones have one name and the centered vector is exactly zero. The lexicon is sufficient for these synthetic notes and is not a clinical medication recognizer.

The benchmark contains 320 two-drug notes, including 192 matched A/C/C′ notes with a trailing heparin mention and 128 original A/C notes without it. It also contains 48 single-drug copying controls. The 320 notes are queried for both drugs, for 688 scored prompts. Calibration used 880 distinct (unmodified) query prompts. All variants keep the note and token length fixed. All 688 actual prompts emitted the standalone space without forcing a token. The unmodified arm reproduced 688 previous generation token sequences exactly. The max cache versus uncached diagnostic two-digit logit error was 9.5e-06.

## Unrestricted greedy exact accuracy

Each two-drug cell is English/Bulgarian, each count out of 32 notes, and requires exact answers for both queries. Copying is English/Bulgarian, each out of 24. A fair independent guess between the two digits on each query would average 8/32; this is a reference, not a significance test for structured templates.

| Gain | A | C | C′ | Original A | Original C | Single-drug copying |
|---:|---:|---:|---:|---:|---:|---:|
| 1× | 4/20 | 0/2 | 1/1 | 5/11 | 0/0 | 24/24 |
| 1.5× | 5/23 | 0/2 | 0/1 | 8/12 | 0/0 | 24/24 |
| 2× | 8/23 | 0/2 | 0/1 | 11/13 | 0/0 | 24/24 |
| 3× | 10/26 | 1/2 | 1/1 | 20/16 | 2/4 | 24/24 |
| 5× | 19/30 | 4/8 | 1/1 | 25/21 | 6/9 | 24/24 |
| 8× | 23/30 | 6/13 | 4/1 | 24/25 | 11/11 | 24/24 |

## Competitor margins and first-slot bias

The margin is the requested minus rival digit logit at the common space. The second-query margin isolates the harder second-duration question. First-slot bias is half the first-query margin minus half the second-query margin. Query separation is the sum of those two target-signed margins. These are conditional indicators, not greedy accuracy.

| Cohort | Language | Gain | Second-query margin | Query separation | First-slot bias | First duration emitted to both queries |
|---|---|---:|---:|---:|---:|---:|
| factorial | EN | 1× | -0.937 | +0.342 | +1.109 | 31/32 |
| factorial | EN | 1.5× | -0.911 | +0.407 | +1.114 | 31/32 |
| factorial | EN | 2× | -0.883 | +0.467 | +1.117 | 31/32 |
| factorial | EN | 3× | -0.823 | +0.577 | +1.111 | 30/32 |
| factorial | EN | 5× | -0.693 | +0.763 | +1.075 | 27/32 |
| factorial | EN | 8× | -0.503 | +0.975 | +0.990 | 22/32 |
| factorial | BG | 1× | -0.733 | +0.415 | +0.941 | 30/32 |
| factorial | BG | 1.5× | -0.708 | +0.486 | +0.951 | 30/32 |
| factorial | BG | 2× | -0.683 | +0.556 | +0.961 | 30/32 |
| factorial | BG | 3× | -0.631 | +0.692 | +0.978 | 30/32 |
| factorial | BG | 5× | -0.531 | +0.941 | +1.002 | 24/32 |
| factorial | BG | 8× | -0.394 | +1.246 | +1.017 | 19/32 |
| original | EN | 1× | -0.909 | +0.323 | +1.071 | 32/32 |
| original | EN | 1.5× | -0.867 | +0.387 | +1.060 | 32/32 |
| original | EN | 2× | -0.822 | +0.452 | +1.048 | 32/32 |
| original | EN | 3× | -0.726 | +0.579 | +1.016 | 29/32 |
| original | EN | 5× | -0.523 | +0.823 | +0.934 | 25/32 |
| original | EN | 8× | -0.249 | +1.119 | +0.809 | 18/32 |
| original | BG | 1× | -0.818 | +0.429 | +1.032 | 32/32 |
| original | BG | 1.5× | -0.777 | +0.505 | +1.030 | 32/32 |
| original | BG | 2× | -0.737 | +0.580 | +1.027 | 32/32 |
| original | BG | 3× | -0.657 | +0.725 | +1.019 | 27/32 |
| original | BG | 5× | -0.506 | +0.985 | +0.998 | 21/32 |
| original | BG | 8× | -0.309 | +1.298 | +0.958 | 19/32 |

## Every new C success came from ordinal wording

Frames 0–3 describe a started/stopped-course relationship in clauses. Frames 4–7 use explicit sequence wording such as “course one” / “course two”. Both are C geometry, but only the latter gives an explicit slot cue. Each subgroup has 16 cases per language and cohort. Across all gains, no new clause note passed, and the two Bulgarian successes with the trailing sentence were already correct at baseline. Across the four C groups the clause second-query mean moves by +0.02 to +0.14 logits, while the ordinal mean moves by +0.66 to +1.28.

| Cohort | Language | Clause: 1× → 8× | Ordinal: 1× → 8× | Uniform 8×, all C (out of 32) |
|---|---|---:|---:|---:|
| factorial | EN | 0 → 0 | 0 → 6 | 0 |
| factorial | BG | 2 → 2 | 0 → 11 | 0 |
| original | EN | 0 → 0 | 0 → 11 | 0 |
| original | BG | 0 → 0 | 0 → 11 | 0 |

Matched uniform 5× and 8× had 0/32 both-query successes in every C language/cohort cell. The centered intervention thus works differently from simply scaling the whole head by a large factor. Although the pooled 8× accuracy exceeds 8/32 in three C cells, the wording-frame bootstrap intervals on these selected cells still cross 25%. The paired gain intervals are positive in all four cells; do not infer general above-chance binding from a selected template mixture.

**Interpretation:** L9H2 contains a query-dependent signal that Gemma can use when a note supplies clear course-order labels. That signal, even amplified in isolation, does not yield the correct owner in the clause-based competitor notes. This experiment separates limited inference-time recovery from the original goal of semantic binding.

Counts and generated token sequences are retained per prompt. Bootstrap intervals, computed over eight wording frames, are exploratory and are not adjusted for gain selection or multiple comparisons. The original and factorial cohorts share notes and are not independent replications.
