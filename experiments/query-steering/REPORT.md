# Non-oracle head gains for extracting drug duration

**Result:** Uniform gain did not produce a bilingual mechanism-based fix. Best factorial C count in either language: 2/32. The independent fair two-candidate guess reference is 8/32 both-query successes. Reported counts are on the tested templates, not an unrestricted-language chance model.

## Intervention and evaluation

Base Gemma 3 270M, FP32 ONNX, zero-based L9H2 and L12H1. For the primary sweep, multiply the selected attention head’s weighted value vector before W_O at the answer-space token. Post-attention RMSNorm is otherwise native, so it can also rescale the branch. All other heads and positions are untouched at the intervention hook. Apply the same gains to every prompt. The intervention uses neither the answer nor the true drug/digit labels. Start greedy decoding from the raw query ending at the colon; apply the gains only if the model emits a standalone answer space, and do not steer subsequent positions. A teacher-forced-space digit margin is a separate diagnostic.

640 two-drug prompts: 192 factorial notes (A, C, C′ with the same trailing heparin sentence) plus the original 128 A/C notes without the suffix, queried for each drug. English and Bulgarian each contribute 32 notes per template/cell. 48 archived copying prompts, 24 per language, are scored separately. The factorial and original versions share note frames and are not independent replications. Success on a two-drug note requires an unrestricted greedy response with correct number and unit for both queries. Baseline original correctness agrees with 256 archived labels; raw output agrees for 256 of those prompts. The shared KV-cache and full-forward diagnostic digit logits agreed within 9.5e-06.

## Full primary sweep

Each A, C, C′, or original cell is **English/Bulgarian counts, each out of 32**. Copying is **English/Bulgarian, each out of 24**. The starred setting is unmodified.

| L9H2 | L12H1 | A | C | C′ | Original A | Original C | Single-drug copying |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1* | 4/20 | 0/2 | 1/1 | 5/11 | 0/0 | 24/24 |
| 1.5 | 1 | 4/14 | 0/1 | 2/1 | 5/8 | 0/0 | 24/24 |
| 2 | 1 | 4/12 | 0/0 | 4/0 | 5/8 | 0/0 | 24/24 |
| 3 | 1 | 4/12 | 0/0 | 1/0 | 7/7 | 0/0 | 24/24 |
| 1 | 0.5 | 5/23 | 0/1 | 2/1 | 4/13 | 0/0 | 24/24 |
| 1.5 | 0.5 | 5/18 | 0/0 | 2/1 | 4/9 | 0/0 | 24/24 |
| 2 | 0.5 | 5/15 | 0/0 | 3/1 | 4/9 | 0/0 | 24/24 |
| 3 | 0.5 | 5/13 | 0/0 | 4/0 | 4/7 | 0/0 | 24/24 |
| 1 | 0 | 0/15 | 0/2 | 0/3 | 0/0 | 0/0 | 24/23 |
| 1.5 | 0 | 0/15 | 0/1 | 0/4 | 0/0 | 0/0 | 24/23 |
| 2 | 0 | 0/14 | 0/1 | 0/3 | 0/0 | 0/0 | 24/21 |
| 3 | 0 | 0/13 | 0/0 | 0/3 | 0/0 | 0/0 | 21/19 |

## Why margins are not answers

The first-slot-favoring score is (first-query target-minus-rival margin − second-query target-minus-rival margin)/2. The query-dependent separation is the sum of those two target-signed margins. Both quantities can move independently. Counterfactual output transplant in the prior experiment used the difference between queries. Multiplying an entire head also scales whatever is shared between the queries, so the two interventions need not agree.

| C cohort | Language | Gains L9/L12 | First-query margin | Second-query margin | First duration emitted to both queries |
|---|---|---:|---:|---:|---:|
| factorial | EN | 1/1 | +1.280 | -0.937 | 31/32 |
| factorial | EN | 3/1 | +1.420 | -1.029 | 32/32 |
| factorial | EN | 1/0.5 | +1.245 | -0.895 | 30/32 |
| factorial | EN | 3/0.5 | +1.311 | -0.933 | 28/32 |
| factorial | EN | 3/0 | +1.061 | -0.719 | 3/32 |
| factorial | BG | 1/1 | +1.148 | -0.733 | 30/32 |
| factorial | BG | 3/1 | +1.406 | -0.859 | 32/32 |
| factorial | BG | 1/0.5 | +1.144 | -0.698 | 31/32 |
| factorial | BG | 3/0.5 | +1.373 | -0.804 | 30/32 |
| factorial | BG | 3/0 | +1.330 | -0.734 | 24/32 |
| original | EN | 1/1 | +1.232 | -0.909 | 32/32 |
| original | EN | 3/1 | +1.286 | -0.923 | 32/32 |
| original | EN | 1/0.5 | +1.218 | -0.894 | 31/32 |
| original | EN | 3/0.5 | +1.205 | -0.865 | 25/32 |
| original | EN | 3/0 | +1.005 | -0.720 | 2/32 |
| original | BG | 1/1 | +1.246 | -0.818 | 32/32 |
| original | BG | 3/1 | +1.461 | -0.899 | 32/32 |
| original | BG | 1/0.5 | +1.267 | -0.818 | 28/32 |
| original | BG | 3/0.5 | +1.432 | -0.872 | 27/32 |
| original | BG | 3/0 | +1.368 | -0.824 | 15/32 |

The per-note paired gains, losses and eight-frame bootstrap intervals are in the analysis files. These are exploratory across this archived wording set, not adjusted for gain selection or multiple comparisons.

## Normalization sensitivity check

I repeated C and the copying controls at L9H2 gains 1/3 and L12H1 gains 1/0.5. This time I changed only the selected head’s additive residual write, using its native attention-branch RMS gain, instead of re-normalizing the scaled branch. Same decoding, no oracle.

| L9H2 | L12H1 | Factorial C (EN/BG, out of 32) | Original C (EN/BG, out of 32) | Copying (EN/BG, out of 24) |
|---:|---:|---:|---:|---:|
| 1 | 1 | 0/2 | 0/0 | 24/24 |
| 3 | 1 | 0/0 | 0/0 | 24/24 |
| 1 | 0.5 | 0/2 | 0/0 | 24/24 |
| 3 | 0.5 | 0/0 | 0/0 | 24/24 |
