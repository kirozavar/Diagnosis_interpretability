# Gemma 3 1B: bilingual duration behavior gate

**Finding:** On original C wording, zero-shot 1B recovered both queried durations in 26/32 notes in each language, including 10/16 clause notes. That improves on the 270M control, but does not transfer uniformly across prompt variants. The three fixed demonstrations improved abstention and sharply reduced most two-drug scores. No 4B model was run.

## Setup

Base (pretrained, not instruction-tuned), unquantized BF16 Gemma 3 1B from the [pinned public mirror](https://huggingface.co/unsloth/gemma-3-1b-pt/tree/34a98bf3eaecc08c699516f625eb5e56e4c5d99d), safetensors SHA-256 ee5250f6eb1aa7cfb729dfd4dc8d9964fd772324776c6d00bf2bc674c069cb27. The model has 26 decoder layers, 4 query heads per layer (104 head instances), 1 shared K/V head, and head width 256. The expected 60–65% depth is L16–17; it is a prior for the copy handoff, not proof by itself. 1,696 unrestricted greedy responses, 848 per shot setting. Temperature-free token argmax, no forced space/digit, first nonempty generated line scored against exact amount/unit or NONE. Inference uses native Transformers 4.57.6 BF16 SDPA. It reuses identical cached prefixes; checks against standalone first predictions agreed 4/4 (BF16 probe-logit difference at most 0.125).

The 3-shot context adds two labeled duration examples and one missing-duration example, with notes and drug names disjoint from the evaluation panel. It is the same context within each language. The original C prompts exclude the trailing heparin sentence inserted in the factorial condition. Original and factorial notes reuse the eight frames, so these are paired prompt variants, not independent replications. See data/README.md for the wording and controls.

## Single-drug behavior

| Endpoint | EN zero-shot | BG zero-shot | EN 3-shot | BG 3-shot |
|---|---:|---:|---:|---:|
| Copy explicit duration | 20/20 | 19/20 | 18/20 | 16/20 |
| Return NONE for missing duration | 0/20 | 0/20 | 8/20 | 8/20 |

Zero-shot false responses on missing cases include dates, dose strings, symptoms’ durations, and unrelated time values. The format-neutral clear-abstention check did not add any abstentions beyond exact NONE on these cases.

## Two-drug both-query accuracy

One success requires both separate drug queries on the same note to be correct. The independent fair-guess reference is 8/32, or 4/16 for each C subtype. An observed point estimate above this is the experiment’s operational screening gate, not evidence that the gain is statistically robust across new notes. In particular the four-frame clause intervals are wide.

| Notes | EN zero-shot | BG zero-shot | EN 3-shot | BG 3-shot |
|---|---:|---:|---:|---:|
| A (factorial) | 32/32 | 32/32 | 5/32 | 7/32 |
| C (factorial) | 20/32 | 24/32 | 3/32 | 1/32 |
| C′ (rival named first) | 17/32 | 19/32 | 16/32 | 5/32 |
| C″ (unqueried name nearest) | 5/32 | 13/32 | 3/32 | 0/32 |
| C clause (factorial) | 4/16 | 9/16 | 3/16 | 1/16 |
| C ordinal (factorial) | 16/16 | 15/16 | 0/16 | 0/16 |
| A (original) | 32/32 | 32/32 | 2/32 | 4/32 |
| C (original) | 26/32 | 26/32 | 1/32 | 1/32 |
| C clause (original) | 10/16 | 10/16 | 1/16 | 0/16 |
| C ordinal (original) | 16/16 | 16/16 | 0/16 | 1/16 |

**Eligibility:** On original zero-shot C, both languages pass the clause point benchmark. On factorial C only Bulgarian clears the clause reference; English ties at 4/16 and is excluded from clause circuit analysis there. Original and factorial zero-shot A pass in both languages; P passes zero-shot in both and in English 3-shot. Q passes only Bulgarian zero-shot. The exploratory frame intervals and per-frame counts are attached.

**Scale and language:** Original 270M C had 0/32 both-query successes in both languages, including the clause cases. 1B improves both equally on that original set. Yet the factorial clause comparison favors Bulgarian (9/16 versus 4/16), and C″ is 13/32 versus 5/32. The difference depends on wording and is not a uniform Bulgarian disadvantage.

**Scope tools:** [Gemma Scope 2](https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/) and the [1B base release](https://huggingface.co/google/gemma-scope-2-1b-pt) provide transcoders for an independent attribution check. No transcoder result is inferred from this behavior test.
