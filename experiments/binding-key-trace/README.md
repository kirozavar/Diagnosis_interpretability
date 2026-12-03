# Gemma 3 270M: tracing drug-sensitive duration extraction

These are causal intervention experiments on synthetic notes with the base FP32 Gemma 3 270M ONNX model, not clinical evaluation. Layer/head indices are zero-based. The results distinguish (1) writing evidence toward a digit at the answer, (2) routing the requested drug to the right digit, and (3) copying and ordering more than one digit.
 
See `REPRODUCE.md` for model assets and commands.

## 1. Final readout on the original two-drug prompts

64 prompts, 32 identical-note query switches. Numbers are mean contributions in logits to the requested digit minus the distractor digit. DLA accounts for the head's pre-o_proj weighted value, its slice of o_proj, the observed post-attention RMS scale of that layer, and the observed final RMS scale and unembedding difference. Each edge contribution uses its individual attention-weighted value before the same linear projection. These are exact additive terms for the **clean forward pass**, not predictions of what removing the component will do.

| Mean direct contribution (logits) | All prompts | Requested drug first | Requested drug second |
|---|---:|---:|---:|
| L11H2, whole write | +1.205 | +2.176 | +0.233 |
| L11H3, whole write | −0.166 | −0.409 | +0.078 |
| L12H1, whole write | +0.245 | +1.013 | −0.524 |
| L15 colon → answer (four heads) | +0.018 | +0.048 | −0.013 |
| All other residual writes | −0.844 | −1.759 | +0.070 |
| **Final clean margin** | **+0.457** | **+1.070** | **−0.156** |

On second-slot requests, L12H1's two main terms are **+2.044 for the requested digit and −2.567 for the distractor**. L11H2 writes +2.118 and −1.878, so its net positive contribution is smaller than the L12H1 deficit. L11H3 counter-copies both digits: **−0.531 from reading the requested digit and +0.604 from reading the distractor**. Thus it slightly mitigates this slot's problem rather than compounding it. Greedy next-digit accuracy is 31/32 for first-slot requests and 7/32 for second-slot requests. The readout is not a two-head-only account, especially for first-slot requests, where the residual terms outside these heads sum to −1.759 logits.

The slot means also hide a digit asymmetry (16 queries per cell):

| Requested slot / digit | L11H2 | L11H3 | L12H1 | L15 colon edge | Other residual writes | Final margin |
|---|---:|---:|---:|---:|---:|---:|
| First / 4 | +1.301 | −0.169 | +0.284 | −0.024 | −0.121 | +1.271 |
| First / 7 | +3.052 | −0.649 | +1.743 | +0.121 | −3.396 | +0.870 |
| Second / 4 | −0.667 | +0.328 | −1.319 | −0.094 | +1.768 | +0.016 |
| Second / 7 | +1.133 | −0.172 | +0.272 | +0.067 | −1.629 | −0.328 |

In particular, L12H1's negative second-slot average does not describe every digit. The remaining residual writes, on average, favor 4 strongly for second-slot requests. The intervention on new digits below tests whether blocked-model bias always favors 4.

The full decomposition uses the scaled input embedding plus all 18 attention and all 18 MLP residual adds. It reconstructed the pre-final-norm residual exactly, and the maximum error in the original next-digit margin was below 8×10⁻⁶ logits. Whole-head contributions divide the post-normalized attention branch without double-counting the separate L15 colon term.

## 2a. L11H2 query-side isolation

Transplant only the answer token's L11H2 query from the other-drug question on the identical note, at the L11 score MatMul input after Q normalization and positional rotation. Since the positions are identical, this is equivalent to routing the other prompt's L11 answer residual through **this head's Q projection only**. All recipient keys and values, the other three heads' probabilities, and all other queries are unchanged at that layer. The two candidate keys are also exactly equal across the two clean prompts. A self-transplant is a bitwise no-op, and the patched contrast exactly matches the donor query's contrast on those fixed digit keys.

| Cohort | QK contrast shifts toward distractor | Clean target rank wins → patched | Rank flips, target to distractor | Mean shift in final target margin |
|---|---:|---:|---:|---:|
| Original English, aspirin/insulin | 64/64 | 52/64 → 12/64 | 40 | −0.756 logits |
| Matched English, aspirin/metformin | 64/64 | 51/64 → 13/64 | 38 | −0.813 logits |
| Matched Bulgarian, aspirin/metformin | 64/64 | 52/64 → 12/64 | 40 | −0.739 logits |

The query-only swap drove the **final** logit margin toward the other drug's digit in all 192 prompts, not just its QK rank. The answer-position query already distinguishes which drug was requested by the start of L11 in both languages; the transplant does not, by itself, identify which earlier head delivers that signal.
## 2b. L10H3 writes drug identity into both languages' digit keys

**Design.** In each language, 64 prompts from eight templates counterbalance digit order (4/7) and drug order (aspirin/metformin). The two note-drug name spans swap positions, while the two digit tokens, all token positions, and the question stay fixed. For the key-swap readout, evaluate the clean recipient L11H2 query against one or both donor digit keys. For the layer sweep, patch both digit-position residuals from the matched note at one layer, rerun through the actual L11 key projection, and evaluate against the same fixed query. The reconstructed dot products match the actual ONNX scores to 6.7×10⁻⁶; an identity residual patch is exact.

- **K alone moves attention.** Both-key transplants shift the requested-minus-rival attention score toward the other assignment in **64/64 per language**. Mean donorward shift: **+1.089 English, +0.530 Bulgarian**. In 24 English and 22 Bulgarian prompts the more-attended digit flips from the recipient to the donor assignment; none flip in the reverse direction. Both individual digit keys contribute: +0.515/+0.574 (first/second) English; +0.266/+0.264 Bulgarian.
- **The signal becomes readable between L10 and L11.** Swapping digit residuals at L10 entry moves the score by only **+0.019 EN / −0.001 BG**. The L11-entry swap recovers the full **+1.089 / +0.530**. Earlier residual swaps don't approach this effect. This localizes where the tested head's key projection can read the drug association; it does not rule out earlier contributions elsewhere.
- **L10H3 is the dominant upstream writer.** Screening all 44 heads before L11 on the first four templates selects L10H3 in both languages. On the other four templates, transplanting its output at the two digit positions moves the fixed-Q L11 key score **+0.971 EN / +0.461 BG**, in the predicted direction on **32/32** arms each. That's about **88% / 91%** of the whole clean held-out key-swap contrast. L10H1 is secondary (+0.135 / +0.072).
- **The own-drug edge matters.** Restricting L10H3's access from each digit to its own drug-name tokens before softmax collapses the matched held-out fixed-query key contrast: **+1.101 → −0.014 EN**, **+0.508 → −0.019 BG**. Here both sides of the comparison have the same mask. Blocking an equal count of earlier prefix tokens leaves **+1.130 / +0.530**; the control is not matched on token distance.

Together, the interventions support **drug name → L10H3 write at the corresponding duration digit → L11H2 key**, read by the query-side signal shown above. Unlike the earlier copy-only result, this is causal evidence for a shared drug-to-duration association on the tested bilingual templates. The key-side experiment isolates attention scores rather than full output generation. It uses two drugs, one template family, 4 and 7, and drug mentions preceding their digits; the result does not yet show general drug binding, distant or reversed mentions, or robustness to natural notes.
## 3. Other numbers and digit order

40 amount pairs total: four note templates (days, hours, weeks, months), five numeric contrasts, two languages. Note templates are reused from the prior bilingual study; the numerical contrasts are new. Input token checks confirm that only the changed duration digit(s) differ. The exact greedy amount-and-unit baseline starts before the answer whitespace. Interventions score the first digit following the shared whitespace and the second digit **conditional on the correct first digit**. The second-digit task for 14/17 is especially informative, since the prefix is the same `1` for donor and recipient. For 14/41, the second-position donor and recipient have different clean prefixes; that test cannot alone establish an autoregressive whole-number reversal.

The donor patch replaces only the two answer-position head outputs (L11H2 and L12H1). The edge block masks those heads' direct access to specified input digit tokens. Reported “top digit” ranks all ten tokens 0–9, which is more stringent than comparing the two designated digits but is not unrestricted next-token generation.

Unpatched exact greedy amount+unit: **40/40 EN and 40/40 BG**.

| Test | English | Bulgarian |
|---|---:|---:|
| 2/8, 3/9, 5/6: donor digit after joint graft | 24/24 | 24/24 |
| 14/41: donor digit at position 1 after joint graft | 8/8 | 8/8 |
| 14/41: donor digit at position 2 after joint graft | 8/8 | 8/8 |
| 14/17: donor digit at position 2, same prefix 1 | 8/8 | 8/8 |
| 14/17: first digit remains 1 after joint graft | 8/8 | 8/8 |

**Position-specific edge block.** Among the two-digit arms:

| Top digit still correct | English | Bulgarian |
|---|---:|---:|
| Position 1, block matching source digit | 9/16 | 6/16 |
| Position 1, block other source digit | 16/16 | 16/16 |
| Position 2, block matching source digit | 0/16 | 0/16 |
| Position 2, block other source digit | 16/16 | 16/16 |

**Blocked-model bias.** In the prior 4-vs-7 replication, blocking the two direct edges made all 24 arms in each language prefer 4 over 7. That was a two-candidate comparison, not proof that 4 was the unrestricted favorite. In the new probes, here are the highest-logit digits out of all ten after masking the dominant heads' access to every source digit in the amount:

| Blocked prompt group | English | Bulgarian |
|---|---|---|
| Single-digit amounts | 1 × 12, 2 × 6, 5 × 6 | 1 × 9, 2 × 6, 3 × 3, 5 × 6 |
| Two-digit, first answer position | 1 × 8, 2 × 4, 5 × 4 | 1 × 4, 2 × 4, 3 × 4, 5 × 4 |
| Two-digit, second answer position | 0 × 6, 2 × 9, 8 × 1 | 0 × 5, 2 × 9, 8 × 2 |

The fallback depends on the note and answer prefix. These tests extend the copy mechanism beyond 4/7 and identify a position-matched input edge at each digit. The patched outcomes are token-level and do not establish end-to-end autoregressive copying of arbitrary numbers.
