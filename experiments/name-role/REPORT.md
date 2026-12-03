# When do medication names carry role information in Gemma 3 1B?

**Result:** A role-dependent name code is transferable long before L16H3, especially for the competing name. The first consistent read is at the input to L5 in English, L9 in Bulgarian; by L10 both are substantial. Masking the obvious clause words did not isolate a causal reader. The code at the name positions is not consistently weaker on wrong notes.

## 1. Matched counterfactual name patches

Used the pretrained native BF16 1B checkpoint from the prior experiment. There are 16 original zero-shot C clause notes per language across four wording frames. For each of 16 simple A recipients in each language, choose the two C donors that have the same duration digits and wording frame. The donor name has the same token IDs as A's first-digit owner, but is the first-duration owner in one C assignment and the competing name in the other. The rival also owns a *different* duration; “rival” always means rival for the focal first digit. This matches name identity and recipient state, but C role, pre-name context, and donor name position still covary.

Patch every subword of just that name at each input L0–L16. In the recipient, compute the writer's changed normalized additive contribution at the first-digit position. Pass only the resulting L16H3 write difference into an otherwise untouched pre-L17 residual; score the first-digit L17H2 key against the original A answer query. Other L16 heads, MLP writes, other key, and query are not transferred. This is a fixed-query key/QK intervention, not patched greedy generation. The corresponding all-path diagnostic is in the raw table. L0 lexical identity was exactly a no-op. The largest truncation-vs-native diagnostic difference was under 0.02 raw QK logits.

Mean writer-only fixed-query shifts, in raw QK logits:

| Name transplant layer | EN owner | EN rival | EN owner−rival | BG owner | BG rival | BG owner−rival |
|---|---:|---:|---:|---:|---:|---:|
| Input L0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Input L5 | +.011 | −.025 | **+.036** | +.004 | +.008 | −.004 |
| Input L9 | −.015 | −.228 | +.213 | −.013 | −.059 | **+.046** |
| Input L10 | −.019 | −.278 | **+.259** | −.015 | −.224 | **+.209** |
| Input L16 | −.028 | −.113 | +.086 | −.016 | −.123 | +.108 |

The gap is positive in all four phrase frames from L5 onward in English and L9 onward in Bulgarian. The notable rise is between inputs L8–L10 in English and L9–L10 in Bulgarian. The gap is largely a **downweighting from the C rival name**, not a boost from the owner. An input-L5 detection means the signal is already present after blocks 0–4; it does not establish that one particular block computed semantic ownership. Nothing here proves that 270M lacks an analogous name-state signal without running the same residual assay there.

## 2. Clause-token reads: visible candidates, but no isolated cause

Screened all heads at owner-name subwords, rival-name subwords, and the focal digit. English L4H2 read temporal/contrast markers (9.3% average mass at the rival name); L4H1 read cessation words (8.8% averaged across all notes; three of four frames have a visible cessation word). Consolidation-time L8H0 read cessation words in both languages (13.3% English, 15.4% Bulgarian at the rival name). The raw token rows distinguish “after,” “finished,” “unlike,” their Bulgarian equivalents, and other words. A rival cannot read words placed later in a causal model: in the first English frame, “after” is visible at the rival name, but “was discontinued” is not. Attention to future marked tokens was exactly zero.

Held-out odd frames were used for finite token-block tests. Blocking individual candidate edges shifted the later name transfer little (largest favorable category mean +0.011 EN / +0.005 BG). Blocking name-to-cue edges jointly across L0–L9 and all heads moved the mean rival transfer by only +0.003 EN / −0.001 BG. Blocking *outgoing cue reads anywhere between each visible cue and the rival name* to cover earlier relays moved it by +0.005 EN / +0.025 BG, versus +0.063 EN / +0.041 BG for nearby-token masks. The nearby arms match token counts, not exactly the number of possible edges at every absolute position. The tested marker and cessation words were not uniquely necessary in these masks; neither the attention rankings nor the causal results establish a single clause-reading head. The evidence supports a context-dependent code; it does not distinguish broader clause semantics from correlated positional and contextual cues.

## 3. Correct versus wrong, and what confidence may use

Labels are the frozen original zero-shot greedy outcomes, 10 both-correct and 6 wrong per language (equivalently the second-query success split for these notes). The 16 notes in each language reuse four frames; only one frame in English and two in Bulgarian mix successes and failures.

| Feature | English correct / wrong | Bulgarian correct / wrong |
|---|---:|---:|
| L16H3 digit-position fixed-query causal key contribution | .151 / .087 | .232 / .112 |
| Unpatched L17H2 signed target−rival key margin | +1.132 / −.319 | +.885 / −.615 |
| Same C note's pre-L10 name-transfer contrast | .201 / .356 | .214 / .201 |

The name feature in the last row subtracts the same C note's rival transfer from its owner transfer into two different A recipients. Each recipient is identity-matched for the name being patched. It is not a same-state residual-vector comparison. At pre-L5, L10, or L16 it did not consistently favor correct cases across languages. The cleaner association is at the digit positions: the L16H3 effect is smaller in wrong cases in the aggregate, but the equal-frame difference drops to +.026 EN / +.059 BG, and in Bulgarian it is essentially zero after also matching name order (English has no mixed cells for that control). By contrast, the *signed* clean L17H2 key margin separates outcomes even within mixed wording frames (roughly +.91 EN / +.89 BG correct-minus-wrong). Four English errors emitted a third duration, “10 days,” so a restricted 4-versus-7 comparison is not equivalent to exact generation.

The signed target margin uses the gold target; it is not an inference-time confidence feature. Absolute key margin, which does not need the gold candidate identity, gave exploratory AUC .85 EN and .60 BG. Within mixed frames the evidence is only 4 and 6 cross-label pairs, respectively, and the Bulgarian absolute margin did not generalize even across those cases. Use this as a feature hypothesis for new held-out wording rather than a trained or validated classifier.

## 4. Language sharing and the three-shot trade-off

On the *same* 16 matched EN/BG C-clause notes, the first-digit same-owner projected write cosine was **.737 for 270M L10H3** versus **.906 for 1B L16H3**. Same-rival alignment increased as well (.706→.888). In the previously measured 1B query×key check all four language pairings were positive at common RoPE offsets: EN/EN +.670, EN/BG +1.122, BG/EN +.506, BG/BG +.978. These are matched evidence of more aligned name-write geometry at 1B, not evidence that the gain is uniquely owner-specific or caused by parameter count alone.

The fixed demos were **not** single-drug copying: the first selects the second duration from a two-drug note, the second selects the first from a two-drug note, and the third demonstrates NONE when only a symptom duration is present. None demonstrates the hard relative-clause structure. Despite that balance, with the three demos the model emitted the first written duration on 31/32 EN and 32/32 BG clause queries, up from 15/32 and 22/32. Both-query clause accuracy fell 10/16→1/16 EN and 10/16→0/16 BG, while missing-duration NONE rose 0/20→8/20 in each language. This is an effect of this prompt package, not attribution to an individual demo. Circuit analysis remains zero-shot. No 4B model was run.
