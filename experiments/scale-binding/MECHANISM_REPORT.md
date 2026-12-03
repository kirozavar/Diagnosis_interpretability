# Gemma 3 1B clause binding: what changed from 270M?

## Main result

Base 1B passes the useful zero-shot gate on the original English and Bulgarian C notes: 26/32 notes with both queries correct in each language, including 10/16 clause cases per language (270M: 0/32 both C sets). This improvement is prompt-sensitive. With the trailing heparin sentence, the clause set is only 4/16 English versus 9/16 Bulgarian; do not treat the English factorial clause cases as a passing stratum. The full A, C, C′, C″, explicit and missing-duration results are in the separate gate report. No 4B model was run.

## Copy localization

Native BF16 1B has 26 decoder blocks, four query heads per layer (104 instances), one shared key/value head per layer, and head width 256. All 24 single-drug copying controls per language were exact before intervention. Focused reciprocal 4/7 residual grafts (L0, L1, L14–20, L25) found:

- At the **input to L17**, replacing the source-digit residual still flipped all eight discovery directions per language; the answer-position residual alone did not flip any.
- At the **input to L18**, the answer graft recovered 55.6% EN / 57.8% BG of the donor margin, with 7/8 and 8/8 flips. The digit graft had ~36–37% recovery without flips.
- At the **input to L19**, the answer graft recovered 85.1% EN / 87.3% BG, with 8/8 flips each. Source-digit recovery was near zero.

The copy handoff begins **inside L17**, with a second transfer in L18. The screened output-graft leaders were L17H2 and L18H2 in both languages. These are native digit-margin interventions, not live semantic binding or clinical extraction.

## Binding discovery came from the query swap

With the note held fixed, the opposite drug name was substituted only in the question. Endpoint gradient × head-output delta ranked all 104 attention heads at every aligned position on 64 reciprocal original C-clause contrasts. Discovery and held-out wording frames were separated. L17H2 led both answer-position discovery sets; finite answer-position head swaps moved the mean diagnostic correct-minus-rival margin by **+0.188 EN / +0.875 BG** on held-out frames, but restored **no new both-query pairs** by themselves. This is functionally a matcher/copier, not a sufficient binding circuit.

At the queried-name position, English nominated L9H1 and Bulgarian L11H1. Exact mean shifts were +0.281 EN and +0.828 BG; English individual flips went both ways, so the positive mean is not an accuracy gain. See the separate EAP report for directions and control audits.

L17H2’s held-out source decomposition was almost entirely reweighting **unchanged digit values** (+0.223 of +0.227 EN; +0.931 of +0.932 BG). L16H3, by contrast, attends to the drug name in the question at the answer position (0.132 EN / 0.176 BG in the small all-head screen), and it carries a strong query-name value term in Bulgarian (+0.187). In English that term is only +0.029 and is offset by the attention-weight term. It is the closest supported answer-position counterpart to 270M L9H2, not a one-to-one language-invariant correspondence. L14H1 moves the margin too, mostly by reallocating attention over other note tokens.

## Fixed-query key writing, rival blocking, and language

A separate counterfactual changed the drug names’ positions while holding note-digit values, token positions, and the matcher query fixed. At L17H2 the resulting two-key contrast was **+0.210 EN / +0.252 BG**. Screened digit-position head writes using even frames and exact held-out grafts on odd frames. L16H3 ranked first; swapping just this head’s two digit-position outputs transferred **+0.077 of +0.147 EN** and **+0.104 of +0.172 BG** of the held-out fixed-query key shift. L16H2 was smaller (+0.036 EN / +0.047 BG). This supports a causal L16H3→digit keys→L17H2 route.

The owner-minus-rival L16H3 attention gap at the first digit was **+0.008 EN / +0.031 BG**. Its correlation with that digit’s first-key name-swap signal was approximately zero (r=−0.003 EN / −0.086 BG, 16 cases each). The stronger 1B case is therefore not explained by a universally sharper owner-attention weight; it uses more diagnostic key information even when the owner’s mass does not win by much. This does not yet exclude other upstream routes or note-specific heuristics.

On the same-batch original clause decoding run, blocking only the rival-name edges into the first digit’s L16H3 raised the second-query margin by **+0.047 EN / +0.086 BG**, and changed **zero** both-query outcomes. The same-batch base there was 11/16 EN and 10/16 BG; one EN near-tie rendered differently than in the cached gate (which was 10/16). This is why the block is judged only against its paired baseline. Nearby-key and owner-edge controls are in the raw results.

At common rotary offsets, the mean requested-minus-rival L17H2 QK score by query language × digit-key language was:

| Query \ digit keys | English keys | Bulgarian keys |
|---|---:|---:|
| English query | +0.670 | +1.122 |
| Bulgarian query | +0.506 | +0.978 |

All four pairings preserve positive mean selectivity; Bulgarian keys are more selective under either query in this panel. The paired cross-language cosine of L16H3’s weighted owner-name write is **0.906**. These are aligned representation comparisons, not cross-language behavior interventions. Behavior closes the original C gap, but the factorial clause and C″ scores still depend on language and wording.

L18H2 is a **slot-biased copy candidate**: C-clause digit attention favors the first slot on average even when the second drug is asked for (+0.026 EN / +0.078 BG first-minus-second mass). L17H2 instead switches the margin toward the second slot on that query (−0.159 EN / −0.148 BG). Slot preference is descriptive; an intervention on the head’s output is needed to distinguish bias from downstream use.

### Finite copy controls

On eight held-out reciprocal pairs per language, grafting both L17H2 and L18H2 at the answer position switched the unrestricted **next token** to the donor digit 16/16 in each language (69% EN / 71% BG average margin recovery). Neither single head alone flipped the 4-versus-7 comparison. Blocking only their two direct source-digit edges cut the average clean digit margin **4.51→2.48 EN / 4.19→1.99 BG**. The unrestricted next-token correct digit fell to **10/16 EN and 11/16 BG**, but no prompt flipped to the rival of the two test digits: the errors went to other tokens. Nearby-key blocks preserved 16/16 in each language. The two heads causally carry the copy signal, but this is not an exhaustive map of all routes.

### L16H3 also feeds the matcher's query

In a finite output-write test, I changed only the L17H2 answer-position Q projection by the opposite-query L16H3 residual write delta, holding the receiver's keys and values unchanged. The change moved the mean diagnostic margin toward the swapped query by **+0.260 EN / +0.503 BG**; whole-query swaps move +1.416 EN / +2.291 BG on those same notes. This demonstrates an answer-position Q path in C for the head that also writes the digit keys. It does not show that the head is the only sender.

## Centered steering does not improve the 1B clause task

Centered the answer-position L16H3 output across every distinct medication name visible in each note, not just annotated duration owners (including heparin in factorial C). Added gain only to the actual query's deviation from that mean; native L12/other heads were left unchanged. Only the original bilingual C clause cells and the factorial Bulgarian clause cell passed the behavior gate and were included. This is unrestricted greedy generation with a paired same-batch baseline; the English replay is the same one-case BF16 difference described above.

| Clause panel | 1× | 2× | 3× | 5× | 8× |
|---|---:|---:|---:|---:|---:|
| Original C, EN | 11/16 | 9/16 | 0/16 | 0/16 | 0/16 |
| Original C, BG | 10/16 | 10/16 | 9/16 | 4/16 | 0/16 |
| Factorial C, BG | 9/16 | 9/16 | 8/16 | 2/16 | 0/16 |

The 2× gain increased the second-query margin by +0.094 EN / +0.180 BG on original C, but did not improve both-query answers, and stronger settings often harmed the first answer as well. A causal signal for one readout can be part of a circuit that is already calibrated; amplification is not automatically beneficial.

**Interpretation:** 1B's gain over 270M is credible on the tested original clause frames, but is not evidence that it robustly resolves ownership in arbitrary clinical notes. The clearest circuit evidence is a shared L17H2 digit matcher plus causal L16H3 contributions to digit keys and the answer query. It does not reduce to larger owner attention, and neither rival blocking nor centered amplification fixes the remaining failures. These are native-head tests; no Gemma Scope 2 cross-layer transcoder reconstruction or 4B experiment was run.
