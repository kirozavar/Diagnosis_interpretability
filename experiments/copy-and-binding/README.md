# Duration circuit: causal follow-up

Read `METHODS.md` for the setup and commands. The bundle includes all input prompts, per-query and per-arm logits or margins, code, figures, and prior reproducibility inputs.

## Two-drug query switches

The 32 synthetic English notes each pose two drug queries on exactly the same chart. Clean Gemma gets both next tokens right in **7/32** notes (38/64 queries), or **10/32** with scoring restricted to 4 vs 7.

| Intervention at answer position | Both correct, greedy | Both correct, 4 vs 7 | Mean requested-minus-rival margin change |
|---|---:|---:|---:|
| Clean | 7/32 | 10/32 | 0.000 |
| L12H1: block only the non-requested digit | 27/32 | 32/32 | +1.248 |
| L12H1: block only the requested digit | 0/32 | 0/32 | −1.273 |
| L12H1: block both digit edges | 0/32 | 16/32 | +0.052 |
| L12H1: swap output between same-note drug queries | 5/32 | 9/32 | −0.192 |
| L11H2: swap output between same-note drug queries | 0/32 | 0/32 | −0.758 |
| L11H3: block only the requested digit | 14/32 | 17/32 | +0.179 |
| L11H3: zero head output | 12/32 | 16/32 | +0.069 |

The L12H1 non-requested edge harms selection: masking it improves the intended digit's margin in all 64 queries, while masking the requested edge hurts. The rescue uses the correct binding to choose which edge to block. Removing both edges or the whole output is not a rescue; with both edges removed only 13/64 prompts produce the correct digit greedily, versus 48/64 in the restricted contrast, because other vocabulary entries can win. L12H1 copies useful as well as distracting digit evidence. Its attention favors the first digit in 53/64 prompts and ranks the target higher for both queries in just 1/32 notes.

L11H2 target rank reverses appropriately in both queries on 20/32 notes. Swapping its actual output toward the other query reduces the requested margin in **64/64** (mean −0.758 logits; eight-template bootstrap interval −0.892 to −0.644). It reverses **both** greedy answers in **6/7** originally fully correct notes and switches 15/38 originally correct prompts to the rival digit outright. The other initially correct prompts need not switch: a head swap is not equivalent to changing the whole query. This gives causal evidence that L11H2 contributes to drug-sensitive selection, not that it performs reliable binding independently.

**Fixed-position control.** Blocking the first digit for both queries gives 4/32 greedy (6/32 forced-choice); blocking the second gives 0/32 greedy (0/32 forced-choice). For the first-slot block the mean requested-margin shift is -1.446 logits when the request is for the first drug and +1.447 when it is for the second. Blocking the non-requested digit in both dominant heads yields 27/32 greedy (32/32 forced-choice), also an oracle intervention. A position-only intervention probes bias without knowing the target; the oracle mask instead tests the mechanism if the correct binding is supplied.

## L11H3 counter-copying

On the original eight English minimal digit pairs, the timing digit ranks **second among visible keys in all 16 arms** for L11H3; it gets 8.3% of attention on average (L11H2: 38.5%). Swapping L11H3 alone shifts the donor margin **−0.588** on average, with negative donor shift in 16/16 arms. Blocking just its digit edge lifts the clean margin **+0.097** in 16/16 arms. Blocking L11H2 drops +3.852 to +2.552; also blocking this L11H3 digit edge restores it to **+2.852**, nearly exactly the +2.854 from blocking all four L11 digit edges. The joint donor patch at L11 goes from 12/16 flips (H2) to 3/16 (H2+H3). Starting from the two main edge blocks (−0.108 margin), adding the L11H3 block alone raises the margin to +0.424. Blocking all heads in both layers gives +0.224, so H3 explains the direction of that discrepancy, with other effects partially offsetting it. However, zeroing H3's entire output on those single-drug prompts has near-zero average effect. “Counter-copying contribution on these digit edges” is more precise than “globally inhibitory head.”

On two-drug prompts, H3 attends to the two candidate digits with 11.1% total mass, ranks the target higher in 45/64 individual queries and both queries in 13/32 notes, and blocking the target edge improves the target margin in 64/64. This is consistent with suppression of the digit it reads, including when that digit happens to be the correct target.

## Original Panel B caveat

L11H2's +4.21-logit mean donor shift is averaged across arms, each with a different threshold. Only **12/16** cross their own clean-to-donor threshold: 5/8 for 4-recipient ← 7-donor and 7/8 for the reverse. The four misses finish −0.34 to −0.04 logits short of tipping to the donor. The per-pair plots display both the distribution of effects and the absolute threshold.

## The colon is a minor, mostly L15 relay

On the original reciprocal pairs, blocking all L11–12 timing-digit → answer edges leaves **5.8%** of the clean 4-versus-7 separation (0.447 vs 7.705 logits of paired difference). On that background, additionally cutting **L15 colon → answer** drops the separation to roughly zero (0.00053 logits). Other single L11–17 colon output cuts leave the residual separation largely intact. Cutting the L15 edge alone leaves +3.781 vs +3.852 mean margin, with no flips. A nearby label or unit cut does not eliminate the residual.

The answer-position residual swap leaves recipient-oriented margins of −3.190, −3.002, and −3.004 at L13–15, compared with −3.852 for the fully clean donor. The L13 colon residual transplant gives +0.947 logits, **12.3%** pooled recovery in a clean background, without a flip. After direct-edge blocking, the same-layer colon transplant gives +0.537; additionally blocking the L12–15 colon → answer edges reduces that to +0.044. Cutting the L11–12 digit → colon edges on the direct-blocked background independently drives remaining paired separation to zero. Together these support a small late colon route most clearly expressed at L15. The native effect, the residual left after disabling the direct route, and the donor transplant effect are different interventions and cannot be summed or turned into a 20% mediation estimate.

## Fresh English and Bulgarian replication

Twelve fresh synthetic paired templates per language, with a 4/7 intervention in each direction and three cases for each unit (days, hours, weeks, months). In both languages the unpatched model greedily generated the exact amount and unit for **24/24** notes, so all pairs qualify. This replication deliberately uses the same localized prompt family and tests the final digit decision, not patched free-text extraction.

| Readout | Fresh English | Fresh Bulgarian |
|---|---:|---:|
| L11H2 alone, donor flips | 21/24 | 20/24 |
| L12H1 alone, donor flips | 14/24 | 10/24 |
| Joint donor transplant, donor flips | 24/24 | 24/24 |
| Joint transplant, mean per-arm recovery | 96.1% | 97.7% |
| Joint digit-edge block, clean → blocked mean margin | +3.753 → −0.090 | +3.727 → −0.054 |
| H3 donor transplant, mean donor-aligned shift | −0.586 | −0.610 |

After blocking the two heads' digit edges, **all 24 arms prefer 4** in each language, including all 12 whose answer is 7. Nearby-space edge blocking barely shifts margins (+0.009 EN; +0.013 BG). The same heads causally copy a duration digit in both languages in this prompt family. We did not test bilingual two-drug binding, natural notes, units as output mechanisms, or out-of-template role generalization.
