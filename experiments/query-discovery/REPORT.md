# Query swaps reveal a second route for the requested drug

**Result.** In simple notes, the all-head search independently found L10H3 → L11H2. It found this pair at the **answer position**, where L10H3 feeds L11H2’s **query** input. That is a different edge from the previously established L10H3 drug-name write onto the **digit keys**. In competitor notes, the answer-position L10H3 edge nearly disappears while L9H2 remains effective. The old key-side route still matters in those notes. No competitive reverse digit-to-name/unit route was demonstrated.

## 1. Discovery: move only the requested drug

Base Gemma 3 270M, 128 fixed synthetic notes, 32 notes per language × template cell (English/Bulgarian × simple A/competitor C), 256 reciprocal contrasts. Within a contrast, only the query drug’s token IDs changed. The readout was the requested digit’s next-token logit minus the other duration’s digit logit at the common answer-space token. This is not unrestricted greedy accuracy.

Scored every attention head and aligned position using endpoint [edge attribution patching](https://arxiv.org/abs/2310.10348). Sender writes included embeddings, all attention heads and MLPs. Receiver paths separated each head’s Q/K/V plus the MLP and final readout. No candidate heads were privileged. Frames 0–3 nominated candidates and frames 4–7 tested them. Exact model replay agreed to 0.000021 logits with archived ONNX; no head or residual write changed before the differing query token.

L11H2 was the top signed answer head in discovery and holdout; L9H2 ranked second in both. The largest signed internal answer-position edge, L10H3 → L11H2.Q, scored +0.197 discovery and +0.198 holdout pooled. Using all notes, it scored +0.478 English A and +0.304 Bulgarian A, but only +0.004 in both C languages (mean absolute directional scores 0.129 and 0.100, respectively). In C, near-zero **mean** does not imply no case-by-case contribution. The strongest early pooled EAP alternatives included L3 MLP → L5H1.Q and L7 MLP → L9H2.V at the query drug name.

## 2. Finite intervention on unseen nomination frames

Mean reciprocal shift toward the swapped query (logits). For a head-output patch, the corresponding output is transplanted from the other query. For an edge patch, only the sender write difference is added at the named receiver input. Effects are not additive or exclusive pathway fractions.

| Exact patch | English A | Bulgarian A | English C | Bulgarian C |
|---|---:|---:|---:|---:|
| Swap the entire query | +0.990 | +0.716 | +0.619 | +0.658 |
| L11H2 answer output | +0.785 | +0.589 | +0.329 | +0.462 |
| L10H3 → L11H2.Q at answer | +0.496 | +0.297 | +0.007 | +0.006 |
| L9H2 answer output | +0.278 | +0.197 | +0.260 | +0.282 |
| L7 MLP → L9H2.V at query name | +0.181 | +0.141 | +0.180 | +0.238 |
| L3 MLP → L5H1.Q at query name | +0.104 | +0.127 | +0.102 | +0.108 |
| L11H2 + L9H2 answer outputs | +0.945 | +0.677 | +0.474 | +0.574 |

L9H2 is a verified carrier of query information even in C. The joint patch has a larger mean effect than L11H2 alone in all four groups, but the overlap and dependencies are not resolved. None of the shortlisted C interventions flipped a previously correct two-choice margin toward the donor; there were no both-correct C notes at baseline. This is evidence for query-sensitive computation under behavior failure, not restored binding.

A supplementary source decomposition on 64 balanced directions traced most of L9H2’s linearized answer write to **the drug name in the question** (+0.172 of +0.229) and mainly to changed values, rather than a renamed target duration on a note position. L11H2 instead received nearly all of its measured change from reweighting the two note digits, whose values were unchanged across the queries. The source decomposition is linearized, not a source ablation.

## 3. The old digit-key route was not invisible for lack of function

The same-note contrast cannot score old writes into the note tokens directly, because the causal prefix is identical. In a separate exact factorial on all 256 prompts, I swapped only L11H2’s answer query, then removed L10H3’s true name-write contribution from its two digit keys without touching the values or other heads. This reduced the query-swap effect in A from **+0.811 → +0.265 English** and **+0.661 → +0.218 Bulgarian**. In C it reduced **+0.177 → −0.115 English** and **+0.299 → +0.050 Bulgarian**. That is a causal interaction, even when the answer-position L10H3 query-side edge is weak.

## 4. Reverse route: strong local copy, weak answer routing

Across all 72 heads, the counterfactual 4↔7 edit found L0H3 copies the digit into the immediately following unit, with consistent held-out contrast directions. Blocking the digit → unit edge erased the tested contrast in all six unit groups. A’s later rival name can also carry a smaller trace of the earlier digit; this does not encode ownership. C’s names precede both digits and cannot carry their later values. Shortlisted later reader heads changed target-versus-other unit attention by only +0.002 to +0.009 in probability mass. Blocking both nominated legs changed 0/128 full-vocabulary next-token correctness labels (path–prompt combinations); masking the established L11H2/L12H1 digit edges changed 64/128, and adding the reverse blocks changed none further. This limits the tested reverse routes, not every possible reverse or redundant path.

**Paper interpretation.** L11H2 is a shared readout head. Which upstream writes make it query-sensitive depends on the note structure. The simple-note L10H3 query edge is strong, while L9H2 carries a robust query signal into the answer position in competitor notes. L10H3 remains contributory through digit keys. Query-sensitive margins are insufficient to overcome the competitor prompts’ slot bias. The study is limited to this model, synthetic templates, and single-digit 4/7 durations; the held-out frames are held out from candidate selection rather than a new corpus.
