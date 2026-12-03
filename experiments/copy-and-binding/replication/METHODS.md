# Fresh bilingual replication

Twelve independent synthetic case templates were constructed in English and Bulgarian (three each for days, hours, weeks and months). Each template generates two notes that differ only by a target-treatment digit, 4 versus 7; doses, unrelated dates/times, follow-up, and symptom timings stay fixed. These notes are fictional and not treatment instructions. The script reuses the earlier study's frozen zero-shot wording and tokenizer. It validates that the complete input pair differs at exactly one token, the source digit, and that this token bears the same vocabulary ID as the desired next digit. The intervention query is the last token of the identical completion prefix, the space (▁) after the localized duration label/colon. The negative control masks the space immediately before the source digit.

For clean behavior, unrestricted greedy generation starts from the actual localized prompt, before any shared space was appended; scoring uses the prior study's strict standalone amount/unit parser. Separately, clean next-token preference is evaluated at the common prefix for the two candidates, 4 and 7. A pair is labeled eligible only if both clean greedy answers are semantically exact and both restricted digit margins are positive. All eligible and ineligible rows are preserved; primary interpretation uses the eligible subset; the full set is a sensitivity analysis.

- Sufficiency: patch reciprocal clean donor head output slices at the final position, before output projection, into recipients. Both heads patched jointly are clean donor activations from their original runs, not natural sequential recomputation under an intervention.
- Necessity: set selected source digit -> final-position pre-softmax scores to negative infinity after causal masking. This zeroes each selected probability and renormalizes surviving keys. This is not a value-vector ablation; it also changes competing weights at that query/head.
- The layer/head labels are zero based. Tests include L11H2, L12H1, their combination, L11H3 as a comparison head, plus all heads at both layers and a nearby-space edge mask. Verification checks exact selected probabilities of zero, valid normalized attention probabilities, untouched heads at the first changed layer, and exact or numerically negligible self-patch error.
- Neither intervention is a complete behavioral test: the readout is the 4-versus-7 logit difference, not patched free greedy output, unit selection, or drug binding. Cross-language agreement here concerns the same digit pair and a single prompt family, not universal multilingual extraction.

From the workspace root with pinned dependencies:

```bash
python binding-replication/replicate.py --assets layer-assets --behavior-zip behavior-delivery/Duration_Behavior_and_Patching.zip --validate-data
python binding-replication/replicate.py --assets layer-assets --behavior-zip behavior-delivery/Duration_Behavior_and_Patching.zip --threads 4
```

The previous behavior archive supplies the prompt/score parser. Summary and arm-level CSV files are written under `binding-replication/results`. EN runs before BG; output checkpoints are written after each language.
