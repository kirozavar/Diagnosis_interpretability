# Other digits and digit order

This stage varies the target quantity in four preexisting synthetic bilingual note templates (days, hours, weeks and months). It is **new numeric overlap**, not a fresh-note benchmark; English and Bulgarian templates are matched translations, not independent samples. Tested pairs: 2/8, 3/9, 5/6, 14/41, 14/17. Each amount pair preserves every non-duration input token. 14/41 varies both target note digits; 14/17 varies only the second.

Free greedy generation from the original localized prompt is scored for the exact numeric amount and unit. Intervention readouts are separate next-token tests, never patched end-to-end generation. A position-specific pair is eligible if both original greedy outputs are exact and both clean target digits win against all ten 0–9 digit tokens after the relevant prefix. The first-digit query is the shared space after the duration label. The second-digit query is the first digit of the *known correct* answer, appended (teacher forced). Thus for 14/41, donor grafting at query digit 2 is additionally a change across clean activation contexts with different forced first digits; 14/17 is the clean shared-prefix control for digit 2. At 14/17 position 1 both arms target 1, so a donor-vs-recipient margin or flip is undefined; report top rank of the common target and full vocabulary prediction instead.

For sufficiency, graft clean donor head outputs before output projection into the corresponding answer-query head slices, either separately (L11H2 or L12H1) or together (zero-based indexing). For necessity, set the selected pre-softmax answer-to-note source digit score/s to negative infinity after causal masking. Separate tests block the source digit at the matching position, only the other source digit for multi-digit amounts, or both. Do not equate this with a value-vector ablation; it also redistributes attention weight. All-head nearby space masks are a comparison control. The graph verifies exact zeroed probabilities, valid normalized weights, head replacement equality, and no-op self-graft agreement with clean logits.

Group rows track all ten top-digit counts; per-arm rows include all ten raw logits and full-vocabulary argmax token. Treat winner concentration as conditional on the tested pair, source mask and cue; a stable favorite across some examples is not a universal model prior. With four templates per language and contrast, treat results as descriptive mechanistic replication rather than a population estimate.

```bash
python binding-numbers/test_numbers.py --assets layer-assets --behavior-zip behavior-delivery/Duration_Behavior_and_Patching.zip --validate-data
python binding-numbers/test_numbers.py --assets layer-assets --behavior-zip behavior-delivery/Duration_Behavior_and_Patching.zip
```

Files: `base_templates.tsv` (four selected template IDs listed in code), `graph_support.py` (combined head graft and edge mask graph), `results/summary.json` (clean raw completions and grouped results), `results/groups.csv`, and `results/per_arm.csv`. The behavior archive supplies the frozen prompt and strict scoring implementation; model weights remain separate.
