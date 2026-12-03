# Frozen bilingual behavior gate

`inputs.json` contains 1,696 raw prompts: 848 zero-shot and the same 848 with a fixed three-example prefix. The evaluation note and query are identical between a zero/few-shot pair; the only prompt change is the demonstration prefix. All prompts end at the colon without a trailing/forced answer token.

| Cohort | Notes per language | Prompts per shot, both languages |
|:--|:--|--:|
| Factorial A, C, P (C′), Q (C″) | 32 per condition | 512 |
| Original A and C | 32 per condition | 256 |
| Archived explicit and no-duration singles | 20 per condition | 80 |

All two-drug notes get both queries, balanced identity order and digit order. In each original and factorial C cell per language, there are exactly 16 clause-attachment notes and 16 ordinal/course-order notes; neither should be hidden by averaging. Both archived single variants use the exact prior synthetic notes and labels; no-duration comes from deleting just the annotated medication-duration phrase while retaining real note distractors. `optional_fresh_single.json` holds 96 additional already-solvable positive-control prompts, not part of the primary 1,696.

The three invariant demonstrations illustrate (1) choosing the second medicine's duration, (2) choosing the first medicine's duration, and (3) returning NONE when only unrelated symptom time is available. The order and content roles are parallel in EN/BG. Every demonstration entity is absent from evaluation notes (including optional fresh controls), demonstration note wording is distinct, and the maximum shared contiguous note wording is two English words and three Bulgarian words. Prompt scaffolding is intentionally shared. These demonstration sets were frozen before full evaluation, not tuned to success on evaluation results.

IDs distinguish original versus factorial and single cohorts. `shot=0|3` is numeric; `shot_mode` is a string. `cohort, lang, condition, family` support grouped reporting; `note_id` is stable across both queries and shots. `target_slot` denotes semantic duration slot, not query order. Exact truth fields are `expected_amount` and canonical `expected_unit`, or `expected_none=true`. `expected_surface` is an example of a localized exact answer, not the only permitted spelling. `audit.json` exposes the exact demo strings and expected group counts.

Regenerate from the restored exact factorial archive:

```bash
python scale-binding/data/make_gate_inputs.py --factorial scale-binding/data/reference/factorial_inputs.json
```
