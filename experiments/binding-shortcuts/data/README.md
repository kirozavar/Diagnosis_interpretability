# Synthetic bilingual shortcut benchmark

Generate with:

```bash
python binding-shortcuts/data/make_inputs.py --assets layer-assets
```

This produces `inputs.json` (512 tokenized prompts from 256 distinct notes) and `audit.json`. All notes and dosages/durations are fictional descriptions, not treatment recommendations. The Bulgarian templates were drafted in Bulgarian to keep interpretation natural; they were not independently native-vetted.

Each language-condition cell contains eight wording frames crossed with both medicine identity assignments (aspirin/metformin) and both amount assignments (4/7 days). Each note carries both questions. Frame IDs 0–7 are local to the language and condition. Four notes within each frame are related variants, not independent samples.

The audited token geometry at the first note digit:

| Cell | Relation to focal digit | Interpretation |
|---|---|---|
| A | Own name immediately before; no preceding rival | Local binding is supported by causal order and proximity. |
| B | Actual owner follows each own digit; no prior names at the first digit | Name identity cannot affect the earlier digit state through a causal decoder. At digit two, the first drug (the rival) is available, but the true owner still follows. |
| C | Own name precedes a competing name, which is closer to the first digit; both names before both digits | The first four frames use explicit main-clause attachment or a subordinate/concessive contrast; the last four use separate course/list references. The intervening name is not the semantic owner of the first quantity. |
| D | Own name before a long explanatory passage followed by the focal duration; no prior rival | Separates owner distance from preceding-rival interference. English gap is 23–31 tokens; Bulgarian gap is 41–49, so raw distance and language are not matched. |

The gold owner is the name used at a given medicine/duration slot, not the nearest mention. Character spans are relative to the note (Unicode code-point offsets, end exclusive). Token positions are absolute in the final BOS-prefixed model input. The final query cue is a single whitespace token (▁) immediately before the numeric answer. `key_peer` swaps both displayed medicine strings while the question, numeric positions and all other tokens remain fixed. Its owner for the same query changes slots. `query_positions` identifies the same-note query swap. `key_context` records which mention is available to each digit under causal attention, its nearest preceding mention, and the token distances.

All conditions deliberately change sentence wording, so A–D contrasts compare families rather than being exact cross-condition edits. The strongest token-matched causal evidence is within-condition name or query swaps. The C design mixes constructions, but its clause and course-order wording provide legitimate cues and are not intended to exhaust natural drug binding.
