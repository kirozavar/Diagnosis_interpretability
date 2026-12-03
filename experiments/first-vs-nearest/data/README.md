# First-versus-nearest duration benchmark

```bash
python binding-factorial/data/make_inputs.py --assets layer-assets
```

The generator writes 256 fictional bilingual notes and 512 aligned prompts into `inputs.json`, with token-position assertions summarized in `audit.json`. Eight wording frames per language × cell are crossed with both orders of the two queried drug identities and both assignments of 4 and 7 days. Each note is queried for aspirin/аспирин and metformin/метформин. Heparin/хепарин is an unqueried name mentioned exactly once in every note, as are the two queried drugs. These are synthetic clinical-text descriptions, not medication guidance; Bulgarian phrasing was not independently native-vetted.

The first numeric duration is always the focal digit. Let **a** be its semantic owner, **b** the other queried medicine (owner of the second duration), and **c** the fixed unqueried medicine. The generator verifies the complete order of name mentions before the focal digit:

| Cell | Visible order | First | Nearest |
|---|---|---|---|
| A | a | owner | owner |
| C | a, b | owner | queried rival |
| P (C′) | b, a | queried rival | owner |
| Q (C″) | b, a, c | queried rival | different, unqueried medicine |

A and C adapt the prior shortcut frames by adding the incidental third name after both durations. P establishes the older course with b before the later course with a, and the third name follows both durations. Q adapts the P narrative by interposing a clearly incidental third mention before the first duration. Relative clauses and explicit first/second, earlier/later, active/completed references disambiguate attachment; the unqueried medicine never owns either recorded duration.

Name swaps (`key_peer`) preserve the note digit positions, the exact queried name, the incidental name, and all non-owner-name tokens. The same-note paired query changes only the requested medicine tokens. Mention spans are represented by absolute BOS-prefixed tokenizer positions and note-relative Unicode character offsets. Within each language all three names have equal length in context (English one token, Bulgarian three), verified over every generated note. `mentions` and `source_token_positions` are ordered [a,b,c], not appearance order; the fixed third has `owner_slot: null`. Use the first two positions for queried-owner-only operations. `key_context` provides first and nearest identity, causal availability, and distance for each digit. Each template frame is a cluster of related notes, not an independent trial per prompt.

This is a **structured diagnostic, not a fully controlled factorial estimate of primacy and recency**. The cells deliberately vary surface wording, how many names are causally visible (1, 2, 2, 3), and Q's nearest phrase is unqueried rather than b. Consequently, behavioral differences across A/C/P/Q can be consistent with first/nearest use but cannot identify its effect in isolation. Within-note query swaps and within-frame exact name swaps provide the strongest aligned intervention comparisons. Owner distances and input lengths also differ between languages.
