# Archived bilingual single-drug copying control

The exact earlier clean panel has 12 note templates per language, with paired 4/7 amounts (24 prompts each, 48 total). These are the prompts from `binding-replication/fresh_pairs.tsv` and the earlier raw completions from its archived summary. `prepare.py` imports the exact localized zero-shot prompt function from the frozen behavior archive, reconstructs the tested amount order, verifies every source digit and answer boundary against the historical token positions, and preserves each archived generation. The original clean unrestricted replay was **24/24 English and 24/24 Bulgarian** with the correct number and unit.

`raw_prompt_ids` end in the original colon; `ids` include one extra standalone space solely as the shared runner's teacher-forced **diagnostic** input. It must not be used as initial context for the unrestricted generation. The primary gain is applied only if the unmodified model naturally produces that standalone space; the colon and all subsequent positions are unmodified. Scoring separately checks that the complete unforced first line parses to the expected amount and semantic unit, using the original archive parser. Archive byte equality is also checked; a forced-prefix logit margin is not behavioral accuracy.

```bash
python query-steering/single/prepare.py --assets layer-assets
flock /tmp/binding-gemma.lock python query-steering/run.py \
  --inputs query-steering/single/inputs.json --out query-steering/single/results \
  --graph query-steering/gemma_gain.onnx --batch 24 --threads 3
python query-steering/single/score.py
```

All notes are synthetic. This is a fixed, already-solvable 4-versus-7 control, not a population-wide test of language robustness or copying arbitrary multi-digit quantities. There are paired variants per note template, not 24 unrelated observations per language.
