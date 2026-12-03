# Diagnosis interpretability

Mechanistic interpretability experiments on medication-duration extraction in synthetic Bulgarian and English clinical notes, using **Gemma 3 270M and 1B base**. This is a research prototype, not a clinical system. There are no real patient records, model checkpoints, or credentials in the repository.

## Main results

- **270M:** Duration copying works more reliably than matching a duration to the drug asked about. Digit-swap patches identified copy heads; query-swap attribution found a partly distinct query-reading path. Centered steering recovered some ordinal prompts but no new hard clause cases.
- **1B:** In zero-shot testing on the original hard-clause panel, unrestricted greedy answers were correct for both queries in **10/16 notes per language**. The three-example prompt reduced this to **1/16 English and 0/16 Bulgarian**, while improving abstention on a separate missing-duration panel. The samples are small and template-dependent.
- **Name roles in 1B:** The residual sweep transferred role-associated differences to a downstream key most strongly around input L10. Rival-name states suppressed the signal more than owner states boosted it. Targeted cue masks did not identify a causal reader of an individual clause word; donor position and preceding context remain confounds.

## Where to start

| Stage | Report and reproducibility |
| --- | --- |
| Synthetic Bulgarian pilot and bilingual SAE analysis | [Pilot](experiments/pilot/README.md) · [Bilingual SAE](experiments/duration-sae/README.md) · [All MLP layers](experiments/mlp-layer-sweep/README.md) |
| 270M baseline, residual sweep and copy route | [Behavior](experiments/duration-behavior/README.md) · [Residual sweep](experiments/residual-sweep/README.md) · [Handoff](experiments/attention-handoff/README.md) · [Copy and binding](experiments/copy-and-binding/README.md) |
| 270M ownership and language controls | [Key trace](experiments/binding-key-trace/README.md) · [Proximity](experiments/binding-shortcuts/README.md) · [First/nearest](experiments/first-vs-nearest/README.md) · [Matched suffixes](experiments/translation-matched-suffixes/README.md) · [QK/OV](experiments/head-read-write/README.md) · [Rival block](experiments/binding-rival-priority/README.md) |
| 270M query-swap search and steering | [Query discovery](experiments/query-discovery/REPORT.md) · [Uniform gain](experiments/query-steering/REPORT.md) · [Query-centered gain](experiments/query-centered/REPORT.md) |
| 1B baseline, copy and binding circuits | [Mechanism report](experiments/scale-binding/MECHANISM_REPORT.md) · [Reproduce](experiments/scale-binding/REPRODUCE.md) |
| 1B source-name residual sweep and error analysis | [Name-role report](experiments/name-role/REPORT.md) · [Reproduce](experiments/name-role/REPRODUCE.md) |

This draft includes the instrumented scripts, synthetic pilot and bilingual cases, reports, and selected summary tables. Large frozen input panels, raw activation dumps, and large per-example outputs are not vendored in this draft; some reproduction commands reference those supplemental files. For commands that specify an archive root, start in `experiments/` unless that experiment's instructions say to enter its own directory. Each report documents its own metric and split. In particular, restricted candidate-digit margins and attention ranks are not unrestricted answer accuracy, and the 25% both-query benchmark assumes independent random choices between the two supplied digits.

Download the pinned model and tokenizer separately using the per-experiment instructions. No 4B experiment was run.
