# Does removing the rival rescue actual answers?

The original synthetic C prompts (32 notes per language, both drug queries) are unchanged; only the focal first digit’s user-specified rival write at L10H3 is manipulated. The model generates freely from the actual answer label with the same intervention active at every decoding step. An exact answer must match the requested amount and unit. Both ranks means L11H2 attends more to the requested digit than the other digit for both queries. Gold annotations select the rival span; this is a causal diagnostic, not deployable extraction.

| Language | Arm | Both L11H2 ranks | Both greedy answers | Correct queries: first / second drug | Mean read-log-ratio shift | Mean final margin shift |
|---|---|---:|---:|---:|---:|---:|
| en | clean | 0/32 | 0/32 | 32/32 / 0/32 | +0.000 | +0.000 |
| en | rival_edge | 1/32 | 0/32 | 32/32 / 0/32 | +0.136 | +0.099 |
| en | rival_value | 1/32 | 0/32 | 32/32 / 0/32 | +0.130 | +0.094 |
| en | nearby_edge | 0/32 | 0/32 | 32/32 / 0/32 | +0.002 | +0.002 |
| bg | clean | 3/32 | 0/32 | 32/32 / 0/32 | +0.000 | +0.000 |
| bg | rival_edge | 6/32 | 0/32 | 32/32 / 0/32 | +0.086 | +0.082 |
| bg | rival_value | 6/32 | 0/32 | 32/32 / 0/32 | +0.083 | +0.080 |
| bg | nearby_edge | 3/32 | 0/32 | 32/32 / 0/32 | +0.005 | +0.008 |

The score arm masks the specified attention logits before softmax, redistributing probability. The value arm zeros only those tokens’ weight in the value sum after softmax, preserving all other weights. The control hard-masks an equal count of nearby tokens outside either name and the source digits; it is not attention-mass- or semantics-matched. The attention log ratio is exactly the raw L11H2 pre-softmax difference for two visible digits. The final logit margin is restricted to their two token IDs after the conventional answer space. Neither is the same as free generation.

The greedy implementation uses a causal earlier-logit shortcut and checks it against true unextended forward passes. Clean generated strings and digit-rank signs match archived C. The behavioral endpoint is separate from the note-name-swap L11 key score from the preceding study. `frame_block_bootstrap.json` reports descriptive wording-frame-cluster bootstrap intervals over eight templates; exact arithmetic counts, not the bootstrap, are primary.
