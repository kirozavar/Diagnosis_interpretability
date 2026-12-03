# Single-drug copying under answer-space gain steering

The full 12-setting grid ran on the exact archived bilingual single-drug prompts. At `(L9H2,L12H1)=(1,1)`, every raw unrestricted continuation exactly reproduced the archive: English 24/24 and Bulgarian 24/24 for both number and unit. All 48 initial colon predictions independently generated the standalone answer-space token, so every example was eligible for the intervention without forcing any token. Cached and no-cache diagnostic margins agreed within 9.54e-6.

| L9H2 gain | L12H1 = 1 EN/BG | L12H1 = 0.5 EN/BG | L12H1 = 0 EN/BG |
|:--|:--|:--|:--|
| 1 | 24/24, 24/24 | 24/24, 24/24 | 24/24, 23/24 |
| 1.5 | 24/24, 24/24 | 24/24, 24/24 | 24/24, 23/24 |
| 2 | 24/24, 24/24 | 24/24, 24/24 | 24/24, 21/24 |
| 3 | 24/24, 24/24 | 24/24, 24/24 | 21/24, 19/24 |

All settings with L12H1 gain 1 or 0.5 reproduced **all** raw output strings. When L12H1 was zero, the 13 incorrect generations across settings still had a **positive correct-minus-rival 4-versus-7 margin** at the answer space. They were beaten by other full-vocabulary alternatives: the generated amounts were 12, 14, or 16 rather than substituting the other tested single digit. In one Bulgarian note, the model emitted the separate 14-day follow-up distractor despite an actual course of 4 or 7 weeks. This is why a two-candidate margin cannot certify unrestricted copying.

Outputs: `results/per_prompt.csv` (raw common runner data), `results/exact_scored.csv` (original archive parser and exact replay comparison), `results/exact_summary.csv` / `results/exact_summary.json`, and `results/audit.json`. This is a fixed synthetic single-drug control, not a population-wide language evaluation.
