# Gemma 3 270M: first-name, nearest-name, and ordinal controls

Read the full retrospective analysis in `retrospective/REPORT.md` before the new model runs. Within the original C prompts, focal owner-minus-rival attention and the focal digit key signal correlate at **r=.94 both languages** per note, or **.97 EN/.95 BG** after averaging reciprocal name-swap pairs. After adjusting pair scores for frame and digit order, r=.85/.82. This supports the mass explanation but does not estimate causal mediation. A span’s attention probability is not its value-vector write. The original C behavior chose the first duration on both queries in every note.

The benchmark for two independent uniform guesses restricted to 4 vs 7 is 8/32. The eight original results are tabulated in the retrospective report. None was above the benchmark in a statistically compelling way even under the idealized binomial model; Bulgarian B’s 5/32 is not evidence that the route recovered. Unrestricted greedy generation and repeated wording frames do not satisfy that binomial model.

## Revisit original C: attention-mass intervention and ordinal tokens

| Old C first-key signal, clean-query QK score | English | Bulgarian |
|---|---:|---:|
| Clean | +0.041 | +0.011 |
| Mask the closer rival’s span only at L10H3 focal digit | +0.267 | +0.154 |

The same edge intervention is made in matched recipients and donors and evaluated against the original clean recipient query. The mask renormalizes surviving attention weights. It restores around half the original A first-key effect in English and around three-fifths in Bulgarian, supporting a causal role for the rival edge without establishing that attention mass alone accounts for all of the loss.

The explicit Bulgarian reference subgroup has 16 matched notes (two queries per note). Below, attention is measured from the first source digit, not the answer token. Expanded references add an immediately following course/row noun where present. The nearby control excludes annotated names and reference tokens.

| Clean span, Bulgarian explicit-reference notes | Mean attention mass | Mean token count |
|---|---:|---:|
| Drug owner | 10.2% | 3.0 |
| Drug rival | 6.8% | 3.0 |
| Ordinal cores | 7.8% | 6.2 |
| Expanded ordinal phrases | 16.4% | 7.8 |
| Equal-count nearby control | 8.9% | 6.2 |

| Bulgarian ordinal subgroup: block at L10H3 | Focal first-key shift | Both-key shift |
|---|---:|---:|
| Clean | +0.035 | +0.031 |
| Ordinal core mask | +0.039 | +0.035 |
| Nearby token mask | +0.037 | +0.033 |
| Rival name mask | +0.183 | +0.179 |

The most-attended individual token was BOS in all 16 notes; any ordinal core subword made the top five in 4/16. Ordinal cores are not ignored, but their direct blockade did not weaken the signal more than the nearby-token comparison. The ordinal manipulation is a direct edge test, not removal of the ordinal words from the note. Earlier layers can still use them to change what the head reads or what the name tokens carry. Top token identities, per-note masses and blocked readouts are in `results/previous_C_ordinal_and_edges.csv`.

## New 2×2-style control

32 notes per cell per language, both drug queries per note: **256 notes / 512 prompts**. Every note names aspirin, metformin, and unqueried heparin exactly once. Within language each name has the same token count. A single visible owner in A is unopposed; C/P have two visible names, and Q has three. These are diagnostic template conditions, not an isolated factorial effect holding causal visibility, lexical wording, and distance constant.

| Language + cell | Owner wins | First-name wins | Nearest-name wins | Focal fixed-Q key shift | L11H2 both ranks | Greedy both correct vs 8/32 |
|---|---:|---:|---:|---:|---:|---:|
| English A | 32/32 | 32/32 | 32/32 | +0.528 | 19/32 | 4/32 (-4 vs 8) |
| English C | 23/32 | 23/32 | 9/32 | +0.044 | 1/32 | 0/32 (-8 vs 8) |
| English C′ | 32/32 | 0/32 | 32/32 | +0.287 | 8/32 | 1/32 (-7 vs 8) |
| English C″ | 10/32 | 2/32 | 20/32 | +0.050 | 1/32 | 2/32 (-6 vs 8) |
| Bulgarian A | 32/32 | 32/32 | 32/32 | +0.307 | 19/32 | 20/32 (+12 vs 8) |
| Bulgarian C | 24/32 | 24/32 | 8/32 | +0.010 | 3/32 | 2/32 (-6 vs 8) |
| Bulgarian C′ | 30/32 | 2/32 | 30/32 | +0.176 | 5/32 | 1/32 (-7 vs 8) |
| Bulgarian C″ | 12/32 | 1/32 | 19/32 | +0.007 | 0/32 | 0/32 (-8 vs 8) |

A = owner first and nearest; C = owner first, rival nearest; C′ = rival first, owner nearest; C″ = rival first, unqueried third nearest. The owner in C″ is neither shortcut choice. The complete owner/rival/third masses, name-swap contrasts, exact extraction outputs, and descriptive chance comparisons are in `results/`.

C′ rejects a hard first-name rule (correct owner 32/32 EN, 30/32 BG). C″ favors the nearest unqueried name (20/32 EN, 19/32 BG) much more often than the initial rival (2/32 EN, 1/32 BG), although the grammatical owner still wins some notes. This supports a preference for proximity that wording can override, not a pure nearest-name rule.

The new A Bulgarian result is the exception to the 8/32 comparison: 20/32, versus 11/32 on the same baseline notes without the appended incidental heparin mention. Nine matched Bulgarian notes improve and none worsen; in English one worsens and none improve. The L10H3 focal owner mass is unchanged by that future mention. This sensitivity argues against a broad claim that the model is always at chance even on basic prompts, or that its early head alone sets performance.

## Reproduce

Use FP32 base Gemma 3 270M ONNX revision `f432e832a60ad22394057c85d45ed5007da3f571`, checksum `4bd26817fda6245bd28674bd967e19095ac18486e5b8580e0a8a9d06fd3aa220`. The assets folder contains `model.onnx`, `config.json`, and `tokenizer.json`.

```bash
pip install numpy onnx==1.20.1 onnxruntime==1.24.4 tokenizers==0.22.2 matplotlib
python run_factorial.py --assets /path/to/assets --inputs data/inputs.json --previous previous/data/inputs.json --prereg PREREGISTRATION.md --out results
python report.py results README.md
python retrospective/analyze.py --prior previous --out retrospective
python plot_factorial.py results First_vs_Nearest.png
```
