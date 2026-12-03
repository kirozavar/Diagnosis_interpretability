# Drug-name attachment versus proximity in Gemma 3 270M

**Main finding:** On competing-name prompts, L10H3 often attends more to the true owner than to the closer rival, but this mostly disappears in the L11H2 digit-key readout. Name attention is not the same as a usable drug-duration binding.

256 synthetic notes (32 per condition per language), each queried twice for 512 prompts. Aspirin/metformin and 4/7 were counterbalanced. Within language, the drug names have matched token counts (English one token each; Bulgarian three). The Bulgarian notes were written in Bulgarian rather than mechanically translated; no independent native-speaker check was obtained. Candidate names and digits were identified by tokenizer offsets. See `PREREGISTRATION.md` and `results/frozen_inputs.json` for the outcome rules and pre-inference hashes.

## 1. L10H3 drug-name attention at the source digit

The primary unit is the note and only the first source digit is diagnostic in C. Attention is summed over every subword of each name; both queries from the same note yield identical L10H3 name attention.

| First source digit | English | Bulgarian |
|---|---:|---:|
| A: mean mass on owner, no visible rival | 22.5% | 21.8% |
| B: first digit before both names | 0% on either name | 0% on either name |
| C: correct owner beats visible, closer rival | 23/32 | 24/32 |
| C: mean mass on owner / rival | 12.2% / 9.0% | 9.9% / 7.7% |
| D: mean mass on owner, longer gap | 15.1% | 10.4% |

**Preregistered C decision:** English **mixed** (23/32, one below 75%); Bulgarian **attachment over nearest-preceding** (24/32, exactly 75%). The rival won the remaining 9 and 8, respectively. Neither result fits a hard nearest-preceding rule. The one-note difference at the cutoff is not evidence that Bulgarian and English use different mechanisms. The bootstrap intervals from only eight frames are descriptive and wide.

Exploratory breakdown: in English, clause frames and explicit ordinal/course-reference frames score **12/16** and **11/16**. In Bulgarian, they score **8/16** and **16/16**. This points to sensitivity to wording, especially explicit reference cues in Bulgarian, not a demonstration of context-independent semantic binding. These frame families vary in several ways, so this is not an isolated causal test of a particular cue. The correct owner is also the first named drug in the focal C notes; C alone cannot exclude an earliest-name heuristic. An informative next control would make both the first and the nearest drug mentions belong to the distractor while keeping the grammatical owner unambiguous.

B cannot test literal lookahead at the digit. The first digit sees neither name and the second sees only the wrong earlier name. Own-name attention is exactly zero at both source digits; the first digit’s candidate key is bitwise unchanged by the downstream name swaps. At the second digit, the wrong earlier name can affect its key.

## 2. L11H2 digit keys, same query in both conditions

Each score below substitutes the two same-position digit keys from the name-swapped note into the original L11H2 query. Positive favors the newly correct digit in that swapped note. The drug names are the only changed input tokens.

| Mean donorward QK score shift | English | Bulgarian |
|---|---:|---:|
| A (both keys) | +1.086 | +0.502 |
| B (both keys) | -0.246 | -0.158 |
| C (both keys) | +0.062 | +0.006 |
| D (both keys) | +0.801 | +0.384 |

C retains only **5.7% EN / 1.2% BG** of the signed baseline score. The focal first-key term alone drops from +0.513 to +0.041 EN and +0.253 to +0.011 BG. B’s negative result is entirely from the second digit (-0.246 EN, -0.158 BG), not evidence of future-name encoding.

By A→D, first-digit owner attention falls in 32/32 matched design cells in each language, and fixed-query key sensitivity weakens even without a competing prior name. This is a joint distance-and-wording comparison, not a pure distance intervention: the gap text and local clause structure also change. The Bulgarian raw token gaps are longer, so cross-language magnitudes should not be treated as distance-matched.

## 3–4. Digit-attention rank and unrestricted behavior

Both-query metrics count one note only if both queries are right. The behavioral endpoint is an exact amount and unit from greedy generation, not a forced 4-versus-7 comparison.

| Condition | L11H2 both ranks, EN / BG | Greedy both correct, EN / BG |
|---|---:|---:|
| A | 19/32 / 19/32 | 5/32 / 11/32 |
| B | 0/32 / 3/32 | 0/32 / 5/32 |
| C | 0/32 / 3/32 | 0/32 / 0/32 |
| D | 2/32 / 7/32 | 4/32 / 2/32 |

In **every C note in both languages**, querying either drug produced the same exact, well-formed amount and unit: the first duration. The first-owner query was right in 32/32 notes and the other query in 0/32 per language. This is a query-insensitive first-duration fallback on C, not a formatting failure. Bulgarian B nevertheless solved both queries in 5/32 notes despite no L10H3 lookahead, consistent with some downstream or parallel recovery.

The collapse in C is already visible at the fixed-query key readout. That rules out a story where C succeeds through L11H2 and fails only at the final output. It does not by itself separate a weak L10H3 value write from a weak L11 key projection, other changes in the intervening residual, or additional routes. B can reveal downstream recovery despite the causal mask, but any such recovery is not this head looking ahead at the digit.

## Reproduce

Use the base FP32 ONNX model, pinned revision `f432e832a60ad22394057c85d45ed5007da3f571`, checksum `4bd26817fda6245bd28674bd967e19095ac18486e5b8580e0a8a9d06fd3aa220`. The assets folder must contain `model.onnx`, `config.json`, and `tokenizer.json`.

```bash
pip install numpy onnx==1.20.1 onnxruntime==1.24.4 tokenizers==0.22.2 matplotlib
python run_probes.py --assets /path/to/assets --records data/inputs.json --prereg PREREGISTRATION.md --out results
python summarize.py results
python plot.py results/summary.json Binding_vs_Proximity.png
```
