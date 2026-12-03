# Experiment 2: bilingual treatment-duration deletion

This is a continuation of the Gemma Scope synthetic clinical-note pilot. It uses 20 newly written synthetic cases, two matched language versions per case and two input variants per language: full vs deletion of the exact annotated treatment-duration span and its preceding space. Doses, other amounts, symptom times and subsequent text remain unchanged. The corpus is balanced over days, hours, weeks and months (5 cases each) and includes both digit (11) and word (9) forms. No real patient notes or model-generated predictions were used.

## Results at a glance

| Layer-9 SAE comparison (mean cosine) | Matching translation | Different case | Different case, same unit |
|---|---:|---:|---:|
| Mean activations inside original duration span | .589 | .439 | .431 |
| Signed deletion effect on next 4 aligned lexical tokens | .085 | .046 | .043 |
| Signed deletion effect on last aligned lexical token | .114 | .024 | .019 |

- Phrase vectors were more similar in matched bilingual translations, with 5 shared IDs among their 10 strongest mean-activation features (7 for max pooling). Matching lexical content alone was not ruled out: the matched cases also share amounts, medications and surrounding meaning. Matching was still better for spelled-out numbers (.530 vs .458 for span means, .101 vs .045 for immediate suffix edits, exploratory n=9).
- There is **no corresponding duration-token vector** in the deleted version. The edit comparison uses the *same* token ID and character span relative to the unchanged suffix. Deletion effects were substantially weaker than local span similarities. With 12 discovery cases and 8 held out, held-out mean signed-delta cosine was .069 vs .040 immediately downstream and .159 vs .066 at the last lexical token.
- **#130** fired somewhere in all 20 BG and all 20 EN treatment-duration spans; high responses occur on units such as `дни`, `days`, and `hours`. **#483** frequently peaked on `за` / `for`, which is not sufficient evidence for time semantics. Examples of language-skewed candidates include **#367**, whose immediate suffix activation rose in 5/8 Bulgarian holdout cases and never changed in the English holdout.
- **#599** was the most consistent downstream candidate, but it changed in the opposite direction from a simple “duration present” marker. Its mean activation over the next four tokens was higher **after deletion** in 8/8 held-out notes in **each** language (average full-minus-deleted change −8.97 BG; −19.77 EN); at the last aligned token, it was lower in the full version in 7/8 BG and 8/8 EN. It also activated somewhere in all 40 original treatment-duration spans.
- When I separately inspected five labeled **symptom-duration** phrases per language, both #599 and #130 fired on all five even after removal of the medication duration. These candidates are not specific to treatment durations. #642 also showed a shared next-token decrease in the full version (5/8 BG, 7/8 EN), but it did not activate inside any English medication-duration span. The strongest candidate shared *increase* found during discovery (#1249) did not replicate.

## What was measured

[Gemma 3 270M FP32 ONNX](https://huggingface.co/onnx-community/gemma-3-270m-ONNX), with the published [Gemma Scope 2](https://huggingface.co/google/gemma-scope-2-270m-pt) width-16,384 medium-sparsity JumpReLU SAE at the layer-9 decoder block output. The same pinned weights/hook as the pilot ran locally on CPU. Only SAE activations are analyzed and exported; raw residuals are transient inputs to the SAE encoder. The contextual input is the clinical note itself, without an extraction prompt. Pooling is per token span, and downstream vectors are signed full-minus-deleted. All 594 checked unchanged prefix tokens had exactly equal SAE values under the edit.

Feature candidates were selected from 12 discovery cases and checked on 8 different cases, with each bilingual pair kept together. “Different case” is all off-diagonal BG↔EN matches; “same unit” restricts those matches to the same annotated hour/day/week/month unit. Matching cannot isolate which retained properties drive alignment. Deleting a phrase changes token positions and the sentence; it does not prove that a latent causes extraction or that it represents duration abstractly. Signed-delta cosine and uncorrected shuffle results are descriptive on this small, synthetic material.

**Next test:** Keep amount, unit, note length and token positions as steady as possible while reassigning the very same duration from medication to symptom or another drug. Use equal-length neutral replacements as a second control. Compare the candidate deltas on matched unchanged tokens before trying feature ablation.

## Files and reproduction

- `cases.jsonl`: all 40 annotated notes, their deleted variants, exact character offsets, units and number form.
- `results/token_sae.npz`: token-level nonzero SAE values as COO arrays (`token_index`, `feature_index`, `activation`). All omitted entries are zero; `token_metadata.jsonl` maps global token rows to note/language/variant, offsets, token pieces and regions. `alignment.jsonl` shows which tokens entered each contrast.
- `results/edits.npz`: dense matrices of pooled SAE features for the duration span and paired downstream positions. `ids` and `langs` identify rows. Positive/negative downstream matrices keep variants separate.
- `results/report.md`, `metrics.json`, `selected_features.csv`: bilingual comparisons and discovery/holdout candidate checks. `feature_token_examples.json` and `distractor_check.json`: representative token and symptom-duration checks.

Run from this directory on Python 3.12 with curl, CPU and at least 4 GB of free working storage. Published model weights are downloaded with SHA-256 verification; no weights are in the archive.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_assets.py
python collect_edits.py
python analyze_edits.py --data cases.jsonl --activations results/edits.npz --out-dir results
python inspect_features.py --ids 599 642 483 130 487 369 367 --out results/feature_token_examples.json
python distractor_check.py
python plot_edits.py
```
