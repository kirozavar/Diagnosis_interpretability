# Bulgarian clinical-note interpretability pilot

**Result:** Gemma Scope 2 latents carry a detectable signal for whether dose and treatment-duration text is present, but note-level clusters mostly reflect writing templates. The frozen note-level probes fail when the same values are reassigned to a different drug. The final-query raw residual has a promising but small duration-ranking signal on that harder control.

## Dataset

- **384** entirely synthetic Bulgarian clinical notes across **96 matched cases**. Each case has four variants: neither field, dose only, duration only, both. A target drug is present in every note; a negative means the relevant field is absent **for that target**, not necessarily absent from the whole note. Unrelated doses, symptoms, follow-up times, lab values and other numeric distractors are included.
- **256 training notes** across 8 writing-template families and **128 holdout notes** across 4 unseen families. Each split is balanced; the holdout has 64 positives and 64 negatives for each target field. Original examples record verified character spans for the drug and any present fields.
- **128 extra holdout notes** derived from the 32 held-out cases form a binding stress test. All four variants retain the same word and punctuation inventory and the same queried drug. Swapping the two drug names changes which drug the unchanged numerical evidence belongs to. No refit or threshold tuning on this set.

## Model and methods

- Pretrained **Gemma 3 270M** (non-quantized FP32 [ONNX export](https://huggingface.co/onnx-community/gemma-3-270m-ONNX)), CPU inference, decoder-block index 9 residual after the MLP residual addition. The experiment exposes that tensor by pruning downstream nodes, leaving its computation intact. [Gemma Scope 2](https://huggingface.co/google/gemma-scope-2-270m-pt) 16,384-feature medium-sparsity JumpReLU SAE (published L0 ≈60). Encoder parameters and asset revisions are pinned in `download_assets.py`; no remote inference API is used.
- The model sees each note followed by a fixed Bulgarian question naming the target drug. Readouts: note tokens only (mean raw residual, featurewise max SAE), and the same final question-suffix token for both representations. Note-token representations precede the question in this causal model, so they do not condition on the query suffix; final-token representations do. The text baseline is a character 2–5-gram TF-IDF model on the note alone.
- L2-normalized inputs; fixed logistic regression probes (`C=1`, threshold 0.5). K-means (`k=4`, 20 initializations, fixed seed) fits original training embeddings without labels; held-out assignments are compared to category, drug surface form and template family. Matched-pair scores compare the positive with the negative for the same case while holding the other field fixed (64 comparisons from 32 original held-out cases per target).
- Hook checks: **28,818 note tokens**, observed mean **63.11 active SAE features/token**. Sampled reconstruction residual squared error was **11.48%** of a decoder-bias-only reconstruction's error. This checks scale and hook plausibility, not equality with a separately run Transformers reference.

## Held-out results

| Note representation | Dose F1 | Dose sens. / spec. | Duration F1 | Duration sens. / spec. |
|---|---:|---:|---:|---:|
| Character TF-IDF | .960 | .938 / .984 | .962 | 1.000 / .922 |
| Raw residual mean | .715 | .688 / .766 | .598 | .453 / .938 |
| Max-pooled SAE | .809 | .859 / .734 | .795 | .938 / .578 |

**Clusters:** For max-pooled SAE activations, adjusted mutual information was **.440 with template family**, **.193 with drug surface form** and **−.021 with the four presence labels** (condition ARI **−.012**). Raw residual means behaved similarly. These clusters did not discover the four labels.

**Features:** Selected on training edits, then checked on holdout. Dose latent **#3440** peaked on a target-dose span in **64/64** positive notes and was stronger after the dose edit in **59/64** matched comparisons. Common peaks include `мг`, `mg` and fragments of tablets/capsules. Duration latent **#3201** often peaked on days/hours and intersected target evidence in **37/54** positive notes where it fired. Another high-ranking duration latent, **#285**, always peaked at a period in these positive notes. That punctuation example is a warning that matched edits still reward surface artifacts.

### Same words, different drug

| Frozen readout | Dose pair ordering | Duration pair ordering |
|---|---:|---:|
| Character TF-IDF | 31/64 (48%) | 26/64 (41%) |
| Raw residual, note mean | 30/64 (47%) | 33/64 (52%) |
| SAE, note max | 29/64 (45%) | 23/64 (36%) |
| Raw residual, final query token | 23/64 (36%) | 58/64 (91%) |
| SAE, final query token | 30/64 (47%) | 45/64 (70%) |

Chance ordering is 50%. The final-query duration result is a **within-pair ranking** result, not calibrated classification: raw duration AUROC across all examples is .579, sensitivity at the fixed threshold is 2/64, and the mean paired probability gap is only +.000072. Final-query SAE duration AUROC is .558. This exploratory result could depend on the wording and position of evidence; related pairs are not independent. Most notably, the note-max SAE duration probe calls **128/128** control notes positive, so its .667 F1 hides **0% specificity**.

![Three-panel result chart](results/gemma_scope_results.png)

## Interpretation and next test

These are probes of **presence**, not evaluation of Gemma's generated answers, exact-value extraction or drug-name extraction. SAE features and clusters are correlational, not identified causal circuits. Note pooling differs between raw and sparse and can affect their relative scores. The control is also a new template distribution, so failures are not attributable exclusively to drug binding. This is one seed, 32 held-out base cases, one layer and a synthetic corpus; it is not clinically validated.

The next useful experiment is to train on varied drug swaps and test on **unseen formulations and drugs**, with identical value cues and counterbalanced positions. Measure exact value + source span against a lexical/proximity baseline. Probe the query-conditioned residual across layers and only then ablate candidate latents on a held-out task that Gemma demonstrably performs.

## Reproduce

Python 3.12/Curl, CPU, roughly 4 GB of free working storage for the model plus temporary ONNX graph and dependencies. Read the upstream Gemma use terms linked in the ONNX model card. No weights are committed or bundled.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
./run.sh
```

The two corpora and the measured outputs are included. `results/note/` and `results/query_last/` contain full probe metrics, counterfactual ordering, cluster compositions and held-out assignments. `results/binding_control_*.json` contains the drug-swap outcomes; `results/feature_audit.json` includes feature IDs, token context and overlap counts. Standalone activation arrays are regenerated by the script rather than shipped.
