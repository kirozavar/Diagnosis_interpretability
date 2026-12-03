# Experiment 3 | All-layer MLP-output SAE scan

**Result: prioritize zero-indexed layers 8 and 6 for downstream follow-up; keep layer 3 as a duration-phrase readout and layer 9 as an end-of-note candidate.** No causal extraction circuit is established.

## 1. Setup

- **20** synthetic clinical cases, each in Bulgarian and English. Exact removal of the treatment-duration phrase gives 80 input variants (40 full, 40 deleted). Same 12 discovery and 8 held-out translation pairs as experiment 2. Units: hours, days, weeks, months; both written and digit forms. No extraction prompt or real patient records.
- Gemma 3 270M pretrained FP32 [ONNX export](https://huggingface.co/onnx-community/gemma-3-270m-ONNX), on CPU. One **[Gemma Scope 2](https://huggingface.co/google/gemma-scope-2-270m-pt) MLP-output SAE** per decoder block, **all 18 layers (0–17)**. All used the published `mlp_out_all/layer_N_width_16k_l0_small` family (same width/class, not forced equal empirical sparsity). This is the normalized MLP branch output immediately **before** its residual addition, not the layer-9 residual-stream SAE from experiment 2.
- Activations are recorded per tokenizer token. Compare pooled vectors on the original duration span, and signed **full minus edited** deltas at the next four aligned lexical tokens and the last aligned lexical token. The matching translations are compared against different underlying cases with the same time unit. Layers are ranked on 12 discovery cases and read out on the 8 held-out cases. Numbers below are descriptive, after a multi-layer scan.
- **Position control:** separately mask attention to all duration tokens at every layer, keeping every token ID and position unchanged for the downstream readout. Masked tokens remain in the sequence but are hidden as attention keys. Changing their IDs under the mask produced exactly zero change in unmasked MLP outputs in eight audit cases across all 18 layers. This controls position shifts, not the broader semantic or grammatical consequences of removing evidence. Both variants left aligned prefix SAE values exactly unchanged.

## 2. Which layers showed the signal?

The **cosine gap** is mean Bulgarian–English similarity for matching cases minus similarity for different cases with the same unit. Positive values indicate more similar representations for matching cases; they are not accuracy scores.

| Readout | Layer | Exact deletion: held-out gap | Position mask: held-out gap | Takeaway |
|---|---:|---:|---:|---|
| Inside the original phrase | 3 | +.272 | same full-note vectors | Ranked first in discovery: .672 matched vs .400 different, same unit. |
| Next four unchanged tokens | 8 | +.097 | +.075 | First under exact deletion and second under the mask on discovery; most consistent immediate downstream lead. |
| Next four unchanged tokens | 6 | +.026 | +.105 | First under the position mask on discovery; more sensitive to edit choice than L8. |
| Last unchanged token | 2 | +.062 | +.044 | Exact-deletion discovery winner, but transfer probe won only 4/8 and 3/8 with deletion. Not a strong follow-up choice on its own. |
| Last unchanged token | 9 | +.078 | +.095 | Secondary lead: a transfer probe ranked all 8 pairs in both directions under deletion, and 7/8 and 8/8 with the mask. Exploratory, not the preselected discovery winner. |

At L8, the paired classifier trained on one language and tested on new cases in the other ordered full versus removed correctly in **7/8 BG→EN and 8/8 EN→BG** for exact deletion; **8/8 in both directions** for the position mask. At L6 with the mask it also won **8/8 both directions**. These are pair-ordering results for an externally fitted linear readout, **not Gemma's accuracy at identifying or extracting a duration**. L5 had a large end-of-note cosine gap (+.162 deletion, +.205 mask) but weak transfer on the same position; matching-vector geometry and usable classification can disagree.

![Layerwise results](results/duration_layer_comparison.png)

## 3. Individual features and validation

- **L3 #600** fired inside all 20 BG and all 20 EN treatment-duration phrases, and on all 5 retained symptom-duration spans in each language. It is not medication-duration-specific. Its activation did not change on the aligned immediate downstream tokens in the held-out cases.
- **L6 #8130** increased on the next four tokens in 5/8 cases in each language when the full note was compared with the position mask, but in only 3/8 in each language under exact deletion. It is a provisional candidate, not an edit-invariant feature.
- No single downstream feature passed the cross-language signed confirmation screen for exact deletion. One passed for the position mask. Independent SAEs have different learned bases, so feature IDs do not identify the same latent across layers or across SAE types.
- All layers reconstructed ordinary non-BOS MLP outputs better than a decoder-bias-only baseline; near-suffix aggregate squared-error ratios were approximately .056–.253 relative to that baseline. Several SAEs had extreme BOS reconstruction errors; BOS was excluded from every compared region. See `results/reconstruction_audit.json` for exact group statistics. Differences in observed sparsity and reconstruction make layerwise rankings approximate.

**What this does and does not localize:** It places a strong phrase readout at L3 and identifies useful downstream readouts at L8 and L6. It does not show when duration first becomes available in the residual stream, what attention moved it, whether it is bound to the target medication, or whether the measured MLP features are necessary or sufficient for extraction. To test a circuit, first establish a prompted behavior that Gemma performs, then patch or ablate selected directions at L6/L8 (with L3 and L9 as comparisons) and measure the effect on exact duration and source attribution under matched role-swap controls.

## 4. Files and reproduction

- `cases.jsonl`: all annotated examples and exact edit offsets.
- `acts/layer_*.npz`: pooled SAE values per layer. Matrix rows align with `ids` and `langs`.
- `acts/token_sae_*.npz`: sparse arrays of nonzero token-level SAE values (COO), identified by global token row and SAE feature ID. `acts/token_metadata.jsonl` and `acts/regions.jsonl` map tokens to exact offsets and aligned readout locations. No raw model activations are exported.
- `acts_mask/layer_*.npz`: pooled position-control activations; columns called `neg` refer to masked, not physically deleted, inputs.
- `results/`, `results_mask/`: per-layer metrics, ranking reports, model checks, and candidate features. `mlp_weights_manifest.json` records pinned SAE files, hooks and content hashes.

Python 3.12 and curl. Allow about 5 GB of free storage. CPU is sufficient. No upstream weights are included.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_assets.py
python fetch_mlp.py
python collect_mlp.py
python collect_mlp.py --out acts_mask --position-control
python scan_analysis.py --data cases.jsonl --acts acts --out-dir results
python scan_analysis.py --data cases.jsonl --acts acts_mask --out-dir results_mask
python audit_reconstruction.py
python verify_mask.py
python plot_comparison.py
```
