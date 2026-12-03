# Gemma 3 270M duration circuit follow-up

Model: FP32 **base** Gemma 3 270M, ONNX community conversion revision `f432e832a60ad22394057c85d45ed5007da3f571`; original model SHA-256 `4bd26817fda6245bd28674bd967e19095ac18486e5b8580e0a8a9d06fd3aa220`. Layers and heads are zero-indexed. Experiments intervene on ordinary model activations, not SAE features. Every note is synthetic.

## What was measured

- **Two-drug task.** 32 fixed notes from eight templates; aspirin/insulin order and 4/7 order are both counterbalanced. The two prompts per note differ only in the requested drug token. A note is correct only when both requested digits are the full-vocabulary greedy next token. Candidate-choice margin is the requested digit's logit minus the other digit's logit. This is not a full-text extraction metric.
- **Head-output transplant.** At the actual answer-generating position (the trailing whitespace token), replace one head's weighted-value output immediately before the output projection with its clean opposite-query value. The rest of the model runs normally. An output swap is not a QK-only or OV-only intervention.
- **Edge block.** Set specified answer-query to digit-key scores to negative infinity before softmax, so surviving keys renormalize; target-only, rival-only, fixed first-slot, fixed second-slot, and both-digit masks are evaluated separately. Masking the two unit tokens is a location-matched control. Zeroing the entire selected head output is a separate, less specific intervention.
- **Checks.** Paired token IDs and digit positions are audited; masked probabilities must be exactly zero and normalized over surviving keys. Self-transplants and repeated clean runs must preserve full logits exactly. The clean two-drug margins are compared with the earlier experiment.
- **Analysis.** Report intervention-minus-clean logit margins, both-query accuracy, and per-prompt outcomes. Template-cluster bootstrap intervals (eight clusters) describe within-design variability, not uncertainty over clinical notes. The 25% chance figure for both queries applies only to independent random choices. A fixed-position rule gets zero paired notes correct in a forced choice; attention-ranking accuracy is also not commensurate with model output accuracy.

## Reproduce the two-drug experiment

From the experiment directory, with the original assets downloaded separately:

```bash
pip install numpy onnx==1.20.1 onnxruntime==1.24.4 tokenizers==0.22.2 matplotlib
python two_drug/test_binding.py --assets /path/to/assets --prior two_drug/prior \
  --out two_drug/results --graph-temp ./binding_tmp.onnx
python two_drug/plot_binding.py two_drug/results two_drug_binding.png
```

The graph is derived and used locally; the model weights are not included. Other experiment folders include their source, audited inputs or prior-input references, and raw results.

## Other reproductions

```bash
# Colon factorial, per-head plot, and per-pair flip threshold
python colon/colon_factorial.py --assets /path/to/assets --archive prior_runs/Duration_Attention_Handoff.zip --out colon/results
python colon/plot_panel_b.py --archive prior_runs/Duration_Attention_Handoff.zip --out colon/results
python colon/plot_head_margin.py --archive prior_runs/Duration_Attention_Handoff.zip --out colon/results

# Fresh English then Bulgarian replication
python replication/replicate.py --assets /path/to/assets --behavior-zip prior_runs/Duration_Behavior_and_Patching.zip
```

To download only the three required files (without SAE weights):
```python
from pathlib import Path
from download_assets import fetch, MODEL, MODEL_REV, ASSET_SHA256, ONNX_SHA256
root = Path("assets")
root.mkdir(exist_ok=True)
for filename in ("config.json", "tokenizer.json"):
    fetch(root, filename, MODEL, MODEL_REV, filename, ASSET_SHA256[filename])
fetch(root, "model.onnx", MODEL, MODEL_REV, "onnx/model.onnx", ONNX_SHA256)
```
