# Reproduce the Gemma query-swap study

All sources and data in this archive concern synthetic notes. No model weights are included. Run the scripts from the parent directory of `query-discovery`. Use Python 3.12 with numpy, torch 2.8 CPU, onnx 1.20.1, onnxruntime 1.24.4, tokenizers 0.22.2, and matplotlib. Build `layer-assets` with the FP32 model from `onnx-community/gemma-3-270m-ONNX`, revision `f432e832a60ad22394057c85d45ed5007da3f571`. The `layer-assets/model.onnx` SHA-256 is `4bd26817fda6245bd28674bd967e19095ac18486e5b8580e0a8a9d06fd3aa220`; the model is base, not instruction-tuned. Copy the included archival reference files if recreating the historical directory names:

```bash
mkdir -p binding-shortcuts/{data,results}
cp query-discovery/reference/inputs.json binding-shortcuts/data/inputs.json
cp query-discovery/reference/03_digit_attention.csv binding-shortcuts/results/03_digit_attention.csv
python query-discovery/model/export_weights.py layer-assets/model.onnx query-discovery/model/weights
python query-discovery/eap/query_eap.py --weights query-discovery/model/weights \
  --config layer-assets/config.json --records binding-shortcuts/data/inputs.json \
  --reference binding-shortcuts/results/03_digit_attention.csv --variants 4 --batch 4 --threads 4 \
  --out query-discovery/eap/results
python query-discovery/comparison/choose_controls.py query-discovery/eap/results/first_variant \
  query-discovery/comparison/selected_controls.json
python query-discovery/comparison/validate_heads.py --controls query-discovery/comparison/selected_controls.json \
  --out query-discovery/comparison/exact_holdout --base binding-shortcuts/results/03_digit_attention.csv --threads 4 --batch 8
python query-discovery/comparison/audit_exact.py query-discovery/comparison/exact_holdout
python query-discovery/comparison/compare_route.py
python query-discovery/comparison/audit_comparison.py query-discovery/comparison/results binding-shortcuts/results/03_digit_attention.csv
python query-discovery/reverse/reverse_route.py --assets layer-assets --batch 16
```

The EAP implementation uses endpoint gradients ([original EAP approach](https://arxiv.org/abs/2310.10348)), not [integrated gradients](https://arxiv.org/abs/2403.17806). Receiver gradients are separated by consuming Q/K/V lane, even though the model shares K/V projection weights. Residual contributions include every head, the MLP blocks, and the token embedding. Each legal source-to-receiver edge adds its contribution at the same token; crossing token positions happens inside the attention heads. Measured edge ranks are not a path-specific claim until finite intervention. Input token positions prior to the first changed query token are exact negative controls. Upstream digit-key contents can still be necessary.

The EAP arrays are aggregated per language, condition and frame with both swap directions; absolute magnitudes are calculated per direction before averaging. A lookup array masks impossible (out-of-order) sender–receiver edges. The top finite candidates were chosen only from frames 0–3 of the first balanced snapshot; their values are remeasured on all variants of frames 4–7. The reverse route separately used the original frames 0–5 for nomination and 6–7 for validation. Held-out here means withheld from nomination, not wholly new notes.

The summary bundle includes code, the note inputs, ranked results, and finite interventions. The compressed EAP matrices and per-position observations, if supplied separately, are direct outputs from the scripts.
