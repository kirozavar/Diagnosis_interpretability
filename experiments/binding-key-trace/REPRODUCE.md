# Reproduce

Run from the root of this bundle. The model weights are not included. The only required model assets are `config.json`, `tokenizer.json`, and the FP32 `model.onnx` from the pinned ONNX base model (not instruction-tuned). Layers and heads use zero-based indices.

```bash
pip install -r requirements.txt
```

Download the three required files without the SAE weights:

```python
from pathlib import Path
from download_assets import fetch, MODEL, MODEL_REV, ASSET_SHA256, ONNX_SHA256
root = Path("assets")
root.mkdir(exist_ok=True)
for filename in ("config.json", "tokenizer.json"):
    fetch(root, filename, MODEL, MODEL_REV, filename, ASSET_SHA256[filename])
fetch(root, "model.onnx", MODEL, MODEL_REV, "onnx/model.onnx", ONNX_SHA256)
```

Model revision: `f432e832a60ad22394057c85d45ed5007da3f571`. Model SHA-256: `4bd26817fda6245bd28674bd967e19095ac18486e5b8580e0a8a9d06fd3aa220`.

```bash
python keys/make_inputs.py --assets assets --output keys/inputs.json
python readout/readout_query.py --assets assets \
  --inputs readout/prior/original_query_inputs.json --extra-query keys/inputs.json \
  --reference readout/prior/original_clean_reference.csv --out readout/results
python readout/plot_readout.py readout/results/readout_summary.json readout/Head_Readout.png
python keys/trace_keys.py --assets assets --records keys/inputs.json --out keys/results
python keys/plot_keys.py keys/results/summary.json keys/Bilingual_Drug_Key_Path.png
python numbers/test_numbers.py --assets assets \
  --behavior-zip prior_runs/Duration_Behavior_and_Patching.zip
```

Run the stages sequentially on a CPU machine with enough RAM and disk to temporarily build the full FP32 graph. Each folder contains code, source inputs or input generator, and detailed results. Input notes and completions are synthetic; use of drug names and durations is for token analysis, not treatment guidance.
