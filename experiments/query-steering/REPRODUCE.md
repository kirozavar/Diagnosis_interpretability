# Reproduce the gain sweep

The full synthetic prompts, tokenizer IDs, flags, raw generated responses, and analyses are included. No model weights or personal clinical notes are included. Supply the archived FP32 Gemma 3 270M ONNX model and tokenizer in `layer-assets/`, from `onnx-community/gemma-3-270m-ONNX` revision `f432e832a60ad22394057c85d45ed5007da3f571`. Expected SHA-256 for `model.onnx`: `4bd26817fda6245bd28674bd967e19095ac18486e5b8580e0a8a9d06fd3aa220`.

From the parent directory of `query-steering`, use Python 3.12 with numpy, onnx 1.20.1, onnxruntime 1.24.4, tokenizers 0.22.2, and matplotlib. Files `gemma_gain.onnx` and `gemma_gain_frozen.onnx` are generated derivatives and not included. Outputs with the same names will be regenerated.

```bash
python query-steering/run.py --inputs query-steering/reference/two_drug_inputs.json \
  --out query-steering/two --threads 5 --build
python query-steering/run.py --inputs query-steering/single/inputs.json \
  --out query-steering/single/results --threads 3 --max-tokens 9
python query-steering/analyze.py query-steering/two/per_prompt.csv query-steering/analysis \
  --prior query-steering/reference/04_greedy_accuracy.csv
python query-steering/build_frozen.py layer-assets/model.onnx query-steering/gemma_gain_frozen.onnx
python query-steering/run.py --inputs query-steering/reference/frozen_inputs.json \
  --out query-steering/frozen --graph query-steering/gemma_gain_frozen.onnx \
  --l9 1 3 --l12 1 .5 --threads 3 --batch 16 --arm-batch 2
python query-steering/analyze.py query-steering/frozen/per_prompt.csv query-steering/frozen_analysis \
  --prior query-steering/reference/04_greedy_accuracy.csv
python query-steering/plot.py query-steering/analysis/summary.csv \
  query-steering/single/results/exact_summary.csv Gain_Sweep.png
python query-steering/make_report.py query-steering query-steering/REPORT.md
```

The two- and single-drug results use separate note denominators. The synthetic P condition is C′ in the report. Reports use the true greedy parse, not the conditional 4-versus-7 comparison. `audit.json` verifies the cache against full no-cache runs. The archive agreement does not imply efficacy on a new set or entirely different digit values.
