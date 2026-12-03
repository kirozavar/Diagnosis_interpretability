# Reproduction

The archive contains synthetic note inputs, labels for scoring, the code, and raw generations. Weights are not included. Supply the verified FP32 `layer-assets/model.onnx` from `onnx-community/gemma-3-270m-ONNX` revision `f432e832a60ad22394057c85d45ed5007da3f571`, SHA-256 `4bd26817fda6245bd28674bd967e19095ac18486e5b8580e0a8a9d06fd3aa220`, and the corresponding `tokenizer.json`. Use Python 3.12 with numpy, onnx 1.20.1, onnxruntime 1.24.4, tokenizers 0.22.2 and matplotlib for the figure.

From the parent directory of the extracted archive contents:

```bash
python query-centered/center.py --inputs query-steering/reference/two_drug_inputs.json \
  query-steering/single/inputs.json --out query-centered/results --threads 7 --batch 24 --arm-batch 3
python query-steering/analyze.py query-centered/results/per_prompt.csv query-centered/analysis \
  --prior query-steering/reference/04_greedy_accuracy.csv
python query-centered/audit_results.py query-centered
python query-centered/report.py query-centered
python query-centered/subtypes.py query-centered
python query-centered/plot.py query-centered/analysis/summary_with_bias.csv query-centered/analysis/subtypes.csv Query_Centered_L9H2.png
```

The graph is generated automatically if absent. To reproduce only a few inputs, add `--limit 4 --gains 1 3 8` and choose a different output directory. The supplied `query-steering` files are frozen dependencies and baseline result files from the prior sweep.

For the matched high-gain whole-head control and the final subtype section, run:
```bash
python query-centered/center.py --inputs query-centered/stress_control_inputs.json \
  --out query-centered/uniform_stress --uniform --gains 1 5 8 --threads 3
python query-steering/analyze.py query-centered/uniform_stress/per_prompt.csv query-centered/uniform_analysis \
  --prior query-steering/reference/04_greedy_accuracy.csv
python query-centered/report.py query-centered
```
