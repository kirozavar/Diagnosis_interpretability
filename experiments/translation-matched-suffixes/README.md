# Reproduce the translation-matched suffix check

This archive contains the frozen input panel, the exact 12 bilingual suffix pairs, tokenizer audits, original model outcomes, and the paired analysis. The check does not train a model. Each English/Bulgarian sentence pair conveys the same proposition, cross-checked while authoring; translations have no independent native-speaker review. The added token counts match, not the tokenizer identities, bare prompt lengths, starting margins, or absolute key-to-cue distances.

Use the pinned FP32 base community ONNX conversion of Gemma 3 270M, revision `f432e832a60ad22394057c85d45ed5007da3f571`. Model SHA-256: `4bd26817fda6245bd28674bd967e19095ac18486e5b8580e0a8a9d06fd3aa220`. The assets directory needs `model.onnx`, `config.json`, and `tokenizer.json`. Run from the archive root.

```bash
pip install numpy onnx==1.20.1 onnxruntime==1.24.4 tokenizers==0.22.2 matplotlib
python run_translations.py --assets /path/to/assets --inputs data/inputs.json --plan PLAN.md --out results --reference reference
python analysis/analyze.py --input results/per_prompt.csv --out analysis/results
```

The `reference/` folder stores only the 96 historical bare queries replayed for the audit, not the older complete candidate pool. The generator for the balanced subset is included under `data/`; regenerating subset selection from scratch needs the full inputs from the earlier matched-cue-distance archive. Model weights are not included. Outputs are fictional medication-text extraction, not guidance for prescribing.
