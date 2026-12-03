# Reproduce the name-state and clause-cue tests

The archive contains synthetic inputs, frozen behavior scoring, model probes, auditable raw results, and analysis. Weights are not included. Supply the pinned BF16 base 1B weights under scale-binding/assets from huggingface.co/unsloth/gemma-3-1b-pt at revision 34a98bf3eaecc08c699516f625eb5e56e4c5d99d (SHA-256 ee5250f6eb1aa7cfb729dfd4dc8d9964fd772324776c6d00bf2bc674c069cb27). Include config.json and tokenizer.json from that revision. Use Python 3.12 with Torch 2.8 CPU, Transformers 4.57.6, tokenizers 0.22.2, safetensors 0.6.2, NumPy; plotting requires Matplotlib. The independent 270M check additionally requires ONNX and ONNX Runtime, and the original FP32 layer-assets/model.onnx and tokenizer.json.

From the extracted archive root:

    python name-role/sweep.py --threads 5 --batch 16 --out name-role/sweep
    python name-role/summarize.py name-role/sweep name-role/analysis
    python name-role/cue_block.py --holdout --candidate en:4:2:5 --candidate en:4:1:5 --candidate en:8:0:10 --candidate bg:8:0:9 --candidate bg:9:0:10 --candidate bg:9:2:10 --threads 4 --out name-role/cue
    python name-role/cue_block.py --holdout --candidate en:0:-1:10 --candidate bg:0:-1:10 --threads 5 --out name-role/joint_cue
    python name-role/cue_block.py --holdout --broadcast --candidate en:0:-1:10 --candidate bg:0:-1:10 --threads 5 --out name-role/relay_cue
    python name-role/confidence.py name-role/errors/results/case_features.csv name-role/analysis/confidence.csv
    python name-role/plot.py name-role/analysis/curve.csv Gemma_1B_Name_Role_Sweep.png

The separate errors and checks READMEs describe the frozen-label joins and matched 270M comparison. Direct name transfer is diagnostic, not model generation. The original gate used greedy full-vocabulary answers.
