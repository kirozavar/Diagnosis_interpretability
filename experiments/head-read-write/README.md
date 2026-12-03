# L10H3 read/write decomposition in Gemma 3 270M

The experiments follow **QK → OV → sources** on the exact archived synthetic A and C prompts, 32 notes per condition and language. The cached high-level readouts did not retain the necessary tensors. The forward passes were instrumented replays, not new text-generation runs, and neither prompts nor weights were changed. Layers and heads use zero-based labels.

The checkpoint uses **four query heads, one shared K/V head, and dimension 256 per head**. At L10 the graph applies Q and K RMS normalization before RoPE, then scales each rotated operand by 0.25 before the dot product (total score factor 1/16). Thus the final H3 read preference varies through its Q and the rotating alignment to shared K; its token value is shared, but its projection into the residual goes through H3's own output slice. These statements were checked against the actual ONNX tensors.

- **Read:** Compare the log-sum-exp of each name span's scores, so the gap equals the log ratio of attention mass across both visible names. At the earlier owner in C, aligning both name spans to the same midpoint lag raises the mean gap from **+0.289 to +0.745 EN** / **+0.213 to +0.898 BG**. The resulting anchor-defined positional terms are **−0.456 EN / −0.685 BG**. The fixed-vector mean kernel peaks near lag three EN / two BG in the scanned grid and generally falls after that, but it is non-monotone. At the second digit, equal lag instead favors the first-mentioned rival. Equalized inputs stay contextual, so this is not a pure semantic test. See `qk/results/REPORT.md` and the lag curves.
- **Write:** Split the measured weighted value sum over owner, rival, and everything else. The isolated name values still have positive matching-query advantages in C after their real intervening normalizations and MLP. Their competing writes cancel in the downstream digit score. Dropping just the rival value makes the fixed-query first-key change **+0.041 → +0.250 EN / +0.011 → +0.145 BG**; dropping only the owner reverses it. Both measured name terms approximate the C group mean, not the entire head vector. See `ov/REPORT.md`, the matrix and per-arm reconstruction.
- **Sources:** Treat the clean RMS factors as fixed gains and hold the opposite QK operand unchanged. Decompose the observed embedding, earlier attention and MLP residual writes into a signed raw score contrast. This is additive for the **mean of raw subword scores**, not for their log-sum-exp; in Bulgarian C the owner wins on mean attention mass even though its mean raw score is lower because score concentration across subwords matters. The K and Q views explain the same score separately, not two effects to be added. L5 attention is a major rival-favoring source on the K side in both languages (−0.446 EN / −0.582 BG); all four L5 heads contribute in that direction, with L5H0 largest (−0.199 EN / −0.205 BG). Several later MLPs and attention blocks oppose it. These are descriptive attributions, not proof of a named syntactic feature or causal effect of earlier blocks.

## Reproduce

Use the base FP32 Gemma 3 270M community ONNX conversion revision `f432e832a60ad22394057c85d45ed5007da3f571`, checksum `4bd26817fda6245bd28674bd967e19095ac18486e5b8580e0a8a9d06fd3aa220`. The assets folder also needs model config. Run from archive root, in order:

```bash
pip install numpy onnx==1.20.1 onnxruntime==1.24.4 matplotlib
python qk/qk_read.py --assets /path/to/assets --inputs data/AC_inputs.json --prior-attention data/previous_name_attention.csv --out qk/results
python qk/report_qk.py --results qk/results
python ov/measure_ov.py --assets /path/to/assets --inputs data/AC_inputs.json --out ov/results
python ov/plot_ov.py ov/results/summary.json ov/results/OV_Write_and_Readback.png
touch STAGE3_DONE
python sources/source_attribution.py --assets /path/to/assets --inputs data/AC_inputs.json --out sources/results --wait-for STAGE3_DONE
python sources/source_attribution.py --assets /path/to/assets --inputs data/AC_inputs.json --out sources/L5_heads --wait-for STAGE3_DONE --split-heads 5
```

All artifacts use synthetic examples. The bundle does not include model weights.
