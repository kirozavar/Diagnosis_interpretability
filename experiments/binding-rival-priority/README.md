# Rival suppression and prior read checks

This bundle follows the requested priority: (1) replay C′/C″ and the A selectivity control, (2) test whether the original C rival edge matters for actual answers, (3) compare the earlier L5 prediction with a causal perturbation. All inputs are archived fictional examples. The same fixed FP32 Gemma 3 270M is used; heads and layers are zero-based.

## Read split and A selectivity

- In C′, the owner (nearest, but not first) beats the visible earlier rival on **32/32 EN** and **30/32 BG** first digits at native positions. Owner-minus-first-rival log attention ratio **+0.706 / +0.727** becomes **+0.048 / −0.086** at equal midpoint lag. The third, unqueried name is future-masked; any comparison to it is hypothetical.
- In C″ the closest unqueried name wins **20/32 EN / 19/32 BG** at actual positions. At equal midpoint lag it wins **0/32** in both; the earlier rival wins **21/32 EN / 32/32 BG**. Other common-lag anchors change how often the owner beats that earlier rival. This is a proximity boost to the nearest name layered on a contextual read, not an all-anchor earliest-name rule.
- In A, the factual second digit sees both names. Its owner wins **32/32** in each language natively and **31/32 EN / 28/32 BG** at the equal midpoint lag. Its first digit's later rival is masked; that position is not a two-name factual test.

## End-to-end result: removing the focal rival improves readout, not answers

With the **same 32 original C notes per language** and both requests per note, either hard-blocking the nearer rival's attention edge at L10H3's first digit or zeroing just the rival's weighted value improved both-query L11H2 ranks **0→1/32 EN** and **3→6/32 BG**. Unrestricted **both-query exact extraction stayed 0/32** in both languages for both interventions. The first owner is correct on 32/32 in all arms; the second remains 0/32. All wrong second-drug answers were well-formed first durations except one malformed Bulgarian hard-mask continuation. The hard mask shifted the mean second-drug final margin from −0.909 to −0.797 EN and −0.818 to −0.686 BG, still below zero. Nearby equal-count masking barely moved readout and did not rescue answers. Intervention is selected with true local attachment; it is not an unsupervised extraction fix.

The prior finding that rival mixing degrades the first digit key is compatible with this result. Restoring that one route is insufficient to resolve the full binding error.

## L5 predicted versus measured

On the original C first digit, prior frozen-scale K attribution predicts that removing the entire earlier L5 attention write from both name positions would improve the raw mean-subword owner-minus-rival score by **+0.446 EN / +0.582 BG**. Actual removal at L5 with later blocks recomputed improves it by **+0.352 EN / +0.341 BG** in the full read (fixed-clean-Q components +0.377/+0.305). This reproduces the direction and order of magnitude, not the exact prediction. Directly subtracting the cached L5 write at L10 and recomputing that layer’s K norms yields a different size (**+0.656/+0.759**). Earlier nonlinear recomputation matters. The all-head L5 result is distributed and proximity-aligned in these examples; it does not identify a particular feature or prove that L5 encodes only recency.

## Reproduce

Use the pinned FP32 base community ONNX conversion of Gemma 3 270M, revision `f432e832a60ad22394057c85d45ed5007da3f571`. Model SHA-256 `4bd26817fda6245bd28674bd967e19095ac18486e5b8580e0a8a9d06fd3aa220`. The assets folder contains model.onnx, config.json, and tokenizer.json.

```bash
pip install numpy onnx==1.20.1 onnxruntime==1.24.4 tokenizers==0.22.2 matplotlib
python qk/priority_qk.py --assets /path/to/assets --factorial data/factorial_inputs.json --baseline data/original_inputs.json --out qk/results
python qk/report_priority.py --results qk/results --archive-attention data/factorial_readout.csv --baseline-attention data/original_attention.csv
python behavior/test_rival.py --assets /path/to/assets --inputs data/original_inputs.json --prior data/original_greedy.csv --prior-rank data/original_ranks.csv --out behavior/results
python behavior/report_behavior.py behavior/results
python behavior/plot_behavior.py behavior/results behavior/results/Rival_Intervention_Outcomes.png
touch BEHAVIOR_DONE
python l5/causal_l5.py --assets /path/to/assets --inputs data/original_inputs.json --reference data/readwrite/sources --wait-for BEHAVIOR_DONE --out l5/results
```

See the QK, behavior and L5 reports and per-note results for audits, definitions and the scope of each intervention. The bundle does not include model weights.
