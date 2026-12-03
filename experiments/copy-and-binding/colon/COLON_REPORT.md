# The colon carries a small, conditional signal in the original prompts

Eight original synthetic English single-drug 4/7 pairs, evaluated in both directions. All indices are zero-based. The endpoint is the teacher-forced next-digit comparison, not unrestricted extraction. Every edge intervention used the same augmented Gemma 3 270M ONNX graph and scored the original answer space.

- **D**: block the drug-duration digit → answer space, all heads at layers 11–12.
- **A**: block the drug-duration digit → colon, all heads at layers 11–12.
- **B**: block the colon → answer space, all heads at layers 12–15.

Each blocked edge was set to −infinity before softmax and checked for exactly zero probability, with surviving keys renormalized. Clean margins match the archived logits exactly; no-op and colon self-patches preserve outputs exactly.

## Edge factorial and controls

For each case, let f be logit(7) minus logit(4). Paired separation is the average, over eight cases, of f(true 7) minus f(true 4). It equals twice the mean correct-minus-rival margin over the 16 arms. The percentage below is the intervention paired separation divided by the clean separation.

| Blocks | Mean correct margin | Clean separation remaining | Flips if true 4 | Flips if true 7 |
|---|---:|---:|---:|---:|
| Clean | +3.852399 | 100.000% | 0/8 | 0/8 |
| A | +3.534438 | 91.746% | 0/8 | 0/8 |
| B | +3.910324 | 101.504% | 0/8 | 0/8 |
| A+B | +3.842837 | 99.752% | 0/8 | 0/8 |
| D | +0.223535 | 5.802% | 0/8 | 8/8 |
| D+A | −0.018168 | −0.472% | 0/8 | 8/8 |
| D+B | −0.001146 | −0.030% | 0/8 | 8/8 |
| D+A+B | −0.021228 | −0.551% | 0/8 | 8/8 |
| L15 colon outlet, alone | +3.780652 | 98.138% | 0/8 | 0/8 |
| D + L15 colon outlet | +0.000264 | 0.0069% | 0/8 | 8/8 |
| D + cue-word “Duration” outlet, L12–15 | +0.229408 | 5.955% | 0/8 | 8/8 |
| D + time-unit outlet, L12–15 | +0.209052 | 5.427% | 0/8 | 8/8 |

With D already blocked, B removes 5.832 percentage points of the original clean separation. A and B have overlapping effects: adding both does not remove twice as much. Without D, grouped B does not reduce aggregate separation. Under D, individually blocking any other colon→answer layer in 11–17 leaves a +0.212 to +0.268 mean margin. L15 alone reduces it to +0.000264.

## Reciprocal colon residual swaps

The donor's entire input residual is copied at the single colon token. Donors and recipients use matched block conditions; D and D+B had exactly the same unpatched colon residuals before transplant. Pooled recovery uses the clean recipient-to-donor gap, even in a blocked background.

| Layer | Clean mean shift (pooled recovery) | With D | With D+B |
|---:|---:|---:|---:|
| 13 | +0.947 (12.29%) | +0.537 (6.98%) | +0.044 (0.58%) |
| 14 | +0.837 (10.86%) | +0.485 (6.30%) | +0.042 (0.55%) |
| 15 | +0.837 (10.87%) | +0.485 (6.30%) | +0.042 (0.54%) |

The colon transplant alone never made the donor digit win in the clean background. The same-run factorial, the L15 edge localization, and attenuation of the residual transplant when the outlet is blocked support an **auxiliary, conditional relay** on these prompts. The reciprocal residual contrast and edge factorial contrast have different baselines, so their percentages are not interchangeable. The interventions do not establish a context-independent mediated percentage or exclude redundant routes.

## Reproduce

From this directory, with the original archive and model assets in the neighboring workspace directories:

    python colon_factorial.py --assets ../layer-assets --archive ../path-delivery/Duration_Attention_Handoff.zip --out results
    python plot_panel_b.py --archive ../path-delivery/Duration_Attention_Handoff.zip --out results
    python plot_head_margin.py --archive ../path-delivery/Duration_Attention_Handoff.zip --out results

The report uses results/summary.json and its edge/residual CSVs. The two Panel B graphics show the original per-direction data and the pre/post decision threshold. Their CSV files preserve exact logits. Model weights are not included.
