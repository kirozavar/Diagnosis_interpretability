# L10H3 QK source attribution

This stage takes the first duration digit as the L10H3 **query** and the two medicine mentions as **keys**. Each name's score is the mean raw pre-mask QK dot product over its one English or three Bulgarian subwords. This is not a softmax-weight or pooled logit. We used one downstream question per note; the question comes after the focal digit and cannot causally affect this attention operation. The 128-note panel has 32 notes per language×condition, drawn from eight frame families crossed with name and digit order. In C both names are visible at the focal digit; in A the rival follows it and is masked, so the rival's raw dot product is not a gameable comparison.

## What reconstructed

For each token, the residual before L10 is the embedding plus the actual post-normalized attention and MLP residual writes from L0–L9. Sequential float32 replay matched the stored residual exactly. The float64 sum includes an explicitly labeled float32 residual-roundoff term (at most 0.001598 raw coordinate magnitude; mean score terms below 1e-7). Holding the observed input and per-head projected normalization gains fixed, we project each component through actual Q/K projection weights, apply the observed ONNX local RoPE tables and .25 operand scales, and take its dot product with the intact opposite operand. Maximum errors against the original score: 2.69e-6 (Q-side) and 1.76e-6 (K-side). These are **two separate decompositions of the same score**, not jointly additive. They are frozen-scale attributions, not removal interventions or feature labels, and past attention is grouped per block.

## What emerged

| C owner-minus-rival raw score | English | Bulgarian |
|:--|--:|--:|
| Net mean | +0.289 | −0.103 |
| Owner higher count | 23/32 | 14/32 |
| K-side L5 attention | −0.446 | −0.582 |
| Q-side L4 attention | −0.195 | −0.163 |
| Q-side L6 attention | +0.172 | +0.150 |
| Q-side L7 MLP | +0.147 | +0.151 |

In the English K-side view, L9 MLP (+0.499) and L8 MLP (+0.352) opposed the L5 rival-favoring write. Bulgarian L7 MLP (+0.236) and L8 attention (+0.207) partly opposed its L5 write, and several other blocks also had rival- or owner-favoring terms. A's causally available owner alone scored +6.314 (EN) and +5.077 (BG). L5 attention was the largest single contributor to that owner score in both views: +1.458/+2.138 on the K-side and +3.816/+2.737 on the Q-side (EN/BG). This A owner score does not supply an owner-minus-rival comparison.

Under exact note-name swaps and with the recipient's opposite operand held fixed, the mean absolute C owner-minus-rival change was 0.220 EN / 0.558 BG on the K-side versus 0.0128 EN / 0.0158 BG on the Q-side. The signed counterbalanced means nearly cancel; these absolute values characterize this particular swap, not the general strength of the two operands. These swaps are algebraic one-sided contrasts of observed operands, not new forward model behavior.

```bash
flock /tmp/binding-gemma.lock python binding-readwrite/sources/source_attribution.py --assets layer-assets
```

The run defaults to waiting for the earlier stage marker to be present before model loading. Outputs: `results/summary.json` includes full replay audit and per-note subword scores, `summary.csv` groups component contributions, and `per_prompt.csv` includes each component/view per note.
