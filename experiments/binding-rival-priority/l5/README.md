# Does removing L5 attention match the fixed-gain QK prediction?

This assay uses 128 archived notes: 32 each in English/Bulgarian × A/C. It reads L10H3 at the first note duration digit, averaged separately over the subwords of the structural owner's name and the rival's name (one English and three Bulgarian tokens each). Target owner-minus-rival margins are interpreted only in C, where both names precede the digit. A's rival is future-masked; its raw score is retained only for an explicit raw diagnostic, not compared as an accessible competitor.

The earlier additive, frozen-scale partition predicts that removing the entire L5 attention contribution on the name-key side increases C owner-minus-rival raw score by about +0.446 EN and +0.582 BG (H0 alone +0.199 and +0.205). The code uses the frozen prediction per exact note, not only the group means. The clean QK scores are numerically audited against the delivered attribution before comparison.

Two distinct experiments apply only at the two medicine-name spans:

1. **Direct at L10:** Subtract the original L5 write, or the H0 contribution under the original L5 post-attention RMS gain, from the name-position residual entering L10 normalization. All remaining earlier writes are untouched. The L10 K norm and exact rotary logic are recomputed by the original graph; the focal Q is asserted bit-identical.
2. **Causal at L5:** Remove the normalized block write or subtract H0's frozen-normalized contribution at the corresponding L5 residual addition, then let later layers recompute. An additional H0 variant instead zeroes its pre-output-projection slice at the same name tokens to allow L5 post-attention normalization to change. These do not alter any other token directly, but later causal interactions may alter other positions.

For each forward pass, the raw QK change is decomposed exactly as `Q_clean·ΔK + ΔQ·K_clean + ΔQ·ΔK`. The first term is a fixed-clean-Q readout of the recomputed keys, not a separate forward patch with Q held fixed across layers. The full model's observed Q/K change is also kept. The mask scope, untouched write coordinates, graph QK reconstruction and decomposition are verified numerically. These tests are on raw dot products, not softmax weights, full extraction behavior, or a specific learned feature.

```bash
flock /tmp/binding-gemma.lock python binding-rival-priority/l5/causal_l5.py --assets layer-assets
```

This command requires the earlier behavior-stage marker. Use `--only C` for the primary competing-name condition, and `--validate-data` for checks that do not load model weights.
