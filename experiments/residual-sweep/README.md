# Experiment 5 | Positive control and all-layer digit residual patch

## Setup

This uses the eight held-out English positive-only duration pairs from Experiment 4, with fixed dose, time unit, medication, wording and prompt. The two inputs in each matched pair differ by exactly one token, the number **4** or **7**. The clean model correctly generated the quantity and unit on both arms of every pair. Both reciprocal directions are tested (16 interventions at each layer), but they come from only eight independent contexts.

At each zero-based Gemma 3 270M decoder block (0–17), the intervention replaces the **entire 640-dimensional, pre-normalization input residual vector** at the aligned digit position with its donor value. No other token position is patched. Unlike the prior MLP-output intervention, this changes what enters both the attention branch and the residual path of the block. The L0 patch replaces the scaled token embedding before the first block.

The answer-position readout is **logit(recipient digit) minus logit(donor digit)**, conditional on any shared answer prefix. Positive favors the original receiver; negative favors the donor. For a given direction, recovery is the observed margin shift toward the donor divided by the clean recipient-to-donor margin difference. The measured outcome is a next-token answer margin, not a fully regenerated answer.

## Controls

1. The clean patched-graph readout reproduces the previous prompt margins.
2. The layer-0 patch must reproduce the real donor's whole next-token logit vector, not just flip the two digit logits.
3. At every layer, patching in the recipient's own digit activation and patching a pre-digit token with its unchanged donor activation both serve as no-op controls.
4. Comparison: the previous L6/L8 normalized MLP-output patches used the same digit position and same prompts, and had no flips.

## Results

The layer-0 patch recovers the true donor logits **exactly over all 262,144 vocabulary entries in all 16 directions**. Clean recipient margin reproduces +3.852 and the intervention yields −3.852. Both no-op controls were exact for every layer.

| resid_pre layer | Mean recipient-minus-donor margin | Flips / 16 | Mean recovered margin |
|---:|---:|---:|---:|
| 0 | -3.852 | 16 | 100.0% |
| 1 | -3.849 | 16 | 100.0% |
| 2 | -3.830 | 16 | 99.7% |
| 3 | -3.833 | 16 | 99.8% |
| 4 | -3.830 | 16 | 99.7% |
| 5 | -3.821 | 16 | 99.6% |
| 6 | -3.824 | 16 | 99.6% |
| 7 | -3.821 | 16 | 99.6% |
| 8 | -3.822 | 16 | 99.6% |
| 9 | -3.823 | 16 | 99.6% |
| 10 | -3.826 | 16 | 99.7% |
| 11 | -3.832 | 16 | 99.8% |
| 12 | -0.145 | 8 | 52.0% |
| 13 | +3.973 | 0 | -1.6% |
| 14 | +3.848 | 0 | 0.1% |
| 15 | +3.851 | 0 | 0.0% |
| 16 | +3.851 | 0 | 0.0% |
| 17 | +3.851 | 0 | 0.0% |

The sharp transition is between the inputs to blocks **11, 12, and 13**. Starting before block 11 preserves nearly the full donor preference; starting before block 12 recovers roughly half; starting before block 13 recovers essentially none. Blocks 11 and 12 are the first places to test attention edges from the digit to the answer or intervening tokens. The sweep alone cannot tell whether the digit was already copied to another position, whether the digit-position representation changed, or both.

By contrast, raw MLP-output swaps at the same digit position moved the donor margin by only **+0.022 logits at L6** and **−0.024 at L8**, with no flips. Full residual swaps at the inputs to those blocks recovered more than 99% of the true donor shift.

![All-layer sweep](results/residual_sweep.png)

## Interpretation

An exact match to the real donor at layer 0 establishes that the digit-embedding intervention works in this forward pass. Later counterfactuals test whether changing only the digit residual is still sufficient to reverse the digit preference. A weak MLP-output patch is evidence against a large *single-position sufficiency effect* at that hook, on these prompts. It does not show that the model never employs MLPs: earlier blocks, other token positions, and interactions between branches remain untested. Attention is the component that mixes information between token positions, but the sweep does not identify a particular attention head or path.

## Reproduce

Python 3.12 and curl. Model weights are not included. The archive includes the exact prompts and token IDs for the tested pairs, diagnostics, and one CSV with each intervention direction.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_assets.py
python resid_sweep.py
python plot_sweep.py
```
