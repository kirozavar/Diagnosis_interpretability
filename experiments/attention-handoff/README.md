# Experiment 6 | Causal duration-digit transfer at Gemma L11/L12

## Setup and signs

Eight previously validated English synthetic contexts, each with a 4/7 duration swap, fixed time unit and otherwise identical inputs. Both directions were tested (16 runs per condition, not 16 independent contexts). The scored position is the final fixed space token after `Duration:`, immediately before the contrasting answer digit. All layer/head indices are zero-based. The clean mean correct-minus-rival margin is **+3.852**; the true donor swaps the margin to **−3.852** in the reciprocal contrast. Prompt wording and token IDs are in the archive.

## 1. Position sweep

We separately replaced the entire donor input residual vector at the answer space, the colon, the literal word `Duration`, and the first/single time-unit token. Each position was tested at all 18 layers. We also individually swept every remaining token between the digit and answer at layers 11, 12 and 13. No token before or after a patch was altered in the input; the intervention changes the downstream computation.

| Intervention position | L0–L11 flips | L12 flips | L13–L17 flips |
|---|---:|---:|---:|
| Original duration digit | 16/16 each | 8/16 | 0/16 each |
| Answer space | 0/16 each | 3/16 | 16/16 each |
| Time-unit token, literal `Duration`, colon (separate) | 0/16 each | 0/16 each | 0/16 each |

The L12 answer-space patch recovered 45.0% of the donor shift on average; L13 recovered 91.6%. No individually tested intervening position flipped the comparison in blocks 11–13. The strongest intermediate candidate was the colon (12.1% mean recovery at L13), not the unit or label. The original L12 digit patch broke down as **5/8 for 7→4** and **3/8 for 4→7**, so its 8/16 result was not an exclusively one-direction asymmetry. This pattern supports a direct transfer, but a position sweep alone cannot exclude redundant or distributed relays.

## 2. Sufficiency: patch the per-head value-weighted output

The selected contiguous 256-dimensional head slice was patched at the answer position before the heads' common output projection. All other head slices were left at their native values (with a joint intervention, unpatched downstream heads may naturally respond to the upstream change). Clean reproduction, self-patch and exact selected-slice/unselected-slice checks passed. Positive shifts below favor the donor digit.

| Donor output transplanted | Mean shift (logits) | Flips |
|---|---:|---:|
| L11H2 only | +4.209 | 12/16 |
| L12H1 only | +3.923 | 9/16 |
| L11H2 + L12H1 | +7.422 | 16/16 |
| L11H2 + L11H3 | +3.473 | 3/16 |

The two dominant heads jointly recovered **96.3%** of the clean-to-donor shift (pooled), with all eight contexts flipping in both directions. The mean is about 0.71 logits below the sum of individual shifts; the combined effect need not be additive. L11H3 alone shifts −0.588 on average and partly opposes the L11H2 donor patch, but these tests do not establish an explicit suppression mechanism.

## 3. Necessity: block direct digit → answer attention in clean runs

The chosen query→key score was set to −infinity immediately before softmax, so its probability became exactly zero and surviving keys renormalized. This is not a value-vector zeroing operation. The no-op reproduced logits exactly; unaffected rows in the first edited layer stayed unchanged.

| Edges blocked | Mean correct margin after blocking | Flips |
|---|---:|---:|
| None | +3.852 | 0/16 |
| L11H2 digit → answer only | +2.552 | 1/16 |
| L12H1 digit → answer only | +2.659 | 1/16 |
| Direct digit → answer, all heads at L11 and L12 | +0.224 | 8/16 |
| Direct digit → answer, only L11H2 + L12H1 | −0.108 | 8/16 |
| Time unit → answer, all heads both layers | +3.899 | 0/16 |
| Nearby space → answer, all heads both layers | +3.860 | 0/16 |
| Digit → colon, all heads both layers | +3.534 | 0/16 |

Both joint direct blocks made **all 16 arms prefer 4 over 7**: true-7 inputs flipped and true-4 inputs remained right in the forced comparison. This is not a claim about full-vocabulary greedy output after ablation. Blocking all direct edges left 5.8% of the average paired separation; blocking direct edges plus digit→colon reduced remaining average separation to about zero. The colon may carry a small secondary signal, but the measured direct edges account for the large effect. The two jointly manipulated head outputs and the corresponding direct edges support a causal handoff for **this specific numeric-copy task**.

## 4. Exploratory query–key challenge: drug selection versus location

Eight additional synthetic templates name two drugs with two durations. We counterbalanced drug order and digit order. For each of 32 identical notes, the two prompts change only the requested drug token; the two candidate digits stay at the same positions. We measured the pre-softmax relative score through `log(p(earlier digit)/p(later digit))` on the same query/head; the softmax normalization cancels. No features were selected using this set.

- When the drug query changed to the earlier course, the relative score moved toward that earlier digit in **32/32** note pairs in each head. The mean shift was **+1.448** for L11H2 and **+0.275** for L12H1.
- L11H2 actually ranked the requested digit higher in **both queries for 20/32 note pairs**; L12H1 did so for **1/32**. This suggests stronger drug-query sensitivity at L11H2, with L12H1 mostly retaining a positional preference (earlier digit in 53/64 prompts).
- The model's top next digit matched the requested duration on **38/64** prompts, and for **both** drug queries on only **7/32** notes. This controls for position and is evidence that the scores are not functions of distance alone, but it does not establish reliable drug binding or clinical extraction.

## Reproduce

Python 3.12 and curl. Model weights are not included. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_assets.py
python position_sweep.py
python head_sufficiency.py --assets assets --pairs raw_patch_results.json --out-dir sufficiency --all-subsets
python edge_necessity.py
python qk_role_control.py
python joint_sufficiency.py --assets assets --pairs raw_patch_results.json --out-dir joint
python plot_path.py
```

All scored margins, prompt tokens, per-head intervention arms, query–key contrasts, plots and code are included. `digit_*` records the preceding experiment used to form the mirror comparison.
