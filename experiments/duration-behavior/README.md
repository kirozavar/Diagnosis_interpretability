# Experiment 4 | Duration behavior before causal patching

## Behavioral baseline

The same 20 synthetic clinical cases were tested as Bulgarian and English notes. Each original note and its exact treatment-duration deletion was evaluated with a zero-shot structured completion prompt and with a three-example prompt. The model was **Gemma 3 270M pretrained**, the pinned FP32 ONNX build used in earlier experiments. Its instructions asked for only a quantity and unit or `NONE` if no treatment duration was stated. Greedy continuations were scored from the first line for semantic quantity/unit equality, accepting recognized written-number and unit variants without extracting convenient substrings from prose.

| Prompt | Bulgarian: explicit | English: explicit | Bulgarian: removed | English: removed |
|---|---:|---:|---:|---:|
| Zero-shot, eight held-out cases | 8/8 | 7/8 | 0/8 | 0/8 |
| Three-shot, eight held-out cases | 8/8 | 8/8 | 0/8 | 0/8 |
| Zero-shot, 12 development cases | 5/12 | 11/12 | 0/12 | 0/12 |
| Three-shot, 12 development cases | 3/12 | 8/12 | 0/12 | 0/12 |

No removed note produced correct abstention. Some wrong continuations were symptom durations, times, or doses. For example, after removal of the drug duration, one retained symptom-duration phrase of 10 days was returned in both languages. These prompts are not reliable for the full presence-and-extraction task.

## Narrow positive-only patch test

For the positive-only test, we selected a mode using development accuracy and required at least 9/12 development and 6/8 held-out exact positive answers. Only zero-shot English cleared both. Each matched pair replaces the original span with a same-unit duration of either 4 or 7, keeping the rest of the prompted note fixed (the two resulting prompt sequences differ by one token). Intervention requires correct clean greedy generation of both edited answers and a clean logit preference for the correct digit in each arm. The tested contrast is a **single-token amount** comparison conditional on any shared answer-prefix tokens, not a sequence likelihood or a test of binding the amount to the right drug.

For each eligible pair and each direction, donor A's 640-dimensional normalized MLP branch output replaces recipient B's branch output **before the recipient residual add**. We patch one position at a time (the differing input digit, the answer cue, or a token before the edit), at one zero-based layer at a time. The metric is the change in `logit(donor digit) − logit(recipient digit)` measured at the answer position. Positive means a shift toward the donor; counts from reciprocal directions are not independent samples. The self-patch verifies graph identity.

The layer 6 and 8 transcoders read the matching pre-MLP normalized input and predict that same post-MLP branch output. For error-preserving feature patches we compute `true_output_B + W_dec · (z_A − z_B)`, replacing either all transcoder latent differences or only the top eight discovery-ranked differences. Thus the original recipient reconstruction error stays fixed. Feature choice used activation differences on the 12 development contexts only. Candidate IDs refer to these transcoders, not to the earlier MLP-output SAEs. This intermediate representation does not by itself identify the upstream inputs that causally caused extraction.

## Results of the gated causal test

Both clean greedy answers and the digit contrast passed in every English pair, so the narrow patch test ran on **8 pairs (16 directions)**. The mean clean correct-minus-rival margin was **3.852 logits**. Neither language passed the broader task that also required appropriate abstention.

| Layer | Position patched | Raw mean donor shift | Donor direction | Flips |
|---:|---|---:|---:|---:|
| 6 | duration digit | +0.02191 | 11/16 | 0/16 |
| 6 | answer cue | -0.00239 | 8/16 | 0/16 |
| 6 | before duration | +0.00000 | 0/16 | 0/16 |
| 8 | duration digit | -0.02410 | 3/16 | 0/16 |
| 8 | answer cue | -0.00345 | 7/16 | 0/16 |
| 8 | before duration | +0.00000 | 0/16 | 0/16 |

All self-patches were numerically exact; replacing a pre-edit token had exactly zero effect. At the digit, L6 produced a small average donorward shift, and L8 shifted slightly in the opposite direction. No test reversed the two-digit logit ordering. These tested individual MLP outputs did not carry a strong causal effect on the chosen amount. This does not rule out a distributed calculation, other token positions, or attention paths.

| Layer | Position | All transcoder latents: mean shift | Top 8 discovery latents: mean shift |
|---:|---|---:|---:|
| 6 | duration digit | -0.00506 | -0.00530 |
| 6 | answer cue | -0.00059 | +0.00022 |
| 8 | duration digit | -0.00392 | +0.00022 |
| 8 | answer cue | -0.00007 | -0.00040 |

The error-preserving transcoder patches did not replicate L6’s small raw donorward digit effect. Neither the all-latent nor top-eight patches caused flips. This does not identify a circuit and does not establish that the previous duration-deletion signal is causal for extraction.

## Reproduce

Python 3.12 and curl. Dependencies are pinned. The model and transcoder weights are downloaded separately.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_assets.py
python run_behavior.py --batch-size 12 --threads 7
python score_behavior.py --pred predictions.jsonl --out metrics.json
python fetch_transcoders.py
python raw_patch.py --with-transcoder
```

The archive contains prompts, raw outputs, gold, per-condition scores, patch results, exact asset revisions, and code. Neither raw model weights nor patient data are included.
