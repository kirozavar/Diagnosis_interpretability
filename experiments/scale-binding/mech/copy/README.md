# Native 1B single-drug copy localization

This probe uses the exact archived 4↔7 counterfactual single-medicine notes. Each EN/BG pair changes just one note digit, and both prompts otherwise have identical tokenizer IDs. Eligibility requires both unrestricted greedy number+unit answers to be correct, a naturally generated standalone answer-space token in both arms, and a positive correct-vs-rival digit margin before output. Greedy generation begins at the raw colon-terminated prompt and does not force any token.

Four reciprocal pairs per language, one per unit when available, form discovery. All other eligible pairs remain held out from head nomination. At every decoder-block input (zero-based L0–L25), independently replace the note digit or answer-space residual with its clean reciprocal donor activation. The forward suffix begins at the exact cached native BF16 residual and recomputes all subsequent blocks. The baseline suffix replay is verified against the native full forward. The sweep reads the restricted 4-versus-7 comparison; the relevant reduced LM-head arithmetic is numerically audited, not treated as full-vocabulary decoding.

The first largest answer-residual transition and the preregistered L15–L17 neighborhood nominate attention blocks. Within those blocks, each candidate single-head output is reciprocally grafted at the answer space before W_O. Two heads are nominated by discovery mean recovery and only then tested singly and jointly on held-out notes, with full-vocabulary first-token readout. Necessity checks mask just the answer-query → source-digit attention edges in the selected head(s), preserving the existing causal mask, then recompute downstream computation. A nearby preceding whitespace-key block is a control. The hard mask renormalizes the surviving keys; it is not value-vector erasure. Edge audit independently verifies zero probability under the same mask with the actual Q/K tensors. Patched full-line generation is not measured.

The restricted scores are mechanistic diagnostics on a small synthetic 4/7 panel; they do not prove general arithmetic, transfer to other languages, selective drug binding, or no-duration behavior.

```bash
python scale-binding/mech/copy/copy_probe.py --assets scale-binding/assets --validate-data
python scale-binding/mech/copy/copy_probe.py --assets scale-binding/assets --gate-released --threads 3
```

## Prioritized resume

The first native run established 24/24 exact clean number+unit answers in each language, with a naturally generated standalone space for all 48 arms. All reciprocal pairs passed the separate positive 4-vs-7 margin gate. It durably checkpointed L0/L1 digit and answer results, then paused to avoid competing with the binding discovery run. To retain those panels/checkpoints and prioritize the requested window when resources are available:

```bash
python scale-binding/mech/copy/copy_probe.py --assets scale-binding/assets \
  --gate-released --threads 3 --resume --residual-layers 14 15 16 17 18 19 20 25 0
```

This command measures a focused residual sweep, not every intervening depth. For a focused run the head discovery window is L16/L17 plus the writer just before the strongest observed adjacent answer-residual transition. Any unexecuted layers or interventions must be reported as untested.
