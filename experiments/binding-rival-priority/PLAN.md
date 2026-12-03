# Prioritized checks: C′/C″ reads, A selectivity, rival-to-answer intervention

Use the archived synthetic Gemma 3 270M prompts, not newly generated notes. Zero-based layers and heads. Check readout geometry on factorial P (C′), Q (C″), and A first. In factorial P the unqueried name is future-masked; Q has three visible names. A first digit has no visible competing name, so assess factual A discrimination at its second digit rather than treating an unmasked hypothetical as behavior. Equalize final RoPE name-end lag while preserving within-name subword offsets; compare the owner with both relevant rival spans, and rank among visible names separately from a hypothetical all-name comparison.

On original C (32 notes per language, both queries), at the first note digit and only L10H3, compare:
- clean;
- pre-softmax `−inf` at the closer rival's subwords (renormalizes remaining weights);
- zero the rival's contribution to the value sum after softmax (other weights unchanged; no renormalization);
- an equal-size nearby non-name span as a specificity control for the hard edge intervention.

The rival is known from the annotated C construction; this is a causal assay that uses the correct local binding, not a general extraction intervention. The interventions remain in place at every greedy generation step. Compare both-query top rank among the two source digits in L11H2 attention, full-vocabulary next-digit argmax after the common space, and unrestricted greedy exact amount+unit on both queries. Correct-first and correct-second query counts are retained. The clean full strings and attention ranks are checked against the earlier C run. A gain in target-versus-distractor margin alone does not count as improved generation.

Compare previous fixed-gain attribution for the L5 attention block (predicted raw mean owner-minus-rival gain +0.446 EN and +0.582 BG when its name-key contribution is removed) with actual recomputation. Distinguish a local K-only perturbation, holding clean Q fixed, from a true earlier L5 write perturbation with subsequent layers rerun. Check H0 separately if feasible. This tests an upstream distributed, recency-like score contribution versus a specific learned feature, which this analysis does not identify.
