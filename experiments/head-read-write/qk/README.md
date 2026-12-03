# Step 1: L10H3 contextual name QK and final phase

Run from the binding-readwrite/qk directory with the earlier frozen inputs and pinned ONNX assets:

    python qk_read.py --assets ../../layer-assets --inputs ../../binding-shortcuts/data/inputs.json --prior-attention ../../binding-shortcuts/results/01_name_attention.csv --out results
    python report_qk.py --results results

Outputs retain a row per note/source phase, subword-level visibility/probability, native and aligned score summaries, a common-lag sweep, and the audited normalized pre-RoPE Q/K vectors. Positive name gap favors true owner. The raw scores for causally hidden keys, particularly A slot 0, are counterfactual and are never native competition.
