# QK readout controls

A and archived C′/C″ are replayed through a truncated Gemma 3 270M ONNX graph. All layer/head numbering is zero-based. View results/REPORT.md and priority_Q_name_geometry.png. The per-subword CSV records actual native visibility and mass; the per-note CSV also contains hypothetical equal-lag ranks. A focal rival and the C′ focal unqueried name are not native competitors.

With the previous frozen data and pinned assets present, run from this directory:

    python priority_qk.py --assets ../../layer-assets --factorial ../reference/factorial_inputs.json --baseline ../../binding-shortcuts/data/inputs.json --out results --quick-per-condition-language 1
    python report_priority.py --results results --archive-attention ../reference/factorial_readout.csv --baseline-attention ../../binding-shortcuts/results/01_name_attention.csv

The first command recalculates both original query arms (deduplicated to one earlier source-digit score per note) and verifies projection, RMS normalization, local RoPE, scale, mask, and probability. The second command compares native attention masses to the earlier archived experiments and generates the report and figure. No model weights are included in these outputs.
