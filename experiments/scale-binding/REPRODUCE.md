# Reproduce the Gemma 3 1B experiments

The audio-free deliverable includes the synthetic prompts, outputs, source, and processed tables. Model weights are not embedded. Use the pinned public base mirror huggingface.co/unsloth/gemma-3-1b-pt at revision 34a98bf3eaecc08c699516f625eb5e56e4c5d99d; place model.safetensors, config.json, and tokenizer.json in scale-binding/assets. Model SHA-256: ee5250f6eb1aa7cfb729dfd4dc8d9964fd772324776c6d00bf2bc674c069cb27. Use Python 3.12 with PyTorch 2.8 CPU, Transformers 4.57.6, safetensors 0.6.2, tokenizers 0.22.2, numpy, and matplotlib. Set OMP_NUM_THREADS to the requested worker thread count.

From the archive root, run the behavior gate first:

    python scale-binding/behavior/run_gate.py --inputs scale-binding/data/inputs.json --out scale-binding/behavior/gate --batch 48 --threads 7
    python scale-binding/behavior/summarize.py scale-binding/behavior/gate/per_prompt.csv scale-binding/behavior/summary
    python scale-binding/behavior/report_gate.py scale-binding/behavior/summary scale-binding/behavior/gate scale-binding/behavior/GATE_REPORT.md

After the gate, query-swap attribution and exact shortlist:

    python scale-binding/mech/eap/run.py --inputs scale-binding/data/inputs.json --out scale-binding/mech/eap/original_clause --allow original:bg:C:clause:0 --allow original:en:C:clause:0 --gate-done scale-binding/behavior/gate/audit.json --prefix-cache --batch 8 --threads 3
    python scale-binding/mech/roles/read.py --gate scale-binding/behavior/summary/binding.csv --out scale-binding/mech/roles/readout --threads 3
    python scale-binding/mech/roles/keys.py --gate scale-binding/behavior/summary/binding.csv --matcher 17:2 --out scale-binding/mech/roles/keypath --threads 3 --batch 3
    python scale-binding/mech/roles/cross.py --matcher 17:2 --writer 16:3 --all-variants --out scale-binding/mech/roles/cross --threads 3
    python scale-binding/mech/roles/rival.py --writer 16:3 --all-variants --out scale-binding/mech/roles/rival --threads 3
    python scale-binding/mech/roles/steer.py --gate scale-binding/behavior/summary/binding.csv --head 16:3 --out scale-binding/mech/roles/steer --threads 2 --batch 24
    python scale-binding/mech/roles/relay.py --writer 16:3 --matcher 17:2 --out scale-binding/mech/roles/relay --threads 2

See separate exact-copy README for the saved discovery and holdout split; the synthetic A/C token annotations are included in their historical paths. The artifact only includes head attribution and finite interventions; Scope 2 cross-layer transcoders were not run in this pass.
