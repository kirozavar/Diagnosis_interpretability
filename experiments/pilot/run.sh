#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
THREADS="${THREADS:-4}"
"$PYTHON" download_assets.py
"$PYTHON" generate.py --out data/notes.jsonl
"$PYTHON" -B -m unittest -v test_data
"$PYTHON" collect.py --threads "$THREADS"
mkdir -p results
cp activations/diagnostics.json results/diagnostics.json
"$PYTHON" audit_features.py
for pool in note query_last; do
  "$PYTHON" analyze.py --data data/notes.jsonl --activations "activations/$pool.npz" --out-dir "results/$pool"
done
"$PYTHON" binding_control.py
"$PYTHON" collect.py --threads "$THREADS" --data data/binding_control.jsonl --out-dir activations/binding
cp activations/binding/diagnostics.json results/binding_diagnostics.json
for pool in note query_last; do
  "$PYTHON" binding_control.py --orig-acts "activations/$pool.npz" --control-acts "activations/binding/$pool.npz" --out "results/binding_control_$pool.json"
done
cp results/binding_control_note.json results/binding_control.json
"$PYTHON" plot_results.py
