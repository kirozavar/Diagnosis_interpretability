"""Find SAE coordinates that track matched edits and inspect their peak token locations."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/notes.jsonl'))
    parser.add_argument('--activations', type=Path, default=Path('activations'))
    parser.add_argument('--out', type=Path, default=Path('results/feature_audit.json'))
    args = parser.parse_args()
    notes = {n['id']: n for n in map(json.loads, args.data.read_text(encoding='utf-8').splitlines())}
    with np.load(args.activations / 'note.npz', allow_pickle=False) as archive:
        ids = archive['ids'].tolist()
        s = archive['sparse']
    with np.load(args.activations / 'peak_positions.npz', allow_pickle=False) as archive:
        if archive['ids'].tolist() != ids:
            raise ValueError('Peak position rows do not match note activations')
        peaks = archive['peaks']
    offsets = json.loads((args.activations / 'token_spans.json').read_text())
    rows = [notes[i] for i in ids]
    output = {}
    for field, other in [('dose', 'duration'), ('duration', 'dose')]:
        def pairs(split):
            keys = {(r['case_id'], r[other] is not None, r[field] is not None): i
                    for i, r in enumerate(rows) if r['split'] == split}
            return np.array([(keys[(c, o, False)], i) for (c, o, f), i in keys.items() if f])
        train, holdout = pairs('train'), pairs('holdout')
        train_diff = s[train[:, 1]] - s[train[:, 0]]
        rank = train_diff.mean(0) / np.maximum(train_diff.std(0), 1e-8)
        out = []
        for feature in np.argsort(rank)[::-1][:5]:
            delta = s[holdout[:, 1], feature] - s[holdout[:, 0], feature]
            exact = active = opposite = 0
            tokens = Counter()
            examples = []
            for n in holdout[:, 1]:
                if not s[n, feature]:
                    continue
                row = rows[n]
                mapping = offsets[row['id']]
                lo, hi = mapping['offsets'][int(peaks[n, feature])]
                lo, hi = lo - mapping['note_offset'], hi - mapping['note_offset']
                ev = row['evidence'][field]
                hit = lo < ev['end'] and hi > ev['start']
                other_ev = row['evidence'][other]
                opposite += bool(other_ev and lo < other_ev['end'] and hi > other_ev['start'])
                exact += hit
                active += 1
                token = row['text'][max(0, lo):hi]
                tokens[token] += 1
                examples.append((float(s[n, feature]), row['id'], token, bool(hit), row['text'][max(0, lo - 20):hi + 20]))
            out.append({
                'feature': int(feature),
                'training_paired_effect': float(rank[feature]),
                'holdout_pairs': len(delta),
                'positive_greater': int(np.sum(delta > 0)),
                'equal': int(np.sum(delta == 0)),
                'positive_lower': int(np.sum(delta < 0)),
                'holdout_positive_active_notes': active,
                'peak_on_target_evidence_count': exact,
                'peak_on_other_evidence_count': opposite,
                'frequent_peak_tokens': tokens.most_common(5),
                'strongest_examples': sorted(examples, reverse=True)[:3],
            })
        output[field] = out
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
