"""Generate role-swap hard negatives and test frozen probes trained on the original notes.

In each quartet the word-and-punctuation multiset, target drug, value and context are invariant.
Only the drug next to each evidence span changes.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits



def read(path):
    return [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]


def generate(source):
    positives = sorted((n for n in source if n['split'] == 'holdout' and n['condition'] == 'both'),
                       key=lambda n: n['case_id'])
    drugs = list(dict.fromkeys(r['drug'] for r in positives))
    for j, r in enumerate(positives):
        target = r['drug']
        other = drugs[(drugs.index(target) + 1 + j % (len(drugs) - 1)) % len(drugs)]
        contexts = ('Лекарствена анамнеза', 'Справка от прегледа', 'Преглед на терапията', 'Амбулаторен запис')
        for d, t in ((False, False), (True, False), (False, True), (True, True)):
            head = contexts[j % len(contexts)] + '. '
            dose_a, dose_b = (target, other) if d else (other, target)
            time_a, time_b = (target, other) if t else (other, target)
            if j % 4 < 2:
                ds = f"Дозиране: {dose_a} {r['dose']}; за {dose_b} не е вписано. "
            else:
                ds = f"Дозиране: за {dose_b} не е вписано; {dose_a} {r['dose']}. "
            if j % 2:
                ts = f"Срок на прием: {time_a} {r['duration']}; за {time_b} няма данни."
            else:
                ts = f"Срок на прием: за {time_b} няма данни; {time_a} {r['duration']}."
            text = head + ds + ts
            condition = ('both' if d and t else 'dose' if d else 'duration' if t else 'none')
            yield {'id': f"swap-{r['case_id']}-{condition}", 'text': text, 'condition': condition,
                   'case_id': r['case_id'], 'group': 'swap-' + str(j % 4), 'split': 'holdout', 'drug': target,
                   'dose': r['dose'] if d else None, 'duration': r['duration'] if t else None}


def score(source, control, origacts, ctrlacts):
    with np.load(origacts, allow_pickle=False) as a, np.load(ctrlacts, allow_pickle=False) as b:
        orig_by_id = {r['id']: r for r in source}
        ctrl_by_id = {r['id']: r for r in control}
        orig = [orig_by_id[i] for i in a['ids']]
        swap = [ctrl_by_id[i] for i in b['ids']]
        train = np.array([i for i, row in enumerate(orig) if row['split'] == 'train'])
        vec = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), max_features=20000, min_df=2)
        text_train = vec.fit_transform([orig[i]['text'] for i in train])
        text_test = vec.transform([r['text'] for r in swap])
        mats = {'text_char_tfidf': (text_train, text_test)}
        mats.update({k: (normalize(a[k][train]), normalize(b[k])) for k in ('raw', 'sparse')})
        out = {}
        for rep, (x, z) in mats.items():
            out[rep] = {}
            for field, second in [('dose', 'duration'), ('duration', 'dose')]:
                train_labels = [orig[i][field] is not None for i in train]
                y = np.array([row[field] is not None for row in swap])
                model = LogisticRegression(C=1, max_iter=1500, random_state=42).fit(x, train_labels)
                scores = model.predict_proba(z)[:, 1]
                pred = scores >= .5
                tn, fp, fn, tp = [int(i) for i in confusion_matrix(y, pred, labels=[False, True]).ravel()]
                index = {(r['case_id'], r[second] is not None, bool(y[i])): i for i, r in enumerate(swap)}
                delta = np.array([scores[i] - scores[index[(c, s, False)]] for (c, s, f), i in index.items() if f])
                eps = 1e-10
                out[rep][field] = {'f1': f1_score(y, pred), 'sensitivity': tp / (tp + fn),
                                   'specificity': tn / (tn + fp), 'auroc': roc_auc_score(y, scores),
                                   'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn,
                                   'pairs': len(delta), 'pair_order_accuracy': float(np.mean((delta > eps) + .5 * (abs(delta) <= eps))),
                                   'mean_paired_probability_delta': float(delta.mean())}
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/notes.jsonl'))
    p.add_argument('--control', type=Path, default=Path('data/binding_control.jsonl'))
    p.add_argument('--orig-acts', type=Path)
    p.add_argument('--control-acts', type=Path)
    p.add_argument('--out', type=Path, default=Path('results/binding_control.json'))
    args = p.parse_args()
    source = read(args.data)
    if not args.orig_acts and not args.control_acts:
        rows = list(generate(source))
        buckets = {}
        for r in rows:
            bag = Counter(re.findall(r"\w+|[^\w\s]", r['text'].lower()))
            assert buckets.setdefault(r['case_id'], bag) == bag, r['id']
        args.control.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')
        print(f'{len(rows)} word-inventory-matched control notes')
    elif args.orig_acts and args.control_acts:
        with threadpool_limits(limits=2):
            out = score(source, read(args.control), args.orig_acts, args.control_acts)
        args.out.write_text(json.dumps(out, indent=2)+'\n')
        print(args.out)
    else:
        p.error('supply both activation files to score')


if __name__ == '__main__':
    main()
