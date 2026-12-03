"""Analyze held-out Bulgarian medication note representations.

The binary readouts measure information in activations, not the generative
model's ability to extract a drug, a dose, or a duration. Clusters are fit
without labels on the training rows, and assigned on the holdout rows.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             average_precision_score, confusion_matrix, f1_score,
                             roc_auc_score, silhouette_score)
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

SEED = 42


def load_data(data, activations):
    notes = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines() if line.strip()]
    index = {str(r["id"]): r for r in notes}
    if len(index) != len(notes):
        raise ValueError("Duplicate note IDs")
    with np.load(activations, allow_pickle=False) as archive:
        ids = [i.decode() if isinstance(i, bytes) else str(i) for i in archive["ids"]]
        if len(set(ids)) != len(ids) or set(ids) != set(index):
            raise ValueError("Activation IDs must match note IDs without duplicates")
        rows = [index[i] for i in ids]
        matrices = {key: archive[key] for key in ("raw", "sparse") if key in archive.files}
        if "raw" not in matrices:
            raise ValueError("Missing raw representation")
        feature_ids = archive["sparse_feature_ids"] if "sparse_feature_ids" in archive.files else None
    for name, x in matrices.items():
        if x.ndim != 2 or x.shape[0] != len(rows) or x.shape[1] == 0 or not np.isfinite(x).all():
            raise ValueError(f"{name} must be a finite N x D array aligned with ids")
    if feature_ids is not None and (feature_ids.ndim != 1 or len(feature_ids) != matrices["sparse"].shape[1]):
        raise ValueError("sparse_feature_ids must map every sparse column")
    return rows, matrices, feature_ids


def probe(x, labels, train, test, rows, other_label):
    """Fit on train and optionally score within-case contrasts on holdout."""
    if len(np.unique(labels[train])) != 2 or len(np.unique(labels[test])) != 2:
        raise ValueError("Each split needs both classes for each target")
    model = LogisticRegression(C=1, max_iter=1500, random_state=SEED)
    model.fit(x[train], labels[train])
    score = model.predict_proba(x[test])[:, 1]
    pred = (score >= .5).astype(int)
    target = labels[test]
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(target, pred, labels=[0, 1]).ravel()]
    # Compare counterfactual variants with the same case and same value
    # of the other presence label. Never compare across templates or drugs.
    by_case = {}
    for i, j in enumerate(test):
        if rows[j].get("case_id") is not None:
            key = (rows[j]["group"], rows[j]["case_id"], rows[j][other_label] is not None)
            by_case.setdefault(key, {0: [], 1: []})[target[i]].append(score[i])
    diffs = np.array([a-b for values in by_case.values()
                      for a in values[1] for b in values[0]])
    matched = ({"pairs": len(diffs), "pair_ordering_accuracy": float(
        np.mean((diffs > 1e-10) + .5 * (np.abs(diffs) <= 1e-10))),
        "mean_positive_minus_negative_probability": float(diffs.mean())} if len(diffs) else None)
    return {
        "matched_cases": matched,
        "auroc": float(roc_auc_score(target, score)),
        "average_precision": float(average_precision_score(target, score)),
        "f1": float(f1_score(target, pred, zero_division=0)),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "error_offsets": np.flatnonzero(pred != target).tolist(),
    }


def cluster(x, rows, train, test, k, feature_ids=None):
    if k < 2 or k >= min(len(train), len(test)):
        raise ValueError("k must be at least 2 and less than both split sizes")
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED)
    km.fit(x[train])
    labels = km.predict(x[test])
    condition = [rows[i]["condition"] for i in test]
    drug = [rows[i].get("drug") for i in test]
    group = [rows[i]["group"] for i in test]
    drug = [str(d) for d in drug]
    group = [str(g) for g in group]
    values = np.unique(labels)
    result = {
        "k": k, "occupied_holdout_clusters": len(values),
        "silhouette": float(silhouette_score(x[test], labels, metric="euclidean")) if 1 < len(values) < len(test) else None,
        "ari_condition": float(adjusted_rand_score(condition, labels)),
        "ami_condition": float(adjusted_mutual_info_score(condition, labels)),
        "ami_drug": float(adjusted_mutual_info_score(drug, labels)),
        "ami_template": float(adjusted_mutual_info_score(group, labels)),
    }
    details = []
    for c in range(k):
        a = train[km.labels_ == c]
        b = test[labels == c]
        record = {"cluster": c, "train_n": len(a), "holdout_n": len(b),
                  "holdout_conditions": dict(Counter(rows[i]["condition"] for i in b)),
                  "holdout_drugs": dict(Counter(str(rows[i].get("drug")) for i in b)),
                  "holdout_groups": dict(Counter(str(rows[i]["group"]) for i in b))}
        if len(b):
            d = ((x[b] - km.cluster_centers_[c]) ** 2).sum(axis=1)
            record["representatives"] = [rows[i]["id"] for i in b[np.argsort(d)[:3]]]
        else:
            record["representatives"] = []
        if feature_ids is not None and len(a) and len(a) < len(train):
            rest = train[km.labels_ != c]
            d = x[a].mean(axis=0) - x[rest].mean(axis=0)
            top = np.argsort(d)[::-1]
            record["enriched_training_features"] = [
                {"feature": int(feature_ids[i]), "mean_normalized_difference": float(d[i]),
                 "train_cluster_active_fraction": float(np.mean(x[a, i] != 0)),
                 "train_other_active_fraction": float(np.mean(x[rest, i] != 0))}
                for i in top[:5] if d[i] > 0
            ]
        details.append(record)
    result["details"] = details
    return result, labels


def write_report(result, path):
    train, test = result["train_size"], result["holdout_size"]
    lines = ["# Activation analysis", "", f"{train} training notes and {test} held-out notes.",
             "Template groups are disjoint between splits. Models and normalizers do not learn from holdout rows.",
             "", "## Linear probes: presence, not exact extraction", "",
             "| Representation | Target | AUROC | AP | F1 | Sensitivity | Specificity | TP / FN / FP / TN |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, targets in result["probes"].items():
        for label, met in targets.items():
            lines.append(f"| {name} | {label} | {met['auroc']:.3f} | {met['average_precision']:.3f} | "
                         f"{met['f1']:.3f} | {met['sensitivity']:.3f} | {met['specificity']:.3f} | "
                         f"{met['tp']} / {met['fn']} / {met['fp']} / {met['tn']} |")
    lines += ["", "Matched-case ordering compares variants of the same case that differ only in the target field's presence (ties count as half).", "",
              "| Representation | Target | Matched pairs | Correct order | Mean probability change |",
              "|---|---|---:|---:|---:|"]
    for name, targets in result["probes"].items():
        for label, met in targets.items():
            m = met["matched_cases"]
            if m:
                lines.append(f"| {name} | {label} | {m['pairs']} | {m['pair_ordering_accuracy']:.3f} | "
                             f"{m['mean_positive_minus_negative_probability']:+.3f} |")
    lines += ["", "## Train-only clustering, evaluated on held-out notes", "",
              "| Representation | Condition ARI | Condition AMI | Drug AMI | Template AMI | Silhouette | Occupied |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, m in result["clusters"].items():
        s = f"{m['silhouette']:.3f}" if m['silhouette'] is not None else "n/a"
        lines.append(f"| {name} | {m['ari_condition']:.3f} | {m['ami_condition']:.3f} | "
                     f"{m['ami_drug']:.3f} | {m['ami_template']:.3f} | {s} | "
                     f"{m['occupied_holdout_clusters']}/{m['k']} |")
    lines += ["", "K-means uses Euclidean distance on L2-normalized note vectors. AMI is adjusted for chance. "
              "Sparse-feature enrichment is descriptive and is measured on training data only. "
              "The probes are correlational, and results on synthetic notes do not establish clinical validity.",
              "", "## Holdout cluster composition", ""]
    for name, m in result["clusters"].items():
        lines.append(f"**{name}**")
        lines.append("")
        for c in m["details"]:
            mix = ", ".join(f"{key}: {value}" for key, value in sorted(c["holdout_conditions"].items()))
            tops = ", ".join(str(f["feature"]) for f in c.get("enriched_training_features", []))
            tail = f"; enriched SAE feature IDs: {tops}" if tops else ""
            lines.append(f"- Cluster {c['cluster']}: {c['holdout_n']} holdout notes ({mix or 'none'}){tail}.")
        lines.append("")
    path.write_text("\n".join(lines).rstrip()+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--activations", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()
    rows, matrices, feature_ids = load_data(args.data, args.activations)
    train = np.array([i for i, r in enumerate(rows) if r["split"] == "train"], dtype=int)
    test = np.array([i for i, r in enumerate(rows) if r["split"] in ("holdout", "test")], dtype=int)
    if not len(train) or not len(test) or len(train) + len(test) != len(rows):
        raise ValueError("Expected train and holdout/test splits only")
    if {rows[i]["group"] for i in train} & {rows[i]["group"] for i in test}:
        raise ValueError("Template groups must not overlap between train and holdout")
    result = {"train_size": len(train), "holdout_size": len(test),
              "train_conditions": dict(Counter(rows[i]["condition"] for i in train)),
              "holdout_conditions": dict(Counter(rows[i]["condition"] for i in test)),
              "probes": {}, "clusters": {}}
    assignments = {}
    def run_probes(name, x):
        result["probes"][name] = {}
        for label in ("dose", "duration"):
            y = np.array([r[label] is not None for r in rows], dtype=int)
            m = probe(x, y, train, test, rows, "duration" if label == "dose" else "dose")
            m["error_note_ids"] = [rows[test[i]]["id"] for i in m.pop("error_offsets")]
            result["probes"][name][label] = m
    with threadpool_limits(limits=2):
        tfidf = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=20000, min_df=2)
        tfidf.fit([rows[i]["text"] for i in train])
        run_probes("text_char_tfidf", tfidf.transform([r["text"] for r in rows]))
        for name, x in matrices.items():
            if name == "sparse" and feature_ids is None:
                feature_ids = np.arange(x.shape[1])
            x = normalize(x.astype(np.float32, copy=False), norm="l2")
            run_probes(name, x)
            result["clusters"][name], assignments[name] = cluster(
                x, rows, train, test, args.k, feature_ids if name == "sparse" else None)
        raw = normalize(matrices["raw"].astype(np.float32, copy=False), norm="l2")
        if min(len(train), raw.shape[1]) > 1:
            pca = PCA(n_components=2, random_state=SEED).fit(raw[train])
            coords = pca.transform(raw[test])
        else:
            coords = np.zeros((len(test), 2))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    write_report(result, args.out_dir / "analysis.md")
    with (args.out_dir / "holdout_assignments.jsonl").open("w", encoding="utf-8") as f:
        for i, j in enumerate(test):
            f.write(json.dumps({"id": rows[j]["id"], "condition": rows[j]["condition"],
                                "raw_pc1": float(coords[i, 0]), "raw_pc2": float(coords[i, 1]),
                                "clusters": {n: int(a[i]) for n, a in assignments.items()}},
                               ensure_ascii=False)+"\n")
    print(args.out_dir / "analysis.md")


if __name__ == "__main__":
    main()
