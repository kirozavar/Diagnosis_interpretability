"""Score greedy continuations for the fixed, synthetic bilingual duration benchmark.

No clinical inference is performed. We compare only the literal first output line
with the gold, allowing standalone bilingual quantity/unit equivalents. Code does
not search prose for a favorable substring or repair malformed answers.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import unicodedata


_WORDS = {
    "one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,
    "eight":8,"nine":9,"ten":10,"eleven":11,"twelve":12,"twenty four":24,"forty eight":48,
    "един":1,"една":1,"едно":1,"два":2,"две":2,"три":3,"четири":4,"пет":5,
    "шест":6,"седем":7,"осем":8,"девет":9,"десет":10,"единадесет":11,
    "дванадесет":12,"двадесет и четири":24,"четиридесет и осем":48,
}
_UNITS = {
    "day":"day","days":"day","d":"day","ден":"day","дни":"day","дн.":"day",
    "hour":"hour","hours":"hour","h":"hour","hr":"hour","hrs":"hour","час":"hour","часа":"hour","часове":"hour","ч.":"hour",
    "week":"week","weeks":"week","wk":"week","wks":"week","седмица":"week","седмици":"week","седм.":"week",
    "month":"month","months":"month","mo":"month","mos":"month","месец":"month","месеца":"month","месеци":"month","мес.":"month",
}


def parse_output(output):
    """Return (kind, amount, unit, first_line) for one raw greedy continuation."""
    first_line = output.splitlines()[0] if output.splitlines() else ""
    normalized = " ".join(unicodedata.normalize("NFC", first_line).casefold().split())
    if normalized == "none":
        return "none", None, None, first_line
    pattern = r"([0-9]+|[^0-9\W]+(?:(?: |-)[^0-9\W]+)*) ([^0-9\W]+\.?)"
    match = re.fullmatch(pattern, normalized)
    if not match:
        return "malformed", None, None, first_line
    amount_raw, unit_raw = match.groups()
    amount = int(amount_raw) if amount_raw.isascii() and amount_raw.isdigit() else _WORDS.get(amount_raw.replace("-", " "))
    unit = _UNITS.get(unit_raw)
    if amount is None or unit is None:
        return "malformed", None, None, first_line
    return "duration", amount, unit, first_line


def score(predictions, gold):
    """Return per-row judgments and counts, never treating missing rows as tests."""
    by_key = {(r["case_id"],r["lang"]): r for r in gold}
    if len(by_key) != len(gold):
        raise ValueError("Duplicate gold case/language")
    outcomes = []
    summaries = defaultdict(Counter)
    seen = set()
    for r in predictions:
        case, lang, mode, variant = (r[k] for k in ("case_id","lang","mode","variant"))
        if mode not in ("zero_shot","few_shot") or variant not in ("full","deleted"):
            raise ValueError(f"Unknown mode or variant: {mode}, {variant}")
        key = (case,lang,mode,variant)
        if key in seen:
            raise ValueError(f"Duplicate prediction: {key}")
        seen.add(key)
        target = by_key[(case,lang)]
        split = target["split"]
        raw = r["output"]
        kind, amount, unit, first_line = parse_output(raw)
        expected = target["expected_full" if variant=="full" else "expected_deleted"]
        semantic_match = ((kind=="duration" and (amount,unit)==(target["amount"],target["unit"]))
                          if variant=="full" else kind=="none")
        canonical_match = first_line.strip()==expected
        buckets = [
            (mode,lang,variant,split), (mode,lang,variant,"all"),
            (mode,"all",variant,split), (mode,"all",variant,"all"),
        ]
        for bucket in buckets:
            c = summaries[bucket]
            c["n"] += 1
            c["correct"] += semantic_match
            c["canonical_correct"] += canonical_match
            c[f"parsed_{kind}"] += 1
            c["false_duration_on_deleted"] += variant=="deleted" and kind=="duration"
        outcomes.append({**r,"split":split,"first_line":first_line,"parse":kind,
                         "predicted_amount":amount,"predicted_unit":unit,"expected":expected,
                         "correct":semantic_match,"canonical_correct":canonical_match})
    groups = []
    for key,c in sorted(summaries.items()):
        mode,lang,variant,split=key
        groups.append(dict(mode=mode,lang=lang,variant=variant,split=split,n=c["n"],
                           correct=c["correct"],accuracy=c["correct"]/c["n"],
                           canonical_correct=c["canonical_correct"],
                           canonical_accuracy=c["canonical_correct"]/c["n"],
                           none=c["parsed_none"],valid_duration=c["parsed_duration"],
                           malformed=c["parsed_malformed"],
                           false_duration_on_deleted=c["false_duration_on_deleted"]))
    # Explicitly expose unrun groups, including if development was reserved as exemplars.
    expected_per_group = Counter((r["lang"],r["split"]) for r in gold)
    coverage = [
        dict(mode=mode,lang=lang,variant=variant,split=split,expected=n,
             observed=summaries[(mode,lang,variant,split)]["n"])
        for mode in ("zero_shot","few_shot") for variant in ("full","deleted")
        for (lang,split),n in sorted(expected_per_group.items())
    ]
    return dict(n_predictions=len(outcomes),groups=groups,coverage=coverage,outcomes=outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--gold", type=Path, default=Path(__file__).with_name("gold.json"))
    args=parser.parse_args()
    gold=json.loads(args.gold.read_text(encoding="utf-8"))
    preds=(json.loads(line) for line in args.pred.read_text(encoding="utf-8").splitlines() if line.strip())
    result=score(preds,gold)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"Scored {result['n_predictions']} predictions; wrote {args.out}")
    for g in result["groups"]:
        if g["lang"]!="all" and g["split"]!="all":
            print(f"{g['mode']:9s} {g['lang']:2s} {g['variant']:7s} {g['split']:11s}: "
                  f"{g['correct']}/{g['n']} correct; {g['malformed']} malformed")


if __name__=="__main__":
    main()
