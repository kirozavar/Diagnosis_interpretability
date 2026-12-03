"""Generate fully synthetic Bulgarian notes, not clinical advice or patient data."""
import argparse
import collections
import itertools
import json
from pathlib import Path
import random

# Each inner tuple contains aliases, dummy dose strings, and a plausible context.
DRUGS = [
    (("парацетамол", "Paracetamol"), ("500 мг", "0,5 g", "1 табл. от 500 mg"), "главоболие"),
    (("ибупрофен", "Ibuprofen"), ("200 mg", "400 мг", "1 табл. от 200 mg"), "болка в коляното"),
    (("цетиризин", "Cetirizine"), ("10 мг", "5 mg", "1 табл. от 10 мг"), "алергичен ринит"),
    (("лоратадин", "Loratadine"), ("10 mg", "10 мг дневно", "1 таблетка от 10 mg"), "сърбеж"),
    (("омепразол", "Omeprazole"), ("20 mg", "20 мг сутрин", "1 капс. от 20 mg"), "киселини"),
    (("мелатонин", "Melatonin"), ("1 мг", "2 mg", "1 табл. от 1 mg"), "нарушен сън"),
    (("симетикон", "Simethicone"), ("40 мг", "80 mg", "1 капс. от 40 мг"), "подуване на корема"),
    (("пантопразол", "Pantoprazole"), ("20 мг", "40 mg", "1 табл. от 20 mg"), "рефлукс"),
]
DURATIONS = ("за 3 дни", "в продължение на 5 дни", "за една седмица", "курс от 10 дни",
             "общо 7 дни", "в рамките на две седмици", "за 72 часа", "до седмия ден")
LEAD = (
    "Оплаквания: {indication}. Пациент на {age} г. от {days} дни съобщава симптоми.",
    "Контролен преглед. Темп. {temp} °C, пулс {pulse}/мин. Водещо оплакване: {indication}.",
    "Анамнеза: {indication} с начало преди {days} дни. Тегло {weight} kg.",
    "Лист № {seq}. Отбелязано е {indication}. След {days} дни е предвиден контрол.",
    "Телефонна консултация: {indication}. Оценка на дискомфорта {pain}/10. Приемът е обсъден.",
    "В амбулаторния преглед са отчетени пулс {pulse}/мин и {temp} °C. Симптом: {indication}.",
    "Към момента: {indication}. Начало преди {days} дн.; кръвно 120/80.",
    "На {age} г., с оплакване {indication}. Номер на посещението: {seq}.",
    "При снета анамнеза: {indication}; {days} дни до настоящия преглед.",
    "Пациентът съобщава {indication}. Измерени са {temp} °C и тегло {weight} кг.",
    "Електронен запис № {seq}: {indication}. Състоянието е проследено по телефона.",
    "Кратък запис при изписване: {indication}. Пулс {pulse}/мин, възраст {age} г.",
)
# Entire surface-template families are kept on one side of the split.
FORM = (
    "Лечение: {target}.", "В домашната терапия е вписан {target}.",
    "План от днешния преглед: приема {target}.", "Пациентът съобщава прием на {target}.",
    "Медикамент в амбулаторния лист: {target}.", "В раздел „Терапия“ фигурира {target}.",
    "За обсъденото оплакване е отбелязано: {target}.", "Текущ прием според анамнезата: {target}.",
    "Уточнение към списъка с медикаменти: {target}; промените са отразени в листа.",
    "Като част от плана за вкъщи в епикризата е указан {target}.",
    "Ред от лекарствения списък — {target}.", "От свободния текст на прегледа: приемал е {target}.",
)
TAIL = (
    "Последващ контрол след {follow} дни.",
    "В стар лист е вписана ацетилсалицилова киселина 100 mg.",
    "Правен е преглед на {visit}. Няма данни за лабораторни промени.",
    "В придружаващия лист магнезий 200 mg за 14 дни е описан отделно.",
    "Общите указания са обсъдени; повторна оценка след {follow} дни.",
    "Съпътстваща анамнеза: витамин D 1000 IU за 30 дни; отделен запис.",
)
CONDITIONS = tuple(itertools.product((False, True), repeat=2))


def make_notes(seed=2602, per_family=8):
    """Emit 4 counterfactual variants per underlying case."""
    rng = random.Random(seed)
    rows = []
    for family, form in enumerate(FORM):
        for case in range(per_family):
            aliases, doses, indication = DRUGS[(case + family) % len(DRUGS)]
            drug = rng.choice(aliases)
            dose = rng.choice(doses)
            duration = rng.choice(DURATIONS)
            tail_form = TAIL[(case + 2 * family) % len(TAIL)]
            meta = dict(indication=indication, age=rng.randint(22, 75),
                        days=rng.randint(2, 20), pulse=rng.randint(63, 96),
                        temp=f"36,{rng.randint(2, 9)}", weight=rng.randint(52, 94),
                        seq=7100 + 100 * family + case, pain=rng.randint(2, 6),
                        follow=rng.choice((4, 8, 12, 21)),
                        visit=f"{rng.randint(1, 28):02d}.11.")
            left = LEAD[family].format(**meta)
            right = tail_form.format(**meta)
            for with_dose, with_duration in CONDITIONS:
                condition = ("both" if with_dose and with_duration else
                             "dose" if with_dose else "duration" if with_duration else "none")
                parts = [drug]
                if with_dose:
                    parts.append(dose)
                if with_duration:
                    parts.append(duration)
                # Change word order across cases, not across the factorial conditions.
                if case % 3 == 2 and with_dose and with_duration:
                    parts[1:] = [duration, dose]
                sep = (" ", ", ", " — ")[(case + family) % 3]
                med = sep.join(parts)
                block = form.format(target=med)
                if family in (2, 7, 10):
                    note = f"{block} {left} {right}"
                    block_start = 0
                else:
                    note = f"{left} {block} {right}"
                    block_start = len(left) + 1
                med_start = block_start + len(form.split("{target}", 1)[0])
                evidence = {}
                for key, value in (("drug", drug), ("dose", dose if with_dose else None),
                                   ("duration", duration if with_duration else None)):
                    if value is None:
                        evidence[key] = None
                    else:
                        start = med_start + med.index(value)
                        evidence[key] = {"start": start, "end": start + len(value)}
                rows.append(dict(id=f"f{family:02d}-c{case:02d}-{condition}", text=note,
                                 condition=condition, group=f"family-{family:02d}",
                                 case_id=f"f{family:02d}-c{case:02d}",
                                 split="train" if family < 8 else "holdout",
                                 drug=drug, dose=dose if with_dose else None,
                                 duration=duration if with_duration else None, evidence=evidence))
    rng.shuffle(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/notes.jsonl"))
    parser.add_argument("--seed", type=int, default=2602)
    parser.add_argument("--per-family", type=int, default=8, help="underlying cases per template family")
    args = parser.parse_args()
    if args.per_family < 1:
        parser.error("--per-family must be positive")
    rows = make_notes(args.seed, args.per_family)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} rows to {args.out}")
    print(dict(sorted(collections.Counter((r["split"], r["condition"]) for r in rows).items())))


if __name__ == "__main__":
    main()
