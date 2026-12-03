"""Generate study write-up after evaluating the frozen primary analysis."""
import argparse,csv,json
from pathlib import Path
import numpy as np

def render(path):
    s=json.loads((path/'summary.json').read_text())
    ll=s['readouts']; en,bg=ll['en'],ll['bg']
    A=en['A']['fixed_query_keys']; B=bg['A']['fixed_query_keys']
    f=lambda t:f'{t:+.3f}'
    p=lambda t:f'{100*t:.1f}%'
    C1=en['C']['name_attention']['0']; C2=bg['C']['name_attention']['0']
    KA=en['C']['fixed_query_keys']; KB=bg['C']['fixed_query_keys']
    b1=en['B']['fixed_query_keys']; b2=bg['B']['fixed_query_keys']
    lines=[
'# Drug-name attachment versus proximity in Gemma 3 270M',
'',
'**Main finding:** On competing-name prompts, L10H3 often attends more to the true owner than to the closer rival, but this mostly disappears in the L11H2 digit-key readout. Name attention is not the same as a usable drug-duration binding.',
'',
'256 synthetic notes (32 per condition per language), each queried twice for 512 prompts. Aspirin/metformin and 4/7 were counterbalanced. Within language, the drug names have matched token counts (English one token each; Bulgarian three). The Bulgarian notes were written in Bulgarian rather than mechanically translated; no independent native-speaker check was obtained. Candidate names and digits were identified by tokenizer offsets. See `PREREGISTRATION.md` and `results/frozen_inputs.json` for the outcome rules and pre-inference hashes.',
'',
'## 1. L10H3 drug-name attention at the source digit',
'',
'The primary unit is the note and only the first source digit is diagnostic in C. Attention is summed over every subword of each name; both queries from the same note yield identical L10H3 name attention.',
'',
'| First source digit | English | Bulgarian |',
'|---|---:|---:|',
f'| A: mean mass on owner, no visible rival | {p(en["A"]["name_attention"]["0"]["mean_owner_mass"])} | {p(bg["A"]["name_attention"]["0"]["mean_owner_mass"])} |',
'| B: first digit before both names | 0% on either name | 0% on either name |',
f'| C: correct owner beats visible, closer rival | {C1["owner_wins"]}/32 | {C2["owner_wins"]}/32 |',
f'| C: mean mass on owner / rival | {p(C1["mean_owner_mass"])} / {p(C1["mean_rival_mass"])} | {p(C2["mean_owner_mass"])} / {p(C2["mean_rival_mass"])} |',
f'| D: mean mass on owner, longer gap | {p(en["D"]["name_attention"]["0"]["mean_owner_mass"])} | {p(bg["D"]["name_attention"]["0"]["mean_owner_mass"])} |',
'',
f'**Preregistered C decision:** English **{s["preregistered_C_verdict"]["en"]}** ({C1["owner_wins"]}/32, one below 75%); Bulgarian **{s["preregistered_C_verdict"]["bg"]}** ({C2["owner_wins"]}/32, exactly 75%). The rival won the remaining {C1["rival_wins"]} and {C2["rival_wins"]}, respectively. Neither result fits a hard nearest-preceding rule. The one-note difference at the cutoff is not evidence that Bulgarian and English use different mechanisms. The bootstrap intervals from only eight frames are descriptive and wide.',
'',
'Exploratory breakdown: in English, clause frames and explicit ordinal/course-reference frames score **12/16** and **11/16**. In Bulgarian, they score **8/16** and **16/16**. This points to sensitivity to wording, especially explicit reference cues in Bulgarian, not a demonstration of context-independent semantic binding. These frame families vary in several ways, so this is not an isolated causal test of a particular cue. The correct owner is also the first named drug in the focal C notes; C alone cannot exclude an earliest-name heuristic. An informative next control would make both the first and the nearest drug mentions belong to the distractor while keeping the grammatical owner unambiguous.',
'',
'B cannot test literal lookahead at the digit. The first digit sees neither name and the second sees only the wrong earlier name. Own-name attention is exactly zero at both source digits; the first digit’s candidate key is bitwise unchanged by the downstream name swaps. At the second digit, the wrong earlier name can affect its key.',
'',
'## 2. L11H2 digit keys, same query in both conditions',
'',
'Each score below substitutes the two same-position digit keys from the name-swapped note into the original L11H2 query. Positive favors the newly correct digit in that swapped note. The drug names are the only changed input tokens.',
'',
'| Mean donorward QK score shift | English | Bulgarian |',
'|---|---:|---:|']
    for c in 'ABCD':
        for lab,col in [(c+' (both keys)','key_swap_both')]:
            lines.append(f'| {lab} | {f(en[c]["fixed_query_keys"][col])} | {f(bg[c]["fixed_query_keys"][col])} |')
    lines+=['',
f'C retains only **{100*KA["key_swap_both"]/A["key_swap_both"]:.1f}% EN / {100*KB["key_swap_both"]/B["key_swap_both"]:.1f}% BG** of the signed baseline score. The focal first-key term alone drops from {f(A["key_swap_first"])} to {f(KA["key_swap_first"])} EN and {f(B["key_swap_first"])} to {f(KB["key_swap_first"])} BG. B’s negative result is entirely from the second digit ({f(b1["key_swap_second"])} EN, {f(b2["key_swap_second"])} BG), not evidence of future-name encoding.',
'',
'By A→D, first-digit owner attention falls in 32/32 matched design cells in each language, and fixed-query key sensitivity weakens even without a competing prior name. This is a joint distance-and-wording comparison, not a pure distance intervention: the gap text and local clause structure also change. The Bulgarian raw token gaps are longer, so cross-language magnitudes should not be treated as distance-matched.',
'',
'## 3–4. Digit-attention rank and unrestricted behavior',
'',
'Both-query metrics count one note only if both queries are right. The behavioral endpoint is an exact amount and unit from greedy generation, not a forced 4-versus-7 comparison.',
'',
'| Condition | L11H2 both ranks, EN / BG | Greedy both correct, EN / BG |',
'|---|---:|---:|']
    for c in 'ABCD':
        x,y=en[c],bg[c]
        lines.append(f'| {c} | {x["digit_attention_both"]}/32 / {y["digit_attention_both"]}/32 | {x["exact_greedy_both"]}/32 / {y["exact_greedy_both"]}/32 |')
    lines+=['',
'In **every C note in both languages**, querying either drug produced the same exact, well-formed amount and unit: the first duration. The first-owner query was right in 32/32 notes and the other query in 0/32 per language. This is a query-insensitive first-duration fallback on C, not a formatting failure. Bulgarian B nevertheless solved both queries in 5/32 notes despite no L10H3 lookahead, consistent with some downstream or parallel recovery.',
'',
'The collapse in C is already visible at the fixed-query key readout. That rules out a story where C succeeds through L11H2 and fails only at the final output. It does not by itself separate a weak L10H3 value write from a weak L11 key projection, other changes in the intervening residual, or additional routes. B can reveal downstream recovery despite the causal mask, but any such recovery is not this head looking ahead at the digit.',
'',
'## Reproduce',
'',
'Use the base FP32 ONNX model, pinned revision `f432e832a60ad22394057c85d45ed5007da3f571`, checksum `4bd26817fda6245bd28674bd967e19095ac18486e5b8580e0a8a9d06fd3aa220`. The assets folder must contain `model.onnx`, `config.json`, and `tokenizer.json`.',
'',
'```bash',
'pip install numpy onnx==1.20.1 onnxruntime==1.24.4 tokenizers==0.22.2 matplotlib',
'python run_probes.py --assets /path/to/assets --records data/inputs.json --prereg PREREGISTRATION.md --out results',
'python summarize.py results',
'python plot.py results/summary.json Binding_vs_Proximity.png',
'```','']
    return '\n'.join(lines)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('results',type=Path);p.add_argument('report',type=Path);a=p.parse_args()
    a.report.write_text(render(a.results))
