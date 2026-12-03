"""Summarize bilingual cosine similarities using matched and unmatched duration cases."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main():
    directory = Path('results')
    cases = {(r['case_id'],r['lang']):r for r in map(json.loads,Path('cases.jsonl').read_text(encoding='utf-8').splitlines())}
    with np.load(directory/'edits.npz',allow_pickle=False) as dat:
        ids = dat['ids']
        bg = {k:i for i,(k,l) in enumerate(zip(ids, dat['langs'])) if l=='bg'}
        en = {k:i for i,(k,l) in enumerate(zip(ids, dat['langs'])) if l=='en'}
        keys = sorted(bg)
        same = np.array([[cases[(k,'bg')]['unit']==cases[(j,'en')]['unit'] for j in keys] for k in keys])
        eye = np.eye(len(keys),dtype=bool)
        vectors = {'Duration span': dat['phrase_mean'], 'Next four tokens':dat['suffix_pos']-dat['suffix_neg'],
                   'Last lexical token':dat['last_pos']-dat['last_neg']}
        summary = {}
        for label, x in vectors.items():
            x = x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
            cos = x[[bg[k] for k in keys]] @ x[[en[k] for k in keys]].T
            summary[label] = {'matched':float(cos[eye].mean()),'different_case':float(cos[~eye].mean()),
                              'different_case_same_unit':float(cos[same&~eye].mean())}
    path = directory/'same_unit_control.json'
    path.write_text(json.dumps(summary,indent=2)+'\n')
    print(path,summary)
    fig,ax = plt.subplots(figsize=(8.8,4.4),layout='constrained')
    xs = np.arange(len(summary))
    for j,(k,c,title) in enumerate(zip(('matched','different_case','different_case_same_unit'),
                                       ('#5b43bd','#8394a9','#369092'),
                                       ('Matching translation','Different case','Different case, same unit'))):
        bars = ax.bar(xs+(j-1)*.22,[r[k] for r in summary.values()],width=.20,color=c,label=title)
        ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
    ax.set_xticks(xs,list(summary))
    ax.set_ylabel('Mean Bulgarian–English cosine similarity')
    ax.set_ylim(0,.71)
    ax.set_title('Shared SAE structure is strongest inside duration phrases',loc='left',size=13,weight='bold')
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',alpha=.3)
    ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',ncols=3,frameon=False)
    fig.savefig(directory/'bilingual_sae_comparison.png',dpi=180,facecolor='white')

if __name__ == '__main__':
    main()
