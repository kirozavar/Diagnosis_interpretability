"""Render held-out probe performance and unsupervised cluster alignment."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    p = parser.parse_args().results
    note = json.loads((p / 'note/metrics.json').read_text())
    swap = json.loads((p / 'binding_control.json').read_text())
    colors = ['#64748b', '#267d83', '#5a41aa']
    reps = ['text_char_tfidf', 'raw', 'sparse']
    labels = ['Character TF-IDF', 'Raw residual', 'Gemma Scope SAE']
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), layout='constrained')
    for ax, title, source, field in [(axes[0], 'A. Original holdout', note['probes'], 'f1'),
                                     (axes[1], 'B. Drug-name swap control', swap, 'pair_order_accuracy')]:
        for j, (rep, color, label) in enumerate(zip(reps, colors, labels)):
            vals = [source[rep][t][field] for t in ('dose', 'duration')]
            bars = ax.bar(np.arange(2) + (j-1)*.23, vals, width=.22, label=label, color=color)
            ax.bar_label(bars, fmt='%.2f', fontsize=8, padding=2)
        ax.set_xticks(range(2), ['Dose', 'Duration'])
        ax.set_ylim(0, 1.15)
        ax.set_ylabel('F1' if ax is axes[0] else 'Matched-pair ordering accuracy')
        if ax is axes[1]:
            ax.axhline(.5, color='#334155', alpha=.7, linestyle=':', lw=1.2)
            ax.text(.95, .44, 'Chance', ha='right', transform=ax.get_yaxis_transform(), fontsize=8)
        ax.set_title(title, loc='left', fontweight='bold', fontsize=11)
    ax = axes[2]
    for j, (rep, color) in enumerate(zip(reps[1:], colors[1:])):
        vals = [note['clusters'][rep][f'ami_{key}'] for key in ('condition', 'drug', 'template')]
        bars = ax.bar(np.arange(3) + (j-.5)*.31, vals, width=.30, color=color)
        ax.bar_label(bars, fmt='%.2f', fontsize=8, padding=2)
    ax.set_xticks(range(3), ['Condition', 'Drug', 'Template'])
    ax.axhline(0, color='#334155', lw=.8)
    ax.set_ylim(-.09, .6)
    ax.set_ylabel('Adjusted mutual information')
    ax.set_title('C. What clusters align with', loc='left', fontweight='bold', fontsize=11)
    for ax in axes:
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y', color='#cbd5e1', alpha=.6)
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=3, frameon=False)
    fig.suptitle('Bulgarian clinical-note pilot | Gemma 3 270M + Gemma Scope 2', fontsize=14, fontweight='bold')
    fig.savefig(p / 'gemma_scope_results.png', dpi=180, facecolor='white')


if __name__ == '__main__':
    main()
