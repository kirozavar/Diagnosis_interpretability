"""Render held-out raw residual patch margins and flip counts."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main():
    root=Path('results')
    a=json.loads((root/'summary.json').read_text())
    rows=a['layers']
    x=np.arange(len(rows))
    recipient=a['mean_clean_recipient_margin']
    donor=a['mean_true_donor_margin']
    fig,ax=plt.subplots(2,1,figsize=(8.8,6.1),sharex=True,
                        gridspec_kw={'height_ratios':[2.25,1]},layout='constrained')
    col='#5d42b7'
    ax[0].plot(x,[r['mean_recipient_margin'] for r in rows],'o-',color=col,lw=2,ms=5,label='Digit resid_pre patch')
    ax[0].axhline(recipient,ls='--',color='#326a71',label=f'Clean recipient ({recipient:+.2f})')
    ax[0].axhline(donor,ls='--',color='#996620',label=f'True donor ({donor:+.2f})')
    ax[0].axhline(0,color='#334155',lw=.8)
    ax[0].set_ylabel('Recipient − donor digit logit')
    ax[0].set_title('A. Mean answer margin',loc='left',size=11,weight='bold')
    ax[0].legend(fontsize=8,frameon=False)
    ax[1].bar(x,[r['flips'] for r in rows],color=col,width=.66)
    ax[1].set_yticks([0,4,8,12,16])
    ax[1].set_ylabel('Flips / 16')
    ax[1].set_title('B. Reciprocal directions favoring the donor digit',loc='left',size=11,weight='bold')
    for axis in ax:
        axis.spines[['top','right']].set_visible(False)
        axis.grid(axis='y',color='#d6dce7',alpha=.7)
        axis.set_axisbelow(True)
    ax[1].set_xticks(x)
    ax[1].set_xlabel('Gemma 3 270M decoder layer (zero-based)')
    fig.suptitle('Swapping the digit residual: layer-by-layer positive control',weight='bold',size=14)
    fig.savefig(root/'residual_sweep.png',dpi=180,facecolor='white')

if __name__=='__main__': main()
