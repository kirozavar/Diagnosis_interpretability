"""Plot mirror sweeps, head sufficiency and the direct-edge necessity controls."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def load(p):
    return json.loads(Path(p).read_text())

def main():
    d=load('digit_summary.json')
    s=load('sweep/summary.json')
    heads=load('sufficiency/summary.json')['interventions']
    e={x['condition']:x for x in load('necessity/summary.json')['conditions']}
    fig,ax=plt.subplots(3,1,figsize=(8,9),layout='constrained',gridspec_kw={'height_ratios':[1.65,1,1.05]})
    first=ax[0]
    first.plot(np.arange(18),[r['mean_recipient_margin'] for r in d['layers']],'-o',ms=4,color='#6743b7',label='Digit token')
    for role,lab,c,style in [('answer_space','Answer position','#087e85','-o'),
                             ('cue_colon','Cue colon','#a26220','--'),
                             ('cue_Duration','Cue word “Duration”','#718096',':'),
                             ('time_unit','Duration unit','#a1b1c7','--')]:
        val=[r for r in s['layer_sweeps'] if r['role']==role]
        first.plot([r['layer'] for r in val],[r['mean_margin'] for r in val],style,ms=4,color=c,label=lab)
    first.axvspan(11.5,12.5,color='#dbe6f8',alpha=.5)
    first.axhline(0,color='#334155',lw=.8)
    first.set_xticks(range(18))
    first.set_ylim(-4.3,4.35)
    first.set_xlabel('Patched resid_pre layer (zero-based)')
    first.set_ylabel('Recipient − donor logit')
    first.set_title('A. The digit and the answer position trade off',loc='left',size=11,weight='bold')
    first.legend(loc='lower left',ncols=3,fontsize=8,frameon=False)
    single=[r for r in heads if len(r['heads'])==1]
    b=ax[1].bar(np.arange(len(single)),[r['signed_mean'] for r in single],
                color=['#6743b7' if r['layer']==11 else '#087e85' for r in single])
    ax[1].bar_label(b,[f"{r['flips']}/16" for r in single],fontsize=8,padding=2)
    ax[1].set_xticks(range(len(single)),[f"L{r['layer']}H{r['heads'][0]}" for r in single])
    ax[1].axhline(0,color='#334155',lw=.8)
    ax[1].set_ylabel('Shift toward donor (logits)')
    ax[1].set_title('B. Individual head-output transplant (flip count above each bar)',loc='left',size=11,weight='bold')
    e['dominant_pair']=load('qk/selected_edges.json')['dominant_pair']
    picks=[('digit_to_answer_L11_head2','L11H2 digit'),
           ('digit_to_answer_L12_head1','L12H1 digit'),
           ('digit_to_answer_L11','L11 all heads'),
           ('digit_to_answer_L12','L12 all heads'),
           ('digit_to_answer_L11+12','Both layers'),
           ('dominant_pair','H2+H1 only'),('unit_to_answer_L11+12','Unit control')]
    picks=[(e[k],label) for k,label in picks if k in e]
    b=ax[2].bar(np.arange(len(picks)),[r['mean_margin_after'] for r,_ in picks],color='#087e85')
    ax[2].bar_label(b,fmt='%.2f',fontsize=8,padding=3)
    ax[2].set_xticks(range(len(picks)),[label for _,label in picks],fontsize=8)
    ax[2].axhline(d['mean_clean_recipient_margin'],color='#64748b',ls='--',label=f"Clean ({d['mean_clean_recipient_margin']:.2f})")
    ax[2].axhline(0,color='#334155',lw=.8)
    ax[2].legend(frameon=False,loc='upper right',fontsize=8)
    ax[2].set_ylabel('Correct − rival logit')
    ax[2].set_title('C. Blocking the digit → answer edge in otherwise clean runs',loc='left',size=11,weight='bold')
    for axis in ax:
        axis.spines[['right','top']].set_visible(False)
        axis.grid(axis='y',alpha=.3)
        axis.set_axisbelow(True)
    fig.suptitle('Where Gemma 270M moves the duration digit',fontsize=14,weight='bold')
    fig.savefig('duration_attention_path.png',dpi=180,facecolor='white')

if __name__=='__main__': main()
