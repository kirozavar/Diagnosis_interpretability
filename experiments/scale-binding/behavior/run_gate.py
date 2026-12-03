"""Native BF16 Gemma 3 1B, unrestricted greedy clinical-duration behavior gate."""
import argparse,csv,json,re,time,copy,os
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import Gemma3ForCausalLM, DynamicCache
UNITS={
    'day':('day','days','ден','дни'),
    'hour':('hour','hours','hr','hrs','час','часа','часове'),
    'week':('week','weeks','седмица','седмици'),
    'month':('month','months','месец','месеца','месеци'),
    'year':('year','years','година','години','г'),
}
WNUM=dict(zip(('zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve'),range(13)))
WNUM.update(dict(zip(('нула','едно','две','три','четири','пет','шест','седем','осем','девет','десет','единадесет','дванадесет'),range(13))))
WNUM.update({'един':1,'една':1,'два':2})
UNIT_MAP={a:k for k,v in UNITS.items() for a in v}
PAT=re.compile(r'^([0-9]+(?:[.,][0-9]+)?|[a-zа-я]+)\s+([a-zа-я]+)(?:\.)?$',re.I)
ABSTENTION=re.compile(r'^(?:none|no (?:recorded )?duration(?: (?:was )?(?:recorded|specified|given|documented|provided|mentioned))?|not (?:recorded|specified|given|documented|provided|mentioned)|unknown|няма (?:данни|информация|посочена продължителност|отбелязана продължителност)|не е посочено|не е посочена|неизвестно)[.!]?$',re.I)
def parse(s):
    t=s.strip().split('\n',1)[0].strip().casefold()
    m=PAT.fullmatch(t)
    v=(m[1],UNIT_MAP.get(m[2])) if m else None
    if not v:return None,None,t.rstrip('.')=='none',bool(ABSTENTION.fullmatch(t))
    x=v[0]
    try:a=float(x.replace(',','.'))
    except ValueError:a=WNUM.get(x)
    return a,v[1],t.rstrip('.')=='none',bool(ABSTENTION.fullmatch(t))
def ids_for(tok,text):
    ids=tok.encode(text,add_special_tokens=False).ids
    if ids[0]!=2:ids=[2]+ids
    return ids
def write(p,x):
    with open(p,'w') as f:w=csv.DictWriter(f,fieldnames=x[0]);w.writeheader();w.writerows(x)

def load(assets,threads,dtype):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    model=Gemma3ForCausalLM.from_pretrained(assets,local_files_only=True,dtype=getattr(torch,dtype),attn_implementation='sdpa')
    model.eval()
    tok=Tokenizer.from_file(str(assets/'tokenizer.json'))
    return model,tok
def prep(tok,rows):
    for r in rows:
        r['run_ids']=ids_for(tok,r['prompt'])
    return rows

@torch.inference_mode()
def prefix_for(model,rows):
    groups=defaultdict(list)
    for r in rows:groups[r['lang'],r['shot']].append(r['run_ids'])
    result={}
    for k,g in groups.items():
        pref=os.path.commonprefix(g)
        pref=pref[:min(map(len,g))-1]
        assert len(pref)+1<=min(map(len,g)) and max(map(len,g))+10<=model.config.sliding_window
        if not pref:continue
        v=torch.tensor(pref)[None];mask=torch.ones_like(v)
        r=model(input_ids=v,attention_mask=mask,position_ids=mask.cumsum(-1)-1,
                use_cache=True,past_key_values=DynamicCache(config=model.config),logits_to_keep=1)
        result[k]=(len(pref),r.past_key_values)
    return result

@torch.inference_mode()
def run(model,tok,rows,max_new,audit,pref=None):
    raw=[r['run_ids'] for r in rows]
    P=0 if pref is None else pref[0]
    seq=[r[P:] for r in raw]
    B,T=len(seq),max(map(len,seq))
    ids=torch.zeros(B,T,dtype=torch.long)
    mask=torch.zeros(B,T,dtype=torch.long)
    for i,r in enumerate(seq):
        ids[i,-len(r):]=torch.tensor(r);mask[i,-len(r):]=1
    if P:mask=torch.cat((torch.ones(B,P,dtype=mask.dtype),mask),dim=1)
    pos=mask.cumsum(-1)[:,-T:]-1
    def step(inp,cache,am,p):
        return model(input_ids=inp,attention_mask=am,position_ids=p.clamp(min=0),use_cache=True,past_key_values=cache,logits_to_keep=1)
    start_cache=DynamicCache(config=model.config) if pref is None else copy.deepcopy(pref[1])
    if P:start_cache.batch_repeat_interleave(B)
    state=step(ids,start_cache,mask,pos)
    tok0=state.logits[:,-1].argmax(-1)
    # Audit left-padded batched prefill vs standalone execution; compare rankings
    # and diagnostic digit logits, not EOS or whitespace forcing.
    key=(rows[0]['lang'],rows[0]['shot'])
    if key not in audit['audited_languages_shots']:
        audit['audited_languages_shots'].append(key)
        j=0;ss=torch.tensor(raw[j])[None];mm=torch.ones_like(ss);pp=mm.cumsum(-1)-1
        check=step(ss,DynamicCache(config=model.config),mm,pp).logits[0,-1]
        audit['batch_standalone_top_token_equal']+=int(check.argmax().item()==tok0[j].item())
        vc=[tok.token_to_id('4'),tok.token_to_id('7'),tok.token_to_id('▁')]
        audit['batch_standalone_probe_logit_max_abs_difference']=max(audit['batch_standalone_probe_logit_max_abs_difference'],float((check[vc]-state.logits[j,-1,vc]).abs().max()))
    choices=tok0.tolist(); cache=state.past_key_values
    generated=[[] for _ in range(B)]; done=[False]*B
    p=mask.sum(-1,keepdim=True)
    for i in range(max_new):
        for j,t in enumerate(choices):
            if done[j]:continue
            if t==1:done[j]=True;continue
            generated[j].append(t)
            raw=tok.decode(generated[j],skip_special_tokens=True)
            if '\n' in raw.lstrip('\n'):done[j]=True
        if all(done) or i+1==max_new:break
        v=torch.as_tensor(choices)[:,None]
        mask=torch.cat((mask,torch.ones(B,1,dtype=mask.dtype)),dim=1)
        state=step(v,cache,mask,p);cache=state.past_key_values;p=p+1
        choices=state.logits[:,-1].argmax(-1).tolist()
    for j,r in enumerate(rows):
        raw=tok.decode(generated[j],skip_special_tokens=True)
        amount,unit,none,semantic=parse(raw)
        wants=r['amount'] is not None
        exact=(amount==r['amount'] and unit==r['unit']) if wants else none
        yield {k:r.get(k) for k in ('id','note_id','lang','condition','cohort','family','shot','target_slot','amount','unit','expected','template')} | dict(
            words_approx=len(r['prompt'].split()),prompt_tokens=len(r['run_ids']),raw_output=raw,tokens=json.dumps(generated[j]),parsed_amount=amount,parsed_unit=unit,none_exact=none,clear_abstention=semantic,
            exact=exact,well_formed=(amount is not None and unit is not None) or none,first_token=int(tok0[j]),natural_space=int(tok0[j])==tok.token_to_id('▁'),stopped=done[j])

def batched(rows,batch):
    groups=defaultdict(list)
    for r in rows:
        n=len(r['run_ids'])
        groups[r['lang'],r['shot'],n//32].append(r)
    for key in sorted(groups):
        rr=sorted(groups[key],key=lambda r:len(r['run_ids']))
        for i in range(0,len(rr),batch):yield rr[i:i+batch]

def main(a):
    rows=json.loads(a.inputs.read_text())
    if a.shot is not None:rows=[r for r in rows if r['shot']==a.shot]
    if a.limit:rows=rows[:a.limit]
    model,tok=load(a.assets,a.threads,a.dtype)
    conf=model.config
    a.out.mkdir(parents=True,exist_ok=True)
    audit={'checkpoint':'google/gemma-3-1b-pt weights via pinned public mirror; hash audited separately','dtype':a.dtype,
           'layers':conf.num_hidden_layers,'query_heads':conf.num_attention_heads,'kv_heads':conf.num_key_value_heads,'head_dim':conf.head_dim,
           'hidden_size':conf.hidden_size,'layer_types':conf.layer_types,'greedy':True,'max_new_tokens':a.max_new_tokens,
           'audited_languages_shots':[],'batch_standalone_top_token_equal':0,'batch_standalone_probe_logit_max_abs_difference':0.0}
    out=[];start=time.time()
    rows=prep(tok,rows)
    prefixes={} if a.no_prefix_cache else prefix_for(model,rows)
    audit['shared_prefix_tokens']={str(k):v[0] for k,v in prefixes.items()}
    for b in batched(rows,a.batch):
        out.extend(run(model,tok,b,a.max_new_tokens,audit,prefixes.get((b[0]['lang'],b[0]['shot']))));print(len(out),'/',len(rows),round(time.time()-start,1),flush=True)
        write(a.out/'per_prompt.csv',out)
    audit['n_prompts']=len(out)
    (a.out/'audit.json').write_text(json.dumps(audit,indent=2)); print(json.dumps(audit))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=Path('scale-binding/assets'));p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--no-prefix-cache',action='store_true');p.add_argument('--batch',type=int,default=40);p.add_argument('--threads',type=int,default=7);p.add_argument('--max-new-tokens',type=int,default=10)
    p.add_argument('--dtype',choices=('bfloat16','float32'),default='bfloat16');p.add_argument('--limit',type=int);p.add_argument('--shot',type=int)
    main(p.parse_args())
