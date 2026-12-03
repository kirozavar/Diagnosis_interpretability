"""Check that changing the masked token IDs cannot affect unmasked MLP outputs."""
import json
from pathlib import Path
import numpy as np
from collect_mlp import run_backend

root=Path('assets')
out=Path('results')
cfg=json.loads((root/'config.json').read_text())
records=[json.loads(l) for l in Path('acts_mask/token_metadata.jsonl').read_text().splitlines()]
negatives=[r for r in records if r['variant']=='masked'][::5]
samples=[]
base=0
for original in negatives:
    a=dict(original)
    b=dict(original)
    a['base']=base
    b['tokens']=list(a['tokens'])
    size=len(b['tokens'])
    b['base']=base+size
    for i in a['masked_keys']:
        b['tokens'][i]=100 if b['tokens'][i]!=100 else 101
    base+=2*size
    samples.extend([a,b])
raw,_=run_backend(root/'model.onnx',samples,cfg,6)
maxima=[]
for x in raw:
    vals=[]
    for a,b in zip(samples[::2],samples[1::2]):
        ids=sorted(set(range(len(a['tokens'])))-set(a['masked_keys']))
        vals.append(float(np.max(np.abs(x[a['base']+np.array(ids)]-x[b['base']+np.array(ids)]))))
    maxima.append(max(vals))
out.mkdir(exist_ok=True,parents=True)
record={'cases_checked':len(negatives),'layers_checked':len(raw),'max_abs_unmasked_MLP_difference_by_layer':maxima}
(out/'mask_invariance.json').write_text(json.dumps(record,indent=2)+'\n')
print(record)
if max(maxima)>1e-4:
    raise RuntimeError('Observable content leaked from masked keys')
