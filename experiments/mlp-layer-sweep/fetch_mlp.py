"""Fetch the comparable 16k-small MLP-output SAE for each Gemma 3 270M block."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

from download_assets import SAE, SAE_REV, fetch

def get_json(url):
    return json.loads(subprocess.check_output(['curl','-fLsS','--retry','3','--max-time','90',url]))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=Path('assets'))
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    base = f'https://huggingface.co/api/models/{SAE}/tree/{SAE_REV}'
    mlp = args.assets/'mlp'
    mlp.mkdir(parents=True,exist_ok=True)
    listing = get_json(base+'/mlp_out_all')
    available = {x['path'] for x in listing}
    def layer(i):
        src = f'mlp_out_all/layer_{i}_width_16k_l0_small'
        if src not in available:
            raise RuntimeError(f'Missing expected SAE: {src}')
        dst = mlp/f'{i:02d}'
        dst.mkdir(exist_ok=True)
        files = {f['path'].rsplit('/',1)[1]: f for f in get_json(base+'/'+src)}
        hashes = {}
        for name in ('config.json','params.safetensors'):
            dig = files[name].get('lfs',{}).get('oid')
            fetch(dst,name,SAE,SAE_REV,f'{src}/{name}',dig)
            with (dst/name).open('rb') as f:
                hashes[name] = hashlib.file_digest(f,'sha256').hexdigest()
        cfg = json.loads((dst/'config.json').read_text())
        if cfg['hf_hook_point_in'] != f'model.layers.{i}.post_feedforward_layernorm.output' or cfg['architecture']!='jump_relu':
            raise RuntimeError(f'Hook/config mismatch: {cfg}')
        print(f'Layer {i}: expected L0 {cfg.get("l0")}',flush=True)
        return {'layer':i,'repo':SAE,'revision':SAE_REV,'path':src,'config':cfg,'sha256':hashes}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(layer,range(18)))
    (mlp/'weights_manifest.json').write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__':
    main()
