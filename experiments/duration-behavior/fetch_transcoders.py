"""Fetch the comparable skipless Gemma Scope 2 transcoders for L6 and L8."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from download_assets import SAE, SAE_REV, fetch

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=Path('assets'))
    args=parser.parse_args()
    base=args.assets/'transcoder'
    def layer(l):
        rel=f'transcoder_all/layer_{l}_width_16k_l0_small'
        folder=base/f'{l:02d}'
        folder.mkdir(parents=True,exist_ok=True)
        url=f'https://huggingface.co/api/models/{SAE}/tree/{SAE_REV}/{rel}'
        listing=json.loads(subprocess.check_output(['curl','-fLsS','--retry','2','--max-time','35',url]))
        files={f['path'].rsplit('/',1)[1]:f for f in listing}
        manifest={}
        for name in ('params.safetensors','config.json'):
            fetch(folder,name,SAE,SAE_REV,f'{rel}/{name}',files[name].get('lfs',{}).get('oid'))
            with (folder/name).open('rb') as f: manifest[name]=hashlib.file_digest(f,'sha256').hexdigest()
        cfg=json.loads((folder/'config.json').read_text())
        assert cfg['hf_hook_point_in']==f'model.layers.{l}.pre_feedforward_layernorm.output'
        assert cfg['hf_hook_point_out']==f'model.layers.{l}.post_feedforward_layernorm.output'
        assert cfg['architecture']=='jump_relu' and cfg['affine_connection'] is False
        return {'layer':l,'repo':SAE,'revision':SAE_REV,'path':rel,'sha256':manifest,'config':cfg}
    with ThreadPoolExecutor(max_workers=2) as pool:
        out=list(pool.map(layer,[6,8]))
    (base/'manifest.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)
if __name__=='__main__': main()
