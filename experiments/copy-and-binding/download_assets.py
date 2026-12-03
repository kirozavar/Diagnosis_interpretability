"""Fetch pinned public artifacts, separately from experiment source and outputs."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess

MODEL = 'onnx-community/gemma-3-270m-ONNX'
MODEL_REV = 'f432e832a60ad22394057c85d45ed5007da3f571'
SAE = 'google/gemma-scope-2-270m-pt'
SAE_REV = 'b218cd5d69dc2fa71cff448b68d625e6c9702d49'
SAE_ID = 'resid_post/layer_9_width_16k_l0_medium'
ASSET_SHA256 = {
    'tokenizer.json': '4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795',
    'config.json': '4245063ea4127958f33f04772a3ba257d9d883c6c4048f544b947a90afc65bf9',
    'sae-config.json': '63c8dbb2115d4e428ba319dc77f0b0ec3b36dd4a9f1531c8976190ca93f4f5b2',
    'sae-params.safetensors': 'ca5c9d491c04f7b58ab2bd2687824ecb21a19cd1a376b80782ed3ed466fee843',
}
ONNX_SHA256 = '4bd26817fda6245bd28674bd967e19095ac18486e5b8580e0a8a9d06fd3aa220'

def fetch(root, dst, repo, revision, src, sha=None):
    target = root / dst
    if not target.exists():
        temp = target.with_suffix('.part')
        url = f'https://huggingface.co/{repo}/resolve/{revision}/{src}?download=true'
        subprocess.run(['curl', '-fLsS', '--retry', '2', '-o', str(temp), url], check=True)
        temp.replace(target)
    if sha:
        with target.open('rb') as handle:
            if hashlib.file_digest(handle, 'sha256').hexdigest() != sha:
                raise RuntimeError(f'{target} has wrong SHA-256; remove it and retry')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=Path('assets'))
    args = parser.parse_args()
    if not shutil.which('curl'):
        raise RuntimeError('curl is required')
    root = args.assets
    root.mkdir(exist_ok=True, parents=True)
    for name in ('tokenizer.json', 'config.json'):
        fetch(root, name, MODEL, MODEL_REV, name, ASSET_SHA256[name])
    for name in ('config.json', 'params.safetensors'):
        fetch(root, 'sae-' + name, SAE, SAE_REV, f'{SAE_ID}/{name}', ASSET_SHA256['sae-' + name])
    fetch(root, 'model.onnx', MODEL, MODEL_REV, 'onnx/model.onnx', ONNX_SHA256)

if __name__ == '__main__':
    main()
