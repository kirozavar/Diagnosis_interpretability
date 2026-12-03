"""Record token-level Gemma Scope 2 SAE values for exact duration deletions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

import numpy as np
import onnxruntime as ort
from safetensors.numpy import load_file
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer

from collect import LAYER, make_feed, residual_model


def encoding(tokenizer, text, config):
    enc = tokenizer.encode(text, add_special_tokens=False)
    return [config['bos_token_id'], *enc.ids], [(0, 0), *enc.offsets], ['<bos>', *enc.tokens]


def suffix_index(tokens, offsets, text, start):
    return {(a-start, b-start, tokens[i]): i for i,(a,b) in enumerate(offsets)
            if a >= start and b > a and any(c.isalnum() for c in text[a:b])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=Path('assets'))
    parser.add_argument('--data', type=Path, default=Path('cases.jsonl'))
    parser.add_argument('--out', type=Path, default=Path('results'))
    parser.add_argument('--threads', type=int, default=5)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    config = json.loads((args.assets / 'config.json').read_text())
    sae = json.loads((args.assets / 'sae-config.json').read_text())
    if sae['architecture'] != 'jump_relu' or sae['hf_hook_point_in'] != f'model.layers.{LAYER}.output':
        raise ValueError('Mismatch between SAE and residual hook')
    tokenizer = Tokenizer.from_file(str(args.assets / 'tokenizer.json'))
    rows = [json.loads(l) for l in args.data.read_text(encoding='utf-8').splitlines() if l.strip()]
    ids, langs = [r['case_id'] for r in rows], [r['lang'] for r in rows]
    if len(rows) != len(set(zip(ids, langs))) or any(set(l for c,l in zip(ids,langs) if c == i) != {'bg','en'} for i in set(ids)):
        raise ValueError('Each case requires one unique row per language')
    samples = []
    features = {key: [] for key in ('phrase_mean','phrase_max','suffix_pos','suffix_neg','last_pos','last_neg')}
    records, global_token_index, feature_index, value = [], [], [], []
    check_max = 0.
    prefix_flips = prefix_tokens = duration_tokens = 0
    aligned_counts = Counter()
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    with tempfile.TemporaryDirectory(prefix='gemma-scope-prune-') as tmp:
        graph = Path(tmp) / 'layer9.onnx'
        print('Preparing graph', flush=True)
        hook = residual_model(args.assets / 'model.onnx', graph, config['hidden_size'])
        session = ort.InferenceSession(str(graph), sess_options=options, providers=['CPUExecutionProvider'])
        graph.unlink()
        w = load_file(args.assets / 'sae-params.safetensors')
        assert w['w_enc'].shape == (config['hidden_size'], 16384)
        token_base = 0
        with threadpool_limits(limits=args.threads):
            for batch_start in range(0, len(rows), 4):
                batch = []
                for r in rows[batch_start:batch_start+4]:
                    a,b = r['start'],r['end']
                    assert r['text'][a-1] == ' ' and r['text'][a:b].strip() == r['text'][a:b]
                    positive = r['text']
                    negative = positive[:a-1]+positive[b:]
                    assert negative == r.get('edited_text', negative)
                    pos_data, neg_data = encoding(tokenizer, positive, config), encoding(tokenizer, negative, config)
                    batch.append((r, positive, negative, pos_data, neg_data))
                all_encoded = [enc for t in batch for enc in t[3:]]
                length = max(len(x[0]) for x in all_encoded)
                if length > config['sliding_window']:
                    raise ValueError('Note exceeds attention window')
                tokens = np.full((len(all_encoded), length), config['pad_token_id'], np.int64)
                mask = np.zeros_like(tokens)
                for k, (tok, off, names) in enumerate(all_encoded):
                    tokens[k,:len(tok)] = tok
                    mask[k,:len(tok)] = 1
                raw = session.run(None, make_feed(session,tokens,mask,config))[0]
                if not np.isfinite(raw).all():
                    raise ValueError('Non-finite model values')
                pre = raw @ w['w_enc'] + w['b_enc']
                del raw
                sparse = np.where(pre > w['threshold'], np.maximum(pre,0),0)
                for j,(r,pos,neg,pdata,ndata) in enumerate(batch):
                    pi, po, ps = pdata
                    ni, no, ns = ndata
                    p, n = sparse[j*2],sparse[j*2+1]
                    a,b = r['start'],r['end']
                    local = [i for i,(u,v) in enumerate(po) if u < b and v > a]
                    assert local
                    sk, nk = suffix_index(pi,po,pos,b),suffix_index(ni,no,neg,a-1)
                    hits = [(sk[key],nk[key]) for key in sorted(sk.keys() & nk.keys())]
                    if len(hits) < 4:
                        raise ValueError(f'Fewer than four matched suffix tokens: {r["case_id"]} {r["lang"]}')
                    near = hits[:4]
                    pn, nn = zip(*near)
                    last_p,last_n = hits[-1]
                    prefix = [i for i,(u,v) in enumerate(po) if v <= a-1 and v > u and i < len(ni) and po[i] == no[i] and pi[i] == ni[i]]
                    assert prefix
                    prefix_tokens += len(prefix)
                    check_max = max(check_max, float(np.max(np.abs(p[prefix]-n[prefix]))))
                    prefix_flips += int(np.count_nonzero((p[prefix]!=0) != (n[prefix]!=0)))
                    duration_tokens += len(local)
                    aligned_counts[r['lang']] += len(hits)
                    for key,x in [('phrase_mean',p[local].mean(0)),('phrase_max',p[local].max(0)),
                                  ('suffix_pos',p[list(pn)].mean(0)),('suffix_neg',n[list(nn)].mean(0)),
                                  ('last_pos',p[last_p]),('last_neg',n[last_n])]:
                        features[key].append(x.copy())
                    used = [{i:'prefix' for i in prefix}, {i:'prefix' for i in prefix}]
                    used[0].update({i:'duration' for i in local})
                    for k, idxs in enumerate((pn,nn)):
                        used[k].update({i:'near_suffix' for i in idxs})
                    for k, end in enumerate((last_p,last_n)):
                        used[k][end] = used[k].get(end,'') + ('+last' if end in used[k] else 'last')
                    for k,(acts, text, enc) in enumerate(((p,pos,pdata),(n,neg,ndata))):
                        tok, offsets, names = enc
                        col_token, col_feat = np.nonzero(acts[:len(tok)])
                        global_token_index.append(col_token.astype(np.int32) + token_base)
                        feature_index.append(col_feat.astype(np.int16))
                        value.append(acts[col_token,col_feat])
                        records.append({'case_id': r['case_id'], 'lang':r['lang'],'variant':'full' if k==0 else 'deleted',
                                        'text':text, 'token_base':token_base,
                                        'tokens':[{'id':i,'piece':piece,'start':lo,'end':hi,'region':used[k].get(t,'other')}
                                                  for t,(i,piece,(lo,hi)) in enumerate(zip(tok,names,offsets))]})
                        token_base += len(tok)
                    samples.append({'case_id': r['case_id'], 'lang':r['lang'], 'duration_tokens':[ps[i] for i in local],
                                    'near_suffix_tokens':[ps[i] for i in pn], 'last_token':ps[last_p]})
                print(f'Compared {min(batch_start+len(batch),len(rows))}/{len(rows)} language-note pairs',flush=True)
    np.savez_compressed(args.out/'edits.npz',ids=ids,langs=langs,**{k:np.stack(v) for k,v in features.items()})
    np.savez_compressed(args.out/'token_sae.npz',token_index=np.concatenate(global_token_index),
                        feature_index=np.concatenate(feature_index),activation=np.concatenate(value))
    for name,obj in [('token_metadata.jsonl',records),('alignment.jsonl',samples)]:
        (args.out/name).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in obj),encoding='utf-8')
    diagnostics = {'hook':hook,'unique_cases':len(set(ids)),'language_notes':len(rows),'model_inputs':len(records),
                   'duration_tokens_full':duration_tokens,'all_aligned_lexical_suffix_tokens':dict(aligned_counts),
                   'aligned_unchanged_prefix_tokens':prefix_tokens,'prefix_max_abs_sae_difference':check_max,
                   'prefix_active_state_flips':prefix_flips,'total_tokens_including_bos':token_base,
                   'nonzero_sae_values':sum(map(len,value))}
    (args.out/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    print(diagnostics)


if __name__ == '__main__':
    main()
