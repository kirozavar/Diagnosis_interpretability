"""Collect real layer-9 residuals and Gemma Scope 2 latents from synthetic notes."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
from safetensors.numpy import load_file
from threadpoolctl import threadpool_limits
from tokenizers import Tokenizer

LAYER = 9


def residual_model(source: Path, destination: Path, hidden: int) -> str:
    """Prune unused heads and later layers; leave the computation of layer 9 untouched."""
    m = onnx.load(str(source))
    prefix = f'/model/layers.{LAYER}/'
    members = [n for n in m.graph.node if n.name.startswith(prefix)]
    if not members:
        raise ValueError(f'No layer nodes under {prefix}; inspect ONNX exporter names')
    hook = members[-1]
    if hook.op_type != 'Add' or '/post_feedforward_layernorm/' not in hook.input[1]:
        raise ValueError(f'Unexpected target node: {hook.name} ({list(hook.input)})')
    output = hook.output[0]
    needed = {output}
    for i in range(len(m.graph.node) - 1, -1, -1):
        node = m.graph.node[i]
        if needed.intersection(node.output):
            needed.update(name for name in node.input if name)
        else:
            del m.graph.node[i]
    for attr in ('initializer', 'input'):
        seq = getattr(m.graph, attr)
        for i in range(len(seq) - 1, -1, -1):
            if seq[i].name not in needed:
                del seq[i]
    del m.graph.value_info[:]
    del m.graph.output[:]
    m.graph.output.append(helper.make_tensor_value_info(output, TensorProto.FLOAT, ['batch_size', 'sequence_length', hidden]))
    onnx.save(m, str(destination))
    return output


def make_feed(session, input_ids, mask, config):
    batch, length = input_ids.shape
    feed = {}
    for value in session.get_inputs():
        name = value.name
        if name == 'input_ids':
            feed[name] = input_ids
        elif name == 'attention_mask':
            feed[name] = mask
        elif name == 'position_ids':
            feed[name] = np.broadcast_to(np.arange(length, dtype=np.int64), (batch, length)).copy()
        elif name.startswith('past_key_values.'):
            feed[name] = np.zeros((batch, config['num_key_value_heads'], 0, config['head_dim']),
                                  dtype=np.float16 if value.type == 'tensor(float16)' else np.float32)
        else:
            raise ValueError(f'Unexpected ONNX input: {name}')
    return feed


def render(note):
    # The target drug is supplied to disambiguate from other medicines. No label hints.
    start = 'Запис: '
    suffix = f"\nЗа {note['drug']}: има ли записана доза и продължителност?\nОтговор:"
    return start + note['text'] + suffix, len(start), len(start) + len(note['text'])


def collect(session, rows, tokenizer, config, weights, batch_size):
    widths = weights['w_enc'].shape
    if widths != (config['hidden_size'], 16384):
        raise ValueError(f'Wrong SAE encoder dimensions: {widths}')
    prepared = [render(row) for row in rows]
    texts = [p[0] for p in prepared]
    encoded = tokenizer.encode_batch(texts, add_special_tokens=False)
    order = sorted(range(len(rows)), key=lambda idx: len(encoded[idx].ids))
    ids = np.asarray([row['id'] for row in rows])
    raw = {name: np.empty((len(rows), widths[0]), np.float32) for name in ('query_last', 'note')}
    sparse = {name: np.empty((len(rows), widths[1]), np.float32) for name in raw}
    peaks = np.empty((len(rows), widths[1]), np.int16)
    note_offsets = []
    for enc in encoded:
        note_offsets.append([(0, 0), *enc.offsets])
    l0 = count = 0
    residual_err = baseline_err = 0.
    weights_enc, weights_dec = weights['w_enc'], weights['w_dec']
    for pos in range(0, len(rows), batch_size):
        batch_ids = order[pos:pos + batch_size]
        longest = len(encoded[batch_ids[-1]].ids) + 1
        input_ids = np.full((len(batch_ids), longest), config['pad_token_id'], dtype=np.int64)
        mask = np.zeros_like(input_ids)
        for j, i in enumerate(batch_ids):
            tok = [config['bos_token_id'], *encoded[i].ids]
            if len(tok) > min(config['max_position_embeddings'], config['sliding_window']):
                raise ValueError('Unexpectedly long note; this pilot expects all notes within one attention window')
            input_ids[j, :len(tok)] = tok
            mask[j, :len(tok)] = 1
        hidden = session.run(None, make_feed(session, input_ids, mask, config))[0]
        if hidden.shape != (*input_ids.shape, widths[0]) or not np.isfinite(hidden).all():
            raise ValueError(f'Unexpected activation tensor {hidden.shape}')
        # Match the published weights adapter: no runtime normalizer or pre-encoder b_dec subtraction.
        pre = hidden @ weights_enc + weights['b_enc']
        acts = np.where(pre > weights['threshold'], np.maximum(pre, 0), 0)
        for j, i in enumerate(batch_ids):
            _, start, end = prepared[i]
            offset = note_offsets[i]
            note_tokens = np.array([k for k, (a, b) in enumerate(offset) if b > a and a < end and b > start])
            last = int(mask[j].sum() - 1)
            raw['query_last'][i] = hidden[j, last]
            sparse['query_last'][i] = acts[j, last]
            raw['note'][i] = hidden[j, note_tokens].mean(axis=0)
            s = acts[j, note_tokens]
            sparse['note'][i] = s.max(axis=0)
            peaks[i] = note_tokens[np.argmax(s, axis=0)]
            l0 += int(np.count_nonzero(s))
            count += len(s)
            sample = note_tokens[::8]
            x = hidden[j, sample]
            recon = acts[j, sample] @ weights_dec + weights['b_dec']
            residual_err += float(np.square(x - recon).sum())
            baseline_err += float(np.square(x - weights['b_dec']).sum())
        if pos % (batch_size * 8) == 0:
            print(f'Processed {pos + len(batch_ids)}/{len(rows)} notes', flush=True)
    diagnostics = {'notes': len(rows), 'note_tokens': count, 'note_token_mean_l0': l0 / count,
                   'sampled_reconstruction_error_ratio_to_decoder_bias': residual_err / baseline_err}
    return raw, sparse, ids, peaks, note_offsets, prepared, diagnostics


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--assets', type=Path, default=Path('assets'))
    cli.add_argument('--data', type=Path, default=Path('data/notes.jsonl'))
    cli.add_argument('--out-dir', type=Path, default=Path('activations'))
    cli.add_argument('--batch-size', type=int, default=8)
    cli.add_argument('--threads', type=int, default=4)
    cli.add_argument('--limit', type=int)
    args = cli.parse_args()
    args.out_dir.mkdir(exist_ok=True, parents=True)
    config = json.loads((args.assets / 'config.json').read_text())
    sae = json.loads((args.assets / 'sae-config.json').read_text())
    if sae['architecture'] != 'jump_relu' or sae['hf_hook_point_in'] != f'model.layers.{LAYER}.output':
        raise ValueError('SAE config does not match chosen residual site')
    rows = [json.loads(line) for line in args.data.read_text(encoding='utf-8').splitlines() if line.strip()]
    rows = rows[:args.limit]
    tokenizer = Tokenizer.from_file(str(args.assets / 'tokenizer.json'))
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    with tempfile.TemporaryDirectory(prefix='gemma-scope-prune-') as tmp:
        graph = Path(tmp) / 'layer9.onnx'
        print('Preparing layer-9 residual graph', flush=True)
        hook = residual_model(args.assets / 'model.onnx', graph, config['hidden_size'])
        print(f'Layer hook: {hook}', flush=True)
        session = ort.InferenceSession(str(graph), sess_options=options, providers=['CPUExecutionProvider'])
        graph.unlink()
        weights = load_file(args.assets / 'sae-params.safetensors')
        with threadpool_limits(limits=args.threads):
            raw, sparse, ids, peaks, offsets, prepared, diagnostics = collect(session, rows, tokenizer, config, weights, args.batch_size)
    for name in raw:
        np.savez_compressed(args.out_dir / f'{name}.npz', ids=ids, raw=raw[name], sparse=sparse[name])
    np.savez_compressed(args.out_dir / 'peak_positions.npz', ids=ids, peaks=peaks)
    (args.out_dir / 'token_spans.json').write_text(json.dumps({row['id']: {'offsets': off, 'note_offset': p[1]} for row, off, p in zip(rows, offsets, prepared)}, ensure_ascii=False))
    diagnostics['hook'] = hook
    text = json.dumps(diagnostics, indent=2)
    (args.out_dir / 'diagnostics.json').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
