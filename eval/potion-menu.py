"""Export and query the optional local int8 Potion reference."""

import argparse
import hashlib
import json
from pathlib import Path

from model2vec import StaticModel
import numpy as np
from tokenizers import Tokenizer

REVISION = '9b3cff412d30be9ae8603fe10224c224f3401869'
SOURCE_WEIGHTS_SHA256 = '8a7140edd17ffab30ddcff1135eda127df57abfae856203dbd7b3d061295c31a'
SOURCE_TOKENIZER_SHA256 = 'e67e803f624fb4d67dea1c730d06e1067e1b14d830e2c2202569e3ef0f70bb50'
DIMENSIONS = (16, 24, 32, 48, 64, 96, 128)


def cosine_rows(model, query, candidates):
    def unit(vector):
        return vector / max(float(np.linalg.norm(vector)), 1e-8)

    query_vector = model.encode(query, normalize=True)
    if not np.any(query_vector):
        return []
    ranked = []
    for candidate in candidates:
        fields = [candidate['label'], *candidate.get('aliases', [])]
        vectors = model.encode(fields, normalize=True)
        vectors = vectors[np.any(vectors, axis=1)]
        value = vectors.mean(axis=0) if len(vectors) else np.zeros_like(query_vector)
        if candidate.get('context'):
            value += 0.25 * model.encode(candidate['context'], normalize=True)
        if np.any(value):
            ranked.append({'id': candidate['id'], 'label': candidate['label'],
                           'score': float(np.clip(query_vector @ unit(value), -1, 1))})
    return sorted(ranked, key=lambda result: -result['score'])


def assess(model, path):
    menus = json.loads(path.read_text())
    ranks = []
    for destinations in menus.values():
        labels = list(destinations)
        query_texts = [query for variants in destinations.values() for query in variants]
        query_ids = [label for label, variants in destinations.items() for _ in variants]
        queries, choices = model.encode(query_texts, normalize=True), model.encode(labels, normalize=True)
        for expected, query in zip(query_ids, queries):
            order = np.argsort(-(choices @ query), kind='stable')
            ranks.append(list(order).index(labels.index(expected)) if np.any(query) else len(labels))
    return {'queries': len(ranks), 'top1': sum(r == 0 for r in ranks), 'top5': sum(r < 5 for r in ranks),
            'ndcg5': float(np.mean([1 / np.log2(r + 2) if r < 5 else 0 for r in ranks]))}


def pack(matrix):
    scales = np.maximum(np.max(np.abs(matrix), axis=1) / 127, np.finfo(np.float32).tiny)
    return np.clip(np.rint(matrix / scales[:, None]), -127, 127).astype(np.int8), scales


def unpack(codes, scales, tokenizer):
    return StaticModel(codes.astype(np.float32) * scales[:, None], tokenizer, normalize=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    manifest = json.loads((path / 'manifest.json').read_text())
    for name in ('weights.npz', 'tokenizer.json'):
        if digest(path / name) != manifest['files'][name]['sha256']:
            raise ValueError(f'{name} does not match the artifact manifest')
    with np.load(path / 'weights.npz', allow_pickle=False) as weights:
        return unpack(weights['codes'], weights['scales'], Tokenizer.from_file(str(path / 'tokenizer.json')))


def build(source, output, design, transfer):
    if not source.is_dir():
        raise ValueError('Supply the downloaded local Potion model directory')
    if (digest(source / 'model.safetensors') != SOURCE_WEIGHTS_SHA256
            or digest(source / 'tokenizer.json') != SOURCE_TOKENIZER_SHA256):
        raise ValueError(f'Source assets must match Potion revision {REVISION}')
    original = StaticModel.from_pretrained(source)
    tokenizer_bytes = (source / 'tokenizer.json').read_bytes()
    tokenizer = Tokenizer.from_str(tokenizer_bytes.decode())
    baseline = assess(original, design)
    for width in DIMENSIONS:
        codes, scales = pack(original.embedding[:, :width])
        metrics = assess(unpack(codes, scales, tokenizer), design)
        if metrics['ndcg5'] >= baseline['ndcg5'] - 0.01 and metrics['top1'] >= baseline['top1'] - 2:
            break
    else:
        raise RuntimeError('No int8 model retained the design-set accuracy')

    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / 'weights.npz', codes=codes, scales=scales)
    (output / 'tokenizer.json').write_bytes(tokenizer_bytes)
    reference = {'model': 'minishlab/potion-base-4M', 'revision': REVISION,
                 'sourceWeightsSha256': SOURCE_WEIGHTS_SHA256}
    manifest = {'reference': reference, 'dimension': width, 'weightsBytes': codes.nbytes + scales.nbytes,
                'files': {name: {'size': (output / name).stat().st_size, 'sha256': digest(output / name)}
                          for name in ('weights.npz', 'tokenizer.json')}}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    compact = load(output)
    report = {**manifest, 'fullDesign': baseline, 'compactDesign': metrics,
              'transfer': {path.name: {'compact': assess(compact, path), 'fp32': assess(original, path)}
                           for path in transfer}}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export')
    export.add_argument('source', type=Path)
    export.add_argument('output', type=Path)
    export.add_argument('--design', type=Path, default=Path('data/menu-tuning/train.json'))
    export.add_argument('--transfer', type=Path, action='append', default=[])
    rank = commands.add_parser('rank')
    rank.add_argument('model', type=Path)
    rank.add_argument('candidates', type=Path)
    rank.add_argument('query')
    args = parser.parse_args()
    if args.command == 'export':
        build(args.source, args.output, args.design, args.transfer)
    else:
        candidates = json.loads(args.candidates.read_text())
        print(json.dumps(cosine_rows(load(args.model), args.query, candidates)[:5], indent=2))


if __name__ == '__main__':
    main()
