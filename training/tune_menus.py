"""Fit the shipped 32 KiB model on short queries and same-menu alternatives."""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
from mlx.optimizers import AdamW
import numpy as np

from training.evaluate import lexical
from training.evaluate_expanded import load_artifact
from training.export import export, quantize
from training.features import normalize
from training.train_expanded import Development, Menus, SparseCache, read

BASELINE = 'packages/model/experiments/navigation-align0p5-seed29-word085'
TRAIN = Path('data/menu-tuning/train.json')
ANCHOR = Path('data/expanded')
NAVIGATION = Path('data/navigation-splits/train.jsonl')
RATES = (0.001, 0.003, 0.006)
SEEDS = (17, 29)
EPOCHS = (1, 2, 4, 8, 12, 18)


def authored_rows(path):
    for menu, destinations in json.loads(path.read_text()).items():
        candidates = [{'id': label, 'label': label} for label in destinations]
        for label, queries in destinations.items():
            for query in queries:
                yield {
                    'menu': menu, 'query': query, 'candidates': candidates,
                    'relevance': {name: 3 if name == label else 0 for name in destinations},
                }


def development_rows(path):
    for menu in json.loads(path.read_text()):
        for query in menu['queries']:
            if query['acceptable']:
                yield {
                    'menu': menu['id'], 'query': query['text'], 'candidates': menu['candidates'],
                    'relevance': {name: 3 for name in query['acceptable']},
                }


def texts(rows):
    for row in rows:
        yield row['query']
        for candidate in row['candidates']:
            yield candidate['label']
            yield from candidate.get('aliases', ())
            if candidate.get('context'):
                yield candidate['context']


def unit(vector):
    return vector / max(np.linalg.norm(vector), 1e-8)


class MenuEvaluation:
    def __init__(self, rows):
        self.rows = rows
        self.cache = SparseCache(texts(rows))
        self.fallback = [
            i for i, row in enumerate(rows)
            if not any(lexical(row['query'], candidate)[0] for candidate in row['candidates'])
        ]

    def measure(self, params):
        values = self.cache.all_vectors(params)
        vectors = dict(zip(self.cache.texts, values))
        outcomes = []
        for row in self.rows:
            query = vectors[row['query']]
            scores = []
            for candidate in row['candidates']:
                parts = [vectors[label] for label in (candidate['label'], *candidate.get('aliases', ()))]
                parts = [part for part in parts if np.any(part)]
                vector = np.mean(parts, axis=0) if parts else np.zeros_like(query)
                if candidate.get('context'):
                    vector = vector + 0.25 * vectors[candidate['context']]
                scores.append(float(query @ unit(vector)))
            order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
            grade = [row['relevance'].get(row['candidates'][i]['id'], 0) >= 2 for i in order]
            ideal = sorted(grade, reverse=True)
            discounts = 1 / np.log2(np.arange(2, 7))
            outcomes.append((int(grade[0]), float(np.dot(grade[:5], discounts[:len(grade)]) / np.dot(ideal[:5], discounts[:len(ideal)]))))
        return {
            name: {'count': len(indices), 'top1': int(sum(outcomes[i][0] for i in indices)),
                   'ndcg5': float(np.mean([outcomes[i][1] for i in indices]))}
            for name, indices in [('raw', range(len(outcomes))), ('fallback', self.fallback)] if len(indices)
        }


def quantized(params):
    arrays = {name: quantize(np.array(value), 8) for name, value in params.items()}
    return {name: mx.array(codes.astype(np.float32) * scale) for name, (codes, scale) in arrays.items()}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit(args):
    target = list(authored_rows(TRAIN))
    development = list(development_rows(args.development))
    development_queries = {normalize(row['query']) for row in development}
    overlap = {normalize(row['query']) for row in target} & development_queries
    if overlap:
        raise ValueError(f'Exact query overlap between tuning and development: {sorted(overlap)}')
    anchor = [row for row in read(ANCHOR / 'train.jsonl') if any(grade >= 2 for grade in row['relevance'].values())]
    alignment = []
    if args.objective == 'navigation':
        # The source only documents positive associations. Other candidates
        # are unjudged, so use each documented pair without negative labels.
        alignment = [
            {**row, 'candidates': [candidate], 'relevance': {candidate['id']: 3}}
            for row in read(NAVIGATION) if normalize(row['query']) not in development_queries
            for candidate in row['candidates'] if row['relevance'].get(candidate['id'], 0) >= 2
        ]
    combined = target + anchor + alignment
    alignment_start = len(target) + len(anchor)
    cache = SparseCache(texts(combined))
    menus = Menus(combined, cache)
    selection = MenuEvaluation(development)
    expanded = Development(read(ANCHOR / 'dev.jsonl'), read(ANCHOR / 'calibration.jsonl'))
    original, manifest = load_artifact(BASELINE)
    initial = {name: mx.array(value) for name, value in original.items()}
    baseline = selection.measure(initial)
    reference = expanded.measure(initial)
    report = {
        'baseline': baseline, 'baselineExpanded': reference, 'baselinePayloadSha256': manifest['payloadSha256'],
        'trainingMenus': len({row['menu'] for row in target}), 'targetQueries': len(target),
        'anchorRows': len(anchor), 'dataSha256': {'training': digest(TRAIN), 'development': digest(args.development),
            **{name: digest(ANCHOR / f'{name}.jsonl') for name in ('train', 'dev', 'calibration')}},
        'objective': args.objective, 'candidates': [],
    }
    if alignment:
        report['navigationPositivePairs'] = len(alignment)
        report['dataSha256']['navigationTrain'] = digest(NAVIGATION)
    print('Baseline', baseline, reference, flush=True)

    retain = args.objective == 'retain'
    teacher = mx.array(cache.all_vectors(initial)) if retain else None

    def loss(params, unique, qi, ci, positive, judged, target_rows, alignment_rows):
        vector = cache.encode(params, unique)
        cosine = mx.sum(vector[qi, None, :] * vector[ci], axis=-1)
        scores = cosine / 0.15
        ranking_loss = mx.logsumexp(mx.where(judged, scores, -1e9), axis=1) - mx.logsumexp(mx.where(positive, scores, -1e9), axis=1)
        if teacher is None:
            if alignment:
                return mx.mean(mx.where(alignment_rows, 4 * (1 - cosine[:, 0]) ** 2, ranking_loss))
            return mx.mean(ranking_loss)
        reference_vectors = teacher[unique]
        reference_scores = mx.sum(reference_vectors[qi, None, :] * reference_vectors[ci], axis=-1)
        squared = mx.where(judged, (cosine - reference_scores) ** 2, 0.0)
        retention_loss = mx.sum(squared, axis=1) / mx.sum(judged, axis=1)
        return mx.mean(mx.where(target_rows, ranking_loss, 0.15 * ranking_loss + 100 * retention_loss))

    gradients = mx.value_and_grad(loss)
    args.output.mkdir(parents=True, exist_ok=False)
    best = None
    best_params = None
    for seed in SEEDS:
        for rate in RATES:
            rng = np.random.default_rng(seed)
            params = dict(initial)
            optimizer = AdamW(learning_rate=rate, weight_decay=0.0001)
            for epoch in range(1, EPOCHS[-1] + 1):
                for queries in np.array_split(rng.permutation(len(target)), 6):
                    replay = rng.integers(len(target), alignment_start, size=len(queries))
                    batches = [queries, replay]
                    if alignment:
                        batches.append(rng.integers(alignment_start, len(combined), size=len(queries) // 2))
                    indices = np.concatenate(batches)
                    _, gradient = gradients(params, *menus.batch(indices),
                                            mx.array(indices < len(target)), mx.array(indices >= alignment_start))
                    params = optimizer.apply_gradients(gradient, params)
                    mx.eval(params, optimizer.state)
                if epoch not in EPOCHS:
                    continue
                blends = (0.15, 0.30, 0.50) if args.objective in ('blend', 'navigation') else (1.0,)
                for blend in blends:
                    blended = {name: initial[name] + blend * (value - initial[name]) for name, value in params.items()}
                    deployed = quantized(blended)
                    metrics = selection.measure(deployed)
                    gates = expanded.measure(deployed)
                    eligible = (
                        gates['devSemanticNdcg5'] >= reference['devSemanticNdcg5'] - 0.01
                        and gates['devOverallNdcg5'] >= reference['devOverallNdcg5'] - 0.01
                        and gates['devRelevantCoverage'] >= reference['devRelevantCoverage'] - 0.01
                        and gates['devNoMatchSemanticRate'] <= 0.05
                    )
                    result = {'seed': seed, 'rate': rate, 'epoch': epoch, 'blend': blend, 'metrics': metrics,
                              'expanded': gates, 'eligible': eligible}
                    report['candidates'].append(result)
                    print(seed, rate, epoch, blend, metrics['fallback'], round(gates['devSemanticNdcg5'], 4), eligible, flush=True)
                    key = (metrics['fallback']['ndcg5'], metrics['fallback']['top1'], metrics['raw']['ndcg5'])
                    baseline_key = (baseline['fallback']['ndcg5'], baseline['fallback']['top1'], baseline['raw']['ndcg5'])
                    if eligible and key > (best[0] if best else baseline_key):
                        best = (key, result)
                        best_params = {name: np.array(value) for name, value in blended.items()}

    if best:
        names = {'replay': 'menu-contrastive-v1', 'retain': 'menu-contrastive-retention-v1',
                 'blend': 'menu-contrastive-blend-v1', 'navigation': 'menu-navigation-alignment-v2'}
        checkpoint = args.output / names[args.objective]
        checkpoint.mkdir()
        np.savez(checkpoint / 'weights.npz', **best_params)
        (checkpoint / 'training.json').write_text(json.dumps({
            'architecture': 'pooled', 'dimension': 16, 'family': 'both', **best[1],
        }, indent=2) + '\n')
        artifact = args.output / 'artifact'
        exported = export(checkpoint, 8, artifact)
        report['selected'] = {**best[1], 'payloadSha256': exported['payloadSha256'],
                              'manifestSha256': digest(artifact / 'manifest.json')}
    else:
        report['selected'] = None
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Selected', report['selected'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--objective', choices=('replay', 'retain', 'blend', 'navigation'), default='blend')
    fit(parser.parse_args())


if __name__ == '__main__':
    main()
