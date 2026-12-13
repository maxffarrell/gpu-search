import { prepareLocalized } from './localized';
import { prepareIntent, terms } from './intent';
import type { Candidate } from '../../../packages/core/src/index.js';
import type { ModelScore } from '../../../packages/model/runtime.js';

type Vector = Map<string, number>;

function pairs(text: string): Vector {
  const chars = ['^', ...text.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]/gu, ''), '$'];
  const counts: Vector = new Map();
  if (chars.length === 2) return counts;
  for (let i = 1; i < chars.length; i++) {
    const key = chars[i - 1] + chars[i];
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  return counts;
}

function prepareUnicode(menu: readonly Candidate[]) {
  const frequency: Vector = new Map();
  const fields = new Map(menu.map(({ id, label, aliases }) => {
    const vectors = [label, ...aliases ?? []].map(pairs);
    for (const key of new Set(vectors.flatMap(v => [...v.keys()]))) {
      frequency.set(key, (frequency.get(key) ?? 0) + 1);
    }
    return [id, vectors];
  }));
  function normalize(v: Vector) {
    let norm = 0;
    for (const [k, count] of v) {
      const weight = count * (1 + Math.log((menu.length + 1) / ((frequency.get(k) ?? 0) + 1)));
      norm += weight * weight;
      v.set(k, weight);
    }
    for (const [k, weight] of v) v.set(k, weight / Math.sqrt(norm));
    return v;
  }
  for (const vectors of fields.values()) vectors.forEach(normalize);
  return (query: string) => {
    const q = normalize(pairs(query));
    const scores = new Map<string, number>();
    for (const [id, vectors] of fields) {
      let best = 0;
      for (const field of vectors) {
        let dot = 0;
        for (const [k, v] of field) dot += v * (q.get(k) ?? 0);
        best = Math.max(best, dot);
      }
      scores.set(id, best);
    }
    return scores;
  };
}

// Match related inflections without conflating opposite prefixes like encode/decode.
function roots(text: string) {
  return new Set([...terms(text)].map(word =>
    /^[a-z]{4,}(?:ing|ed|er|e)$/.test(word) ? word.replace(/(?:ing|ed|er|e)$/, '') : word));
}

const negated = /\b(?:not|never|without|don['’]t)\b/i;

export function prepareUnicodeFallback(menu: readonly Candidate[]) {
  const intent = prepareIntent(menu);
  const unicode = prepareUnicode(menu);
  const fields = new Map(menu.map(c => [c.id, [c.label, ...c.aliases ?? []].map(roots)]));
  return (query: string, scores: readonly ModelScore[]) => {
    if (!scores.length || negated.test(query)) return scores;
    const wanted = roots(query);
    const chars = unicode(query);
    let strongest = 0;
    for (const value of chars.values()) strongest = Math.max(strongest, value);
    // Weak spelling overlap is common by chance. On small menus, preserve
    // paraphrases unless the query is very close to a particular label.
    const spelling = Math.min(.85, Math.max(0, (strongest - .25) * 3.5));
    const weight = spelling * Math.min(1, menu.length / 30 + strongest ** 3);
    const ranked = scores.map(row => {
      let overlap = 0;
      for (const field of fields.get(row.id) ?? []) {
        let shared = 0;
        for (const word of field) if (wanted.has(word)) shared++;
        overlap = Math.max(overlap, shared / Math.max(1, wanted.size));
      }
      const similarity = chars.get(row.id) ?? 0;
      const score = (1 - weight) * row.score + weight * (similarity + .35 * overlap);
      return { ...row, score, original: row, overlap, similarity };
    }).sort((a,b) => b.score - a.score);
    const ordered = intent(query, ranked);
    const best = ordered[0];
    // Larger menus have more opportunities for an accidental match.
    // Preserve an intent override or a clear raw cosine winner.
    const evidence = best.overlap + best.similarity + .4 * best.original.score;
    const clearWinner = best.original.score - (scores[1]?.score ?? 0) >= .14;
    if (best.id === ranked[0].id && !clearWinner && evidence < Math.min(.45, menu.length * .01)) return [];
    // Keep the actual cosine values available to callers and raw inspection.
    return ordered.map(r => r.original);
  };
}

export function prepareLightweight(menu: readonly Candidate[]) {
  const fallback = prepareUnicodeFallback(menu);
  const localized = prepareLocalized(menu);
  return (query: string, scores: readonly ModelScore[]) => {
    if (!scores.length || negated.test(query)) return scores;
    return localized(query, scores, fallback(query, scores));
  };
}
