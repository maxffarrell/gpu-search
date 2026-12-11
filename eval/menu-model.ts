import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { searchResults } from '../apps/demo/src/ranking.js';
import { createIndex, type Candidate } from '../packages/core/src/lexical.js';
import { loadModel } from '../packages/model/runtime.js';

type Query = { text: string; acceptable: string[] };
type Menu = { id: string; candidates: Candidate[]; queries: Query[] };
type TrainingMenus = Record<string, Record<string, string[]>>;

const [candidate, selection, development, transferPath = 'data/menu-tuning/transfer.json'] = process.argv.slice(2);
if (!candidate || !selection || !development) {
  throw new Error('Usage: node --import tsx eval/menu-model.ts <artifact> <selection report> <development menus> [transfer menus]');
}
const baseline = 'packages/model/experiments/navigation-align0p5-seed29-word085';
const read = (path: string) => JSON.parse(readFileSync(path, 'utf8'));
const digest = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
const frozen = read(selection).selected;
if (!frozen || frozen.payloadSha256 !== digest(readFileSync(join(candidate, 'weights.bin'))) ||
    frozen.manifestSha256 !== digest(readFileSync(join(candidate, 'manifest.json')))) {
  throw new Error('Transfer evaluation requires the exact artifact frozen by the development run');
}
const load = (path: string) => loadModel(
  read(join(path, 'manifest.json')),
  Uint8Array.from(readFileSync(join(path, 'weights.bin'))).buffer,
);
const models = await Promise.all([load(baseline), load(candidate)]);
const transfer = Object.entries(read(transferPath) as TrainingMenus).map(([id, destinations]): Menu => ({
  id,
  candidates: Object.keys(destinations).map(label => ({ id: label, label })),
  queries: Object.entries(destinations).flatMap(([label, queries]) => queries.map(text => ({ text, acceptable: [label] }))),
}));

async function measure(menus: Menu[]) {
  const cases = [];
  for (const menu of menus) {
    const lexical = await createIndex(menu.candidates);
    const prepared = models.map(model => model.prepare(menu.candidates));
    try {
      for (const { text, acceptable } of menu.queries) {
        const { results: lexicalMatches } = await lexical.search(text, { limit: 5 });
        const raw = prepared.map(model => model.score(text).slice(0, 5).map(row => row.id));
        const shown = prepared.map(model => searchResults(lexicalMatches, model.score(text)).map(row => row.id));
        cases.push({ menu: menu.id, text, acceptable, usedModel: lexicalMatches.length === 0, raw, shown });
      }
    } finally {
      lexical.dispose();
      prepared.forEach(model => model.dispose());
    }
  }
  const measureRows = (subset: typeof cases, source: 'shown' | 'raw') => models.map((model, i) => {
    let top1 = 0, top5 = 0, ndcg5 = 0;
    for (const row of subset) {
      const matches = row[source][i]!.map(id => row.acceptable.includes(id));
      top1 += Number(matches[0] ?? false);
      top5 += Number(matches.some(Boolean));
      const gain = matches.reduce((sum, hit, rank) => sum + Number(hit) / Math.log2(rank + 2), 0);
      const ideal = row.acceptable.slice(0, 5).reduce((sum, _, rank) => sum + 1 / Math.log2(rank + 2), 0);
      ndcg5 += gain / ideal;
    }
    return { model: model.id, count: subset.length, top1, top5, ndcg5: subset.length ? ndcg5 / subset.length : null };
  });
  const positives = cases.filter(row => row.acceptable.length);
  const noMatch = cases.filter(row => !row.acceptable.length);
  return {
    overall: measureRows(positives, 'shown'),
    semanticFallback: measureRows(positives.filter(row => row.usedModel), 'shown'),
    raw: measureRows(positives, 'raw'),
    noMatchReturns: models.map((_, i) => noMatch.filter(row => row.shown[i]!.length).length),
    noMatchQueries: noMatch.length,
    cases,
  };
}

const demoCandidates = ['Profile', 'Profiles', 'Members', 'Invoices', 'API Keys', 'Plan', 'Billing',
  'Notifications', 'Create Account', 'Delete Account'].map(label => ({ label, id: label }));
const demo: Menu = {
  id: 'demo', candidates: demoCandidates,
  queries: [
    { text: 'coworkers', acceptable: ['Members'] },
    { text: 'my information', acceptable: ['Profile'] },
    { text: 'profle', acceptable: ['Profile'] },
  ],
};

console.log(JSON.stringify({
  checkpoint: frozen.payloadSha256,
  transferSha256: digest(readFileSync(transferPath)),
  development: await measure(read(development)),
  transfer: await measure(transfer),
  demo: await measure([demo]),
}, null, 2));
