import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { loadModel } from '../packages/model/runtime.js';
import { createIndex } from '../packages/core/src/lexical.js';
import { prepareLightweight } from '../apps/demo/src/lightweight.js';
import { searchResults } from '../apps/demo/src/ranking.js';

// Run with node --import tsx bench/menu.ts. Results include lexical precedence.
const path = 'packages/model/experiments/navigation-align0p5-seed29-word085/';
const weights = readFileSync(path + 'weights.bin');
if (weights.length !== 32 * 1024) throw new Error('Expected the 32 KiB lightweight model');
const model = await loadModel(JSON.parse(readFileSync(path + 'manifest.json', 'utf8')), Uint8Array.from(weights).buffer);
type Menus = Record<string, Record<string, string[]>>;
// One digit per query in fixture order. Zero means outside the displayed five.
type Snapshot = Record<string, { hash: string; ranks: string }>;
const snapshot: Snapshot = {};
const capture = process.argv.includes('--snapshot');
const baseline: Snapshot = capture ? {} : JSON.parse(readFileSync('bench/menu-baseline.json', 'utf8'));
const combined: Record<string, string[]> = Object.create(null);
for (const dataset of ['transfer', 'retention-transfer', 'additional']) {
  const menus: Menus = JSON.parse(readFileSync('data/menu-tuning/' + dataset + '.json', 'utf8'));
  await measure(dataset, menus);
  for (const menu of Object.values(menus)) {
    for (const [label, queries] of Object.entries(menu)) (combined[label] ??= []).push(...queries);
  }
}
await measure('combined', { combined });
if (capture) console.log(JSON.stringify(snapshot, null, 2));

async function measure(dataset: string, menus: Menus) {
  const hash = createHash('sha256').update(JSON.stringify(menus)).digest('hex');
  const previous = baseline[dataset];
  if (!capture && previous?.hash !== hash) throw new Error('Menu fixtures changed for ' + dataset);
  let ranks = '';
  const changes = [1, 5].map(limit => ({ limit, hits: 0, gained: 0, lost: 0 }));
  for (const [menuId, menu] of Object.entries(menus)) {
    const candidates = Object.keys(menu).map(label => ({ id: label, label }));
    const index = await createIndex(candidates);
    const prepared = model.prepare(candidates);
    const rank = prepareLightweight(candidates);
    try {
      for (const [id, examples] of Object.entries(menu)) {
        for (const query of examples) {
          const { results } = await index.search(query, { limit: 5 });
          const rows = searchResults(results, rank(query, prepared.score(query)));
          const position = rows.findIndex(row => row.id === id) + 1;
          const prior = Number(previous?.ranks[ranks.length]);
          ranks += position;
          if (capture) continue;
          if (!Number.isInteger(prior) || prior < 0 || prior > 5) throw new Error('Invalid baseline rank');
          for (const metric of changes) {
            const hit = position > 0 && position <= metric.limit;
            const wasHit = prior > 0 && prior <= metric.limit;
            if (hit) metric.hits++;
            if (hit && !wasHit) metric.gained++;
            if (!hit && wasHit) {
              metric.lost++;
              console.log({ dataset, menuId, query, expected: id, first: rows[0]?.id, lostAt: metric.limit });
            }
          }
        }
      }
    } finally {
      prepared.dispose();
      index.dispose();
    }
  }
  snapshot[dataset] = { hash, ranks };
  if (capture) return;
  if (previous.ranks.length !== ranks.length) throw new Error('Baseline length mismatch');
  console.log({ dataset, queries: ranks.length, changes });
}
