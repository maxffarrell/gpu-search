import { readFileSync } from 'node:fs';
import { loadModel } from '../packages/model/runtime.js';
import { createIndex } from '../packages/core/src/lexical.js';
import { prepareIntent } from '../apps/demo/src/intent.js';
import { searchResults } from '../apps/demo/src/ranking.js';

// Run with node --import tsx bench/menu.ts. Results include lexical precedence.
const path = 'packages/model/experiments/navigation-align0p5-seed29-word085/';
const weights = readFileSync(path + 'weights.bin');
if (weights.length !== 32 * 1024) throw new Error('Expected the 32 KiB lightweight model');
const model = await loadModel(JSON.parse(readFileSync(path + 'manifest.json', 'utf8')), Uint8Array.from(weights).buffer);
type Menus = Record<string, Record<string, string[]>>;
const combined: Record<string, string[]> = Object.create(null);
for (const dataset of ['transfer', 'retention-transfer', 'additional']) {
  const menus: Menus = JSON.parse(readFileSync('data/menu-tuning/' + dataset + '.json', 'utf8'));
  await measure(dataset, menus);
  for (const menu of Object.values(menus)) {
    for (const [label, queries] of Object.entries(menu)) (combined[label] ??= []).push(...queries);
  }
}
await measure('combined', { combined });

async function measure(dataset: string, menus: Menus) {
  let queries = 0, first = 0, topFive = 0;
  for (const menu of Object.values(menus)) {
    const candidates = Object.keys(menu).map(label => ({ id: label, label }));
    const index = await createIndex(candidates);
    const prepared = model.prepare(candidates);
    const rank = prepareIntent(candidates);
    try {
      for (const [id, examples] of Object.entries(menu)) {
        for (const query of examples) {
          const { results } = await index.search(query, { limit: 5 });
          const rows = searchResults(results, rank(query, prepared.score(query)));
          queries++;
          if (rows[0]?.id === id) first++;
          if (rows.some(row => row.id === id)) topFive++;
        }
      }
    } finally {
      prepared.dispose();
      index.dispose();
    }
  }
  console.log({ dataset, queries, first, topFive });
}
