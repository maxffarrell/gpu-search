import { readFileSync } from 'node:fs';
import { createIndex, type Candidate } from '../packages/core/src/lexical.js';
import { loadModel } from '../packages/model/runtime.js';
import { prepareIntent } from '../apps/demo/src/intent.js';
import { prepareLightweight } from '../apps/demo/src/lightweight.js';
import { searchResults } from '../apps/demo/src/ranking.js';

const read = (file: string) => JSON.parse(readFileSync(file,'utf8'));
const base = 'packages/model/experiments/navigation-align0p5-seed29-word085/';
const model = await loadModel(read(base+'manifest.json'),Uint8Array.from(readFileSync(base+'weights.bin')).buffer);
type Menu = {candidates:Candidate[],examples:{query:string,ids:string[]}[]};
const files = process.argv.slice(2);
if (!files.length) files.push('bench/ranking-menus.json');
for (const file of files) {
  const rows = [];
  for (const {candidates,examples} of read(file) as Menu[]) {
    const index = await createIndex(candidates);
    const prepared = model.prepare(candidates);
    const old = prepareIntent(candidates);
    const rank = prepareLightweight(candidates);
    for (const {query,ids} of examples) {
      const matches = (await index.search(query,{limit:5})).results;
      const raw = prepared.score(query);
      const baseline = old(query,raw);
      const win = baseline[0];
      const tokens = (s:string) => new Set(s.toLowerCase().match(/[a-z0-9]+/g));
      const q = tokens(query), label = tokens(win.label);
      const overlap = [...label].filter(t=>q.has(t)).length/Math.max(1,label.size);
      const evidence = win.score + .5*(win.score-(raw.find(r=>r.id!==win.id)?.score??0)) + .5*overlap;
      // Hold the old optional rejection decision fixed to isolate ranking effects.
      const admitted = evidence >= 1.031631500528885;
      const next = rank(query,raw);
      const arms = [baseline,next,admitted ? baseline : [],admitted ? next : []].map(suggestions=>{
        const shown = searchResults(matches,suggestions);
        return {first:!!shown.length && ids.includes(shown[0].id),five:shown.some(r=>ids.includes(r.id)),returns:!!shown.length};
      });
      rows.push({query,positive:!!ids.length,arms});
    }
    prepared.dispose();
    index.dispose();
  }
  const pos = rows.filter(r=>r.positive), neg=rows.filter(r=>!r.positive);
  console.log(file, {present:pos.length, absent:neg.length});
  const metrics = ['previous','current','previous strict','current strict'].map((name,i)=>{
    const before = i < 2 ? 0 : 2;
    return {
      name,
      first:pos.filter(r=>r.arms[i].first).length,
      five:pos.filter(r=>r.arms[i].five).length,
      covered:pos.filter(r=>r.arms[i].returns).length,
      falseReturns:neg.filter(r=>r.arms[i].returns).length,
      wrongFirst:pos.filter(r=>r.arms[i].returns&&!r.arms[i].first).length,
      wins:pos.filter(r=>r.arms[i].first&&!r.arms[before].first).length,
      losses:pos.filter(r=>!r.arms[i].first&&r.arms[before].first).length,
    };
  });
  console.table(metrics);
  if (file === 'bench/ranking-menus.json') {
    for (const i of [0,2]) {
      const before = metrics[i], after = metrics[i+1];
      if (after.first < before.first || after.five < before.five ||
          after.falseReturns > before.falseReturns || after.wrongFirst > before.wrongFirst) {
        throw Error('Menu ranking regressed against ' + before.name);
      }
    }
  }
}
