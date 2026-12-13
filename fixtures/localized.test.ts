import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { prepareLocalized } from '../apps/demo/src/localized.js';
import { prepareLightweight, prepareUnicodeFallback } from '../apps/demo/src/lightweight.js';
import { searchResults } from '../apps/demo/src/ranking.js';
import { createIndex, type Candidate } from '../packages/core/src/lexical.js';
import { loadModel } from '../packages/model/runtime.js';

test('localized fallback requires a unique field and preserves operation qualifiers', () => {
  const raw = ['ファイルを削除(D)', 'すべてのファイルを削除(A)', 'ログを開く', 'ログを開きます']
    .map((label,i) => ({id:String(i),label,score:.5}));
  const rank = prepareLocalized(raw);
  assert.equal(rank('ファイルを消したい', raw, [])[0],raw[0]);
  assert.equal(rank('全部のファイルを消す', raw, [])[0],raw[1]);
  for (const query of ['ファイルを削除しない','ログ以外のファイルを削除','ファイルを完全に削除','ログを開く']) {
    assert.deepEqual(rank(query,raw,[]),[],query);
  }
  const split = prepareLocalized([{...raw[0],label:'ファイル',aliases:['削除']}]);
  assert.deepEqual(split('ファイルを消す',raw,[]),[]);
});

type Menu = {
  product?: string;
  lang?: string;
  candidates: Candidate[];
  examples: {query:string,ids:string[]}[];
};
const read = (file:string) => JSON.parse(readFileSync(new URL('../'+file,import.meta.url),'utf8'));
const base = 'packages/model/experiments/navigation-align0p5-seed29-word085/';
const model = await loadModel(read(base+'manifest.json'),
  Uint8Array.from(readFileSync(new URL('../'+base+'weights.bin',import.meta.url))).buffer);

for (const file of ['localized-menus','japanese-menus','ranking-menus']) {
  for (const {product,lang,candidates,examples} of read('bench/'+file+'.json') as Menu[]) {
    test('localized ranking preserves correct results and rejections on '+(lang ?? product), async () => {
      const index = await createIndex(candidates);
      const prepared = model.prepare(candidates);
      const rankers = [prepareUnicodeFallback(candidates),prepareLightweight(candidates)];
      let gains = 0;
      try {
        for (const {query,ids} of examples) {
          const matches = (await index.search(query,{limit:5})).results;
          const raw = prepared.score(query);
          const [before,after] = rankers.map(rank => searchResults(matches,rank(query,raw)).map(r=>r.id));
          if (file === 'ranking-menus' || !ids.length) assert.deepEqual(after,before,query);
          const previous = before.findIndex(id=>ids.includes(id));
          const current = after.findIndex(id=>ids.includes(id));
          if (previous >= 0) assert.ok(current >= 0 && current <= previous,query);
          if (current === 0 && previous !== 0) gains++;
        }
        if (file !== 'ranking-menus') assert.ok(gains > 0);
      } finally {
        prepared.dispose();
        index.dispose();
      }
    });
  }
}
