import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createIndex } from '../packages/core/src/index.js';
import { loadModel } from '../packages/model/runtime.js';
import { searchResults } from '../apps/demo/src/ranking.js';

test('real model cannot displace exact, typo, prefix, or alias matches', async () => {
  const root = new URL('../packages/model/experiments/navigation-align0p5-seed29/', import.meta.url);
  const model = await loadModel(JSON.parse(readFileSync(new URL('manifest.json', root), 'utf8')), Uint8Array.from(readFileSync(new URL('weights.bin', root))).buffer);
  const candidates = [{ id: 'profile', label: 'Profile' }, { id: 'invoices', label: 'Invoices' }, { id: 'keys', label: 'API Keys', aliases: ['credentials'] }];
  const index = await createIndex(candidates);
  for (const [query, expected] of [['profle', 'profile'], ['profile', 'profile'], ['api k', 'keys'], ['credentials', 'keys']]) {
    const text = await index.search(query!);
    const rows = searchResults(text.results, model.score(query!, candidates));
    assert.equal(rows[0]?.id, expected);
    assert.ok(rows.every(row => row.detail !== 'model suggestion'));
  }
  assert.notEqual(model.score('profle', candidates)[0]?.id, 'profile', 'fixture exercises the actual model failure');
  index.dispose();
});

test('unmatched queries expose real suggestions explicitly and empty vectors return nothing', () => {
  const suggestions = [{ id: 'arbitrary', label: 'User supplied destination', score: .8 }];
  assert.deepEqual(searchResults([], suggestions), [{ id: 'arbitrary', label: 'User supplied destination', detail: 'model suggestion' }]);
  assert.deepEqual(searchResults([], []), []);
  assert.deepEqual(searchResults([], suggestions, 0), []);
});

test('lightweight fallback distinguishes actions, uses aliases and preserves raw scores', async () => {
  const { prepareIntent } = await import('../apps/demo/src/intent.js');
  const menu = [
    { id: 'on', label: 'Enable alerts' },
    { id: 'off', label: 'Disable alerts' },
    { id: 'docs', label: 'Documents', aliases: ['Invoices', 'Invoices'] },
  ];
  const rank = prepareIntent(menu);
  const scores = menu.map(({ id, label }, i) => ({ id, label, score: .5 - i * .1 }));
  const original = structuredClone(scores);
  assert.equal(rank('turn notifications off', scores)[0].id, 'off');
  assert.equal(rank('switch on reminders', scores)[0].id, 'on');
  assert.equal(rank('show my receipts', scores)[0].id, 'docs');
  assert.deepEqual(rank('unrelated', scores), original);
  assert.deepEqual(rank('do not disable alerts', scores), original);
  assert.deepEqual(scores, original);
});

test('direct action evidence beats weaker associations and handles inflections', async () => {
  const { prepareIntent } = await import('../apps/demo/src/intent.js');
  const labels = ['Stop server', 'Pause server', 'Start server', 'Merge files', 'Split files'];
  const menu = labels.map(label => ({ id: label, label }));
  const rank = prepareIntent(menu);
  const scores = menu.map(row => ({ ...row, score: .2 }));
  for (const [query, expected] of [
    ['temporarily stop the server', 'Pause server'],
    ['bring the server online', 'Start server'],
    ['combining files', 'Merge files'],
    ['divided files', 'Split files'],
  ]) assert.equal(rank(query, scores)[0]?.id, expected, query);
});

test('command menus resolve reversals and distinguish the operation from its object', async () => {
  const { prepareIntent } = await import('../apps/demo/src/intent.js');
  const labels = ['Pause job', 'Resume job', 'Merge files', 'Split files', 'Delete job'];
  const menu = labels.map(label => ({ id: label, label }));
  const rank = prepareIntent(menu);
  const scores = menu.map(row => ({ ...row, score: row.id === 'Pause job' ? .8 : .2 }));
  assert.equal(rank('undo the pause', scores)[0].id, 'Resume job');
  assert.equal(rank('combine separate files', scores)[0].id, 'Merge files');
  assert.equal(rank('stop the job temporarily', scores)[0].id, 'Pause job');
  assert.deepEqual(rank('do not pause the job', scores), scores);
});

test('command ranking handles split phrases, sort direction and changes of state', async () => {
  const { prepareIntent } = await import('../apps/demo/src/intent.js');
  const labels = ['Sort ascending', 'Sort descending', 'Lock field', 'Unlock field', 'Play now', 'Add to queue'];
  const menu = labels.map(label => ({ id: label, label }));
  const rank = prepareIntent(menu);
  const scores = menu.map(row => ({ ...row, score: .2 }));
  assert.equal(rank('order high to low', scores)[0].id, 'Sort descending');
  assert.equal(rank('order low to high', scores)[0].id, 'Sort ascending');
  assert.equal(rank('make the protected field editable', scores)[0].id, 'Unlock field');
  assert.equal(rank('play this album next', scores)[0].id, 'Add to queue');
});

test('matching the action and object together beats an isolated synonym', async () => {
  const { prepareIntent } = await import('../apps/demo/src/intent.js');
  const menu = ['Restore volume', 'Snapshot volume', 'Delete volume', 'Restore project', 'Restore account', 'Create backup']
    .map(label => ({ id: label, label }));
  const rank = prepareIntent(menu);
  const scores = menu.map(row => ({ ...row, score: row.id === 'Snapshot volume' ? .9 : 0 }));
  assert.equal(rank('recover the disk from backup', scores)[0].id, 'Restore volume');
  assert.equal(rank('recover my account', scores)[0].id, 'Restore account');
});

test('lightweight uses Unicode labels and aliases without mutating raw scores', async () => {
  const { prepareLightweight } = await import('../apps/demo/src/lightweight.js');
  const menu = [
    { id: 'one', label: 'OTHER' },
    { id: 'two', label: '保存する', aliases: ['Café', '𐐀a'] },
  ];
  const scores = menu.map((r,i) => ({...r, score: .7 - .4*i}));
  const rank = prepareLightweight(menu);
  for (const query of ['保存する', 'ＣＡＦＥ\u0301', '𐐨A']) {
    assert.equal(rank(query,scores)[0], scores[1]);
  }
  assert.equal(scores[0].id, 'one');
  assert.equal(scores[0].score, .7);
  assert.deepEqual(rank('保存する',[]), []);
});

test('weak fallback ties abstain while clear semantic leads and negation retain raw order', async () => {
  const { prepareLightweight } = await import('../apps/demo/src/lightweight.js');
  const menu = Array.from({length:50},(_,i)=>({id:String(i),label:'Folder '+i}));
  const scores = menu.map(r=>({...r,score:.1}));
  const rank = prepareLightweight(menu);
  assert.deepEqual(rank('xyzzy',scores), []);
  assert.deepEqual(rank('do not open folder',scores), scores);
  scores[0].score = .8;
  assert.equal(rank('xyzzy',scores)[0],scores[0]);
});
