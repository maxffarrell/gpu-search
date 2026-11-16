import { readFileSync, writeFileSync, mkdirSync, mkdtempSync, readdirSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { features } from '../packages/model/features.ts';
import { loadModel } from '../packages/model/runtime.ts';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const work = mkdtempSync(join(tmpdir(), 'gpu-search-rust-typo-'));
console.log('Artifacts and results:', work);
execFileSync('rustc', [
  '+1.99.1', '--edition=2024', '-O', 'rust/experiments/typo-finetune.rs', '-o', join(work, 'train'),
], { stdio: 'inherit' });

const initial = 'packages/model/experiments/navigation-align0p5-seed29-word085';
const raw = readFileSync(initial + '/weights.bin');
const manifest = JSON.parse(readFileSync(initial + '/manifest.json'));
const elements = 1024 * 16;
const initialModel = await loadModel(manifest, Uint8Array.from(raw).buffer);
const initialFloats = Buffer.alloc(raw.length * 4);
for (let i = 0; i < raw.length; i++) initialFloats.writeFloatLE(Math.fround(raw.readInt8(i) * manifest.tensors[Math.floor(i / elements)].scale), i * 4);
writeFileSync(work + '/init.f32', initialFloats);
const train = JSON.parse(readFileSync('data/typo/train-pairs.json'));
function encodeTraining(gain) {
  const records = [];
  for (const [noisy, clean] of train) {
    const {wordIds, charIds} = features(noisy);
    const target = initialModel.encode(clean);
    const bytes = Buffer.alloc(2 + 64 + 6 * (wordIds.length + charIds.length));
    bytes.writeUInt16LE(wordIds.length + charIds.length);
    target.forEach((value, i) => bytes.writeFloatLE(value, 2 + i * 4));
    let offset = 66;
    for (const [family, ids] of [wordIds, charIds].entries()) {
      for (const id of ids) {
        bytes.writeUInt16LE(id + family * 1024, offset);
        bytes.writeFloatLE(0.5 / ids.length * (family === 0 ? gain : 1), offset + 2);
        offset += 6;
      }
    }
    records.push(bytes);
  }
  writeFileSync(work + '/train.bin', Buffer.concat(records));
}
for (const gain of [0.5, 1]) {
  encodeTraining(gain);
  for (const lr of [0.000001, 0.000005, 0.00002, 0.0001, 0.0005]) {
    execFileSync(work + '/train', [work + '/init.f32', work + '/train.bin', String(lr), '0.12', work + '/gain' + gain + '-lr' + lr]);
  }
}
const rows = readFileSync('data/typo/dev.jsonl', 'utf8').trim().split('\n').map(line => JSON.parse(line));
function evaluate(model) {
  let hits = 0, shortHits = 0, shortCount = 0;
  for (const row of rows) {
    const result = model.score(row.query, row.candidates)[0];
    const hit = result && row.relevance[result.id] >= 2 ? 1 : 0;
    hits += hit;
    if (row.cleanLabel.split(' ').length <= 2) {
      shortHits += hit;
      shortCount++;
    }
  }
  return { hits, count: rows.length, shortHits, shortCount, score: (hits / rows.length + shortHits / shortCount) / 2 };
}
const baseline = evaluate(initialModel);
console.log('baseline', baseline);
const results = [];
for (const name of readdirSync(work).filter(name => name.startsWith('gain'))) {
  const params = readFileSync(work + '/' + name);
  const trained = structuredClone(manifest);
  trained.modelId = 'rust-typo-' + name.replace('.f32', '');
  const payload = Buffer.alloc(raw.length);
  for (const tensor of trained.tensors) {
    const end = tensor.byteOffset + tensor.elementCount;
    let peak = 0;
    for (let i = tensor.byteOffset; i < end; i++) peak = Math.max(peak, Math.abs(params.readFloatLE(i * 4)));
    tensor.scale = Math.fround(peak / 127);
    const scaleBytes = Buffer.alloc(4);
    scaleBytes.writeFloatLE(tensor.scale);
    tensor.scaleF32LE = scaleBytes.toString('hex');
    for (let i = tensor.byteOffset; i < end; i++) {
      const value = params.readFloatLE(i * 4);
      payload.writeInt8(Math.sign(value) * Math.min(127, Math.round(Math.abs(value / tensor.scale))), i);
    }
  }
  trained.payloadSha256 = createHash('sha256').update(payload).digest('hex');
  const model = await loadModel(trained, Uint8Array.from(payload).buffer);
  const dir = work + '/' + trained.modelId;
  mkdirSync(dir, {recursive:true});
  writeFileSync(dir + '/manifest.json', JSON.stringify(trained, null, 2) + '\n');
  writeFileSync(dir + '/weights.bin', payload);
  results.push({dir, ...evaluate(model)});
}
results.sort((a, b) => b.score - a.score);
console.log(results.slice(0,12));
writeFileSync(work + '/dev-results.json', JSON.stringify({ baseline, results }, null, 2) + '\n');
