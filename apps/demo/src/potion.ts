import { Tokenizer } from '@huggingface/tokenizers';
import type { Candidate } from '../../../packages/core/src/index';
import type { Model, ModelScore } from '../../../packages/model/runtime';
import tokenizerUrl from './potion/potion-tokenizer.json?url';
import weightsUrl from './potion/potion-weights.bin?url';

const DIMENSION = 64;
const ROW_COUNT = 29_528;
const SCALE_BYTES = ROW_COUNT * 4;

function normalize(vector: Float32Array): Float32Array {
  const length = Math.hypot(...vector);
  if (length) for (let i = 0; i < vector.length; i++) vector[i] = vector[i]! / length;
  return vector;
}

export async function loadPotion(): Promise<Pick<Model, 'id' | 'hash' | 'prepare'>> {
  const [tokenizerResponse, weightsResponse] = await Promise.all([fetch(tokenizerUrl), fetch(weightsUrl)]);
  if (!tokenizerResponse.ok || !weightsResponse.ok) throw new Error('Accuracy model download failed');
  const [config, payload] = await Promise.all([tokenizerResponse.json(), weightsResponse.arrayBuffer()]);
  if (payload.byteLength !== SCALE_BYTES + ROW_COUNT * DIMENSION) throw new Error('Invalid accuracy model size');
  const hash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', payload)), byte => byte.toString(16).padStart(2, '0')).join('');
  if (hash !== '4886844b20223452db03cdb719457ae7001ab59c3cdbb6c798ac57e7181effef') throw new Error('Invalid accuracy model checksum');
  const tokenizer = new Tokenizer(config, {});
  const unknown = tokenizer.token_to_id('[UNK]');
  const codes = new Int8Array(payload, SCALE_BYTES);
  const scaleData = new DataView(payload, 0, SCALE_BYTES);
  const scales = Float32Array.from({ length: ROW_COUNT }, (_, i) => scaleData.getFloat32(i * 4, true));

  function encode(text: string): Float32Array {
    const vector = new Float32Array(DIMENSION);
    const { ids } = tokenizer.encode(text, { add_special_tokens: false });
    for (const id of ids.slice(0, 512)) {
      if (id === unknown || id >= ROW_COUNT) continue;
      const start = id * DIMENSION;
      const scale = scales[id]!;
      for (let i = 0; i < DIMENSION; i++) vector[i] = vector[i]! + codes[start + i]! * scale;
    }
    return normalize(vector);
  }

  return {
    id: 'Potion Base 4M · int8 · 64 dimensions',
    hash,
    prepare(candidates: readonly Candidate[]) {
      // The demo validates its menu with the lexical index before preparing either model.
      const entries = candidates.flatMap(({ id, label, aliases, context }) => {
        const fields = [label, ...aliases ?? []].map(encode).filter(vector => vector.some(Boolean));
        const extra = context ? encode(context) : undefined;
        const vector = normalize(Float32Array.from({ length: DIMENSION }, (_, i) =>
          fields.reduce((total, field) => total + field[i]!, 0) / Math.max(1, fields.length) + 0.25 * (extra?.[i] ?? 0)));
        return vector.some(Boolean) ? [{ id, label, vector }] : [];
      });
      return {
        size: candidates.length,
        score(query: string) {
          const vector = encode(query);
          if (!vector.some(Boolean)) return [];
          const best: ModelScore[] = [];
          for (const entry of entries) {
            let score = 0;
            for (let i = 0; i < DIMENSION; i++) score += vector[i]! * entry.vector[i]!;
            score = Math.max(-1, Math.min(1, score));
            if (best.length === 5 && score <= best[4]!.score) continue;
            let position = best.length;
            while (position && score > best[position - 1]!.score) position--;
            best.splice(position, 0, { id: entry.id, label: entry.label, score });
            if (best.length > 5) best.pop();
          }
          return best;
        },
        dispose() { entries.length = 0; },
      };
    },
  };
}
