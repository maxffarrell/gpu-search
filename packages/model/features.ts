import { tokenize } from '../core/src/index.js';
export { normalizeKey, tokenize } from '../core/src/index.js';

const utf8 = new TextEncoder();
const FNV_OFFSET = 2166136261;
const MAX_WORDS = 32;
const MAX_SCALARS = 64;
const MAX_CHAR_FEATURES = 512;

function hashByte(state: number, byte: number): number {
  return Math.imul(state ^ byte, 16777619);
}

export function hash(bytes: number[] | Uint8Array): number {
  let state = FNV_OFFSET;
  for (const byte of bytes) state = hashByte(state, byte);
  return state & 1023;
}

const CHAR_PREFIX = hashByte(hashByte(FNV_OFFSET, 99), 58); // 'c:'

export function features(text: string) {
  const tokens = tokenize(text);
  const wordIds: number[] = [], charIds: number[] = [];
  let truncated = tokens.length > MAX_WORDS;
  // Every token uses the same scratch space. The boundary markers are one
  // byte each and a scalar is tagged with 0 followed by its LE code point.
  const bytes = new Uint8Array(2 + MAX_SCALARS * 5);
  const offsets = new Uint16Array(MAX_SCALARS + 3);

  for (let index = 0; index < Math.min(tokens.length, MAX_WORDS); index++) {
    const token = tokens[index]!;
    const scalars = Array.from(token);
    const tokenTruncated = scalars.length > MAX_SCALARS;
    if (tokenTruncated) {
      truncated = true;
      scalars.length = MAX_SCALARS;
    }
    wordIds.push(hash(utf8.encode('w:' + (tokenTruncated ? scalars.join('') : token))));

    let end = 0;
    bytes[end++] = 1;
    offsets[1] = end;
    for (let i = 0; i < scalars.length; i++) {
      const point = scalars[i]!.codePointAt(0)!;
      bytes[end++] = 0;
      bytes[end++] = point;
      bytes[end++] = point >>> 8;
      bytes[end++] = point >>> 16;
      bytes[end++] = point >>> 24;
      offsets[i + 2] = end;
    }
    bytes[end++] = 2;
    offsets[scalars.length + 2] = end;

    for (let width = 2; width <= 4; width++) {
      const windows = scalars.length + 3 - width;
      const kept = Math.min(windows, MAX_CHAR_FEATURES - charIds.length);
      if (kept < windows) truncated = true;
      for (let i = 0; i < kept; i++) {
        let state = CHAR_PREFIX;
        for (let pos = offsets[i]!; pos < offsets[i + width]!; pos++) {
          state = hashByte(state, bytes[pos]!);
        }
        charIds.push(state & 1023);
      }
    }
  }
  return { wordIds, charIds, wordCount: wordIds.length, charCount: charIds.length, truncated };
}
