import type { Candidate } from '../../../packages/core/src/index';
import type { ModelScore } from '../../../packages/model/runtime';

// Only expand within a language. Keep the original text and English model intact.
const vocabulary = [
  ['施錠|ロック', '解錠|ロック解除', '表示|見る|表示する', '非表示|隠す', '閉じる|閉じます', '開く|開きます',
   '新規|新しい', '作成|生成|作る', '削除|消去|消す', '編集|変更', '複製|コピーを作成',
   'コピー|複写|クリップボードに入れる', '貼り付け|ペースト|貼りつけ', '検索|探す', '置換|置き換え|置き換える',
   '統合|マージ', '保存|セーブ', '設定|セットアップ', '印刷|プリント', 'すべて|全て|全部', '開いている', 'ランダムな',
   'エクスポート|書き出す', 'インポート|読み込む', '元に戻す|取り消し', '自動入力|オートフィル',
   'ログイン名|ユーザー名|ユーザ名', 'ゴミ箱|ごみ箱',
   'totp|ワンタイムパスワード|ワンタイムコード', '再読み込み|リロード',
   '移動|移す', '拡大|ズームイン', '縮小|ズームアウト', '選択|選ぶ', '追加|加える',
   '戻る|戻ります', '進む|進みます', '現在|今', '名前を変更|名前の変更|リネーム',
   '切り取り|切り取る|カット', '取り消しを戻す|やり直し', 'タブ', 'ファイル', 'ウィンドウ',
   '文字列|テキスト', '大文字', '小文字'],
  ['kennwort|passwort', 'kennwörter|passwörter', 'einmalcode|totp', 'verbergen|ausblenden',
   'ansehen|anzeigen', 'verdoppeln|duplizieren|klonen', 'einfügen|einsetzen', 'entfernen|löschen'],
  ['contraseña|contraseñas', 'ver|mostrar', 'código de un solo uso|código temporal|totp',
   'hacer copia|duplicar|clonar', 'borrar|eliminar', 'ajustes|configuración'],
  ['voir|afficher', 'code à usage unique|code temporaire|totp', 'faire une copie|dupliquer|cloner',
   'masquer|cacher', 'effacer|supprimer', 'réglages|paramètres', 'enregistrer|sauvegarder'],
];

function normalize(text: string) {
  return text.normalize('NFKC').toLowerCase().replace(/\.+$/, '').replace(/\(&?[a-z]\)$/, '').trim();
}

const japaneseScript = /[\p{Script=Hiragana}\p{Script=Katakana}]/u;
const articles = new Set(['de', 'del', 'el', 'la', 'le', 'les', 'du', 'un', 'une', 'die', 'den', 'das', 'der']);

const languages = vocabulary.map((groups, i) => {
  const names = new Map<string, string>();
  for (const group of groups) {
    const variants = group.split('|');
    for (const word of variants) names.set(word, variants[0]);
  }
  // Match multiword actions before their individual words. Japanese commands
  // can attach particles directly to action names without a word boundary.
  const pattern = [...names.keys()].sort((a, b) => b.length - a.length).join('|');
  const phrase = i === 0 ? pattern : '(?<![\\p{L}\\p{N}])(?:' + pattern + ')(?![\\p{L}\\p{N}])';
  const matcher = new RegExp(phrase, 'gu');
  const trigger = new RegExp(phrase, 'u');
  function tokenize(text: string) {
    // Restore the dictionary form of common verbs before removing auxiliary endings.
    const input = i === 0 ? text
      .replace(/(消|隠|探|移)し(?:たい|てください)$/u, '$1す')
      .replace(/(?:する|したい|してください)$/u, '') : text;
    const canonical = input.replace(matcher, word => ' ' + names.get(word) + ' ');
    const words = i === 0
      ? canonical.split(/[^\p{L}\p{N}]+|[をのにはがでと]+/u)
      : canonical.split(/[^\p{L}\p{N}]+/u).filter(s => !articles.has(s));
    return new Set(words.filter(Boolean));
  }
  return { trigger, tokenize };
});

const modifiers = new Set(['現在', '開いている', 'ランダムな', 'aktuellen', 'samt']);

function languageFor(text: string) {
  if (japaneseScript.test(text) || (/\p{Script=Han}/u.test(text) && languages[0].trigger.test(text))) return languages[0];
  return languages.find((lang, i) => i !== 0 && lang.trigger.test(text.replace(/\btotp\b/g, '')));
}

function signature(words: Set<string>) {
  return JSON.stringify([...words].sort());
}

export function prepareLocalized(menu: readonly Candidate[]) {
  // Build an index lazily per script/vocabulary. A collision between
  // destinations is ambiguous and must never depend on menu order.
  const indices = new Map<typeof languages[number], Map<string, string | null>>();
  function indexFor(language: typeof languages[number]) {
    const cached = indices.get(language);
    if (cached) return cached;
    const index = new Map<string, string | null>();
    for (const { id, label, aliases } of menu) {
      for (const field of [label, ...aliases ?? []]) {
        const words = language.tokenize(normalize(field));
        if (words.size < 2) continue;
        const key = signature(words);
        index.set(key, index.has(key) && index.get(key) !== id ? null : id);
      }
    }
    indices.set(language, index);
    return index;
  }

  return (query: string, raw: readonly ModelScore[], ranked: readonly ModelScore[]) => {
    const text = normalize(query);
    const language = languageFor(text);
    // Unordered matching cannot distinguish reversed conversions.
    if (!language || /ない|ずに|以外|除く|変換|から.+へ|\b(?:nicht|no|pas|sans|sin)\b/u.test(text)) return ranked;
    const wanted = language.tokenize(text);
    if (wanted.size < 2) return ranked;
    const index = indexFor(language);
    let id = index.get(signature(wanted));
    if (id === undefined) {
      // Keep operation qualifiers such as 'all' and every unknown token.
      for (const word of modifiers) wanted.delete(word);
      if (wanted.size >= 2) id = index.get(signature(wanted));
    }
    if (id == null || ranked[0]?.id === id) return ranked;
    const winner = raw.find(r => r.id === id);
    return winner ? [winner, ...ranked.filter(r => r.id !== id)] : ranked;
  };
}
