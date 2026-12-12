import type { Candidate } from '../../../packages/core/src/index';
import type { ModelScore } from '../../../packages/model/runtime';

// Common UI vocabulary. Multiword actions take precedence over individual terms.
// Use the same inflections for dictionary entries, labels and queries.
function singular(word: string) {
  if (word.length < 4 || !/^[a-z]+$/.test(word)) return word;
  return word.replace(/ies$/, 'y').replace(/(ch|sh|x|ss)es$/, '$1').replace(/([^sui])s$/, '$1');
}
const concepts = new Map<string, string>();
for (const group of [
  'enable|activate|turn on|arm|switch on|opt in',
  'disable|deactivate|turn off|disarm|switch off|opt out',
  'start|launch|power on|bring online|boot',
  'stop|halt|end|power off|shut down|shutdown',
  'pause|suspend|freeze|put on hold|on hold|temporary stop|temporarily stop',
  'resume|unpause|reactivate|unfreeze|restart|unhold|continue',
  'create|add|new|make|generate|insert|append|install|enroll|register',
  'delete|remove|erase|discard|destroy|get rid of|trash|kick out|throw out|drop|forget|clear|wipe|purge|uninstall|unregister',
  'restore|recover|bring back|reinstate|undelete',
  'revert|undo|roll back|rollback|reverse|back out',
  'duplicate|clone|copy',
  'save|store|keep',
  'export|download|get a copy|save as|save locally|offline',
  'import|upload|load|bring in',
  'backup|back up|snapshot',
  'cancel|terminate',
  'allow|approve|sign off on|accept|admit|permit|grant|let through',
  'deny|reject|decline|refuse|ban|prevent',
  'revoke|unshare|withdraw|take away',
  'edit|change|modify|adjust|fix|correct|revision|update',
  'view|show|unhide|visible|see|display',
  'search|find|locate|look up',
  'lock|protect|restrict|secure|read only|prevent edit',
  'unlock|unprotect|editable|allow edit',
  'hide|conceal|invisible',
  'share|give access|let see|read access|grant access',
  'invite|onboard',
  'leave|exit|quit',
  'login|log in|sign in|signin',
  'logout|log out|sign out|signout|end session',
  'profile|personal detail|personal information|my information|about me|bio',
  'member|teammate|coworker|colleague|team|staff',
  'participant|attendee|guest|visitor',
  'notification|alert|reminder|notice|ping',
  'invoice|receipt|statement',
  'billing|payment|charge|pay',
  'plan|subscription|membership|tier',
  'api key|access token|developer credential|integration secret',
  'setting|preference|option|configuration',
  'permission|privilege|right',
  'history|past|previous|earlier|recent',
  'log|activity|event|output|event log|audit trail',
  'image|picture|photo|photograph',
  'calendar|schedule|agenda',
  'meeting|call|appointment',
  'file|document',
  'folder|directory',
  'disk|drive|volume|storage',
  'server|instance|virtual machine',
  'jpeg|jpg',
  'email|mail|message',
  'publish|go live|deploy|deployment|promote',
  'unpublish|take down',
  'mute|silence|mic off',
  'unmute|mic on',
  'upgrade|higher|premium',
  'downgrade|cheaper|less expensive',
  'print|paper copy',
  'reset|start over|factory default',
  'record|capture',
  'retry|try again|repeat|rerun|replay|run again',
  'rename|change name|different name|new name',
  'translate|translation|localize|localized|translated',
  'password|passphrase',
  'currency|money|cash',
  'shipment|package|parcel|delivery|consignment|box',
  'address|location',
  'refund|reimburse|repayment|money back',
  'purchase|order',
  'merge|combine|unite|join together|consolidate|integrate',
  'split|divide|separate|individually|cut',
  'detach|unlink|disconnect|unpair',
  'attach|link|connect|pair',
  'move|relocate',
  'dispatch|ship|send out',
  'receive|incoming|receive delivery',
  'stock|inventory|goods|unit|product',
  'reserve|set aside|keep aside|book',
  'release|free|let go',
  'report|flag|incident',
  'damage|broken|crushed|damaged',
  'fail|failure|error|failed|errored',
  'job|step|stage|task',
  'build|compile|rebuild',
  'authentication|authenticator|verification|verify|two factor|2fa',
  'code|number|pin',
  'recovery|emergency',
  'trim|crop|shorten|edge|resize',
  'rotate|rotation|degree|sideways',
  'exposure|brightness|brighter|light',
  'clip|video|footage|movie',
  'audio|sound|soundtrack',
  'track|song|tune',
  'caption|subtitle|transcript',
  'preview|sample|demo',
  'forward|redirect|reroute',
  'rule|filter',
  'quarantine|spam|junk',
  'host|presenter|organizer',
  'compare|diff|difference',
  'push|send',
  'pull|fetch',
  'ascending|smallest|lowest|increasing',
  'descending|largest|highest|decreasing',
  'open|expand|unfold',
  'close|collapse|fold',
  'sort|arrange|reorder',
  'follow|subscribe',
  'unfollow|unsubscribe',
  'queue|upcoming|play next',
  'stash|shelve',
  'tag|metadata',
  'sync|synchronize|synchronise',
  'paste|clipboard',
  'hold|held',
]) {
  const terms = group.split('|').map(term => term.split(' ').map(singular).join(' '));
  for (const term of terms) concepts.set(term, terms[0]);
}

// Related actions are weaker than direct matches. Expand only one hop so
// 'stop' can find 'pause' without turning every pause into a cancellation.
const related = new Map<string, Set<string>>();
for (const group of [
  'disable stop mute deny', 'enable start unmute', 'pause reserve stop hold', 'resume start',
  'cancel stop unfollow', 'allow share', 'allow unlock', 'lock deny block', 'delete detach leave',
  'delete trim', 'delete unfollow', 'restore revert reset', 'create invite', 'create follow',
  'export save', 'export duplicate backup', 'export pull', 'import push', 'import receive',
  'dispatch push', 'history log', 'publish release', 'release resume', 'hide disable',
  'open unlock', 'close lock', 'save stash', 'playback record preview', 'stop revoke',
  'participant member', 'move transfer', 'file copy', 'server compute', 'recovery restore',
  'login authentication', 'audio mute', 'notify notification',
]) {
  const ids = group.split(' ').map(term => concepts.get(term) ?? term);
  for (const id of ids) {
    if (!related.has(id)) related.set(id, new Set());
    for (const other of ids) if (other !== id) related.get(id)!.add(other);
  }
}

const actions = new Set('enable disable start stop pause resume create delete restore revert duplicate export import backup cancel allow deny revoke lock unlock hide share invite leave login logout publish unpublish mute unmute upgrade downgrade print reset record retry rename merge split detach attach dispatch receive reserve release trim rotate forward follow unfollow compare'.split(' '));
const ignore = new Set('a an the my to me i how do can you for it of in on from with is please this that and want'.split(' '));
function terms(text: string) {
  const normalized = text.normalize('NFKC').toLowerCase()
    .replace(/\b(turn|switch|log|sign|power|throw|kick|send|bring|run|let|keep) ((?:[a-z]+ ){1,4}?)(on|off|out|online|again|go|aside|see)\b/g,
      (phrase, verb, object, particle) => concepts.has(verb + ' ' + particle) ? verb + ' ' + particle + ' ' + object : phrase)
    .replace(/\blet ((?:[a-z]+ ){1,5})through\b/g, 'let through $1');
  const words = (normalized.match(/[\p{L}\p{N}]+/gu) ?? [])
    .map(word => {
      const base = singular(word);
      if (concepts.has(base)) return base;
      const stem = base.replace(/(ing|ed)$/, '');
      if (stem !== base && stem.length >= 3) {
        for (const form of [stem, stem + 'e', stem.replace(/(.)\1$/, '$1')]) {
          if (actions.has(concepts.get(form) ?? form)) return form;
        }
      }
      return base;
    });
  const result = new Set<string>();
  for (let i = 0; i < words.length; i++) {
    const pair = concepts.get(words[i] + ' ' + words[i + 1]);
    const triple = concepts.get(words[i] + ' ' + words[i + 1] + ' ' + words[i + 2]);
    if (triple) { result.add(triple); i += 2; }
    else if (pair) { result.add(pair); i++; }
    else if (!ignore.has(words[i])) result.add(concepts.get(words[i]) ?? words[i]);
  }
  return result;
}

// Prepare once per menu. A token shared by every destination cannot distinguish them.
export function prepareIntent(menu: readonly Candidate[]) {
  const frequency = new Map<string, number>();
  const fields = new Map<string, Set<string>[]>();
  for (const row of menu) {
    const names = [row.label, ...(row.aliases ?? [])].map(terms);
    for (const term of new Set(names.flatMap(name => [...name]))) {
      frequency.set(term, (frequency.get(term) ?? 0) + 1);
    }
    fields.set(row.id, names);
  }
  const count = menu.length;
  return (query: string, scores: readonly ModelScore[]) => {
    const wanted = terms(query);
    // A negated verb is unreliable evidence for promoting that same action.
    if (/\b(?:not|never|without|don['’]t)\b/i.test(query)) return scores;
    const weights = new Map<string, number>();
    for (const term of wanted) {
      if (frequency.has(term)) weights.set(term, 1);
      for (const other of related.get(term) ?? []) {
        if (frequency.has(other) && !weights.has(other)) weights.set(other, .55);
      }
    }
    if (!weights.size) return scores;
    const ranked = scores.map(row => {
      let best = 0;
      for (const field of fields.get(row.id) ?? []) {
        let evidence = 0;
        for (const term of field) {
          evidence += (weights.get(term) ?? 0) * (actions.has(term) ? 1.5 : 1) * (1 - frequency.get(term)! / count);
        }
        best = Math.max(best, evidence / Math.sqrt(field.size || 1));
      }
      return { row, value: row.score + best };
    });
    return ranked.sort((a, b) => b.value - a.value).map(item => item.row);
  };
}
