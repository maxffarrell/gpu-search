import type { Candidate } from '../../../packages/core/src/index';
import type { ModelScore } from '../../../packages/model/runtime';

// Common UI vocabulary. Multiword actions take precedence over individual terms.
const concepts = new Map<string, string>();
for (const group of [
  'enable|activate|turn on|switch on|opt in',
  'disable|deactivate|turn off|switch off|opt out',
  'start|launch|power on|boot',
  'stop|halt|end|power off|shut down|shutdown',
  'pause|suspend|freeze|put on hold',
  'resume|unpause|reactivate|unfreeze|continue',
  'create|add|new|make|generate',
  'delete|remove|erase|discard|destroy|get rid of|trash|kick out',
  'restore|recover|bring back|reinstate|undelete',
  'revert|undo|roll back',
  'duplicate|clone|copy',
  'save|store|keep',
  'export|download|save as|save locally|offline',
  'import|upload|load',
  'backup|back up|snapshot',
  'cancel|unsubscribe|terminate',
  'allow|approve|accept|admit|permit|grant|let through',
  'deny|reject|decline|refuse',
  'revoke|unshare|withdraw|take away',
  'edit|change|modify|adjust|update',
  'view|show|see|display',
  'search|find|locate|look up',
  'lock|protect|restrict',
  'unlock|unprotect',
  'hide|conceal',
  'share|give access',
  'invite|onboard',
  'leave|exit|quit',
  'login|log in|sign in|signin',
  'logout|log out|sign out|signout|end session',
  'profile|personal detail|personal information|my information|about me|bio',
  'member|teammate|coworker|colleague|team|staff',
  'participant|attendee|guest',
  'notification|alert|reminder|notice|ping',
  'invoice|receipt|statement',
  'billing|payment|charge|pay',
  'plan|subscription|membership|tier',
  'api key|access token|developer credential|integration secret',
  'setting|preference|option|configuration',
  'permission|privilege|right',
  'history|past|previous|earlier',
  'log|activity|event log|audit trail',
  'image|picture|photo|photograph',
  'calendar|schedule|agenda',
  'meeting|call|appointment',
  'file|document',
  'folder|directory',
  'disk|drive|volume|storage',
  'server|instance|virtual machine',
  'jpeg|jpg',
  'email|mail',
  'publish|release|go live',
  'unpublish|take down',
  'mute|silence|mic off',
  'unmute|mic on',
  'upgrade|higher|premium',
  'downgrade|cheaper|lower',
  'print|paper copy',
  'reset|start over|factory default',
  'record|capture',
  'retry|try again',
  'rename|change name',
  'translate|translation|localize',
  'password|passphrase',
  'currency|money|cash',
  'shipment|package|parcel',
  'address|location',
  'refund|reimburse|repayment|money back',
  'purchase|order',
]) {
  const terms = group.split('|');
  for (const term of terms) concepts.set(term, terms[0]);
}

const actions = new Set('enable disable start stop pause resume create delete restore revert duplicate export import backup cancel allow deny revoke lock unlock hide share invite leave login logout publish unpublish mute unmute upgrade downgrade print reset record retry rename'.split(' '));
const ignore = new Set('a an the my to me i how do can you for it of in on from with is please this that and want'.split(' '));
function terms(text: string) {
  const normalized = text.normalize('NFKC').toLowerCase()
    .replace(/\b(turn|switch|log|sign|power) ((?:[a-z]+ ){1,4})(on|off|out)\b/g, '$1 $3 $2')
    .replace(/\blet ((?:[a-z]+ ){1,5})through\b/g, 'let through $1');
  const words = (normalized.match(/[\p{L}\p{N}]+/gu) ?? [])
    .map(word => word.length < 4 ? word : word.replace(/([a-z])ies$/, '$1y').replace(/([^sui])s$/, '$1'));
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
    if (![...wanted].some(term => frequency.has(term))) return scores;
    const ranked = scores.map(row => {
      let best = 0;
      for (const field of fields.get(row.id) ?? []) {
        let evidence = 0;
        for (const term of field) {
          if (wanted.has(term)) evidence += (actions.has(term) ? 1.5 : 1) * (1 - frequency.get(term)! / count);
        }
        best = Math.max(best, evidence / Math.sqrt(field.size || 1));
      }
      return { row, value: row.score + best };
    });
    return ranked.sort((a, b) => b.value - a.value).map(item => item.row);
  };
}
