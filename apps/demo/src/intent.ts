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
  'delete|remove|erase|discard|destroy|get rid of|trash|kick out|throw out|take off|prune|drop|forget|clear|wipe|purge|uninstall|unregister',
  'restore|recover|bring back|reinstate|undelete',
  'revert|undo|roll back|rollback|reverse|back out',
  'duplicate|clone|copy',
  'save|store|keep',
  'export|download|get a copy|save as|save locally|offline|make offline',
  'import|upload|load|bring in',
  'backup|back up|snapshot',
  'cancel|terminate',
  'allow|approve|authorize|sign off on|accept|admit|permit|grant|let through',
  'deny|reject|send back|decline|refuse|ban|prevent',
  'revoke|unshare|withdraw|take away',
  'edit|change|modify|adjust|fix|correct|revision|update',
  'view|show|unhide|visible|see|display',
  'search|find|locate|look up',
  'lock|protect|restrict|secure|read only|prevent edit',
  'unlock|unprotect|editable|allow edit|allow change',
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
  'reserve|keep aside|book',
  'release|free|let go|make available',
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
  'forward|forwarding|redirect|reroute',
  'rule|filter',
  'quarantine|spam|junk',
  'host|presenter|organizer',
  'compare|diff|difference',
  'push|send',
  'pull|fetch',
  'ascending|low to high|a to z|smallest|lowest|increasing',
  'descending|high to low|z to a|largest|highest|decreasing',
  'open|expand|unfold',
  'close|collapse|fold',
  'sort|arrange|reorder',
  'follow|subscribe',
  'unfollow|unsubscribe',
  'queue|enqueue|upcoming|play next',
  'stash|shelve|set aside',
  'tag|metadata',
  'sync|synchronize|synchronise',
  'paste|clipboard',
  'normalize|equalize|balance|equally',
  'finished|done|completed',
  'listen|listened|played',
  'raise|lift',
  'lower|drop down',
  'blind|shade',
  'require|force',
  'hold|held|on standby',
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

// Directional hints are weaker than synonyms. A request for a paper copy
// can point to printing, but 'print' should not retrieve every paper document.
const hints = new Map<string, string[]>();
for (const group of [
  'paper print', 'backup recovery', 'temporary preview', 'production publish',
  'fetch export', 'basic downgrade', 'give transfer',
  'finished played', 'next queue', 'copy forward', 'stash reserve', 'reserve stash',
  'format export', 'access permission', 'together merge', 'outgoing dispatch',
  'restore apply', 'equal normalize', 'attach upload', 'dialogue caption',
  'keep hold', 'onward release', 'sort filter',
  'version history', 'previously history', 'feature upgrade', 'ready approve',
  'myself leave', 'online start',
]) {
  const [source, target] = group.split(' ').map(term => concepts.get(term) ?? term);
  if (source !== target) hints.set(source, [...(hints.get(source) ?? []), target]);
}

const actions = new Set('enable disable start stop pause resume create delete restore revert duplicate export import backup cancel allow deny revoke lock unlock hide share invite leave login logout publish unpublish mute unmute upgrade downgrade print reset record retry rename merge split detach attach dispatch receive reserve release trim rotate forward follow unfollow compare'.split(' '));
const ignore = new Set('a an the my to me i how do can you for it of in on from with is please this that and want'.split(' '));
// A leading verb helps distinguish similar commands, but topic menus
// (e.g. account settings) should keep the model's normal influence.
const commands = new Set([...actions, ...'edit view search save move hold report push pull open close sort queue stash sync paste build transfer apply block mark render normalize require'.split(' ')]);

const inverse = new Map<string, string>();
for (const [a, b] of [
  ['pause', 'resume'], ['lock', 'unlock'], ['follow', 'unfollow'],
  ['enable', 'disable'], ['mute', 'unmute'], ['attach', 'detach'], ['share', 'revoke'],
  ['publish', 'unpublish'], ['hold', 'release'],
]) {
  inverse.set(a, b);
  inverse.set(b, a);
}

inverse.set('hide', 'view');
inverse.set('reserve', 'release');
inverse.set('delete', 'restore');

export function terms(text: string) {
  const normalized = text.normalize('NFKC').toLowerCase()
    // Rejoin a split phrasal verb only if the dictionary recognizes it.
    .replace(/\b(turn|switch|log|sign|power|throw|kick|send|bring|run|let|keep|play|take|make) ((?:[a-z]+ ){1,5}?)(on|off|out|online|again|go|aside|see|next|back|away|through|available|offline)\b/g,
      (phrase, verb, object, particle) => concepts.has(verb + ' ' + particle) ? verb + ' ' + particle + ' ' + object : phrase);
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
  const heads = new Set<string>();
  const specificity = new Map<string, number>();
  const fields = new Map<string, Set<string>[]>();
  for (const row of menu) {
    const names = [row.label, ...(row.aliases ?? [])].map(terms);
    const head = names[0].values().next().value;
    if (head && commands.has(head)) heads.add(head);
    for (const term of new Set(names.flatMap(name => [...name]))) {
      specificity.set(term, (specificity.get(term) ?? 0) + 1);
    }
    fields.set(row.id, names);
  }
  const count = menu.length;
  // Require several distinct leading actions. Repeated category prefixes
  // such as "Search ..." in a settings menu should not count as commands.
  const commandMenu = heads.size >= 3 && heads.size >= count / 2;
  // Compute specificity once per menu. An object repeated across several
  // commands gives less information than a distinguishing action or object.
  for (const [term, occurrences] of specificity) {
    const rarity = 1 - occurrences / count;
    specificity.set(term, commandMenu ? rarity / Math.sqrt(occurrences) : rarity);
  }
  return <T extends ModelScore>(query: string, scores: readonly T[]) => {
    const wanted = terms(query);
    // A negated verb is unreliable evidence for promoting that same action.
    if (/\b(?:not|never|without|don['’]t)\b/i.test(query)) return scores;
    // Resolve explicit reversals only when that action exists in this menu.
    const first = wanted.values().next().value;
    if (commandMenu && (first === 'revert' || first === 'stop')) {
      for (const term of wanted) {
        const opposite = inverse.get(term);
        if (opposite && heads.has(opposite) && (first === 'revert' || term === 'follow' || term === 'share')) {
          wanted.delete(first);
          wanted.delete(term);
          wanted.add(opposite);
          break;
        }
      }
    }
    // When both states occur, a result adjective after "make" describes
    // the goal. Avoid treating the old state as an additional request.
    if (commandMenu && /^make\b/i.test(query.trim())) {
      const goal = [...wanted].at(-1);
      const old = goal && inverse.get(goal);
      if (old && goal && heads.has(goal)) wanted.delete(old);
    }
    const weights = new Map<string, number>();
    // Generic lead-ins don't identify the requested operation on their own.
    const leading = wanted.values().next().value;
    const boostLead = commandMenu && !/^(?:make|fix|change|show|find|get|see)\b/i.test(query.trim());
    for (const term of wanted) {
      const boost = boostLead && term === leading ? 2 : 1;
      if (specificity.has(term)) weights.set(term, boost);
      for (const other of related.get(term) ?? []) {
        if (specificity.has(other) && !weights.has(other)) weights.set(other, commandMenu ? .4 * boost : .55);
      }
    }
    if (commandMenu) {
      for (const term of wanted) {
        for (const target of hints.get(term) ?? []) {
          if (specificity.has(target) && !weights.has(target)) weights.set(target, .65);
        }
      }
    }
    if (!weights.size) return scores;
    // In command menus prioritize matching the leading action on both sides.
    // Keep the original cosine available for tie breaking and raw inspection.
    const matchedCommand = [...weights.keys()].some(term => heads.has(term));
    const strength = commandMenu ? (matchedCommand ? 3 : 1.5) : 1;
    // A matched object distinguishes commands that share the same verb.
    // Count direct matches within a single label or alias, never across fields.
    const action = commandMenu && leading && heads.has(leading) ? leading : undefined;
    const ranked = scores.map(row => {
      let best = 0;
      for (const field of fields.get(row.id) ?? []) {
        let evidence = 0;
        let head = true;
        let sameAction = false;
        for (const term of field) {
          const importance = commandMenu ? (head ? 2 : 1) : (actions.has(term) ? 1.5 : 1);
          if (head) sameAction = term === action;
          else if (sameAction && wanted.has(term) && specificity.get(term)) evidence += boostLead ? 1 : .75;
          head = false;
          evidence += (weights.get(term) ?? 0) * importance * specificity.get(term)!;
        }
        best = Math.max(best, evidence / Math.sqrt(field.size || 1));
      }
      return { row, value: row.score + strength * best };
    });
    return ranked.sort((a, b) => b.value - a.value).map(item => item.row);
  };
}
