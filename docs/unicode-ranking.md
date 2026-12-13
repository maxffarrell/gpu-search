# Lightweight menu ranking

The demo keeps exact and fuzzy text matches first. For the lightweight fallback, it prepares Unicode character pairs for each label and alias, discounts pairs that occur throughout the menu, and compares each field separately with the query. Strong spelling matches get more influence, particularly on larger menus. The English intent ranker still handles common synonyms, actions and reversals. The raw cosine view and optional Potion model are unchanged.

If the leading result has little spelling or term support, no clear model lead and no promotion by intent ranking, the demo can return no suggestions. This is a conservative heuristic. It still returns unrelated suggestions frequently.

## Evaluation

Run **node --import tsx bench/ranking.ts** from the repository root. The [fixture](../bench/ranking-menus.json) records the pinned upstream UI files and their hashes. The candidate lists contain distinct static Qt action titles, excluding explicitly hidden actions, with menu accelerators removed. Each application has 20 authored positive queries and 20 unavailable queries. Judgments apply only to the extracted titles. They are simulations by one author.

The ranker was frozen at 8dc84e7 before opening the Notepadqq, QOwnNotes and OpenShot menus. The judgments were frozen at 082e4af before scoring. Both arms use the same 32 KiB encoder and the same lexical search and display functions. The comparator uses the original intent ordering from b9f9236.

| Measure | Previous | Current |
|---|---:|---:|
| Correct first choice | 37/60 | 40/60 |
| Correct within five | 48/60 | 49/60 |
| Positive queries receiving a result | 60/60 | 60/60 |
| Unavailable queries receiving any result | 60/60 | 58/60 |

Three first results improved and none regressed in this sample. The sample is too small to establish a general improvement. Under the prior experimental strict policy, the same pre-ranking admission decision is applied to both arms. First hits increased from 22 to 23, with 28 positives covered and six false returns in each arm. That policy is a diagnostic only. It excludes over half the available commands in this sample.

The 15 earlier English menus were used during development. First hits increased from 236 to 257 of 410, with 17 fewer positive queries receiving results. False returns fell from 450 to 373 of 450. On a separate combined 218-query stress test of previously tuned menus, first hits decreased from 107 to 106 and top-five hits increased from 173 to 175. The separate small menus retained their first-hit counts.

## Localized command matching

After lexical matching, Lightweight can promote or recover a unique command by matching at least two terms in a single label or alias. Japanese handling recognizes common command phrases, particles, shortcut suffixes and selected verb endings. Small German, Spanish and French vocabularies handle common alternate wording. The index is built lazily per vocabulary. Negated, ambiguous and unsupported requests fall back to the existing ranking. This is a limited same-language vocabulary, with no translation service or additional model.

Run **node --import tsx --test fixtures/localized.test.ts**. The tests compare the fallback in 3f829b5 with localized matching, using the production lexical index, weights and displayed results. They check for lost top-five placements and changed results on unavailable queries. The fixtures contain authored queries and source URLs. Availability refers to the extracted menu only.

| Japanese menu | Previous first | Initial first | Final first | Previous top five | Final top five | False returns, both versions |
|---|---:|---:|---:|---:|---:|---:|
| Notepadqq | 5 | 9 | 10 | 5 | 10 | 4 |
| QOwnNotes | 7 | 10 | 10 | 8 | 11 | 9 |
| DB Browser for SQLite | 5 | 10 | 10 | 6 | 10 | 9 |
| Total | 17/45 | 29/45 | 30/45 | 19/45 | 31/45 | 22/45 |

The [Japanese menus](../bench/japanese-menus.json) use translated static Qt MainWindow action titles, excluding explicitly hidden actions and missing or unfinished translations. The English versions of these products appeared in previous work. The Japanese vocabulary in 75bfc8d preceded the new translated fixtures in 41e4f49. The initial result is the cleaner comparison. After scoring, a verb-ending regression test led to one additional first hit. The final results are a replay. Wrong first suggestions fell from 11 to 5, with 35 of 45 positive queries receiving a suggestion.

The [KeePassXC pilot](../bench/localized-menus.json) informed the vocabulary. First hits out of 19 increased from 6 to 14 in Japanese, 12 to 15 in German, 12 to 14 in Spanish and 15 to 17 in French. The 40 added negative examples still returned 37 false suggestions. Across both fixtures no previously correct first hit was lost. These are limited tests by one author. They do not establish regression-free behavior for other menus or general multilingual understanding.
