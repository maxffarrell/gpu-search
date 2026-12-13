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
