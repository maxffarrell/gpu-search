# Software-menu model accuracy

The browser keeps its current 32 KiB model. The replay and interpolation experiments improve development ranking, with inconsistent rank-one accuracy on held-out menus. A 64-dimensional int8 Potion variant is the stronger local option for the measured English menus. The optional evaluator runs on-device with no inference service.

| Semantic first result correct | Shipped 32 KiB | Tuned 32 KiB | Int8 Potion |
| --- | ---: | ---: | ---: |
| Menu development fallback | 6/22 | 12/22 | — |
| First authored transfer set, consumed by the replay experiment | 16/74 | 20/74 | 41/74 |
| Fresh authored transfer set for the tuned checkpoint | 26/96 | 24/96 | 46/96 |
| Top-five recall on that fresh set | 81/96 | 84/96 | 91/96 |
| nDCG@5 on that fresh set | 0.557 | 0.561 | 0.718 |

The held-out sets contain different menus and queries from training. Their judgments are authored examples and have no independent human review. Every held-out query needs the semantic fallback and has a known destination. The sets do not validate abstention or multilingual quality. In the separate development set, the shipped and tuned models both returned results on four of five no-match cases.

## The 32 KiB experiment

The trainer starts from the shipped checkpoint and fits 288 paraphrases in 12 menus alongside an equal number of replay samples per batch from the existing training partition. Candidates include competing actions from the same menu, such as rotating or revoking credentials. The dev selection evaluates the exported int8 values and rejects expanded-development regressions greater than 0.01 and semantic no-match rates above 5%. These gates use the existing expanded development calibration protocol. The preview still uses raw scores.

The selected checkpoint keeps 30% of the trained update from seed 29, learning rate 0.003 and epoch 18. On expanded development, calibrated semantic nDCG@5 rises from 0.465 to 0.472 and the false-suggestion rate rises from 3.98% to 4.55%. Fresh transfer rank-one accuracy falls by two cases despite better top-five recall. The replay-only checkpoint improves the first transfer set from 16 to 19 correct first results while losing two top-five hits. The score-preservation training arm and offline teacher projection produced no eligible checkpoint.

The [experimental model artifact](../packages/model/experiments/menu-contrastive-blend-v1/) uses the existing browser format. The evaluation freezes the selected payload and manifest hashes before scoring holdout queries. The development runner takes the local scenario menus as an explicit input to avoid incorporating that separate work into this branch. See the [comparison record](../eval/menu-model-comparison.json) for source hashes, sizes and scores.

## The local Potion option

The reference is [Minish Lab’s MIT-licensed Potion Base 4M](https://huggingface.co/minishlab/potion-base-4M/tree/9b3cff412d30be9ae8603fe10224c224f3401869). Its published weights are about 14.4 MiB. The evaluator tested widths from 16 to 128 and selected the smallest int8 width within 0.01 nDCG@5 and two rank-one hits of the full model on the 288 design queries. The held-out scores were calculated after selecting the width. The selected 64-dimensional weights and tokenizer total 2,580,339 bytes (2.46 MiB) on disk. The model scores English menu destinations, keeps alias and context composition, and provides no validated confidence cutoff.

Rebuild from the pinned local Hugging Face snapshot and evaluate the two transfer sets.

```sh
uv run --no-project --python 3.12 --with model2vec==0.12.1 \
  python eval/potion-menu.py export path/to/potion-base-4M-snapshot /tmp/potion-menu \
  --transfer data/menu-tuning/transfer.json \
  --transfer data/menu-tuning/retention-transfer.json
```

Rank a JSON array of candidate records with id and label fields and optional aliases and context.

```sh
uv run --no-project --python 3.12 --with model2vec==0.12.1 \
  python eval/potion-menu.py rank /tmp/potion-menu menu.json "find past logins"
```

## Documented-navigation follow-up

The navigation arm adds positive query–destination pairs from the existing KDE
training split. It applies a cosine alignment loss to those pairs and keeps
undocumented alternatives out of that loss. The selected 32 KiB checkpoint
improves software-menu development rank one from 6/22 to 9/22. On the two
previously inspected transfer regression sets it moves rank one from 16/74 to
23/74 and from 26/96 to 22/96. Calibrated expanded-development semantic nDCG@5
falls from 0.465 to 0.460. The mixed results support further experimentation.

Run the same tuning command with the extra objective and a fresh output path.

    uv run python -m training.tune_menus --objective navigation --development path/to/menus.json --output /tmp/navigation-tuning

The reproduced int8 payload SHA-256 is
`6c64d58dc7de47384e06eaba362b02310c46de6655b1afcf52163a2e058517e5`.
