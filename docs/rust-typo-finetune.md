# Rust typo fine-tuning

This experiment starts from the shipped `navigation-align0p5-seed29-word085`
artifact. Native Rust fits the two embedding tables to align each synthetic typo
with the frozen embedding of its clean training label. Training uses cosine
distance, sparse SGD, and a per-epoch pull toward the initial weights. The
runner extracts features with the same TypeScript code as the browser, exports
int8 snapshots, and measures their rankings with the Rust/Wasm encoder.

We compared 40 snapshots across two training-time word-feature multipliers,
five learning rates, and four epochs. The selected six-epoch checkpoint uses
seed 29, a training-time word multiplier of 0.5, and a learning rate of 0.000005.
Its serving architecture, feature contract, and 32 KiB weight payload match
the shipped artifact.

| Development measure | Shipped model | Rust candidate |
| --- | ---: | ---: |
| Typo top-one accuracy, all 1,248 cases | 881/1,248 (70.59%) | 884/1,248 (70.83%) |
| Typo top-one accuracy, 300 short-label cases | 120/300 (40.00%) | 123/300 (41.00%) |
| Expanded semantic nDCG@5 | 0.4654 | 0.4654 |
| Navigation semantic nDCG@5 | 0.5300 | 0.5300 |

The candidate passed all seven existing release regression checks. Raw
`profle` still ranks Invoices first in the demo menu. The small gains above
come from the development partition used to choose the checkpoint. The demo
continues to serve the original weights until there is fresh evaluation evidence.

From the repository root, with Rust 1.99.1 installed:

```sh
node --import tsx eval/rust-typo-finetune.mjs
```

The runner prints its output directory. The development comparisons, regression
checks, artifact hashes, and known demo query results are in
[the experiment report](../eval/rust-typo-finetune.json). The training pairs
come from the [existing typo augmentation](typo-weight-experiments.md). The
candidate inherits the [data attribution](data-sources.md) of the shipped model.
