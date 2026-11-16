# Model artifacts

`feature-spec.json` freezes deterministic feature serialization. Shared Python-generated features are in `fixtures/features.json`; TypeScript parity tests verify the contract.

There is **no released semantic model**. `experimental/` contains an explicitly unvalidated int8 exporter artifact with a null validated cutoff. The default library does not load it. The initial website loaded it using `runtime.ts`, verifies its manifest/hash, and runs CPU inference to expose the experimental model's real raw cosine scores. No validated cutoff is applied. Float experimental checkpoints and real development evidence are in `runs/` and `eval/feasibility.json`. See `docs/model-card.md` for limitations and the stop decision.

Current demo artifact: `candidate/`, model `expanded-more-data-pooled-seed17`. It improves the weak-label development benchmark and preserves 32KiB int8 storage, but has no independently validated cutoff. The original `experimental/` artifact is preserved for regression comparisons. Training source attribution/licenses: CLINC150 (CC BY 3.0), BANKING77 (CC BY 4.0), VS Code (Microsoft, MIT); see `docs/data-sources.md`.

`candidate-v2/` is the frozen ordered-bigram research candidate, **not deployed** after its reserved synthetic evaluation failed to establish transfer improvement. Its distinct feature contract is implemented in `runtime-bigram.ts`, isolated from the demo import graph; loading it with the original runtime correctly fails. `experiments/` retains rejected training, distillation, capacity and feature ablations. See `docs/optimization-experiments.md` before using any of them.

The pooled encoder runs in a Rust-compiled WebAssembly module. The checked-in
TypeScript module embeds the Wasm bytes so the demo still fetches only the
manifest and weights. Rebuild it with the same toolchain CI uses:

```sh
rustup toolchain install 1.99.1 --profile minimal --target wasm32-unknown-unknown
pnpm build:wasm
```
