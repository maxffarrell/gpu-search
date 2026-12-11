# Deployment

[Public demo](https://gpu-search.maxffarrell.com) · [Source repository](https://github.com/maxffarrell/gpu-search)

The demo runs on Cloudflare Workers Static Assets. Wrangler publishes only `apps/demo/dist`, including the browser bundle, model manifest, and int8 weights. The demo needs no runtime secrets or server code.

Cloudflare Workers Builds deploys pushes to `main` with the pinned Node and pnpm versions and a frozen pnpm lockfile. Other branches have no automatic deployment.

For a manual redeploy, sign in from the repository root to the Cloudflare account that owns `maxffarrell.com` with `pnpm exec wrangler login`, then run:

```sh
pnpm install --frozen-lockfile
pnpm deploy
```

Wrangler binds the custom domain and Cloudflare manages its DNS record and TLS certificate. The security headers are configured in `apps/demo/public/_headers` and copied into the build by Vite.

The demo starts in Lightweight mode. Selecting Accuracy (English) downloads the
64-dimensional int8 Potion runtime, tokenizer and weights from this same origin.
Both modes run inference locally and preserve lexical matches first. The choice
resets to Lightweight when the page reloads.

The accuracy assets are versioned with the build. The tokenizer and packed
weights come from the local 64-dimensional export documented in the model
accuracy experiment. The binary stores all row scales as little-endian float32
values, followed by the row-major int8 weights.
