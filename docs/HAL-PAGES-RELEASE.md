# HAL Pages: verify what visitors actually get

Use **Settings → Pages → Build and deployment → Source → GitHub Actions** for the custom `HAL Pages` workflow. A repository admin should check that setting before changing it. Seeing unstamped branch bytes at the public URL is evidence that the generated artifact is not being served there; it is not proof of the configured source by itself.

The job keeps the previous static pages, vector module, knowledge file and vendored `@wllama/wllama@4.1.0` runtime. It builds `hal-compute.wasm` and copies the explicitly allowlisted public feature modules when present. A known module referenced by the browser but missing from the release fails staging. The generated `hal-release.json` lists the exact commit and fingerprints of the runtime files, including `vendor/wllama/index.js` and `vendor/wllama/wasm/wllama.wasm` as used by STREAM.

Pull requests run the verifier fixtures with read-only permissions, without uploading or deploying Pages. After GitHub accepts a deployment, the job checks **`https://anticalvin.github.io/HAL10000/` itself**. It waits for the matching manifest and checks the normal visitor URL, `/index.html`, the runtime files, and response content types against that exact upload. A 404, old commit, unstamped index, or HTML returned in place of JavaScript/WASM fails verification. This does not test model quality, network model downloads, or GitHub’s Pages configuration. If verification fails, compare the public URL with the deploy output and the repository's chosen Pages source; an administrator can correct it or redeploy a known-good commit with the same workflow. There is no automatic configuration change or rollback.

To check a locally built artifact against an already running site:

```sh
node --test tools/hal-pages-release.test.mjs
node tools/hal-pages-release.mjs stage . site "$(git rev-parse HEAD)"
HAL_PAGES_CHECK_ATTEMPTS=1 node tools/hal-pages-release.mjs live site https://anticalvin.github.io/HAL10000/
```

Run `stage` after placing the vendored Wllama package under `site/vendor/wllama/` and compiling `site/hal-compute.wasm`, as in the workflow. Local development continues to work from source without a release marker; a source-only site is not a verified Pages release.
