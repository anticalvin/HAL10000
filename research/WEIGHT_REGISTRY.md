# HAL Neural Weight Registry

**Destination:** private Hugging Face model repository `v0idalism/HAL10000-Neural-Registry`. Creation will occur on the first authorized archival run, not yet.

The GitHub workflow `Archive HAL neural weights to Hugging Face` copies named GitHub Actions training artifacts to `experiments/<category>/<model>/run-<id>`. Every archive includes a `MANIFEST.json` with the training run, GitHub commit, filenames, sizes and SHA-256 checksums.

The files are labelled **experimental-unvalidated**. Archival is *not* model promotion or proof that the weights improve HAL.

## Authorization required

The connected Hugging Face login is `v0idalism`, but the current OAuth token has read-repos permission, not repository write. The connector cannot currently create a model repo. To authorize the GitHub workflow:

1. At https://huggingface.co/settings/tokens, create a **fine-grained write-capable token** for model repository creation and uploading. If a fine-grained token cannot create this new repository, first create the private `HAL10000-Neural-Registry` model repository on Hugging Face, then grant write to it.
2. At https://github.com/anticalvin/HAL10000/settings/secrets/actions add a **repository secret** named `HF_TOKEN`. Never put the token into a GitHub file or chat message.
3. Open https://github.com/anticalvin/HAL10000/actions/workflows/archive-hf-weights.yml, click **Run workflow**, and enter a training run and matching artifact.

## Ready-to-archive training artifacts

| GitHub run ID | Artifact | Status |
| --- | --- | --- |
| `50519354789` | `hal-code-forge-qwen` | Coding experiment; promotion gate failed |
| `50519354789` | `hal-code-forge-smol` | Coding experiment; promotion gate failed |
| `50527908689` | `hal-core-g02-candidate` | Dialogue/UI experiment; inspect evaluation report |

Each artifact must still be available from GitHub Actions when you run the workflow. Each requires its own workflow run. This workflow does not provision paid compute.

## Planned promotion safeguards

Keep upstream foundation models pinned by repository + revision. Keep experimental adapters separate from stable releases. Promote only after independent code execution, grounding tests, visual UI correctness, browser compatibility checks and regression review. Production model adoption requires a separate deliberate step.
