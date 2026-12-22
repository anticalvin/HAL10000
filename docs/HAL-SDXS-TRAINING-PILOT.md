# HAL image weights: an offline SDXS LoRA pilot

This is a preparation harness, **not a trained model, an image-quality result, or a site update**. It needs no model files or ML libraries to produce and validate the pilot dataset. Fitting is an explicitly separate operation for a suitable, already provisioned local CUDA machine. This harness does not procure weights, provision a job or upload output.

## Step 1: make and inspect the original pilot images

Run from the HAL checkout with Python 3.11+:

    python -B research/sdxs_image_pilot.py prepare /path/to/a/new/pilot-dataset
    python -B research/sdxs_image_pilot.py dry-run /path/to/a/new/pilot-dataset
    python -B -m unittest discover -s research -p test_sdxs_image_pilot.py

The first command writes 20 actual 512×512 RGB PNGs and their exact captions and checksums. These are original geometric fixtures made by the source code here, without external textures, user images or existing n0ise assets. Sixteen are fit inputs; four distinct combinations are held out. The held-out prompts produce eight paired runs at fixed seeds. The dry-run rejects changes to the dataset provenance declaration, original images, captions and split. It checks the Euler coordinate identity and uses the browser's LCG/Box–Muller float32 initial noise and records the start-latent hash. There is no call to a model host, no PyTorch or Diffusers import in preflight, and no model data to download.

**These shapes only check the pipeline** for a narrow counting/placement exercise. They cannot establish photo quality, text rendering, identity or house style. Don’t promote the pilot on its training loss or these images. Keep the independent frozen [HAL paired image benchmark](../research/image_benchmark.json) outside training and judge the exact export with an independent review.

## Step 2: identify and review the checkpoint chain before fitting

- Base: [SDXS-512-DreamShaper](https://huggingface.co/IDKiro/sdxs-512-dreamshaper), at commit **76f720262bb051da75666b22c902a78c8e16c763**, identified by the [browser exporter](https://huggingface.co/skillsafeai/sdxs-512-dreamshaper-onnx-webgpu). The author published [SDXS Euler](https://huggingface.co/IDKiro/sdxs-512-dreamshaper/blob/main/scheduler/scheduler_config.json) and lists OpenRAIL++; the [DreamShaper parent](https://huggingface.co/Lykon/dreamshaper-8) lists CreativeML OpenRAIL-M. Review the applicable restrictions, copies of terms and attribution obligations. The existing ONNX package is a conversion, not the trainable source.
- Frozen autoencoder: [TAESD](https://huggingface.co/madebyollin/taesd) at **614f76814bbe30edbe2e627ace1c2234c81a2c0e**; preserve its MIT notice. Freeze the CLIP encoder and tokenizer from the SDXS snapshot as well. Do not substitute a different checkpoint or NanoDiffuser’s sampler coefficients.
- Only a separately authorized operator should provision and approve the local safetensors in a suitable GPU environment. Confirm training and distribution rights for the entire stack. This PR includes neither a checkpoint snapshot nor permission to mirror one. A **rights_reviewed** field records operator review, not automatic legal clearance.

The local lock is a JSON document with **schema: hal-sdxs-lock/1**, **rights_reviewed: true**, and **code_revision** (exact HAL Git SHA). Its **base** and **taesd** objects each have **repo**, **revision**, absolute local **path**, and **files** (relative file names to lowercase SHA-256). Use minimal extracted snapshots from trusted source records; [the fitter’s allowlists](../research/sdxs_image_fit.py) name the selected safetensors and configuration files. It rejects missing, linked, changed or unlisted files. Preserve the upstream licenses and attribution alongside those minimal verified directories. Use an already provisioned, pinned compatible CUDA/PyTorch environment with Diffusers, Transformers, PEFT, Pillow and safetensors. The fitter records versions used; its GPU call path has **not** been exercised here.

## Step 3: separate opt-in GPU execution and evaluation

Only after authorization and rights review, run on a suitable local CUDA machine with the local snapshots above:

    python -B research/sdxs_image_pilot.py fit /path/to/pilot-dataset /path/to/local-lock.json /path/to/new-run \
      --steps 48 --execute --rights-reviewed

Both opt-ins are required. Missing packages or CUDA cause a clear exit before opening a checkpoint. The fitter uses local paths, safetensors and library offline flags and does not upload or change a default. Use a network-disabled training environment. If a trusted local snapshot doesn’t exist, stop instead of downloading inside this workflow.

**The objective is experimental.** The fixture enters training as a TAESD latent of shape 1×4×64×64. The fitter adds SDXS noise at t=999 and sigma 14.614646911621094, scales U-Net input by 1/sqrt(1+sigma²), and fits the known noise with supervised epsilon MSE. It does not implement original SDXS score distillation or prove better one-step behavior. Sampling starts from pure sigma-scaled noise, applies the zero-sigma Euler update and retains the 77-token, 768-wide CLIP condition with EOS. TAESD provides native 512px output without resize, sharpening or guidance. Unexpected shapes and Euler config stop the fit.

Before changing weights, the fitter assigns held-out sides blindly and renders and hashes **every upstream baseline** with its fixed prompt and input noise. It then initializes rank-4 attention LoRA, fits only the adapter, and renders the other side at the same settings. If adapter bytes don’t change, no trained candidate is saved. Pass reviewers the raw review images and blind panel, not the private side key or pre-training receipt. Local receipts preserve the dataset, model-lock, adapter and PNG hashes. A successful fit is still experimental and unpromoted.

**Export is a separate gate.** Keep the frozen checkpoint, adapter and receipt; test a locally merged full-precision U-Net, then export its graph with the existing browser tensor shapes, Euler constants and raw decoder contract. Preserve the decoder and encoder. Verify the exported graph on the same recorded float32 latent bytes, then compare paired outputs against the upstream export on the independent review set. Record transfer, memory, cold/warm latency and failures on real browsers and iPhones. Repeatability or successful PNG export does not prove fidelity.
