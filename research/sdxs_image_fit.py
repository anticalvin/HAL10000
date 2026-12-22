"""Opt-in local CUDA path; no package installation, downloads, upload or site changes."""
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path

from sdxs_image_pilot import (BASE, TAESD, CONDITION, LATENT, SIDE, SIGMA, TIMESTEP, blind_pairs,
                              portable_noise, portable_start_latent, validate_dataset, write_json)

DEPS = {"torch": "torch", "diffusers": "diffusers", "transformers": "transformers",
        "peft": "peft", "safetensors": "safetensors", "PIL": "Pillow"}
BASE_FILES = frozenset({"unet/config.json", "unet/diffusion_pytorch_model.safetensors",
                       "text_encoder/config.json", "text_encoder/model.safetensors",
                       "scheduler/scheduler_config.json", "tokenizer/vocab.json", "tokenizer/merges.txt",
                       "tokenizer/tokenizer_config.json", "tokenizer/special_tokens_map.json"})
VAE_FILES = frozenset({"config.json", "diffusion_pytorch_model.safetensors"})


def require_deps(find=importlib.util.find_spec):
    missing = [dist for name, dist in DEPS.items() if find(name) is None]
    if missing:
        raise ValueError("Fit needs a separately prepared local CUDA env; missing " + ", ".join(missing)
                         + ". No checkpoint has been opened.")


def sha_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def locked_path(entry, expected, required):
    if (entry.get("repo"), entry.get("revision")) != expected:
        raise ValueError(f"Expected local checkpoint {expected[0]} at {expected[1]}.")
    files = entry.get("files", {})
    if not isinstance(files, dict) or set(files) != required:
        raise ValueError("Lock must enumerate exactly the local safetensors and configuration files selected by the pilot.")
    root = Path(entry["path"]).expanduser()
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("Provide an existing absolute local snapshot directory, not a repository ID or URL.")
    entries = []
    for name, expected_sha in sorted(files.items()):
        p = root / name
        if p.is_symlink() or root.resolve() not in p.resolve().parents or not p.is_file():
            raise ValueError(f"Missing or linked checkpoint file: {name}.")
        if not isinstance(expected_sha,str) or not re.fullmatch(r"[a-f0-9]{64}",expected_sha):
            raise ValueError(f"Missing exact SHA-256 for {name}.")
        entries.append((p,expected_sha))
    # Extra tokenizer assets could override a verified vocab/merges or special
    # tokens without appearing in the lock. Work with the minimal snapshots.
    present = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    if present != required:
        raise ValueError("Point at a minimal snapshot with no unrecorded files (including alternative tokenizer or weight files).")
    for p, expected_sha in entries:
        if sha_file(p) != expected_sha:
            raise ValueError(f"Source checkpoint file does not match its declared SHA-256: {p.name}")
    return root


def read_lock(path):
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock.get("schema") != "hal-sdxs-lock/1" or lock.get("rights_reviewed") is not True:
        raise ValueError("An explicitly reviewed local checkpoint lock is required.")
    if not re.fullmatch(r"[a-f0-9]{40}",str(lock.get("code_revision",""))):
        raise ValueError("Record the training code's exact Git revision in the lock.")
    if not isinstance(lock.get("base"),dict) or not isinstance(lock.get("taesd"),dict):
        raise ValueError("Both local checkpoint entries are required.")
    return lock


def run(dataset, lock_path, output, steps, *, execute=False, rights_reviewed=False):
    if not execute or not rights_reviewed or not 1 <= steps <= 128:
        raise ValueError("Fit requires explicit execution and rights review, with at most 128 steps.")
    if output.exists():
        raise ValueError("Output already exists; fit never overwrites a prior run.")
    require_deps()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", DIFFUSERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1")
    import torch
    if not torch.cuda.is_available() or sys.byteorder != "little":
        raise ValueError("Fit requires a local CUDA GPU on a little-endian host. No checkpoints opened.")
    from diffusers import AutoencoderTiny, EulerDiscreteScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict
    from PIL import Image
    from transformers import CLIPTextModel, CLIPTokenizer

    records = validate_dataset(dataset)
    lock = read_lock(lock_path)
    base = locked_path(lock["base"], BASE, BASE_FILES)
    taesd = locked_path(lock["taesd"], TAESD, VAE_FILES)
    device, dtype = "cuda", torch.float16
    torch.manual_seed(7100)

    scheduler = EulerDiscreteScheduler.from_pretrained(str(base), subfolder="scheduler", local_files_only=True)
    scheduler.set_timesteps(1)
    if (scheduler.config.timestep_spacing != "trailing" or scheduler.config.prediction_type != "epsilon"
            or scheduler.timesteps.tolist() != [TIMESTEP] or len(scheduler.sigmas) != 2
            or not math.isclose(scheduler.sigmas[0].item(), SIGMA, rel_tol=1e-6) or scheduler.sigmas[1].item() != 0):
        raise ValueError("Local artifacts do not reproduce the pinned SDXS one-step Euler timestep/sigmas.")

    opts = {"local_files_only": True, "use_safetensors": True, "torch_dtype": dtype}
    tokenizer = CLIPTokenizer.from_pretrained(str(base), subfolder="tokenizer", local_files_only=True)
    text_model = CLIPTextModel.from_pretrained(str(base), subfolder="text_encoder", **opts).requires_grad_(False).eval().to(device)
    unet = UNet2DConditionModel.from_pretrained(str(base), subfolder="unet", **opts).requires_grad_(False).eval().to(device)
    vae = AutoencoderTiny.from_pretrained(str(taesd), **opts).requires_grad_(False).eval().to(device)
    if (unet.config.in_channels != 4 or unet.config.out_channels != 4 or unet.config.sample_size != 64
            or unet.config.cross_attention_dim != 768 or text_model.config.max_position_embeddings != 77
            or text_model.config.hidden_size != 768 or vae.config.latent_channels != 4 or vae.config.scaling_factor != 1.0):
        raise ValueError("Local checkpoint shapes do not match the SDXS / CLIP / TAESD contract.")

    def exact(x, shape, what):
        if tuple(x.shape) != shape or not torch.isfinite(x).all().item():
            raise ValueError(f"Unexpected shape or non-finite values in {what}: {tuple(x.shape)}")
        return x

    @torch.no_grad()
    def condition(prompt):
        tokens = tokenizer(prompt,padding="max_length",truncation=True,max_length=77,return_tensors="pt")
        if tuple(tokens.input_ids.shape) != (1,77) or tokens.input_ids[0,tokens.attention_mask.sum().item()-1].item() != tokenizer.eos_token_id:
            raise ValueError("CLIP did not retain EOS within its 77-token budget.")
        mask = tokens.attention_mask.to(device) if getattr(text_model.config,"use_attention_mask",False) else None
        return exact(text_model(tokens.input_ids.to(device),attention_mask=mask)[0], CONDITION, "CLIP")

    def noise(seed):
        return exact(torch.frombuffer(bytearray(portable_noise(seed)),dtype=torch.float32).reshape(LATENT).to(device),LATENT,"start noise")

    def epsilon(sample, text):
        scaled = (sample / math.sqrt(1 + SIGMA**2)).to(dtype)
        t = torch.full((1,),TIMESTEP,device=device,dtype=torch.float32)
        return exact(unet(scaled,t,encoder_hidden_states=text).sample.float(),LATENT,"U-Net residual")

    @torch.no_grad()
    def render(prompt, seed, path):
        sample = exact(torch.frombuffer(bytearray(portable_start_latent(seed)),dtype=torch.float32)
                       .reshape(LATENT).to(device),LATENT,"common float32 initial latent")
        z = exact(sample - SIGMA * epsilon(sample,condition(prompt)),LATENT,"Euler update")
        pixels = exact(vae.decode(z.to(dtype)).sample,(1,3,SIDE,SIDE),"TAESD output")
        rgb = ((pixels.float()/2+0.5).clamp(0,1)*255).round().to(torch.uint8).permute(0,2,3,1).cpu().contiguous()
        path.parent.mkdir(parents=True,exist_ok=True)
        Image.frombytes("RGB",(SIDE,SIDE),bytes(rgb.view(-1).tolist())).save(path,"PNG")
        return sha_file(path)

    panel, private = blind_pairs(records)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/"blind-key.private.json", private)
    write_json(output/"blind-panel.json", panel)
    captures = {"A": {}, "B": {}}
    # Seal every held-out upstream PNG before attaching an adapter or training.
    for item in panel:
        side = private[item["id"]]
        captures[side][item["id"]] = render(item["prompt"],item["seed"],output/"review"/item[{"A":"left","B":"right"}[side]])
    write_json(output/"baseline-receipt.private.json", {
        "locked_before_optimization": True, "panel_sha256": sha_file(output/"blind-panel.json"),
        "png_hashes_by_blind_side": captures,
    })

    unet.add_adapter(LoraConfig(r=4,lora_alpha=4,init_lora_weights="gaussian",
                               target_modules=["to_q","to_k","to_v","to_out.0"]))
    params = [p for p in unet.parameters() if p.requires_grad]
    if not params:
        raise ValueError("No trainable U-Net adapter parameters.")
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params,lr=8e-5)
    scaler = torch.amp.GradScaler("cuda")
    def adapter_digest():
        h=hashlib.sha256()
        for name, tensor in sorted(get_peft_model_state_dict(unet).items()):
            h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    before, losses = adapter_digest(), []
    if not all(not p.requires_grad for p in (*vae.parameters(),*text_model.parameters())):
        raise ValueError("CLIP and TAESD must stay frozen.")
    training = [r for r in records if r["split"] == "train"]
    unet.train()
    for step in range(steps):
        row = training[step % len(training)]
        with Image.open(dataset/row["path"]) as im:
            raw = torch.frombuffer(bytearray(im.convert("RGB").tobytes()),dtype=torch.uint8)
        with torch.no_grad():
            x = (raw.view(1,SIDE,SIDE,3).permute(0,3,1,2).to(device,dtype)/127.5)-1
            clean = exact(vae.encode(x).latents.float(), LATENT, "encoded target")
            cond = condition(row["caption"])
            target = noise(7100 + step)
            sample = exact(clean + SIGMA * target,LATENT,"training noise coordinate")
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=dtype):
            loss = torch.nn.functional.mse_loss(epsilon(sample,cond),target)
        if not torch.isfinite(loss).item():
            raise ValueError("Non-finite pilot loss; cannot save a candidate.")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params,1.0)
        scaler.step(opt); scaler.update()
        losses.append(loss.item())
    after = adapter_digest()
    if after == before:
        raise ValueError("Adapter bytes did not change; no trained candidate to save.")

    unet.eval()
    for item in panel:
        side = "B" if private[item["id"]] == "A" else "A"
        captures[side][item["id"]] = render(item["prompt"],item["seed"],output/"review"/item[{"A":"left","B":"right"}[side]])
    tensors = {k:v.detach().cpu().contiguous() for k,v in get_peft_model_state_dict(unet).items()}
    StableDiffusionPipeline.save_lora_weights(output/"adapter",
        unet_lora_layers=convert_state_dict_to_diffusers(tensors),safe_serialization=True)
    write_json(output/"run.json", {
        "status": "trained-pilot-unreviewed-not-promoted", "code_revision": lock["code_revision"],
        "base": BASE, "taesd": TAESD, "source_checkpoint_lock_sha256": sha_file(lock_path),
        "dataset_sha256": sha_file(dataset/"dataset.json"), "panel_sha256": sha_file(output/"blind-panel.json"),
        "dependencies": {dist:importlib.metadata.version(dist) for dist in DEPS.values()},
        "backend":"cuda", "training_precision":"autocast-fp16-adapter-fp32",
        "evaluation_precision":"fp16-native-inference-fp32-start-latent", "device":torch.cuda.get_device_name(0),
        "native_size":[SIDE,SIDE], "timesteps":[TIMESTEP], "sigma":SIGMA, "cfg":0, "loss":losses,
        "objective":"Fixed-timestep supervised epsilon MSE, not original SDXS score distillation.",
        "adapter_initial_state":before, "adapter_trained_state":after,
        "adapter_file_sha256":sha_file(output/"adapter"/"pytorch_lora_weights.safetensors"),
        "png_hashes_by_blind_side":captures, "quality": "not measured; independent paired review needed",
    })
    print("Local adapter candidate and raw blind PNGs saved. Not reviewed, uploaded or deployed.")
