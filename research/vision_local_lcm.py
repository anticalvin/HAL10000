"""Experimental local inference, not browser integration.
Install torch, diffusers, transformers, accelerate, peft, safetensors.
Download weights once, then use --offline. Review upstream licenses first.
"""
import argparse
import json
import time
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("prompt")
    p.add_argument("--base", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    p.add_argument("--adapter", default="latent-consistency/lcm-lora-sdv1-5")
    p.add_argument("--steps", type=int, choices=[2,4,8], default=4)
    p.add_argument("--size", type=int, choices=[512,768], default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs", type=int, choices=range(1,11), default=3)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--output", default="vision-results")
    a = p.parse_args()
    if not a.prompt.strip():
        p.error("Prompt must not be empty")
    if not 0 <= a.seed <= 4294967295:
        p.error("Seed out of range")
    import torch
    from diffusers import StableDiffusionPipeline, LCMScheduler
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    def sync():
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()
    start = time.perf_counter()
    pipe = StableDiffusionPipeline.from_pretrained(a.base, torch_dtype=dtype, local_files_only=a.offline)
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(a.adapter, local_files_only=a.offline)
    pipe.fuse_lora()
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    sync()
    load = time.perf_counter() - start
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(a.runs):
        generator = torch.Generator(device="cpu").manual_seed(a.seed)
        sync()
        start = time.perf_counter()
        result = pipe(a.prompt, generator=generator, num_inference_steps=a.steps,
                      guidance_scale=1.0, width=a.size, height=a.size)
        sync()
        elapsed = time.perf_counter() - start
        flagged = bool(result.nsfw_content_detected and result.nsfw_content_detected[0])
        filename = None
        if not flagged:
            filename = f"run-{i}.png"
            result.images[0].save(out / filename)
        records.append({"run":i,"seconds":elapsed,"image":filename,"flagged":flagged})
    report = {"base":a.base,"adapter":a.adapter,"device":device,"dtype":str(dtype),
              "load_seconds":load,"steps":a.steps,"size":a.size,"seed":a.seed,
              "prompt":a.prompt,"runs":records}
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
