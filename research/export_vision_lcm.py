"""Export fixed 512px graphs for the experimental WebGPU runner.
Requires torch, diffusers, transformers, peft, accelerate, onnx.
Run on a workstation; copy output into vision-model/ on a static server.
"""
import argparse
from pathlib import Path
import json
import torch
from diffusers import StableDiffusionPipeline, LCMScheduler

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="vision-model")
    p.add_argument("--base", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    p.add_argument("--adapter", default="latent-consistency/lcm-lora-sdv1-5")
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    pipe = StableDiffusionPipeline.from_pretrained(a.base, torch_dtype=torch.float32)
    pipe.load_lora_weights(a.adapter)
    pipe.fuse_lora()
    pipe.unload_lora_weights()
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.tokenizer.save_pretrained(out)
    class Text(torch.nn.Module):
        def forward(self, ids):
            return pipe.text_encoder(ids, return_dict=False)[0]
    class UNet(torch.nn.Module):
        def forward(self, sample, timestep, context):
            return pipe.unet(sample, timestep, encoder_hidden_states=context, return_dict=False)[0]
    class VAE(torch.nn.Module):
        def forward(self, latent):
            return pipe.vae.decode(latent / pipe.vae.config.scaling_factor, return_dict=False)[0]
    # Register parameters as submodules, rather than tracing them as constants.
    text, unet, vae = Text(), UNet(), VAE()
    text.model, unet.model, vae.model = pipe.text_encoder, pipe.unet, pipe.vae
    def export(model, args, name, inputs):
        torch.onnx.export(model.eval(), args, str(out / (name + ".onnx")),
                          input_names=inputs, output_names=["output"],
                          opset_version=17, dynamo=False, external_data=True)
    with torch.no_grad():
        export(text, (torch.zeros(1,77,dtype=torch.long),), "text", ["ids"])
        export(unet, (torch.zeros(1,4,64,64),torch.tensor([999],dtype=torch.long),
                      torch.zeros(1,77,768)), "unet", ["sample","timestep","context"])
        export(vae, (torch.zeros(1,4,64,64),), "vae", ["latent"])
    manifest = {"base":a.base,"adapter":a.adapter,"profiles":{}}
    for steps in (2,4,8):
        pipe.scheduler.set_timesteps(steps)
        rows = []
        for t in pipe.scheduler.timesteps:
            t = int(t)
            alpha = float(pipe.scheduler.alphas_cumprod[t])
            skip, outscale = pipe.scheduler.get_scalings_for_boundary_condition_discrete(t)
            rows.append({"t":t,"alpha":alpha,"skip":float(skip),"out":float(outscale)})
        manifest["profiles"][str(steps)] = rows
    manifest["files"] = [f.name for f in out.iterdir() if f.is_file()]
    (out / "manifest.json").write_text(json.dumps(manifest,indent=2))
if __name__ == "__main__":
    main()
