"""Run a local, reproducible SD 1.5 image or small LoRA experiment."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import time

from model_cache import cache, verify


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_examples(manifest, expected_hash):
    verify(manifest, {"size": manifest.stat().st_size, "sha256": expected_hash})
    rows = json.loads(manifest.read_text())
    if not isinstance(rows, list) or not 2 <= len(rows) <= 32:
        raise ValueError("Provide 2–32 reviewed images")
    examples = []
    for row in rows:
        name = row["name"]
        image = manifest.parent / name
        if (Path(name).name != name or "/" in name or "\\" in name or ":" in name
                or image.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}
                or not 0 < row["size"] <= 20_000_000
                or row.get("training_authorized") is not True
                or not 1 <= len(row["caption"]) <= 300):
            raise ValueError("Invalid approved image record")
        verify(image, row)
        examples.append((image, row["caption"]))
    if len({row["sha256"] for row in rows}) != len(rows):
        raise ValueError("Duplicate training image")
    return examples


def write_report(path, report):
    draft = path.with_suffix(".partial")
    draft.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    draft.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["render", "train"])
    ap.add_argument("cache", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--device", choices=["xpu", "cpu"], default="xpu")
    ap.add_argument("--size", type=int, choices=[384, 512], default=384)
    ap.add_argument("--steps", type=int, choices=range(1, 31), default=4)
    ap.add_argument("--prompt")
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--dataset-sha256")
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--adapter-sha256")
    args = ap.parse_args()
    if args.mode == "render" and not args.prompt:
        ap.error("Provide a render prompt")
    if args.mode == "train" and not (args.dataset and args.dataset_sha256):
        ap.error("Provide an approved dataset manifest and its separately verified SHA-256")
    if args.adapter and (args.adapter.suffix != ".safetensors" or not args.adapter_sha256):
        ap.error("Supply a safetensors adapter and its expected SHA-256")

    import torch
    from diffusers import DDPMScheduler, DPMSolverMultistepScheduler, StableDiffusionPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig, get_peft_model_state_dict
    from PIL import Image, ImageOps

    if args.device == "xpu" and not torch.xpu.is_available():
        raise RuntimeError("XPU is unavailable")
    device = torch.device("xpu:0" if args.device == "xpu" else "cpu")
    torch.set_num_threads(2)
    torch.manual_seed(1829)
    revision = cache(args.cache)
    examples = read_examples(args.dataset, args.dataset_sha256) if args.mode == "train" else []
    if args.adapter:
        verify(args.adapter, {"size": args.adapter.stat().st_size, "sha256": args.adapter_sha256})
    args.output.mkdir(exist_ok=False, parents=False)
    status = args.output / "progress.json"
    report = {"status": "running", "backend": args.device, "device": str(device),
              "device_name": torch.xpu.get_device_name(0) if args.device == "xpu" else "CPU",
              "torch": torch.__version__, "revision": revision, "mode": args.mode,
              "resolution": args.size, "dataset_sha256": args.dataset_sha256,
              "starting_adapter_sha256": args.adapter_sha256,
              "requested_steps": args.steps if args.mode == "train" else 12,
              "samples": len(examples), "steps": []}
    write_report(status, report)

    def sync():
        if args.device == "xpu":
            torch.xpu.synchronize()

    try:
        dtype = torch.float16 if args.device == "xpu" else torch.float32
        options = {"local_files_only": True, "use_safetensors": True, "variant": "fp16", "torch_dtype": dtype}
        if args.mode == "train":
            options.update(safety_checker=None, feature_extractor=None)
        pipe = StableDiffusionPipeline.from_pretrained(args.cache, **options).to(device)
        if args.adapter:
            pipe.load_lora_weights(str(args.adapter.parent), weight_name=args.adapter.name,
                                   adapter_name="trial", local_files_only=True)
        for module in (pipe.unet, pipe.vae, pipe.text_encoder):
            if any(tensor.device != device for tensor in module.parameters()):
                raise RuntimeError("Model parameters are outside the requested device")
        if args.device == "xpu":
            torch.xpu.reset_peak_memory_stats()
        if args.mode == "render":
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
            if pipe.safety_checker is None:
                raise RuntimeError("Image safety checker unavailable")
            tick = time.monotonic()
            with torch.inference_mode():
                result = pipe(args.prompt, height=args.size, width=args.size, num_inference_steps=12,
                              guidance_scale=6.5, generator=torch.Generator().manual_seed(1829))
            sync()
            if result.nsfw_content_detected != [False]:
                raise RuntimeError("Image withheld by the safety checker")
            preview = args.output / "preview.png"
            result.images[0].save(preview)
            report.update(seconds=time.monotonic()-tick, preview_sha256=digest(preview))
        else:
            for module in (pipe.unet, pipe.vae, pipe.text_encoder):
                module.requires_grad_(False)
            if not args.adapter:
                pipe.unet.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=["to_q", "to_v"]),
                                      adapter_name="trial")
            params = [parameter for name, parameter in pipe.unet.named_parameters()
                      if ".lora_" in name and ".trial." in name]
            if not params:
                raise RuntimeError("No trainable U-Net adapter parameters")
            for parameter in params:
                parameter.data = parameter.data.float()
                parameter.requires_grad_(True)
            pipe.unet.train()
            pipe.unet.enable_gradient_checkpointing()
            scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
            optimizer = torch.optim.AdamW(params, lr=5e-5)
            rng = torch.Generator().manual_seed(1829)
            start = time.monotonic()
            for i in range(args.steps):
                source, caption = examples[i % len(examples)]
                with Image.open(source) as original:
                    if original.width * original.height > 24_000_000:
                        raise ValueError("Input image is too large")
                    image = ImageOps.pad(ImageOps.exif_transpose(original).convert("RGB"),
                                         (args.size, args.size), color=(127, 127, 127))
                pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
                pixels = pixels.reshape(args.size, args.size, 3).permute(2, 0, 1)
                pixels = pixels.unsqueeze(0).to(device=device, dtype=dtype) / 127.5 - 1
                tokens = pipe.tokenizer(caption, padding="max_length", truncation=True,
                                        max_length=pipe.tokenizer.model_max_length, return_tensors="pt")
                with torch.no_grad():
                    latent = pipe.vae.encode(pixels).latent_dist.mode() * pipe.vae.config.scaling_factor
                    condition = pipe.text_encoder(tokens.input_ids.to(device))[0]
                noise = torch.randn(latent.shape, generator=rng).to(device=device, dtype=dtype)
                step = torch.randint(scheduler.config.num_train_timesteps, (1,), generator=rng).to(device)
                noisy = scheduler.add_noise(latent, noise, step)
                target = scheduler.get_velocity(latent, noise, step) if scheduler.config.prediction_type == "v_prediction" else noise
                optimizer.zero_grad(set_to_none=True)
                prediction = pipe.unet(noisy, step, encoder_hidden_states=condition).sample
                if any(t.device != device for t in (latent, condition, prediction, target)):
                    raise RuntimeError("A training tensor left the requested device")
                loss = (prediction.float() - target.float()).square().mean()
                loss.backward()
                if any(p.grad is None or p.grad.device != device for p in params):
                    raise RuntimeError("Missing or misplaced adapter gradient")
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                before = [p.detach().clone() for p in params] if i == 0 else []
                optimizer.step()
                sync()
                if before and all(torch.equal(a, b) for a, b in zip(before, params)):
                    raise RuntimeError("Optimizer made no measurable weight change")
                elapsed = time.monotonic() - start
                report["steps"].append({"step": i+1, "loss": float(loss.detach()),
                                        "elapsed_seconds": elapsed, "estimated_remaining_seconds": elapsed/(i+1)*(args.steps-i-1)})
                if args.device == "xpu":
                    report["peak_allocated_vram_bytes"] = torch.xpu.max_memory_allocated()
                write_report(status, report)
            weights = get_peft_model_state_dict(pipe.unet, adapter_name="trial")
            StableDiffusionPipeline.save_lora_weights(args.output, unet_lora_layers=convert_state_dict_to_diffusers(weights))
            adapter_path = args.output / "pytorch_lora_weights.safetensors"
            report["checkpoint_sha256"] = digest(adapter_path)
        if args.device == "xpu":
            report["peak_allocated_vram_bytes"] = torch.xpu.max_memory_allocated()
        report["status"] = "finished"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_report(status, report)


if __name__ == "__main__":
    main()
