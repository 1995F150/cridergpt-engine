"""Check an explicit device with Llama and diffusion LoRA optimizer steps."""
import argparse
import json
from pathlib import Path
import time

import torch
from peft import LoraConfig, get_peft_model


def verify_step(model, device, step):
    model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    assert params and all(p.device == device for p in model.parameters())
    before = [p.detach().clone() for p in params]
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    loss = step(model)
    loss.backward()
    assert all(p.grad is not None and p.grad.device == device and torch.isfinite(p.grad).all() for p in params)
    assert loss.device == device and torch.isfinite(loss)
    optimizer.step()
    assert any(not torch.equal(start, end) for start, end in zip(before, params))
    return float(loss.detach())


def llama(device):
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=4,
                         num_key_value_heads=4)
    model = get_peft_model(LlamaForCausalLM(config), LoraConfig(
        r=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    ids = torch.randint(0, 64, (1, 16), device=device)
    return verify_step(model, device, lambda m: m(input_ids=ids, labels=ids).loss)


def diffusion(device, checkpoint=None):
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from safetensors.torch import load_file, save_file

    vae = AutoencoderKL(in_channels=3, out_channels=3, block_out_channels=(32,),
                        down_block_types=("DownEncoderBlock2D",), up_block_types=("UpDecoderBlock2D",),
                        layers_per_block=1, latent_channels=4, sample_size=8).to(device).eval()
    vae.requires_grad_(False)
    pixels = torch.linspace(-1, 1, 3 * 8 * 8, device=device).reshape(1, 3, 8, 8)
    scheduler = DDPMScheduler()
    with torch.no_grad():
        latents = vae.encode(pixels).latent_dist.mode() * vae.config.scaling_factor
        decoded = vae.decode(latents / vae.config.scaling_factor).sample
    assert latents.device == device and decoded.device == device and torch.isfinite(decoded).all()
    model = UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
        down_block_types=("CrossAttnDownBlock2D",), up_block_types=("CrossAttnUpBlock2D",),
        block_out_channels=(32,), cross_attention_dim=16, attention_head_dim=4,
    )
    model.requires_grad_(False)
    model.add_adapter(LoraConfig(r=4, target_modules=["to_q", "to_v"]))
    noise = torch.randn_like(latents)
    cond = torch.randn(1, 8, 16, device=device)
    timestep = torch.tensor([100], device=device)
    noisy = scheduler.add_noise(latents, noise, timestep)
    assert noisy.device == device and torch.isfinite(noisy).all()

    start = time.monotonic()
    loss = verify_step(model, device, lambda m: torch.nn.functional.mse_loss(
        m(noisy, timestep, encoder_hidden_states=cond).sample, noise))
    result = {"loss": loss, "unet_step_seconds": round(time.monotonic() - start, 6),
              "vae_encode_decode": True, "noise_scheduler": True, "checkpoint_reloaded": False}
    if checkpoint is not None:
        if checkpoint.exists() or checkpoint.is_symlink():
            raise FileExistsError("Probe checkpoint already exists")
        tensors = {name: value.detach().cpu().contiguous() for name, value in model.named_parameters()
                   if value.requires_grad}
        temporary = checkpoint.with_suffix(".partial")
        if temporary.exists() or temporary.is_symlink():
            raise FileExistsError("Probe checkpoint staging file already exists")
        save_file(tensors, temporary)
        restored = load_file(temporary)
        assert restored.keys() == tensors.keys() and all(torch.equal(restored[k], v) for k, v in tensors.items())
        checkpoint.hardlink_to(temporary)
        temporary.unlink()
        result["checkpoint_reloaded"] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cpu", "cuda", "rocm", "xpu"))
    parser.add_argument("--diffusion-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    backend = args.backend
    if backend in ("cuda", "rocm"):
        version = torch.version.cuda if backend == "cuda" else torch.version.hip
        if not version or not torch.cuda.is_available():
            parser.exit(2, f"No usable PyTorch {backend} device.\n")
        device = torch.device("cuda:0")
    elif backend == "xpu":
        if not hasattr(torch, "xpu") or not torch.xpu.is_available():
            parser.exit(2, "No usable PyTorch XPU device.\n")
        device = torch.device("xpu:0")
    else:
        device = torch.device("cpu")
    torch.manual_seed(1829)
    torch.set_num_threads(1)
    result = {"backend": backend, "device": str(device), "torch_version": torch.__version__,
              "production_checkpoint_verified": False, "synthetic_small_models": True}
    left = torch.ones((16, 16), device=device)
    product = left @ left
    assert product.device == device and torch.all(product == 16)
    if backend == "xpu":
        torch.xpu.synchronize()
        result["device_name"] = torch.xpu.get_device_name(0)
    result["matmul_verified"] = True
    if not args.diffusion_only:
        result["llama_loss"] = llama(device)
    if backend == "xpu":
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.XPU]
        with torch.profiler.profile(activities=activities) as profile:
            result["diffusion"] = diffusion(device, args.checkpoint)
            torch.xpu.synchronize()
        kernels = [event for event in profile.events() if str(event.device_type).endswith(".XPU")]
        if not kernels:
            raise RuntimeError("No XPU events captured during the diffusion probe")
        result["xpu_profile_events"] = len(kernels)
    else:
        result["diffusion"] = diffusion(device, args.checkpoint)
    result["diffusion_unet_loss"] = result["diffusion"]["loss"]
    print(json.dumps(result))


if __name__ == "__main__":
    main()
