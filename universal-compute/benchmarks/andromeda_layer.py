"""Prepare and verify an isolated Vulkan forward pass with real Andromeda weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def prepare(checkpoint, directory):
    config = json.loads((checkpoint / "config.json").read_text())
    expected = {"hidden_size": 960, "intermediate_size": 2560, "num_attention_heads": 15,
                "num_key_value_heads": 5, "head_dim": 64, "rope_theta": 100000,
                "rms_norm_eps": 1e-5, "hidden_act": "silu"}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Checkpoint layout differs from the Vulkan kernel")
    with safe_open(checkpoint / "model.safetensors", framework="pt", device="cpu") as source:
        names = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                 "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
                 "input_layernorm", "post_attention_layernorm")
        weights = [source.get_tensor(f"model.layers.0.{name}.weight").float() for name in names]
        embedding = source.get_slice("model.embed_tokens.weight")
        inputs = embedding[1:3].float()
    length = sum(weight.numel() for weight in weights)
    expected_length = 2*960*960 + 2*320*960 + 3*2560*960 + 2*960
    if length != expected_length:
        raise ValueError("Unexpected Andromeda weight size")
    offset = length + 2 * (6*960 + 2*320 + 2560)
    upstream = ((torch.arange(1920, dtype=torch.float32) % 17) - 8).view(2, 960) / 16
    generator = torch.Generator().manual_seed(1829)
    adapter_a = torch.randn(4, 2560, generator=generator) * 0.01
    adapter_b = torch.zeros(960, 4)
    with (directory / "input.bin").open("xb") as stream:
        for value in (*weights, inputs, torch.zeros(offset + 1922 - length - inputs.numel()),
                      upstream, torch.zeros(3*5120 + 2*1920), adapter_a, adapter_b,
                      torch.zeros(8 + 2*(4*2560 + 960*4))):
            value.contiguous().numpy().astype("<f4", copy=False).tofile(stream)

    from transformers.models.llama.configuration_llama import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding

    reference_config = LlamaConfig(**config)
    reference_config._attn_implementation = "eager"
    layer = LlamaDecoderLayer(reference_config, layer_idx=0).eval()
    layer.load_state_dict(dict(zip((name + ".weight" for name in names), weights)), strict=True)
    positions = torch.arange(2).unsqueeze(0)
    x = inputs.unsqueeze(0)
    mask = torch.zeros(2, 2).masked_fill(torch.ones(2, 2, dtype=torch.bool).triu(1), -torch.inf)
    with torch.inference_mode():
        result = layer(x, attention_mask=mask[None, None],
                       position_embeddings=LlamaRotaryEmbedding(reference_config)(x, positions))
    np.save(directory / "reference.npy", result.reshape(-1).numpy())
    (directory / "layout.json").write_text(json.dumps({"output_offset": offset,
        "mlp_input_offset": offset - 5120 - 1920, "mlp_gradient_offset": offset + 3842 + 15360}))


def verify(directory):
    stats = json.loads((directory / "gpu.json").read_text())
    if (stats["pci_vendor_id"], stats["pci_device_id"]) != (0x1002, 0x6fdf):
        raise ValueError("Expected the RX 580 2048SP")
    layout = json.loads((directory / "layout.json").read_text())
    offset = layout["output_offset"]
    result = np.fromfile(directory / "output.bin", dtype="<f4", count=1920, offset=offset*4)
    expected = np.load(directory / "reference.npy", allow_pickle=False)
    np.testing.assert_allclose(result, expected, rtol=0.0002, atol=0.00002)
    def read(name, offset, count):
        return torch.from_numpy(np.fromfile(directory / name, dtype="<f4", count=count, offset=offset*4))

    gate_offset = 2*960*960 + 2*320*960
    gate, up = [read("input.bin", gate_offset + index*2560*960, 2560*960).view(2560, 960)
                for index in range(2)]
    down = read("input.bin", gate_offset + 2*2560*960, 960*2560).view(960, 2560)
    mlp_input = read("output.bin", layout["mlp_input_offset"], 1920).view(2, 960).double()
    mlp_input.requires_grad_()
    output = (torch.nn.functional.silu(mlp_input @ gate.double().T) *
              (mlp_input @ up.double().T)) @ down.double().T
    output.backward(read("input.bin", offset + 1922, 1920).view(2, 960).double())
    gradient = read("output.bin", layout["mlp_gradient_offset"], 1920).view(2, 960)
    torch.testing.assert_close(gradient.double(), mlp_input.grad, atol=2e-5, rtol=2e-4)
    residual = read("output.bin", layout["mlp_input_offset"]-1920, 1920).view(2, 960).double()
    residual.requires_grad_()
    norm_weights = read("input.bin", gate_offset+3*2560*960+960, 960).double()
    normalized = torch.nn.functional.rms_norm(residual, (960,), norm_weights, eps=1e-5)
    upstream = read("input.bin", offset + 1922, 1920).view(2, 960).double()
    normalized.backward(gradient.double())
    residual_ref = residual.grad + upstream
    residual_gpu = read("output.bin", layout["mlp_gradient_offset"]+1920, 1920).view(2, 960)
    torch.testing.assert_close(residual_gpu.double(), residual_ref, atol=2e-5, rtol=2e-4)
    a_offset = layout["mlp_gradient_offset"] + 2*1920
    na, nb = 4*2560, 960*4
    a = torch.nn.Parameter(read("input.bin", a_offset, na).view(4, 2560))
    b = torch.nn.Parameter(read("input.bin", a_offset+na, nb).view(960, 4))
    features = read("output.bin", offset-5120, 5120).view(2, 2560)
    optimizer = torch.optim.AdamW([a, b], lr=0.001, weight_decay=0.01)
    ((features @ a.T @ b.T)*upstream.float()).sum().backward()
    gradient_offset = a_offset + na + nb + 8
    ga = read("output.bin", gradient_offset, na).view_as(a)
    gb = read("output.bin", gradient_offset+na, nb).view_as(b)
    torch.testing.assert_close(ga, a.grad, atol=2e-6, rtol=2e-4)
    torch.testing.assert_close(gb, b.grad, atol=2e-5, rtol=2e-4)
    optimizer.step()
    updated = gradient_offset + na + nb
    gpu_a = read("output.bin", updated, na).view_as(a)
    gpu_b = read("output.bin", updated+na, nb).view_as(b)
    torch.testing.assert_close(gpu_a, a.detach(), atol=2e-6, rtol=2e-4)
    torch.testing.assert_close(gpu_b, b.detach(), atol=2e-6, rtol=2e-4)
    if not torch.count_nonzero(gpu_b):
        raise RuntimeError("GPU adapter did not update")
    adapter_path = directory / "layer-0-down-proj.safetensors"
    save_file({"lora_A": gpu_a, "lora_B": gpu_b}, adapter_path,
              metadata={"layer": "0", "target": "mlp.down_proj", "rank": "4", "alpha": "4"})
    reloaded = load_file(adapter_path)
    torch.testing.assert_close(features @ reloaded["lora_A"].T @ reloaded["lora_B"].T,
                               features @ a.detach().T @ b.detach().T, atol=2e-5, rtol=2e-4)
    print(json.dumps({**stats, "verified_gpu_adapter_update_and_reload": True,
                      "adapter_b_gradient_max_abs_error": (gb-b.grad).abs().max().item(),
                      "verified_mlp_input_backward": True,
                      "verified_post_attention_rms_backward": True,
                      "residual_gradient_max_abs_error": (residual_gpu-residual_ref).abs().max().item(),
                      "mlp_gradient_max_abs_error": (gradient - mlp_input.grad).abs().max().item(), "layer": 0, "tokens": 2, "verified_forward": True,
                      "verified_backward": False,
                      "max_abs_error": float(np.max(np.abs(result-expected)))}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.checkpoint:
        prepare(args.checkpoint, args.directory)
    else:
        verify(args.directory)
