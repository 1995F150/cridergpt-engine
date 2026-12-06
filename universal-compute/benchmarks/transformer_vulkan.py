"""Compare a fixed Vulkan transformer block against PyTorch reverse-mode autograd."""
import argparse
import json
import subprocess
from pathlib import Path

import torch


def reference():
    torch.set_num_threads(1)
    weights = torch.nn.Parameter(torch.tensor(
        [(i * 7 % 23 - 11) / 13 for i in range(28)], dtype=torch.float64))
    optimizer = torch.optim.AdamW([weights], lr=0.001, weight_decay=0.01)
    tokens = torch.tensor([[0.25, -0.5], [0.625, 0.125]], dtype=weights.dtype)
    target = torch.tensor([[0.1, -0.1], [0.2, 0.3]], dtype=weights.dtype)
    mask = torch.ones((2, 2), dtype=torch.bool).triu(1)
    for _ in range(4):
        q, k, v, out, gate, up, down = weights.view(7, 2, 2).unbind()
        normalized = torch.nn.functional.rms_norm(tokens, (2,), eps=1e-5)
        logits = (normalized @ q @ (normalized @ k).T) / (2 ** 0.5)
        hidden = tokens + logits.masked_fill(mask, -torch.inf).softmax(-1) @ (normalized @ v) @ out
        normalized = torch.nn.functional.rms_norm(hidden, (2,), eps=1e-5)
        prediction = hidden + (torch.nn.functional.silu(normalized @ gate) * (normalized @ up)) @ down
        loss = (prediction - target).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        state = optimizer.state[weights]
        yield [weights.detach(), state["exp_avg"], state["exp_avg_sq"],
               loss.detach().view(1), prediction.detach().flatten(), weights.grad]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--build", type=Path)
    source.add_argument("--capture", type=Path, help="JSON captured on a remote GPU host")
    parser.add_argument("--device", default="0")
    parser.add_argument("--expect-pci", nargs=2, type=lambda value: int(value, 16), required=True)
    args = parser.parse_args()
    if args.capture is not None:
        data = json.loads(args.capture.read_text())
    else:
        data = json.loads(subprocess.check_output([
            str((args.build / "benchmark").resolve()), str(args.build / "transformer.spv"), args.device],
            text=True, timeout=30))
    if [data["pci_vendor_id"], data["pci_device_id"]] != args.expect_pci:
        raise RuntimeError("Vulkan device does not match the expected GPU")
    tensor = torch.tensor(data.pop("tensor"), dtype=torch.float64)
    results = []
    for step, values in enumerate(reference(), 1):
        offset = 128 * step
        deduced = torch.cat(values)
        gpu = tensor[offset:offset + len(deduced)]
        torch.testing.assert_close(gpu, deduced, atol=2e-6, rtol=3e-5)
        results.append({"step": step, "loss": gpu[84].item(),
                        "max_abs_error": (gpu - deduced).abs().max().item()})
    print(json.dumps({**data, "transformer_fixture_verified": True,
                      "full_model_training_verified": False, "steps": results}, indent=2))


if __name__ == "__main__":
    main()
