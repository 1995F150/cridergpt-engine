"""Validate the Vulkan causal-attention reverse pass against PyTorch."""
import argparse
import json
from pathlib import Path

import torch


def validate(capture):
    data = json.loads(capture.read_text())
    if (data["pci_vendor_id"], data["pci_device_id"]) != (0x1002, 0x6fdf):
        raise ValueError("Expected the RX 580 2048SP")
    torch.set_num_threads(1)
    values = torch.tensor(data["tensor"], dtype=torch.float64)
    q, k, v, upstream = values[:256].view(4, 8, 8).unbind()
    for value in (q, k, v):
        value.requires_grad_()
    mask = torch.ones((8, 8), dtype=torch.bool).triu(1)
    scores = (q @ k.T / 8 ** 0.5).masked_fill(mask, -torch.inf)
    scores.retain_grad()
    weights = scores.softmax(-1)
    output = weights @ v
    output.backward(upstream)
    results = {}
    expected = {"weights": weights, "output": output, "score_gradients": scores.grad,
                "query_gradients": q.grad, "key_gradients": k.grad, "value_gradients": v.grad}
    for offset, (name, reference) in enumerate(expected.items(), start=4):
        actual = values[offset*64:(offset+1)*64].view(8, 8)
        torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-5)
        results[name] = (actual - reference).abs().max().item()
    print(json.dumps({"gpu_submit_and_wait_ms": data["submit_and_wait_ms"],
                      "max_abs_error": results}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    validate(parser.parse_args().capture)
