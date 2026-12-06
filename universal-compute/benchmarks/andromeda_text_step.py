"""Verify a hybrid first LoRA step on real answer tokens."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer


def prepare(checkpoint, dataset, output):
    example = json.loads(dataset.read_text().splitlines()[0])
    question, answer = (message["content"] for message in example["messages"])
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=True, add_generation_prompt=True)
    response = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    if not response or len(response) > 128:
        raise ValueError("Answer length is outside the bounded test")
    ids = torch.tensor([prefix + response])
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True).eval()
    last_layer = model.model.layers[-1]
    saved = {}

    def capture_features(module, args):
        saved["features"] = args[0]

    def capture_hidden(module, args):
        saved["hidden"] = args[0]

    with last_layer.mlp.down_proj.register_forward_pre_hook(capture_features), \
            model.model.norm.register_forward_pre_hook(capture_hidden), torch.no_grad():
        model.model(input_ids=ids, use_cache=False)

    start = len(prefix) - 1
    stop = start + len(response)
    features = saved["features"][0, start:stop].contiguous()
    hidden = saved["hidden"][0, start:stop].detach().requires_grad_()
    targets = torch.tensor(response)

    def loss(delta):
        scores = model.lm_head(model.model.norm(hidden + delta))
        return torch.nn.functional.cross_entropy(scores.float(), targets)

    model.requires_grad_(False)
    base_loss = loss(torch.zeros_like(hidden))
    upstream, = torch.autograd.grad(base_loss, hidden)
    a = torch.nn.Parameter(torch.randn(4, 2560, generator=torch.Generator().manual_seed(1829))*0.01)
    b = torch.nn.Parameter(torch.zeros(960, 4))
    optimizer = torch.optim.AdamW([a, b], lr=0.001)
    loss(features @ a.T @ b.T).backward()
    gradient_b = b.grad.detach().clone()
    with (output/"input.bin").open("xb") as stream:
        for value in (torch.tensor([len(response)]), features, upstream, a, b,
                      torch.zeros(len(response)*4 + 2*(4*2560+960*4))):
            value.detach().contiguous().numpy().astype("<f4", copy=False).tofile(stream)
    optimizer.step()
    with torch.no_grad():
        updated_loss = loss(features @ a.T @ b.T)
    save_file({"lora_A": a.detach(), "lora_B": b.detach(), "gradient_B": gradient_b},
              output/"reference.safetensors")
    report = {"answer_tokens": len(response), "base_loss": base_loss.item(),
              "cpu_reference_updated_loss": updated_loss.item()}
    (output/"reference.json").write_text(json.dumps(report))
    print(json.dumps(report))


def verify(directory):
    stats = json.loads((directory/"gpu.json").read_text())
    if (stats["pci_vendor_id"], stats["pci_device_id"]) != (0x1002, 0x6fdf):
        raise ValueError("Expected RX 580 2048SP")
    report = json.loads((directory/"reference.json").read_text())
    count = report["answer_tokens"]
    na, nb = 4*2560, 960*4
    gradient = 1+count*(2560+960+4)+na+nb
    values = torch.from_numpy(np.fromfile(directory/"output.bin", dtype="<f4"))
    gpu = {"lora_A": values[gradient+na+nb:gradient+2*na+nb].view(4, 2560),
           "lora_B": values[gradient+2*na+nb:gradient+2*(na+nb)].view(960, 4)}
    reference = load_file(directory/"reference.safetensors")
    actual_gradient = values[gradient+na:gradient+na+nb].view(960, 4)
    torch.testing.assert_close(actual_gradient, reference["gradient_B"], atol=2e-6, rtol=2e-4)
    if not torch.count_nonzero(gpu["lora_B"]):
        raise RuntimeError("The GPU step did not update adapter B")
    for name, tensor in gpu.items():
        torch.testing.assert_close(tensor, reference[name], atol=2e-6, rtol=2e-4)
    path = directory/"text-step-adapter.safetensors"
    save_file(gpu, path, metadata={"layer": "31", "target": "mlp.down_proj",
                                   "rank": "4", "alpha": "4", "optimizer_steps": "1"})
    for name, tensor in load_file(path).items():
        torch.testing.assert_close(tensor, gpu[name], atol=0, rtol=0)
    print(json.dumps({**stats, **report, "gpu_gradient_max_abs_error":
                      (actual_gradient-reference["gradient_B"]).abs().max().item(),
                      "execution": "CPU model and loss, GPU adapter gradient and first AdamW update",
                      "gpu_dataset_training_verified": False}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.checkpoint and args.dataset:
        prepare(args.checkpoint, args.dataset, args.directory)
    elif not args.checkpoint and not args.dataset:
        verify(args.directory)
    else:
        parser.error("Supply --checkpoint and --dataset together")
