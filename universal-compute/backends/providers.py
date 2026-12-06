"""Execution adapters. An unavailable accelerator never falls back silently."""
import argparse
import json
from pathlib import Path
import subprocess

from benchmarks.reference import fixtures, reference

RANGES = {
    "vector_add": (512,768), "vector_multiply": (768,1024), "matmul": (1024,1280),
    "forward": (1313,1321), "sample_gradients": (1321,1393), "gradient": (1393,1402), "sgd": (1402,1411),
}


def cpu(args):
    if args.device != 0:
        raise ValueError("CPU reference exposes device 0")
    return reference(), {"execution":"cpu", "precision":"reference Python float"}


def vulkan(args):
    artifacts = Path(args.artifacts)
    child = subprocess.run([str((artifacts/"benchmark").resolve()), str((artifacts/"benchmark.spv").resolve()),
                            str(args.device)], capture_output=True, text=True, timeout=12)
    if child.returncode:
        raise RuntimeError(child.stderr.strip()[:500] or "Vulkan benchmark failed")
    output = json.loads(child.stdout)
    values = output.pop("tensor")
    if len(values) != 1411:
        raise RuntimeError("Unexpected Vulkan tensor size")
    return {name: values[start:end] for name,(start,end) in RANGES.items()}, {
        **output, "execution":"gpu", "precision":"fp32", "device_index":args.device}


def torch_compute(args):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install the appropriate pinned PyTorch environment first") from exc
    if args.backend == "cuda":
        available = torch.version.cuda is not None and torch.cuda.is_available()
        namespace, kind = torch.cuda, "cuda"
    elif args.backend == "rocm":
        available = torch.version.hip is not None and torch.cuda.is_available()
        namespace, kind = torch.cuda, "cuda"
    else:
        namespace, kind = getattr(torch,"xpu",None), "xpu"
        available = namespace is not None and namespace.is_available()
    if not available or not 0 <= args.device < namespace.device_count():
        raise RuntimeError(f"No initialized {args.backend} device at index {args.device}")

    device = torch.device(kind,args.device)
    a, b, params, inputs = fixtures()
    def tensor(values):
        return torch.tensor(values,device=device,dtype=torch.float32)

    a, b, p, x = map(tensor,(a,b,params,inputs))
    p.requires_grad_()
    target = 0.625 + x[:,0] * 0.5
    pred = torch.relu(x @ p[:4].reshape(2,2).T + p[4:6]) @ p[6:8] + p[8]
    per_sample = (pred-target).square()/2
    rows = torch.stack([torch.autograd.grad(value,p,retain_graph=True)[0] for value in per_sample])
    per_sample.mean().backward()
    gradient = p.grad.detach().clone()
    optimizer = torch.optim.SGD([p],lr=0.1)
    optimizer.step()
    outputs = {"vector_add":a+b,"vector_multiply":a*b,"matmul":a.view(16,16)@b.view(16,16),
               "forward":pred,"sample_gradients":rows,"gradient":gradient,"sgd":p}
    return {name:value.detach().flatten().cpu().tolist() for name,value in outputs.items()}, {
        "execution":"gpu","precision":"fp32","device_index":args.device,"device_name":namespace.get_device_name(args.device)}


BACKENDS = {"cpu":cpu,"vulkan":vulkan,"cuda":torch_compute,"rocm":torch_compute,"intel_xpu":torch_compute}
