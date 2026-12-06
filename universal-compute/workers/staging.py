"""Read-only audit of the bounded Windows GPU smoke staging contract."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from uuid import UUID

BACKEND = "ONNX Runtime DirectML"
KIND = "gpu_train_smoke"
INPUTS = ("dataset.json", "starting_checkpoint.json")
OUTPUTS = ("checkpoint-step-1.json", "training-report.json")
STATES = ("pending", "processing", "complete", "failed")
LIMIT = 64 * 1024


def read(path):
    if any(parent.is_symlink() for parent in path.parents):
        raise ValueError("Symlinked staging directory")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > LIMIT:
            raise ValueError(f"Invalid staging file: {path.name}")
        data = stream.read(LIMIT + 1)
    if len(data) != info.st_size:
        raise ValueError(f"Staging file changed while reading: {path.name}")
    def object_pairs(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON field")
        return result
    value = json.loads(data, object_pairs_hook=object_pairs)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path.name}")
    return value, {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def verify_file(path, expected):
    value, measured = read(path)
    if (not isinstance(expected, dict) or type(expected.get("size")) is not int
            or not re.fullmatch(r"[0-9a-f]{64}", str(expected.get("sha256", "")))
            or any(expected[k] != v for k, v in measured.items())):
        raise ValueError(f"Size or SHA-256 mismatch: {path.name}")
    return value, measured


def matrix(value, rows, columns):
    if (not isinstance(value, list) or len(value) != rows
            or any(not isinstance(row, list) or len(row) != columns for row in value)
            or any(type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 100
                   for row in value for x in row)):
        raise ValueError("Invalid bounded smoke tensor")
    return value


def reference_checkpoint(dataset, start):
    if (dataset.get("format") != "cridergpt.gpu-train-smoke-dataset.v1"
            or start.get("format") != "cridergpt.gpu-train-smoke.v1"
            or type(start.get("step")) is not int or start["step"] != 0):
        raise ValueError("Unsupported smoke input format")
    inputs = matrix(dataset["X"], 4, 2)
    targets = matrix(dataset["T"], 4, 1)
    weights = [row[0] for row in matrix(start["W"], 2, 1)]
    bias = matrix(start["B"], 1, 1)[0][0]
    residuals = [
        sum(w * x for w, x in zip(weights, values)) + bias - target[0]
        for values, target in zip(inputs, targets)
    ]
    scale = 0.1 * 2 / len(inputs)
    return [
        w - scale * sum(row[col] * err for row, err in zip(inputs, residuals))
        for col, w in enumerate(weights)
    ] + [bias - scale * sum(residuals)]


def inspect_job(root, job_id):
    if str(UUID(job_id)) != job_id:
        raise ValueError("Use the canonical lowercase job UUID")
    root = Path(root).absolute()
    job = root / "jobs" / job_id
    markers = [state for state in STATES if (root / state / f"{job_id}.job.json").exists()]
    if len(markers) != 1:
        raise ValueError("Expected exactly one published job marker")
    state = markers[0]
    manifest, _ = read(root / state / f"{job_id}.job.json")
    if (manifest.get("id") != job_id or manifest.get("kind") != KIND
            or manifest.get("expected_backend") != BACKEND
            or manifest.get("outputs") != [{"name": name} for name in OUTPUTS]
            or not isinstance(manifest.get("inputs"), list)
            or [row.get("name") for row in manifest["inputs"] if isinstance(row, dict)] != list(INPUTS)
            or len(manifest["inputs"]) != len(INPUTS)):
        raise ValueError("Unsupported smoke job manifest")
    (dataset, _), (start, start_digest) = [
        verify_file(job / "inputs" / name, entry) for name, entry in zip(INPUTS, manifest["inputs"])
    ]
    reference = reference_checkpoint(dataset, start)
    progress_path = job / "progress.json"
    progress = read(progress_path)[0] if progress_path.exists() else None
    if progress is not None and progress.get("job_id") != job_id:
        raise ValueError("Progress belongs to a different job")
    summary = {"job_id": job_id, "kind": KIND, "state": state, "inputs_verified": True,
               "progress": progress, "checkpoint_verified": False}
    if state != "complete":
        return summary
    result, _ = read(job / "result.json")
    if (result.get("job_id") != job_id or result.get("kind") != KIND
            or result.get("worker") != "cridergpt-dev" or result.get("status") != "complete"
            or not isinstance(result.get("outputs"), dict) or set(result["outputs"]) != set(OUTPUTS)):
        raise ValueError("Invalid completion record")
    (checkpoint, checkpoint_digest), (report, report_digest) = [
        verify_file(job / "outputs" / name, result["outputs"][name]) for name in OUTPUTS
    ]
    device = report.get("device")
    if (report.get("job_id") != job_id or report.get("backend") != BACKEND
            or report.get("profiled_node_providers") != ["DmlExecutionProvider"]
            or report.get("cpu_fallback") is not False or report.get("pass") is not True
            or not isinstance(device, str) or not device.strip()
            or any(result.get("result", {}).get(key) != report[key]
                   for key in ("backend", "device", "cpu_fallback", "pass"))):
        raise ValueError("Result does not report an exclusively DirectML run")
    if (checkpoint.get("format") != start["format"] or type(checkpoint.get("step")) is not int
            or checkpoint["step"] != 1 or checkpoint.get("training_pass") is not True
            or checkpoint.get("source_checkpoint_sha256") != start_digest["sha256"]
            or checkpoint.get("backend") != BACKEND or checkpoint.get("device") != device):
        raise ValueError("Checkpoint metadata mismatch")
    actual = [row[0] for row in matrix(checkpoint["W"], 2, 1)] + matrix(checkpoint["B"], 1, 1)[0]
    error = max(abs(a - b) for a, b in zip(actual, reference))
    if error > 1e-5:
        raise ValueError("Checkpoint differs from independent SGD reference")
    return {**summary, "checkpoint_verified": True, "reported_device": device,
            "reported_backend": BACKEND, "reported_cpu_fallback": False, "max_abs_error": error,
            "outputs": dict(zip(OUTPUTS, (checkpoint_digest, report_digest)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue", type=Path)
    parser.add_argument("job_id")
    args = parser.parse_args()
    try:
        print(json.dumps(inspect_job(args.queue, args.job_id), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, OverflowError, AttributeError) as error:
        print(json.dumps({"error": str(error)}))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
