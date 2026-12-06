"""Exercise the staging audit without submitting jobs or contacting a worker."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from workers.staging import BACKEND, INPUTS, KIND, OUTPUTS, inspect_job

JOB = "3b10ea78-ef6d-40c1-99cc-2940fc552c6b"


def write(path, value):
    data = json.dumps(value).encode()
    path.write_bytes(data)
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


class StagingTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.job = self.root / "jobs" / JOB
        for path in ("inputs", "outputs"):
            (self.job / path).mkdir(parents=True)
        for state in ("pending", "processing", "complete", "failed"):
            (self.root / state).mkdir()
        dataset = {"format": "cridergpt.gpu-train-smoke-dataset.v1",
                   "X": [[1, 2], [2, -1], [.5, 3], [-2, 1]], "T": [[5], [1], [7], [-3]]}
        start = {"format": "cridergpt.gpu-train-smoke.v1",
                 "step": 0, "W": [[1.25], [-.75]], "B": [[.5]]}
        inputs = [{"name": name, **write(self.job / "inputs" / name, value)}
                  for name, value in zip(INPUTS, (dataset, start))]
        self.manifest = {"id": JOB, "kind": KIND, "expected_backend": BACKEND,
                         "inputs": inputs, "outputs": [{"name": name} for name in OUTPUTS]}
        self.marker = self.root / "processing" / f"{JOB}.job.json"
        write(self.marker, self.manifest)
        self.checkpoint = {"format": start["format"], "step": 1,
                           "W": [[1.440625], [1.06875]], "B": [[.99375]],
                           "backend": BACKEND, "device": "Arc B570",
                           "source_checkpoint_sha256": inputs[1]["sha256"], "training_pass": True}
        self.report = {"job_id": JOB, "backend": BACKEND, "device": "Arc B570",
                       "profiled_node_providers": ["DmlExecutionProvider"], "cpu_fallback": False, "pass": True}

    def complete(self):
        outputs = {name: write(self.job / "outputs" / name, value)
                   for name, value in zip(OUTPUTS, (self.checkpoint, self.report))}
        write(self.job / "result.json", {"job_id": JOB, "kind": KIND, "worker": "cridergpt-dev",
                                         "status": "complete", "outputs": outputs, "result": self.report})
        self.marker.rename(self.root / "complete" / self.marker.name)

    def test_processing_is_not_gpu_evidence(self):
        current = inspect_job(self.root, JOB)
        self.assertEqual(current["state"], "processing")
        self.assertTrue(current["inputs_verified"])
        self.assertFalse(current["checkpoint_verified"])

    def test_complete_verifies_reference(self):
        self.complete()
        result = inspect_job(self.root, JOB)
        self.assertTrue(result["checkpoint_verified"])
        self.assertLess(result["max_abs_error"], 1e-8)

    def test_modified_checkpoint_bytes_are_rejected(self):
        self.complete()
        with (self.job / "outputs" / OUTPUTS[0]).open("ab") as stream:
            stream.write(b" ")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            inspect_job(self.root, JOB)

    def test_wrong_update_with_valid_hash_is_rejected(self):
        self.checkpoint["B"] = [[.5]]
        self.complete()
        with self.assertRaisesRegex(ValueError, "SGD reference"):
            inspect_job(self.root, JOB)

    def test_cpu_fallback_is_rejected(self):
        self.report["cpu_fallback"] = True
        self.complete()
        with self.assertRaisesRegex(ValueError, "DirectML"):
            inspect_job(self.root, JOB)

    def test_partial_output_is_rejected(self):
        self.complete()
        path = self.job / "outputs" / OUTPUTS[0]
        path.rename(path.with_suffix(".json.partial"))
        with self.assertRaises(FileNotFoundError):
            inspect_job(self.root, JOB)

    def test_unsupported_job_is_rejected(self):
        self.manifest["kind"] = "model-finetune"
        write(self.marker, self.manifest)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            inspect_job(self.root, JOB)
