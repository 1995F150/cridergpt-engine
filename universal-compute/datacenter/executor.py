"""Trusted local execution bridge; no remote shell or automatic publication."""
from plugins import Request
from policy import may_dispatch

def execute(claim, manifest, plugins, resources, approve_manifest):
    if not may_dispatch(resources):
        raise PermissionError("Resource admission denied")
    spec=claim["spec"]
    # Callback must independently validate immutable manifest bytes, provenance,
    # dataset approval and backend capability. Never trust worker-supplied flags.
    if approve_manifest(spec["manifest_sha256"],manifest) is not True:
        raise PermissionError("Manifest not approved")
    if manifest["backend"]!=spec["backend"]:
        raise ValueError("Backend mismatch")
    kind=spec["kind"]
    method=manifest["method"]
    if kind=="evaluate" and method!="evaluate":
        raise ValueError("Evaluation method required")
    if kind=="download":
        raise NotImplementedError("Approved intake adapter not installed")
    if kind not in {"train","evaluate"} or (kind=="train" and method=="evaluate"):
        raise ValueError("Unsupported execution kind")
    result=plugins.run(Request(method,manifest["model_id"],spec["manifest_sha256"],spec["backend"]))
    return {"status":"reported","result":dict(result)}
