"""Versioned signed messages and portable synthetic training state."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

MAX_MESSAGE = 65536
IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
WORKLOAD = "synthetic-sgd-v1"
OPERATIONS = frozenset({"heartbeat", "checkpoint"})


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def read_message(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_MESSAGE + 1)
    if len(raw) > MAX_MESSAGE:
        raise ValueError("Control message is too large")
    return json.loads(raw)


def identity(value):
    if not isinstance(value,str) or not IDENTIFIER.fullmatch(value):
        raise ValueError("Invalid identifier")
    return value


def openssl(*args, data=None):
    result=subprocess.run(["openssl",*map(str,args)],input=data,capture_output=True,timeout=5)
    if result.returncode:
        raise ValueError("Signature or Ed25519 key validation failed")
    return result.stdout


def identity_key(directory):
    directory=Path(directory)
    directory.mkdir(mode=0o700,parents=True,exist_ok=False)
    private=directory/"device.pem"
    openssl("genpkey","-algorithm","Ed25519","-out",private)
    private.chmod(0o600)
    openssl("pkey","-in",private,"-pubout","-out",directory/"device.pub.pem")


def validate_public(data):
    if len(data)>1024 or b"PRIVATE" in data:
        raise ValueError("An Ed25519 public key is required")
    output=openssl("pkey","-pubin","-text_pub","-noout",data=data)
    if not output.startswith(b"ED25519 Public-Key"):
        raise ValueError("An Ed25519 public key is required")


def sign(private,payload):
    message=canonical(payload)
    if len(message)>MAX_MESSAGE-256:
        raise ValueError("Control message is too large")
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"payload"
        path.write_bytes(message)
        sig=openssl("pkeyutl","-sign","-rawin","-inkey",private,"-in",path)
    return {"payload":payload,"signature":sig.hex()}


def verify(public,envelope):
    if not isinstance(envelope,dict) or set(envelope)!={"payload","signature"}:
        raise ValueError("Malformed signed envelope")
    try:
        signature=bytes.fromhex(envelope["signature"])
    except (TypeError,ValueError) as exc:
        raise ValueError("Malformed signature") from exc
    if len(signature)!=64:
        raise ValueError("Malformed signature")
    data=canonical(envelope["payload"])
    if len(data)>MAX_MESSAGE-256:
        raise ValueError("Control message is too large")
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        (tmp/"public").write_bytes(public)
        (tmp/"payload").write_bytes(data)
        (tmp/"signature").write_bytes(signature)
        openssl("pkeyutl","-verify","-pubin","-rawin","-inkey",tmp/"public",
                "-in",tmp/"payload","-sigfile",tmp/"signature")
    return envelope["payload"]


def packet(device,sequence,kind,body):
    if kind not in OPERATIONS or type(sequence) is not int or not 1<=sequence<=2**62:
        raise ValueError("Unsupported operation or sequence")
    return {"version":1,"device":identity(device),"sequence":sequence,"operation":kind,"body":body}


def validate_state(state):
    keys={"schema","workload","job","step","weights","learning_rate","optimizer","dataset"}
    if not isinstance(state,dict) or set(state)!=keys or state["schema"]!=1 or state["workload"]!=WORKLOAD:
        raise ValueError("Incompatible checkpoint schema")
    identity(state["job"])
    if type(state["step"]) is not int or not 0<=state["step"]<=10000:
        raise ValueError("Invalid checkpoint step")
    if state["optimizer"]!="sgd" or state["dataset"]!="four-fixed-points-v1" or state["learning_rate"]!=0.125:
        raise ValueError("Unknown optimizer or dataset")
    if not isinstance(state["weights"],list) or len(state["weights"])!=2 or any(
        type(x) not in (float,int) or not math.isfinite(x) or abs(x)>1000 for x in state["weights"]
    ):
        raise ValueError("Invalid model parameters")
    return state


def checksum(state):
    return sha256(canonical(state)).hexdigest()


def assignment(lease, steps):
    """Bind a bounded synthetic workload to a controller-issued lease."""
    fields = {"job", "device", "epoch", "lease_until", "restore_step"}
    if not isinstance(lease, dict) or set(lease) != fields:
        raise ValueError("Invalid assignment lease")
    identity(lease["job"])
    identity(lease["device"])
    if (type(steps) is not int or not 1 <= steps <= 100
            or type(lease["epoch"]) is not int or lease["epoch"] < 1
            or type(lease["lease_until"]) is not int or lease["lease_until"] <= 0
            or type(lease["restore_step"]) is not int or not -1 <= lease["restore_step"] <= 10000):
        raise ValueError("Invalid assignment limits")
    return {"version": 1, "operation": "training_assignment", "workload": WORKLOAD,
            "lease": lease, "steps": steps}


def verify_assignment(public_key, envelope):
    payload = verify(public_key, envelope)
    if not isinstance(payload, dict) or payload != assignment(payload.get("lease"), payload.get("steps")):
        raise ValueError("Invalid signed assignment")
    return payload
