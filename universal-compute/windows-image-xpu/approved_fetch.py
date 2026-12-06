"""Resume a verified artifact over the existing private SFTP connection."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile

from model_cache import verify

SERVER = "cridergpt2026@100.106.17.103"
QUEUE = "/home/cridergpt2026/cridergpt-dev-gpu-queue"


def fetch(remote, destination, size, sha256):
    if (not re.fullmatch(r"/[A-Za-z0-9_./-]+", remote)
            or any(part in {"", ".", ".."} for part in remote.split("/")[1:])
            or remote == QUEUE or remote.startswith(QUEUE + "/")):
        raise ValueError("Choose an exact authorized remote artifact path outside the smoke queue")
    if not 0 < size <= 20_000_000_000 or not re.fullmatch(r"[a-f0-9]{64}", sha256):
        raise ValueError("Expected byte size and SHA-256 are required")
    destination = destination.absolute()
    entry = {"size": size, "sha256": sha256}
    if destination.exists() or destination.is_symlink():
        verify(destination, entry)
        return
    part = destination.with_name(destination.name + ".partial")
    if part.is_symlink() or (part.exists() and not part.is_file()):
        raise ValueError("Invalid partial destination")
    local = part.as_posix()
    if any(c in local for c in ('"', '\n', '\r')):
        raise ValueError("Unsupported destination filename")
    batch = f'reget "{remote}" "{local}"\n'
    if not part.exists() or part.stat().st_size < size:
        openssh = Path(os.environ["SystemRoot"]) / "System32" / "OpenSSH" / "sftp.exe"
        with tempfile.NamedTemporaryFile(mode="w", delete=False, encoding="utf-8") as stream:
            stream.write(batch)
        path = Path(stream.name)
        try:
            subprocess.run([str(openssh), "-b", str(path), "-o", "BatchMode=yes", "-o",
                            "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=8", SERVER],
                           check=True)
        finally:
            path.unlink(missing_ok=True)
    verify(part, entry)
    destination.hardlink_to(part)
    part.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("remote")
    parser.add_argument("destination", type=Path)
    parser.add_argument("size", type=int)
    parser.add_argument("sha256")
    parser.add_argument("--authorization", required=True, help="Approval reference for this exact private artifact")
    args = parser.parse_args()
    if not args.authorization.strip():
        parser.error("An explicit authorization reference is required")
    fetch(args.remote, args.destination, args.size, args.sha256)
