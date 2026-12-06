"""Download or validate the public, pinned CriderGPT base model."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

MANIFEST = Path(__file__).with_name("base-manifest.json")


def verify(path, entry):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != entry["size"]:
        raise ValueError(f"Missing or wrong-sized file: {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")


def cache(root, download=False):
    spec = json.loads(MANIFEST.read_text())
    for name, entry in spec["files"].items():
        target = root / name
        if target.exists() or target.is_symlink() or not download:
            verify(target, entry)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        if partial.is_symlink() or (partial.exists() and not partial.is_file()):
            raise ValueError(f"Invalid staged file: {partial}")
        if not partial.exists() or partial.stat().st_size < entry["size"]:
            url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{name}"
            subprocess.run(["curl.exe", "--fail", "--location", "--proto", "=https",
                            "--proto-redir", "=https", "--retry", "3", "--connect-timeout", "20",
                            "--max-filesize", str(entry["size"]), "--continue-at", "-",
                            "--output", str(partial), url], check=True)
        verify(partial, entry)
        target.hardlink_to(partial)
        partial.unlink()
        print(f"Verified {name}", flush=True)
    return spec["revision"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    print(cache(args.cache, args.download))
