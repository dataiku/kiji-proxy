"""Stage only the pinned FP32 runtime files in a fresh private directory."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

REVISION = "4d31f3e7ad38c517245cf64f78f9cf6f950de99c"
PIN = "c520e4a18c5cb443fc183ce090b75795d477158914f904c51f22d7c5a3866ca6"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", help="Authorized Hugging Face model repository")
    source.add_argument("--snapshot", type=Path, help="Local model package root")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    dest = args.destination.resolve()
    if dest.exists():
        parser.error("Choose a new destination")
    root = args.snapshot
    if args.repo:
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(
            args.repo, revision=REVISION, token=True,
            allow_patterns=["artifact-manifest.json", "onnx/*"], max_workers=4,
        ))
    manifest = json.loads((root / "artifact-manifest.json").read_bytes())
    files = {k[5:]: v["sha256"] for k, v in manifest.items() if k.startswith("onnx/")}
    data = json.dumps(files, sort_keys=True).encode()
    if hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError("Unexpected ONNX inventory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "model"
        stage.mkdir(mode=0o700)
        for name, expected in files.items():
            shutil.copyfile(root / "onnx" / name, stage / name)
            with (stage / name).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch for {name}")
        (stage / "candidate.json").write_bytes(data)
        stage.rename(dest)
    print(f"Verified {len(files)} runtime files at {dest}")


if __name__ == "__main__":
    main()
