#!/usr/bin/env bash
# Download the RoMA SAPIEN verifiable environment suite (roma-envs) from Hugging Face,
# verify SHA-256 checksums, and safely unpack its 3D mesh/URDF/texture archives.
#
# Usage:
#   bash examples/envs/sapien/download_envs.sh [REPO_DIR] [ASSETS_DIR]
set -euo pipefail

REPO_ID=${HF_REPO_ID:-h-siyuan/roma-envs}
REVISION=${HF_REVISION:-main}
REPO_DIR=${1:-./data/roma-envs}
ASSETS_DIR=${2:-$REPO_DIR/assets_unpacked}
PYTHON=${PYTHON:-python3}

mkdir -p "$REPO_DIR" "$ASSETS_DIR"

if command -v hf >/dev/null 2>&1; then
  hf download "$REPO_ID" --repo-type dataset --revision "$REVISION" --local-dir "$REPO_DIR"
elif command -v huggingface-cli >/dev/null 2>&1; then
  huggingface-cli download "$REPO_ID" --repo-type dataset --revision "$REVISION" --local-dir "$REPO_DIR"
else
  "$PYTHON" -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], repo_type="dataset", revision=sys.argv[2], local_dir=sys.argv[3])' "$REPO_ID" "$REVISION" "$REPO_DIR"
fi

if [ -f "$REPO_DIR/checksums.sha256" ]; then
  echo "Verifying SHA-256 checksums ..."
  if command -v sha256sum >/dev/null 2>&1; then
    (cd "$REPO_DIR" && sha256sum -c checksums.sha256)
  elif command -v shasum >/dev/null 2>&1; then
    (cd "$REPO_DIR" && shasum -a 256 -c checksums.sha256)
  else
    "$PYTHON" - "$REPO_DIR" <<'PY'
import hashlib, sys
from pathlib import Path

root = Path(sys.argv[1])
for line in (root / "checksums.sha256").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    expected, rel = line.split(None, 1)
    p = root / rel.strip().lstrip("*")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise SystemExit(f"Checksum mismatch for {rel.strip()}: got {h.hexdigest()}, expected {expected}")
print("All SHA-256 checksums verified.")
PY
  fi
fi

echo "Unpacking 3D assets safely into $ASSETS_DIR ..."
"$PYTHON" - "$REPO_DIR" "$ASSETS_DIR" <<'PY'
import os, shutil, sys, tarfile
from pathlib import Path

repo_dir = Path(sys.argv[1]).resolve()
assets_dir = Path(sys.argv[2]).resolve()
archives = sorted((repo_dir / "assets").glob("*.tar.gz"))
if not archives:
    raise SystemExit(f"ERROR: no asset archives found under {repo_dir / 'assets'}/*.tar.gz")

for archive in archives:
    print(f"  -> {archive.name}", flush=True)
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk() or member.isdev():
                raise SystemExit(f"Refusing unsafe link/device member {member.name!r} in {archive.name}")
            norm = member.name[2:] if member.name.startswith("./") else member.name
            if member.isdir() and norm in ("", "."):
                continue
            if norm in ("", ".") or norm.startswith("/") or ".." in Path(norm).parts:
                raise SystemExit(f"Refusing unsafe path {member.name!r} in {archive.name}")
            dest = (assets_dir / norm).resolve()
            try:
                dest.relative_to(assets_dir)
            except ValueError as exc:
                raise SystemExit(f"Tar member escapes destination: {member.name!r}") from exc
            if member.isdir():
                dest.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                dest.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    continue
                tmp = dest.parent / f".{dest.name}.{os.getpid()}.tmp"
                with tmp.open("wb") as out:
                    shutil.copyfileobj(src, out)
                os.replace(tmp, dest)
print(f"Done. Dataset: {repo_dir} | Unpacked {len(archives)} archives into: {assets_dir}")
PY
