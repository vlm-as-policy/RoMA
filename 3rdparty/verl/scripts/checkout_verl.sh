#!/usr/bin/env bash
# Prepare or verify the patched veRL v0.8.0 checkout at 3rdparty/verl/src (git-ignored).
#   bash 3rdparty/verl/scripts/checkout_verl.sh          # clone/reset to UPSTREAM and apply patches/
#   bash 3rdparty/verl/scripts/checkout_verl.sh --check  # verify existing checkout matches UPSTREAM + patches/
set -euo pipefail

PROJECT_DIR=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=../UPSTREAM
source "$PROJECT_DIR/UPSTREAM"

PATCHES_DIR="$PROJECT_DIR/patches"
CHECKOUT_DIR="${VERL_CHECKOUT_DIR:-$PROJECT_DIR/src}"
MODE="${1:-}"

if [ -n "$MODE" ] && [ "$MODE" != "--check" ]; then
  echo "Usage: $0 [--check]" >&2
  exit 2
fi

PATCHES=()
while IFS= read -r p; do
  [ -n "$p" ] && PATCHES+=("$p")
done < <(find "$PATCHES_DIR" -maxdepth 1 -name '*.patch' -type f | sort)

if [ "${#PATCHES[@]}" -eq 0 ]; then
  echo "No patches found under $PATCHES_DIR" >&2
  exit 1
fi

sha256_stdin() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 | awk '{print $1}'
  else
    python3 -c 'import hashlib, sys; print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())'
  fi
}

patch_fingerprint() {
  {
    echo "commit=$VERL_COMMIT"
    for p in "${PATCHES[@]}"; do
      basename "$p"
      cat "$p"
    done
  } | sha256_stdin
}

EXPECTED_SHA=$(patch_fingerprint)
STAMP_FILE="$CHECKOUT_DIR/.roma_verl_patch_sha"

if [ "$MODE" = "--check" ]; then
  if [ ! -d "$CHECKOUT_DIR/.git" ]; then
    echo "Missing patched veRL checkout at $CHECKOUT_DIR; run: bash 3rdparty/verl/scripts/checkout_verl.sh" >&2
    exit 1
  fi
  HEAD_COMMIT=$(git -C "$CHECKOUT_DIR" rev-parse HEAD)
  if [ "$HEAD_COMMIT" != "$VERL_COMMIT" ]; then
    echo "veRL checkout HEAD ($HEAD_COMMIT) != expected $VERL_COMMIT" >&2
    exit 1
  fi
  if [ ! -f "$STAMP_FILE" ] || [ "$(cat "$STAMP_FILE")" != "$EXPECTED_SHA" ]; then
    echo "veRL checkout patches do not match $PATCHES_DIR; re-run: bash 3rdparty/verl/scripts/checkout_verl.sh" >&2
    exit 1
  fi
  echo "veRL checkout OK ($VERL_TAG @ ${VERL_COMMIT:0:12}, ${#PATCHES[@]} patches)"
  exit 0
fi

if [ ! -d "$CHECKOUT_DIR/.git" ]; then
  rm -rf "$CHECKOUT_DIR"
  git clone --branch "$VERL_TAG" --depth 1 "$VERL_URL" "$CHECKOUT_DIR"
fi

HEAD_COMMIT=$(git -C "$CHECKOUT_DIR" rev-parse HEAD)
if [ "$HEAD_COMMIT" != "$VERL_COMMIT" ]; then
  git -C "$CHECKOUT_DIR" fetch --depth 1 origin "$VERL_COMMIT"
  git -C "$CHECKOUT_DIR" checkout --detach "$VERL_COMMIT"
fi

git -C "$CHECKOUT_DIR" reset --hard "$VERL_COMMIT"
git -C "$CHECKOUT_DIR" clean -fdx

for p in "${PATCHES[@]}"; do
  git -C "$CHECKOUT_DIR" apply --check "$p"
  git -C "$CHECKOUT_DIR" apply "$p"
done

printf '%s\n' "$EXPECTED_SHA" > "$STAMP_FILE"
echo "Prepared patched veRL checkout at $CHECKOUT_DIR ($VERL_TAG @ ${VERL_COMMIT:0:12}, ${#PATCHES[@]} patches)"
