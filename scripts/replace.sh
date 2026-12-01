#!/usr/bin/env bash
# Update gsod/, train.py and test.py from a GitHub branch; nothing else.
# Usage: ./scripts/replace.sh [branch]
set -euo pipefail
cd "$(dirname "$0")/.."

BRANCH=${1:-claude/relaxed-cannon-qtduhi}
URL="https://github.com/Happy-chicken/gsod/archive/refs/heads/${BRANCH}.zip"
WORK=$(mktemp -d -p "${HPCWORK:-/tmp}")
trap 'rm -rf "$WORK"' EXIT

curl -fsSL -o "$WORK/gsod.zip" "$URL" || {
  echo "download failed: $URL" >&2
  exit 1
}
unzip -q "$WORK/gsod.zip" -d "$WORK"
SRC=$(find "$WORK" -mindepth 1 -maxdepth 1 -type d)

rsync -a --delete "$SRC/gsod/" ./gsod/
cp "$SRC/train.py" "$SRC/test.py" ./

echo "updated gsod, train.py, test.py from $BRANCH"
