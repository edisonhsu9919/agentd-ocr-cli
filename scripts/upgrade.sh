#!/usr/bin/env bash
# Switch the 'current' symlink from one already-installed release to another.
# Run scripts/install.sh first to materialize the target release.
set -euo pipefail

VERSION="${1:-}"
if [ -z "$VERSION" ]; then
  echo "usage: upgrade.sh <version>" >&2
  exit 2
fi

ROOT="${AGENTD_OCR_CLI_ROOT:-/opt/agentd-services/ocr-cli}"
TARGET="$ROOT/releases/$VERSION"

if [ ! -d "$TARGET" ]; then
  echo "[upgrade] $TARGET does not exist. Run install.sh $VERSION first." >&2
  exit 1
fi

PREV="$(readlink -f "$ROOT/current" 2>/dev/null || true)"
echo "[upgrade] previous current = $PREV"
echo "[upgrade] new current      = $TARGET"

ln -sfn "$TARGET" "$ROOT/current"

echo "[upgrade] symlink switched. restart consumers:"
echo "  sudo systemctl restart agentd-api agentd-worker"
echo
echo "[upgrade] rollback if needed:"
echo "  bash $0 <previous-version>"
