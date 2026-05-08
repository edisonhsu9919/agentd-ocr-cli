#!/usr/bin/env bash
# Install agentd-ocr-cli into an /opt/agentd-services/ocr-cli/releases/{version}
# layout with a 'current' symlink and a shared/ directory for service.env, work, cache.
set -euo pipefail

VERSION="${1:-}"
if [ -z "$VERSION" ]; then
  echo "usage: install.sh <version>      # e.g. install.sh 0.2.0" >&2
  exit 2
fi

ROOT="${AGENTD_OCR_CLI_ROOT:-/opt/agentd-services/ocr-cli}"
RELEASE_DIR="$ROOT/releases/$VERSION"
SHARED_DIR="$ROOT/shared"

mkdir -p "$RELEASE_DIR" "$SHARED_DIR/work" "$SHARED_DIR/cache"

REPO_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"

echo "[install] copying source to $RELEASE_DIR ..."
rsync -a --delete \
  --exclude '.git/' \
  --exclude '.venv/' \
  --exclude '__pycache__/' \
  --exclude '.pytest_cache/' \
  --exclude 'tmp/' \
  --exclude 'work/' \
  --exclude 'output*/' \
  "$REPO_DIR/" "$RELEASE_DIR/"

echo "[install] creating .venv ..."
python3 -m venv "$RELEASE_DIR/.venv"
"$RELEASE_DIR/.venv/bin/pip" install --upgrade pip
"$RELEASE_DIR/.venv/bin/pip" install -r "$RELEASE_DIR/requirements.txt"
"$RELEASE_DIR/.venv/bin/pip" install -e "$RELEASE_DIR"

if [ ! -f "$SHARED_DIR/service.env" ]; then
  echo "[install] seeding shared/service.env from example ..."
  cp "$RELEASE_DIR/config/service.env.example" "$SHARED_DIR/service.env"
  echo "[install]   edit $SHARED_DIR/service.env before running smoke_test.sh"
fi

ln -sfn "$SHARED_DIR/service.env" "$RELEASE_DIR/.env"

echo "[install] linking current -> releases/$VERSION ..."
ln -sfn "$RELEASE_DIR" "$ROOT/current"

echo "[install] done. next steps:"
echo "  1. edit $SHARED_DIR/service.env (VLM endpoint, model, mode, work dir)"
echo "  2. bash $RELEASE_DIR/scripts/smoke_test.sh"
echo "  3. update AgentD agentd/cli_registry.json — see agentd/cli_registry.example.json"
echo "  4. systemctl restart agentd-api agentd-worker"
