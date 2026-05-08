#!/usr/bin/env bash
# Minimal smoke test for an installed agentd-ocr-cli release.
set -euo pipefail

ROOT="${AGENTD_OCR_CLI_ROOT:-/opt/agentd-services/ocr-cli}"
CLI="$ROOT/current/bin/ocr-cli"

if [ ! -x "$CLI" ]; then
  echo "[smoke] $CLI not found or not executable" >&2
  exit 1
fi

echo "[smoke] health ..."
"$CLI" health

echo "[smoke] looking for sample PDF ..."
SAMPLE="${OCR_SMOKE_INPUT:-}"
if [ -z "$SAMPLE" ] || [ ! -f "$SAMPLE" ]; then
  echo "[smoke] OCR_SMOKE_INPUT not set or file missing — skipping to-markdown smoke."
  echo "[smoke] to enable: OCR_SMOKE_INPUT=/path/to/sample.pdf bash scripts/smoke_test.sh"
  exit 0
fi

OUT_DIR="$(mktemp -d)"
echo "[smoke] to-markdown $SAMPLE -> $OUT_DIR/out.md ..."
"$CLI" to-markdown --input "$SAMPLE" --output-markdown "$OUT_DIR/out.md" --mode hybrid

echo "[smoke] result:"
ls -la "$OUT_DIR"
head -20 "$OUT_DIR/out.md" || true
echo "[smoke] done. cleanup:"
echo "  rm -rf $OUT_DIR"
