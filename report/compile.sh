#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CACHE_DIR="$SCRIPT_DIR/cache"
mkdir -p "$CACHE_DIR"

LATEXMK="$(command -v latexmk || true)"
if [[ -z "$LATEXMK" ]]; then
  echo "latexmk not found. Install TinyTeX or add its bin directory to PATH." >&2
  exit 1
fi

latexmk -pdf -interaction=nonstopmode -halt-on-error \
  -synctex=0 \
  -outdir="$CACHE_DIR" \
  -cd "$SCRIPT_DIR/report.tex"
cp "$CACHE_DIR/report.pdf" "$SCRIPT_DIR/report.pdf"
