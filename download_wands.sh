#!/usr/bin/env bash
# Download the public WANDS dataset (Wayfair Annotation for Search) into ./wands_data/.
# Source: https://github.com/wayfair/WANDS  (MIT license)
set -euo pipefail

DEST="$(dirname "$0")/wands_data"
mkdir -p "$DEST"

BASE="https://raw.githubusercontent.com/wayfair/WANDS/main/dataset"
for f in product.csv query.csv label.csv; do
  if [[ ! -f "$DEST/$f" ]]; then
    echo "Downloading $f..."
    curl -sL "$BASE/$f" -o "$DEST/$f"
  else
    echo "$f already present, skipping."
  fi
done

ls -la "$DEST"
echo "Done. WANDS data is in $DEST/"
