#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$ROOT_DIR/data"
UNIMORPH_DIR="$DATA_DIR/unimorph"
WIKIPRON_DIR="$DATA_DIR/wikipron"
LEFFI_DIR="$DATA_DIR/LeFFI"

mkdir -p "$UNIMORPH_DIR" "$WIKIPRON_DIR" "$LEFFI_DIR"

echo "Downloading UniMorph (ita) …"
curl -L "https://raw.githubusercontent.com/unimorph/ita/refs/heads/master/ita" \
  -o "$UNIMORPH_DIR/ita.txt"

echo "Downloading WikiPron (ita_latn_broad) …"
curl -L "https://raw.githubusercontent.com/CUNY-CL/wikipron/refs/heads/master/data/scrape/tsv/ita_latn_broad.tsv" \
  -o "$WIKIPRON_DIR/ita_latn_broad.tsv"

echo "Downloading LeFFI forms …"
curl -L "https://raw.githubusercontent.com/matteo-pellegrini/LeFFI/refs/heads/main/LeFFI_forms.csv" \
  -o "$LEFFI_DIR/LeFFI_forms.csv"

echo "Downloading LeFFI cells …"
curl -L "https://raw.githubusercontent.com/matteo-pellegrini/LeFFI/refs/heads/main/LeFFI_cells.csv" \
  -o "$LEFFI_DIR/LeFFI_cells.csv"

echo "Downloading LeFFI lexemes …"
curl -L "https://raw.githubusercontent.com/matteo-pellegrini/LeFFI/refs/heads/main/LeFFI_lexemes.csv" \
  -o "$LEFFI_DIR/LeFFI_lexemes.csv" 

echo "Downloading LeFFI sounds …"
curl -L "https://raw.githubusercontent.com/matteo-pellegrini/LeFFI/refs/heads/main/LeFFI_sounds.csv" \
  -o "$LEFFI_DIR/LeFFI_sounds.csv" 


echo "Done."
