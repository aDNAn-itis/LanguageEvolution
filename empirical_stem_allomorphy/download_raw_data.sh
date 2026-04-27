#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${SCRIPT_DIR}"
MANIFEST_PATH="${REPO_ROOT}/raw_sources.tsv"
RAW_ROOT="${REPO_ROOT}/data/raw"

usage() {
  cat <<'EOF'
Usage:
  ./download_raw_data.sh [--language <name>]... [--overwrite] [--manifest <path>]

Options:
  --language <name>   Only download selected language(s). Repeatable.
  --overwrite         Replace existing data/raw/<language> directories.
  --manifest <path>   Override source manifest (default: raw_sources.tsv).
  --help              Show this message.
EOF
}

declare -a FILTER_LANGS=()
OVERWRITE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --language)
      [[ $# -ge 2 ]] || { echo "Missing value for --language" >&2; exit 2; }
      FILTER_LANGS+=("$2")
      shift 2
      ;;
    --overwrite)
      OVERWRITE=1
      shift
      ;;
    --manifest)
      [[ $# -ge 2 ]] || { echo "Missing value for --manifest" >&2; exit 2; }
      MANIFEST_PATH="$2"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "${MANIFEST_PATH}" ]]; then
  echo "Manifest not found: ${MANIFEST_PATH}" >&2
  exit 1
fi

mkdir -p "${RAW_ROOT}"

lang_selected() {
  local lang="$1"
  if [[ ${#FILTER_LANGS[@]} -eq 0 ]]; then
    return 0
  fi
  local item
  for item in "${FILTER_LANGS[@]}"; do
    if [[ "${item}" == "${lang}" ]]; then
      return 0
    fi
  done
  return 1
}

find_paralex_root() {
  local search_root="$1"
  python3 - <<'PY' "${search_root}"
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
required = {"forms", "cells", "lexemes"}

for package_path in sorted(root.rglob("*package.json")):
    try:
        payload = json.loads(package_path.read_text(encoding="utf-8"))
    except Exception:
        continue
    resources = payload.get("resources")
    if not isinstance(resources, list):
        continue
    resource_map = {}
    for resource in resources:
        if not isinstance(resource, dict):
            continue
        name = str(resource.get("name") or "").strip()
        rel = str(resource.get("path") or "").strip()
        if name and rel:
            resource_map[name] = rel
    if not required.issubset(resource_map):
        continue
    package_dir = package_path.parent
    ok = True
    for name in required:
        if not (package_dir / resource_map[name]).exists():
            ok = False
            break
    if ok:
        print(str(package_dir))
        break
PY
}

download_zenodo_archive() {
  local record_id="$1"
  local out_zip="$2"
  python3 - <<'PY' "${record_id}" "${out_zip}"
import json
import sys
import urllib.request
from pathlib import Path

record_id = sys.argv[1]
out_zip = Path(sys.argv[2]).resolve()
api_url = f"https://zenodo.org/api/records/{record_id}"
with urllib.request.urlopen(api_url, timeout=60) as response:
    payload = json.loads(response.read().decode("utf-8"))

files = payload.get("files") or []
if not files:
    raise RuntimeError(f"No files found for Zenodo record {record_id}")

def link_for(entry):
    links = entry.get("links") or {}
    return links.get("self") or links.get("download")

zip_entry = None
for entry in files:
    key = str(entry.get("key") or "").lower()
    if key.endswith(".zip"):
        zip_entry = entry
        break
if zip_entry is None:
    zip_entry = files[0]

url = link_for(zip_entry)
if not url:
    raise RuntimeError(f"Unable to locate a downloadable file URL for Zenodo record {record_id}")

with urllib.request.urlopen(url, timeout=120) as response:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    out_zip.write_bytes(response.read())
PY
}

echo "Using manifest: ${MANIFEST_PATH}"
echo "Raw data root: ${RAW_ROOT}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

while IFS=$'\t' read -r language source_type source_ref note; do
  [[ -n "${language}" ]] || continue
  [[ "${language}" =~ ^# ]] && continue
  if ! lang_selected "${language}"; then
    continue
  fi

  language="$(echo "${language}" | tr '[:upper:]' '[:lower:]')"
  source_type="$(echo "${source_type}" | tr '[:upper:]' '[:lower:]')"
  target_dir="${RAW_ROOT}/${language}"

  echo ""
  echo "== ${language} =="

  if [[ -d "${target_dir}" ]] && [[ "$(ls -A "${target_dir}" 2>/dev/null || true)" != "" ]] && [[ ${OVERWRITE} -ne 1 ]]; then
    echo "Skipping ${language}: ${target_dir} already exists (use --overwrite to replace)."
    continue
  fi

  case "${source_type}" in
    zenodo)
      if [[ -z "${source_ref}" ]]; then
        echo "Skipping ${language}: missing Zenodo record ID in manifest."
        continue
      fi
      archive_path="${TMP_DIR}/${language}.zip"
      extract_dir="${TMP_DIR}/${language}_extract"
      mkdir -p "${extract_dir}"
      echo "Downloading Zenodo record ${source_ref}..."
      download_zenodo_archive "${source_ref}" "${archive_path}"
      echo "Extracting archive..."
      unzip -q "${archive_path}" -d "${extract_dir}"
      package_root="$(find_paralex_root "${extract_dir}")"
      if [[ -z "${package_root}" ]]; then
        echo "Failed: could not find a valid Paralex package in archive for ${language}." >&2
        exit 1
      fi
      ;;
    git)
      if [[ -z "${source_ref}" ]]; then
        echo "Skipping ${language}: missing Git URL in manifest."
        continue
      fi
      extract_dir="${TMP_DIR}/${language}_git"
      echo "Cloning ${source_ref}..."
      git clone --depth 1 "${source_ref}" "${extract_dir}"
      package_root="$(find_paralex_root "${extract_dir}")"
      if [[ -z "${package_root}" ]]; then
        echo "Failed: cloned repository does not contain a valid Paralex package for ${language}." >&2
        exit 1
      fi
      ;;
    manual|"")
      echo "Skipping ${language}: source not configured in manifest."
      if [[ -n "${note}" ]]; then
        echo "  Note: ${note}"
      fi
      continue
      ;;
    *)
      echo "Skipping ${language}: unsupported source_type '${source_type}' in manifest."
      continue
      ;;
  esac

  if [[ -d "${target_dir}" ]]; then
    rm -rf "${target_dir}"
  fi
  mkdir -p "${target_dir}"
  cp -R "${package_root}/." "${target_dir}/"
  echo "Wrote ${language} dataset to ${target_dir}"
done < "${MANIFEST_PATH}"

echo ""
echo "Done."
