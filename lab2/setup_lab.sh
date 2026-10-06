#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
download_dir="$script_dir/tmp/downloads"
selected_dir="$script_dir/input/selected"

mkdir -p "$download_dir" "$selected_dir" "$script_dir/output/results" \
  "$script_dir/output/pdf" "$script_dir/output/latex"

for command_name in curl unzip python3 octave-cli; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "Error: $command_name is required but was not found." >&2
    exit 1
  fi
done

if ! python3 -c 'import PIL' >/dev/null 2>&1; then
  echo "Error: Python Pillow is required to prepare Octave-compatible PNG inputs." >&2
  echo "Install it with: python3 -m pip install Pillow" >&2
  exit 1
fi

download_and_extract() {
  local chapter="$1"
  local archive="DIP3E_CH${chapter}_Original_Images.zip"
  local destination="$script_dir/input/dip3e/ch${chapter}"
  local url="https://imageprocessingplace.com/downloads_V3/dip3e_downloads/dip3e_book_images/$archive"

  if find "$destination" -type f -name '*.tif' -print -quit 2>/dev/null | grep -q .; then
    echo "Chapter $chapter images: already present"
    return
  fi

  mkdir -p "$destination"
  if [[ ! -s "$download_dir/$archive" ]]; then
    echo "Downloading $archive ..."
    curl -L --fail --retry 3 --output "$download_dir/$archive" "$url"
  fi
  echo "Extracting $archive ..."
  unzip -q -o "$download_dir/$archive" -d "$destination"
}

for chapter in 02 03 04; do
  download_and_extract "$chapter"
done

python3 "$script_dir/tools/prepare_inputs.py" "$script_dir"

for number in $(seq -w 1 15); do
  mkdir -p "$script_dir/output/results/ex$number"
done

echo "Clean PNG inputs created in input/selected."
echo "Run: octave-cli --quiet --eval \"verify_environment\""
