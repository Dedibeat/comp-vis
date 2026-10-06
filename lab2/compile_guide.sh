#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source_file="$script_dir/report/lab2_guide.tex"
build_dir="$script_dir/output/latex"
final_dir="$script_dir/output/pdf"
final_file="$final_dir/lab2_exercise_guide.pdf"

for command_name in latexmk xelatex; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "Error: $command_name is required but was not found." >&2
    exit 1
  fi
done

mkdir -p "$build_dir" "$final_dir"
latexmk -g -xelatex -interaction=nonstopmode -halt-on-error -file-line-error \
  -output-directory="$build_dir" "$source_file"
cp "$build_dir/lab2_guide.pdf" "$final_file"
echo "Created $final_file"

