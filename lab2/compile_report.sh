#!/usr/bin/env bash
# Run lab2_workbook.m first so that output/results/ contains every figure.

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
output_dir="$script_dir/output/latex"

mkdir -p "$output_dir"
cd "$script_dir"
latexmk -g -xelatex -interaction=nonstopmode -halt-on-error -file-line-error \
  -output-directory="$output_dir" report/lab2_report.tex
echo "PDF created: $output_dir/lab2_report.pdf"
