#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
tex_file="$script_dir/report/lab1_report.tex"
output_dir="$script_dir/output/latex"
pdf_file="$output_dir/lab1_report.pdf"

required_figures=(
  "$script_dir/output/results/figures/results_overview_rgb.png"
  "$script_dir/output/results/figures/intensity_histograms.png"
  "$script_dir/output/results/figures/input_deviation_pairs.png"
)

if ! command -v latexmk >/dev/null 2>&1; then
  echo "Error: latexmk is not installed or is not available in PATH." >&2
  exit 1
fi

if ! command -v xelatex >/dev/null 2>&1; then
  echo "Error: xelatex is not installed or is not available in PATH." >&2
  exit 1
fi

if [[ ! -f "$tex_file" ]]; then
  echo "Error: LaTeX source not found: $tex_file" >&2
  exit 1
fi

for figure in "${required_figures[@]}"; do
  if [[ ! -f "$figure" ]]; then
    echo "Error: required report figure not found: $figure" >&2
    exit 1
  fi
done

mkdir -p "$output_dir"
cd "$script_dir"

echo "Compiling report/lab1_report.tex with XeLaTeX..."
latexmk \
  -g \
  -xelatex \
  -interaction=nonstopmode \
  -halt-on-error \
  -file-line-error \
  -output-directory="$output_dir" \
  "$tex_file"

if [[ ! -s "$pdf_file" ]]; then
  echo "Error: compilation completed without creating a valid PDF." >&2
  exit 1
fi

echo "PDF created successfully: $pdf_file"
