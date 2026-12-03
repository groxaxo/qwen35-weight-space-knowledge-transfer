#!/usr/bin/env sh
# Build the manuscript locally. This does not submit or publish it.
set -eu

paper_directory=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$paper_directory"

if command -v tectonic >/dev/null 2>&1; then
    tectonic -X compile main.tex --keep-logs --keep-intermediates
elif command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    bibtex main
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
else
    printf '%s\n' 'Install Tectonic, or a TeX distribution providing pdflatex and bibtex.' >&2
    exit 1
fi

test -s main.pdf
test -s main.bbl
cp main.pdf v5_paper.pdf
printf '%s\n' 'Built v5_paper.pdf and main.bbl. Inspect the PDF, then run python package_arxiv.py.'
