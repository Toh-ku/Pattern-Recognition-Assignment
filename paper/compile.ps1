# Compile IEEE Journal LaTeX paper using XeLaTeX + BibTeX
# Usage: .\compile.ps1

$ErrorActionPreference = "Stop"

xelatex --enable-installer -interaction=nonstopmode main.tex
bibtex main
xelatex --enable-installer -interaction=nonstopmode main.tex
xelatex --enable-installer -interaction=nonstopmode main.tex

Write-Host "Build complete: main.pdf" -ForegroundColor Green
