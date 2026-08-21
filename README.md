# AI6124 Assignment 1 - Fuzzy Intelligence (Iris / Bayes)

Quantise the 150-sample Iris dataset into 10 bins per attribute, build the joint
histogram N(C, r_i), and derive P(C, X), P(C), P(r_i | C) and P(C | r_i); then verify
Bayes' formula numerically. The report is generated as a Word document.

## Setup (Python 3.13 + uv)

```powershell
uv sync          # creates .venv and installs all dependencies
```

## Run

```powershell
uv run python scripts/run.py      # regenerates tables, figures and output/report.docx
uv run pytest                     # sanity checks (counts, normalisation, Bayes identity)
```
