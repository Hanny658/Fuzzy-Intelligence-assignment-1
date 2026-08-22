# AI6124 Assignment 1 — Iris joint histograms & Bayes' formula

Quantise the 150-sample Iris data set into 10 equal-width bins per attribute (SW, SL, PW, PL),
build the joint histogram N(C, rᵢ), derive P(C, X), P(C), P(rᵢ | C) and P(C | rᵢ), and verify
Bayes' formula numerically. The report is produced **both as LaTeX/PDF and as a Word document**
from the same computed tables, so the two never disagree.

## Setup (Python 3.13 + uv)

```powershell
uv sync            # creates .venv and installs numpy / pandas / matplotlib / python-docx / pytest
```

## Build everything

```powershell
uv run python scripts/run.py           # tables + figures + LaTeX fragments + PDF (latexmk) + DOCX
uv run python scripts/run.py --no-pdf  # skip latexmk
uv run python scripts/run.py --no-docx # skip the Word document
uv run pytest                          # 14 sanity checks (counts, normalisation, edge rule, Bayes identity)
```

Outputs:

| Path | Content |
|---|---|
| `report/report.tex` | hand-written report body; `\input`s the generated fragments |
| `report/generated/*.tex` | all tables / worked example / macros, generated |
| `report/figures/` | histogram figures (PDF for LaTeX, PNG for Word) |
| `report/report.pdf`, `output/report.pdf` | compiled report |
| `output/report.docx` | Word version of the same report |
| `output/tables/*.csv` | every table as CSV for quick checking |

Before submitting, fill in `\studentname` / `\matric` at the top of `report/report.tex`;
the Word builder reads the same two macros from there, so they only need to be set once.
The prose of the report lives in `report/report.tex` (LaTeX) and `src/iris_bayes/docx_report.py`
(Word) — when you edit the wording in one, mirror it in the other; all numbers, tables and
figures are generated and never need manual edits.

## Code layout

```
src/iris_bayes/
  data.py           load dataset.txt (labels follow the file header verbatim)
  binning.py        10 equal-width bins, [lo, hi) with closed last bin, edges rounded to 6 dp
  probabilities.py  N(C,r_i) -> P(C,X), P(C), P(r_i|C), P(r_i), P(C|r_i), Bayes comparison
  tables.py         renderer-independent table model (shared by LaTeX and Word)
  plots.py          grouped-bar joint histograms
  latex.py          LaTeX fragments
  docx_report.py    Word document
scripts/run.py      one-shot driver
tests/              pytest suite
```

## Conventions worth knowing

* **Bin rule.** Edges `e_k = min + k·w`, bins `r_i = [e_{i-1}, e_i)` for i < 10 and `r_10 = [e_9, e_10]`
  (numpy.histogram convention). Three interior edges coincide with data values (SW 6.1, SL 3.2,
  PL 1.3); these go to the *upper* bin. Edges are rounded to 6 decimals so this is deterministic.
* **Labels.** Attribute and class names follow the header of `dataset.txt` exactly (SW, SL, PW, PL;
  1 = Setosa, 2 = Virginica, 3 = Versicolor) even though the values are in canonical Fisher order —
  the report footnotes this; it does not change any number.
* **Empty bin.** PW bin r₃ contains no sample, so P(C | r₃) is undefined there (shown as "—").
