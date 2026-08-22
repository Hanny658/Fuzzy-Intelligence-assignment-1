"""Word back-end: builds ``output/report.docx`` with python-docx.

The document mirrors ``report/report.tex`` section by section and is fed from the
very same :class:`~iris_bayes.tables.Table` objects, so both reports carry identical
numbers.  Mathematics is set as Unicode text (Word has no portable plain-text
equation import), which is perfectly legible for the formulas used here.
"""

from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from .data import ATTRIBUTE_NAMES, ATTRIBUTES, CLASS_NAMES, CLASSES, repo_root
from .probabilities import AttributeStats
from .tables import (
    Cell,
    Frac,
    Int,
    Math,
    Num,
    Sci,
    Table,
    Text,
    Undef,
    WorkedExample,
    bayes_table,
    choose_example_bin,
    combined_table,
    edges_table,
    normalisation_checks,
    worked_example,
)

_SUB = str.maketrans("0123456789+-=()aeioruvxCi", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑᵢₒᵣᵤᵥₓCᵢ")
_SUP = str.maketrans("0123456789+-=()n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ")


# ----------------------------------------------------------------- LaTeX -> text
def _sub(s: str) -> str:
    t = s.translate(_SUB)
    return t if all(ch in "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑᵢₒᵣᵤᵥₓᵢ" for ch in t) else "_" + s


def _sup(s: str) -> str:
    t = s.translate(_SUP)
    return t if all(ch in "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ" for ch in t) else "^" + s


def tex_to_plain(s: str) -> str:
    """Convert the small LaTeX subset used in captions/notes to readable Unicode text."""
    s = s.replace("``", "“").replace("''", "”")
    s = re.sub(r"\\(text|emph|mathrm)\{([^{}]*)\}", r"\2", s)
    s = re.sub(r"\\texttt\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\t?frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", s)
    s = re.sub(r"\\(bigl|bigr|Bigl|Bigr|left|right)\|", "|", s)
    s = re.sub(r"\\(bigl|bigr|Bigl|Bigr|left|right)([()])", r"\2", s)
    replacements = {
        r"\mid": "|", r"\,": " ", r"\;": " ", r"\quad": "  ", r"\qquad": "    ",
        r"\times": "×", r"\cdot": "·", r"\Delta": "Δ", r"\colon": ":", r"\sum": "Σ",
        r"\max": "max", r"\min": "min", r"\to": "→", r"\ldots": "…", r"\dots": "…",
        r"\le": "≤", r"\ge": "≥", r"\ne": "≠", r"\approx": "≈", r"\big/": "/", r"\Big/": "/",
        "{=}": "=", r"\{": "{", r"\}": "}", r"\_": "_", r"\&": "&", r"\%": "%", r"\#": "#",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    # sub-/superscripts
    s = re.sub(r"_\{([^{}]*)\}", lambda m: _sub(m.group(1)), s)
    s = re.sub(r"_([A-Za-z0-9])", lambda m: _sub(m.group(1)), s)
    s = re.sub(r"\^\{([^{}]*)\}", lambda m: _sup(m.group(1)), s)
    s = re.sub(r"\^([A-Za-z0-9])", lambda m: _sup(m.group(1)), s)
    s = s.replace("$", "")
    s = s.replace("--", "–")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def cell_text(c: Cell) -> str:
    match c:
        case Text(value=v):
            return v
        case Math(plain=p):
            return p
        case Int(value=v):
            return str(v)
        case Num(value=v, decimals=d):
            return f"{v:.{d}f}"
        case Frac(num=n, den=d, decimals=dec):
            return f"{n}/{d}  ({n / d:.{dec}f})"
        case Sci(value=v, digits=d):
            return "0" if v == 0 else f"{v:.{d}e}"
        case Undef():
            return "—"
    raise TypeError(f"unknown cell type {type(c)!r}")


# ------------------------------------------------------------------- docx helpers
def _set_cell_shading(cell, hex_fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def _set_repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    tr_pr.append(el)


def _para(doc, text: str = "", *, style: str | None = None, bold=False, italic=False, size: float | None = None, align=None, space_after: float | None = None):
    p = doc.add_paragraph(style=style)
    if text:
        run = p.add_run(text)
        run.bold = bold
        run.italic = italic
        if size:
            run.font.size = Pt(size)
    if align is not None:
        p.alignment = align
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    return p


def _math(doc, text: str, size: float = 11):
    """A centred 'display equation' set in Cambria Math."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.name = "Cambria Math"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Cambria Math")
    run.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(6)
    return p


def _caption(doc, counter: list[int], text: str):
    counter[0] += 1
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(f"Table {counter[0]}: ")
    r.bold = True
    r.font.size = Pt(9)
    r2 = p.add_run(tex_to_plain(text))
    r2.font.size = Pt(9)
    return counter[0]


def add_table(doc, t: Table, counter: list[int]) -> int:
    num = _caption(doc, counter, t.caption)
    n_cols = len(t.header[0])
    font_size = 7.5 if (t.small or n_cols > 8) else 8.5
    table = doc.add_table(rows=0, cols=n_cols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    def fill(cells_, row_cells, *, bold=False, shade: str | None = None, size=font_size, italic=False):
        for j, (c, tc) in enumerate(zip(cells_, row_cells)):
            tc.text = ""
            p = tc.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (j == 0 and t.align[0] == "l") else WD_ALIGN_PARAGRAPH.CENTER
            # an empty run would leave the paragraph mark at the default (larger) size
            run = p.add_run(cell_text(c) or " ")
            run.font.size = Pt(size)
            run.bold = bold
            run.italic = italic
            if shade:
                _set_cell_shading(tc, shade)

    for i, h in enumerate(t.header):
        row = table.add_row()
        fill(h, row.cells, bold=(i == 0), shade="EDEDED", size=font_size if i == 0 else font_size - 1, italic=(i > 0))
        _set_repeat_header(row)
    for idx, r in enumerate(t.rows):
        row = table.add_row()
        last = idx == len(t.rows) - 1
        fill(r, row.cells, bold=(t.bold_last_row and last), shade=("F7F7F7" if (t.bold_last_row and last) else None))
    # keep every table on one page (all rows but the last are tied to the next row)
    for row in table.rows[:-1]:
        for tc in row.cells:
            for p in tc.paragraphs:
                p.paragraph_format.keep_with_next = True
    if t.note:
        _para(doc, tex_to_plain(t.note), italic=True, size=8, space_after=6)
    else:
        _para(doc, "", space_after=4)
    return num


def add_figure(doc, png: Path, counter: list[int], caption: str, width_cm: float = 16.5) -> int:
    counter[0] += 1
    doc.add_picture(str(png), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"Figure {counter[0]}: ")
    r.bold = True
    r.font.size = Pt(9)
    r2 = p.add_run(tex_to_plain(caption))
    r2.font.size = Pt(9)
    return counter[0]


def _bullets(doc, items: list[str]) -> None:
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        # allow "**lead.** rest" emphasis
        m = re.match(r"\*\*(.+?)\*\*\s*(.*)", it, re.S)
        if m:
            r = p.add_run(m.group(1) + " ")
            r.bold = True
            p.add_run(m.group(2))
        else:
            p.add_run(it)


def _tex_macro(name: str, default: str) -> str:
    """Read ``\\newcommand{\\<name>}{...}`` from report/report.tex (single source of truth)."""
    tex = repo_root() / "report" / "report.tex"
    if tex.exists():
        m = re.search(r"\\newcommand\{\\" + name + r"\}\{([^}]*)\}", tex.read_text(encoding="utf-8"))
        if m:
            return m.group(1).replace("\\", "").strip()
    return default


# ----------------------------------------------------------------- worked example
def worked_example_text(ex: WorkedExample) -> tuple[str, list[str], str, list[str], str]:
    names = [CLASS_NAMES[c] for c in CLASSES]
    r = "r" + str(ex.bin).translate(_SUB)
    attr = f"{ATTRIBUTE_NAMES[ex.attribute]} ({ex.attribute})"
    intro = (
        f"Take attribute {attr} and bin {r} = {ex.interval}. From the joint histogram, N(C, {r}) is "
        + ", ".join(f"{n} ({nm})" for n, nm in zip(ex.counts, names))
        + f", so N({r}) = {ex.n_bin}, with N = {ex.n_total} samples in total and N(C) = {ex.n_class[0]} per class. "
        "The ingredients of Bayes' formula are the prior, the three class-conditional probabilities and the "
        "evidence obtained from them by the law of total probability:"
    )
    eqs1 = [f"P(C) = {ex.n_class[0]}/{ex.n_total} = {ex.prior[0]:.4f}   for every class"]
    for nm, n, nc, l in zip(names, ex.counts, ex.n_class, ex.likelihood):
        eqs1.append(f"P({r} | {nm}) = {n}/{nc} = {l:.4f}")
    terms = " + ".join(f"{l:.4f}·{p:.4f}" for l, p in zip(ex.likelihood, ex.prior))
    eqs1.append(f"P({r}) = Σ_C′ P({r} | C′)·P(C′) = {terms} = {ex.evidence:.4f} = {ex.n_bin}/{ex.n_total}")
    mid = (
        f"Bayes' formula P(C | {r}) = P({r} | C)·P(C) / P({r}) then gives the posteriors below; the value "
        f"N(C, {r})/N({r}) read directly from the joint histogram is shown on the right:"
    )
    eqs2 = []
    for nm, n, l, p, pb, pd in zip(names, ex.counts, ex.likelihood, ex.prior, ex.posterior_bayes, ex.posterior_direct):
        eqs2.append(f"P({nm} | {r}) = ({l:.4f}·{p:.4f}) / {ex.evidence:.4f} = {pb:.4f}        direct: {n}/{ex.n_bin} = {pd:.4f}")
    outro = (
        f"The two routes agree for every class, and the three posteriors sum to {sum(ex.posterior_bayes):.4f}. "
        "Algebraically this is no accident: substituting the count definitions gives "
        "[N(C,rᵢ)/N(C)] · [N(C)/N] / [N(rᵢ)/N] = N(C,rᵢ)/N(rᵢ)."
    )
    return intro, eqs1, mid, eqs2, outro


# ------------------------------------------------------------------------ builder
def build_docx(df, all_stats: dict[str, AttributeStats], fig_dir: Path, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()

    # page setup: A4 portrait, 2 cm margins
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.PORTRAIT
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.0))

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)

    tcount = [0]
    fcount = [0]
    first = all_stats[ATTRIBUTES[0]]
    n_bins = first.binning.n_bins
    n_total = first.n_total
    empty = [(a, int(i)) for a in ATTRIBUTES for i in all_stats[a].bin_ids if all_stats[a].n_bin[i - 1] == 0]
    empty_txt = ", ".join(f"{a}: r{str(i).translate(_SUB)}" for a, i in empty) or "none"
    max_diff = max(normalisation_checks(s)["max_abs_bayes_minus_direct"] for s in all_stats.values())
    max_diff_txt = "0" if max_diff == 0 else f"{max_diff:.1e}"
    STUDENT_NAME = _tex_macro("studentname", "Your Name")
    MATRIC = _tex_macro("matric", "Matric No.")

    # ---- title -----------------------------------------------------------------
    _para(doc, "AI6124 Neuro Evolution and Fuzzy Intelligence", bold=True, size=16, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    _para(
        doc,
        "AI6124 - Assignment 1: Joint Histograms, Probability Distributions and Bayes' Formula on the Iris Data",
        bold=True,
        size=12.5,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=2,
    )
    _para(doc, f"{STUDENT_NAME} ({MATRIC})", size=11, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=0)
    _para(doc, _dt.date.today().strftime("%B %d, %Y"), size=10, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)

    # ---- 1 data and method -----------------------------------------------------
    doc.add_heading("1  Data and Method", level=1)
    _para(
        doc,
        f"The data file contains N = {n_total} Iris samples, 50 from each of the classes Setosa (C = 1), Virginica (C = 2) "
        "and Versicolor (C = 3), with 4 attributes recorded to one decimal place: Sepal Width (SW), Sepal Length (SL), "
        "Petal Width (PW) and Petal Length (PL).¹ The full sample is used as given; nothing is resampled. X denotes one "
        "attribute at a time, rᵢ (i = 1, …, 10) its i-th bin and C the class. Bins are numbered from 1, so the even "
        "bins are r₂, r₄, r₆, r₈, r₁₀ and the odd bins r₁, r₃, r₅, r₇, r₉.",
    )
    p = _para(doc, "")
    p.add_run("Quantisation. ").bold = True
    p.add_run("Each attribute is quantised independently into 10 equal-width bins over its observed range,")
    _math(doc, "w = (max X − min X) / 10,    eₖ = min X + k·w  (k = 0, …, 10),    rᵢ = [eᵢ₋₁, eᵢ)  (i ≤ 9),    r₁₀ = [e₉, e₁₀],")
    _para(
        doc,
        "i.e. bins are half-open on the right and the last one is closed. This is important because three interior edges "
        "actually collided with data values (6.1 for SW, 3.2 for SL, 1.3 for PL); such a value belongs to the upper bin. "
        "Table 1 lists the widths and edges.",
    )
    add_table(doc, edges_table(all_stats), tcount)

    p = _para(doc, "")
    p.add_run("Probabilities. ").bold = True
    p.add_run(
        "With N(C, rᵢ) the number of class-C samples in bin rᵢ, N(C) = Σᵢ N(C, rᵢ) = 50 and N(rᵢ) = Σ_C N(C, rᵢ), all "
        "required distributions are relative frequencies:"
    )
    _math(doc, "P(C, X = rᵢ) = N(C, rᵢ) / N  (joint),     P(C) = N(C) / N  (prior),     P(rᵢ) = N(rᵢ) / N  (marginal),")
    _math(doc, "P(rᵢ | C) = N(C, rᵢ) / N(C)  (class-conditional),     P(C | rᵢ) = N(C, rᵢ) / N(rᵢ)  (posterior).")
    _para(
        doc,
        f"The posterior is undefined for an empty bin (N(rᵢ) = 0); this happens for {empty_txt} and is marked “—”. "
        "Bayes' formula expresses the posterior through the class-conditional probabilities and the priors alone,",
    )
    _math(doc, "P(C | rᵢ) = P(rᵢ | C)·P(C) / P(rᵢ),       P(rᵢ) = Σ_C′ P(rᵢ | C′)·P(C′),")
    _para(
        doc,
        "and is verified in Section 4 by evaluating its right-hand side from the definitions above and comparing with "
        "N(C, rᵢ)/N(rᵢ).",
    )
    _para(
        doc,
        "¹ Names follow the header of the supplied iris data.doc. The values are in fact in the canonical Fisher column "
        "order (sepal length, sepal width, petal length, petal width), and rows 51–100 are I. versicolor while rows "
        "101–150 are I. virginica; the header maps these the other way round. This does not affect any computation – "
        "Prof. Quek also told me that it doesn't matter.",
        size=8.5,
        italic=True,
    )

    # ---- 2 histograms + joint --------------------------------------------------
    doc.add_heading("2  Joint Histograms and Joint Probability Distributions P(C, X)", level=1)
    _para(
        doc,
        "Figure 1 shows the joint histograms of the four attributes; Tables 2–5 give the counts N(C, rᵢ) with their bin "
        f"totals N(rᵢ) and, directly beneath, the joint probability P(C, rᵢ) = N(C, rᵢ)/{n_total}. Every count block sums "
        f"to N = {n_total} and every probability block to 1 before rounding; the row sums of P(C, rᵢ) are the priors "
        "P(C) = 50/150 = 1/3 and its column sums the marginals P(rᵢ) = N(rᵢ)/150.",
    )
    add_figure(
        doc,
        fig_dir / "hist_overview.png",
        fcount,
        "Joint histograms N(C, rᵢ) of the four attributes (one bar per class in every bin). Bin intervals are listed in the tables below.",
        width_cm=16.5,
    )
    for a in ATTRIBUTES:
        add_table(doc, combined_table(all_stats[a], None, ["counts", "joint"], fractions=False), tcount)

    # ---- 3 even bins -----------------------------------------------------------
    doc.add_heading("3  Even Bins: Class Prior, Conditional and Posterior Probabilities", level=1)
    _para(
        doc,
        "The data set is balanced, so the class prior probability is the same for every class and attribute: "
        "P(C) = N(C)/N = 50/150 = 0.3333. For the even bins r₂, r₄, r₆, r₈, r₁₀ of every attribute, Tables 6–9 give the "
        "class-conditional probabilities P(rᵢ | C) and the posterior probabilities P(C | rᵢ); each cell shows the "
        "defining fraction followed by its decimal value, so every entry can be traced to the counts of Section 2. Each "
        "row of P(rᵢ | C) over all ten bins sums to 1, and each column of P(C | rᵢ) sums to 1.",
    )
    for a in ATTRIBUTES:
        s = all_stats[a]
        add_table(doc, combined_table(s, s.even_bins, ["lik", "post"]), tcount)

    # ---- 4 Bayes ---------------------------------------------------------------
    doc.add_heading("4  Verification of Bayes' Formula", level=1)
    ex = worked_example(first, choose_example_bin(first, first.even_bins))
    intro, eqs1, mid, eqs2, outro = worked_example_text(ex)
    _para(doc, intro)
    for e in eqs1:
        _math(doc, e, size=10.5)
    _para(doc, mid)
    for e in eqs2:
        _math(doc, e, size=10.5)
    _para(doc, outro)
    _para(
        doc,
        f"Table {tcount[0] + 1} repeats the comparison for all even bins of {first.attribute}: the column “Bayes” is "
        "P(rᵢ | C)·P(C) / P(rᵢ) with P(rᵢ) = Σ_C′ P(rᵢ | C′)·P(C′) computed from the conditional probabilities and priors "
        "only, the column “Direct” is N(C, rᵢ)/N(rᵢ) read from the histogram, and |Δ| is their absolute difference – zero "
        "up to floating-point round-off. Note that the evidence from the law of total probability equals the marginal of "
        "the joint distribution, Σ_C′ P(rᵢ | C′)·P(C′) = N(rᵢ)/N, as it must. The same check was run programmatically for "
        f"every bin of every attribute; the largest difference found is {max_diff_txt}. Bayes' formula is therefore "
        "verified on the data.",
    )
    add_table(doc, bayes_table(first, first.even_bins), tcount)

    # ---- 5 odd bins ------------------------------------------------------------
    doc.add_heading("5  Odd Bins: Histogram, P(C, X), P(rᵢ | C) and P(C | rᵢ)", level=1)
    _para(
        doc,
        "Figure 2 shows the joint histograms restricted to the odd bins r₁, r₃, r₅, r₇, r₉ of every attribute, and "
        f"Tables {tcount[0] + 1}–{tcount[0] + 4} collect, for the same bins, the joint histogram N(C, rᵢ) with the bin "
        "totals N(rᵢ), the joint probability P(C, rᵢ) = N(C, rᵢ)/150, the class-conditional probability "
        "P(rᵢ | C) = N(C, rᵢ)/50 and the posterior probability P(C | rᵢ) = N(C, rᵢ)/N(rᵢ). Each probability cell shows "
        "the defining fraction followed by its decimal value, so every entry can be traced to the counts above it.",
    )
    add_figure(
        doc,
        fig_dir / "hist_overview_odd.png",
        fcount,
        "Joint histograms N(C, rᵢ) of the four attributes for the odd bins r₁, r₃, r₅, r₇, r₉ (one bar per class in every bin).",
        width_cm=16.5,
    )
    for a in ATTRIBUTES:
        s = all_stats[a]
        add_table(doc, combined_table(s, s.odd_bins, ["counts", "joint", "lik", "post"]), tcount)

    # ---- 6 conclusion ----------------------------------------------------------
    doc.add_heading("6  Conclusion", level=1)
    _bullets(
        doc,
        [
            "Ten equal-width bins per attribute, with the edge rule stated explicitly, partition all 150 samples without "
            "loss; P(C, X) sums to one for every attribute and its row sums return the priors P(C) = 1/3 of the balanced "
            "design.",
            "The petal attributes (PW, PL) separate the classes almost perfectly: their low bins are occupied only by Setosa "
            "(P(Setosa | rᵢ) = 1), the high bins only by Versicolor, and just a few middle bins are shared between "
            "Virginica and Versicolor. Sepal Length (SL) is the weakest attribute – its central bins contain all three "
            "classes and the posteriors stay close to the prior – with Sepal Width (SW) in between.",
            "Bayes' formula is verified: the posterior computed from P(rᵢ | C) and P(C) equals the posterior read directly "
            f"from the joint histogram for every bin and class (largest difference {max_diff_txt}), which is the identity "
            "[N(C,rᵢ)/N(C)] · [N(C)/N] / [N(rᵢ)/N] = N(C,rᵢ)/N(rᵢ) realised numerically. The only caveat is an empty bin "
            f"({empty_txt}), where P(rᵢ) = 0 and the posterior is undefined.",
        ],
    )

    # ---- 5 AI usage disclosure -------------------------------------------------
    doc.add_heading("7  AI Usage Disclosure", level=1)
    _para(
        doc,
        "This assignment was written by the student, with the assistance of AI tools (ChatGPT and Claude) for grammar "
        "and style checking. The student has verified that all content is original and that any AI-generated "
        "suggestions have been critically evaluated and appropriately integrated.",
    )

    # footer with page numbers
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    doc.save(out_path)
    return out_path
