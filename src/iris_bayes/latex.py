"""LaTeX back-end: renders :class:`~iris_bayes.tables.Table` objects and writes all
generated fragments that ``report/report.tex`` ``\\input``s.

Only widely available packages are required by the fragments: ``booktabs``,
``longtable``, ``amsmath`` and ``graphicx`` (for the shrink-to-fit box).
"""

from __future__ import annotations

from pathlib import Path

from .data import ATTRIBUTE_NAMES, ATTRIBUTES, CLASS_NAMES, CLASSES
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

_ESCAPES = {"&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "$": r"\$"}


def escape(s: str) -> str:
    return "".join(_ESCAPES.get(ch, ch) for ch in s)


def _fmt_sci(v: float, digits: int) -> str:
    if v == 0:
        return "0"
    mant, exp = f"{v:.{digits}e}".split("e")
    return f"${mant}\\times10^{{{int(exp)}}}$"


def cell(c: Cell) -> str:
    match c:
        case Text(value=v):
            return escape(v)
        case Math(latex=l):
            return f"${l}$"
        case Int(value=v):
            return str(v)
        case Num(value=v, decimals=d):
            return f"{v:.{d}f}"
        case Frac(num=n, den=d, decimals=dec):
            return f"\\fd{{{n}}}{{{d}}}{{{n / d:.{dec}f}}}"
        case Sci(value=v, digits=d):
            return _fmt_sci(v, d)
        case Undef():
            return "--"
    raise TypeError(f"unknown cell type {type(c)!r}")


def _row(cells: list[Cell], bold: bool = False) -> str:
    parts = [cell(c) for c in cells]
    if bold:
        parts = [f"\\textbf{{{p}}}" if not p.startswith("$") else f"\\boldmath{p}\\unboldmath" for p in parts]
    return " & ".join(parts) + r" \\"


def render_table(t: Table) -> str:
    out: list[str] = []
    size = r"\footnotesize" if t.small else r"\small"
    body: list[str] = []
    for idx, r in enumerate(t.rows):
        if idx in t.midrule_before:
            body.append(r"\midrule")
        body.append(_row(r, bold=t.bold_last_row and idx == len(t.rows) - 1))

    head: list[str] = []
    for i, h in enumerate(t.header):
        if i == 0:
            head.append(_row(h))
        else:
            head.append(r"\scriptsize " + _row(h))

    if t.long:
        out.append(r"\begingroup" + size + r"\setlength{\tabcolsep}{4pt}")
        out.append(f"\\begin{{longtable}}{{{t.align}}}")
        out.append(f"\\caption{{{t.caption}}}\\label{{{t.label}}}\\\\")
        out.append(r"\toprule")
        out.extend(head)
        out.append(r"\midrule\endfirsthead")
        out.append(r"\toprule")
        out.extend(head)
        out.append(r"\midrule\endhead")
        out.append(r"\bottomrule\endfoot")
        out.extend(body)
        out.append(r"\end{longtable}\endgroup")
        return "\n".join(out) + "\n"

    out.append(f"\\begin{{table}}[{t.placement}]\\centering")
    out.append(size + (r"\setlength{\tabcolsep}{4pt}" if t.small else ""))
    out.append(f"\\caption{{{t.caption}}}\\label{{{t.label}}}")
    out.append(r"\fitbox{%")
    out.append(f"\\begin{{tabular}}{{{t.align}}}")
    out.append(r"\toprule")
    out.extend(head)
    out.append(r"\midrule")
    out.extend(body)
    out.append(r"\bottomrule")
    out.append(r"\end{tabular}}")
    if t.note:
        out.append(r"\par\smallskip\begin{minipage}{0.95\linewidth}\footnotesize " + t.note + r"\end{minipage}")
    out.append(r"\end{table}")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ worked example
def render_worked_example(ex: WorkedExample) -> str:
    names = [CLASS_NAMES[c] for c in CLASSES]
    attr = f"{ATTRIBUTE_NAMES[ex.attribute]} ({ex.attribute})"
    r = f"r_{{{ex.bin}}}"
    lines = [
        f"Take attribute {attr} and bin ${r} = {escape(ex.interval)}$. "
        f"From the joint histogram, $N(C, {r})$ is "
        + ", ".join(f"{n} ({nm})" for n, nm in zip(ex.counts, names))
        + f", so $N({r}) = {ex.n_bin}$ and $N = {ex.n_total}$ samples in total with $N(C)={ex.n_class[0]}$ per class.",
        "The ingredients of Bayes' formula are the prior, the three class-conditional probabilities and the "
        "evidence obtained from them by the law of total probability:",
        r"\begin{align*}",
    ]
    # prior
    lines.append(f"P(C) &= \\tfrac{{{ex.n_class[0]}}}{{{ex.n_total}}} = {ex.prior[0]:.4f}\\quad\\text{{for every class}},\\\\")
    # likelihoods, one per line
    for nm, n, nc, l in zip(names, ex.counts, ex.n_class, ex.likelihood):
        lines.append(f"P({r}\\mid\\text{{{nm}}}) &= \\tfrac{{{n}}}{{{nc}}} = {l:.4f},\\\\")
    # evidence, split over two lines
    terms = " + ".join(f"{l:.4f}\\cdot{p:.4f}" for l, p in zip(ex.likelihood, ex.prior))
    lines.append(f"P({r}) &= \\sum_{{C'}} P({r}\\mid C')\\,P(C')\\\\")
    lines.append(f"&= {terms} = {ex.evidence:.4f} = \\tfrac{{{ex.n_bin}}}{{{ex.n_total}}}.")
    lines.append(r"\end{align*}")
    # posteriors
    lines.append(
        f"Bayes' formula $P(C\\mid {r}) = P({r}\\mid C)\\,P(C)/P({r})$ then gives the posteriors below, "
        f"shown next to the value $N(C,{r})/N({r})$ read directly from the joint histogram:"
    )
    lines.append(r"\begin{align*}")
    for k, (nm, n, l, p, pb, pd) in enumerate(
        zip(names, ex.counts, ex.likelihood, ex.prior, ex.posterior_bayes, ex.posterior_direct)
    ):
        tail = r"\\" if k < len(names) - 1 else "."
        lines.append(
            f"P(\\text{{{nm}}}\\mid {r}) &= \\frac{{{l:.4f}\\cdot{p:.4f}}}{{{ex.evidence:.4f}}} = {pb:.4f}"
            f" &&\\text{{direct: }} \\tfrac{{{n}}}{{{ex.n_bin}}} = {pd:.4f}{tail}"
        )
    lines.append(r"\end{align*}")
    lines.append(
        "The two routes agree for every class, and the three posteriors sum to "
        f"{sum(ex.posterior_bayes):.4f}. "
        "Algebraically this is no accident: substituting the count definitions gives "
        r"$\frac{N(C,r_i)}{N(C)}\cdot\frac{N(C)}{N}\Big/\frac{N(r_i)}{N} = \frac{N(C,r_i)}{N(r_i)}$."
    )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------- driver
def write_fragments(df, all_stats: dict[str, AttributeStats], out_dir: Path) -> dict[str, Path]:
    """Write every generated ``.tex`` fragment into ``out_dir`` and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    def put(name: str, content: str) -> None:
        p = out_dir / f"{name}.tex"
        p.write_text(content, encoding="utf-8")
        written[name] = p

    first = all_stats[ATTRIBUTES[0]]
    put("edges", render_table(edges_table(all_stats)))

    for a in ATTRIBUTES:
        s = all_stats[a]
        # all bins: histogram + joint distribution in one table
        put(f"{a}_hist_joint", render_table(combined_table(s, None, ["counts", "joint"], fractions=False)))
        # even bins: conditional + posterior
        put(f"{a}_even", render_table(combined_table(s, s.even_bins, ["lik", "post"])))
        # odd bins: histogram, joint, conditional, posterior - placed exactly where they are
        # referenced so the text that follows cannot float ahead of them
        odd = combined_table(s, s.odd_bins, ["counts", "joint", "lik", "post"])
        odd.placement = "H"
        odd.small = True
        put(f"{a}_odd", render_table(odd))

    # Bayes' formula is verified once, on an even bin of the first attribute.
    ex_bin = choose_example_bin(first, first.even_bins)
    put("worked_example", render_worked_example(worked_example(first, ex_bin)))
    bayes = bayes_table(first, first.even_bins)
    bayes.placement = "H"  # keep it inside its own section
    put("bayes_even", render_table(bayes))

    # A few macros for use in the prose.
    max_diff = max(normalisation_checks(s)["max_abs_bayes_minus_direct"] for s in all_stats.values())
    macros = [
        f"\\newcommand{{\\exampleAttr}}{{{first.attribute}}}",
        f"\\newcommand{{\\exampleBin}}{{{ex_bin}}}",
        f"\\newcommand{{\\nSamples}}{{{first.n_total}}}",
        f"\\newcommand{{\\nBins}}{{{first.binning.n_bins}}}",
        f"\\newcommand{{\\maxBayesDiff}}{{{_fmt_sci(max_diff, 1).strip('$') if max_diff else '0'}}}",
    ]
    for a in ATTRIBUTES:
        b = all_stats[a].binning
        macros.append(f"\\newcommand{{\\width{a}}}{{{b.width:.2f}}}")
        macros.append(f"\\newcommand{{\\min{a}}}{{{b.edges[0]:.1f}}}")
        macros.append(f"\\newcommand{{\\max{a}}}{{{b.edges[-1]:.1f}}}")
    empty = [(a, int(i)) for a in ATTRIBUTES for i in all_stats[a].bin_ids if all_stats[a].n_bin[i - 1] == 0]
    macros.append("\\newcommand{\\emptyBins}{" + (", ".join(f"${a}\\colon r_{{{i}}}$" for a, i in empty) or "none") + "}")
    put("macros", "\n".join(macros) + "\n")
    return written
