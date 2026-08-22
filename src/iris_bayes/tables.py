"""Renderer-independent table model shared by the LaTeX and Word back-ends.

Every number that appears in the report is produced here exactly once, from the
:class:`~iris_bayes.probabilities.AttributeStats` objects, so both documents are
guaranteed to show identical values.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import ATTRIBUTE_NAMES, ATTRIBUTES, CLASS_NAMES, CLASSES
from .probabilities import AttributeStats

DECIMALS = 4

_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


# --------------------------------------------------------------------------- cells
@dataclass(frozen=True)
class Text:
    value: str


@dataclass(frozen=True)
class Math:
    """A symbol with a LaTeX form and a plain-text (Unicode) form."""

    latex: str
    plain: str


@dataclass(frozen=True)
class Int:
    value: int


@dataclass(frozen=True)
class Num:
    value: float
    decimals: int = DECIMALS


@dataclass(frozen=True)
class Frac:
    """A probability shown as ``numerator/denominator`` plus its decimal value."""

    num: int
    den: int
    decimals: int = DECIMALS

    @property
    def value(self) -> float:
        return self.num / self.den


@dataclass(frozen=True)
class Sci:
    """A (typically tiny) number shown in scientific notation."""

    value: float
    digits: int = 1


@dataclass(frozen=True)
class Undef:
    """Undefined quantity (e.g. a posterior for an empty bin)."""


Cell = Text | Math | Int | Num | Frac | Sci | Undef


@dataclass
class Table:
    caption: str
    header: list[list[Cell]]  #: one or more header rows
    rows: list[list[Cell]]
    align: str  #: one LaTeX column spec letter per column, e.g. "lcccc"
    label: str
    note: str | None = None
    bold_last_row: bool = False
    small: bool = False  #: hint: render with a smaller font
    long: bool = False  #: hint: may span pages (longtable)
    placement: str = "!htbp"  #: LaTeX float placement specifier ("H" = exactly here)
    midrule_before: list[int] = field(default_factory=list)  #: body row indices


# ------------------------------------------------------------------------- helpers
def bin_sym(i: int) -> Math:
    return Math(f"r_{{{i}}}", "r" + str(i).translate(_SUB))


def class_sym(c: int) -> Text:
    return Text(CLASS_NAMES[c])


def _bins(stats: AttributeStats, bins: list[int] | None) -> list[int]:
    return [int(i) for i in stats.bin_ids] if bins is None else list(bins)


def _attr(stats: AttributeStats) -> str:
    return f"{ATTRIBUTE_NAMES[stats.attribute]} ({stats.attribute})"


def _bin_header(stats: AttributeStats, bins: list[int], first: Cell, with_intervals: bool = True) -> list[list[Cell]]:
    head = [[first, *[bin_sym(i) for i in bins]]]
    if with_intervals:
        head.append([Text("interval"), *[Text(stats.binning.interval_label(i)) for i in bins]])
    return head


# ------------------------------------------------------------------------ builders
def edges_table(all_stats: dict[str, AttributeStats]) -> Table:
    n = next(iter(all_stats.values())).binning.n_bins
    header = [
        [Text("Attribute"), Text("min"), Text("max"), Math("w", "w"), *[Math(f"e_{{{k}}}", "e" + str(k).translate(_SUB)) for k in range(n + 1)]]
    ]
    rows = []
    for a in ATTRIBUTES:
        b = all_stats[a].binning
        rows.append([Text(a), Num(b.edges[0], 1), Num(b.edges[-1], 1), Num(b.width, 2), *[Num(e, 2) for e in b.edges]])
    return Table(
        caption=(
            f"Equal-width quantisation of each attribute into {n} bins. "
            "$w=(\\max-\\min)/10$ is the bin width and $e_k=\\min + k\\,w$ the bin edges; "
            "bin $r_i=[e_{i-1},e_i)$ for $i<10$ and $r_{10}=[e_9,e_{10}]$."
        ),
        header=header,
        rows=rows,
        align="l" + "r" * (3 + n + 1),
        label="tab:edges",
        small=True,
    )


def counts_table(stats: AttributeStats, bins: list[int] | None = None) -> Table:
    bins = _bins(stats, bins)
    full = len(bins) == stats.binning.n_bins
    header = _bin_header(stats, bins, Text("Class"))
    if full:
        header[0].append(Math("N(C)", "N(C)"))
        header[1].append(Text(""))
    rows = []
    for k, c in enumerate(CLASSES):
        row = [class_sym(c), *[Int(int(stats.counts[k, i - 1])) for i in bins]]
        if full:
            row.append(Int(int(stats.n_class[k])))
        rows.append(row)
    total = [Math("N(r_i)", "N(rᵢ)"), *[Int(int(stats.n_bin[i - 1])) for i in bins]]
    if full:
        total.append(Int(stats.n_total))
    rows.append(total)
    return Table(
        caption=f"Joint histogram $N(C, r_i)$ of {_attr(stats)}{_bins_word(bins, stats)}.",
        header=header,
        rows=rows,
        align="l" + "c" * (len(bins) + (1 if full else 0)),
        label=f"tab:counts-{stats.attribute}-{_bins_tag(bins, stats)}",
        bold_last_row=True,
        small=full,
        midrule_before=[len(CLASSES)],
    )


def joint_table(stats: AttributeStats, bins: list[int] | None = None, fractions: bool = False) -> Table:
    bins = _bins(stats, bins)
    full = len(bins) == stats.binning.n_bins
    header = _bin_header(stats, bins, Text("Class"), with_intervals=not full)
    if full:
        header[0].append(Math("P(C)", "P(C)"))
    rows = []
    for k, c in enumerate(CLASSES):
        cells: list[Cell] = [
            Frac(int(stats.counts[k, i - 1]), stats.n_total) if fractions else Num(stats.joint[k, i - 1]) for i in bins
        ]
        row: list[Cell] = [class_sym(c), *cells]
        if full:
            row.append(Num(stats.prior[k]))
        rows.append(row)
    marg: list[Cell] = [
        Math("P(r_i)", "P(rᵢ)"),
        *[Frac(int(stats.n_bin[i - 1]), stats.n_total) if fractions else Num(stats.evidence[i - 1]) for i in bins],
    ]
    if full:
        marg.append(Num(1.0))
    rows.append(marg)
    if full:
        tail = (
            " The last column is the class prior $P(C)=\\sum_i P(C,r_i)$ and the last row the marginal "
            "$P(r_i)=\\sum_C P(C,r_i)$."
        )
    else:
        tail = " The last row is the marginal $P(r_i)=\\sum_C P(C,r_i)$."
    return Table(
        caption=(
            f"Joint probability distribution $P(C, X{{=}}r_i) = N(C, r_i)/{stats.n_total}$ of {_attr(stats)}"
            f"{_bins_word(bins, stats)}.{tail}"
        ),
        header=header,
        rows=rows,
        align="l" + "c" * (len(bins) + (1 if full else 0)),
        label=f"tab:joint-{stats.attribute}-{_bins_tag(bins, stats)}",
        bold_last_row=True,
        small=full,
        midrule_before=[len(CLASSES)],
    )


def prior_table(stats: AttributeStats) -> Table:
    rows = [[class_sym(c), Int(int(stats.n_class[k])), Frac(int(stats.n_class[k]), stats.n_total)] for k, c in enumerate(CLASSES)]
    rows.append([Text("Total"), Int(stats.n_total), Frac(stats.n_total, stats.n_total)])
    return Table(
        caption=f"Class prior probabilities $P(C)=N(C)/{stats.n_total}$ (identical for every attribute).",
        header=[[Text("Class"), Math("N(C)", "N(C)"), Math("P(C)", "P(C)")]],
        rows=rows,
        align="lcc",
        label="tab:prior",
        bold_last_row=True,
        midrule_before=[len(CLASSES)],
    )


def likelihood_table(stats: AttributeStats, bins: list[int] | None = None, fractions: bool = True) -> Table:
    bins = _bins(stats, bins)
    subset = len(bins) != stats.binning.n_bins
    header = _bin_header(stats, bins, Text("Class"), with_intervals=subset)
    rows = []
    for k, c in enumerate(CLASSES):
        cells: list[Cell] = []
        for i in bins:
            n = int(stats.counts[k, i - 1])
            cells.append(Frac(n, int(stats.n_class[k])) if fractions else Num(stats.likelihood[k, i - 1]))
        rows.append([class_sym(c), *cells])
    which = _bins_word(bins, stats)
    return Table(
        caption=f"Class-conditional probabilities $P(r_i \\mid C) = N(C, r_i)/N(C)$ of {_attr(stats)}{which}.",
        header=header,
        rows=rows,
        align="l" + "c" * len(bins),
        label=f"tab:lik-{stats.attribute}-{_bins_tag(bins, stats)}",
        small=not subset,
    )


def posterior_table(stats: AttributeStats, bins: list[int] | None = None, fractions: bool = True) -> Table:
    bins = _bins(stats, bins)
    subset = len(bins) != stats.binning.n_bins
    header = _bin_header(stats, bins, Text("Class"), with_intervals=subset)
    rows = []
    empty = []
    for k, c in enumerate(CLASSES):
        cells = []
        for i in bins:
            n, d = int(stats.counts[k, i - 1]), int(stats.n_bin[i - 1])
            if d == 0:
                cells.append(Undef())
                if k == 0:
                    empty.append(i)
            else:
                cells.append(Frac(n, d) if fractions else Num(stats.posterior[k, i - 1]))
        rows.append([class_sym(c), *cells])
    rows.append([Math("N(r_i)", "N(rᵢ)"), *[Int(int(stats.n_bin[i - 1])) for i in bins]])
    note = None
    if empty:
        syms = ", ".join(f"$r_{{{i}}}$" for i in empty)
        note = f"Bin {syms} contains no samples ($N(r_i)=0$), so the posterior is undefined there (marked --)."
    which = _bins_word(bins, stats)
    return Table(
        caption=f"Posterior probabilities $P(C \\mid r_i) = N(C, r_i)/N(r_i)$ of {_attr(stats)}{which}.",
        header=header,
        rows=rows,
        align="l" + "c" * len(bins),
        label=f"tab:post-{stats.attribute}-{_bins_tag(bins, stats)}",
        note=note,
        bold_last_row=True,
        small=not subset,
        midrule_before=[len(CLASSES)],
    )


def bayes_table(stats: AttributeStats, bins: list[int]) -> Table:
    df = stats.bayes_table(bins)
    header = [
        [
            Text("Bin"),
            Text("Class"),
            Math("N(C,r_i)", "N(C,rᵢ)"),
            Math("N(r_i)", "N(rᵢ)"),
            Math("P(r_i\\mid C)", "P(rᵢ|C)"),
            Math("P(C)", "P(C)"),
            Math("P(r_i\\mid C)\\,P(C)", "P(rᵢ|C)·P(C)"),
            Math("P(r_i)", "P(rᵢ)"),
            Math("\\text{Bayes } P(C\\mid r_i)", "Bayes P(C|rᵢ)"),
            Math("\\text{Direct } P(C\\mid r_i)", "Direct P(C|rᵢ)"),
            Math("|\\Delta|", "|Δ|"),
        ]
    ]
    rows = []
    midrules = []
    for idx, r in df.iterrows():
        if r["N(r_i)"] == 0:
            bayes, direct, diff = Undef(), Undef(), Undef()
        else:
            bayes, direct, diff = Num(r["Bayes P(C|r_i)"]), Num(r["Direct P(C|r_i)"]), Sci(r["|diff|"])
        first = bin_sym(int(r["bin"])) if idx % len(CLASSES) == 0 else Text("")
        if idx % len(CLASSES) == 0 and idx > 0:
            midrules.append(idx)
        rows.append(
            [
                first,
                Text(r["class"]),
                Int(int(r["N(C,r_i)"])),
                Int(int(r["N(r_i)"])),
                Num(r["P(r_i|C)"]),
                Num(r["P(C)"]),
                Num(r["P(r_i|C)P(C)"]),
                Num(r["P(r_i)"]),
                bayes,
                direct,
                diff,
            ]
        )
    return Table(
        caption=(
            f"Verification of Bayes' formula for {_attr(stats)}{_bins_word(bins, stats)}: "
            "$P(C\\mid r_i)$ computed as $P(r_i\\mid C)P(C)/P(r_i)$ with "
            "$P(r_i)=\\sum_{C'}P(r_i\\mid C')P(C')$ (``Bayes'') against $N(C,r_i)/N(r_i)$ read directly "
            "from the joint histogram (``Direct''). $|\\Delta|$ is the absolute difference."
        ),
        header=header,
        rows=rows,
        align="llcccccccc c".replace(" ", ""),
        label=f"tab:bayes-{stats.attribute}",
        small=True,
        midrule_before=midrules,
    )


# --------------------------------------------------------------- combined tables
_BLOCK_SYM = {
    "counts": Math("N(C,r_i)", "N(C,rᵢ)"),
    "joint": Math("P(C,r_i)", "P(C,rᵢ)"),
    "lik": Math("P(r_i\\mid C)", "P(rᵢ|C)"),
    "post": Math("P(C\\mid r_i)", "P(C|rᵢ)"),
}
_BLOCK_DESC = {
    "counts": "the joint histogram $N(C,r_i)$",
    "joint": "the joint probability $P(C,r_i)=N(C,r_i)/N$",
    "lik": "the class-conditional probability $P(r_i\\mid C)=N(C,r_i)/N(C)$",
    "post": "the posterior probability $P(C\\mid r_i)=N(C,r_i)/N(r_i)$",
}


def combined_table(
    stats: AttributeStats,
    bins: list[int] | None,
    blocks: list[str],
    *,
    fractions: bool = True,
    label: str | None = None,
) -> Table:
    """Several quantities for the same bins stacked in one table, one block per quantity.

    ``blocks`` is an ordered subset of ``["counts", "joint", "lik", "post"]``.  Each block has
    one row per class; the ``counts`` block is followed by the column totals ``N(r_i)`` and the
    ``post`` block by the same totals when ``counts`` is not shown (they are its denominators).
    """
    bins = _bins(stats, bins)
    header = [[Text(""), Text("Class"), *[bin_sym(i) for i in bins]]]
    header.append([Text(""), Text("interval"), *[Text(stats.binning.interval_label(i)) for i in bins]])
    rows: list[list[Cell]] = []
    midrules: list[int] = []
    empty: list[int] = []

    def total_row() -> list[Cell]:
        return [Text(""), Math("N(r_i)", "N(rᵢ)"), *[Int(int(stats.n_bin[i - 1])) for i in bins]]

    for b_idx, block in enumerate(blocks):
        if b_idx:
            midrules.append(len(rows))
        for k, c in enumerate(CLASSES):
            cells: list[Cell] = []
            for i in bins:
                j = i - 1
                n = int(stats.counts[k, j])
                if block == "counts":
                    cells.append(Int(n))
                elif block == "joint":
                    cells.append(Frac(n, stats.n_total) if fractions else Num(stats.joint[k, j]))
                elif block == "lik":
                    cells.append(Frac(n, int(stats.n_class[k])) if fractions else Num(stats.likelihood[k, j]))
                elif block == "post":
                    d = int(stats.n_bin[j])
                    if d == 0:
                        cells.append(Undef())
                        if k == 0 and i not in empty:
                            empty.append(i)
                    else:
                        cells.append(Frac(n, d) if fractions else Num(stats.posterior[k, j]))
                else:
                    raise ValueError(block)
            rows.append([_BLOCK_SYM[block] if k == 0 else Text(""), class_sym(c), *cells])
        if block == "counts" or (block == "post" and "counts" not in blocks):
            rows.append(total_row())

    quantities = ", ".join(_BLOCK_DESC[b] for b in blocks)
    note = None
    if empty:
        syms = ", ".join(f"$r_{{{i}}}$" for i in empty)
        note = f"Bin {syms} contains no samples ($N(r_i)=0$), so the posterior is undefined there (marked --)."
    tag = _bins_tag(bins, stats)
    return Table(
        caption=f"{_attr(stats)}{_bins_word(bins, stats)}: {quantities}.",
        header=header,
        rows=rows,
        align="ll" + "c" * len(bins),
        label=label or f"tab:{'-'.join(blocks)}-{stats.attribute}-{tag}",
        note=note,
        small=len(bins) > 6,
        midrule_before=midrules,
    )


def samples_table(df: pd.DataFrame, all_stats: dict[str, AttributeStats]) -> Table:
    header = [
        [
            Text("#"),
            *[Text(a) for a in ATTRIBUTES],
            Text("Class"),
            *[Math(f"\\text{{bin}}_{{\\text{{{a}}}}}", f"bin({a})") for a in ATTRIBUTES],
        ]
    ]
    rows = []
    for n, (idx, r) in enumerate(df.iterrows()):
        rows.append(
            [
                Int(int(idx)),
                *[Num(float(r[a]), 1) for a in ATTRIBUTES],
                Text(CLASS_NAMES[int(r["Class"])]),
                *[Int(int(all_stats[a].binning.index[n])) for a in ATTRIBUTES],
            ]
        )
    return Table(
        caption="All 150 samples with the bin index assigned to each attribute value.",
        header=header,
        rows=rows,
        align="r" + "r" * 4 + "l" + "c" * 4,
        label="tab:samples",
        small=True,
        long=True,
    )


# ------------------------------------------------------------------------- example
@dataclass(frozen=True)
class WorkedExample:
    attribute: str
    bin: int
    interval: str
    n_total: int
    n_class: list[int]
    counts: list[int]  #: N(C, r_i) per class
    n_bin: int

    @property
    def likelihood(self) -> list[float]:
        return [n / nc for n, nc in zip(self.counts, self.n_class)]

    @property
    def prior(self) -> list[float]:
        return [nc / self.n_total for nc in self.n_class]

    @property
    def products(self) -> list[float]:
        return [l * p for l, p in zip(self.likelihood, self.prior)]

    @property
    def evidence(self) -> float:
        return float(sum(self.products))

    @property
    def posterior_bayes(self) -> list[float]:
        return [p / self.evidence for p in self.products]

    @property
    def posterior_direct(self) -> list[float]:
        return [n / self.n_bin for n in self.counts]


def choose_example_bin(stats: AttributeStats, candidates: list[int]) -> int:
    """Pick the candidate bin with the most classes present (ties -> largest N(r_i))."""
    best = max(candidates, key=lambda i: (int((stats.counts[:, i - 1] > 0).sum()), int(stats.n_bin[i - 1])))
    return int(best)


def worked_example(stats: AttributeStats, bin_id: int) -> WorkedExample:
    j = bin_id - 1
    return WorkedExample(
        attribute=stats.attribute,
        bin=bin_id,
        interval=stats.binning.interval_label(bin_id),
        n_total=stats.n_total,
        n_class=[int(x) for x in stats.n_class],
        counts=[int(x) for x in stats.counts[:, j]],
        n_bin=int(stats.n_bin[j]),
    )


# ------------------------------------------------------------------------- private
def _bins_word(bins: list[int], stats: AttributeStats) -> str:
    if len(bins) == stats.binning.n_bins:
        return " (all bins)"
    if bins == stats.even_bins:
        return " (even bins)"
    if bins == stats.odd_bins:
        return " (odd bins)"
    return " (selected bins)"


def _bins_tag(bins: list[int], stats: AttributeStats) -> str:
    if len(bins) == stats.binning.n_bins:
        return "all"
    if bins == stats.even_bins:
        return "even"
    if bins == stats.odd_bins:
        return "odd"
    return "sel"


def checks_table(all_stats: dict[str, AttributeStats]) -> Table:
    header = [
        [
            Text("Attribute"),
            Math(r"\sum N(C,r_i)", "Σ N(C,rᵢ)"),
            Math(r"\sum_{C,i} P(C,r_i)", "Σ P(C,rᵢ)"),
            Math(r"\sum_C P(C)", "Σ P(C)"),
            Math(r"\max_C\bigl|\sum_i P(r_i\mid C)-1\bigr|", "max |Σᵢ P(rᵢ|C) − 1|"),
            Math(r"\sum_i P(r_i)", "Σ P(rᵢ)"),
            Math(r"\max_i\bigl|\sum_C P(C\mid r_i)-1\bigr|", "max |Σ_C P(C|rᵢ) − 1|"),
            Math(r"\max\bigl|P_{\text{Bayes}}-P_{\text{direct}}\bigr|", "max |Bayes − direct|"),
        ]
    ]
    rows = []
    for a in ATTRIBUTES:
        c = normalisation_checks(all_stats[a])
        rows.append(
            [
                Text(a),
                Int(int(c["sum_counts"])),
                Num(c["sum_joint"]),
                Num(c["sum_prior"]),
                Sci(c["max_abs_row_sum_likelihood_minus_1"]),
                Num(c["sum_evidence"]),
                Sci(c["max_abs_col_sum_posterior_minus_1"]),
                Sci(c["max_abs_bayes_minus_direct"]),
            ]
        )
    return Table(
        caption=(
            "Normalisation and consistency checks over all ten bins of every attribute "
            "(values of order $10^{-16}$ are floating-point round-off; empty bins are excluded from the posterior column sums)."
        ),
        header=header,
        rows=rows,
        align="lccccccc",
        label="tab:checks",
        small=True,
    )


def normalisation_checks(stats: AttributeStats) -> dict[str, float]:
    """Sums that must equal 1 (or the sample size); used in the report and in tests."""
    return {
        "sum_counts": float(stats.counts.sum()),
        "sum_joint": float(stats.joint.sum()),
        "sum_prior": float(stats.prior.sum()),
        "max_abs_row_sum_likelihood_minus_1": float(np.abs(stats.likelihood.sum(axis=1) - 1).max()),
        "sum_evidence": float(stats.evidence.sum()),
        "max_abs_col_sum_posterior_minus_1": float(np.nanmax(np.abs(np.nansum(stats.posterior, axis=0) - 1)[stats.n_bin > 0])),
        "max_abs_bayes_minus_direct": float(np.nanmax(np.abs(stats.posterior_bayes - stats.posterior))),
    }
