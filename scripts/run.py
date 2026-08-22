"""Regenerate every artefact of the assignment from ``dataset.txt``.

    uv run python scripts/run.py              # tables + figures + LaTeX fragments + PDF + DOCX
    uv run python scripts/run.py --no-pdf     # skip the latexmk step
    uv run python scripts/run.py --no-docx    # skip the Word document

Outputs
-------
report/generated/*.tex   LaTeX fragments \\input by report/report.tex
report/figures/*.pdf|png histogram figures
report/report.pdf        compiled report (if latexmk is available)
output/report.docx       Word version of the report
output/tables/*.csv      every table as CSV (handy for checking numbers)
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from iris_bayes.data import ATTRIBUTES, load_dataset  # noqa: E402
from iris_bayes.probabilities import compute_all  # noqa: E402


def export_csv(df, all_stats, out_dir: Path) -> None:
    import pandas as pd

    from iris_bayes.data import CLASS_NAMES, CLASSES

    out_dir.mkdir(parents=True, exist_ok=True)
    idx = [CLASS_NAMES[c] for c in CLASSES]
    for a in ATTRIBUTES:
        s = all_stats[a]
        cols = [f"r{i}" for i in s.bin_ids]
        pd.DataFrame(s.counts, index=idx, columns=cols).to_csv(out_dir / f"{a}_counts.csv")
        pd.DataFrame(s.joint, index=idx, columns=cols).to_csv(out_dir / f"{a}_joint.csv")
        pd.DataFrame(s.likelihood, index=idx, columns=cols).to_csv(out_dir / f"{a}_likelihood.csv")
        pd.DataFrame(s.posterior, index=idx, columns=cols).to_csv(out_dir / f"{a}_posterior.csv")
        s.bayes_table().to_csv(out_dir / f"{a}_bayes_check.csv", index=False)
        pd.DataFrame(
            {"bin": s.bin_ids, "lower": s.binning.edges[:-1], "upper": s.binning.edges[1:], "N": s.n_bin}
        ).to_csv(out_dir / f"{a}_bins.csv", index=False)
    assigned = df.copy()
    for a in ATTRIBUTES:
        assigned[f"bin_{a}"] = all_stats[a].binning.index
    assigned.to_csv(out_dir / "samples_with_bins.csv")


def compile_pdf(tex: Path) -> bool:
    exe = shutil.which("latexmk")
    if exe is None:
        print("latexmk not found - skipping PDF compilation")
        return False
    cmd = [exe, "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-cd", str(tex)]
    print("$", " ".join(cmd))
    res = subprocess.run(cmd, cwd=tex.parent, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        log = tex.with_suffix(".log")
        print(f"latexmk failed (exit {res.returncode}); see {log}")
        tail = res.stdout.splitlines()[-40:]
        print("\n".join(tail))
        return False
    pdf = tex.with_suffix(".pdf")
    if not _wait_until_complete(pdf):
        print(f"warning: {pdf} did not stabilise; it may be incomplete")
        return False
    print(f"PDF written to {pdf}")
    return True


def _wait_until_complete(pdf: Path, quiet_s: float = 3.0, timeout_s: float = 120.0) -> bool:
    """MiKTeX's ``latexmk.exe`` is a launcher that can return before the real latexmk has
    finished its final pdflatex pass.  Wait until the PDF exists, ends with ``%%EOF`` and has
    not changed for ``quiet_s`` seconds."""
    import time

    deadline = time.time() + timeout_s
    last: tuple[int, float] | None = None
    stable_since = time.time()
    while time.time() < deadline:
        try:
            st = pdf.stat()
            sig = (st.st_size, st.st_mtime)
            with open(pdf, "rb") as fh:
                fh.seek(max(0, st.st_size - 64))
                complete = b"%%EOF" in fh.read()
        except OSError:
            sig, complete = None, False
        if sig != last:
            last, stable_since = sig, time.time()
        elif complete and time.time() - stable_since >= quiet_s:
            return True
        time.sleep(0.5)
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-pdf", action="store_true", help="do not run latexmk")
    ap.add_argument("--no-docx", action="store_true", help="do not build the Word document")
    args = ap.parse_args()

    report_dir = ROOT / "report"
    output_dir = ROOT / "output"

    df = load_dataset()
    all_stats = compute_all(df)
    print(f"loaded {len(df)} samples; attributes {ATTRIBUTES}")

    export_csv(df, all_stats, output_dir / "tables")
    print(f"CSV tables -> {output_dir / 'tables'}")

    from iris_bayes.plots import save_histogram, save_overview

    fig_dir = report_dir / "figures"
    for a in ATTRIBUTES:
        save_histogram(all_stats[a], fig_dir)
    save_overview(all_stats, fig_dir)
    save_overview(
        all_stats,
        fig_dir,
        stem="hist_overview_odd",
        bins={a: all_stats[a].odd_bins for a in ATTRIBUTES},
        compact=False,
        figsize=(9.5, 4.3),
    )
    print(f"figures -> {fig_dir}")

    from iris_bayes.latex import write_fragments

    frags = write_fragments(df, all_stats, report_dir / "generated")
    print(f"{len(frags)} LaTeX fragments -> {report_dir / 'generated'}")

    ok = True
    if not args.no_docx:
        from iris_bayes.docx_report import build_docx

        docx_path = build_docx(df, all_stats, fig_dir, output_dir / "report.docx")
        print(f"Word document -> {docx_path}")

    if not args.no_pdf:
        ok = compile_pdf(report_dir / "report.tex")
        if ok:
            shutil.copy2(report_dir / "report.pdf", output_dir / "report.pdf")
            print(f"PDF copied -> {output_dir / 'report.pdf'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
