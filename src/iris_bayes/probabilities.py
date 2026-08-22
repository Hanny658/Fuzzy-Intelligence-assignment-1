"""Joint histogram and all derived probabilities for one attribute.

Notation (C = class, r_i = i-th bin of the attribute X):

* ``N(C, r_i)``  joint histogram (counts)             -> :attr:`AttributeStats.counts`
* ``P(C, r_i)``  joint probability  = N(C, r_i)/N      -> :attr:`AttributeStats.joint`
* ``P(C)``       class prior        = N(C)/N           -> :attr:`AttributeStats.prior`
* ``P(r_i | C)`` class-conditional  = N(C, r_i)/N(C)   -> :attr:`AttributeStats.likelihood`
* ``P(r_i)``     evidence/marginal  = N(r_i)/N         -> :attr:`AttributeStats.evidence`
* ``P(C | r_i)`` posterior          = N(C, r_i)/N(r_i) -> :attr:`AttributeStats.posterior`

Bayes' formula  P(C | r_i) = P(r_i | C) P(C) / sum_C' P(r_i | C') P(C')  is evaluated
independently in :attr:`AttributeStats.posterior_bayes` so it can be compared with the
posterior obtained directly from the counts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .binning import N_BINS, Binning, quantise
from .data import ATTRIBUTES, CLASS_NAMES, CLASSES


@dataclass(frozen=True)
class AttributeStats:
    attribute: str
    binning: Binning
    counts: np.ndarray  #: N(C, r_i), shape (n_classes, n_bins), integer

    # -- sizes -----------------------------------------------------------------
    @property
    def n_total(self) -> int:
        return int(self.counts.sum())

    @property
    def n_class(self) -> np.ndarray:
        """N(C), shape (n_classes,)."""
        return self.counts.sum(axis=1)

    @property
    def n_bin(self) -> np.ndarray:
        """N(r_i), shape (n_bins,)."""
        return self.counts.sum(axis=0)

    # -- probabilities ---------------------------------------------------------
    @property
    def joint(self) -> np.ndarray:
        """P(C, r_i) = N(C, r_i) / N."""
        return self.counts / self.n_total

    @property
    def prior(self) -> np.ndarray:
        """P(C) = N(C) / N."""
        return self.n_class / self.n_total

    @property
    def likelihood(self) -> np.ndarray:
        """P(r_i | C) = N(C, r_i) / N(C)."""
        return self.counts / self.n_class[:, None]

    @property
    def evidence(self) -> np.ndarray:
        """P(r_i) = N(r_i) / N  (= sum_C P(C, r_i))."""
        return self.n_bin / self.n_total

    @property
    def posterior(self) -> np.ndarray:
        """P(C | r_i) = N(C, r_i) / N(r_i); NaN for empty bins (undefined)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.n_bin > 0, self.counts / self.n_bin, np.nan)

    @property
    def posterior_bayes(self) -> np.ndarray:
        """P(C | r_i) computed from Bayes' formula using P(r_i | C) and P(C) only."""
        numer = self.likelihood * self.prior[:, None]
        denom = numer.sum(axis=0, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(denom > 0, numer / denom, np.nan)

    # -- convenience -----------------------------------------------------------
    @property
    def bin_ids(self) -> np.ndarray:
        return self.binning.bin_ids

    @property
    def even_bins(self) -> list[int]:
        return [int(i) for i in self.bin_ids if i % 2 == 0]

    @property
    def odd_bins(self) -> list[int]:
        return [int(i) for i in self.bin_ids if i % 2 == 1]

    def bayes_table(self, bins: list[int] | None = None) -> pd.DataFrame:
        """Row-per-(bin, class) table comparing Bayes' formula with the direct posterior."""
        bins = [int(i) for i in self.bin_ids] if bins is None else bins
        rows = []
        for i in bins:
            j = i - 1
            for k, c in enumerate(CLASSES):
                lik, pri, ev = self.likelihood[k, j], self.prior[k], self.evidence[j]
                rows.append(
                    {
                        "bin": i,
                        "class": CLASS_NAMES[c],
                        "N(C,r_i)": int(self.counts[k, j]),
                        "N(r_i)": int(self.n_bin[j]),
                        "P(r_i|C)": lik,
                        "P(C)": pri,
                        "P(r_i|C)P(C)": lik * pri,
                        "P(r_i)": ev,
                        "Bayes P(C|r_i)": self.posterior_bayes[k, j],
                        "Direct P(C|r_i)": self.posterior[k, j],
                    }
                )
        df = pd.DataFrame(rows)
        df["|diff|"] = (df["Bayes P(C|r_i)"] - df["Direct P(C|r_i)"]).abs()
        return df


def joint_histogram(class_codes: np.ndarray, bin_index: np.ndarray, n_bins: int) -> np.ndarray:
    counts = np.zeros((len(CLASSES), n_bins), dtype=int)
    for k, c in enumerate(CLASSES):
        sel = bin_index[class_codes == c]
        counts[k] = np.bincount(sel - 1, minlength=n_bins)
    return counts


def compute_stats(df: pd.DataFrame, attribute: str, n_bins: int = N_BINS) -> AttributeStats:
    binning = quantise(df[attribute].to_numpy(), attribute, n_bins)
    counts = joint_histogram(df["Class"].to_numpy(), binning.index, n_bins)
    return AttributeStats(attribute=attribute, binning=binning, counts=counts)


def compute_all(df: pd.DataFrame, n_bins: int = N_BINS) -> dict[str, AttributeStats]:
    return {a: compute_stats(df, a, n_bins) for a in ATTRIBUTES}
