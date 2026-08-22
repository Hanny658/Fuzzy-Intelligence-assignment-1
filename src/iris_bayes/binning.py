"""Equal-width quantisation of a continuous attribute into a fixed number of bins.

Quantisation rule (stated explicitly because several Iris bin edges coincide with
data values, e.g. 6.1, 3.2 and 1.3):

* ``n_bins`` equal-width bins span ``[min, max]`` of the attribute, so the bin
  width is ``w = (max - min) / n_bins`` and the edges are ``e_k = min + k*w`` for
  ``k = 0..n_bins``.
* Edges are rounded to :data:`EDGE_DECIMALS` decimal places so that an edge such as
  ``2.0 + 5*0.24`` is exactly ``3.2`` and not ``3.1999999``; the outcome therefore
  does not depend on floating-point accidents.
* Bin ``r_i`` (1-based) is the half-open interval ``[e_{i-1}, e_i)`` - a value that
  lies exactly on an interior edge belongs to the *upper* bin.  The last bin is
  closed, ``[e_{n-1}, e_n]``, so the maximum is included.  This is the same
  convention as ``numpy.histogram``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_BINS = 10
EDGE_DECIMALS = 6


@dataclass(frozen=True)
class Binning:
    """Result of quantising one attribute."""

    attribute: str
    edges: np.ndarray  #: shape (n_bins + 1,)
    index: np.ndarray  #: shape (n_samples,), 1-based bin index of each sample

    @property
    def n_bins(self) -> int:
        return len(self.edges) - 1

    @property
    def width(self) -> float:
        return float(self.edges[1] - self.edges[0])

    @property
    def bin_ids(self) -> np.ndarray:
        """``[1, 2, ..., n_bins]``."""
        return np.arange(1, self.n_bins + 1)

    def interval(self, i: int) -> tuple[float, float, bool]:
        """Return ``(lower, upper, upper_closed)`` for 1-based bin ``i``."""
        return float(self.edges[i - 1]), float(self.edges[i]), i == self.n_bins

    def interval_label(self, i: int, decimals: int = 2) -> str:
        lo, hi, closed = self.interval(i)
        right = "]" if closed else ")"
        return f"[{lo:.{decimals}f}, {hi:.{decimals}f}{right}"


def make_edges(lo: float, hi: float, n_bins: int = N_BINS) -> np.ndarray:
    if hi <= lo:
        raise ValueError("need hi > lo to form bins")
    width = (hi - lo) / n_bins
    edges = lo + width * np.arange(n_bins + 1)
    edges = np.round(edges, EDGE_DECIMALS)
    # Guarantee the end points are exactly the data extremes.
    edges[0], edges[-1] = lo, hi
    return edges


def assign_bins(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Map each value to a 1-based bin index under the rule documented above."""
    v = np.round(np.asarray(values, dtype=float), EDGE_DECIMALS)
    if (v < edges[0]).any() or (v > edges[-1]).any():
        raise ValueError("values outside the binning range")
    n_bins = len(edges) - 1
    # searchsorted(side="right") - 1 gives k such that edges[k] <= v < edges[k+1],
    # i.e. left-closed / right-open bins; clipping folds v == edges[-1] into the
    # last bin and makes it closed.
    idx0 = np.searchsorted(edges, v, side="right") - 1
    idx0 = np.clip(idx0, 0, n_bins - 1)
    return idx0 + 1


def quantise(values: np.ndarray, attribute: str, n_bins: int = N_BINS) -> Binning:
    values = np.asarray(values, dtype=float)
    edges = make_edges(float(values.min()), float(values.max()), n_bins)
    return Binning(attribute=attribute, edges=edges, index=assign_bins(values, edges))
