"""Sanity checks for the Iris histogram / Bayes analysis."""

import numpy as np
import pytest

from iris_bayes.binning import EDGE_DECIMALS, assign_bins, make_edges, quantise
from iris_bayes.data import ATTRIBUTES, CLASSES, load_dataset
from iris_bayes.probabilities import compute_all
from iris_bayes.tables import normalisation_checks


@pytest.fixture(scope="module")
def df():
    return load_dataset()


@pytest.fixture(scope="module")
def stats(df):
    return compute_all(df)


# ----------------------------------------------------------------------- dataset
def test_dataset_shape_and_balance(df):
    assert len(df) == 150
    assert df["Class"].value_counts().to_dict() == {c: 50 for c in CLASSES}
    assert list(df.columns) == [*ATTRIBUTES, "Class"]


# ----------------------------------------------------------------------- binning
def test_edges_span_range_with_ten_equal_bins(stats):
    for s in stats.values():
        e = s.binning.edges
        assert len(e) == 11
        widths = np.diff(e)
        assert np.allclose(widths, widths[0], atol=10**-EDGE_DECIMALS)


def test_every_sample_in_exactly_one_bin(df, stats):
    for a in ATTRIBUTES:
        idx = stats[a].binning.index
        assert idx.min() == 1 and idx.max() == 10
        assert len(idx) == len(df)
        assert stats[a].counts.sum() == 150


def test_min_goes_to_first_bin_and_max_to_last(df, stats):
    for a in ATTRIBUTES:
        v = df[a].to_numpy()
        idx = stats[a].binning.index
        assert set(idx[v == v.min()]) == {1}
        assert set(idx[v == v.max()]) == {10}


def test_value_on_interior_edge_goes_to_upper_bin():
    edges = make_edges(2.0, 4.4, 10)  # width 0.24 -> edge e_5 = 3.2 exactly
    assert edges[5] == pytest.approx(3.2, abs=1e-12)
    assert assign_bins(np.array([3.2]), edges)[0] == 6  # [3.20, 3.44) is r_6
    assert assign_bins(np.array([3.19]), edges)[0] == 5
    assert assign_bins(np.array([4.4]), edges)[0] == 10  # maximum is included in the last bin


def test_known_edge_cases_in_real_data(df, stats):
    # SW: 6.1, SL: 3.2, PL: 1.3 all sit on edge e_5 and must land in r_6
    for a, v in [("SW", 6.1), ("SL", 3.2), ("PL", 1.3)]:
        idx = stats[a].binning.index[np.isclose(df[a].to_numpy(), v)]
        assert len(idx) > 0
        assert set(idx.tolist()) == {6}


def test_quantise_matches_numpy_histogram(df):
    for a in ATTRIBUTES:
        v = df[a].to_numpy()
        b = quantise(v, a)
        np_counts, np_edges = np.histogram(v, bins=10, range=(v.min(), v.max()))
        ours = np.bincount(b.index - 1, minlength=10)
        assert np.array_equal(ours, np_counts)
        assert np.allclose(b.edges, np_edges, atol=10**-EDGE_DECIMALS)


# ----------------------------------------------------------------- probabilities
def test_class_totals_and_priors(stats):
    for s in stats.values():
        assert np.array_equal(s.n_class, [50, 50, 50])
        assert np.allclose(s.prior, 1 / 3)


def test_normalisation(stats):
    for s in stats.values():
        c = normalisation_checks(s)
        assert c["sum_counts"] == 150
        assert c["sum_joint"] == pytest.approx(1.0)
        assert c["sum_prior"] == pytest.approx(1.0)
        assert c["max_abs_row_sum_likelihood_minus_1"] < 1e-12
        assert c["sum_evidence"] == pytest.approx(1.0)
        assert c["max_abs_col_sum_posterior_minus_1"] < 1e-12


def test_joint_equals_likelihood_times_prior(stats):
    for s in stats.values():
        assert np.allclose(s.joint, s.likelihood * s.prior[:, None])


def test_bayes_formula_matches_direct_posterior(stats):
    for s in stats.values():
        defined = s.n_bin > 0
        assert np.allclose(s.posterior_bayes[:, defined], s.posterior[:, defined], atol=1e-12)
        assert np.all(np.isnan(s.posterior[:, ~defined]))
        assert np.all(np.isnan(s.posterior_bayes[:, ~defined]))


def test_evidence_from_total_probability_equals_marginal(stats):
    for s in stats.values():
        total_prob = (s.likelihood * s.prior[:, None]).sum(axis=0)
        assert np.allclose(total_prob, s.evidence)


def test_bayes_table_even_bins(stats):
    for s in stats.values():
        t = s.bayes_table(s.even_bins)
        assert sorted(t["bin"].unique()) == [2, 4, 6, 8, 10]
        assert len(t) == 15
        assert t["|diff|"].fillna(0).max() < 1e-12


def test_known_counts_spot_checks(stats):
    # Hand-verified entries of the joint histogram (see Appendix B of the report).
    assert stats["PW"].counts[0, 0] == 37  # Setosa in r_1 of PW
    assert stats["PW"].n_bin[2] == 0  # r_3 of PW is empty
    assert stats["PL"].counts[0, 0] == 41  # Setosa in r_1 of PL
    assert stats["SW"].counts[1, 3] == 16  # Virginica in r_4 of SW
