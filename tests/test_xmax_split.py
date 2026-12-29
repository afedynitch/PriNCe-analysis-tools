"""XmaxSplit: moments of a mixture from (f_p, <ln A>, V(ln A)) against the sum over its components."""
import numpy as np
import pytest

from prince_analysis_tools.xmax import xmax_model

A = np.array([1, 4, 7, 14, 28, 56])
F = np.array([0.3, 0.25, 0.05, 0.2, 0.1, 0.1])
E = np.logspace(8, 11, 7)


@pytest.mark.parametrize("name", ["epos-lhcr", "sibyll23e", "sibyll-star", "sibyll-2star"])
def test_mixture(name):
    m, y = xmax_model(name), np.log(A)
    mu = np.array([m.get_mean_Xmax(t, E, float(t == 0)) for t in y])
    var = np.array([m.get_var_Xmax(t, 0.0, E, float(t == 0))[0] for t in y])
    assert np.all(var > 0) and np.all(np.diff(mu, axis=0) < 0)
    mean = F @ mu
    total = F @ (var + mu**2) - mean**2
    y1, v1 = F @ y, F @ y**2 - (F @ y) ** 2
    np.testing.assert_allclose(m.get_mean_Xmax(y1, E, F[0]), mean)
    np.testing.assert_allclose(m.get_var_Xmax(y1, v1, E, F[0]), [total, F @ var])


def test_unknown_name():
    with pytest.raises(ValueError):
        xmax_model("epos-lhc-x")
