import numpy as np


def convert_to_namedtuple(dictionary, name="GenericNamedTuple"):
    """Converts a dictionary to a named tuple."""
    from collections import namedtuple

    return namedtuple(name, list(dictionary.keys()))(**dictionary)


class XmaxSimple(object):
    """Class implementing the Xmax approximation as in arXiv:1301.6637"""

    EPOS = {
        "X0": 809.7,  # +- 0.3  # g cm**-2
        "D": 62.2,  # +- 0.5  # g cm**-2
        "xi": 0.78,  # +- 0.24 # g cm**-2
        "delta": 0.08,  # +- 0.21 # g cm**-2
        "p0": 3279,  # +- 51   # g**2 cm**-4
        "p1": -47,  # +- 66   # g**2 cm**-4
        "p2": 228,  # +- 108  # g**2 cm**-4
        "a0": -0.461,  # +- 0.006
        "a1": -0.0041,  # +- 0.0016
        "b": 0.059,  # +- 0.002
        "E0": 1e10,  # GeV
    }
    EPOS = convert_to_namedtuple(EPOS, name="EPOS")

    Sybill = {
        "X0": 795.1,  # +- 0.3  # g cm**-2
        "D": 57.7,  # +- 0.5  # g cm**-2
        "xi": -0.04,  # +- 0.24 # g cm**-2
        "delta": -0.04,  # +- 0.21 # g cm**-2
        "p0": 2785,  # +- 46   # g**2 cm**-4
        "p1": -364,  # +- 58   # g**2 cm**-4
        "p2": 152,  # +- 93   # g**2 cm**-4
        "a0": -0.368,  # +- 0.008
        "a1": -0.0049,  # +- 0.0023
        "b": 0.039,  # +- 0.002
        "E0": 1e10,  # GeV
    }
    Sybill = convert_to_namedtuple(Sybill, name="Sybill")

    QGSJet01 = {
        "X0": 774.2,  # +- 0.3  # g cm**-2
        "D": 49.7,  # +- 0.5  # g cm**-2
        "xi": -0.30,  # +- 0.24 # g cm**-2
        "delta": 1.92,  # +- 0.21 # g cm**-2
        "p0": 3852,  # +- 55   # g**2 cm**-4
        "p1": -274,  # +- 70   # g**2 cm**-4
        "p2": 169,  # +- 116  # g**2 cm**-4
        "a0": -0.451,  # +- 0.006
        "a1": -0.0020,  # +- 0.0016
        "b": 0.057,  # +- 0.001
        "E0": 1e10,  # GeV
    }
    QGSJet01 = convert_to_namedtuple(QGSJet01, name="QGSJet01")

    QGSJetII = {
        "X0": 781.8,  # +- 0.3  # g cm**-2
        "D": 45.8,  # +- 0.5  # g cm**-2
        "xi": -1.13,  # +- 0.24 # g cm**-2
        "delta": 1.71,  # +- 0.21 # g cm**-2
        "p0": 3163,  # +- 49   # g**2 cm**-4
        "p1": -237,  # +- 61   # g**2 cm**-4
        "p2": 60,  # +- 100  # g**2 cm**-4
        "a0": -0.386,  # +- 0.007
        "a1": -0.0006,  # +- 0.0021
        "b": 0.043,  # +- 0.002
        "E0": 1e10,  # GeV
    }
    QGSJetII = convert_to_namedtuple(QGSJetII, name="QGSJetII")

    # -------------------------------------------------------------
    # Note JH: The folling 3 parameter sets are Auger internal
    #          Check for permission before using in publications
    # -------------------------------------------------------------

    Sibyll23 = {
        "X0": 824.3,  # +- 0.2  # g cm**-2
        "D": 58.4,  # +- 0.2  # g cm**-2
        "xi": -0.38,  # +- 0.08 # g cm**-2
        "delta": 0.59,  # +- 0.06 # g cm**-2
        "p0": 3810,  # +- 27  # g**2 cm**-4
        "p1": -405,  # +- 30   # g**2 cm**-4
        "p2": 125,  # +- 23  # g**2 cm**-4
        "a0": -0.406,  # +- 0.003
        "a1": -0.0016,  # +- 0.0006
        "b": 0.047,  # +- 0.001
        "E0": 1e10,  # GeV
    }
    Sibyll23 = convert_to_namedtuple(Sibyll23, name="Sibyll23")

    EPOSLHC = {
        "X0": 806.0,  # +- 0.3  # g cm**-2
        "D": 56.3,  # +- 0.2  # g cm**-2
        "xi": 0.35,  # +- 0.12 # g cm**-2
        "delta": 1.04,  # +- 0.10 # g cm**-2
        "p0": 3269,  # +- 39  # g**2 cm**-4
        "p1": -305,  # +- 42   # g**2 cm**-4
        "p2": 124,  # +- 32  # g**2 cm**-4
        "a0": -0.460,  # +- 0.005
        "a1": -0.0006,  # +- 0.0007
        "b": 0.058,  # +- 0.001
        "E0": 1e10,  # GeV
    }
    EPOSLHC = convert_to_namedtuple(EPOSLHC, name="EPOSLHC")

    QGSJetII04 = {
        "X0": 790.1,  # +- 0.3  # g cm**-2
        "D": 54.2,  # +- 0.2  # g cm**-2
        "xi": -0.42,  # +- 0.12 # g cm**-2
        "delta": 0.69,  # +- 0.10 # g cm**-2
        "p0": 3688,  # +- 41  # g**2 cm**-4
        "p1": -428,  # +- 42   # g**2 cm**-4
        "p2": 51,  # +- 32  # g**2 cm**-4
        "a0": -0.394,  # +- 0.005
        "a1": 0.0013,  # +- 0.0009
        "b": 0.045,  # +- 0.001
        "E0": 1e10,  # GeV
    }
    QGSJetII04 = convert_to_namedtuple(QGSJetII04, name="QGSJetII04")

    # -------------------------------------------------------------
    # FLUKA-Xmax: XmaxSimple-form fit to Anatoli's per-species FLUKA
    # shower simulations. v4 dataset: 15 data points,
    # A in {1, 4, 14, 28, 56, 130, 208},
    # E in {5.6e18, 2.8e19, 5.6e19, 1.12e20} eV.
    # Mean form is identical to EPOS-LHC / Sibyll-2.3d / QGSJet-II-04.
    # Variance form differs:
    #
    #     sigma^2_proton(E) = exp( p0 + p1 * eps + p2 * eps^2 )
    #     eps = log10(E / E0),   E0 = 1e19 eV.
    #
    # The exp form is positive-definite at every energy, which the
    # ordinary additive quadratic (other HIMs above) is not by
    # construction.
    #
    # XmaxSimple.get_var_Xmax dispatches on the ``variance_form``
    # field below; other HIM namedtuples have no such field and fall
    # through getattr() to the legacy ``quadratic`` form.
    #
    # v4 refit: UH-UHECR-Fluka-Prince/runs/2026-05-14_fluka-xmax-fit-v4/.
    # Adds 14N@5.6e18 (n=1715) and 130Te@5.6e18 (n=192) to the v3 set,
    # plus refreshed-statistics p / 4He / 208Pb @5.6e18 -- bringing
    # low-E (logE=18.748) coverage to 6 species spanning A in
    # {1, 4, 14, 56, 130, 208}.
    #
    # The variance fit uses 15 FLUKA data points + a 49-point
    # HIM-consensus weak prior on sigma^2(Xmax). Prior grid:
    # (logE, A) in {18.0, 18.5, ..., 21.0} x {1, 4, 14, 28, 56, 130,
    # 208}; target = mean of XmaxSimple.{EPOSLHC, Sibyll23, QGSJetII04}
    # sigma(Xmax). **Prior relaxed from sigma=10 (v3) to sigma=20**:
    # the new low-E points constrain p2 to within ~1 sigma of zero
    # data-only, so the prior can be weakened two-fold without
    # changing the fit. At sigma=20: p2 = -0.044 +- 0.056 (1 sigma
    # from zero, "no curvature" verdict), sigma_p(logE=21) = 40.5
    # g/cm^2 (vs HIM-mean ~57; prior is anchoring high-E *level*,
    # not curvature). min shape factor over the (logE in [18,21],
    # A in [1,208]) box = 0.044 -- strictly positive.
    #
    # Prior-strength sweep (15 pts):
    #   sigma=inf (data) : p2 = -0.058 +- 0.058  sigma_p(21) = 39.7
    #   sigma=20  (WIRED): p2 = -0.044 +- 0.056  sigma_p(21) = 40.5
    #   sigma=10  (v3)   : p2 = -0.011 +- 0.049  sigma_p(21) = 42.6
    #   sigma=5          : p2 = +0.048 +- 0.034  sigma_p(21) = 47.4
    #   sigma=3          : p2 = +0.078 +- 0.022  sigma_p(21) = 51.4
    # Data-only and sigma=20 are statistically indistinguishable;
    # sigma=10 visibly pulls p2 to zero. Going below 5 over-curves.
    #
    # Authoritative notebook + raw FLUKA points live in
    # prince-fluka-utils/{notebooks/fit_fluka_xmax.ipynb,
    # data/fluka-xmax/}. Both should be kept in sync with this
    # parameter set when new FLUKA points land.
    # -------------------------------------------------------------
    FLUKA = {
        "X0":    843.6219, # +-  0.6365  # g cm**-2
        "D":      67.0084, # +-  1.0408  # g cm**-2
        "xi":      0.4777, # +-  0.5620  # g cm**-2
        "delta":   0.2818, # +-  0.2674  # g cm**-2
        # Variance: sigma^2_p(E) = exp(p0 + p1*eps + p2*eps^2).
        # Joint fit on 15 FLUKA points + 49-point HIM-consensus prior
        # (sigma_prior = 20 g/cm^2 -- relaxed from v3's 10; see
        # comment block above). Fit quality on the 15 FLUKA points
        # only: chi^2(sigma^2) = 25.9 (dof_data = 9), RMS Delta sigma
        # = 1.09 g/cm^2, max |Delta sigma| = 2.33 g/cm^2.
        # Mean fit (X0..delta) is FLUKA-only (no prior on the mean):
        # chi^2_mean = 106.2 (dof = 11), RMS Delta <X> = 2.13 g/cm^2,
        # max |Delta <X>| = 4.52 g/cm^2 -- XmaxSimple's linear-in-lnA
        # form is the bottleneck once A coverage spans {1, 4, 14, 56,
        # 130, 208} at fixed low logE.
        "p0":      8.0336, # +-  0.0222  # log(g**2 cm**-4)
        "p1":     -0.2265, # +-  0.0476
        "p2":     -0.0442, # +-  0.0558  -- ~1 sigma from zero, data-driven
        "a0":     -0.3362, # +-  0.0037
        "a1":      0.0018, # +-  0.0010
        "b":       0.0298, # +-  0.0007
        "E0":      1e10,   # GeV  (== 10^19 eV)
        "variance_form": "expquad",
    }
    FLUKA = convert_to_namedtuple(FLUKA, name="FLUKA")

    # Per-HIM ΔXmax shifts measured by the Pierre Auger Observatory in the
    # energy range 10^18.5 to 10^19.0 eV using the 2D (S(1000), Xmax) hybrid
    # template fit. Source: PRD 109, 102001 (2024) Table III — bibkey
    # PierreAuger:2024neu. Values are in g cm^-2; stat and sys are
    # asymmetric (up/low) per the published table.
    #
    # Keys correspond to the optimizer's ``xmax_model`` strings.
    AUGER_2024_DXMAX = {
        "epos": {
            "model": "EPOS-LHC",
            "central": 22.0,
            "stat_up": 3.0,
            "stat_low": 3.0,
            "sys_up": 11.0,
            "sys_low": 14.0,
        },
        "qgsjet": {
            "model": "QGSJet-II-04",
            "central": 47.0,
            "stat_up": 2.0,
            "stat_low": 1.0,
            "sys_up": 9.0,
            "sys_low": 11.0,
        },
        "sibyll": {
            "model": "Sibyll-2.3d",
            "central": 29.0,
            "stat_up": 2.0,
            "stat_low": 2.0,
            "sys_up": 10.0,
            "sys_low": 13.0,
        },
    }

    @classmethod
    def auger_2024_dxmax_prior(cls, xmax_model):
        """Return the Auger-2024 ΔXmax prior for one HIM as
        ``(central, sigma_up, sigma_low)`` in g cm^-2.

        ``sigma_up`` / ``sigma_low`` are stat ⊕ sys in quadrature on each
        side. Use these as the (asymmetric) Gaussian prior width on a
        floated ``auger_dxmax`` nuisance parameter that shifts the model
        ⟨Xmax⟩ — see :class:`UHECROptimizer`.
        """
        try:
            p = cls.AUGER_2024_DXMAX[xmax_model]
        except KeyError:
            raise KeyError(
                "No Auger-2024 ΔXmax measurement for xmax_model={!r}; "
                "supported: {}".format(
                    xmax_model, sorted(cls.AUGER_2024_DXMAX)
                )
            )
        sigma_up = float(np.hypot(p["stat_up"], p["sys_up"]))
        sigma_low = float(np.hypot(p["stat_low"], p["sys_low"]))
        return float(p["central"]), sigma_up, sigma_low

    def __init__(self, model=None):
        if model is None:
            self.model = self.EPOSLHC
        else:
            self.model = model

    def get_mean_Xmax(self, mean_lnA, E, f_p=None):
        """Returns the mean X_max at energy E for mass number A (``f_p`` is not used)"""
        m = self.model

        # following ref eq. (2.1)
        Xmax_proton = m.X0 + m.D * np.log10(E / m.E0)
        # following ref eq. (2.5)
        fE = m.xi - m.D / np.log(10) + m.delta * np.log10(E / m.E0)

        # following ref eq. (2.6)
        return Xmax_proton + fE * mean_lnA

    def get_sigma2_Xmax_old(self, mean_lnA, sigma2_lnA, E):
        """Returns the squared standard deviation of X_max at energy E for mass number A"""
        mean_lnA2 = sigma2_lnA + mean_lnA**2
        m = self.model

        # following ref eq. (2.5)
        fE = m.xi - m.D / np.log(10) + m.delta * np.log10(E / m.E0)

        # following ref eq. (2.9)
        sigma2_proton = (
            m.p0 + m.p1 * np.log10(E / m.E0) + m.p2 * np.log10(E / m.E0) ** 2
        )
        a = m.a0 + m.a1 * np.log10(E / m.E0)

        # following ref eq. (2.11)
        mean_sigma2_sh = sigma2_proton * (1 + a * mean_lnA + m.b * mean_lnA2)

        # following ref eq. (2.7)
        return mean_sigma2_sh + fE**2 * sigma2_lnA, mean_sigma2_sh

    def get_var_Xmax(self, mean_lnA, var_lnA, E, f_p=None):
        """Returns the squared standard deviation of X_max at energy E for mass number A (``f_p`` is not used)"""
        m = self.model

        # following ref eq. (2.5)
        fE = m.xi - m.D / np.log(10) + m.delta * np.log10(E / m.E0)

        # following ref eq. (2.9) — variance proton-baseline.
        # The legacy form (EPOS-LHC, Sibyll-2.3d, QGSJet-II-04) is an
        # additive quadratic in eps = log10(E / E0). XmaxSimple.FLUKA
        # carries variance_form="expquad", in which (p0, p1, p2) are
        # the coefficients of an exponentiated quadratic — positive at
        # every energy by construction. Other namedtuples have no such
        # field; getattr falls through to "quadratic".
        eps = np.log10(E / m.E0)
        if getattr(m, "variance_form", "quadratic") == "expquad":
            var_proton = np.exp(m.p0 + m.p1 * eps + m.p2 * eps**2)
        else:
            var_proton = m.p0 + m.p1 * eps + m.p2 * eps**2
        a = m.a0 + m.a1 * eps

        # following ref eq. (2.11)
        mean_lnA2 = var_lnA + mean_lnA**2
        mean_var_sh = var_proton * (1 + a * mean_lnA + m.b * mean_lnA2)

        # following ref eq. (2.7)
        return mean_var_sh + fE**2 * var_lnA, mean_var_sh


class XmaxSplit(object):
    """⟨Xmax⟩ and σ²(Xmax) with separate protons, for protons and nuclei at lg(E/eV) = 17-20.

    With y = ln A and eps = log10(E / 1e10 GeV)::

        A = 1:  mean = c0 + c1 eps + c2 eps²                        var = s0 + s1 eps + s2 eps²
        A > 1:  mean = m0 + m1 eps + m2 eps² + (m3 + m4 eps) y
                var  = n0 + n1 eps + n2 eps² + (n3 + n4 eps) y + (n5 + n6 eps) y²

    Derivation, simulation and accuracy: docs/xmax_split.md.

    Parameters
    ----------
    model : dict
        ``{"p_mean": c, "p_var": s, "A_mean": m, "A_var": n}``, e.g. ``XmaxSplit.EPOSLHCR``.
    """

    EPOSLHCR = {
        "p_mean": [828.236, 56.6838, 0.307786],
        "p_var": [3976.94, -280.258, 311.374],
        "A_mean": [830.644, 51.1166, -2.06987, -24.6701, 1.90427],
        "A_var": [3222.7, -684.191, -1.21781, -1215.89, 296.818, 134.169, -35.5069],
    }
    Sibyll23e = {
        "p_mean": [819.174, 59.5246, 0.238916],
        "p_var": [3968.73, -318.839, 164.054],
        "A_mean": [820.42, 57.3306, -0.702645, -26.2727, 0.534184],
        "A_var": [3103.57, -486.796, 16.9954, -1010.74, 147.147, 88.3453, -10.2326],
    }
    SibyllStar = {
        "p_mean": [814.436, 57.408, -0.0637601],
        "p_var": [3875.73, -336.933, 177.88],
        "A_mean": [816.092, 55.8692, -0.927925, -25.2805, 0.829598],
        "A_var": [3171.38, -363.644, 20.2747, -1082.62, 53.5645, 102.626, 5.60265],
    }
    # Preliminary model version
    Sibyll2Star = {
        "p_mean": [831.744, 60.8876, -0.0651029],
        "p_var": [4117.9, -393.609, 142.716],
        "A_mean": [832.954, 57.948, -1.22196, -27.304, 1.24328],
        "A_var": [3183.19, -480.309, 3.63548, -1063.82, 124.488, 98.833, -4.45181],
    }
    E0 = 1e10  # GeV

    def __init__(self, model):
        self.model = model

    def _coefficients(self, E):
        """Proton mean and variance, coefficients of y^k of the mean and of the variance of nuclei."""
        e = np.log10(np.asarray(E) / self.E0)
        m, n = self.model["A_mean"], self.model["A_var"]
        return (
            np.polyval(self.model["p_mean"][::-1], e),
            np.polyval(self.model["p_var"][::-1], e),
            (m[0] + m[1] * e + m[2] * e**2, m[3] + m[4] * e),
            (n[0] + n[1] * e + n[2] * e**2, n[3] + n[4] * e, n[5] + n[6] * e),
        )

    def get_mean_Xmax(self, mean_lnA, E, f_p):
        """⟨Xmax⟩ of a mixture with mean ``mean_lnA`` (all particles) and number fraction ``f_p`` of A = 1."""
        mu_p, _, (a, b), _ = self._coefficients(E)
        return f_p * mu_p + (1 - f_p) * a + b * mean_lnA

    def get_var_Xmax(self, mean_lnA, var_lnA, E, f_p):
        """(σ²(Xmax) of the mixture, its shower-to-shower part ⟨σ²⟩)."""
        mu_p, var_p, (a, b), (c0, c1, c2) = self._coefficients(E)
        lnA2 = var_lnA + mean_lnA**2
        shower = f_p * var_p + (1 - f_p) * c0 + c1 * mean_lnA + c2 * lnA2
        mean2 = f_p * mu_p**2 + (1 - f_p) * a**2 + 2 * a * b * mean_lnA + b**2 * lnA2
        return shower + mean2 - self.get_mean_Xmax(mean_lnA, E, f_p) ** 2, shower


def xmax_model(name):
    """Xmax model object for an ``xmax_model`` string of the fit classes."""
    models = {
        "epos": (XmaxSimple, "EPOSLHC"),
        "qgsjet": (XmaxSimple, "QGSJetII04"),
        "sibyll": (XmaxSimple, "Sibyll23"),
        "fluka": (XmaxSimple, "FLUKA"),
        "epos-lhcr": (XmaxSplit, "EPOSLHCR"),
        "sibyll23e": (XmaxSplit, "Sibyll23e"),
        "sibyll-star": (XmaxSplit, "SibyllStar"),
        "sibyll-2star": (XmaxSplit, "Sibyll2Star"),
    }
    if name not in models:
        raise ValueError("Unsupported xmax_model={!r}; choose {}".format(name, "/".join(models)))
    cls, params = models[name]
    return cls(model=getattr(cls, params))


class XmaxGumble(object):
    """Class implementing the Xmax approximation as in arXiv:1305.2331"""

    # tuples are for each model (a0, a1, a2, b0, b1, b2, c0, c1, c2)
    QGSJetII = {
        "mu": (758.444, -10.692, -1.253, 48.892, 0.02, 0.179, -2.346, 0.348, -0.086),
        "sigma": (39.033, 7.452, -2.176, 4.390, -1.688, 0.170),
        "lambda": (0.857, 0.686, -0.040, 0.179, 0.076, -0.0130),
    }
    QGSJetII04 = {
        "mu": (761.383, -11.719, -1.372, 57.344, -1.731, 0.309, -0.355, 0.273, -0.137),
        "sigma": (35.221, 12.335, -2.889, 0.307, -1.147, 0.271),
        "lambda": (0.673, 0.694, -0.007, 0.060, -0.019, 0.017),
    }
    Sibyll21 = {
        "mu": (770.104, -15.873, -0.960, 58.668, -0.124, -0.023, -1.423, 0.977, -0.191),
        "sigma": (31.717, 1.335, -0.601, -1.912, 0.007, 0.086),
        "lambda": (0.683, 0.278, 0.012, 0.008, 0.051, 0.003),
    }
    Epos199 = {
        "mu": (780.013, -11.488, -1.906, 61.911, -0.098, 0.038, -0.405, 0.163, -0.095),
        "sigma": (28.853, 8.104, -1.924, -0.083, -0.961, 0.215),
        "lambda": (0.538, 0.524, 0.047, 0.009, 0.023, 0.010),
    }
    EposLHC = {
        "mu": (775.589, -7.047, -2.427, 57.589, -0.743, 0.214, -0.820, -0.169, -0.027),
        "sigma": (29.403, 13.553, -3.154, 0.096, -0.961, 0.150),
        "lambda": (0.563, 0.711, 0.058, 0.039, 0.067, -0.004),
    }
    E_ref = 1e10  # GeV, the same for all the models

    def __init__(self, model=None):
        if model is None:
            self.model = self.EposLHC
        else:
            self.model = model

        self.p = self.get_poly_params()

    def get_poly_params(self):
        """get the p1,p2,p3 params as in eq. (3.4 - 3.6)"""
        pmodel = {}
        for key in self.model:
            coeff = self.model[key]
            # print key
            if key == "mu":
                a = coeff[0:3]
                b = coeff[3:6]
                c = coeff[6:9]
                p0 = np.poly1d(a[::-1])
                p1 = np.poly1d(b[::-1])
                p2 = np.poly1d(c[::-1])
                # print a, b, c
                # print p0
                # print p1
                # print p2
                pmodel[key] = (p0, p1, p2)
            else:
                a = coeff[0:3]
                b = coeff[3:6]
                p0 = np.poly1d(a[::-1])
                p1 = np.poly1d(b[::-1])
                # print a, b
                # print p0
                # print p1
                pmodel[key] = (p0, p1)
        return pmodel

    def get_gumble_params(self, A, E):
        egrid = np.log10(E / self.E_ref)
        lnA = np.log(A)

        p = self.p["mu"]
        mu = p[0](lnA) + p[1](lnA) * egrid + p[2](lnA) * egrid**2

        p = self.p["sigma"]
        sigma = p[0](lnA) + p[1](lnA) * egrid

        p = self.p["lambda"]
        lamb = p[0](lnA) + p[1](lnA) * egrid

        return mu, sigma, lamb
