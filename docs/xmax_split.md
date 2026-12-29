# ⟨Xmax⟩ and σ(Xmax) with separate protons (`XmaxSplit`)

Code: `prince_analysis_tools/xmax.py`. Selected with `xmax_model="epos-lhcr"` (EPOS LHC-R), `"sibyll23e"`
(Sibyll 2.3e), `"sibyll-star"` (Sibyll★ 2.3e, mixed) or `"sibyll-2star"` (Sibyll★★ 2.3e, preliminary model version).

## Form

With y = ln A and ε = lg(E / 10¹⁹ eV):

    A = 1:  ⟨Xmax⟩ = c0 + c1 ε + c2 ε²                       σ² = s0 + s1 ε + s2 ε²
    A > 1:  ⟨Xmax⟩ = m0 + m1 ε + m2 ε² + (m3 + m4 ε) y
            σ² = n0 + n1 ε + n2 ε² + (n3 + n4 ε) y + (n5 + n6 ε) y²

The form of arXiv:1301.6637 (`XmaxSimple`) has no ε² term in ⟨Xmax⟩ and puts protons and nuclei on one
parabola of σ² in y. The simulated nuclei are curved in energy, and protons lie above the σ² curve of the nuclei.

Both moments are polynomials in y and y = 0 for protons. The moments of a mixture therefore follow from
⟨y⟩, ⟨y²⟩ (over all particles) and the number fraction f_p of nucleons, with a = m0 + m1 ε + m2 ε²,
b = m3 + m4 ε and the coefficients n of y^k at fixed ε written as n̂_k:

    ⟨Xmax⟩ = f_p μ_p + (1 − f_p) a + b ⟨y⟩
    ⟨σ²⟩   = f_p σ_p² + (1 − f_p) n̂_0 + n̂_1 ⟨y⟩ + n̂_2 ⟨y²⟩
    ⟨μ²⟩   = f_p μ_p² + (1 − f_p) a² + 2ab ⟨y⟩ + b² ⟨y²⟩
    σ²(Xmax) = ⟨σ²⟩ + ⟨μ²⟩ − ⟨Xmax⟩²

## Simulation

Monte Carlo above 10⁻² E0 (with LPM effect) coupled to MCEq, zenith angle 60°, Xmax at the maximum of dE/dX.
lg(E/eV) = 17–20 in steps of 0.5 with 3000 p and 2000 He, N, Fe showers per point; Li and Si with 4000
showers at lg E = 18 and 19.5. The depth of the first interaction enters with its known exponential
distribution instead of the sampled one. Sibyll★ uses Sibyll 2.3e below 10⁻² E0; Sibyll★★ is used
at all energies.

## Accuracy

Simulation minus parametrization, rms (largest), g/cm²:

| | ⟨Xmax⟩ | χ²/ndf | σ(Xmax) | χ²/ndf |
|---|---|---|---|---|
| EPOS LHC-R | 0.5 (1.0) | 20.4/24 | 0.7 (1.6) | 57.3/22 |
| Sibyll★ | 0.7 (2.0) | 30.5/24 | 0.6 (1.5) | 32.1/22 |
| Sibyll★★ | 0.6 (1.5) | 25.6/24 | 0.5 (1.0) | 30.5/22 |
| Sibyll 2.3e | 0.7 (1.6) | 29.5/24 | 0.5 (1.4) | 31.9/22 |

A fit to p, He, N and Fe alone predicts Li and Si within 1.0 in ⟨Xmax⟩ and 1.9 in σ.

Sibyll★★ gives a deeper ⟨Xmax⟩ than Sibyll 2.3e by 7 (p) and −1 (Fe) at lg E = 17 and by 14 (p) and 12 (Fe) at
lg E = 20; σ differs by less than 2.5. It has not been compared with CONEX or CORSIKA.

At lg E = 17.5–19.5 the EPOS LHC-R and Sibyll 2.3e points agree with the CONEX parametrization of
arXiv:2602.18118 within −3.6…+4.3 in ⟨Xmax⟩ and 2.3 in σ. Protons at lg E = 20 are 5–6 above it in both
moments.

Outside lg E = 17–20 the quadratic terms are extrapolated. No ΔXmax prior (`apply_auger_xmax_shift`) is
defined for these models.
