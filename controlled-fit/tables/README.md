# Numerical tables

| Files | Quantities |
|---|---|
| [scored-rows](scored-rows.csv), [DY spectra](dy-fitted-curves.csv), [SIDIS spectra](sidis-fitted-curves.csv) | Scored row order, source-bin IDs, and predicted central values and extrema across the ensemble. Absolute SIDIS predictions are in nb GeV⁻³. COMPASS fits use ratios to their respective first bins. |
| [proton curves](proton-curves.csv), [surfaces](proton-surfaces.csv) | Signed x f₁ in GeV⁻² versus partonic kT in GeV. The surface covers 32 x values at Q = 2.29 GeV. The final color column gives the relative 68% half-width with the denominator floor defined in Fig. 7. |
| [impact curves](impact-curves.csv), [boundary curves](boundary-curves.csv), [soft kernel](soft-kernel.csv) | Dimensionless single-leg transforms, neural boundary factors and the common nonperturbative kernel. Transverse separation is in GeV⁻¹. |
| [collinear curves](collinear-curves.csv), [pion member peaks](pion-member-peaks.csv), [pion percentiles](pion-percentiles.csv) | Direct proton PDF and positive-pion FF response at fixed weights. The outgoing z D₁ is a density per unit partonic transverse area. |
| [finite-library closure](closure-generators.csv), [continuous closure](closure-trajectory.csv) | Generator discrimination and progression of scores, proton peaks and soft-kernel recovery. Each continuous-closure row after initialization is an independently reviewed endpoint. |

The experiment sampled four independent fluctuations. Identifiers in the two experimental-width columns select the two starting fits used with those common fluctuations. The 22 central-data starts and the experimental draws describe distinct sources of variation. Each [checkpoint](../ensemble/index.csv) contains a 1,570-element parameter vector (`theta`), the 828 underlying model outputs (`raw`) and the 764 predictions in the scored row order (`prediction`).
