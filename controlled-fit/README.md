# Controlled global fit · December 2026

**Ishara Fernando and Dustin Keller, University of Virginia.** We fitted 293 Drell–Yan and 471 semi-inclusive deep-inelastic scattering measurements. The central comparison uses 22 independent solutions at comparable agreement with experiment, near χ²/N = 1.61. All 22 fitted parameter vectors, their predictions and the tabulated manuscript results are available here. [Manuscript PDF](manuscript/manuscript.pdf) · [Editable manuscript and figures](manuscript/) · [Overleaf ZIP](manuscript/overleaf.zip)

## Data and calculation

The parent sample consists of the 8,059 measurements fitted by PV17 after its published cuts. We retain all its DY measurements and apply two further SIDIS cuts, Q ≥ 2 GeV and qT/Q < 0.30, where qT = PhT/z. Of the 472 surviving SIDIS points, the calculation gave a negative multiplicity in tests for one deuteron K⁻ point. Omitting that point leaves 251 HERMES multiplicities and 220 COMPASS ratios. The 64 additional COMPASS first bins give the denominators, bringing the raw prediction count to 828. Shared denominators induce correlations among the ratios. Absolute DY normalizations use the fixed reference in the likelihood, and the eight D0 Run II bins have one profiled shape normalization. The 764 in χ²/N counts measurements. [Ordered scored rows and denominator IDs](tables/scored-rows.csv) · [PV17 data selection](https://arxiv.org/abs/1703.10157)

The fit uses our own matching prescription. The resummed term has regional massless N³LL evolution and NNLO small-b matching. DY includes the fixed-order and singular terms through order αs²; finite heavy-mass threshold terms are omitted. In SIDIS the positive-recoil contribution and its overlap are included through order αs, with NLO inclusive DIS. We use MSHT20 proton PDFs, NNFF1.0 pion FFs and HAPS kaon and unidentified-hadron FFs. Sections II–IV of the manuscript give the cuts, units, covariance, scale and recoil profiles, and observable-level formulae. [Full calculation](manuscript/main.tex)

The 1,570 fitted parameters describe incoming and outgoing nonperturbative boundaries and a common 73-parameter soft contribution to the Collins–Soper kernel. The perturbative evolution and hard factors are fixed. The monotone boundary parametrization includes large-distance damping and an incoming reference penalty. A damped Gauss–Newton fit enforces positivity on complete observables and compares independent integration rules. Of 24 registered initializations, 22 yielded reviewed endpoints for the matched-score comparison. The score excludes regularization. The selected points establish comparable descriptions of the data; formal convergence of all starts remains open. [Checkpoint index and individual scores](ensemble/index.csv) · [Fit and review source](source/README.md)

## What the fit determines

| Test | Result |
|---|---|
| Measured spectra | For the representative fit, χ²/N is 0.90 for SIDIS and 2.76 for DY. The mean across starts undershoots 190 of 203 fixed-target DY measurements before normalization shifts. |
| Proton at low partonic kT | At x = 0.254 and Q = 2.29 GeV the mean u and d peaks of x f₁ are 0.64 and 0.32 GeV⁻², with initialization standard deviations of 0.013 and 0.0031. At x ≈ 0.087 the relative spreads are much larger. |
| Noiseless continuous closure | From a different fitted initialization the synthetic-data χ²/N fell from 0.113 to 0.0095 over 1,822 accepted updates. The four tested u,d peaks finished 2–4% below their inputs. The soft kernel at b = 2 GeV⁻¹ went from an injected −0.388 to a recovered −0.500. The stop tested scores and low-kT proton profiles. This was one generator and one refit. |
| Finite set of alternatives | Among 22 candidate solutions, the data identified their generator in all 22 noiseless tests and 681 of 704 tests with correlated experimental fluctuations. |

The uncertainty estimates have different meanings. Initialization spread uses fixed measurements and collinear inputs. Four common experimental fluctuations were refitted from two starting solutions, with an unfluctuated control for each. These short refits give a preliminary experimental response that depends on the starting solution. The direct proton PDF and pion FF responses use 32 Hessian eigenvector pairs and 100 pion FF members with network weights fixed. Their feedback on the proton through a joint refit remains open. These sources are reported separately. [Numerical tables](tables/README.md) · [Closure trajectory](manuscript/figs/closure-trajectory.pdf) · [Proton surfaces](manuscript/figs/proton-surfaces.pdf)

## Reproduce the published comparisons

From a clone of this repository, using Python 3.11 or later:

```bash
cd controlled-fit
python -m pip install numpy matplotlib
python scripts/check_results.py
python scripts/evaluate_fit.py ensemble/MC10.npz --x 0.254 --z 0.334 --pid 2 --b 0 1 2 4
python scripts/plot_closure.py closure.pdf
```

The check verifies the hash of every endpoint, the parameter and prediction counts, positivity, the row inventory, and the tabulated ensemble means and percentiles for the two u boundaries and soft kernel. The reader evaluates dimensionless nonperturbative factors at b in GeV⁻¹. Full x f₁ and z D₁ require the matched collinear factors, evolution and Fourier transform. Those distributions in GeV⁻² are tabulated for the kinematics in the paper. A fresh fit requires the experimental likelihood, reference table and qualified operator and quadrature inputs described in the [source guide](source/README.md). The manuscript compiles independently with `latexmk -pdf main.tex` in [manuscript/](manuscript/).

## Expansion status

The 764-point fit is the reference for a staged expansion. The first planned test predicts 149 additional SIDIS measurements at Q ≥ 2 GeV and 0.30 ≤ qT/Q < 0.34 with the 22 saved fits. The candidate would contain 913 scored measurements and 74 COMPASS reference bins. A separate 261 measurements lie at lower Q within the original recoil cut. Their scale overlap at comparable x and z will test how well the data separate evolution from the two boundaries. Including both sets would give 1,174 points; another 104 lie in their intersection of newly opened kinematic ranges, giving 1,278 after qualification. These numbers describe proposed samples.

Larger recoil requires particular care. On the historical full-sample operator the fixed SIDIS terms imposed a χ²/N lower bound of 8.33. The order-αs² finite-recoil correction has been tested on two points. A broader extraction needs the matching overlap, denominator convention and numerical validity established over its chosen range. Separate comparisons on the original and added data will track changes in DY normalization pulls, signed low-kT u and d distributions, and the soft kernel.
