# Scientific scripts and inputs

The executable [NumPy checkpoint reader](../scripts/evaluate_fit.py), [ensemble check](../scripts/check_results.py) and [closure plot](../scripts/plot_closure.py) work with the files in this repository. The reader was also checked against all six archived light-flavor incoming-proton and outgoing-pion boundary curves at both published slices, across 241 radial nodes and all 22 solutions. The largest absolute boundary difference was below 10⁻¹³.

The directories below contain the research scripts for the manuscript calculation. The [source index](provenance.csv) records the originating revision and original file hash for each. Absolute workstation paths in these copies are expressed through environment variables. The numerical definitions, parameter vectors and fit selection are preserved.

| Calculation | Script entry points |
|---|---|
| Central fit | [Seed construction](fit/analysis/measured-joint/ensemble_seed.py), [joint fit](fit/analysis/measured-joint/uds_fresh_fit.py), [boundary widths](fit/analysis/measured-joint/uds_width.py), [objective and step control](fit/analysis/measured-joint/guard_fit.py), [reference penalty](fit/analysis/measured-joint/reference.py) |
| Independent endpoint evaluation | [Numerical checks](fit/analysis/measured-joint/whole_guard.py), [endpoint review](review/analysis/measured-joint/uds_review.py) |
| Experimental response | [Correlated draws](uncertainty/analysis/experimental-replicas/replicas.py), [paired refits and controls](uncertainty/analysis/experimental-replicas/refit.py) |
| Collinear response | [PDF and FF member matching and transforms](uncertainty/analysis/preliminary-members/evaluate.py) |
| Closure | [Finite-library tests](validation/analysis/prd-validation/library.py), [continuous injection](validation/analysis/prd-validation/closure.py), [continuation](validation/analysis/prd-validation/continue_closure.py), [trajectory export](validation/analysis/prd-validation/closure_trajectory.py) |
| Distributions and figures | [Impact-parameter distributions](validation/analysis/prd-bspace/export.py), [proton surfaces](validation/analysis/prd-validation/surfaces.py), [plot and table scripts](figures/) |

### Inputs for full refitting

The research drivers use the study's versioned fitting library, experimental covariance and row mapping, coefficient and quadrature operators, DY reference curves, and PDF and FF grids. The publication distributes fitted outputs and analysis source. The historical execution archives, third-party grids and operator binaries are stored separately. Setting an environment variable alone does not install these numerical inputs.

For a workstation with the corresponding research inputs, `TMD_ARCHIVE` denotes the root containing the archived staging and implementation trees, `TMD_STUDY` is the scientific checkout with its operator files, `TMD_CHECKOUTS` contains related validation checkouts, and `TMD_DY_STUDY` contains the DY-only reference analysis. Revision and file checks in the original drivers identify their required parents. The manuscript specifies the physical prescriptions independently of those local storage conventions.
