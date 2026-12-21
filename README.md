# nudge

Nudge estimates local weight, offset and response effects in `lme4` mixed models,
without refitting.

## Install

Install Git, Python 3.11+, and [R](https://cran.r-project.org/) 4.5+.
Both `R` and `Rscript` must be on your `PATH`.
The Python installation builds rpy2 against your R installation and needs a C
compiler and R development headers. On macOS, install Xcode Command Line Tools
with `xcode-select --install`. See the
[rpy2 installation guide](https://rpy2.github.io/doc/latest/html/overview.html#installation)
for platform requirements.

From a new folder:

```bash
git clone https://github.com/palmer-stats/nudge.git
cd nudge
Rscript requirements.R
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-binary=rpy2-rinterface .
```

`requirements.R` creates your personal R library and installs Matrix and lme4
there. Python dependencies are declared in [pyproject.toml](pyproject.toml).

Activate `.venv` again when opening a new terminal. For development,
`python -m pip install -r requirements.txt` installs the editable package with
its test, type-checking and plotting tools.

## First experiment

Run the [example](examples/first_experiment.py) in the activated environment:

```bash
python examples/first_experiment.py
```

It prints the three highest-ranked rows for the `Days` coefficient in
`sleepstudy` and predicts their joint 20% downweighting.

Rows are zero-based; `model.rows()` maps them to R row names.

## Use your own model

Save a fit in R with `saveRDS(fit, "model.rds")`, then load it:

```python
import nudge

model = nudge.prepare_sensitivity_model(rds_path="model.rds")
print(model.parameters("fixed"))
```

For pandas data, supply `formula=`, `data=`, and `family=`.

Supports Gaussian identity (ML), binomial logit, and Poisson log fits;
non-Gaussian models require `n_agq=0` or `1`.

See the [user guide](docs/sensitivity.md), [API reference](docs/api.md), and
[documentation index](docs/README.md).

## Tests

Tests: `python -m pip install -e '.[test]'`, then
`python -m pytest -q -m "not slow"`. Run extended native and seventh-order
qualification separately with `python -m pytest -q -m slow`.
