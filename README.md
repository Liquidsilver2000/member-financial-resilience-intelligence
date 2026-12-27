# Member Financial Resilience Intelligence

A local synthetic workbench for discovering member liquidity states, observing monthly transitions, and testing transparent one-month income and expense shocks.

## Business problem and objectives

Aggregate personas can hide cash-flow trajectories. This project demonstrates temporal liquidity summaries and scenario comparisons without treating inferred states as creditworthiness or financial advice.

- Generate deterministic fictional monthly income, spending, obligation, and balance histories.
- Engineer monthly surplus, liquid-buffer months, essential-cost ratio, and recent income volatility.
- Fit a standardized three-component Gaussian mixture and order states by observed liquidity.
- Calculate member-level chronological transition rates and compare stress scenarios.

## Technical methodology and evaluation

The unsupervised Gaussian mixture is fit to the complete generated panel; labels are unavailable, so there is no supervised holdout score. Runtime AIC and BIC compare model fit with complexity on the standardized feature matrix. The UI also reports transition rates and scenario state shifts; these are descriptive diagnostics, not predictive validation.

## Architecture and technology

See [architecture.mmd](assets/diagrams/architecture.mmd). The app uses Python, pandas, NumPy, scikit-learn, Streamlit, and Plotly.

## Application screenshot

![Application screenshot](assets/screenshots/application.png)

*Overview: synthetic financial-resilience controls, household metrics, and stress comparisons.*

![Data exploration](assets/screenshots/02_analytical_workflow.png)

*Data exploration: compares synthetic resilience measures across the simulated population.*

## Repository structure

`app.py` contains the interactive UI; `src/model.py` simulates cash flows, fits the mixture, and computes transitions and stress scenarios; `tests/` validates reproducibility and scenario invariants; `docs/` contains data, technical, model-card, and user documentation.

## Installation and local execution

Use Python 3.11–3.13 in a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
streamlit run app.py
```

## Synthetic data, limitations, and responsible use

All members, incomes, expenses, balances, transitions, and shocks are synthetic. Cluster identities are cohort-dependent and not validated against real outcomes. The stress scenario applies arithmetic changes to one monthly snapshot; it is not a forecast, causal estimate, financial diagnosis, credit score, or eligibility decision.

## Testing and quality checks

Run `pytest -q`, `ruff check .`, and `uv audit --locked`.

## Future enhancements

Compare candidate component counts, validate state stability across seeds, add uncertainty intervals, and test stress assumptions with domain reviewers.

Author: Sital Nayee
