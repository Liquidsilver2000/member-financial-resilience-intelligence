# Technical documentation

## Pipeline

1. Simulate member-month income and outflows with a seeded NumPy generator.
2. Engineer monthly surplus, liquid-buffer months, essential-cost ratio, and recent income volatility.
3. Standardize features and fit a three-component full-covariance Gaussian mixture.
4. Order components by average liquidity-buffer/surplus score and calculate chronological state transitions.
5. Apply selected income/cost shocks to the latest member snapshot and classify the changed features.

## Evaluation and limitations

There are no ground-truth state labels, so supervised train/test metrics are not applicable. The app reports AIC/BIC as in-sample fit/complexity diagnostics; they do not prove predictive or causal validity. Cluster order, transition estimates, and stress classifications depend on synthetic assumptions and seed.

## Local execution and tests

Install `requirements-dev.txt`, run `pytest -q`, and launch `streamlit run app.py`. The app has no external data or API dependencies.
