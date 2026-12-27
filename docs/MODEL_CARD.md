# Model card — synthetic liquidity-state discovery

## Intended use

Educational illustration of unsupervised liquidity-state discovery, observed synthetic transitions, and simple monthly cash-flow stress arithmetic.

## Inappropriate use

Do not use states as credit scores, financial advice, eligibility, a diagnosis, or a forecast of a real member's behavior.

## Training data

Seeded synthetic monthly income, expenses, obligations, balances, and derived features generated locally at runtime. No personal or production data is used.

## Model and evaluation

StandardScaler transforms four liquidity features; a full-covariance three-component Gaussian mixture assigns states. AIC/BIC are calculated on the generated standardized panel. State labels are ordered descriptively by average buffer and surplus; no labeled holdout exists.

## Limitations and ethical considerations

States can change with cohort composition, assumptions, and random seed. Synthetic data and one-month stress arithmetic do not establish causality, consumer vulnerability, or intervention benefit. Human expertise and external validation are required before any real-world use.
