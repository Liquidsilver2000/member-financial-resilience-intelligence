# Data dictionary

All member-month records are generated deterministically and are fictional.

| Field | Meaning |
|---|---|
| `member_id` | Synthetic member key |
| `month` | Synthetic within-member month index |
| `monthly_income` | Simulated monthly income |
| `essential_expense`, `discretionary_spend`, `debt_payment` | Simulated monthly outflows |
| `monthly_surplus` | Income minus modeled outflows |
| `liquid_balance` | Accumulated nonnegative synthetic balance |
| `liquid_buffer_months` | Liquid balance divided by monthly outflows, capped at 36 |
| `essential_cost_ratio` | Essential expenses divided by income |
| `income_volatility_3m` | Rolling recent income standard deviation / mean |
| `state_id`, `state` | GMM component and ordered descriptive label |
| `state_before_stress`, `state_after_stress` | Latest inferred state before and after scenario |
| `buffer_after_stress`, `surplus_after_stress` | Recomputed scenario values |

These fields do not describe actual people or financial accounts.
