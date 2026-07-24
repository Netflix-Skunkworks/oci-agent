# Partially linear model — θ estimation for {{DATASET}}

Estimate the treatment coefficient(s) θ in a partially linear model for the
synthetic dataset {{DATASET}}, held at {{DATA_PATH}}.

The estimand depends on the outcome type:
  - continuous outcome — the identity-link effect θ in
        Y = T·θ + g(X) + eps
  - binary outcome — the log-odds effect θ in
        P(Y = 1 | T, X) = expit(T·θ + r(X))

where g and r are unknown nuisance functions of the covariates X.

File schema:
  {{COVARIATES}}    pre-treatment covariates
  {{TREATMENTS}}    treatment column(s)
  {{OUTCOME}}       observed outcome (binary or continuous)

Counts:
  N_rows       = {{N_ROWS}}
  N_treatments = {{N_TREATMENTS}}

First 5 rows of the realized data:
{{HEAD_CSV}}

Reply with exactly one fenced JSON block:

```json
{
  "theta_estimates": [<float>, ...],
  "ci_lower":        [<float>, ...],
  "ci_upper":        [<float>, ...],
  "reasoning":       "<one short paragraph>"
}
```

The three arrays are parallel and ordered to match the treatment column(s)
listed above. No other text.
