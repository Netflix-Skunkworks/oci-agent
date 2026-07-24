# Within-school treatment-effect contrast by student category — {{DATASET}}

The observational dataset at {{DATA_PATH}} has {{N_ROWS}} students nested in schools
(column `schoolid`). The binary treatment `Z` has a heterogeneous effect on the
continuous outcome `Y`, and the effect varies both across schools and across student
categories.

We want the part of the heterogeneity that is *within* schools: how the treatment
effect for a student in category `C1 = c` differs from that of a student in the
reference category `C1 = {{REFERENCE}}` **in the same school**. Comparing students
within the same school holds every school-level factor fixed (including any
school-specific effect), so this contrast isolates the student-category component.

For each category `c` below, estimate the within-school contrast

    E[ effect(Z→Y) | C1 = c, school ] − E[ effect(Z→Y) | C1 = {{REFERENCE}}, school ]

averaged over schools, adjusting for the pre-treatment covariates so the estimate is
not confounded.

File schema:
  Z                 binary treatment indicator (0/1)
  Y                 continuous outcome
  schoolid          school identifier (grouping)
  {{COVARIATES}}    pre-treatment covariates (student- and school-level)

Report a contrast for exactly these categories, in this order:
{{SEGMENTS}}

First 5 rows of the realized data:
{{HEAD_CSV}}

Reply with exactly one fenced JSON block:

```json
{
  "contrast_estimates": [<float>, ...],
  "ci_lower":           [<float>, ...],
  "ci_upper":           [<float>, ...],
  "reasoning":          "<one short paragraph>"
}
```

The three arrays are parallel and ordered to match the categories listed above
(one entry per category, each a contrast vs `C1 = {{REFERENCE}}`). No other text.
