# Model Card: Local One-Input Bayesian Optimisation

## 1. Overview

- **Name:** Local one-input Bayesian optimisation with a validated Gaussian process.
- **Type:** Sequential model-based optimisation. A Gaussian process (GP) surrogate, written in NumPy, scores candidate queries; the final choice of query is made by hand.
- **Version:** as used in rounds 1–10. The pipeline code dates from round 5 (`week5_rigorous.py`); each later round has its own analysis script (`week6_analysis.py` to `week11_analysis.py`).

## 2. Intended use

**Suitable for:** maximising expensive black-box functions with few inputs (2–8 here) and a very small evaluation budget, where each result arrives slowly and every decision must be explainable and reproducible.

**To avoid:**
- Problems where many evaluations are cheap. Standard libraries and broader search would be faster there.
- Situations that need a guaranteed global optimum. This approach refines local regions.
- High-dimensional problems. Changing one input at a time scales poorly.
- Fully automated use. The step size and the choice of which input to move are human judgements.

## 3. Details: how the approach evolved

| Rounds | Approach |
|---|---|
| 1 | No model. Combined traits shared by the best initial points; explored where the data showed no pattern (Functions 1 and 7). |
| 2–4 | RBF-kernel GP as a second opinion. Hyperparameters fitted by marginal likelihood; leave-one-out validation; Function 5 modelled on log(y). Suggestions followed only where the raw data agreed. First one-input tests in round 4. |
| 5 | Reproducible pipeline. Compares a mean baseline, ridge regression, and RBF and Matern 3/2 GPs (plus log-output GPs for Function 5) by their error on the four most recent queries, each predicted only from earlier data. Submitted the highest expected-improvement point within 0.20 of the best point. |
| 6–10 | One-input steps from the best point, ranked by the selected GP. Continue a direction while it improves; switch input when results stop improving or look like noise; bracket the best from both sides. One deliberate exception: a multi-input half step for Function 4 in round 10. |

All randomness is seeded: re-running the notebook gives identical output, and every submitted query matches the code and the returned data. The per-round reasoning is in `notebook.ipynb` and summarised in section 4 of the README.

## 4. Performance

**Metric:** the best output observed for each function (maximisation), compared with the best of the initial data. I also count the rounds that set a new best.

| Function | Inputs | Initial best | Best after round 10 | Rounds with a new best (of 10) | Round of current best |
|---|---|---|---|---|---|
| 1 | 2 | 7.71e-16 | 2.52e-9 | 3 | 10 |
| 2 | 2 | 0.611 | 0.713 | 1 | 2 |
| 3 | 3 | −0.0348 | −0.0096 | 6 | 10 |
| 4 | 4 | −4.03 | 0.526 | 3 | 8 |
| 5 | 4 | 1089 | 4442 | 7 | 10 |
| 6 | 5 | −0.714 | −0.237 | 3 | 5 |
| 7 | 6 | 1.365 | 2.432 | 8 | 10 |
| 8 | 8 | 9.598 | 9.895 | 9 | 9 |

Every function improved on its initial best, and 40 of the 80 queries set a new best. Gains have become small in recent rounds. Function 5's last two new bests added +0.74 and +0.60, and Function 8's added +0.0054 and +0.0018.

**Model check:** a model is trusted only if it beats predicting the mean on the four most recent queries. For example, in round 10 the GP's error was 0.034 for Function 7 and 0.0097 for Function 8. For Function 1, the GP's error stayed far larger than the outputs, so decisions there use the raw data.

## 5. Assumptions and limitations

**Assumptions:**
- Inputs can be improved one at a time, meaning their effects are roughly independent.
- The best region found so far contains the global maximum.
- The function is smooth enough for an RBF or Matern GP.
- Four recent queries are enough to choose between models.

**Limitations and failure modes:**
- **Local optima:** local search can converge on a local maximum. 38 of the 40 queries in weeks 6–10 lie within 0.1 of each best point, so most of each space is unexplored.
- **Interactions:** a ridge that needs several inputs to move together cannot be followed one input at a time. The one multi-input step (Function 4, round 10) was predicted to give 0.81 but returned 0.414.
- **Noise:** some bests may be lucky readings. For Functions 2 and 6, every nearby test came in below the best.
- **Non-smooth behaviour:** Function 1 changes sign sharply, which a smooth GP cannot represent.
- **Optimistic model selection:** choosing a model on four adaptively chosen points can flip from week to week.

## 6. Ethical considerations

The functions are abstract, and the data contains no personal information, so the main ethical concern is honest reporting.
- **Transparency:** every query has a written rationale.
- **Traceability:** the exact submitted queries are stored and checked against the code and the data.
- **Reproducibility:** randomness is seeded and the environment is pinned (`requirements.txt`).
- **Honest claims:** results are reported as best observed values, not proven optima, and the limits above are stated openly.

This lets others reproduce the work, check it, and adapt it responsibly. For example, someone reusing it for real experiments would know they must add exploration and repeated measurements before trusting a single best value.

**Is more detail needed?** I think this structure is sufficient. The card gives the decisions, evidence and limits at a glance, and links to the notebook for the full week-by-week reasoning instead of repeating it.
