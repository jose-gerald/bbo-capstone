# Model Card: Local One-Input Bayesian Optimisation

A Gaussian-process-guided, human-in-the-loop optimiser used to maximise eight black-box functions in the BBO capstone project (rounds 1–13). The code is in `scripts/week5_rigorous.py` (pipeline) and `scripts/week6_analysis.py` to `scripts/week13_analysis.py` (weekly reviews). The reasoning for every query is in `notebook.ipynb`.

## Model Description

**Input:**
- All observations so far for one function: input vectors in [0, 1]^d (d = 2 to 8) and their outputs.
- A proposed query: usually the current best point with one input changed by 0.01–0.04.

**Output:**
- For the proposed query: the GP's predicted mean and uncertainty, its expected improvement (EI), and the best EI point found nearby, within 0.20 of the best.
- Each model's held-out error on the four most recent queries.
- The submitted query is chosen by hand from these outputs and recorded with a written rationale. It is not produced automatically.

**Model Architecture:**
- **Surrogate:** a Gaussian process written in NumPy, with an RBF or Matern 3/2 kernel and one lengthscale per input. Outputs are standardised. Function 5 also has log-output variants, because its outputs span about 0.1 to over 4,400.
- **Hyperparameters:** lengthscales (0.05–3) and noise variance (1e-6–0.5) are tuned by seeded random search (256 trials), keeping the highest marginal likelihood.
- **Model selection:** each week, a mean baseline, ridge regression and every GP variant predict the four most recent queries using only earlier data. The GP with the lowest error is used.
- **Acquisition:**
  - EI scores 16,384 seeded candidates, restricted to within 0.20 of the best point.
  - UCB is computed for comparison.
- **Decision layer (rounds 6–13), with written rules:**
  - Change one input at a time.
  - Continue a direction while it improves.
  - Switch input once the best has worse results on both sides.
  - Treat scattered neighbouring results as noise.
  - Follow the raw data where the GP's error exceeds the outputs.
- **Reproducibility:** every random step is seeded, so re-running the notebook gives identical output.

How it evolved:

| Rounds | Approach |
|---|---|
| 1 | No model. Combined traits of the best initial points, and explored where the data showed no pattern. |
| 2–4 | RBF GP as a second opinion, with leave-one-out validation. First one-input tests in round 4. |
| 5 | Automated pipeline: model comparison, then the highest-EI point within 0.20 of the best. |
| 6–13 | One-input steps ranked by the selected GP, with the decision rules above. The only exceptions were Function 4's multi-input moves in rounds 6 and 10. |

## Performance

**How it is measured:** the best output observed for each function (maximisation), compared with the best of the initial data, over all 104 queries (rounds 1–13).

![Best output found so far, by function and round](figures/best_so_far.png)

| Function | Initial best | Final best | Rounds with a new best (of 13) |
|---|---|---|---|
| 1 | 7.71e-16 | 5.78e-7 | 5 |
| 2 | 0.611 | 0.713 | 1 |
| 3 | −0.0348 | −0.00765 | 7 |
| 4 | −4.03 | 0.651 | 6 |
| 5 | 1089 | 4445.5 | 10 |
| 6 | −0.714 | −0.211 | 4 |
| 7 | 1.365 | 2.601 | 10 |
| 8 | 9.598 | 9.918 | 11 |

Every function improved on its initial best, and 54 of the 104 queries set a new best.

**Surrogate accuracy:** the root mean squared error (RMSE) of the GP on the four most recent queries (rounds 9–12), each predicted from earlier data only. The predict-the-mean baseline is shown for comparison. These are the figures used to choose the final (round 13) queries.

| Function | Selected GP | GP RMSE | Mean-baseline RMSE |
|---|---|---|---|
| 1 | Matern 3/2 | 1.6e-4 | 1.9e-4 |
| 2 | RBF | 0.077 | 0.184 |
| 3 | Matern 3/2 | 0.0027 | 0.067 |
| 4 | Matern 3/2 | 0.096 | 13.7 |
| 5 | Matern 3/2 | 1.07 | 3,176 |
| 6 | Matern 3/2 | 0.086 | 0.85 |
| 7 | Matern 3/2 | 0.049 | 1.79 |
| 8 | Matern 3/2 | 0.0045 | 1.69 |

For Function 1, the GP's error, though below the baseline, is hundreds of times larger than the outputs themselves, which are about 1e-7. So decisions for Function 1 used the raw data. Four held-out points is a small test set, and the selected kernel can change from week to week.

**Final-round check:** the GP's predictions for the round 13 queries, made before the results were known, against what came back.

| Function | Predicted mean (sd) | Actual | Difference in sd |
|---|---|---|---|
| 2 | 0.587 (0.015) | 0.574 | −0.9 |
| 3 | −0.00796 (0.0018) | −0.0106 | −1.5 |
| 4 | 0.580 (0.032) | 0.651 | +2.2 |
| 5 | 4443.6 (8.5) | 4445.5 | +0.2 |
| 6 | −0.256 (0.037) | −0.328 | −1.9 |
| 7 | 2.589 (0.017) | 2.601 | +0.7 |
| 8 | 9.915 (0.026) | 9.918 | +0.1 |

Function 1 is omitted, because the GP was not used for it; its final query returned −3.2e-5. Six of the seven results fall within two standard deviations of the prediction. Function 4 came in better than predicted.

## Limitations

- **Local, not global:** 38 of the 40 queries in rounds 6–10 lie within 0.1 of each function's best point, so most of each space was not sampled after round 5. The bests are local optima along the tested directions, not proven global maxima.
- **Interacting inputs:** changing one input at a time cannot follow a ridge that needs several inputs to move together. Multi-input moves failed in round 5 (Functions 4 and 5) and round 10 (Function 4: predicted 0.81, returned 0.414).
- **Noise:** no point was measured twice. Some bests may be favourable noise; Function 2's 0.713 has neighbours at 0.50–0.65.
- **Non-smooth behaviour:** Function 1 is almost flat and changes sign sharply, which a smooth GP cannot represent at its output scale.
- **The model can be confidently wrong:** Function 7's x6 = 0.82 was predicted at 2.451 (sd 0.031) and returned 2.234.
- **Human judgement:** step sizes and the choice of input are judgement calls. They are documented in the notebook, but not encoded as an algorithm.

## Trade-offs

- **Interpretability vs speed:** one-input steps make every result traceable to a single cause, but progress is slower than moving several inputs together, and the approach scales poorly to many dimensions.
- **Exploitation vs exploration:** staying near the best gave steady gains (Function 8 set new bests in eleven rounds), at the cost of leaving most of each space unexplored.
- **Model vs raw data:** the GP is used only where it beats the baseline. This guards against bad predictions, but four held-out points give only a rough check.
- **Performance issues:**
  - The model works best on smooth, low-noise functions (3, 5, 7 and 8 near their bests).
  - It struggles where outputs are tiny and change sign (Function 1), are noisy (Function 2), or where the good region is small and surrounded by much worse values (Function 4).

## Intended use and ethical considerations

- **Suitable for:** expensive black-box problems with few inputs and a small budget, where each decision must be explainable and reproducible.
- **Not suitable for:** cheap evaluations (broader search is faster), problems needing a guaranteed global optimum, high-dimensional problems, or fully automated use.
- **Transparency:** every query has a written rationale.
- **Traceability:** the exact submitted queries are stored in `submitted_queries/` and checked against the code and the returned data.
- **Honest reporting:** results are best observed values, not proven optima. Anyone reusing this for real experiments should add exploration and repeated measurements before trusting a single best value.
