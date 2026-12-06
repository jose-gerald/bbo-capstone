# Datasheet: BBO Capstone Project

This datasheet documents the data, optimisation decisions and lessons for all eight black-box functions in the capstone project, from the initial data through the final round (13). Answers that apply to every function are given once. Each function then has its own section.

The complete data set, with the results of all 13 rounds, is in `week_14/`.

## Function overview

| Function | Inputs | Initial points | Course scenario | Output |
|---|---|---|---|---|
| 1 | 2D | 10 | Detecting contamination sources (e.g. a radiation field); only nearby points give a non-zero reading | Detection reading |
| 2 | 2D | 10 | A mystery ML model returning a noisy log-likelihood, with local optima | Log-likelihood score |
| 3 | 3D | 15 | Drug discovery: amounts of three compounds | Negative of adverse reactions (closer to zero is better) |
| 4 | 4D | 30 | Tuning an ML model that approximates warehouse product placement; dynamic, with many local optima | Difference from an expensive baseline |
| 5 | 4D | 20 | Chemical process in a factory; typically unimodal | Yield |
| 6 | 5D | 20 | Cake recipe with five ingredients | Combined taster score, negative by design (closer to zero is better) |
| 7 | 6D | 30 | Tuning six hyperparameters of a commonly used ML model | Model performance score |
| 8 | 8D | 40 | Tuning eight hyperparameters; strong local maxima are a practical target | Performance score (the course's example is validation accuracy) |

The scenarios come from the course's function descriptions. The functions are synthetic, so the scenarios illustrate the kind of problem rather than describe real measurements.

## Nature of the data

**1. Structure of the initial data set.** For each function, `initial_inputs.npy` has shape (points, dimensions) and `initial_outputs.npy` has shape (points,). The shapes run from (10, 2) and (10,) for Function 1 to (40, 8) and (40,) for Function 8. All values are 64-bit floats, and every input lies in [0, 1].

**2. How the data set evolves.**
- One new point per function per round. After 13 rounds, each function has 13 more points, for 279 in total (175 initial + 104 queries).
- `week_N/function_k/` holds every point available when choosing week N's queries, in the order received. `week_14/` is the final data set; there was no week 14 query. Earlier folders are never edited.
- Sampling shifted over time:
  - Round 1: spread out, guided by intuition.
  - Round 5: model-chosen points within 0.20 of the best.
  - Rounds 6–13: small one-input steps from each function's best point. 38 of the 40 queries in rounds 6–10 lie within 0.1 of the best point, so later sampling is highly concentrated.

**3. Noise or randomness.**
- No point was measured twice, so repeatability was never tested directly.
- Indirect evidence of noise is strongest for Function 2. Its best (0.713) has neighbours at 0.50–0.65, and the fitted GP noise variance on standardised outputs is 0.044, the highest of all eight functions.
- My response was to treat a single high value surrounded by lower ones as probable noise, and to stop chasing it.

**4. Shape of each function (unimodal, multimodal, noisy, smooth).** This is summarised per function below. In general:
- Functions 3, 5, 7 and 8 behaved smoothly near their bests, with steady one-input "staircases" of improvement.
- Function 2 looks noisy.
- Function 1 is almost flat with sharp sign changes.
- Function 4 has a small good region surrounded by much worse values, consistent with local optima.

## Your optimisation strategy

**1. Methods used.** Bayesian optimisation with a Gaussian process (GP) surrogate, combined with manual reasoning:
- **Round 1:** manual reasoning only.
- **Rounds 2–4:** an RBF GP as a second opinion, checked with leave-one-out validation.
- **Round 5:** a model-comparison pipeline (`scripts/week5_rigorous.py`). It compares a mean baseline, ridge regression, and RBF and Matern 3/2 GPs (plus log-output GPs for Function 5) by how well each predicts the four most recent queries from earlier data. The submitted point was the highest expected improvement (EI) within 0.20 of the best.
- **Rounds 6–13:** one-input steps from the best point. The selected GP scores each proposed step, and I make the final choice with a written rationale.

**2. Why this method.**
- Each evaluation is expensive (one per week), and there were only 10–40 starting points per function.
- A GP gives a prediction and an uncertainty from very little data. One-input steps make each result traceable to a single cause.
- Where the GP's validation error was far larger than the outputs (Function 1), I relied on the raw data instead.

**3. Exploration vs exploitation.**
- Early on, I explored where the data showed no pattern (Functions 1 and 7 in round 1).
- From round 5, the search was limited to the neighbourhood of the best point, because unconstrained EI chased distant, highly uncertain points.
- Later, I continued a direction while it improved, and switched to an untested input once the best had worse results on both sides.
- In the final round every query stayed next to the best point, because no later round could use what exploration would teach.

**4. Changes over the weeks.**
- Multi-input moves were dropped after failures in round 5 (Functions 4 and 5 fell sharply) and round 10 (Function 4's half step was predicted to give 0.81 and returned 0.414).
- Step sizes shrank as gains became smaller.
- After the model missed badly (Function 7, round 11: predicted 2.451, returned 2.234), I took a smaller step on the other side of the best.

## Data handling and preprocessing

**1. Rescaling inputs.** No. All inputs were already in [0, 1], and the GP fits one lengthscale per input, so differences in sensitivity are learned rather than removed.

**2. Surrogate models.** Gaussian processes (RBF and Matern 3/2 kernels), compared against a mean baseline and ridge regression. Linear and logistic regression were also fitted, but only to explore the data, not to choose queries. I did not use a neural network: with 13–43 points it would overfit and give no uncertainty estimate.

**3. Preprocessing the surrogate needed.**
- Outputs are standardised before fitting.
- Function 5's outputs span about 0.1 to over 4,400, so log(y) models were included as candidates for it.
- Kernel lengthscales (0.05–3) and noise variance (1e-6–0.5) are tuned by seeded random search (256 trials), keeping the best marginal likelihood.
- The kernel is chosen each week by its error on the four most recent queries.

**4. Outliers.**
- No points were removed. The stored data is exactly as submitted and received.
- Isolated high values were not deleted, but were treated with suspicion (Function 2's 0.713).
- For Function 1, outputs range from −0.0036 to 5.8e-7, so I compared values by their sign and order of magnitude rather than through the GP.

## Weekly iteration and learning

**1. How new data changed my understanding.** One-input tests showed that a few inputs dominate each function:
- Function 5: moving x2 from 1.0 to 0.99 dropped the output from 4441.0 to 4305.3.
- Function 7: raising x6 to 0.82 cost 0.198.

They also showed which "peaks" were real. Neighbouring results that agreed suggested a genuine trend. Scattered results, such as Function 3 along x2 (−0.0217, −0.0259, −0.0211), looked like noise.

**2. Local optima.** I detected candidates by bracketing: a best point whose results are worse on both sides along every tested input. This identifies a local optimum along the tested directions only. It cannot rule out a better region elsewhere, because most of each space was not sampled after round 5.

**3. Most informative queries.**
- One-input tests that bracketed a best point.
- Boundary tests:
  - Function 5's x2 = 0.99, which showed the corner x2 = x3 = x4 = 1 matters.
  - Function 1's x2 = 0.62, where the output turned negative.
- Tests where the model was confidently wrong (Function 7's x6 = 0.82), which told me when to trust it less.

**4. If I restarted.**
- Begin with a few evenly spread queries to explore systematically.
- Repeat a measurement at key points to estimate noise.
- Plan the exploration–exploitation schedule from the start.
- Test deliberately for interacting inputs.

## Performance and results

Final best values, after all 13 rounds:

| Function | Initial best | Best achieved | Input that produced it | Round |
|---|---|---|---|---|
| 1 | 7.71e-16 | 5.78e-7 | (0.67, 0.55) | 12 |
| 2 | 0.611 | 0.713 | (0.70, 0.52) | 2 |
| 3 | −0.0348 | −0.00765 | (0.41, 0.381367, 0.432945) | 11 |
| 4 | −4.03 | 0.651 | (0.41, 0.425, 0.37, 0.41) | 13 |
| 5 | 1089 | 4445.5 | (0.18, 1.0, 1.0, 1.0) | 13 |
| 6 | −0.714 | −0.211 | (0.339845, 0.32, 0.67339, 0.799795, 0.0) | 11 |
| 7 | 1.365 | 2.601 | (0.104463, 0.16, 0.305084, 0.307742, 0.380288, 0.74) | 13 |
| 8 | 9.598 | 9.918 | (0.1, 0.172081, 0.192545, 0.098569, 0.56, 0.680248, 0.218656, 0.8316) | 13 |

54 of the 104 queries set a new best. The final round added four (Functions 4, 5, 7 and 8). The round-by-round progress is plotted in `figures/best_so_far.png`.

Confidence that these are near the global maximum, and whether the results matched the course descriptions, are discussed per function below.

## Per-function notes

### Function 1: contamination detection (2D)
- **Data and shape:** almost every output is close to zero (the initial best was 7.7e-16), with one clearly negative point (−0.0036). This fits the description: only points near a source give a non-zero reading.
- **What worked:** along x2 = 0.55, lowering x1 from 0.75 to 0.67 raised the output from −8.4e-16 to 5.8e-7. Raising x2 to 0.62 turned it negative, and so did the final step to x1 = 0.65 (−3.2e-5), so the best is now bracketed along x1.
- **Confidence:** low. The GP's validation error (1.6e-4) is far larger than the outputs, so it couldn't guide the search. The values are still tiny, and the function changes sign within 0.02 of the best, so the source's peak was not located.

### Function 2: noisy log-likelihood (2D)
- **Data and shape:** the best (0.713, round 2) has neighbours returning 0.50–0.65 (the final query, x1 = 0.695, returned 0.574), and results along x2 swing widely at any step size. The fitted noise is the highest of all functions. This matches the description of noisy outputs with local optima.
- **Confidence:** low that 0.713 reflects the true level. It is probably a favourable noisy reading. The GP predicts about 0.56–0.59 near it.

### Function 3: drug discovery, minimising side effects (3D)
- **Data and shape:** smooth near the best. Lowering x1 improved the result four times in a row (−0.0130 to −0.0076). x1 = 0.38 was worse, so the best is bracketed along x1. Lowering x2 earlier looked like noise, and the final step raising x2 to 0.411 was also worse (−0.0106).
- **Confidence:** moderate. If zero side effects (output 0) is the best possible, −0.0076 is close to it, but other regions were not re-explored.

### Function 4: warehouse placement model, four hyperparameters (4D)
- **Data and shape:** a small good region. The top results lie within 0.05 of each other, the initial data reaches −32.6, and a query about 0.07 away in x2 (round 5) returned −1.116. This is consistent with the described local optima. Lowering x3 improved three times in a row (0.554, 0.581, then 0.651 in the final round).
- **Confidence:** low to moderate. The region is clearly good, but with many local optima a better region may exist elsewhere.

### Function 5: chemical yield (4D)
- **Data and shape:** behaves as a single smooth peak, matching the "typically unimodal" description. All results above 4,440 have x2 = x3 = x4 = 1, the upper boundary. Along x1, results rose at every step from 0.09 to 0.18 (4441.0 to 4445.5).
- **Confidence:** moderate. The region is right, but x1 was still improving in the final round, so the exact maximum along x1 was not found.

### Function 6: cake recipe (5D)
- **Data and shape:** all outputs are negative, as described. The best has x5 at its lower boundary (0). It is bracketed along x2, and along x1 and x4 at the previous best, which differs only in x2. The final step raising x3 to 0.703 was worse (−0.328).
- **Confidence:** low to moderate. Every nearby test was worse for several rounds before x2 = 0.32 improved it, so the surface near the best is uneven.

### Function 7: six-hyperparameter ML model (6D)
- **Data and shape:** smooth near the best. Lowering x2 gave five successive bests (2.361 to 2.432), and lowering x6 then gave 2.528 and, in the final round, 2.601. Outputs range from 0.003 to 2.53, so the score is not on a 0–1 accuracy scale.
- **Confidence:** moderate for the local region, low for the whole 6D space, which is sparsely sampled.

### Function 8: eight-hyperparameter model (8D)
- **Data and shape:** high and fairly flat near the best. Outputs range from 5.6 to 9.9, and single steps changed the output by 0.013 or less. That range means the output is not literally an accuracy between 0 and 1, as in the course's example. The function set a new best in eleven rounds, including the final step in x5 (9.918).
- **Confidence:** moderate that this is a strong local maximum, which the description calls a practical target in 8D. A global maximum cannot be claimed.

## Ethical, practical and general considerations

**1. Real-world applications.** The same problem appears in hyperparameter tuning, experiment design, process optimisation and recipe or formulation development, wherever each evaluation is expensive and the system's internals are unknown.

**2. Limitations of synthetic functions.** The scenarios are illustrative. The output scales (for example, Function 8 above 1) show that the numbers are not real accuracies or yields. Real systems add drift, constraints and measurement costs that these functions do not model.

**3. Scaling to expensive problems.**
- The approach suits low-dimensional, expensive problems: it is careful, explainable and reproducible.
- One-input steps scale poorly to many inputs and can miss interactions.
- A real application would need repeated measurements, constraints and a planned exploration budget.

**4. Risks for a future user of this data.**
- Sampling is concentrated near the bests, so the data does not describe each function's overall shape.
- Single values may be noisy, since no point was measured twice.
- Function 1's values are extremely small, so differences can be numerical artefacts.
- Do not treat the best values as proven global maxima.

## Provenance and maintenance

- **Source:** the initial data and all outputs were provided by the capstone course. Check the course's terms before reusing them outside this project.
- **Time frame:** the initial data was saved on 26 October 2026. Results were added weekly through round 13.
- **Verification:** every query in `submitted_queries/` was checked against the notebook cell that produced it and against the input recorded in the returned data.
- **Maintenance:** the repository owner adds a new `week_N` folder when results arrive. Earlier files are never edited, so every decision can be re-checked against the data it was based on.
